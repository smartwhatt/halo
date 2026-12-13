"""Rendered-partition adapter tests: synthetic scene rows, geometry re-derivation and the real sample.

The synthetic fixture is a three-object scene whose pixel x and depth are chosen so every relation and ordering
has an unambiguous answer. Source-shaped Parquet shards are written from those records so the file-reading
validation path is exercised with deliberately corrupted relations, orderings and gold answer strings.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections import Counter
from dataclasses import replace
from itertools import islice
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from thai_spatial.data.filtering.validation import dhash64
from thai_spatial.data.unified.contract import (
    ContractError,
    validate_image_row,
    validate_qa_row,
    validate_scene_row,
)
from thai_spatial.data.unified.rendered_source import (
    SOURCE_REPO,
    SOURCE_REVISION,
    SOURCE_SPLIT_BY_FILENAME,
    RenderedProblem,
    RenderedRecord,
    build_image_row,
    build_qa_rows,
    build_scene_row,
    dhash_hex,
    parse_answer_parts,
    read_rendered_shard,
    recompute_answer,
)

SAMPLE_SHARD = Path("/tmp/rendered_train0.parquet")
INSTRUCTION = "ตอบโดยเขียนชื่อวัตถุเรียงกันคั่นด้วย -> แล้วตามด้วยความสัมพันธ์ในวงเล็บ ลูกศรเรียงจากซ้ายไปขวา หรือจากใกล้กล้องไปไกลกล้อง"
NAMES = ("ลูกบาศก์สีแดง", "ทรงกลมสีน้ำเงิน", "กรวยสีเขียว")
RELATION_PHRASE = {
    "left": "อยู่ทางซ้ายของ",
    "right": "อยู่ทางขวาของ",
    "front": "อยู่ด้านหน้าของ",
    "behind": "อยู่ด้านหลังของ",
}
ORDER_PHRASE = {
    "left_to_right": "เรียงจากซ้ายไปขวา",
    "right_to_left": "เรียงจากขวาไปซ้าย",
    "near_to_far": "เรียงจากใกล้กล้องที่สุดไปไกลกล้องที่สุด",
    "far_to_near": "เรียงจากไกลกล้องที่สุดไปใกล้กล้องที่สุด",
}
ORDER_QUESTION_SUFFIX = {
    "left_to_right": "จากซ้ายไปขวา",
    "right_to_left": "จากขวาไปซ้าย",
    "near_to_far": "จากใกล้กล้องที่สุดไปไกลกล้องที่สุด",
    "far_to_near": "จากไกลกล้องที่สุดไปใกล้กล้องที่สุด",
}
BASE_INDEX = 452
_SOURCE_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string()),
        pa.field("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        pa.field("source", pa.string()),
        pa.field("level", pa.string()),
        pa.field("n_objects", pa.int32()),
        pa.field("instruction", pa.string()),
        pa.field("question_easy", pa.string()),
        pa.field("answer_easy", pa.string()),
        pa.field("reasoning_easy", pa.string()),
        pa.field("type_easy", pa.string()),
        pa.field("answer_parts_easy", pa.string()),
        pa.field("question_hard", pa.string()),
        pa.field("answer_hard", pa.string()),
        pa.field("reasoning_hard", pa.string()),
        pa.field("type_hard", pa.string()),
        pa.field("answer_parts_hard", pa.string()),
        pa.field("scene", pa.string()),
    ]
)


def png_bytes(size: tuple[int, int] = (8, 8), color: tuple[int, int, int] = (120, 90, 60)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


def scene(*, index: int = BASE_INDEX, level: str = "easy") -> dict:
    """A three-object scene: pixel x 100/300/200 and depth 5/6/7, so every pairwise gap clears the card's rule."""
    scene_id = f"sp3d_{level}_{index:06d}"
    objects = [
        {
            "idx": 0,
            "kind": "primitive",
            "ref_th": NAMES[0],
            "ref_en": "red cube",
            "position": [0.0, 0.0, 0.0],
            "pixel": [100.0, 300.0],
            "depth": 5.0,
            "bbox": [80.0, 280.0, 120.0, 320.0],
        },
        {
            "idx": 1,
            "kind": "primitive",
            "ref_th": NAMES[1],
            "ref_en": "blue sphere",
            "position": [0.0, 0.0, 0.0],
            "pixel": [300.0, 280.0],
            "depth": 6.0,
            "bbox": [280.0, 260.0, 320.0, 300.0],
        },
        {
            "idx": 2,
            "kind": "primitive",
            "ref_th": NAMES[2],
            "ref_en": "green cone",
            "position": [0.0, 0.0, 0.0],
            "pixel": [200.0, 320.0],
            "depth": 7.0,
            "bbox": [180.0, 300.0, 220.0, 340.0],
        },
    ]
    return {
        "id": scene_id,
        "source": "sp3d",
        "level": level,
        "index": index,
        "seed": 20261209,
        "layout_attempts": 1,
        "width": 512,
        "height": 512,
        "camera": {"position": [3.0, -7.0, 6.0], "look_at": [0.0, 0.0, 0.5], "focal_mm": 40.0},
        "environment": {"type": "studio", "floor": "plain colour"},
        "objects": objects,
        "left_to_right": [0, 2, 1],
        "near_to_far": [0, 1, 2],
    }


def relation_part(relation: str, subject: int, reference: int) -> dict:
    chain = [subject, reference] if relation in ("left", "front") else [reference, subject]
    return {
        "objects": [NAMES[index] for index in chain],
        "chain": chain,
        "relation": relation,
        "subject": subject,
        "object": reference,
    }


def relation_question(slot: str, question_type: str, relation: str, subject: int, reference: int) -> dict:
    part = relation_part(relation, subject, reference)
    arrow = " -> ".join(NAMES[index] for index in part["chain"])
    bracket = f"{NAMES[subject]} {RELATION_PHRASE[relation]} {NAMES[reference]}"
    return {
        "slot": slot,
        "question_th": f"ในภาพนี้ {NAMES[subject]} อยู่ทางซ้ายหรือทางขวาของ {NAMES[reference]}",
        "answer_th": f"{arrow} ({bracket})",
        "reasoning_th": f"พิจารณาตำแหน่งของ {NAMES[subject]} เทียบกับ {NAMES[reference]} ในภาพ",
        "question_type": question_type,
        "answer_parts": [part],
    }


def ordering_question(slot: str, question_type: str, relation: str, chain: list[int]) -> dict:
    arrow = " -> ".join(NAMES[index] for index in chain)
    if question_type == "order_all":
        question_th = f"จงเรียงลำดับวัตถุทั้งหมดในภาพ{ORDER_QUESTION_SUFFIX[relation]}"
    else:
        question_th = (
            f"จงเรียงลำดับ {', '.join(NAMES[index] for index in chain[:-1])} และ {NAMES[chain[-1]]} "
            f"{ORDER_QUESTION_SUFFIX[relation]}"
        )
    part = {"objects": [NAMES[index] for index in chain], "chain": list(chain), "relation": relation}
    return {
        "slot": slot,
        "question_th": question_th,
        "answer_th": f"{arrow} ({ORDER_PHRASE[relation]})",
        "reasoning_th": f"เรียงตำแหน่งแนวนอนหรือระยะลึกของ {', '.join(NAMES[index] for index in chain)} ในภาพ",
        "question_type": question_type,
        "answer_parts": [part],
    }


def both_axes_question(slot: str, left_right: str, front_behind: str, subject: int, reference: int) -> dict:
    first = relation_part(left_right, subject, reference)
    second = relation_part(front_behind, subject, reference)
    segments = [
        f"{' -> '.join(NAMES[index] for index in part['chain'])} "
        f"({NAMES[subject]} {RELATION_PHRASE[part['relation']]} {NAMES[reference]})"
        for part in (first, second)
    ]
    return {
        "slot": slot,
        "question_th": f"เมื่อเทียบกับ {NAMES[reference]} แล้ว {NAMES[subject]} อยู่ทางซ้ายหรือทางขวา และอยู่ด้านหน้าหรือด้านหลัง",
        "answer_th": "; ".join(segments),
        "reasoning_th": f"พิจารณาแนวนอนและระยะลึกของ {NAMES[subject]} เทียบกับ {NAMES[reference]}",
        "question_type": "both_axes",
        "answer_parts": [first, second],
    }


def valid_question_pair(*, easy: dict | None = None, hard: dict | None = None) -> list[dict]:
    return [
        easy or relation_question("easy", "pair_lr", "left", 0, 1),
        hard or ordering_question("hard", "order_all", "left_to_right", [0, 2, 1]),
    ]


def train_indices(count: int) -> list[int]:
    """Distinct scene indices that the index%20 rule assigns to train."""
    indices = []
    index = BASE_INDEX
    while len(indices) < count:
        if index % 20 not in (0, 1):
            indices.append(index)
        index += 1
    return indices


def record(
    questions: list[dict],
    *,
    index: int = BASE_INDEX,
    level: str = "easy",
    image_size: tuple[int, int] = (8, 8),
    scene_override: dict | None = None,
) -> RenderedRecord:
    rendered_scene = scene_override if scene_override is not None else scene(index=index, level=level)
    return RenderedRecord(
        source_image_id=f"sp3d_{level}_{index:06d}",
        split="train",
        source_split="train",
        image_bytes=png_bytes(image_size),
        image_format="png",
        width=image_size[0],
        height=image_size[1],
        level=level,
        n_objects=len(rendered_scene["objects"]),
        instruction=INSTRUCTION,
        scene=rendered_scene,
        questions=questions,
        problems=[],
    )


def source_row(rendered: RenderedRecord) -> dict:
    questions = {question["slot"]: question for question in rendered.questions}
    assert set(questions) == {"easy", "hard"}, "a source row carries both slots"
    row: dict = {
        "id": rendered.source_image_id,
        "image": {"bytes": rendered.image_bytes, "path": f"{rendered.source_image_id}.png"},
        "source": "sp3d",
        "level": rendered.level,
        "n_objects": rendered.n_objects,
        "instruction": rendered.instruction,
        "scene": json.dumps(rendered.scene, ensure_ascii=False),
    }
    for slot, question in questions.items():
        row[f"question_{slot}"] = question["question_th"]
        row[f"answer_{slot}"] = question["answer_th"]
        row[f"reasoning_{slot}"] = question["reasoning_th"]
        row[f"type_{slot}"] = question["question_type"]
        row[f"answer_parts_{slot}"] = json.dumps(question["answer_parts"], ensure_ascii=False)
    return row


def write_shard(tmp_path: Path, records: list[RenderedRecord], name: str = "train-synthetic-00000.parquet") -> Path:
    table = pa.Table.from_pylist([source_row(rendered) for rendered in records], schema=_SOURCE_SCHEMA)
    path = tmp_path / name
    pq.write_table(table, path)
    return path


def read_records(path: Path, **kwargs) -> dict[str, RenderedRecord]:
    return {rendered.source_image_id: rendered for rendered in read_rendered_shard(path, **kwargs)}


def problem_codes(rendered: RenderedRecord) -> set[str]:
    return {problem.code for problem in rendered.problems}


# --- 1. Synthetic record through the builders ------------------------------------------------------------


def test_synthetic_record_round_trips_through_builders() -> None:
    """A hand-made record maps to complete unified rows that the contract validators accept."""
    rendered = record(valid_question_pair(), image_size=(8, 8))
    image_row = build_image_row(rendered)
    validate_image_row(image_row)
    assert image_row["image_id"] == "rendered:sp3d_easy_000452"
    assert image_row["source"] == "rendered" and image_row["domain"] == "rendered"
    assert image_row["source_image_id"] == rendered.source_image_id
    assert image_row["scene_group_id"] == "rendered:sp3d_easy_000452"
    assert (image_row["split"], image_row["source_split"]) == ("train", "train")
    assert image_row["sha256"] == hashlib.sha256(rendered.image_bytes).hexdigest()
    assert (image_row["width"], image_row["height"], image_row["image_format"]) == (8, 8, "png")
    assert image_row["image"] == {"bytes": rendered.image_bytes, "path": ""}
    assert image_row["license_id"] == "cc0-1.0" and image_row["license_decision"] == "allow"
    assert image_row["credit"] == SOURCE_REPO
    assert image_row["license_url"] == "https://creativecommons.org/publicdomain/zero/1.0/"
    provenance = json.loads(image_row["provenance_json"])
    assert provenance["source_repo"] == SOURCE_REPO
    assert provenance["source_revision"] == SOURCE_REVISION
    assert provenance["source_image_id"] == rendered.source_image_id
    assert provenance["unified_schema_version"] == "unified/1.0.0"
    assert "timestamp" not in image_row["provenance_json"]
    metadata = json.loads(image_row["source_metadata_json"])
    assert metadata == {"level": "easy", "n_objects": 3, "scene_index": BASE_INDEX}
    assert re.fullmatch(r"[0-9a-f]{16}", image_row["dhash"])
    decoded = Image.open(io.BytesIO(rendered.image_bytes))
    assert dhash_hex(rendered.image_bytes) == dhash64(decoded), "the hash layout must match the real-image partition"
    assert re.fullmatch(r"[0-9a-f]{4}", dhash_hex(rendered.image_bytes, size=4))

    qa_rows = build_qa_rows(rendered)
    assert len(qa_rows) == 2
    for row in qa_rows:
        validate_qa_row(row)
        assert row["image_id"] == image_row["image_id"]
        assert row["scene_group_id"] == image_row["scene_group_id"]
        assert row["instruction_th"] == INSTRUCTION
        assert row["split"] == "train" and row["source_split"] == "train"
    easy, hard = qa_rows
    assert easy["question_id"] == "rendered:sp3d_easy_000452:easy"
    assert hard["question_id"] == "rendered:sp3d_easy_000452:hard"
    assert easy["answer_symbolic"] == json.dumps(
        {
            "kind": "direction",
            "value": "left",
            "frame": "image_plane",
            "axis": "x",
            "subject": {"symbolic": "obj:0", "label_th": NAMES[0]},
            "reference": {"symbolic": "obj:1", "label_th": NAMES[1]},
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    assert json.loads(easy["reasoning_operations_json"]) == ["locate", "compare_x"]
    assert json.loads(easy["spatial_skills_json"]) == ["direction_left_right"]
    assert json.loads(hard["reasoning_program"])["chain"] == [0, 2, 1]
    hard_metadata = json.loads(hard["source_metadata_json"])
    assert hard_metadata["level"] == "easy"
    assert hard_metadata["n_objects"] == 3
    assert hard_metadata["answer_parts"] == rendered.questions[1]["answer_parts"]

    scene_row = build_scene_row(rendered)
    validate_scene_row(scene_row)
    assert scene_row["scene_id"] == "rendered:sp3d_easy_000452:scene"
    assert scene_row["image_id"] == image_row["image_id"]
    assert scene_row["geometry_calibrated"] is True
    assert json.loads(scene_row["scene_json"]) == rendered.scene
    assert json.loads(scene_row["camera_json"]) == rendered.scene["camera"]
    assert len(json.loads(scene_row["objects_json"])) == 3


# --- 2. Question-type mapping ----------------------------------------------------------------------------


MAPPING_CASES = [
    {
        "kind": "pair_lr",
        "make_question": lambda: relation_question("easy", "pair_lr", "left", 0, 1),
        "answer_type": "direction",
        "frame": "image_plane",
        "task_type": "relative_position",
        "skills": ["direction_left_right"],
        "band": "elementary",
        "score": 0.25,
        "constraints": 1,
        "operations": ["locate", "compare_x"],
    },
    {
        "kind": "pair_fb",
        "make_question": lambda: relation_question("easy", "pair_fb", "front", 0, 2),
        "answer_type": "direction",
        "frame": "scene_depth",
        "task_type": "relative_position",
        "skills": ["depth_front_behind"],
        "band": "elementary",
        "score": 0.25,
        "constraints": 2,
        "operations": ["locate", "compare_depth"],
    },
    {
        "kind": "two_hop",
        "make_question": lambda: relation_question("hard", "two_hop", "left", 0, 1),
        "answer_type": "direction",
        "frame": "image_plane",
        "task_type": "multi_hop",
        "skills": ["reference_resolution", "direction_left_right"],
        "band": "intermediate",
        "score": 0.5,
        "constraints": 2,
        "operations": ["locate_by_description", "compare_x"],
    },
    {
        "kind": "two_hop_depth",
        "make_question": lambda: relation_question("hard", "two_hop", "behind", 2, 1),
        "expected_kind": "two_hop",
        "answer_type": "direction",
        "frame": "scene_depth",
        "task_type": "multi_hop",
        "skills": ["reference_resolution", "depth_front_behind"],
        "band": "intermediate",
        "score": 0.5,
        "constraints": 2,
        "operations": ["locate_by_description", "compare_depth"],
    },
    {
        "kind": "order_all",
        "make_question": lambda: ordering_question("hard", "order_all", "left_to_right", [0, 2, 1]),
        "answer_type": "ordered",
        "frame": "image_plane",
        "task_type": "ordering",
        "skills": ["global_ordering", "ordering_horizontal"],
        "band": "compositional",
        "score": 0.75,
        "constraints": 2,
        "operations": ["locate", "order_x"],
    },
    {
        "kind": "order_all_depth",
        "make_question": lambda: ordering_question("hard", "order_all", "near_to_far", [0, 1, 2]),
        "expected_kind": "order_all",
        "answer_type": "ordered",
        "frame": "scene_depth",
        "task_type": "ordering",
        "skills": ["global_ordering", "ordering_depth"],
        "band": "compositional",
        "score": 0.75,
        "constraints": 2,
        "operations": ["locate", "order_depth"],
    },
    {
        "kind": "order_subset",
        "make_question": lambda: ordering_question("hard", "order_subset", "right_to_left", [1, 2, 0]),
        "answer_type": "ordered",
        "frame": "image_plane",
        "task_type": "ordering",
        "skills": ["subset_ordering", "ordering_horizontal"],
        "band": "intermediate",
        "score": 0.5,
        "constraints": 2,
        "operations": ["locate", "order_x"],
    },
    {
        "kind": "both_axes",
        "make_question": lambda: both_axes_question("hard", "left", "front", 0, 1),
        "answer_type": "set",
        "frame": "mixed",
        "task_type": "logical_composition",
        "skills": ["two_axis_comparison", "direction_left_right", "depth_front_behind"],
        "band": "intermediate",
        "score": 0.5,
        "constraints": 2,
        "operations": ["locate", "compare_x", "compare_depth"],
    },
]


@pytest.mark.parametrize("case", MAPPING_CASES, ids=[case["kind"] for case in MAPPING_CASES])
def test_question_type_maps_to_unified_fields(case: dict) -> None:
    """Each published question type fills answer_type/frame/task_type/skills/difficulty from the contract."""
    rendered = record([case["make_question"]()])
    rows = build_qa_rows(rendered)
    assert len(rows) == 1
    row = rows[0]
    validate_qa_row(row)
    assert row["answer_type"] == case["answer_type"]
    assert row["reference_frame"] == case["frame"]
    assert row["task_type"] == case["task_type"]
    assert json.loads(row["spatial_skills_json"]) == case["skills"]
    assert row["structural_difficulty"] == case["band"]
    assert row["structural_score"] == case["score"]
    assert row["structural_constraints"] == case["constraints"]
    assert json.loads(row["reasoning_operations_json"]) == case["operations"]
    answer = json.loads(row["answer_symbolic"])
    assert answer["kind"] == case["answer_type"]
    program = json.loads(row["reasoning_program"])
    assert program["kind"] == case.get("expected_kind", case["kind"])
    assert program["frame"] == case["frame"]
    assert program["answer"] == answer
    assert row["ground_truth_method"] == "deterministic_scene_geometry"
    assert row["confidence_tier"] == "exact"
    assert row["empirical_difficulty"] is None
    assert json.loads(row["quality_tags_json"]) == ["deterministic_geometry", "scene_level:easy"]
    if case["kind"] == "both_axes":
        assert answer["frame"] == "mixed"
        assert program["axis"] is None
        assert [item["symbolic"] for item in answer["items"]] == ["image_plane:left", "scene_depth:front"]
        assert [item["label_th"] for item in answer["items"]] == ["ซ้าย", "หน้า"]
        entities = json.loads(row["answer_entities_json"])
        assert entities["subject"]["symbolic"] == "obj:0" and entities["reference"]["symbolic"] == "obj:1"
    elif case["answer_type"] == "ordered":
        assert answer["direction"] in ORDER_PHRASE
        assert len(answer["items"]) >= 2
        assert program["axis"] in ("x", "depth")
        entities = json.loads(row["answer_entities_json"])["items"]
        assert [item["symbolic"] for item in entities] == [item["symbolic"] for item in answer["items"]]
    else:
        assert program["axis"] == ("x" if case["frame"] == "image_plane" else "depth")
        assert isinstance(program["subject"], int) and isinstance(program["reference"], int)


# --- 3. Geometry re-derivation on synthetic shards -------------------------------------------------------


def test_geometry_rederivation_accepts_valid_relations_orderings_and_both_axes(tmp_path: Path) -> None:
    """A valid left/right, front/behind, ordering and both_axes row is clean when read from a shard."""
    cases = [
        relation_question("easy", "pair_lr", "left", 0, 1),
        relation_question("easy", "pair_lr", "right", 1, 0),
        relation_question("easy", "pair_fb", "front", 0, 2),
        relation_question("easy", "pair_fb", "behind", 2, 1),
        ordering_question("hard", "order_all", "left_to_right", [0, 2, 1]),
        ordering_question("hard", "order_all", "right_to_left", [1, 2, 0]),
        ordering_question("hard", "order_all", "near_to_far", [0, 1, 2]),
        ordering_question("hard", "order_all", "far_to_near", [2, 1, 0]),
        both_axes_question("hard", "left", "front", 0, 1),
    ]
    indices = train_indices(len(cases))
    records = []
    for index, question in zip(indices, cases, strict=True):
        easy = question if question["slot"] == "easy" else relation_question("easy", "pair_lr", "left", 0, 1)
        hard = (
            question
            if question["slot"] == "hard"
            else ordering_question("hard", "order_all", "left_to_right", [0, 2, 1])
        )
        records.append(record([easy, hard], index=index, image_size=(512, 512)))
    path = write_shard(tmp_path, records)
    read = read_records(path)
    assert len(read) == len(records)
    for rendered in read.values():
        assert rendered.problems == [], rendered.problems
        assert (rendered.split, rendered.source_split) == ("train", "train")
        assert (rendered.width, rendered.height) == (512, 512)
        assert len(rendered.questions) == 2
        assert rendered.scene["id"] == rendered.source_image_id


def test_geometry_rederivation_reports_wrong_relation_and_wrong_order(tmp_path: Path) -> None:
    """A part whose relation label or ordering chain contradicts the scene geometry is quarantined."""
    indices = train_indices(2)
    wrong_relation = relation_question("hard", "pair_lr", "right", 0, 1)
    wrong_order = ordering_question("hard", "order_all", "left_to_right", [1, 2, 0])
    records = [
        record(
            [relation_question("easy", "pair_lr", "left", 0, 1), wrong_relation],
            index=indices[0],
            image_size=(512, 512),
        ),
        record(
            [relation_question("easy", "pair_lr", "left", 0, 1), wrong_order],
            index=indices[1],
            image_size=(512, 512),
        ),
    ]
    read = read_records(write_shard(tmp_path, records))
    relation_record = read[records[0].source_image_id]
    order_record = read[records[1].source_image_id]
    assert problem_codes(relation_record) == {"relation_geometry_mismatch"}
    assert problem_codes(order_record) == {"ordering_geometry_mismatch"}


def test_geometry_rederivation_reports_wrong_both_axes_part(tmp_path: Path) -> None:
    """Both_axes checks both parts: the left/right part is fine but the front/behind claim is contradicted."""
    index = train_indices(1)[0]
    wrong = both_axes_question("hard", "left", "front", 2, 1)
    wrong["answer_parts"][1] = relation_part("front", 2, 1)
    rendered = record([relation_question("easy", "pair_lr", "left", 0, 1), wrong], index=index, image_size=(512, 512))
    read = read_records(write_shard(tmp_path, [rendered]))
    problems = read[rendered.source_image_id].problems
    assert {problem.code for problem in problems} == {"relation_geometry_mismatch"}
    assert "geometry says behind" in " ".join(problem.detail for problem in problems)


def test_separation_violation_is_reported_from_the_scene_geometry(tmp_path: Path) -> None:
    """A scene whose two objects are closer than the card's depth floor is reported, not silently accepted."""
    index = train_indices(1)[0]
    rendered_scene = scene(index=index)
    rendered_scene["objects"][2]["depth"] = 5.1
    rendered_scene["objects"][2]["pixel"] = [220.0, 320.0]
    rendered = record(
        valid_question_pair(),
        index=index,
        image_size=(512, 512),
        scene_override=rendered_scene,
    )
    read = read_records(write_shard(tmp_path, [rendered]))
    rendered = read[rendered.source_image_id]
    assert {problem.code for problem in rendered.problems} == {"separation_violation"}
    assert "0.1" in rendered.problems[0].detail


def test_split_filename_is_checked_against_the_index_rule(tmp_path: Path) -> None:
    """A train-index row inside a validation-named shard keeps the file split and reports split_rule_mismatch."""
    index = train_indices(1)[0]
    rendered = record(valid_question_pair(), index=index, image_size=(512, 512))
    path = write_shard(tmp_path, [rendered], name="validation-synthetic-00000.parquet")
    read = read_records(path)
    result = read[rendered.source_image_id]
    assert (result.split, result.source_split) == ("val", "validation")
    assert problem_codes(result) == {"split_rule_mismatch"}
    assert SOURCE_SPLIT_BY_FILENAME["validation"] == "val"
    hinted = next(iter(read_rendered_shard(path, split_hint="val")))
    assert (hinted.split, hinted.source_split) == ("val", "validation")


# --- 4. Gold answer text ---------------------------------------------------------------------------------


def test_gold_answer_text_mismatch_is_reported(tmp_path: Path) -> None:
    """Correct gold answers pass; a swapped relation bracket or a wrong ordering suffix reports the code."""
    indices = train_indices(3)
    swapped_bracket = relation_question("easy", "pair_lr", "left", 0, 1)
    swapped_bracket["answer_th"] = f"{NAMES[0]} -> {NAMES[1]} ({NAMES[1]} อยู่ทางซ้ายของ {NAMES[0]})"
    wrong_suffix = ordering_question("hard", "order_all", "left_to_right", [0, 2, 1])
    wrong_suffix["answer_th"] = f"{NAMES[0]} -> {NAMES[2]} -> {NAMES[1]} (เรียงจากขวาไปซ้าย)"
    wrong_arrow = relation_question("easy", "pair_lr", "right", 1, 0)
    wrong_arrow["answer_th"] = f"{NAMES[1]} -> {NAMES[0]} ({NAMES[1]} อยู่ทางขวาของ {NAMES[0]})"
    records = [
        record(
            [swapped_bracket, ordering_question("hard", "order_all", "left_to_right", [0, 2, 1])],
            index=indices[0],
            image_size=(512, 512),
        ),
        record(
            [relation_question("easy", "pair_lr", "left", 0, 1), wrong_suffix],
            index=indices[1],
            image_size=(512, 512),
        ),
        record(
            [wrong_arrow, ordering_question("hard", "order_all", "left_to_right", [0, 2, 1])],
            index=indices[2],
            image_size=(512, 512),
        ),
    ]
    read = read_records(write_shard(tmp_path, records))
    for rendered in records:
        result = read[rendered.source_image_id]
        assert problem_codes(result) == {"answer_text_mismatch"}


# --- 5. Malformed answer parts ---------------------------------------------------------------------------


def test_parse_answer_parts_rejects_malformed_parts() -> None:
    """The parser rejects a malformed part shape; scene-dependent chain/name checks live in recompute_answer."""
    valid = relation_part("left", 0, 1)
    assert parse_answer_parts(json.dumps([valid])) == [valid]
    malformed = [
        "not json",
        json.dumps({"objects": [NAMES[0]]}),
        json.dumps([{**valid, "relation": "diagonal"}]),
        json.dumps([{**valid, "chain": [0]}]),
        json.dumps([{**valid, "chain": [-1, 1]}]),
        json.dumps([{"objects": [NAMES[0], NAMES[1]], "chain": [0, 1], "relation": "left"}]),
        json.dumps([{**valid, "subject": 0, "object": 0}]),
        json.dumps([{**valid, "chain": [0, 1], "subject": 0, "object": 2}]),
    ]
    for raw in malformed:
        with pytest.raises(ContractError):
            parse_answer_parts(raw)


def test_recompute_answer_rejects_out_of_range_index_and_name_mismatch() -> None:
    """The scene-aware re-derivation is what rejects an out-of-range chain index or a mismatched object name."""
    rendered_scene = scene()
    out_of_range = {"objects": [NAMES[0], NAMES[1]], "chain": [0, 9], "relation": "left", "subject": 0, "object": 9}
    with pytest.raises(ContractError, match="outside"):
        recompute_answer(rendered_scene, "pair_lr", [out_of_range])
    name_mismatch = {
        "objects": [NAMES[0], "วัตถุผิดชื่อ"],
        "chain": [0, 1],
        "relation": "left",
        "subject": 0,
        "object": 1,
    }
    with pytest.raises(ContractError, match="scene object"):
        recompute_answer(rendered_scene, "pair_lr", [name_mismatch])
    ordering_as_relation = {"objects": [NAMES[0], NAMES[2]], "chain": [0, 2], "relation": "left_to_right"}
    with pytest.raises(ContractError, match="needs a relation part"):
        recompute_answer(rendered_scene, "two_hop", [ordering_as_relation])


def test_build_qa_rows_leaves_out_underivable_slots_of_a_quarantined_record() -> None:
    """The build calls the QA builder before it checks problems, so a quarantined record must not crash it."""
    broken_question = relation_question("easy", "pair_lr", "left", 0, 1)
    broken_question["answer_parts"] = []
    quarantined = replace(
        record([broken_question, ordering_question("hard", "order_all", "left_to_right", [0, 2, 1])]),
        problems=[RenderedProblem("answer_parts_invalid", "synthetic")],
    )
    rows = build_qa_rows(quarantined)
    assert len(rows) == 1
    validate_qa_row(rows[0])
    with pytest.raises(ContractError, match="no parseable answer parts"):
        build_qa_rows(record([broken_question]))


# --- 6. Real published sample ----------------------------------------------------------------------------


def test_real_sample_first_200_rows_validate_and_build() -> None:
    """The published shard's first 200 rows carry no problems and map to valid, namespaced rows."""
    if not SAMPLE_SHARD.is_file():
        pytest.skip(f"published sample {SAMPLE_SHARD} is not available")
    records = list(islice(read_rendered_shard(SAMPLE_SHARD), 200))
    assert len(records) == 200
    code_counts = Counter(problem.code for rendered in records for problem in rendered.problems)
    problem_rows = sum(1 for rendered in records if rendered.problems)
    rate = problem_rows / len(records)
    assert rate <= 0.01, f"problem rate {rate:.1%} on the published sample: {code_counts}"
    assert problem_rows == 0, f"unexpected problems on the published sample: {code_counts}"

    image_rows = [build_image_row(rendered) for rendered in records]
    qa_rows = [row for rendered in records for row in build_qa_rows(rendered)]
    scene_rows = [build_scene_row(rendered) for rendered in records]
    assert len(image_rows) == 200 and len(qa_rows) == 400 and len(scene_rows) == 200
    assert len({row["question_id"] for row in qa_rows}) == 400
    assert len({row["image_id"] for row in image_rows}) == 200
    for rendered in records:
        assert rendered.split == "train" and rendered.source_split == "train"
        assert (rendered.width, rendered.height) == (512, 512)
    for row in image_rows:
        validate_image_row(row)
        assert row["sha256"] == hashlib.sha256(row["image"]["bytes"]).hexdigest()
        assert re.fullmatch(r"[0-9a-f]{16}", row["dhash"])
        assert row["image_id"] == f"rendered:{row['source_image_id']}"
        assert row["image_format"] == "png"
    image_ids = {row["image_id"] for row in image_rows}
    for row in qa_rows:
        validate_qa_row(row)
        assert row["image_id"] in image_ids
        assert row["question_id"].startswith("rendered:")
        assert row["answer_type"] in {"direction", "ordered", "set"}
        assert json.loads(row["answer_symbolic"])["kind"] == row["answer_type"]
    for row in scene_rows:
        validate_scene_row(row)
        assert row["scene_id"].endswith(":scene")
        assert row["image_id"] in image_ids
    per_image = Counter(row["image_id"] for row in qa_rows)
    assert set(per_image.values()) == {2}
