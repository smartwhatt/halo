"""Tests for the frozen real-image source adapter of the unified dataset.

The synthetic rows pin the program re-execution rules, the canonical column mapping and the
image-row builder; the real-data tests run the same checks over the pinned snapshot when it
is staged locally (``/tmp/realmeta`` or ``data_store/sources/real``) and skip otherwise.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image, ImageOps

from thai_spatial.data.filtering.validation import dhash64
from thai_spatial.data.unified import contract, real_source
from thai_spatial.data.unified.real_source import (
    SOURCE_REPO,
    SOURCE_REVISION,
    RealImage,
    build_image_row,
    build_qa_row,
    dhash_hex,
    execute_program,
    program_agreement,
    read_audit_table,
    read_image_shard,
    read_qa_table,
    summarize_program_agreement,
)
from thai_spatial.paths import PROJECT_ROOT

TIMESTAMP = "2026-12-09T00:00:00Z"
REAL_DATA_ROOT = PROJECT_ROOT / "data_store" / "sources" / "real"
QA_TABLE = Path("/tmp/realmeta/qa/train-00000-of-00001.parquet")
AUDIT_TABLE = Path("/tmp/realmeta/audit/excluded_symbolic_invalid.parquet")
IMAGES_DIR = REAL_DATA_ROOT / "images"

#: The frozen partition's row counts; a changed revision must fail loudly, not pass by ratio.
REAL_QA_ROWS = 30_340
REAL_AUDIT_ROWS = 34


# --- Synthetic fixtures -----------------------------------------------------------------------------


def _objects() -> list[dict]:
    """Four Thai-labelled objects laid out on a diagonal; normalized boxes, y down."""
    return [
        {"id": "o1", "label_th": "ถ้วย", "bbox": [0.10, 0.10, 0.25, 0.30]},
        {"id": "o2", "label_th": "จาน", "bbox": [0.40, 0.20, 0.55, 0.40]},
        {"id": "o3", "label_th": "แก้ว", "bbox": [0.70, 0.30, 0.85, 0.55]},
        {"id": "o4", "label_th": "ช้อน", "bbox": [0.20, 0.70, 0.30, 0.90]},
    ]


def _synthetic_qa(*, program: dict, objects: list[dict], symbolic_type: str, value: object, label_th=None) -> dict:
    """The source-QA fields the program checks read."""
    return {
        "qa_id": "qa_synthetic",
        "symbolic_type": symbolic_type,
        "symbolic_value_json": json.dumps(value, ensure_ascii=False),
        "symbolic_label_th": label_th,
        "program_json": json.dumps(program, ensure_ascii=False),
        "objects_json": json.dumps(objects, ensure_ascii=False),
    }


def _canonical_image_row() -> dict:
    """The canonical image columns ``build_qa_row`` binds a question to."""
    return {
        "image_id": "real:img_synthetic",
        "domain": "thai_real",
        "scene_group_id": "real:nd_synthetic",
    }


def _source_qa(
    *,
    program: dict,
    symbolic_type: str,
    value: object,
    label_th: str | None = None,
    band: str = "compositional",
) -> dict:
    """A complete raw source QA row for ``build_qa_row`` tests."""
    return {
        **_synthetic_qa(
            program=program, objects=_objects(), symbolic_type=symbolic_type, value=value, label_th=label_th
        ),
        "image_id": "img_synthetic",
        "split": "val",
        "question_th": "คำถามทดสอบ",
        "answer_th": "คำตอบทดสอบ",
        "symbolic_legacy": json.dumps("legacy"),
        "symbolic_surfaces_json": "{}",
        "program_text": "synthetic program",
        "verification_json": json.dumps({"status": "llm_verified", "valid": True}),
        "structural_difficulty_json": json.dumps(
            {
                "band": band,
                "score": 0.7,
                "object_count": 4,
                "spatial_constraint_count": 2,
                "reference_count": 2,
                "reasoning_operations": ["locate"],
                "axis_count": 1,
            }
        ),
        "reasoning_operations_json": json.dumps(["locate", "compare_x"]),
        "grounding_confidence_mean": 0.9,
        "grounding_confidence_min": 0.8,
        "heuristic_confidence": 0.85,
        "heuristic_confidence_tier": "high",
        "contract_status": "ok",
        "heuristic_high_confidence": True,
        "elementary_balanced": False,
        "compositional": True,
        "tier_b_ablation": True,
    }


def _gradient_png(width: int = 8, height: int = 8) -> bytes:
    """A small PNG with horizontal gradient so its difference hash is not all zeros."""
    image = Image.new("RGB", (width, height))
    image.putdata([((index * 37) % 256, (index * 91) % 256, (index * 53) % 256) for index in range(width * height)])
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _raw_image_row(payload: bytes | None = None, **overrides) -> dict:
    """A complete raw source image row whose recorded hash and size match ``payload``."""
    image_bytes = _gradient_png() if payload is None else payload
    try:
        with Image.open(io.BytesIO(image_bytes)) as probe:
            width, height = probe.size
    except (OSError, ValueError):
        width, height = 8, 8
    row = {
        "image_id": f"img_{hashlib.sha256(image_bytes).hexdigest()[:16]}",
        "sha256": hashlib.sha256(image_bytes).hexdigest(),
        "width": width,
        "height": height,
        "source": "wikimedia_commons",
        "domain": "thai_real",
        "source_key": "File:Synthetic.png",
        "source_url": "https://example.org/file",
        "file_url": "https://example.org/file.png",
        "license_id": "cc-by-4.0",
        "license_name": "Creative Commons Attribution 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "license_decision": "allow",
        "attribution_text": "Example Author, CC BY 4.0",
        "author": "Example Author",
        "credit": "Own work",
        "source_page_url": "https://example.org/page",
        "geo_json": json.dumps({"country_code": "TH", "latitude": 13.5, "longitude": 100.6}),
        "provenance_json": json.dumps({"retrieved_at": TIMESTAMP, "pipeline_version": "0.1.0"}),
        "thai_label": "thai",
        "thai_evidence_json": json.dumps(["category names Thailand"]),
        "near_duplicate_group": "nd_synthetic",
        "categories_json": json.dumps(["Synthetic"]),
        "image": {"bytes": image_bytes, "path": ""},
    }
    row.update(overrides)
    return row


def _write_image_shard(path: Path, rows: list[dict]) -> None:
    """Write a raw source image shard with the columns ``read_image_shard`` requires."""
    pq.write_table(pa.Table.from_pylist(rows), path)


# --- Program re-execution ---------------------------------------------------------------------------


def test_execute_program_rederives_every_program_kind() -> None:
    """Each program kind re-derives the stored answer from the grounding boxes alone."""
    objects = _objects()
    cases = (
        (
            {
                "kind": "relation",
                "axis": "x",
                "subject": "o1",
                "reference": "o3",
                "predicate": "left_of",
                "answer": "left",
            },
            "direction",
            "left",
            None,
            {"kind": "relation", "axis": "x", "answer": "left"},
        ),
        (
            {
                "kind": "relation",
                "axis": "y",
                "subject": "o4",
                "reference": "o1",
                "predicate": "below",
                "answer": "below",
            },
            "direction",
            "below",
            None,
            {"kind": "relation", "axis": "y", "answer": "below"},
        ),
        (
            {"kind": "between", "axis": "x", "anchor_a": "o1", "subject": "o2", "anchor_b": "o3", "answer": "จาน"},
            "label",
            "o2",
            "จาน",
            {"kind": "between", "axis": "x", "answer": "o2"},
        ),
        (
            {"kind": "between", "axis": "y", "anchor_a": "o1", "subject": "o2", "anchor_b": "o4", "answer": "จาน"},
            "label",
            "o2",
            "จาน",
            {"kind": "between", "axis": "y", "answer": "o2"},
        ),
        (
            {"kind": "size", "subject": "o3", "reference": "o1", "answer": "yes"},
            "boolean",
            True,
            None,
            {"kind": "size", "answer": True},
        ),
        (
            {"kind": "size", "subject": "o1", "reference": "o3", "answer": "no"},
            "boolean",
            False,
            None,
            {"kind": "size", "answer": False},
        ),
        (
            {
                "kind": "ordering",
                "axis": "y",
                "objects": ["o3", "o1", "o4", "o2"],
                "answer": ["ถ้วย", "จาน", "แก้ว", "ช้อน"],
            },
            "ordered",
            ["o1", "o2", "o3", "o4"],
            None,
            {"kind": "ordering", "axis": "y", "answer": ["o1", "o2", "o3", "o4"]},
        ),
        (
            {
                "kind": "ordering",
                "axis": "x",
                "objects": ["o3", "o4", "o1", "o2"],
                "answer": ["ถ้วย", "ช้อน", "จาน", "แก้ว"],
            },
            "ordered",
            ["o1", "o4", "o2", "o3"],
            None,
            {"kind": "ordering", "axis": "x", "answer": ["o1", "o4", "o2", "o3"]},
        ),
    )
    for program, symbolic_type, value, label_th, expected in cases:
        qa = _synthetic_qa(
            program=program, objects=objects, symbolic_type=symbolic_type, value=value, label_th=label_th
        )
        assert execute_program(qa) == expected
        assert program_agreement(qa) is None, f"{expected} should agree with the stored answer"


def test_program_agreement_flags_disagreeing_answers() -> None:
    """A stored answer the boxes contradict is a program_disagreement naming both answers."""
    objects = _objects()
    cases = (
        (
            {
                "kind": "relation",
                "axis": "x",
                "subject": "o3",
                "reference": "o1",
                "predicate": "right_of",
                "answer": "left",
            },
            "direction",
            "left",
            None,
            "re-derived 'right'",
        ),
        (
            {"kind": "between", "axis": "x", "anchor_a": "o1", "subject": "o3", "anchor_b": "o2", "answer": "แก้ว"},
            "label",
            "o3",
            "แก้ว",
            "not strictly between",
        ),
        (
            {"kind": "between", "axis": "x", "anchor_a": "o1", "subject": "o2", "anchor_b": "o3", "answer": "จาน"},
            "label",
            "o2",
            "ถ้วย",
            "stored Thai label",
        ),
        (
            {"kind": "size", "subject": "o1", "reference": "o3", "answer": "yes"},
            "boolean",
            True,
            None,
            "re-derived False",
        ),
        (
            {
                "kind": "ordering",
                "axis": "y",
                "objects": ["o3", "o1", "o4", "o2"],
                "answer": ["ถ้วยกาแฟ", "จาน", "แก้ว", "ช้อน"],
            },
            "ordered",
            ["o4", "o3", "o2", "o1"],
            None,
            "re-derived order",
        ),
    )
    for program, symbolic_type, value, label_th, detail in cases:
        qa = _synthetic_qa(
            program=program, objects=objects, symbolic_type=symbolic_type, value=value, label_th=label_th
        )
        problem = program_agreement(qa)
        assert problem is not None
        assert problem.code == "program_disagreement"
        assert detail in problem.detail
        assert execute_program(qa) is not None, "the program still executes; only the stored answer disagrees"


def test_program_agreement_flags_unusable_programs_and_answers() -> None:
    """Missing ids, malformed boxes, unknown kinds and wrong answer shapes get their own codes."""
    objects = _objects()
    between = {"kind": "between", "axis": "x", "anchor_a": "o1", "subject": "o2", "anchor_b": "o3", "answer": "จาน"}
    program_cases = (
        (
            {"kind": "reflection", "axis": "x", "subject": "o1", "answer": "left"},
            "direction",
            "left",
            None,
            "program_not_executable",
            "program kind",
        ),
        (
            {"kind": "relation", "axis": "x", "subject": "o9", "reference": "o3", "answer": "left"},
            "direction",
            "left",
            None,
            "program_not_executable",
            "'o9'",
        ),
        (
            {"kind": "relation", "axis": "z", "subject": "o1", "reference": "o3", "answer": "left"},
            "direction",
            "left",
            None,
            "program_not_executable",
            "axis 'z'",
        ),
    )
    for program, symbolic_type, value, label_th, code, detail in program_cases:
        qa = _synthetic_qa(
            program=program, objects=objects, symbolic_type=symbolic_type, value=value, label_th=label_th
        )
        problem = program_agreement(qa)
        assert problem is not None and problem.code == code
        assert detail in problem.detail
    malformed = _objects()
    malformed[1]["bbox"] = [0.5, 0.2, 0.4, 0.4]
    problem = program_agreement(_synthetic_qa(program=between, objects=malformed, symbolic_type="label", value="o2",
                                             label_th="จาน"))
    assert problem is not None and problem.code == "program_not_executable"
    assert "malformed bbox" in problem.detail
    symbolic_cases = (
        (between, "label", "o2", None, "label answer has no symbolic_label_th"),
        (between, "label", 2, "จาน", "is not a symbolic object id"),
        (between, "ordered", "o2", "จาน", "does not match program kind"),
        (
            {"kind": "size", "subject": "o1", "reference": "o3", "answer": "yes"},
            "boolean",
            "yes",
            None,
            "is not a JSON boolean",
        ),
        (
            {"kind": "relation", "axis": "x", "subject": "o1", "reference": "o3", "answer": "left"},
            "direction",
            "north",
            None,
            "is not one of",
        ),
    )
    for program, symbolic_type, value, label_th, detail in symbolic_cases:
        qa = _synthetic_qa(
            program=program, objects=objects, symbolic_type=symbolic_type, value=value, label_th=label_th
        )
        problem = program_agreement(qa)
        assert problem is not None and problem.code == "symbolic_invalid"
        assert detail in problem.detail


# --- Canonical QA row mapping -----------------------------------------------------------------------


_MAPPING_CASES = (
    {
        "id": "relation-x",
        "program": {"kind": "relation", "axis": "x", "subject": "o1", "reference": "o3", "predicate": "left_of",
                    "answer": "left"},
        "symbolic_type": "direction",
        "value": "left",
        "label_th": None,
        "answer_type": "direction",
        "task_type": "relative_position",
        "skills": ["direction_left_right"],
        "band": "elementary",
    },
    {
        "id": "relation-y",
        "program": {"kind": "relation", "axis": "y", "subject": "o4", "reference": "o1", "predicate": "below",
                    "answer": "below"},
        "symbolic_type": "direction",
        "value": "below",
        "label_th": None,
        "answer_type": "direction",
        "task_type": "relative_position",
        "skills": ["direction_above_below"],
        "band": "intermediate",
    },
    {
        "id": "between-x",
        "program": {"kind": "between", "axis": "x", "anchor_a": "o1", "subject": "o2", "anchor_b": "o3",
                    "answer": "จาน"},
        "symbolic_type": "label",
        "value": "o2",
        "label_th": "จาน",
        "answer_type": "label",
        "task_type": "logical_composition",
        "skills": ["between_horizontal"],
        "band": "compositional",
    },
    {
        "id": "between-y",
        "program": {"kind": "between", "axis": "y", "anchor_a": "o1", "subject": "o2", "anchor_b": "o4",
                    "answer": "จาน"},
        "symbolic_type": "label",
        "value": "o2",
        "label_th": "จาน",
        "answer_type": "label",
        "task_type": "logical_composition",
        "skills": ["between_vertical"],
        "band": "compositional",
    },
    {
        "id": "size",
        "program": {"kind": "size", "subject": "o3", "reference": "o1", "answer": "yes"},
        "symbolic_type": "boolean",
        "value": True,
        "label_th": None,
        "answer_type": "boolean",
        "task_type": "comparison",
        "skills": ["apparent_size_comparison"],
        "band": "intermediate",
    },
    {
        "id": "ordering-x",
        "program": {"kind": "ordering", "axis": "x", "objects": ["o3", "o4", "o1", "o2"],
                    "answer": ["ถ้วย", "ช้อน", "จาน", "แก้ว"]},
        "symbolic_type": "ordered",
        "value": ["o1", "o4", "o2", "o3"],
        "label_th": None,
        "answer_type": "ordered",
        "task_type": "ordering",
        "skills": ["ordering_horizontal"],
        "band": "compositional",
    },
    {
        "id": "ordering-y",
        "program": {"kind": "ordering", "axis": "y", "objects": ["o3", "o1", "o4", "o2"],
                    "answer": ["ถ้วย", "จาน", "แก้ว", "ช้อน"]},
        "symbolic_type": "ordered",
        "value": ["o1", "o2", "o3", "o4"],
        "label_th": None,
        "answer_type": "ordered",
        "task_type": "ordering",
        "skills": ["ordering_vertical"],
        "band": "compositional",
    },
)


@pytest.mark.parametrize("case", _MAPPING_CASES, ids=[case["id"] for case in _MAPPING_CASES])
def test_symbolic_types_map_to_canonical_columns(case: dict) -> None:
    """Every program kind and axis maps to its answer type, task type, frame, skills and band."""
    qa = _source_qa(
        program=case["program"],
        symbolic_type=case["symbolic_type"],
        value=case["value"],
        label_th=case["label_th"],
        band=case["band"],
    )
    row = build_qa_row(qa, image_row=_canonical_image_row())
    contract.validate_qa_row(row)
    assert row["question_id"] == "real:qa_synthetic"
    assert row["source"] == "real"
    assert row["image_id"] == "real:img_synthetic"
    assert row["domain"] == "thai_real"
    assert row["scene_group_id"] == "real:nd_synthetic"
    assert row["split"] == row["source_split"] == "val"
    assert row["answer_type"] == case["answer_type"]
    assert row["task_type"] == case["task_type"]
    assert row["reference_frame"] == "image_plane"
    assert json.loads(row["spatial_skills_json"]) == case["skills"]
    assert row["structural_difficulty"] == case["band"]
    assert row["structural_constraints"] == 2
    assert row["structural_score"] == 0.7
    assert row["empirical_difficulty"] is None
    assert row["ground_truth_method"] == "automated_vlm_verification_tier_b"
    assert row["confidence_tier"] == "high"
    assert row["instruction_th"] is None and row["reasoning_trace_th"] is None
    assert row["reasoning_program"] == json.dumps(case["program"], ensure_ascii=False, sort_keys=True)
    assert row["reasoning_program_text"] == "synthetic program"
    assert json.loads(row["reasoning_operations_json"]) == ["locate", "compare_x"]
    assert json.loads(row["quality_tags_json"]) == [
        "heuristic_high_confidence",
        "tier_b_ablation",
        "compositional",
        "not_human_verified",
    ]
    provenance = json.loads(row["provenance_json"])
    assert provenance["source_repo"] == SOURCE_REPO
    assert provenance["source_revision"] == SOURCE_REVISION
    assert provenance["source_qa_id"] == "qa_synthetic"
    assert provenance["source_image_id"] == "img_synthetic"
    assert provenance["heuristic_confidence"] == 0.85
    metadata = json.loads(row["source_metadata_json"])
    assert metadata["symbolic_type"] == case["symbolic_type"]
    assert metadata["symbolic_value"] == case["value"]
    assert metadata["objects"] == _objects()
    assert metadata["program"] == case["program"]
    assert metadata["subsets"] == {
        "heuristic_high_confidence": True,
        "tier_b_ablation": True,
        "elementary_balanced": False,
        "compositional": True,
    }
    assert metadata["contract_status"] == "ok"
    answer = json.loads(row["answer_symbolic"])
    assert answer["kind"] == case["answer_type"]
    entities = json.loads(row["answer_entities_json"])
    labels = {item["id"]: item["label_th"] for item in _objects()}

    def object_entity(object_id: str) -> dict:
        return {"symbolic": object_id, "label_th": labels[object_id]}

    if case["symbolic_type"] == "direction":
        axis = case["program"]["axis"]
        assert answer["value"] == case["value"]
        assert answer["frame"] == "image_plane" and answer["axis"] == axis
        assert answer["subject"] == object_entity(case["program"]["subject"])
        assert answer["reference"] == object_entity(case["program"]["reference"])
        assert entities == {"subject": answer["subject"], "reference": answer["reference"]}
    elif case["symbolic_type"] == "label":
        assert answer["value"] == "o2" and answer["label_th"] == "จาน"
        assert answer["subject"] == {"symbolic": "o2", "label_th": "จาน"}
        assert [anchor["symbolic"] for anchor in answer["anchors"]] == [
            case["program"]["anchor_a"],
            case["program"]["anchor_b"],
        ]
        assert entities == {"subject": answer["subject"], "anchors": answer["anchors"]}
    elif case["symbolic_type"] == "boolean":
        assert answer["value"] is True
        assert answer["subject"] == object_entity(case["program"]["subject"])
        assert answer["reference"] == object_entity(case["program"]["reference"])
        assert entities == {"subject": answer["subject"], "reference": answer["reference"]}
    else:
        assert answer["axis"] == case["program"]["axis"]
        assert [item["symbolic"] for item in answer["items"]] == case["value"]
        assert [item["label_th"] for item in answer["items"]] == case["program"]["answer"]
        assert entities == {"items": answer["items"]}


def test_build_qa_row_rejects_a_mismatched_image_binding() -> None:
    """A question must be bound to the canonical image row of its own source image."""
    qa = _source_qa(
        program={"kind": "size", "subject": "o3", "reference": "o1", "answer": "yes"},
        symbolic_type="boolean",
        value=True,
    )
    with pytest.raises(ValueError, match="bound to image row"):
        build_qa_row(qa, image_row={**_canonical_image_row(), "image_id": "real:img_other"})


# --- Canonical image row mapping --------------------------------------------------------------------


def test_image_row_builder_validates_hashes_and_hashes_the_pixels() -> None:
    """A synthetic 8x8 PNG maps to a valid image row with its hash, size and 16-hex dhash."""
    png = _gradient_png()
    raw = _raw_image_row(png)
    row = build_image_row(raw, split="train", source_split="train")
    contract.validate_image_row(row)
    assert row["image_id"] == f"real:{raw['image_id']}"
    assert row["source"] == "real"
    assert row["source_image_id"] == raw["image_id"]
    assert row["domain"] == "thai_real"
    assert row["scene_group_id"] == "real:nd_synthetic"
    assert row["split"] == row["source_split"] == "train"
    assert row["sha256"] == hashlib.sha256(png).hexdigest()
    assert (row["width"], row["height"]) == (8, 8)
    assert row["image_format"] == "png"
    assert re.fullmatch(r"[0-9a-f]{16}", row["dhash"])
    assert row["dhash"] == dhash_hex(png)
    with Image.open(io.BytesIO(png)) as probe:
        probe.load()
        oriented = ImageOps.exif_transpose(probe)
    assert row["dhash"] == dhash64(oriented), "the canonical hash matches the project's difference hash"
    assert row["image"] == {"bytes": png, "path": ""}
    assert row["license_id"] == "cc-by-4.0" and row["license_decision"] == "allow"
    assert row["attribution_text"] == "Example Author, CC BY 4.0"
    provenance = json.loads(row["provenance_json"])
    assert provenance == {
        "source_repo": SOURCE_REPO,
        "source_revision": SOURCE_REVISION,
        "source_image_id": raw["image_id"],
        "source": "wikimedia_commons",
        "retrieved_at": TIMESTAMP,
    }
    metadata = json.loads(row["source_metadata_json"])
    assert metadata["geo"]["country_code"] == "TH"
    assert metadata["provenance"]["pipeline_version"] == "0.1.0"
    assert metadata["thai_label"] == "thai"
    assert metadata["thai_evidence"] == ["category names Thailand"]
    assert metadata["categories"] == ["Synthetic"]
    assert metadata["near_duplicate_group"] == "nd_synthetic"
    assert metadata["license_decision"] == "allow"


def test_image_row_builder_resolves_domain_split_and_scene_group() -> None:
    """Unassigned images, non-canonical domains and missing near-duplicate groups have defined fallbacks."""
    raw = _raw_image_row()
    unassigned = build_image_row(raw, split=None, source_split=None)
    contract.validate_image_row(unassigned)
    assert unassigned["split"] is None and unassigned["source_split"] is None
    no_group = build_image_row({**raw, "near_duplicate_group": None}, split="val", source_split="val")
    assert no_group["scene_group_id"] == f"real:{raw['image_id']}", "the image id is the fallback scene group"
    generalized = build_image_row({**raw, "domain": "unknown", "thai_label": None}, split="test", source_split="test")
    assert generalized["domain"] == "general_real", "a row without the thai label is general real imagery"
    thai = build_image_row({**raw, "domain": "rendered", "thai_label": "thai"}, split="test", source_split="test")
    assert thai["domain"] == "thai_real", "a non-real domain falls back to the Thai label rule"
    passthrough = build_image_row({**raw, "domain": "general_real"}, split="train", source_split="train")
    assert passthrough["domain"] == "general_real", "a canonical real domain is kept verbatim"


def test_image_row_builder_rejects_bad_splits_and_missing_bytes() -> None:
    """A non-canonical split, disagreeing split columns or absent bytes fail loud."""
    raw = _raw_image_row()
    with pytest.raises(ValueError, match="not one of"):
        build_image_row(raw, split="validation", source_split="validation")
    with pytest.raises(ValueError, match="must be the same canonical value"):
        build_image_row(raw, split="train", source_split="val")
    with pytest.raises(ValueError, match="encoded image bytes are missing"):
        build_image_row({**raw, "image": {"bytes": b"", "path": ""}}, split="train", source_split="train")


def test_dhash_hex_size_and_failure_modes() -> None:
    """The hash width follows ``size`` and undecodable bytes raise instead of hashing nothing."""
    png = _gradient_png()
    assert re.fullmatch(r"[0-9a-f]{4}", dhash_hex(png, size=4))
    with pytest.raises(ValueError, match="must be positive"):
        dhash_hex(png, size=0)
    with pytest.raises(ValueError, match="does not decode"):
        dhash_hex(b"not an image")


# --- Image shard streaming --------------------------------------------------------------------------


def test_read_image_shard_streams_rows_and_flags_problems(tmp_path: Path) -> None:
    """Raw rows stream back unchanged; bad hashes, sizes, payloads and missing bytes are flagged."""
    good = _raw_image_row()
    wrong_hash = _raw_image_row(**{"sha256": "0" * 64})
    wrong_size = _raw_image_row(**{"width": 99})
    not_an_image = b"not an image at all"
    undecodable = _raw_image_row(not_an_image, sha256=hashlib.sha256(not_an_image).hexdigest(), width=8, height=8)
    missing = _raw_image_row(**{"image": {"bytes": b"", "path": ""}})
    truncated = _raw_image_row(**{"sha256": hashlib.sha256(_gradient_png()).hexdigest()[:16]})
    wrong_id = _raw_image_row(**{"image_id": "img_" + "0" * 16})
    shard = tmp_path / "train-00000-of-00001.parquet"
    _write_image_shard(shard, [good, wrong_hash, wrong_size, undecodable, missing, truncated, wrong_id])
    records = list(read_image_shard(shard))
    assert len(records) == 7
    assert all(isinstance(record, RealImage) for record in records)
    assert records[0].row == good, "the raw source row, including the encoded image struct, is kept verbatim"
    assert records[0].problems == []
    assert [problem.code for problem in records[1].problems] == ["sha256_mismatch"]
    assert [problem.code for problem in records[2].problems] == ["dimensions_mismatch"]
    assert [problem.code for problem in records[3].problems] == ["decode_error"]
    assert [problem.code for problem in records[4].problems] == ["image_missing"]
    assert records[5].problems == [], "a truncated recorded digest is accepted while it prefixes the decoded digest"
    assert [problem.code for problem in records[6].problems] == ["sha256_mismatch"]
    assert "does not embed decoded sha256 prefix" in records[6].problems[0].detail
    missing_columns = tmp_path / "train-00001-of-00001.parquet"
    _write_image_shard(missing_columns, [{key: value for key, value in good.items() if key != "geo_json"}])
    with pytest.raises(ValueError, match="missing column"):
        list(read_image_shard(missing_columns))


# --- Real frozen partition --------------------------------------------------------------------------


def _staged(*paths: Path) -> Path | None:
    """The first locally staged copy of a pinned source file."""
    for path in paths:
        if path.is_file():
            return path
    return None


@pytest.fixture(scope="module")
def real_qa_rows() -> list[dict]:
    """The frozen real QA table, or a skip when the private snapshot is not staged locally."""
    path = _staged(QA_TABLE, REAL_DATA_ROOT / "qa" / "train-00000-of-00001.parquet")
    if path is None:
        pytest.skip("the frozen real QA table is not staged locally")
    return read_qa_table(path)


@pytest.fixture(scope="module")
def real_image_records() -> list[RealImage]:
    """One staged frozen real image shard, or a skip when no shard is staged locally.

    The build consumes staged shards and staging may still be writing new ones, so the fixture
    takes the first shard that is completely readable rather than a fixed filename; a shard that
    vanishes or is still being written is skipped, not treated as source corruption.
    """
    for path in sorted(IMAGES_DIR.glob("train-*-of-00032.parquet")):
        try:
            return list(read_image_shard(path))
        except (OSError, pa.ArrowInvalid):
            continue
    pytest.skip("no complete frozen real image shard is staged locally")


def test_program_agreement_on_the_real_qa_table(real_qa_rows: list[dict]) -> None:
    """Every frozen real question's program re-executes and agrees with its stored answer."""
    stats = summarize_program_agreement(real_qa_rows)
    print(f"real program agreement: {stats}")
    assert stats["total"] == len(real_qa_rows) == REAL_QA_ROWS
    assert stats["executed"] * 100 >= stats["total"] * 99, "at least 99% of programs must execute"
    # Measured on the pinned revision: 30,340/30,340 executed and agreed, no disagreement. The
    # exact assertions keep a regression from hiding inside the ratio bound above.
    assert stats["executed"] == REAL_QA_ROWS
    assert stats["agreed"] == REAL_QA_ROWS
    assert stats["disagreement"] == 0
    assert stats["not_executable"] == 0
    assert stats["symbolic_invalid"] == 0


def test_real_audit_rows_stay_separate_from_training_qa(real_qa_rows: list[dict]) -> None:
    """The 34 source-audit questions are excluded from QA and exposed for quarantine publication."""
    path = _staged(AUDIT_TABLE, REAL_DATA_ROOT / "audit" / "excluded_symbolic_invalid.parquet")
    if path is None:
        pytest.skip("the frozen real audit table is not staged locally")
    audit_rows = read_audit_table(path)
    assert len(audit_rows) == REAL_AUDIT_ROWS
    assert all(row["contract_status"] == "invalid" for row in audit_rows)
    assert {row["qa_id"] for row in audit_rows}.isdisjoint({row["qa_id"] for row in real_qa_rows})


def test_real_sample_rows_build_canonical_rows(
    real_qa_rows: list[dict], real_image_records: list[RealImage]
) -> None:
    """Three real questions over three distinct images build canonical rows that validate."""
    images: dict[str, dict] = {}
    for record in real_image_records:
        assert record.problems == [], f"image {record.row['image_id']} has problems {record.problems}"
        images[str(record.row["image_id"])] = record.row
    samples: list[dict] = []
    seen_types: set[str] = set()
    seen_images: set[str] = set()
    for qa in real_qa_rows:
        image_key = str(qa["image_id"])
        if image_key not in images or qa["symbolic_type"] in seen_types or image_key in seen_images:
            continue
        samples.append(qa)
        seen_types.add(qa["symbolic_type"])
        seen_images.add(image_key)
        if len(samples) == 3:
            break
    assert len(samples) == 3, "the local shard must supply three questions of distinct symbolic types"
    for qa in samples:
        raw_image = images[str(qa["image_id"])]
        image_row = build_image_row(raw_image, split=qa["split"], source_split=qa["split"])
        contract.validate_image_row(image_row)
        assert image_row["sha256"] == raw_image["sha256"]
        assert image_row["image_format"] in ("jpeg", "png")
        assert re.fullmatch(r"[0-9a-f]{16}", image_row["dhash"])
        qa_row = build_qa_row(qa, image_row=image_row)
        contract.validate_qa_row(qa_row)
        assert qa_row["question_id"] == f"real:{qa['qa_id']}"
        assert qa_row["image_id"] == image_row["image_id"]
        assert qa_row["domain"] == image_row["domain"]
        assert qa_row["scene_group_id"] == image_row["scene_group_id"]
        assert qa_row["split"] == qa["split"] == qa_row["source_split"]
        assert qa_row["reference_frame"] == "image_plane"
        assert qa_row["reasoning_trace_th"] is None
        assert json.loads(qa_row["provenance_json"])["source_qa_id"] == qa["qa_id"]
        assert json.loads(qa_row["source_metadata_json"])["objects"] == json.loads(qa["objects_json"])


def test_real_source_constants_pin_the_private_revision() -> None:
    """The adapter advertises the exact private dataset revision it maps."""
    assert real_source.SOURCE_REPO == "SmartWhatt/thai-spatial-real-frozen"
    assert real_source.SOURCE_REVISION == "0262f5c14eed9ffda4d4656513187aa7a73d41f9"
