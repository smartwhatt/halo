"""Corrections tests: audit, repair, quarantine and schema round-trip for the question-semantics fix.

Synthetic rows carry the unified contract's exact QA columns and realistic `source_metadata_json`
programs, so every repair rule is pinned on the template it must produce. The integration test runs the
corrections over the published v1.0.0 QA sample when it is present and pins the acceptance counts.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from thai_spatial.data.unified import contract, corrections
from thai_spatial.rewards.answer_matching import is_yes_no_question

#: The published v1.0.0 QA shards the acceptance test reads; it is skipped when they are absent.
SAMPLE_DIR = Path("/tmp/unified_qa")
SAMPLE_SHARDS = ("train-00000", "train-00001", "val-00000", "test-00000")

#: The plain strings the repository already writes for these fields.
REAL_REPO = "SmartWhatt/thai-spatial-real-frozen"
REAL_REVISION = "0262f5c14eed9ffda4d4656513187aa7a73d41f9"
RENDERED_REPO = "Gal1leo2425/Thai-Spatial-3D"
RENDERED_REVISION = "c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4"

#: The six repair templates, pinned as the exact Thai text the corrected release must carry.
DIRECTION_X_TEMPLATE = "เมื่อเทียบกับ {reference} แล้ว {subject} อยู่ทางด้านซ้ายหรือทางขวา?"
DIRECTION_Y_TEMPLATE = "เมื่อเทียบกับ {reference} แล้ว {subject} อยู่ด้านบนหรือด้านล่าง?"
DIRECTION_DEPTH_TEMPLATE = "เมื่อเทียบกับ {reference} แล้ว {subject} อยู่ด้านหน้าหรือด้านหลัง?"
LABEL_X_TEMPLATE = "ตามแนวนอนจากซ้ายไปขวา ระหว่าง {anchor_a} และ {anchor_b} สิ่งใดอยู่ตรงกลาง?"
LABEL_Y_TEMPLATE = "ตามแนวดิ่งจากบนลงล่าง ระหว่าง {anchor_a} และ {anchor_b} สิ่งใดอยู่ตรงกลาง?"
ORDERED_X_TEMPLATE = "จงเรียงลำดับ {items} จากซ้ายไปขวา"
ORDERED_Y_TEMPLATE = "จงเรียงลำดับ {items} จากบนลงล่าง"
ORDERED_DEPTH_TEMPLATE = "จงเรียงลำดับ {items} จากใกล้กล้องไปไกลกล้อง"

#: The Thai yes/no markers the widened mid-question detector recognizes.
YES_NO_MARKERS = ("หรือไม่", "หรือเปล่า", "ใช่ไหม", "ไหม")

#: The question contract each answer type requires.
CONTRACT_BY_ANSWER_TYPE = {
    "boolean": "yes_no",
    "direction": "direction_seeking",
    "label": "label",
    "ordered": "ordering",
    "set": "other",
    "count": "other",
}

#: The rendered partition's instruction line, as published in its source metadata.
RENDERED_INSTRUCTION = (
    "ตอบโดยเขียนชื่อวัตถุเรียงกันคั่นด้วย -> แล้วตามด้วยความสัมพันธ์ในวงเล็บ เช่น ก -> ข (ก อยู่ทางซ้ายของ ข) "
    "ลูกศรเรียงจากซ้ายไปขวา หรือจากใกล้กล้องไปไกลกล้อง ยกเว้นเมื่อคำถามกำหนดทิศทางการเรียงไว้ให้เรียงตามนั้น"
)


def _json(value: Any) -> str:
    """A canonical JSON cell, sorted and unescaped, exactly as the unified builder writes it."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _entity(symbolic: str, label_th: str) -> dict[str, str]:
    return {"symbolic": symbolic, "label_th": label_th}


def _row(
    *,
    question_id: str,
    answer_type: str,
    question_th: str,
    answer_th: str,
    answer: dict[str, Any],
    source: str = contract.SOURCE_REAL,
    split: str = "train",
    task_type: str = "relative_position",
    reference_frame: str = "image_plane",
    program: dict[str, Any] | None = None,
    structural_difficulty: str = "elementary",
    structural_constraints: int | None = 1,
    structural_score: float | None = 0.25,
) -> dict[str, Any]:
    """One unified QA row in exactly the contract's QA columns, validated against the contract."""
    is_rendered = source == contract.SOURCE_RENDERED
    image_id = question_id.rsplit(":", 1)[0] if is_rendered else "real:" + question_id.split(":", 1)[-1]
    if is_rendered:
        metadata: dict[str, Any] = {
            "answer_parts": [],
            "instruction": RENDERED_INSTRUCTION,
            "level": "medium",
            "n_objects": 4,
            "question_type": "pair_fb",
        }
    else:
        metadata = {"contract_status": "ok", "objects": [], "program": program if program is not None else {}}
    row = {
        "question_id": question_id,
        "image_id": image_id,
        "source": source,
        "domain": "rendered" if is_rendered else "thai_real",
        "scene_group_id": image_id,
        "split": split,
        "source_split": split,
        "task_type": task_type,
        "answer_type": answer_type,
        "reference_frame": reference_frame,
        "question_th": question_th,
        "answer_th": answer_th,
        "instruction_th": None,
        "answer_symbolic": _json(answer),
        "answer_entities_json": None,
        "reasoning_trace_th": "จากภาพเห็นได้ชัดว่าวัตถุทั้งสองวางเรียงกันตามที่ทองคำระบุ" if is_rendered else None,
        "reasoning_program": _json(program) if program is not None else None,
        "reasoning_program_text": "relation(subject, reference)" if program is not None else None,
        "reasoning_operations_json": _json(["locate", "compare"]),
        "spatial_skills_json": _json(["relative_position"]),
        "structural_difficulty": structural_difficulty,
        "structural_constraints": structural_constraints,
        "structural_score": structural_score,
        "empirical_difficulty": None,
        "ground_truth_method": (
            "deterministic_scene_geometry" if is_rendered else "automated_vlm_verification_tier_b"
        ),
        "confidence_tier": "exact" if is_rendered else "high",
        "quality_tags_json": _json(["not_human_verified"]),
        "provenance_json": _json(
            {
                "source_repo": RENDERED_REPO if is_rendered else REAL_REPO,
                "source_revision": RENDERED_REVISION if is_rendered else REAL_REVISION,
                "source_qa_id": question_id.split(":", 1)[-1],
                "source_image_id": image_id.split(":", 1)[-1],
            }
        ),
        "source_metadata_json": _json(metadata),
    }
    contract.validate_qa_row(row)
    return row


def _direction_row(
    *,
    question_th: str,
    subject: str = "แก้วน้ำ",
    reference: str = "จาน",
    value: str = "above",
    axis: str = "y",
    frame: str = "image_plane",
    answer_th: str = "ด้านบน",
    question_id: str = "real:qa_direction",
    source: str = contract.SOURCE_REAL,
    program_axis: str | None = None,
    include_entities: bool = True,
    include_axis: bool = True,
) -> dict[str, Any]:
    """A direction row; the flags let a quarantine test drop the recorded grounding."""
    answer: dict[str, Any] = {"kind": "direction", "value": value, "frame": frame}
    if include_axis:
        answer["axis"] = axis
    if include_entities:
        answer["subject"] = _entity("o1", subject)
        answer["reference"] = _entity("o2", reference)
    program: dict[str, Any] = {"kind": "relation", "answer": value}
    if program_axis is not None:
        program["axis"] = program_axis
    return _row(
        question_id=question_id,
        answer_type="direction",
        question_th=question_th,
        answer_th=answer_th,
        answer=answer,
        source=source,
        reference_frame="scene_depth" if frame == "scene_depth" else "image_plane",
        program=program,
    )


def _label_row(
    *,
    question_th: str = "พริกแห้งอยู่ระหว่างกระเทียมกับถุงพลาสติกหรือไม่?",
    subject: str = "พริกแห้ง",
    anchor_a: str = "กระเทียม",
    anchor_b: str = "ถุงพลาสติก",
    axis: str = "x",
    include_anchors: bool = True,
    question_id: str = "real:qa_label",
) -> dict[str, Any]:
    """A label (middle-object) row with the between program a real label row carries."""
    answer: dict[str, Any] = {"kind": "label", "value": "o3", "label_th": subject}
    answer["subject"] = _entity("o3", subject)
    if include_anchors:
        answer["anchors"] = [_entity("o1", anchor_a), _entity("o2", anchor_b)]
    program: dict[str, Any] = {"kind": "between", "answer": subject, "subject": "o3"}
    if axis is not None:
        program["axis"] = axis
    return _row(
        question_id=question_id,
        answer_type="label",
        question_th=question_th,
        answer_th=subject,
        answer=answer,
        task_type="logical_composition",
        program=program,
    )


def _ordered_row(
    *,
    question_th: str = "เรียงลำดับวัตถุจากซ้ายไปขวาตามแนวนอน: แก้วน้ำ, จาน, ช้อน ใช่หรือไม่?",
    items: tuple[str, ...] = ("แก้วน้ำ", "จาน", "ช้อน"),
    axis: str | None = "x",
    include_axis: bool = True,
    question_id: str = "real:qa_ordered",
) -> dict[str, Any]:
    """An ordered row; the axis is what a missing-axis quarantine test drops."""
    answer: dict[str, Any] = {
        "kind": "ordered",
        "frame": "image_plane",
        "items": [_entity(f"o{index}", label) for index, label in enumerate(items, start=1)],
    }
    if include_axis:
        answer["axis"] = axis
    program: dict[str, Any] = {"kind": "ordering", "answer": list(items), "objects": ["o1", "o2", "o3"]}
    if axis is not None:
        program["axis"] = axis
    return _row(
        question_id=question_id,
        answer_type="ordered",
        question_th=question_th,
        answer_th=" → ".join(items),
        answer=answer,
        task_type="ordering",
        program=program,
    )


def _boolean_row(
    *,
    question_th: str = "แก้วน้ำนี้มีขนาดใหญ่กว่าจานหรือไม่?",
    question_id: str = "real:qa_boolean",
) -> dict[str, Any]:
    """A boolean row whose gold really is a yes/no answer."""
    return _row(
        question_id=question_id,
        answer_type="boolean",
        question_th=question_th,
        answer_th="ใช่",
        answer={
            "kind": "boolean",
            "value": True,
            "subject": _entity("o1", "แก้วน้ำ"),
            "reference": _entity("o2", "จาน"),
        },
        task_type="comparison",
        program={"kind": "size", "answer": True},
    )


def _set_row(*, question_th: str = "โดนัทสีส้มอยู่ทางซ้ายของทรงกลมสีน้ำเงินหรือไม่?") -> dict[str, Any]:
    """A real set row, used for the unsupported-answer-type quarantine path."""
    return _row(
        question_id="real:qa_set",
        answer_type="set",
        question_th=question_th,
        answer_th="โดนัทสีส้ม -> ทรงกลมสีน้ำเงิน (โดนัทสีส้ม อยู่ทางซ้ายของ ทรงกลมสีน้ำเงิน)",
        answer={
            "kind": "set",
            "frame": "mixed",
            "items": [_entity("image_plane:left", "ซ้าย"), _entity("scene_depth:behind", "หลัง")],
        },
        reference_frame="mixed",
        task_type="multi_hop",
    )


def _rendered_direction_row(*, question_th: str | None = None) -> dict[str, Any]:
    """A rendered depth-direction row in the published rendered style."""
    return _direction_row(
        question_th=question_th or "เมื่อเทียบกับ โดนัทสีส้ม แล้ว เค้ก อยู่ด้านหน้าหรือด้านหลัง (ด้านหน้าหมายถึงอยู่ใกล้กล้องกว่า)",
        subject="เค้ก",
        reference="โดนัทสีส้ม",
        value="front",
        axis="depth",
        frame="scene_depth",
        answer_th="เค้ก -> โดนัทสีส้ม (เค้ก อยู่ด้านหน้าของ โดนัทสีส้ม)",
        question_id="rendered:sp3d_medium_016252:easy",
        source=contract.SOURCE_RENDERED,
    )


def _rendered_ordered_row() -> dict[str, Any]:
    """A rendered ordering row in the published rendered style."""
    answer: dict[str, Any] = {
        "kind": "ordered",
        "frame": "image_plane",
        "axis": "x",
        "direction": "right_to_left",
        "items": [_entity("obj:3", "ทรงกลมสีฟ้า"), _entity("obj:0", "โดนัทสีส้ม"), _entity("obj:2", "เค้ก")],
    }
    return _row(
        question_id="rendered:sp3d_medium_016252:hard",
        answer_type="ordered",
        question_th="จงเรียงลำดับ เค้ก, ทรงกลมสีฟ้า และ โดนัทสีส้ม จากขวาไปซ้าย",
        answer_th="ทรงกลมสีฟ้า -> โดนัทสีส้ม -> เค้ก (เรียงจากขวาไปซ้าย)",
        answer=answer,
        source=contract.SOURCE_RENDERED,
        task_type="ordering",
    )


def _rendered_set_row() -> dict[str, Any]:
    """A rendered two-part set row in the published rendered style."""
    answer: dict[str, Any] = {
        "kind": "set",
        "frame": "mixed",
        "items": [_entity("image_plane:left", "ซ้าย"), _entity("scene_depth:behind", "หลัง")],
    }
    return _row(
        question_id="rendered:sp3d_easy_000218:hard",
        answer_type="set",
        question_th=(
            "เมื่อเทียบกับ ทรงกลมสีน้ำเงิน แล้ว โดนัทสีส้ม อยู่ทางซ้ายหรือทางขวา และอยู่ด้านหน้าหรือด้านหลัง (ด้านหน้าหมายถึงอยู่ใกล้กล้องกว่า)"
        ),
        answer_th=(
            "โดนัทสีส้ม -> ทรงกลมสีน้ำเงิน (โดนัทสีส้ม อยู่ทางซ้ายของ ทรงกลมสีน้ำเงิน); "
            "ทรงกลมสีน้ำเงิน -> โดนัทสีส้ม (โดนัทสีส้ม อยู่ด้านหลังของ ทรงกลมสีน้ำเงิน)"
        ),
        answer=answer,
        source=contract.SOURCE_RENDERED,
        reference_frame="mixed",
        task_type="multi_hop",
    )


def _without_corrections(row: dict[str, Any]) -> dict[str, Any]:
    """The row's columns other than the six the corrections own."""
    return {column: value for column, value in row.items() if column not in corrections.CORRECTION_COLUMNS}


def _assert_repaired(
    original: dict[str, Any],
    repaired: dict[str, Any],
    *,
    question_th: str,
    method: str,
    reason: str,
    contract_name: str,
    end_anchored: bool = True,
) -> None:
    """Assert one row was repaired into the expected template and audit trail, nothing else changed."""
    assert repaired["question_id"] == original["question_id"]
    assert repaired["image_id"] == original["image_id"]
    assert repaired["question_th"] == question_th
    assert repaired["question_th_original"] == original["question_th"]
    assert repaired["question_correction_method"] == method
    assert repaired["question_correction_reason"] == reason
    assert repaired["question_contract"] == contract_name
    assert repaired["question_semantics_consistent"] is True
    assert repaired["well_posed_original"] is False
    assert is_yes_no_question(original["question_th"]) is end_anchored
    assert any(marker in original["question_th"] for marker in YES_NO_MARKERS)
    assert not is_yes_no_question(repaired["question_th"])
    expected = {column: original[column] for column in original if column != "question_th"}
    actual = {column: repaired[column] for column in original if column != "question_th"}
    assert actual == expected


def test_direction_repairs_use_the_axis_template() -> None:
    """Every malformed direction class becomes the open direction-seeking question its axis needs."""
    horizontal = _direction_row(
        question_th="แก้วน้ำอยู่ทางด้านขวาของจานหรือไม่?",
        value="right",
        axis="x",
        answer_th="ทางขวา",
        program_axis="x",
    )
    vertical = _direction_row(
        question_th="ร้านอาหารนี้อยู่ด้านบนหรือด้านล่างของโต๊ะตัวนั้นหรือไม่?",
        subject="ร้านอาหาร",
        reference="โต๊ะ",
        value="below",
        axis="y",
        answer_th="ด้านล่าง",
        program_axis="y",
    )
    depth = _direction_row(
        question_th="แก้วน้ำอยู่ด้านหน้าของจานหรือไม่?",
        value="front",
        axis="depth",
        frame="scene_depth",
        answer_th="ด้านหน้า",
        question_id="real:qa_direction_depth",
        program_axis="depth",
    )
    rows = [horizontal, vertical, depth]
    corrected, quarantine, summary = corrections.correct_rows(rows)

    assert quarantine == []
    assert summary["corrected"]["total"] == 3
    assert summary["corrected"]["direction"] == 3
    _assert_repaired(
        horizontal,
        corrected[0],
        question_th=DIRECTION_X_TEMPLATE.format(reference="จาน", subject="แก้วน้ำ"),
        method="program_direction_seeking_template",
        reason="yes_no_phrasing_with_direction_answer",
        contract_name="direction_seeking",
    )
    _assert_repaired(
        vertical,
        corrected[1],
        question_th=DIRECTION_Y_TEMPLATE.format(reference="โต๊ะ", subject="ร้านอาหาร"),
        method="program_direction_seeking_template",
        reason="yes_no_phrasing_with_direction_answer",
        contract_name="direction_seeking",
    )
    _assert_repaired(
        depth,
        corrected[2],
        question_th=DIRECTION_DEPTH_TEMPLATE.format(reference="จาน", subject="แก้วน้ำ"),
        method="program_direction_seeking_template",
        reason="yes_no_phrasing_with_direction_answer",
        contract_name="direction_seeking",
    )


def test_direction_repair_uses_program_axis_or_asserted_direction() -> None:
    """An axis recorded only in the program or only in the question still selects the template."""
    program_only = _direction_row(
        question_th="แก้วน้ำกับจานวางเรียงกันหรือไม่?",
        value="left",
        axis="x",
        answer_th="ทางซ้าย",
        include_axis=False,
        program_axis="x",
    )
    asserted_only = _direction_row(
        question_th="แก้วน้ำอยู่ด้านล่างของจานหรือไม่?",
        value="below",
        axis="y",
        answer_th="ด้านล่าง",
        include_axis=False,
    )
    corrected, quarantine, _ = corrections.correct_rows([program_only, asserted_only])

    assert quarantine == []
    assert corrected[0]["question_th"] == DIRECTION_X_TEMPLATE.format(reference="จาน", subject="แก้วน้ำ")
    assert corrected[1]["question_th"] == DIRECTION_Y_TEMPLATE.format(reference="จาน", subject="แก้วน้ำ")


def test_label_repairs_use_the_between_template() -> None:
    """A between question becomes the middle-object question along its program's axis."""
    horizontal = _label_row()
    vertical = _label_row(
        question_th="ระหว่างหม้อกับกระทะนั้น เตาไฟฟ้าอยู่ตรงกลางตามแนวดิ่งหรือไม่?",
        subject="เตาไฟฟ้า",
        anchor_a="หม้อ",
        anchor_b="กระทะ",
        axis="y",
        question_id="real:qa_label_vertical",
    )
    corrected, quarantine, summary = corrections.correct_rows([horizontal, vertical])

    assert quarantine == []
    assert summary["corrected"]["label"] == 2
    _assert_repaired(
        horizontal,
        corrected[0],
        question_th=LABEL_X_TEMPLATE.format(anchor_a="กระเทียม", anchor_b="ถุงพลาสติก"),
        method="program_between_template",
        reason="yes_no_phrasing_with_label_answer",
        contract_name="label",
    )
    _assert_repaired(
        vertical,
        corrected[1],
        question_th=LABEL_Y_TEMPLATE.format(anchor_a="หม้อ", anchor_b="กระทะ"),
        method="program_between_template",
        reason="yes_no_phrasing_with_label_answer",
        contract_name="label",
    )


def test_ordered_repairs_use_the_ordering_template() -> None:
    """An ordering question becomes the open ordering question its axis needs."""
    horizontal = _ordered_row()
    vertical = _ordered_row(
        question_th="เรียงลำดับวัตถุจากบนลงล่าง: แก้วน้ำ, จาน, ช้อน ใช่หรือไม่?",
        axis="y",
        question_id="real:qa_ordered_vertical",
    )
    depth = _ordered_row(
        question_th="เรียงลำดับวัตถุจากใกล้กล้องไปไกลกล้อง: แก้วน้ำ, จาน, ช้อน ใช่หรือไม่?",
        axis="depth",
        question_id="real:qa_ordered_depth",
    )
    corrected, quarantine, summary = corrections.correct_rows([horizontal, vertical, depth])

    assert quarantine == []
    assert summary["corrected"]["ordered"] == 3
    items = "แก้วน้ำ, จาน, ช้อน"
    _assert_repaired(
        horizontal,
        corrected[0],
        question_th=ORDERED_X_TEMPLATE.format(items=items),
        method="program_ordering_template",
        reason="yes_no_phrasing_with_ordered_answer",
        contract_name="ordering",
    )
    _assert_repaired(
        vertical,
        corrected[1],
        question_th=ORDERED_Y_TEMPLATE.format(items=items),
        method="program_ordering_template",
        reason="yes_no_phrasing_with_ordered_answer",
        contract_name="ordering",
    )
    _assert_repaired(
        depth,
        corrected[2],
        question_th=ORDERED_DEPTH_TEMPLATE.format(items=items),
        method="program_ordering_template",
        reason="yes_no_phrasing_with_ordered_answer",
        contract_name="ordering",
    )


def test_widened_marker_repairs_use_the_same_templates() -> None:
    """A marker before a trailing instruction, question word or particle is repaired, not left yes/no."""
    direction = _direction_row(
        question_th="แก้วน้ำอยู่ทางด้านขวาของจานหรือไม่ จงตอบตามภาพ",
        value="right",
        axis="x",
        answer_th="ทางขวา",
        question_id="real:qa_widened_direction",
    )
    label = _label_row(
        question_th="พริกแห้งอยู่ระหว่างกระเทียมกับถุงพลาสติกใช่ไหม อย่างไร?",
        question_id="real:qa_widened_label",
    )
    ordered = _ordered_row(
        question_th="เรียงลำดับ แก้วน้ำ, จาน, ช้อน จากซ้ายไปขวา ใช่ไหม เมื่อดูตามภาพ",
        question_id="real:qa_widened_ordered",
    )
    assert not is_yes_no_question(direction["question_th"])
    assert not is_yes_no_question(label["question_th"])
    assert not is_yes_no_question(ordered["question_th"])
    corrected, quarantine, summary = corrections.correct_rows([direction, label, ordered])

    assert quarantine == []
    assert summary["corrected"]["total"] == 3
    _assert_repaired(
        direction,
        corrected[0],
        question_th=DIRECTION_X_TEMPLATE.format(reference="จาน", subject="แก้วน้ำ"),
        method="program_direction_seeking_template",
        reason="yes_no_marker_with_direction_answer",
        contract_name="direction_seeking",
        end_anchored=False,
    )
    _assert_repaired(
        label,
        corrected[1],
        question_th=LABEL_X_TEMPLATE.format(anchor_a="กระเทียม", anchor_b="ถุงพลาสติก"),
        method="program_between_template",
        reason="yes_no_marker_with_label_answer",
        contract_name="label",
        end_anchored=False,
    )
    _assert_repaired(
        ordered,
        corrected[2],
        question_th=ORDERED_X_TEMPLATE.format(items="แก้วน้ำ, จาน, ช้อน"),
        method="program_ordering_template",
        reason="yes_no_marker_with_ordered_answer",
        contract_name="ordering",
        end_anchored=False,
    )


def test_boolean_answers_need_a_yes_no_question() -> None:
    """A marker-phrased boolean stays untouched; a boolean gold on an open question is quarantined."""
    polite_boolean = _boolean_row(
        question_th="ตะกร้าที่เห็นนี้มีขนาดใหญ่กว่ากล้วยหรือไม่ครับ?",
        question_id="real:qa_boolean_polite",
    )
    open_boolean = _boolean_row(
        question_th="ล้อรถด้านซ้ายและกระจกมองข้างด้านขวาของรถ ขนาดใดใหญ่กว่ากัน?",
        question_id="real:qa_boolean_open",
    )
    audit = corrections.audit_question(open_boolean)
    assert audit.is_yes_no is False
    assert audit.consistent is False
    assert audit.reason == "boolean_answer_from_open_question"

    corrected, quarantine, summary = corrections.correct_rows([polite_boolean, open_boolean])
    assert summary["corrected"]["total"] == 0
    assert summary["untouched"] == 1
    assert summary["quarantined"]["boolean_answer_from_open_question"] == 1
    assert [row["question_id"] for row in corrected] == ["real:qa_boolean_polite"]
    assert corrected[0]["question_th_original"] is None
    assert corrected[0]["well_posed_original"] is True
    assert len(quarantine) == 1
    assert quarantine[0].question_id == "real:qa_boolean_open"
    assert quarantine[0].reason == "boolean_answer_from_open_question"
    assert open_boolean["question_th"] in quarantine[0].detail


def test_audit_classifies_each_question_contract() -> None:
    """The audit names the contract an answer type requires and the reason a question breaks it."""
    malformed = corrections.audit_question(_direction_row(question_th="แก้วน้ำอยู่ด้านบนของจานหรือไม่?"))
    assert malformed.is_yes_no is True
    assert malformed.asserted_direction == "above"
    assert malformed.answer_type == "direction"
    assert malformed.contract == "direction_seeking"
    assert malformed.consistent is False
    assert malformed.reason == "yes_no_phrasing_with_direction_answer"

    well_posed = corrections.audit_question(_direction_row(question_th="เมื่อเทียบกับ จาน แล้ว แก้วน้ำ อยู่ด้านบนหรือด้านล่าง?"))
    assert well_posed.is_yes_no is False
    assert well_posed.asserted_direction is None
    assert well_posed.consistent is True
    assert well_posed.reason == ""
    assert corrections.repair_question(_direction_row(question_th="เมื่อเทียบกับ จาน แล้ว แก้วน้ำ อยู่ด้านบนหรือด้านล่าง?")) is None
    repaired = corrections.repair_question(_direction_row(question_th="แก้วน้ำอยู่ด้านบนของจานหรือไม่?"))
    assert repaired is not None
    assert repaired.original_question_th == "แก้วน้ำอยู่ด้านบนของจานหรือไม่?"
    assert repaired.method == "program_direction_seeking_template"

    widened_question = "แก้วน้ำอยู่ทางด้านขวาของจานหรือไม่ จงตอบตามภาพ"
    widened = corrections.audit_question(_direction_row(question_th=widened_question, value="right", axis="x"))
    assert widened.is_yes_no is True
    assert widened.consistent is False
    assert widened.reason == "yes_no_marker_with_direction_answer"
    assert not is_yes_no_question(widened_question)

    open_boolean = corrections.audit_question(_boolean_row(question_th="ล้อรถกับกระจกมองข้าง ขนาดใดใหญ่กว่ากัน?"))
    assert open_boolean.is_yes_no is False
    assert open_boolean.consistent is False
    assert open_boolean.reason == "boolean_answer_from_open_question"


def test_well_posed_rows_are_untouched() -> None:
    """A consistent real direction, boolean, label and ordered row keeps its question and gets defaults."""
    rows = [
        _direction_row(question_th="เมื่อเทียบกับ จาน แล้ว แก้วน้ำ อยู่ด้านบนหรือด้านล่าง?"),
        _boolean_row(),
        _boolean_row(question_th="ตะกร้าที่เห็นนี้มีขนาดใหญ่กว่ากล้วยหรือไม่ครับ?", question_id="real:qa_boolean_polite"),
        _label_row(question_th="ตามแนวนอนจากซ้ายไปขวา ระหว่าง กระเทียม และ ถุงพลาสติก สิ่งใดอยู่ตรงกลาง?"),
        _ordered_row(question_th="จงเรียงลำดับ แก้วน้ำ, จาน, ช้อน จากซ้ายไปขวา"),
    ]
    corrected, quarantine, summary = corrections.correct_rows(rows)

    assert quarantine == []
    assert summary["corrected"]["total"] == 0
    assert summary["untouched"] == len(rows)
    expected_contracts = ["direction_seeking", "yes_no", "yes_no", "label", "ordering"]
    for original, repaired, expected_contract in zip(rows, corrected, expected_contracts, strict=True):
        assert repaired["question_th"] == original["question_th"]
        assert repaired["question_th_original"] is None
        assert repaired["question_correction_method"] == ""
        assert repaired["question_correction_reason"] == ""
        assert repaired["question_contract"] == expected_contract
        assert repaired["question_semantics_consistent"] is True
        assert repaired["well_posed_original"] is True
        assert _without_corrections(repaired) == original


def test_all_rendered_rows_are_untouched() -> None:
    """Rendered direction, ordered and set rows already ask the question their answer type expects."""
    rows = [_rendered_direction_row(), _rendered_ordered_row(), _rendered_set_row()]
    for row in rows:
        assert not is_yes_no_question(row["question_th"])
        assert not any(marker in row["question_th"] for marker in YES_NO_MARKERS)
    corrected, quarantine, summary = corrections.correct_rows(rows)

    assert quarantine == []
    assert summary["corrected"]["total"] == 0
    assert summary["untouched"] == 3
    assert summary["by_source"]["rendered"]["untouched"] == 3
    for original, repaired in zip(rows, corrected, strict=True):
        assert repaired["question_th"] == original["question_th"]
        assert repaired["question_th_original"] is None
        assert repaired["well_posed_original"] is True
        assert repaired["question_semantics_consistent"] is True


def test_quarantine_paths() -> None:
    """A row whose recorded grounding cannot carry a template is quarantined with its machine reason."""
    missing_entities = _direction_row(
        question_th="ของสองสิ่งนี้วางอยู่ด้วยกันหรือไม่?",
        include_entities=False,
        include_axis=False,
    )
    missing_axis = _direction_row(
        question_th="ของสองสิ่งนี้วางอยู่ด้วยกันหรือไม่?",
        include_axis=False,
        program_axis=None,
        question_id="real:qa_direction_no_axis",
    )
    missing_anchors = _label_row(include_anchors=False, question_id="real:qa_label_no_anchors")
    missing_ordering = _ordered_row(include_axis=False, question_id="real:qa_ordered_no_axis")
    rendered_inconsistent = _rendered_direction_row(question_th="เค้กอยู่ด้านหน้าของโดนัทสีส้มหรือไม่?")
    unsupported = _set_row()
    rows = [
        missing_entities,
        missing_axis,
        missing_anchors,
        missing_ordering,
        rendered_inconsistent,
        unsupported,
    ]
    corrected, quarantine, summary = corrections.correct_rows(rows)

    assert corrected == []
    assert summary["rows_out"] == 0
    assert summary["corrected"]["total"] == 0
    assert summary["quarantined"]["total"] == 6
    reasons = {item.question_id: item.reason for item in quarantine}
    assert reasons["real:qa_direction"] == "missing_program_entities"
    assert reasons["real:qa_direction_no_axis"] == "missing_axis"
    assert reasons["real:qa_label_no_anchors"] == "missing_anchors"
    assert reasons["real:qa_ordered_no_axis"] == "missing_ordering_items"
    assert reasons["rendered:sp3d_medium_016252:easy"] == "unexpected_rendered_inconsistency"
    assert reasons["real:qa_set"] == "unsupported_answer_type_expectation"
    assert summary["quarantined"]["unexpected_rendered_inconsistency"] == 1
    assert summary["quarantined"]["unsupported_answer_type_expectation"] == 1
    assert all(item.source in ("real", "rendered") for item in quarantine)
    assert all(item.detail for item in quarantine)


def test_corrected_table_schema_round_trips_and_validates() -> None:
    """The corrected rows round-trip through the extended Arrow schema and validation rejects bad rows."""
    malformed_direction = _direction_row(question_th="แก้วน้ำอยู่ด้านบนของจานหรือไม่?")
    malformed_label = _label_row()
    well_posed = _ordered_row(question_th="จงเรียงลำดับ แก้วน้ำ, จาน, ช้อน จากซ้ายไปขวา")
    corrected, quarantine, _ = corrections.correct_rows([malformed_direction, malformed_label, well_posed])
    assert quarantine == []

    schema = corrections.corrected_table_schema(contract.qa_table_schema())
    assert schema.names[-6:] == list(corrections.CORRECTION_COLUMNS)
    table = pa.Table.from_pylist(corrected, schema=schema)
    assert table.num_rows == 3
    assert table.schema.equals(schema)
    for name in (
        "question_th_original",
        "question_correction_method",
        "question_correction_reason",
        "question_contract",
    ):
        assert table.schema.field(name).type == pa.string()
    for name in ("question_semantics_consistent", "well_posed_original"):
        assert table.schema.field(name).type == pa.bool_()
    assert table.schema.field("question_th_original").nullable is True
    for name in corrections.CORRECTION_COLUMNS[1:]:
        assert table.schema.field(name).nullable is False
    assert table.column("question_th_original").to_pylist() == [
        malformed_direction["question_th"],
        malformed_label["question_th"],
        None,
    ]
    assert table.column("well_posed_original").to_pylist() == [False, False, True]

    for row in corrected:
        corrections.validate_corrected_row(row)

    still_yes_no = dict(corrected[0])
    still_yes_no["question_th"] = malformed_direction["question_th"]
    with pytest.raises(ValueError, match="still phrased as yes/no"):
        corrections.validate_corrected_row(still_yes_no)

    widened_yes_no = dict(corrected[0])
    widened_yes_no["question_th"] = "แก้วน้ำอยู่ด้านบนของจานหรือไม่ จงตอบตามภาพ"
    with pytest.raises(ValueError, match="still phrased as yes/no"):
        corrections.validate_corrected_row(widened_yes_no)

    open_boolean = dict(corrected[0])
    open_boolean["answer_type"] = "boolean"
    open_boolean["question_th"] = "ขนาดใดใหญ่กว่ากัน?"
    open_boolean["question_contract"] = "yes_no"
    with pytest.raises(ValueError, match="boolean answer needs a yes/no question"):
        corrections.validate_corrected_row(open_boolean)

    missing_original = dict(corrected[0])
    missing_original["question_th_original"] = None
    with pytest.raises(ValueError, match="preserve question_th_original"):
        corrections.validate_corrected_row(missing_original)

    missing_column = dict(corrected[0])
    del missing_column["answer_th"]
    with pytest.raises(ValueError, match="columns are wrong"):
        corrections.validate_corrected_row(missing_column)

    extra_column = dict(corrected[0])
    extra_column["unexpected"] = "x"
    with pytest.raises(ValueError, match="columns are wrong"):
        corrections.validate_corrected_row(extra_column)

    with pytest.raises(ValueError, match="already carries correction column"):
        corrections.corrected_table_schema(schema)


def test_corrections_are_deterministic_and_idempotent() -> None:
    """Two passes over the same rows agree, and a pass over corrected rows corrects nothing further."""
    rows = [
        _direction_row(question_th="แก้วน้ำอยู่ทางด้านขวาของจานหรือไม่?", value="right", axis="x"),
        _label_row(),
        _ordered_row(),
        _direction_row(
            question_th="แก้วน้ำอยู่ทางด้านขวาของจานหรือไม่ จงตอบตามภาพ",
            value="right",
            axis="x",
            question_id="real:qa_widened",
        ),
        _boolean_row(),
        _rendered_direction_row(),
        _rendered_ordered_row(),
        _rendered_set_row(),
        _direction_row(question_th="ของสองสิ่งนี้วางอยู่ด้วยกันหรือไม่?", include_entities=False, include_axis=False),
    ]
    first_rows, first_quarantine, first_summary = corrections.correct_rows(rows)
    second_rows, second_quarantine, second_summary = corrections.correct_rows(rows)
    assert first_rows == second_rows
    assert first_quarantine == second_quarantine
    assert first_summary == second_summary
    assert first_summary["corrected"]["total"] == 4
    assert len(first_quarantine) == 1

    third_rows, third_quarantine, third_summary = corrections.correct_rows(first_rows)
    assert third_rows == first_rows
    assert third_quarantine == []
    assert third_summary["corrected"]["total"] == 0
    assert third_summary["untouched"] == len(first_rows)
    for row in third_rows:
        if row["well_posed_original"] is False:
            assert row["question_th_original"] is not None
            assert row["question_correction_method"] in corrections.CORRECTION_METHODS


def test_write_correction_manifest_is_deterministic(tmp_path: Path) -> None:
    """The manifest records the summary, the pinned sources and the quarantine, byte-identically."""
    rows = [
        _direction_row(question_th="แก้วน้ำอยู่ด้านบนของจานหรือไม่?"),
        _label_row(include_anchors=False, question_id="real:qa_label_no_anchors"),
        _rendered_ordered_row(),
    ]
    _, quarantine, summary = corrections.correct_rows(rows)
    first = tmp_path / "first" / "corrections.manifest.json"
    second = tmp_path / "second" / "corrections.manifest.json"
    revisions = {"real": REAL_REVISION, "rendered": RENDERED_REVISION}
    corrections.write_correction_manifest(
        summary, quarantine, first, dataset_version="v1.1.0", source_revisions=revisions
    )
    corrections.write_correction_manifest(
        summary, quarantine, second, dataset_version="v1.1.0", source_revisions=revisions
    )
    assert first.read_bytes() == second.read_bytes()
    manifest = json.loads(first.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "unified/1.1.0"
    assert manifest["dataset_version"] == "v1.1.0"
    assert manifest["source_revisions"] == revisions
    assert manifest["summary"] == summary
    assert [item["question_id"] for item in manifest["quarantined"]] == ["real:qa_label_no_anchors"]
    assert manifest["quarantined"][0]["reason"] == "missing_anchors"
    with pytest.raises(ValueError, match="dataset_version"):
        corrections.write_correction_manifest(summary, [], first, dataset_version="", source_revisions=revisions)


@pytest.mark.skipif(
    not all((SAMPLE_DIR / f"{name}.parquet").is_file() for name in SAMPLE_SHARDS),
    reason=f"the published QA sample is absent from {SAMPLE_DIR}",
)
def test_published_sample_acceptance() -> None:
    """The published sample repairs 17,239 rows, quarantines 2 open-boolean rows, keeps all rendered rows."""
    rows = [row for name in SAMPLE_SHARDS for row in pq.read_table(SAMPLE_DIR / f"{name}.parquet").to_pylist()]
    assert len(rows) == 130340
    published = {row["question_id"]: row for row in rows}
    assert len(published) == 130340

    corrected, quarantine, summary = corrections.correct_rows(rows)
    assert summary["rows_in"] == 130340
    assert summary["rows_out"] == 130338
    assert summary["quarantined"]["total"] == 2
    assert summary["quarantined"]["boolean_answer_from_open_question"] == 2
    assert summary["corrected"]["total"] == 17239
    assert summary["corrected"]["direction"] == 16737
    assert summary["corrected"]["label"] == 481
    assert summary["corrected"]["ordered"] == 21
    assert summary["corrected"]["real"] == 17239
    assert summary["corrected"]["rendered"] == 0
    assert summary["untouched"] == 113099
    assert len(corrected) == 130338
    assert len(quarantine) == 2
    assert summary["by_source"]["real"]["rows_in"] == 30340
    assert summary["by_source"]["real"]["corrected"] == 17239
    assert summary["by_source"]["real"]["quarantined"] == 2

    repaired = [row for row in corrected if row["well_posed_original"] is False]
    assert len(repaired) == 17239
    for row in repaired:
        original = published[row["question_id"]]
        assert row["image_id"] == original["image_id"]
        assert row["answer_th"] == original["answer_th"]
        assert row["answer_symbolic"] == original["answer_symbolic"]
        assert row["question_th_original"] == original["question_th"]
        assert row["split"] == original["split"]
        assert row["source"] == original["source"]
        assert row["provenance_json"] == original["provenance_json"]
        assert row["question_semantics_consistent"] is True
        assert row["question_contract"] == CONTRACT_BY_ANSWER_TYPE[row["answer_type"]]

    reasons = Counter(row["question_correction_reason"] for row in repaired)
    assert reasons["yes_no_phrasing_with_direction_answer"] == 16018
    assert reasons["yes_no_phrasing_with_label_answer"] == 462
    assert reasons["yes_no_phrasing_with_ordered_answer"] == 21
    assert reasons["yes_no_marker_with_direction_answer"] == 719
    assert reasons["yes_no_marker_with_label_answer"] == 19
    assert sum(reasons.values()) == 17239

    quarantined_ids = {item.question_id for item in quarantine}
    assert len(quarantined_ids) == 2
    for item in quarantine:
        assert item.reason == "boolean_answer_from_open_question"
        assert item.source == "real"
        assert published[item.question_id]["answer_type"] == "boolean"
        assert published[item.question_id]["question_th"] in item.detail
        assert item.question_id in item.detail

    for row in corrected:
        assert row["question_semantics_consistent"] is True
        if row["answer_type"] == "boolean":
            assert any(marker in row["question_th"] for marker in YES_NO_MARKERS)
        else:
            assert not is_yes_no_question(row["question_th"])

    rendered = [row for row in corrected if row["source"] == "rendered"]
    assert len(rendered) == 100000
    assert all(row["well_posed_original"] is True for row in rendered)
    assert all(row["question_th_original"] is None for row in rendered)
    assert not any(any(marker in row["question_th"] for marker in YES_NO_MARKERS) for row in rendered)
    assert summary["by_source"]["rendered"]["untouched"] == 100000
    assert summary["by_source"]["rendered"]["corrected"] == 0
    assert summary["by_source"]["rendered"]["quarantined"] == 0

    print("by answer type:", {key: summary["corrected"][key] for key in ("direction", "label", "ordered")})
    print("by reason:", dict(sorted(reasons.items())))
    print("quarantined:", [(item.question_id, item.reason) for item in quarantine])
    print("by source:", summary["by_source"])
    print("by split:", summary["by_split"])
