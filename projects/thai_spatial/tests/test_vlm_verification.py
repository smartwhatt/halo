"""Deterministic cross-check tests for VLM questions against scene graphs."""

from __future__ import annotations

from tests import support
from thai_spatial.schemas import AnswerType, DifficultyBand, ReferenceFrame, SymbolicAnswer, TaskType
from thai_spatial.vlm.contracts import VlmQuestion
from thai_spatial.vlm.verification import crosscheck_question


def _question(
    *, answer_type: AnswerType, value: object, grounded: list[str], operations: list[str] | None = None
) -> VlmQuestion:
    return VlmQuestion(
        question_th="คำถามทดสอบ",
        answer_th="ตอบ",
        answer_symbolic=SymbolicAnswer(type=answer_type, value=value),
        task_type=TaskType.RELATIVE_POSITION,
        difficulty_band=DifficultyBand.EASY,
        reference_frame=ReferenceFrame.IMAGE,
        visual_evidence=["visible objects"],
        spatial_operations=operations or ["left_right"],
        reasoning_th="เหตุผล",
        grounded_labels=grounded,
    )


def test_label_answer_is_checked_against_scene_labels() -> None:
    scene = support.make_scene_graph([support.make_object("o1", "cup"), support.make_object("o2", "plate")])
    passed = crosscheck_question(
        _question(answer_type=AnswerType.LABEL, value="ถ้วย", grounded=["ถ้วย"]), scene, authority="exact"
    )
    assert passed.checked and passed.passed is True
    failed = crosscheck_question(
        _question(answer_type=AnswerType.LABEL, value="ขวด", grounded=["ขวด"]), scene, authority="exact"
    )
    assert failed.checked and failed.passed is False


def test_count_answer_is_checked_against_annotations() -> None:
    scene = support.make_scene_graph(
        [support.make_object("o1", "cup"), support.make_object("o2", "cup"), support.make_object("o3", "plate")]
    )
    passed = crosscheck_question(
        _question(answer_type=AnswerType.COUNT, value=2, grounded=["ถ้วย"]), scene, authority="exact"
    )
    assert passed.checked and passed.passed is True
    failed = crosscheck_question(
        _question(answer_type=AnswerType.COUNT, value=1, grounded=["ถ้วย"]), scene, authority="exact"
    )
    assert failed.checked and failed.passed is False


def test_missing_grounded_objects_fail_a_checked_crosscheck() -> None:
    scene = support.make_scene_graph([support.make_object("o1", "cup")])
    result = crosscheck_question(
        _question(answer_type=AnswerType.LABEL, value="ถ้วย", grounded=["ถ้วย", "เรือ"]), scene, authority="exact"
    )
    assert result.checked and result.passed is False
    assert "เรือ" in result.reason


def test_unmapped_answers_are_unchecked_not_failed() -> None:
    scene = support.make_scene_graph([support.make_object("o1", "cup")])
    result = crosscheck_question(
        _question(answer_type=AnswerType.BOOLEAN, value=True, grounded=["ถ้วย"]), scene, authority="exact"
    )
    assert result.checked is False and result.passed is None


def test_no_scene_graph_is_unchecked() -> None:
    result = crosscheck_question(
        _question(answer_type=AnswerType.LABEL, value="ถ้วย", grounded=["ถ้วย"]), None, authority="exact"
    )
    assert result.checked is False
