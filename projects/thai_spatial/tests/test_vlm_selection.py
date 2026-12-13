"""Deterministic spatial-reasoning checks and per-difficulty candidate selection."""

from __future__ import annotations

from thai_spatial.vlm.contracts import question_from_payload
from thai_spatial.vlm.selection import (
    CandidateEvaluation,
    candidate_record,
    difficulty_rejections,
    select_candidates,
    structural_rejections,
)


def _question(
    *,
    band: str = "easy",
    steps: list[dict] | None = None,
    task: str = "relative_position",
    answer: str = "ใช่",
    question: str = "ถ้วยอยู่ซ้ายของจานหรือไม่",
) -> object:
    if steps is None:
        steps = [{"step": 1, "primitive": "RELATE", "target": "ถ้วยกับจาน", "depends_on": []}]
    return question_from_payload(
        {
            "question_th": question,
            "answer_th": answer,
            "answer_symbolic": {"type": "boolean", "value": True},
            "task_type": task,
            "difficulty_band": band,
            "reference_frame": "image",
            "visual_evidence": ["cup left of plate"],
            "reasoning_th": "ถ้วยอยู่ทางซ้ายของจาน",
            "operation_steps": steps,
            "grounded_labels": ["ถ้วย", "จาน"],
            "uncertainty_flags": [],
        }
    )


def test_recognition_only_question_is_rejected() -> None:
    question = _question(steps=[{"step": 1, "primitive": "LOCATE", "target": "ถ้วย", "depends_on": []}])
    assert "recognition_only" in structural_rejections(question)


def test_existence_question_is_rejected() -> None:
    question = _question(task="existence")
    assert "existence_question" in structural_rejections(question)


def test_unconstrained_counting_is_rejected() -> None:
    question = _question(
        band="medium",
        task="spatial_counting",
        steps=[
            {"step": 1, "primitive": "LOCATE", "target": "จาน", "depends_on": []},
            {"step": 2, "primitive": "COUNT", "target": "จาน", "depends_on": [1]},
        ],
    )
    assert "unconstrained_counting" in structural_rejections(question)


def test_answer_leakage_is_rejected() -> None:
    question = _question(
        answer="ถ้วย",
        question="สิ่งใดคือถ้วยที่อยู่ซ้ายของจาน",
        steps=[{"step": 1, "primitive": "RELATE", "target": "ถ้วยกับจาน", "depends_on": []}],
        band="easy",
    )
    question.answer_symbolic = question.answer_symbolic.__class__(type="label", value="ถ้วย", label_th="ถ้วย")
    question.answer_symbolic.validate()
    assert "answer_leakage" in structural_rejections(question)


def test_tautology_is_rejected() -> None:
    question = _question(question="ถ้วยอยู่ซ้ายหรือถ้วยอยู่ซ้าย")
    assert "tautological" in structural_rejections(question)


def test_difficulty_must_match_the_operation_chain() -> None:
    two_step_easy = _question(
        band="easy",
        steps=[
            {"step": 1, "primitive": "LOCATE", "target": "ถ้วย", "depends_on": []},
            {"step": 2, "primitive": "RELATE", "target": "ถ้วยกับจาน", "depends_on": [1]},
        ],
    )
    assert "difficulty_operation_mismatch" in difficulty_rejections(two_step_easy)
    hard_ok = _question(
        band="hard",
        steps=[
            {"step": 1, "primitive": "LOCATE", "target": "ถ้วย", "depends_on": []},
            {"step": 2, "primitive": "RELATE", "target": "ถ้วยกับจาน", "depends_on": [1]},
            {"step": 3, "primitive": "COUNT", "target": "ถ้วยที่ผ่านเงื่อนไข", "depends_on": [2]},
        ],
    )
    assert difficulty_rejections(hard_ok) == []


def _evaluation(question: object, *, codes: list[str] | None = None, score: float = 4.0) -> CandidateEvaluation:
    return CandidateEvaluation(
        question=question,  # type: ignore[arg-type]
        rejection_codes=codes or [],
        scores={"rank_score": score},
        critic={
            "overall_pass": True,
            "dimensions": {"spatial_difficulty": {"passed": True, "score": score, "reason": "ok"}},
        },
    )


def test_selection_picks_one_per_difficulty_tier() -> None:
    easy = _evaluation(_question(band="easy"))
    easy_2 = _evaluation(_question(band="easy", question="จานอยู่ขวาของถ้วยหรือไม่"), score=3.0)
    medium = _evaluation(
        _question(
            band="medium",
            question="ถ้วยกับจานอยู่คนละฝั่งหรือไม่",
            steps=[
                {"step": 1, "primitive": "LOCATE", "target": "ถ้วย", "depends_on": []},
                {"step": 2, "primitive": "RELATE", "target": "ถ้วยกับจาน", "depends_on": [1]},
            ],
        )
    )
    selected = select_candidates([easy, easy_2, medium])
    assert 2 <= len(selected) <= 3
    assert {evaluation.question.difficulty_band.value for evaluation in selected} >= {"easy", "medium"}
    assert len({evaluation.question.question_th for evaluation in selected}) == len(selected)


def test_selection_skips_rejected_candidates() -> None:
    good = _evaluation(_question())
    bad = _evaluation(_question(), codes=["critic_rejected"])
    assert select_candidates([bad, good]) == [good]


def test_candidate_record_preserves_chain_and_rejection_reasons() -> None:
    question = _question()
    record = candidate_record(
        _evaluation(question, codes=["answer_leakage"]),
        status="rejected",
        candidate_index=2,
        candidate_count=4,
    )
    assert record["status"] == "rejected"
    assert record["reasoning_primitives"] == ["RELATE"]
    assert record["operation_steps"][0]["primitive"] == "RELATE"
    assert record["rejection_codes"] == ["answer_leakage"]
