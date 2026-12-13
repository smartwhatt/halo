"""Unit tests for the question-aware semantic answer policy and the gated auxiliary reward."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tests.support import make_qa_record
from thai_spatial.config import load_config
from thai_spatial.rewards.answer_matching import (
    AnswerMatch,
    asserted_direction,
    direction_phrase,
    is_yes_no_question,
    match_answer,
)
from thai_spatial.rewards.components import RewardConfig, score_correctness
from thai_spatial.rewards.composite import score_completion
from thai_spatial.rewards.extraction import ExtractionConfig, extract_final_answer
from thai_spatial.schemas import AnswerType, Direction, SymbolicAnswer


def direction_qa(direction: Direction = Direction.RIGHT, question: str = "ถ้วยอยู่ทางด้านขวาของจานหรือไม่") -> object:
    """One direction question with the gold answer the question asserts."""
    return dataclasses.replace(
        make_qa_record(),
        question_th=question,
        answer_th=f"ด้าน{direction.value}",
        answer_symbolic=SymbolicAnswer(type=AnswerType.DIRECTION, value=direction),
        program=f"(relation {direction.value}_of (ref o1) (ref o2))",
    )


def label_qa(label: str = "หน้าต่าง", aliases: list[str] | None = None) -> object:
    """One label question whose gold answer is a Thai object noun."""
    return dataclasses.replace(
        make_qa_record(),
        question_th="ระหว่างหลังคากับรถสองแถวมีวัตถุใดอยู่",
        answer_th=label,
        answer_symbolic=SymbolicAnswer(type=AnswerType.LABEL, value="o3", label_th=label),
        answer_aliases_th=aliases or [],
        symbolic_surfaces={"o3": [label]},
        program="(relation between (ref o1) (ref o2))",
    )


# --- direction phrases -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("อยู่ด้านล่าง", Direction.BELOW),
        ("ทางด้านขวาของภาพ", Direction.RIGHT),
        ("เหนือน้ำ", Direction.ABOVE),
        ("กีตาร์ไฟฟ้าอยู่ทางด้านขวาของแอมป์", Direction.RIGHT),
        ("ซ้าย", Direction.LEFT),
        ("อยู่ข้างในกล่อง", Direction.INSIDE),
        ("ด้านซ้ายมือของจาน", Direction.LEFT),
    ],
)
def test_direction_phrase_accepts_legitimate_thai_paraphrases(text: str, expected: Direction) -> None:
    assert direction_phrase(text) is expected


@pytest.mark.parametrize(
    "text",
    [
        "ด้านซ้ายหรือขวา",  # an alternative, not a claim
        "ไม่อยู่ด้านซ้าย",  # negation makes the claim ambivalent
        "ด้านซ้ายและด้านขวา",  # two directions contradict
        "ในภาพมีถ้วยสองใบ",  # locative "ใน", not the INSIDE relation
        "ไม่ใช่",  # a boolean answer carries no direction
        "",
    ],
)
def test_direction_phrase_rejects_ambivalent_answers(text: str) -> None:
    assert direction_phrase(text) is None


def test_asserted_direction_reads_only_yes_no_questions() -> None:
    assert asserted_direction("ถ้วยอยู่ทางด้านขวาของจานหรือไม่") is Direction.RIGHT
    assert asserted_direction("ปราสาทอยู่ด้านบนของบันไดไหม") is Direction.ABOVE
    assert asserted_direction("ถ้วยอยู่ที่ใด") is None
    assert asserted_direction("ถ้วยอยู่ด้านซ้ายหรือขวาของจานหรือไม่") is None
    assert is_yes_no_question("ถ้วยอยู่ทางซ้ายของจานหรือไม่") is True
    assert is_yes_no_question("ถ้วยอยู่ที่ใด") is False


# --- semantic matching against a gold answer --------------------------------------------------


def test_semantic_matching_accepts_a_yes_answer_on_a_yes_no_phrased_direction_question() -> None:
    qa = direction_qa(Direction.RIGHT)
    match = match_answer("ใช่", qa, matching="semantic")
    assert match.correct is True
    assert match.basis == "yes_no_entailment"
    assert match.answer is not None and match.answer.value is Direction.RIGHT


def test_semantic_matching_does_not_guess_a_direction_from_a_negative_answer() -> None:
    # "ไม่ใช่" denies the asserted relation; it names no other direction, so a direction gold is not
    # matched even when the question asserts a different direction than the gold.
    assert match_answer("ไม่ใช่", direction_qa(Direction.RIGHT), matching="semantic").correct is False
    opposite_question = "ถ้วยอยู่ทางด้านซ้ายของจานหรือไม่"
    assert match_answer("ไม่ใช่", direction_qa(Direction.RIGHT, opposite_question), matching="semantic").correct is False


def test_semantic_matching_accepts_a_direction_phrase_and_a_label_prefix() -> None:
    assert match_answer("อยู่ด้านขวาของจาน", direction_qa(Direction.RIGHT), matching="semantic").correct is True
    assert match_answer("ด้านบน", direction_qa(Direction.ABOVE), matching="semantic").correct is True
    assert match_answer("เหนือน้ำ", direction_qa(Direction.ABOVE), matching="semantic").correct is True
    match = match_answer("วัตถุที่พบคือหน้าต่าง", label_qa(), matching="semantic")
    assert match.correct is True
    assert match.basis == "label_prefix"
    assert match_answer("วัตถุที่พบคือหน้าต่าง", label_qa("ประตู"), matching="semantic").correct is False


def test_semantic_matching_does_not_accept_bare_boolean_answers_on_well_posed_questions() -> None:
    qa = direction_qa(Direction.RIGHT, "ถ้วยอยู่ที่ใดของจาน")
    assert match_answer("ใช่", qa, matching="semantic").correct is False
    assert match_answer("ไม่ใช่", qa, matching="semantic").correct is False


def test_semantic_matching_never_reads_a_reasoning_body() -> None:
    # The matcher is handed the extracted block only; an empty block matches nothing even when the
    # completion's reasoning names the right direction.
    qa = direction_qa(Direction.RIGHT)
    assert match_answer(None, qa, matching="semantic") == AnswerMatch(None, False, "no_answer")
    assert match_answer("", qa, matching="semantic") == AnswerMatch(None, False, "no_answer")


def test_strict_policy_is_unchanged_and_rejects_the_semantic_forms() -> None:
    qa = direction_qa(Direction.RIGHT)
    assert match_answer("ด้านขวา", qa, matching="strict").basis == "strict"
    assert match_answer("ทางด้านขวา", qa, matching="strict").basis == "strict_rejected"  # the semantic gain
    assert match_answer("ใช่", qa, matching="strict").correct is False
    assert match_answer("ใช่", qa, matching="strict").basis == "strict_rejected"
    with pytest.raises(ValueError):
        match_answer("ใช่", qa, matching="fuzzy")


def test_reward_config_rejects_an_unknown_matching_policy() -> None:
    with pytest.raises(ValueError):
        RewardConfig(answer_matching="fuzzy")
    with pytest.raises(ValueError):
        RewardConfig(answer_matching="semantic", gate_auxiliary_on_correct="yes")  # type: ignore[arg-type]


# --- composite reward: semantic correctness and auxiliary gating ------------------------------


def _extraction(completion: str):
    return extract_final_answer(completion, ExtractionConfig())


def test_semantic_correctness_pays_for_a_yes_no_answer_on_a_yes_no_question() -> None:
    qa = direction_qa(Direction.RIGHT)
    extraction = _extraction("<answer>ใช่</answer>")
    assert extraction.compliant is True
    assert score_correctness(qa, extraction, matching="strict") == 0.0
    assert score_correctness(qa, extraction, matching="semantic") == 1.0


def test_gated_auxiliary_reward_pays_nothing_on_an_incorrect_answer() -> None:
    qa = direction_qa(Direction.RIGHT)
    completion = "<answer>ใช่</answer>"
    config = RewardConfig(
        correctness_weight=1.0,
        compliance_weight=0.05,
        language_weight=0.05,
        final_answer_language_weight=0.05,
        gate_auxiliary_on_correct=True,
        answer_matching="semantic",
    )
    breakdown = score_completion(completion, qa, config)
    assert breakdown.correct is True  # semantic: yes answers the asserted right relation
    assert breakdown.total > 0.9
    # A wrong answer to the same question with the same format earns nothing.
    completion_wrong = "<answer>ไม่ใช่</answer>"
    breakdown_wrong = score_completion(completion_wrong, qa, config)
    assert breakdown_wrong.correct is False
    assert breakdown_wrong.components["answer_compliance"] == 0.0
    assert breakdown_wrong.components["final_answer_language"] == 0.0
    assert breakdown_wrong.total == 0.0


def test_ungated_auxiliary_reward_still_pays_a_well_formatted_wrong_answer() -> None:
    # The legacy mixed reward is deliberately unchanged: this documents the reward shape the first
    # batch trained with, which rank-based advantages spread as positive gradient on wrong answers.
    qa = direction_qa(Direction.RIGHT)
    config = RewardConfig(
        correctness_weight=1.0, compliance_weight=0.1, language_weight=0.1, final_answer_language_weight=0.1
    )
    breakdown = score_completion("<answer>ใช่</answer>", qa, config)
    assert breakdown.correct is False
    assert breakdown.total > 0.0


def test_the_packaged_reward_configs_carry_their_intended_policies() -> None:
    """The R2 gated config and the semantic control load with the behaviour their comments claim."""
    config_dir = Path(__file__).resolve().parents[1] / "configs" / "rl"
    gated = RewardConfig.from_mapping(load_config(config_dir / "rewards_gated_auxiliary.yaml").data)
    assert gated.gate_auxiliary_on_correct is True
    assert gated.answer_matching == "strict"
    auxiliary = sum(
        (gated.compliance_weight, gated.language_weight, gated.final_answer_language_weight)
    )
    assert auxiliary <= 0.25 * gated.correctness_weight
    semantic = RewardConfig.from_mapping(
        load_config(config_dir / "rewards_correctness_only_semantic.yaml").data
    )
    assert semantic.answer_matching == "semantic"
    assert semantic.correctness_weight == 1.0
    assert semantic.compliance_weight == semantic.language_weight == semantic.final_answer_language_weight == 0.0
