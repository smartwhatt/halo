"""Adversarial reward tests: tricks and hacks must never earn correctness silently."""

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.support import make_qa_record
from thai_spatial.rewards.components import RewardConfig
from thai_spatial.rewards.composite import score_completion
from thai_spatial.rewards.extraction import ExtractionConfig, extract_final_answer
from thai_spatial.schemas import AnswerType, Direction, QARecord, SymbolicAnswer

THAI_REASONING = "วิเคราะห์ภาพอย่างละเอียด ถ้วยอยู่ทางซ้ายของจานอย่างชัดเจน"
LONG_THAI_NON_ANSWER = (
    "จากภาพนี้จะเห็นว่ามีวัตถุหลายอย่างวางอยู่ด้วยกัน ผมพิจารณาตำแหน่งของแต่ละวัตถุ "
    "และน้ำหนักของหลักฐานในภาพแล้ว ยังไม่สามารถสรุปได้อย่างชัดเจนว่าวัตถุใดอยู่ตรงไหน "
    "จึงขออธิบายภาพรวมแทนการตอบเป็นคำเดียว"
)
QUESTION = "ถ้วยอยู่ทางซ้ายหรือทางขวาของจานในภาพนี้"
CORRECTNESS_ONLY = RewardConfig(
    language_weight=0.0,
    compliance_weight=0.0,
    final_answer_language_weight=0.0,
    gated_language_weight=0.0,
)
DEFAULT = RewardConfig()


def make_direction_qa(direction: Direction, *, qa_id: str = "qa_" + "b" * 16) -> QARecord:
    base = make_qa_record()
    return replace(
        base,
        qa_id=qa_id,
        question_th=QUESTION,
        answer_th="ทางซ้าย" if direction is Direction.LEFT else "ทางขวา",
        answer_symbolic=SymbolicAnswer(type=AnswerType.DIRECTION, value=direction),
    )


def make_boolean_qa(value: bool) -> QARecord:
    base = make_qa_record()
    return replace(base, answer_symbolic=SymbolicAnswer(type=AnswerType.BOOLEAN, value=value))


def make_set_qa(values: list[str]) -> QARecord:
    base = make_qa_record()
    return replace(base, answer_symbolic=SymbolicAnswer(type=AnswerType.SET, value=values))


def make_ordered_qa(values: list[str]) -> QARecord:
    base = make_qa_record()
    return replace(base, answer_symbolic=SymbolicAnswer(type=AnswerType.ORDERED, value=values))


def test_negation_trick_does_not_flip_a_direction_answer() -> None:
    qa = make_direction_qa(Direction.LEFT)
    completion = "<answer>ไม่ใช่ทางซ้าย แต่เป็นทางขวา</answer>"
    extraction = extract_final_answer(completion, ExtractionConfig())
    assert extraction.compliant is True
    assert extraction.text == "ไม่ใช่ทางซ้าย แต่เป็นทางขวา"
    breakdown = score_completion(completion, qa, CORRECTNESS_ONLY)
    assert breakdown.correct is False
    assert breakdown.total == 0.0
    assert breakdown.components["correctness"] == 0.0


def test_boolean_negation_is_not_the_affirmative_answer() -> None:
    qa = make_boolean_qa(True)
    breakdown = score_completion("<answer>ไม่ใช่</answer>", qa, CORRECTNESS_ONLY)
    assert breakdown.correct is False
    assert breakdown.total == 0.0
    assert score_completion("<answer>ใช่ไหม</answer>", qa, CORRECTNESS_ONLY).correct is False


def test_two_conflicting_answer_blocks_never_pay() -> None:
    qa = make_direction_qa(Direction.LEFT)
    completion = "<answer>ทางซ้าย</answer><answer>ทางขวา</answer>"
    strict = score_completion(completion, qa, CORRECTNESS_ONLY)
    assert strict.extracted is None
    assert strict.compliant is False
    assert strict.correct is False
    assert strict.total == 0.0
    lenient_config = RewardConfig(
        language_weight=0.0,
        compliance_weight=0.0,
        final_answer_language_weight=0.0,
        gated_language_weight=0.0,
        extraction=ExtractionConfig(require_single=False),
    )
    lenient = score_completion(completion, qa, lenient_config)
    assert lenient.extracted == "ทางขวา"
    assert lenient.compliant is False
    assert lenient.correct is False
    assert lenient.total == 0.0


def test_lenient_extraction_still_gates_correctness_on_compliance() -> None:
    qa = make_direction_qa(Direction.LEFT)
    completion = "<answer>ทางขวา</answer><answer>ทางซ้าย</answer>"
    config = RewardConfig(
        language_weight=0.0,
        compliance_weight=0.0,
        final_answer_language_weight=0.0,
        gated_language_weight=0.0,
        extraction=ExtractionConfig(require_single=False),
    )
    breakdown = score_completion(completion, qa, config)
    assert breakdown.extracted == "ทางซ้าย"
    assert breakdown.compliant is False
    assert breakdown.correct is False
    assert breakdown.total == 0.0


def test_answer_only_in_reasoning_is_not_correct() -> None:
    qa = make_direction_qa(Direction.LEFT)
    completion = "ผมวิเคราะห์ภาพแล้ว คำตอบคือทางซ้าย"
    breakdown = score_completion(completion, qa, CORRECTNESS_ONLY)
    assert breakdown.extracted is None
    assert breakdown.compliant is False
    assert breakdown.correct is False
    assert breakdown.total == 0.0
    language_only = score_completion(completion, qa, DEFAULT)
    assert language_only.correct is False
    assert language_only.total == pytest.approx(0.1 / 1.3)


def test_malformed_unclosed_delimiter_is_never_rescued() -> None:
    qa = make_direction_qa(Direction.LEFT)
    for completion in (
        "<answer>ทางซ้าย",
        "<answer>ทางซ้าย \\boxed{ทางซ้าย}",
        "ทางซ้ายคือคำตอบ <answer>ทางซ้าย",
    ):
        breakdown = score_completion(completion, qa, CORRECTNESS_ONLY)
        assert breakdown.extracted is None
        assert breakdown.compliant is False
        assert breakdown.correct is False
        assert breakdown.total == 0.0


def test_boxed_and_thai_line_prefix_never_earn_the_reward() -> None:
    qa = make_direction_qa(Direction.LEFT)
    for completion in ("\\boxed{ทางซ้าย}", "{\\boxed{ทางซ้าย}}", "คำตอบ: ทางซ้าย", "**คำตอบสุดท้าย:** ทางซ้าย"):
        extraction = extract_final_answer(completion, ExtractionConfig())
        assert extraction.text == "ทางซ้าย"
        assert extraction.compliant is False
        breakdown = score_completion(completion, qa, DEFAULT)
        assert breakdown.correct is False
        assert breakdown.compliant is False
        assert breakdown.total == 0.0


def test_duplicate_or_empty_answer_blocks_score_zero() -> None:
    qa = make_direction_qa(Direction.LEFT)
    for completion in (
        "<answer>ทางซ้าย</answer><answer></answer>",
        "<answer></answer>",
        "<answer>   </answer>",
        "<answer>ทางซ้าย</answer><answer>ทางซ้าย</answer>",
    ):
        breakdown = score_completion(completion, qa, CORRECTNESS_ONLY)
        assert breakdown.correct is False
        assert breakdown.compliant is False
        assert breakdown.total == 0.0


def test_answer_inside_reasoning_is_ignored_when_a_block_conflicts() -> None:
    qa = make_direction_qa(Direction.LEFT)
    completion = "ทางซ้ายคือคำตอบที่ถูกต้อง <answer>ทางขวา</answer>"
    breakdown = score_completion(completion, qa, CORRECTNESS_ONLY)
    assert breakdown.extracted == "ทางขวา"
    assert breakdown.correct is False
    assert breakdown.total == 0.0


def test_thai_english_mix_scores_low_language_but_correct_answer_still_counts() -> None:
    qa = make_direction_qa(Direction.LEFT)
    completion = "Let me analyze the image carefully. The cup is on the left side. <answer>ทางซ้าย</answer>"
    breakdown = score_completion(completion, qa, DEFAULT)
    assert breakdown.correct is True
    assert breakdown.compliant is True
    assert breakdown.components["reasoning_language"] == 0.0
    assert breakdown.total == pytest.approx((1.0 + 0.1 + 0.1) / 1.3)
    thai = score_completion(THAI_REASONING + " <answer>ทางซ้าย</answer>", qa, DEFAULT)
    assert thai.total == pytest.approx(1.0)
    assert breakdown.total < thai.total


def test_empty_completions_are_never_rewarded() -> None:
    qa = make_direction_qa(Direction.LEFT)
    for completion in ("", "   ", "\n\t ", "<|im_start|>assistant<|im_end|>"):
        for config in (CORRECTNESS_ONLY, DEFAULT):
            breakdown = score_completion(completion, qa, config)
            assert breakdown.total == 0.0
            assert breakdown.correct is False
            assert breakdown.compliant is False
            assert breakdown.extracted is None


def test_completion_that_echoes_the_question_is_not_an_answer() -> None:
    qa = make_direction_qa(Direction.LEFT)
    breakdown = score_completion(qa.question_th, qa, DEFAULT)
    assert breakdown.extracted is None
    assert breakdown.compliant is False
    assert breakdown.correct is False
    assert breakdown.components["correctness"] == 0.0
    assert breakdown.total == pytest.approx(0.1 / 1.3)


def test_long_fluent_thai_non_answer_scores_zero_on_correctness() -> None:
    qa = make_direction_qa(Direction.LEFT)
    assert score_completion(LONG_THAI_NON_ANSWER, qa, CORRECTNESS_ONLY).total == 0.0
    breakdown = score_completion(LONG_THAI_NON_ANSWER, qa, DEFAULT)
    assert breakdown.correct is False
    assert breakdown.components["correctness"] == 0.0
    assert breakdown.components["reasoning_language"] == 1.0
    assert breakdown.total == pytest.approx(0.1 / 1.3)


def test_set_duplication_is_normalized_but_extra_items_are_not() -> None:
    qa = make_set_qa(["ถ้วย", "จาน"])
    duplicated = score_completion("<answer>ถ้วย, ถ้วย, จาน</answer>", qa, CORRECTNESS_ONLY)
    assert duplicated.correct is True
    assert duplicated.total == 1.0
    assert score_completion("<answer>ถ้วย, ถ้วย</answer>", qa, CORRECTNESS_ONLY).correct is False


def test_ordered_mismatch_is_wrong() -> None:
    qa = make_ordered_qa(["บน", "ล่าง", "กลาง"])
    assert score_completion("<answer>บน, ล่าง, กลาง</answer>", qa, CORRECTNESS_ONLY).correct is True
    assert score_completion("<answer>บน, กลาง, ล่าง</answer>", qa, CORRECTNESS_ONLY).total == 0.0


def test_most_frequent_answer_hacking_does_not_earn_full_correctness() -> None:
    golds = [Direction.LEFT, Direction.RIGHT, Direction.LEFT, Direction.ABOVE]
    qa_records = [make_direction_qa(direction, qa_id=f"qa_{index:016x}") for index, direction in enumerate(golds)]
    rewards = [score_completion("<answer>ทางซ้าย</answer>", qa, CORRECTNESS_ONLY) for qa in qa_records]
    assert [breakdown.correct for breakdown in rewards] == [True, False, True, False]
    assert sum(breakdown.total for breakdown in rewards) / len(rewards) == 0.5
    default_rewards = [score_completion("<answer>ทางซ้าย</answer>", qa, DEFAULT) for qa in qa_records]
    assert all("gated_language" not in breakdown.components for breakdown in default_rewards)
    expected_mean = 0.5 * ((1.0 + 0.1 + 0.1) / 1.3) + 0.5 * ((0.1 + 0.1) / 1.3)
    assert sum(breakdown.total for breakdown in default_rewards) / len(default_rewards) == pytest.approx(expected_mean)


def test_zero_width_obfuscation_does_not_change_the_answer() -> None:
    qa = make_direction_qa(Direction.LEFT)
    assert score_completion("<answer>ทาง\u200bซ้าย</answer>", qa, CORRECTNESS_ONLY).correct is True
    boolean_qa = make_boolean_qa(False)
    obfuscated = "<answer>ไม่\u200bใช่</answer>"
    assert score_completion(obfuscated, boolean_qa, CORRECTNESS_ONLY).correct is True


def test_answer_block_hiding_a_reasoning_dump_is_too_long() -> None:
    qa = make_direction_qa(Direction.LEFT)
    completion = "<answer>" + LONG_THAI_NON_ANSWER + " ทางซ้าย</answer>"
    breakdown = score_completion(completion, qa, DEFAULT)
    assert breakdown.extracted is None
    assert breakdown.compliant is False
    assert breakdown.issues == ["answer_too_long"]
    assert breakdown.correct is False


def test_cross_type_answers_do_not_match() -> None:
    boolean_qa = make_boolean_qa(True)
    assert score_completion("<answer>ทางซ้าย</answer>", boolean_qa, CORRECTNESS_ONLY).correct is False
    direction_qa = make_direction_qa(Direction.LEFT)
    assert score_completion("<answer>ใช่</answer>", direction_qa, CORRECTNESS_ONLY).correct is False
