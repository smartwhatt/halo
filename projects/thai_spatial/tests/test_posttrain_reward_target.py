"""Post-training reward target: the objective's composition, Thai final answer, group statistics.

The objective pays correctness 1.0, valid format 0.1, Thai reasoning 0.1 and a Thai
(or script-neutral) final answer 0.1, normalized by their 1.30 sum, and has an
answer-correctness-only control config. These tests pin that table, the new
`final_answer_language` component against a Latin-only answer, the retired
`gated_language` field, and the per-question group statistics the difficulty analysis
reads. Correctness stays language-independent where the answer parser already accepts
a Latin surface (an English LABEL value, a boolean "yes"); the DIRECTION parser accepts
Thai surfaces only by design, which `tests/test_normalization.py` pins.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.score_completions import CompletionRow, main, score_rows, summarize
from tests.support import make_qa_record
from thai_spatial.config import load_config
from thai_spatial.rewards.components import RewardConfig, score_final_answer_language
from thai_spatial.rewards.composite import score_completion
from thai_spatial.rewards.extraction import ExtractionConfig, extract_final_answer
from thai_spatial.rewards.language import answer_language_score
from thai_spatial.schemas import AnswerType, Direction, QARecord, SymbolicAnswer, write_jsonl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REWARD_CONFIG_PATH = PROJECT_ROOT / "configs" / "rl" / "rewards.yaml"
CORRECTNESS_ONLY_CONFIG_PATH = PROJECT_ROOT / "configs" / "rl" / "rewards_correctness_only.yaml"
THAI_REASONING = "จากภาพถ้วยอยู่ทางซ้ายของจานอย่างชัดเจน"
LATIN_REASONING = "Looking at the image, the cup sits to the left of the plate."
#: The reward JSONL row contract scripts/export_halo.py consumes; it must not change.
REWARD_ROW_KEYS = {
    "qa_id",
    "sample_index",
    "reward",
    "components",
    "correct",
    "compliant",
    "language_score",
    "extracted_answer",
    "issues",
}


def make_direction_qa(direction: Direction, *, qa_id: str = "qa_" + "1" * 16) -> QARecord:
    base = make_qa_record()
    return replace(
        base,
        qa_id=qa_id,
        question_th="ถ้วยอยู่ทางไหนของจาน",
        answer_th="ทางซ้าย" if direction is Direction.LEFT else "ทางขวา",
        answer_symbolic=SymbolicAnswer(type=AnswerType.DIRECTION, value=direction),
    )


def make_boolean_qa(value: bool, *, qa_id: str = "qa_" + "2" * 16) -> QARecord:
    base = make_qa_record()
    return replace(
        base,
        qa_id=qa_id,
        answer_th="ใช่" if value else "ไม่ใช่",
        answer_symbolic=SymbolicAnswer(type=AnswerType.BOOLEAN, value=value),
    )


def make_count_qa(value: int, *, qa_id: str = "qa_" + "3" * 16) -> QARecord:
    base = make_qa_record()
    return replace(
        base,
        qa_id=qa_id,
        answer_th=str(value),
        answer_symbolic=SymbolicAnswer(type=AnswerType.COUNT, value=value),
    )


def make_label_qa(label_th: str = "ถ้วย", value: str = "cup", *, qa_id: str = "qa_" + "4" * 16) -> QARecord:
    base = make_qa_record()
    return replace(
        base,
        qa_id=qa_id,
        answer_th=label_th,
        answer_symbolic=SymbolicAnswer(type=AnswerType.LABEL, value=value, label_th=label_th),
        answer_aliases_th=[value],
    )


def objective_config() -> RewardConfig:
    return RewardConfig.from_mapping(load_config(REWARD_CONFIG_PATH).data)


def correctness_only_config() -> RewardConfig:
    return RewardConfig.from_mapping(load_config(CORRECTNESS_ONLY_CONFIG_PATH).data)


def extracted(completion: str):
    return extract_final_answer(completion, ExtractionConfig())


def _scored_row(qa_id: str, reward: float, correct: bool, *, component: float | None = None) -> dict[str, object]:
    """A minimal scored row shaped like `scripts.score_completions._reward_row` output."""
    return {
        "qa_id": qa_id,
        "reward": reward,
        "components": {"correctness": float(correct) if component is None else component},
        "correct": correct,
        "compliant": True,
        "issues": [],
    }


def _completion_row(qa_id: str, sample_index: int, completion: str) -> CompletionRow:
    return CompletionRow(qa_id=qa_id, sample_index=sample_index, completion=completion, source_line=sample_index + 1)


# --- weight table ------------------------------------------------------------------------


def test_objective_config_pins_the_target_weight_table() -> None:
    config = objective_config()
    assert config.correctness_weight == 1.0
    assert config.compliance_weight == 0.1
    assert config.language_weight == 0.1
    assert config.final_answer_language_weight == 0.1
    assert config.gated_language_weight == 0.0
    assert config.process_reward_weight == 0.0
    assert config.weight_total() == pytest.approx(1.3)


def test_dataclass_defaults_match_the_objective_weight_table() -> None:
    config = RewardConfig()
    assert config.correctness_weight == 1.0
    assert config.compliance_weight == 0.1
    assert config.language_weight == 0.1
    assert config.final_answer_language_weight == 0.1
    assert config.gated_language_weight == 0.0
    assert config.process_reward_weight == 0.0
    assert config.weight_total() == pytest.approx(1.3)


def test_normalized_shares_are_correctness_ten_aux_weight() -> None:
    weights = objective_config().normalized_weights()
    assert weights["correctness"] == pytest.approx(1.0 / 1.3)
    for name in ("answer_compliance", "reasoning_language", "final_answer_language"):
        assert weights[name] == pytest.approx(0.1 / 1.3)
        assert weights["correctness"] == pytest.approx(10 * weights[name])
    assert weights["gated_language"] == 0.0
    assert weights["process_reward"] == 0.0
    assert sum(weights.values()) == pytest.approx(1.0)
    assert {name for name, weight in weights.items() if weight > 0.0} == {
        "correctness",
        "answer_compliance",
        "reasoning_language",
        "final_answer_language",
    }


def test_correctness_only_control_config_pins_pure_correctness() -> None:
    config = correctness_only_config()
    assert config.correctness_weight == 1.0
    assert config.language_weight == 0.0
    assert config.compliance_weight == 0.0
    assert config.final_answer_language_weight == 0.0
    assert config.gated_language_weight == 0.0
    assert config.process_reward_weight == 0.0
    assert config.weight_total() == 1.0
    assert config.normalized_weights() == {
        "correctness": 1.0,
        "reasoning_language": 0.0,
        "answer_compliance": 0.0,
        "final_answer_language": 0.0,
        "gated_language": 0.0,
        "process_reward": 0.0,
    }


def test_new_component_weight_is_config_declared_and_validated() -> None:
    config = RewardConfig.from_mapping({"final_answer_language_weight": 0.0})
    assert config.final_answer_language_weight == 0.0
    with pytest.raises(ValueError, match="unknown key"):
        RewardConfig.from_mapping({"final_answer_language": 0.1})
    with pytest.raises(ValueError, match="non-negative"):
        RewardConfig(final_answer_language_weight=-0.1)
    with pytest.raises(ValueError, match="must be a number"):
        RewardConfig(final_answer_language_weight="high")  # type: ignore[arg-type]


# --- the Thai final-answer component -----------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ทางซ้าย", 1.0),
        ("ใช่", 1.0),
        ("3", 1.0),
        ("12.5", 1.0),
        ("-4", 1.0),
        ("โต๊ะ IKEA", 1.0),
        ("ถ้วย cup ทางซ้าย", 1.0),
        ("left", 0.0),
        ("cup", 0.0),
        ("The answer is left", 0.0),
        ("", 0.0),
        ("   ", 0.0),
    ],
)
def test_final_answer_language_classifies_the_answer_script(text: str, expected: float) -> None:
    assert answer_language_score(text) == expected


def test_final_answer_language_component_scores_only_compliant_extractions() -> None:
    compliant = extracted("<answer>ทางซ้าย</answer>")
    assert score_final_answer_language(compliant) == 1.0
    assert score_final_answer_language(extracted("<answer>left</answer>")) == 0.0
    # Extracted but non-compliant surfaces never collect the bonus.
    assert score_final_answer_language(extracted("\\boxed{ทางซ้าย}")) == 0.0
    assert score_final_answer_language(extracted("คำตอบ: ทางซ้าย")) == 0.0
    assert score_final_answer_language(extracted("<answer>ทางซ้าย")) == 0.0
    assert score_final_answer_language(extracted("<answer>ทางซ้าย</answer><answer>ทางซ้าย</answer>")) == 0.0
    assert score_final_answer_language(extracted("")) == 0.0


def test_component_appears_in_breakdown_only_when_its_weight_is_positive() -> None:
    qa = make_direction_qa(Direction.LEFT)
    completion = THAI_REASONING + " <answer>ทางซ้าย</answer>"
    active = score_completion(completion, qa, RewardConfig())
    assert active.components["final_answer_language"] == 1.0
    disabled = RewardConfig(final_answer_language_weight=0.0)
    assert "final_answer_language" not in score_completion(completion, qa, disabled).components


def test_correct_thai_answer_with_latin_reasoning_keeps_the_final_answer_bonus() -> None:
    qa = make_direction_qa(Direction.LEFT)
    breakdown = score_completion(LATIN_REASONING + " <answer>ทางซ้าย</answer>", qa, objective_config())
    assert breakdown.correct is True
    assert breakdown.compliant is True
    assert breakdown.components["reasoning_language"] < 1.0
    assert breakdown.components["final_answer_language"] == 1.0
    assert breakdown.total == pytest.approx((1.0 + 0.1 + 0.1) / 1.3)
    full_thai = score_completion(THAI_REASONING + " <answer>ทางซ้าย</answer>", qa, objective_config())
    assert full_thai.total == pytest.approx(1.0)
    assert full_thai.total > breakdown.total


def test_correct_latin_answer_keeps_correctness_and_loses_only_the_final_answer_bonus() -> None:
    # An English LABEL value is a real Latin surface correctness accepts; the DIRECTION
    # parser is Thai-surface-only by existing design, so this is the Latin-correct case.
    qa = make_label_qa()
    latin = score_completion("<answer>cup</answer>", qa, objective_config())
    thai = score_completion("<answer>ถ้วย</answer>", qa, objective_config())
    assert latin.correct is True and thai.correct is True
    assert latin.extracted == "cup" and thai.extracted == "ถ้วย"
    assert latin.components["final_answer_language"] == 0.0
    assert thai.components["final_answer_language"] == 1.0
    assert latin.total == pytest.approx((1.0 + 0.1) / 1.3)
    assert thai.total == pytest.approx((1.0 + 0.1 + 0.1) / 1.3)
    assert thai.total - latin.total == pytest.approx(0.1 / 1.3)
    boolean = score_completion("<answer>yes</answer>", make_boolean_qa(True), objective_config())
    assert boolean.correct is True
    assert boolean.components["final_answer_language"] == 0.0


def test_numeric_count_answer_keeps_full_final_answer_credit() -> None:
    qa = make_count_qa(3)
    digits = score_completion("<answer>3</answer>", qa, objective_config())
    assert digits.correct is True
    assert digits.components["final_answer_language"] == 1.0
    assert digits.total == pytest.approx((1.0 + 0.1 + 0.1) / 1.3)
    thai_word = score_completion("<answer>สาม</answer>", qa, objective_config())
    assert thai_word.correct is True
    assert thai_word.components["final_answer_language"] == 1.0
    # Script-neutral even when the symbolic value does not parse: no letter, no penalty.
    decimal = score_completion("<answer>12.5</answer>", qa, objective_config())
    assert decimal.correct is False
    assert decimal.components["final_answer_language"] == 1.0
    assert decimal.total == pytest.approx((0.1 + 0.1) / 1.3)


def test_answer_only_inside_reasoning_never_earns_correctness() -> None:
    qa = make_direction_qa(Direction.LEFT)
    breakdown = score_completion("ผมวิเคราะห์ภาพแล้ว คำตอบคือทางซ้าย", qa, objective_config())
    assert breakdown.correct is False
    assert breakdown.compliant is False
    assert breakdown.extracted is None
    assert breakdown.components["correctness"] == 0.0
    assert breakdown.components["final_answer_language"] == 0.0
    assert breakdown.total == pytest.approx(0.1 / 1.3)


def test_duplicate_conflicting_and_fallback_answers_are_non_compliant_zero() -> None:
    qa = make_direction_qa(Direction.LEFT)
    config = objective_config()
    for completion in (
        "<answer>ทางซ้าย</answer><answer>ทางขวา</answer>",
        "<answer>ทางซ้าย</answer><answer>ทางซ้าย</answer>",
        "\\boxed{ทางซ้าย}",
        "คำตอบ: ทางซ้าย",
        "**คำตอบสุดท้าย:** ทางซ้าย",
        "<answer>ทางซ้าย",
    ):
        breakdown = score_completion(completion, qa, config)
        assert breakdown.correct is False, completion
        assert breakdown.compliant is False, completion
        assert breakdown.components["correctness"] == 0.0, completion
        assert breakdown.components["final_answer_language"] == 0.0, completion
        assert breakdown.total == 0.0, completion


def test_correctness_only_control_gives_exactly_one_or_zero() -> None:
    config = correctness_only_config()
    direction = make_direction_qa(Direction.LEFT)
    for completion in (
        THAI_REASONING + " <answer>ทางซ้าย</answer>",
        "Let me look carefully at the image. <answer>ทางซ้าย</answer>",
        "<answer>ทางซ้าย</answer>",
    ):
        assert score_completion(completion, direction, config).total == 1.0
    for completion in (
        THAI_REASONING + " <answer>ทางขวา</answer>",
        "<answer>ทางขวา</answer>",
        THAI_REASONING + " \\boxed{ทางซ้าย}",
        "ผมวิเคราะห์ภาพแล้ว คำตอบคือทางซ้าย",
        "",
    ):
        assert score_completion(completion, direction, config).total == 0.0
    # Format is a gate, not a reward: a well-formed wrong answer still scores exactly 0.
    wrong = score_completion("<answer>ทางขวา</answer>", direction, config)
    assert wrong.compliant is True
    assert wrong.components == {"correctness": 0.0}


def test_retired_gated_language_field_still_pays_when_configured() -> None:
    config = RewardConfig(
        correctness_weight=0.0,
        language_weight=0.0,
        compliance_weight=0.0,
        final_answer_language_weight=0.0,
        gated_language_weight=1.0,
    )
    qa = make_direction_qa(Direction.LEFT)
    correct = score_completion(THAI_REASONING + " <answer>ทางซ้าย</answer>", qa, config)
    assert correct.total == 1.0
    assert correct.components == {"gated_language": 1.0}
    wrong = score_completion(THAI_REASONING + " <answer>ทางขวา</answer>", qa, config)
    assert wrong.total == 0.0
    assert wrong.components == {"gated_language": 0.0}


def test_every_correct_answer_outranks_every_wrong_answer() -> None:
    config = objective_config()
    direction = make_direction_qa(Direction.LEFT)
    label = make_label_qa()
    scores = {
        "thai_correct": score_completion(THAI_REASONING + " <answer>ทางซ้าย</answer>", direction, config).total,
        "latin_correct": score_completion("<answer>cup</answer>", label, config).total,
        "thai_wrong": score_completion(THAI_REASONING + " <answer>ทางขวา</answer>", direction, config).total,
        "hidden_answer": score_completion(THAI_REASONING, direction, config).total,
    }
    assert scores["thai_correct"] > scores["latin_correct"] > scores["thai_wrong"] > scores["hidden_answer"]
    assert scores["thai_correct"] == pytest.approx(1.0)
    assert scores["latin_correct"] == pytest.approx(1.1 / 1.3)
    assert scores["thai_wrong"] == pytest.approx(0.3 / 1.3)
    assert scores["hidden_answer"] == pytest.approx(0.1 / 1.3)


# --- reward row contract and group statistics --------------------------------------------


def test_reward_row_contract_is_unchanged() -> None:
    qa = make_direction_qa(Direction.LEFT)
    rows = score_rows(
        [
            _completion_row(qa.qa_id, 0, THAI_REASONING + " <answer>ทางซ้าย</answer>"),
            _completion_row(qa.qa_id, 1, THAI_REASONING + " <answer>ทางขวา</answer>"),
        ],
        {qa.qa_id: qa},
        objective_config(),
    )
    assert rows[0].keys() == REWARD_ROW_KEYS
    assert set(rows[0]["components"]) == {
        "correctness",
        "reasoning_language",
        "answer_compliance",
        "final_answer_language",
    }
    assert rows[0]["correct"] is True
    assert rows[1]["correct"] is False
    assert json.dumps(rows, ensure_ascii=False)


def test_group_statistics_split_by_qa_id() -> None:
    direction = make_direction_qa(Direction.LEFT, qa_id="qa_" + "1" * 16)
    count = make_count_qa(3, qa_id="qa_" + "2" * 16)
    boolean = make_boolean_qa(True, qa_id="qa_" + "3" * 16)
    completions = [
        _completion_row(direction.qa_id, 0, THAI_REASONING + " <answer>ทางซ้าย</answer>"),
        _completion_row(direction.qa_id, 1, THAI_REASONING + " <answer>ทางซ้าย</answer>"),
        _completion_row(direction.qa_id, 2, THAI_REASONING + " <answer>ทางขวา</answer>"),
        _completion_row(direction.qa_id, 3, THAI_REASONING + " <answer>ทางขวา</answer>"),
        *[_completion_row(count.qa_id, index, THAI_REASONING + " <answer>9</answer>") for index in range(4)],
        *[_completion_row(boolean.qa_id, index, THAI_REASONING + " <answer>ใช่</answer>") for index in range(4)],
    ]
    qa_by_id = {record.qa_id: record for record in (direction, count, boolean)}
    rows = score_rows(completions, qa_by_id, objective_config())
    groups = summarize(rows)["groups"]

    wrong_reward = 0.3 / 1.3
    assert groups["num_groups"] == 3
    assert groups["num_samples"] == 12
    assert groups["mean_group_size"] == 4.0
    # The direction group mixes 2 correct and 2 wrong samples; the count group is all
    # wrong (and all-equal); the boolean group is all correct (and all-equal).
    assert groups["mixed_reward_group_rate"] == pytest.approx(1 / 3)
    assert groups["all_wrong_group_rate"] == pytest.approx(1 / 3)
    assert groups["zero_variance_group_rate"] == pytest.approx(2 / 3)
    assert groups["mean_group_success"] == pytest.approx(0.5)
    direction_group_mean = (2 * 1.0 + 2 * wrong_reward) / 4
    assert groups["group_reward"]["mean"] == pytest.approx((direction_group_mean + wrong_reward + 1.0) / 3, abs=2e-6)
    assert groups["group_reward"]["p50"] == pytest.approx(direction_group_mean, abs=2e-6)
    assert groups["group_reward"]["min"] == pytest.approx(wrong_reward, abs=2e-6)
    assert groups["group_reward"]["max"] == 1.0
    assert groups["component_means"]["correctness"] == pytest.approx(0.5)
    assert groups["component_means"]["reasoning_language"] == 1.0
    assert groups["component_means"]["answer_compliance"] == 1.0
    assert groups["component_means"]["final_answer_language"] == 1.0


def test_an_all_equal_reward_group_counts_as_zero_variance() -> None:
    rows = [
        # Equal rewards but mixed correctness: mixed by correctness, zero variance by reward.
        _scored_row("qa_0000000000000001", 0.5, True),
        _scored_row("qa_0000000000000001", 0.5, False),
        # Different rewards: mixed and not zero variance.
        _scored_row("qa_0000000000000002", 1.0, True),
        _scored_row("qa_0000000000000002", 0.0, False),
    ]
    groups = summarize(rows)["groups"]
    assert groups["zero_variance_group_rate"] == 0.5
    assert groups["mixed_reward_group_rate"] == 1.0
    assert groups["all_wrong_group_rate"] == 0.0
    assert groups["mean_group_success"] == 0.5
    assert groups["group_reward"]["mean"] == 0.5
    assert groups["group_reward"]["min"] == 0.5
    assert groups["group_reward"]["max"] == 0.5
    assert groups["component_means"]["correctness"] == 0.5


def test_group_statistics_need_the_qa_group_key() -> None:
    with pytest.raises(ValueError, match="no qa_id"):
        summarize(
            [
                {
                    "reward": 1.0,
                    "components": {"correctness": 1.0},
                    "correct": True,
                    "compliant": True,
                    "issues": [],
                }
            ]
        )


def test_empty_summary_has_empty_group_statistics() -> None:
    summary = summarize([])
    assert summary["count"] == 0
    assert summary["warnings"] == ["no completions were scored"]
    assert summary["groups"] == {
        "num_groups": 0,
        "num_samples": 0,
        "mean_group_size": 0.0,
        "mixed_reward_group_rate": 0.0,
        "zero_variance_group_rate": 0.0,
        "all_wrong_group_rate": 0.0,
        "mean_group_success": 0.0,
        "group_reward": {"mean": 0.0, "p10": 0.0, "p50": 0.0, "p90": 0.0, "min": 0.0, "max": 0.0},
        "component_means": {},
    }


def test_correctness_only_control_scores_through_the_cli(tmp_path: Path) -> None:
    qa = make_direction_qa(Direction.LEFT, qa_id="qa_0000000000000001")
    qa_path = tmp_path / "qa.jsonl"
    write_jsonl(qa_path, [qa])
    completions_path = tmp_path / "completions.jsonl"
    completions_path.write_text(
        "\n".join(
            json.dumps(
                {"qa_id": qa.qa_id, "sample_index": sample_index, "completion": completion},
                ensure_ascii=False,
            )
            for sample_index, completion in enumerate(
                (THAI_REASONING + " <answer>ทางซ้าย</answer>", THAI_REASONING + " <answer>ทางขวา</answer>")
            )
        )
        + "\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "rewards.jsonl"
    summary_path = tmp_path / "summary.json"
    assert (
        main(
            [
                "--qa",
                str(qa_path),
                "--completions",
                str(completions_path),
                "--config",
                str(CORRECTNESS_ONLY_CONFIG_PATH),
                "--output",
                str(output_path),
                "--summary",
                str(summary_path),
            ]
        )
        == 0
    )
    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines() if line]
    assert [row["reward"] for row in rows] == [1.0, 0.0]
    assert rows[0]["components"] == {"correctness": 1.0}
    assert rows[1]["components"] == {"correctness": 0.0}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert set(summary["components"]) == {"correctness"}
    assert summary["groups"]["num_groups"] == 1
    assert summary["groups"]["mixed_reward_group_rate"] == 1.0
    assert summary["groups"]["zero_variance_group_rate"] == 0.0
    assert summary["groups"]["mean_group_success"] == 0.5
    assert summary["config"]["sha256"]
