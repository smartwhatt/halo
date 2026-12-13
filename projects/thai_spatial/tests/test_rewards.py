"""Reward contract: extraction, Thai language scoring, components, composite, CLI."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.score_completions import main, read_completions, score_rows, summarize
from tests.support import make_qa_record
from thai_spatial.config import load_config
from thai_spatial.rewards.components import (
    RewardConfig,
    gated_language_bonus,
    resolve_process_reward,
    score_answer_compliance,
    score_correctness,
    score_process_reward,
    score_reasoning_language,
)
from thai_spatial.rewards.composite import score_completion
from thai_spatial.rewards.extraction import ExtractionConfig, extract_final_answer
from thai_spatial.rewards.language import LanguageConfig, language_consistency, thai_ratio
from thai_spatial.schemas import AnswerType, Direction, QARecord, SymbolicAnswer, write_jsonl

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REWARD_CONFIG_PATH = PROJECT_ROOT / "configs" / "rl" / "rewards.yaml"
THAI_REASONING = "จากภาพถ้วยอยู่ทางซ้ายของจานอย่างชัดเจน"
THAI_WRONG_REASONING = "จากภาพถ้วยไม่ได้อยู่ทางซ้ายของจานเลย"


def make_direction_qa(direction: Direction, *, qa_id: str | None = None) -> QARecord:
    base = make_qa_record()
    return replace(
        base,
        qa_id=qa_id or base.qa_id,
        question_th="ถ้วยอยู่ทางไหนของจาน",
        answer_th=THAI_REASONING,
        answer_symbolic=SymbolicAnswer(type=AnswerType.DIRECTION, value=direction),
    )


def make_boolean_qa(value: bool, *, qa_id: str | None = None) -> QARecord:
    base = make_qa_record()
    return replace(
        base,
        qa_id=qa_id or base.qa_id,
        answer_th="ใช่" if value else "ไม่ใช่",
        answer_symbolic=SymbolicAnswer(type=AnswerType.BOOLEAN, value=value),
    )


def make_count_qa(value: int, *, qa_id: str | None = None) -> QARecord:
    base = make_qa_record()
    return replace(
        base,
        qa_id=qa_id or base.qa_id,
        answer_th=str(value),
        answer_symbolic=SymbolicAnswer(type=AnswerType.COUNT, value=value),
    )


def make_label_qa(label_th: str, value: str, *, aliases: list[str] | None = None) -> QARecord:
    base = make_qa_record()
    return replace(
        base,
        answer_th=label_th,
        answer_symbolic=SymbolicAnswer(type=AnswerType.LABEL, value=value, label_th=label_th),
        answer_aliases_th=list(aliases or []),
    )


def make_set_qa(
    values: list[str],
    *,
    symbolic_surfaces: dict[str, list[str]] | None = None,
) -> QARecord:
    base = make_qa_record()
    return replace(
        base,
        answer_th=", ".join(values),
        answer_symbolic=SymbolicAnswer(type=AnswerType.SET, value=values),
        symbolic_surfaces=dict(symbolic_surfaces or {}),
    )


def make_ordered_qa(
    values: list[str],
    *,
    symbolic_surfaces: dict[str, list[str]] | None = None,
) -> QARecord:
    base = make_qa_record()
    return replace(
        base,
        answer_th=", ".join(values),
        answer_symbolic=SymbolicAnswer(type=AnswerType.ORDERED, value=values),
        symbolic_surfaces=dict(symbolic_surfaces or {}),
    )


def correctness_only_config() -> RewardConfig:
    return RewardConfig(
        language_weight=0.0,
        compliance_weight=0.0,
        final_answer_language_weight=0.0,
        gated_language_weight=0.0,
    )


def all_components_config() -> RewardConfig:
    return RewardConfig(
        correctness_weight=1.0,
        language_weight=1.0,
        compliance_weight=1.0,
        final_answer_language_weight=1.0,
        gated_language_weight=1.0,
    )


def extracted(completion: str, config: ExtractionConfig | None = None):
    return extract_final_answer(completion, config or ExtractionConfig())


@pytest.mark.parametrize(
    ("completion", "text", "raw", "issues"),
    [
        ("<answer>ทางซ้าย</answer>", "ทางซ้าย", "ทางซ้าย", []),
        ("<answer> ทางซ้าย </answer>", "ทางซ้าย", " ทางซ้าย ", []),
        ("คิดแล้ว <answer>ทางซ้าย</answer>", "ทางซ้าย", "ทางซ้าย", []),
        ("<answer>ทางซ้าย</answer> แล้วก็พูดต่อ", "ทางซ้าย", "ทางซ้าย", []),
        ("<answer>ใช่ครับ</answer>", "ใช่", "ใช่ครับ", []),
        ("<|im_start|>assistant\n<answer>ใช่</answer><|im_end|>", "ใช่", "ใช่", []),
        ("<|im_start|>assistant\n<answer>ใช่</answer><|im_end|>", "ใช่", "ใช่", []),
    ],
)
def test_extracts_compliant_answer(completion: str, text: str, raw: str, issues: list[str]) -> None:
    result = extracted(completion)
    assert result.text == text
    assert result.raw == raw
    assert result.compliant is True
    assert result.issues == issues


@pytest.mark.parametrize(
    ("completion", "raw", "issues"),
    [
        ("<answer>ทางซ้าย</answer><answer>ทางขวา</answer>", "ทางขวา", ["multiple_answers"]),
        ("<answer>ทางซ้าย</answer><answer></answer>", "ทางซ้าย", ["empty_answer", "multiple_answers"]),
        ("<answer>ทางซ้าย", "ทางซ้าย", ["unclosed_answer"]),
        ("<answer>  </answer>", "", ["empty_answer"]),
        ("<answer>ก<answer>ข</answer>", "", ["nested_answer"]),
        ("ทางซ้าย</answer>", "", ["orphan_end_delimiter"]),
        ("ไม่มีคำตอบในข้อความนี้", "", ["no_answer"]),
    ],
)
def test_malformed_answers_are_non_compliant(completion: str, raw: str, issues: list[str]) -> None:
    result = extracted(completion)
    assert result.text is None
    assert result.raw == raw
    assert result.compliant is False
    assert result.issues == issues


def test_duplicate_answer_keeps_last_block_only_when_lenient() -> None:
    completion = "<answer>ทางซ้าย</answer><answer>ทางขวา</answer>"
    strict = extract_final_answer(completion, ExtractionConfig())
    lenient = extract_final_answer(completion, ExtractionConfig(require_single=False))
    assert strict.text is None
    assert strict.compliant is False
    assert lenient.text == "ทางขวา"
    assert lenient.compliant is False
    assert lenient.issues == ["multiple_answers"]


def test_unclosed_answer_is_never_replaced_by_a_later_fallback() -> None:
    result = extracted("กำลังคิด <answer>ผิด \\boxed{ถูก}")
    assert result.text is None
    assert result.compliant is False
    assert result.issues == ["unclosed_answer"]


def test_fallbacks_are_extracted_but_never_compliant() -> None:
    boxed = extracted("คิดแล้ว \\boxed{3}")
    assert boxed.text == "3"
    assert boxed.raw == "3"
    assert boxed.compliant is False
    assert boxed.issues == ["fallback_boxed"]
    thai_prefix = extracted("วิเคราะห์ภาพแล้ว\nคำตอบ: ใช่")
    assert thai_prefix.text == "ใช่"
    assert thai_prefix.compliant is False
    assert thai_prefix.issues == ["fallback_thai_prefix"]
    bold_prefix = extracted("**คำตอบสุดท้าย:** ทางซ้าย")
    assert bold_prefix.text == "ทางซ้าย"
    assert bold_prefix.issues == ["fallback_thai_prefix"]


def test_fallbacks_can_be_disabled() -> None:
    result = extract_final_answer("\\boxed{3}", ExtractionConfig(allow_fallbacks=False))
    assert result.text is None
    assert result.issues == ["no_answer"]


def test_unclosed_boxed_is_reported() -> None:
    result = extracted("\\boxed{3")
    assert result.text is None
    assert result.issues == ["unclosed_boxed"]


def test_answer_longer_than_limit_is_non_compliant() -> None:
    result = extract_final_answer("<answer>ทางซ้าย</answer>", ExtractionConfig(max_answer_chars=5))
    assert result.text is None
    assert result.raw == "ทางซ้าย"
    assert result.compliant is False
    assert result.issues == ["answer_too_long"]


def test_answer_inside_reasoning_is_ignored() -> None:
    result = extracted("ผมคิดว่าคำตอบคือทางซ้าย <answer>ทางขวา</answer>")
    assert result.text == "ทางขวา"
    assert result.compliant is True


def test_custom_delimiters() -> None:
    config = ExtractionConfig(delimiters=("[[answer]]", "[[/answer]]"))
    result = extract_final_answer("[[answer]]ใช่[[/answer]]", config)
    assert result.text == "ใช่"
    assert result.compliant is True
    assert extract_final_answer("[[answer]]ใช่[[/answer]]", ExtractionConfig()).issues == ["no_answer"]


def test_extraction_config_from_mapping() -> None:
    config = ExtractionConfig.from_mapping(
        {
            "delimiters": ["<final>", "</final>"],
            "require_single": False,
            "max_answer_chars": 30,
            "allow_fallbacks": False,
        }
    )
    assert config.delimiters == ("<final>", "</final>")
    assert config.require_single is False
    assert config.max_answer_chars == 30
    assert config.allow_fallbacks is False
    with pytest.raises(ValueError, match="unknown key"):
        ExtractionConfig.from_mapping({"delimiter": "<answer>"})
    with pytest.raises(ValueError, match="two-element"):
        ExtractionConfig.from_mapping({"delimiters": ["<answer>"]})
    with pytest.raises(ValueError, match="max_answer_chars"):
        ExtractionConfig.from_mapping({"max_answer_chars": 0})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"delimiters": ("same", "same")},
        {"delimiters": ("", "</answer>")},
        {"require_single": "yes"},
        {"max_answer_chars": 0},
        {"allow_fallbacks": 1},
    ],
)
def test_extraction_config_rejects_bad_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        ExtractionConfig(**kwargs)  # type: ignore[arg-type]


def test_thai_ratio() -> None:
    assert thai_ratio("กขค") == 1.0
    assert thai_ratio("abc") == 0.0
    assert thai_ratio("กขab") == 0.5
    assert thai_ratio("กข๐๑") == 1.0
    assert thai_ratio("123 456") == 0.0
    assert thai_ratio("") == 0.0
    assert thai_ratio("ก1a") == 0.5


def test_language_consistency_thresholds() -> None:
    config = LanguageConfig(min_thai_ratio=0.6, max_latin_ratio=0.25, min_chars=0)
    assert language_consistency("ถ้วยอยู่ทางซ้ายของจาน", config) == 1.0
    assert language_consistency("The cup is left of the plate", config) == 0.0
    assert language_consistency("กขคงจฉabcd", config) == pytest.approx(0.8)
    assert language_consistency("กขคงabcd", config) == pytest.approx(2 / 3)
    assert language_consistency("กขคงa", config) == 1.0
    assert language_consistency("12345678901234567890", config) == 0.0
    assert language_consistency("", config) == 0.0


def test_language_consistency_short_and_empty_text_score_zero() -> None:
    config = LanguageConfig(min_thai_ratio=0.6, max_latin_ratio=0.25, min_chars=20)
    assert language_consistency("ใช่", config) == 0.0
    assert language_consistency("   ", config) == 0.0
    assert language_consistency("", config) == 0.0
    assert language_consistency(THAI_REASONING, config) == 1.0


def test_language_consistency_allows_configured_entities() -> None:
    config = LanguageConfig(min_thai_ratio=0.6, max_latin_ratio=0.0, min_chars=0, allow_entity_latin=["cup"])
    assert language_consistency("ถ้วยcupอยู่ทางซ้ายของจานชัดเจน", config) == 1.0
    strict = LanguageConfig(min_thai_ratio=0.6, max_latin_ratio=0.0, min_chars=0)
    assert language_consistency("ถ้วยcupอยู่ทางซ้ายของจานชัดเจน", strict) < 1.0


def test_language_config_validation_and_from_mapping() -> None:
    config = LanguageConfig.from_mapping(
        {"min_thai_ratio": 0.5, "max_latin_ratio": 0.2, "min_chars": 10, "allow_entity_latin": ["cup"]}
    )
    assert config.min_thai_ratio == 0.5
    assert config.min_chars == 10
    assert config.allow_entity_latin == ["cup"]
    with pytest.raises(ValueError, match="unknown key"):
        LanguageConfig.from_mapping({"min_ratio": 0.5})
    with pytest.raises(ValueError):
        LanguageConfig(min_thai_ratio=0.0)
    with pytest.raises(ValueError):
        LanguageConfig(min_thai_ratio=1.5)
    with pytest.raises(ValueError):
        LanguageConfig(max_latin_ratio=1.0)
    with pytest.raises(ValueError):
        LanguageConfig(min_chars=-1)
    with pytest.raises(ValueError):
        LanguageConfig(allow_entity_latin=[""])


def test_reward_config_defaults_and_normalization() -> None:
    config = RewardConfig()
    assert config.correctness_weight == 1.0
    assert config.language_weight == 0.1
    assert config.compliance_weight == 0.1
    assert config.final_answer_language_weight == 0.1
    assert config.gated_language_weight == 0.0
    assert config.process_reward_weight == 0.0
    assert config.weight_total() == pytest.approx(1.3)
    weights = config.normalized_weights()
    assert set(weights) == {
        "correctness",
        "reasoning_language",
        "answer_compliance",
        "final_answer_language",
        "gated_language",
        "process_reward",
    }
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["correctness"] == pytest.approx(1.0 / 1.3)
    assert weights["final_answer_language"] == pytest.approx(0.1 / 1.3)
    assert weights["gated_language"] == 0.0
    assert weights["process_reward"] == 0.0


def test_reward_config_from_mapping_and_errors() -> None:
    config = RewardConfig.from_mapping(
        {
            "correctness_weight": 2.0,
            "gated_language_weight": 0.0,
            "language": {"min_thai_ratio": 0.5},
            "extraction": {"require_single": False},
        }
    )
    assert config.correctness_weight == 2.0
    assert config.gated_language_weight == 0.0
    assert config.language.min_thai_ratio == 0.5
    assert config.extraction.require_single is False
    with pytest.raises(ValueError, match="unknown key"):
        RewardConfig.from_mapping({"correctness": 1.0})
    with pytest.raises(ValueError, match="unknown key"):
        RewardConfig.from_mapping({"language": {"thai_ratio": 0.5}})
    with pytest.raises(ValueError, match="non-negative"):
        RewardConfig(correctness_weight=-1.0)
    with pytest.raises(ValueError, match="must be a number"):
        RewardConfig(correctness_weight="high")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least one"):
        RewardConfig(
            correctness_weight=0.0,
            language_weight=0.0,
            compliance_weight=0.0,
            final_answer_language_weight=0.0,
            gated_language_weight=0.0,
        )
    with pytest.raises(ValueError, match="process_reward_hook"):
        RewardConfig(process_reward_hook="")


def test_default_config_file_matches_documented_policy() -> None:
    resolved = load_config(REWARD_CONFIG_PATH)
    config = RewardConfig.from_mapping(resolved.data)
    assert config.correctness_weight == 1.0
    assert config.language_weight == 0.1
    assert config.compliance_weight == 0.1
    assert config.final_answer_language_weight == 0.1
    assert config.gated_language_weight == 0.0
    assert config.process_reward_weight == 0.0
    assert config.process_reward_hook is None
    assert config.extraction.delimiters == ("<answer>", "</answer>")
    assert config.extraction.require_single is True
    assert config.language.min_thai_ratio == 0.60
    assert config.language.max_latin_ratio == 0.25
    assert resolved.sha256


def test_score_correctness_is_gated_on_compliance() -> None:
    qa = make_direction_qa(Direction.LEFT)
    assert score_correctness(qa, extracted(THAI_REASONING + " <answer>ทางซ้าย</answer>")) == 1.0
    assert score_correctness(qa, extracted(THAI_REASONING + " <answer>ทางขวา</answer>")) == 0.0
    assert score_correctness(qa, extracted(THAI_REASONING)) == 0.0
    assert score_correctness(qa, extracted(THAI_REASONING + " \\boxed{ทางซ้าย}")) == 0.0
    assert score_correctness(qa, extracted(THAI_REASONING + " <answer>ทางซ้าย")) == 0.0


def test_score_correctness_for_every_answer_type() -> None:
    assert score_correctness(make_boolean_qa(True), extracted("<answer>ใช่</answer>")) == 1.0
    assert score_correctness(make_boolean_qa(True), extracted("<answer>ไม่ใช่</answer>")) == 0.0
    assert score_correctness(make_count_qa(3), extracted("<answer>3</answer>")) == 1.0
    assert score_correctness(make_count_qa(3), extracted("<answer>สาม</answer>")) == 1.0
    assert score_correctness(make_count_qa(3), extracted("<answer>4</answer>")) == 0.0
    assert score_correctness(make_label_qa("ถ้วย", "cup"), extracted("<answer>ถ้วย</answer>")) == 1.0
    assert score_correctness(make_label_qa("ถ้วย", "cup"), extracted("<answer>cup</answer>")) == 1.0
    assert score_correctness(make_label_qa("ถ้วย", "cup"), extracted("<answer>จาน</answer>")) == 0.0
    assert score_correctness(make_set_qa(["ถ้วย", "จาน"]), extracted("<answer>จาน, ถ้วย</answer>")) == 1.0
    assert score_correctness(make_ordered_qa(["ถ้วย", "จาน"]), extracted("<answer>จาน, ถ้วย</answer>")) == 0.0


def test_score_correctness_uses_caller_alias_lookup() -> None:
    qa = make_label_qa("ถ้วย", "cup")
    lookup = {"cup": ["แก้ว"]}
    assert score_correctness(qa, extracted("<answer>แก้ว</answer>")) == 0.0
    assert score_correctness(qa, extracted("<answer>แก้ว</answer>"), alias_lookup=lookup) == 1.0


def test_score_answer_compliance() -> None:
    assert score_answer_compliance(extracted("<answer>ใช่</answer>")) == 1.0
    assert score_answer_compliance(extracted("ใช่")) == 0.0
    assert score_answer_compliance(extracted("<answer>ใช่")) == 0.0


def test_gated_language_bonus() -> None:
    config = RewardConfig(gated_language_weight=0.1)
    assert gated_language_bonus(True, 0.8, config) == pytest.approx(0.08)
    assert gated_language_bonus(False, 0.8, config) == 0.0
    assert gated_language_bonus(True, 1.5, config) == pytest.approx(0.1)


def _fixed_hook(qa: QARecord, completion: str) -> float:
    return 0.5


def _exploding_hook(qa: QARecord, completion: str) -> float:
    raise AssertionError("disabled process reward hook must not be called")


def test_score_process_reward() -> None:
    qa = make_direction_qa(Direction.LEFT)
    disabled = RewardConfig()
    assert score_process_reward(qa, "x", disabled, _exploding_hook) == 0.0
    enabled = RewardConfig(process_reward_weight=1.0, process_reward_hook="tests.test_rewards:_fixed_hook")
    assert score_process_reward(qa, "x", enabled) == 0.5
    assert score_process_reward(qa, "x", enabled, _fixed_hook) == 0.5
    with pytest.raises(ValueError, match="no process reward hook"):
        score_process_reward(qa, "x", RewardConfig(process_reward_weight=1.0))
    with pytest.raises(ValueError, match="hook returned"):
        score_process_reward(qa, "x", enabled, lambda record, completion: 1.5)
    with pytest.raises(ValueError, match="hook returned"):
        score_process_reward(qa, "x", enabled, lambda record, completion: True)
    assert resolve_process_reward("tests.test_rewards:_fixed_hook") is _fixed_hook
    with pytest.raises(ValueError):
        resolve_process_reward("tests.test_rewards:_missing_hook")
    with pytest.raises(ValueError):
        resolve_process_reward("")


def test_score_reasoning_language_excludes_answer_and_allows_entities() -> None:
    qa = replace(make_direction_qa(Direction.LEFT), required_objects=["cup"])
    config = RewardConfig(language=LanguageConfig(min_thai_ratio=0.6, max_latin_ratio=0.0, min_chars=0))
    completion = "ถ้วย cup อยู่ทางซ้ายของจานชัดเจน <answer>ทางซ้าย</answer>"
    assert score_reasoning_language(qa, completion, extracted(completion), config) == 1.0
    without_entity_allowance = replace(qa, required_objects=[])
    assert score_reasoning_language(without_entity_allowance, completion, extracted(completion), config) < 1.0


def test_composite_perfect_completion_scores_one() -> None:
    qa = make_direction_qa(Direction.LEFT)
    breakdown = score_completion(THAI_REASONING + " <answer>ทางซ้าย</answer>", qa, all_components_config())
    assert breakdown.total == 1.0
    assert breakdown.correct is True
    assert breakdown.compliant is True
    assert breakdown.language_score == 1.0
    assert breakdown.extracted == "ทางซ้าย"
    assert breakdown.issues == []
    assert breakdown.components == {
        "correctness": 1.0,
        "reasoning_language": 1.0,
        "answer_compliance": 1.0,
        "final_answer_language": 1.0,
        "gated_language": 1.0,
    }
    assert breakdown.weights == {
        "correctness": 0.2,
        "reasoning_language": 0.2,
        "answer_compliance": 0.2,
        "final_answer_language": 0.2,
        "gated_language": 0.2,
    }


def test_composite_wrong_but_compliant_keeps_independent_components() -> None:
    qa = make_direction_qa(Direction.LEFT)
    breakdown = score_completion(THAI_REASONING + " <answer>ทางขวา</answer>", qa, all_components_config())
    assert breakdown.total == 0.6
    assert breakdown.correct is False
    assert breakdown.compliant is True
    assert breakdown.components["correctness"] == 0.0
    assert breakdown.components["reasoning_language"] == 1.0
    assert breakdown.components["answer_compliance"] == 1.0
    assert breakdown.components["final_answer_language"] == 1.0
    assert breakdown.components["gated_language"] == 0.0


def test_composite_answer_only_in_reasoning_is_not_correct() -> None:
    qa = make_direction_qa(Direction.LEFT)
    breakdown = score_completion(THAI_REASONING + " คำตอบคือทางซ้าย", qa, all_components_config())
    assert breakdown.correct is False
    assert breakdown.compliant is False
    assert breakdown.extracted is None
    assert breakdown.total == 0.2
    assert breakdown.components["final_answer_language"] == 0.0
    assert breakdown.issues == ["no_answer"]


def test_composite_default_weights() -> None:
    qa = make_direction_qa(Direction.LEFT)
    config = RewardConfig()
    perfect = score_completion(THAI_REASONING + " <answer>ทางซ้าย</answer>", qa, config)
    wrong = score_completion(THAI_REASONING + " <answer>ทางขวา</answer>", qa, config)
    hidden = score_completion(THAI_REASONING, qa, config)
    assert perfect.total == pytest.approx(1.0)
    assert wrong.total == pytest.approx(0.3 / 1.3)
    assert hidden.total == pytest.approx(0.1 / 1.3)
    assert perfect.total > wrong.total > hidden.total


def test_composite_empty_completion_is_never_rewarded() -> None:
    qa = make_direction_qa(Direction.LEFT)
    for completion in ("", "   ", "\n\t "):
        breakdown = score_completion(completion, qa, all_components_config())
        assert breakdown.total == 0.0
        assert breakdown.correct is False
        assert breakdown.compliant is False
        assert breakdown.language_score == 0.0
        assert breakdown.extracted is None
        assert breakdown.issues == ["empty_completion"]
        assert breakdown.components == {
            "correctness": 0.0,
            "reasoning_language": 0.0,
            "answer_compliance": 0.0,
            "final_answer_language": 0.0,
            "gated_language": 0.0,
        }


def test_composite_language_component_reacts_to_reasoning_language() -> None:
    qa = make_direction_qa(Direction.LEFT)
    config = RewardConfig()
    thai = score_completion(THAI_REASONING + " <answer>ทางซ้าย</answer>", qa, config)
    english = score_completion("The cup is left of the plate in the image. <answer>ทางซ้าย</answer>", qa, config)
    assert thai.components["reasoning_language"] == 1.0
    assert english.components["reasoning_language"] == 0.0
    assert english.total == pytest.approx((1.0 + 0.1 + 0.1) / 1.3)
    assert english.total < thai.total


def test_composite_label_answer_uses_gold_aliases() -> None:
    qa = make_label_qa("ถ้วย", "cup", aliases=["แก้ว"])
    config = correctness_only_config()
    assert score_completion("<answer>ถ้วย</answer>", qa, config).correct is True
    assert score_completion("<answer>cup</answer>", qa, config).correct is True
    assert score_completion("<answer>แก้ว</answer>", qa, config).correct is True
    assert score_completion("<answer>จาน</answer>", qa, config).correct is False


def test_composite_set_and_ordered() -> None:
    set_qa = make_set_qa(["ถ้วย", "จาน"])
    ordered_qa = make_ordered_qa(["ถ้วย", "จาน", "แก้ว"])
    config = correctness_only_config()
    assert score_completion("<answer>จาน, ถ้วย</answer>", set_qa, config).correct is True
    assert score_completion("<answer>ถ้วย, จาน, ถ้วย</answer>", set_qa, config).correct is True
    assert score_completion("<answer>ถ้วย</answer>", set_qa, config).correct is False
    assert score_completion("<answer>ถ้วย, จาน, แก้ว</answer>", ordered_qa, config).correct is True
    assert score_completion("<answer>จาน, ถ้วย, แก้ว</answer>", ordered_qa, config).correct is False


def test_composite_process_reward_integration() -> None:
    qa = make_direction_qa(Direction.LEFT)
    config = RewardConfig(
        correctness_weight=1.0,
        language_weight=0.0,
        compliance_weight=0.0,
        final_answer_language_weight=0.0,
        gated_language_weight=0.0,
        process_reward_weight=1.0,
        process_reward_hook="tests.test_rewards:_fixed_hook",
    )
    breakdown = score_completion(THAI_REASONING + " <answer>ทางซ้าย</answer>", qa, config)
    assert breakdown.components == {"correctness": 1.0, "process_reward": 0.5}
    assert breakdown.weights == {"correctness": 0.5, "process_reward": 0.5}
    assert breakdown.total == 0.75


def test_composite_never_raises_on_malformed_completions() -> None:
    qa = make_direction_qa(Direction.LEFT)
    config = RewardConfig()
    malformed = [
        "<answer>",
        "</answer>",
        "<answer></answer>",
        "\\boxed{",
        "<>",
        "😀😀😀",
        "คิด" * 500,
        "<answer>" + "ก" * 500 + "</answer>",
        "<|im_start|>assistant",
        "\x00\x01",
    ]
    for completion in malformed:
        breakdown = score_completion(completion, qa, config)
        assert 0.0 <= breakdown.total <= 1.0


def write_qa(path: Path, records: list[QARecord]) -> None:
    write_jsonl(path, records)


def read_jsonl_rows(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_read_completions_accepts_extra_fields(tmp_path: Path) -> None:
    path = tmp_path / "completions.jsonl"
    path.write_text(
        '{"qa_id": "qa_ok", "sample_index": 0, "completion": "x", "seed": 7, "temperature": 1.0}\n',
        encoding="utf-8",
    )
    rows = read_completions(path)
    assert len(rows) == 1
    assert rows[0].qa_id == "qa_ok"
    assert rows[0].sample_index == 0
    assert rows[0].completion == "x"


@pytest.mark.parametrize(
    "line",
    [
        "not json",
        '{"qa_id": "qa_ok", "sample_index": 0}',
        '{"qa_id": "", "sample_index": 0, "completion": "x"}',
        '{"qa_id": "qa_ok", "sample_index": true, "completion": "x"}',
        '{"qa_id": "qa_ok", "sample_index": -1, "completion": "x"}',
        '{"qa_id": "qa_ok", "sample_index": 0, "completion": 3}',
    ],
)
def test_read_completions_rejects_malformed_rows(tmp_path: Path, line: str) -> None:
    path = tmp_path / "completions.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_completions(path)


def test_score_rows_is_sorted_and_fails_loud(tmp_path: Path) -> None:
    three = "<answer>3</answer>"
    left = "<answer>ทางซ้าย</answer>"
    qa_left = make_direction_qa(Direction.LEFT, qa_id="qa_0000000000000001")
    qa_count = make_count_qa(3, qa_id="qa_0000000000000002")
    qa_by_id = {qa_left.qa_id: qa_left, qa_count.qa_id: qa_count}
    rows = [
        read_completions(_write_completions(tmp_path / "c1.jsonl", [("qa_0000000000000002", 1, three)]))[0],
        read_completions(_write_completions(tmp_path / "c2.jsonl", [("qa_0000000000000001", 0, left)]))[0],
    ]
    scored = score_rows(rows, qa_by_id, correctness_only_config())
    assert [(row["qa_id"], row["sample_index"]) for row in scored] == [
        ("qa_0000000000000001", 0),
        ("qa_0000000000000002", 1),
    ]
    assert [row["reward"] for row in scored] == [1.0, 1.0]
    with pytest.raises(ValueError, match="unknown qa_id"):
        score_rows([_row("qa_ffffffffffffffff", 0, "x")], qa_by_id, correctness_only_config())
    duplicate = [_row("qa_0000000000000001", 0, "x"), _row("qa_0000000000000001", 0, "y")]
    with pytest.raises(ValueError, match="duplicate"):
        score_rows(duplicate, qa_by_id, correctness_only_config())


def test_cli_end_to_end(tmp_path: Path) -> None:
    qa_left = make_direction_qa(Direction.LEFT, qa_id="qa_0000000000000001")
    qa_count = make_count_qa(3, qa_id="qa_0000000000000002")
    qa_bool = make_boolean_qa(True, qa_id="qa_0000000000000003")
    qa_path = tmp_path / "qa.jsonl"
    write_qa(qa_path, [qa_left, qa_count, qa_bool])
    completions_path = tmp_path / "completions.jsonl"
    completions_path.write_text(
        "\n".join(
            [
                _completion_line(qa_bool.qa_id, 1, THAI_WRONG_REASONING + " <answer>ไม่ใช่</answer>", extra={"x": 1}),
                _completion_line(qa_left.qa_id, 0, THAI_REASONING + " <answer>ทางซ้าย</answer>"),
                _completion_line(qa_count.qa_id, 0, "นับจากภาพได้สามชิ้นพอดี <answer>3</answer>"),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "rewards.jsonl"
    summary_path = tmp_path / "summary.json"
    exit_code = main(
        [
            "--qa",
            str(qa_path),
            "--completions",
            str(completions_path),
            "--config",
            str(REWARD_CONFIG_PATH),
            "--output",
            str(output_path),
            "--summary",
            str(summary_path),
        ]
    )
    assert exit_code == 0
    rows = read_jsonl_rows(output_path)
    assert [row["qa_id"] for row in rows] == [qa_left.qa_id, qa_count.qa_id, qa_bool.qa_id]
    assert [row["sample_index"] for row in rows] == [0, 0, 1]
    assert [row["reward"] for row in rows] == [1.0, 1.0, pytest.approx(round(0.3 / 1.3, 6))]
    assert [row["correct"] for row in rows] == [True, True, False]
    assert [row["compliant"] for row in rows] == [True, True, True]
    assert rows[0]["extracted_answer"] == "ทางซ้าย"
    assert rows[2]["extracted_answer"] == "ไม่ใช่"
    assert rows[2]["issues"] == []
    assert set(rows[0]["components"]) == {
        "correctness",
        "reasoning_language",
        "answer_compliance",
        "final_answer_language",
    }
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["count"] == 3
    assert summary["correctness_rate"] == pytest.approx(2 / 3)
    assert summary["compliance_rate"] == 1.0
    assert summary["warnings"] == []
    assert set(summary["components"]) == {
        "correctness",
        "reasoning_language",
        "answer_compliance",
        "final_answer_language",
    }
    assert summary["config"]["sha256"]
    assert summary["groups"]["num_groups"] == 3
    assert summary["groups"]["num_samples"] == 3
    assert summary["groups"]["mixed_reward_group_rate"] == 0.0
    assert summary["groups"]["zero_variance_group_rate"] == 1.0
    assert summary["groups"]["all_wrong_group_rate"] == pytest.approx(1 / 3)
    assert summary["groups"]["mean_group_success"] == pytest.approx(2 / 3)
    assert summary["groups"]["component_means"]["correctness"] == pytest.approx(2 / 3)
    assert summary["groups"]["component_means"]["final_answer_language"] == 1.0


def test_cli_limit_outputs_first_rows(tmp_path: Path) -> None:
    qa_left = make_direction_qa(Direction.LEFT, qa_id="qa_0000000000000001")
    qa_path = tmp_path / "qa.jsonl"
    write_qa(qa_path, [qa_left])
    completions_path = tmp_path / "completions.jsonl"
    completions_path.write_text(
        "\n".join(
            _completion_line(qa_left.qa_id, index, THAI_REASONING + " <answer>ทางซ้าย</answer>") for index in range(3)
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
                str(REWARD_CONFIG_PATH),
                "--output",
                str(output_path),
                "--summary",
                str(summary_path),
                "--limit",
                "2",
            ]
        )
        == 0
    )
    rows = read_jsonl_rows(output_path)
    assert [row["sample_index"] for row in rows] == [0, 1]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["count"] == 2


def test_cli_fails_loud_on_unknown_qa_id(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    qa_left = make_direction_qa(Direction.LEFT, qa_id="qa_0000000000000001")
    qa_path = tmp_path / "qa.jsonl"
    write_qa(qa_path, [qa_left])
    completions_path = tmp_path / "completions.jsonl"
    completions_path.write_text(
        json.dumps({"qa_id": "qa_ffffffffffffffff", "sample_index": 0, "completion": "x"}) + "\n", encoding="utf-8"
    )
    with pytest.raises(SystemExit):
        main(
            [
                "--qa",
                str(qa_path),
                "--completions",
                str(completions_path),
                "--config",
                str(REWARD_CONFIG_PATH),
                "--output",
                str(tmp_path / "rewards.jsonl"),
                "--summary",
                str(tmp_path / "summary.json"),
            ]
        )
    assert "unknown qa_id" in capsys.readouterr().err


def test_cli_deterministic_output(tmp_path: Path) -> None:
    qa_left = make_direction_qa(Direction.LEFT, qa_id="qa_0000000000000001")
    qa_path = tmp_path / "qa.jsonl"
    write_qa(qa_path, [qa_left])
    completions_path = tmp_path / "completions.jsonl"
    completions_path.write_text(
        "\n".join(
            json.dumps(
                {"qa_id": qa_left.qa_id, "sample_index": index, "completion": "<answer>ทางขวา</answer>"},
                ensure_ascii=False,
            )
            for index in (2, 0, 1)
        )
        + "\n",
        encoding="utf-8",
    )
    outputs = []
    for run in range(2):
        output_path = tmp_path / f"rewards{run}.jsonl"
        summary_path = tmp_path / f"summary{run}.json"
        main(
            [
                "--qa",
                str(qa_path),
                "--completions",
                str(completions_path),
                "--config",
                str(REWARD_CONFIG_PATH),
                "--output",
                str(output_path),
                "--summary",
                str(summary_path),
            ]
        )
        outputs.append((output_path.read_text(encoding="utf-8"), summary_path.read_text(encoding="utf-8")))
    assert outputs[0] == outputs[1]
    assert [row["sample_index"] for row in read_jsonl_rows(tmp_path / "rewards0.jsonl")] == [0, 1, 2]


def test_summary_warns_when_all_rewards_are_identical() -> None:
    rows = [
        {
            "qa_id": "qa_0000000000000000",
            "reward": 1.0,
            "components": {"correctness": 1.0},
            "correct": True,
            "compliant": True,
            "issues": [],
        },
        {
            "qa_id": "qa_0000000000000001",
            "reward": 1.0,
            "components": {"correctness": 1.0},
            "correct": True,
            "compliant": True,
            "issues": [],
        },
    ]
    summary = summarize(rows)
    assert summary["warnings"] == [
        "all rewards are identical (1.000000); check the config, the completions and the qa join"
    ]
    assert summary["reward"]["mean"] == 1.0
    assert summary["reward"]["p10"] == 1.0
    assert summary["correctness_rate"] == 1.0
    assert summary["groups"]["zero_variance_group_rate"] == 1.0
    assert summarize([])["warnings"] == ["no completions were scored"]


def test_summary_percentiles() -> None:
    rows = [
        {
            "qa_id": f"qa_{value:016x}",
            "reward": float(value),
            "components": {"correctness": float(value)},
            "correct": True,
            "compliant": True,
            "issues": [],
        }
        for value in range(11)
    ]
    summary = summarize(rows)
    assert summary["reward"]["mean"] == 5.0
    assert summary["reward"]["p10"] == 1.0
    assert summary["reward"]["p50"] == 5.0
    assert summary["reward"]["p90"] == 9.0
    assert summary["reward"]["min"] == 0.0
    assert summary["reward"]["max"] == 10.0


def _completion_line(
    qa_id: str,
    sample_index: int,
    completion: str,
    *,
    extra: dict[str, object] | None = None,
) -> str:
    row: dict[str, object] = {"qa_id": qa_id, "sample_index": sample_index, "completion": completion}
    row.update(extra or {})
    return json.dumps(row, ensure_ascii=False)


def _row(qa_id: str, sample_index: int, completion: str):
    from scripts.score_completions import CompletionRow

    return CompletionRow(qa_id=qa_id, sample_index=sample_index, completion=completion, source_line=1)


def _write_completions(path: Path, rows: list[tuple[str, int, str]]) -> Path:
    path.write_text(
        "\n".join(
            json.dumps({"qa_id": qa_id, "sample_index": index, "completion": completion}, ensure_ascii=False)
            for qa_id, index, completion in rows
        )
        + "\n",
        encoding="utf-8",
    )
    return path


ORDERED_SURFACES = {"o2": ["ถ้วย"], "o1": ["โต๊ะ"]}


def test_composite_ordered_answer_with_symbolic_surfaces() -> None:
    qa = make_ordered_qa(["o2", "o1"], symbolic_surfaces=ORDERED_SURFACES)
    config = correctness_only_config()
    correct = score_completion("<answer>ถ้วย แล้ว โต๊ะ</answer>", qa, config)
    assert correct.correct is True
    assert correct.total == 1.0
    wrong = score_completion("<answer>โต๊ะ แล้ว ถ้วย</answer>", qa, config)
    assert wrong.correct is False
    assert wrong.total == 0.0


def test_composite_set_answer_with_symbolic_surfaces() -> None:
    qa = make_set_qa(["o1", "o2"], symbolic_surfaces={"o1": ["โต๊ะ"], "o2": ["ถ้วย"]})
    config = correctness_only_config()
    assert score_completion("<answer>ถ้วย, โต๊ะ</answer>", qa, config).correct is True
    assert score_completion("<answer>โต๊ะ, ถ้วย</answer>", qa, config).correct is True
    assert score_completion("<answer>ถ้วย, โต๊ะ, ถ้วย</answer>", qa, config).correct is True
    assert score_completion("<answer>ถ้วย, จาน</answer>", qa, config).correct is False


def test_composite_without_symbolic_surfaces_keeps_surface_behaviour() -> None:
    qa = make_set_qa(["o1", "o2"])
    config = correctness_only_config()
    assert score_completion("<answer>ถ้วย, โต๊ะ</answer>", qa, config).correct is False


def test_cli_scores_ordered_answer_with_symbolic_surfaces(tmp_path: Path) -> None:
    qa = make_ordered_qa(["o2", "o1"], symbolic_surfaces=ORDERED_SURFACES)
    qa = replace(qa, qa_id="qa_0000000000000010")
    write_qa(tmp_path / "qa.jsonl", [qa])
    (tmp_path / "completions.jsonl").write_text(
        _completion_line(qa.qa_id, 0, THAI_REASONING + " <answer>ถ้วย แล้ว โต๊ะ</answer>") + "\n",
        encoding="utf-8",
    )
    assert (
        main(
            [
                "--qa",
                str(tmp_path / "qa.jsonl"),
                "--completions",
                str(tmp_path / "completions.jsonl"),
                "--config",
                str(REWARD_CONFIG_PATH),
                "--output",
                str(tmp_path / "rewards.jsonl"),
                "--summary",
                str(tmp_path / "summary.json"),
            ]
        )
        == 0
    )
    rows = read_jsonl_rows(tmp_path / "rewards.jsonl")
    assert rows[0]["correct"] is True
    assert rows[0]["reward"] == 1.0
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["correctness_rate"] == 1.0
