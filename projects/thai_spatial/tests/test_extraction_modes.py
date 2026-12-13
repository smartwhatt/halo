"""Extraction-mode tests: strict training extraction versus lenient evaluation extraction."""

from __future__ import annotations

from thai_spatial.rewards.extraction import ExtractionConfig, extract_final_answer


def test_delimited_answer_is_compliant_in_both_modes() -> None:
    completion = "จากภาพ ทางซ้าย <answer>ใช่</answer>"
    for config in (
        ExtractionConfig(),
        ExtractionConfig(fallbacks_compliant=True, require_single=False),
    ):
        result = extract_final_answer(completion, config)
        assert result.text == "ใช่"
        assert result.compliant


def test_boxed_fallback_is_strict_noncompliant_but_lenient_compliant() -> None:
    completion = "วัตถุอยู่ทางซ้าย \\boxed{ใช่}"
    strict = extract_final_answer(completion, ExtractionConfig())
    assert strict.text == "ใช่"
    assert not strict.compliant
    assert "fallback_boxed" in strict.issues
    lenient = extract_final_answer(completion, ExtractionConfig(fallbacks_compliant=True, require_single=False))
    assert lenient.text == "ใช่"
    assert lenient.compliant


def test_thai_prefix_fallback_modes() -> None:
    completion = "ขั้นแรกดูตำแหน่ง\nคำตอบ: ทางซ้าย\n"
    strict = extract_final_answer(completion, ExtractionConfig())
    assert strict.text == "ทางซ้าย"
    assert not strict.compliant
    lenient = extract_final_answer(completion, ExtractionConfig(fallbacks_compliant=True, require_single=False))
    assert lenient.text == "ทางซ้าย"
    assert lenient.compliant


def test_empty_or_missing_answer_is_never_compliant() -> None:
    for completion in ("ไม่รู้", "คำตอบ: ", "\\boxed{}"):
        lenient = extract_final_answer(completion, ExtractionConfig(fallbacks_compliant=True, require_single=False))
        assert not lenient.compliant
        assert lenient.text is None


def test_fallbacks_compliant_default_is_strict() -> None:
    assert ExtractionConfig().fallbacks_compliant is False
    assert ExtractionConfig.from_mapping({"fallbacks_compliant": True}).fallbacks_compliant is True
