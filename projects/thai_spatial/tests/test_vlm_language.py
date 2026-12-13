"""Thai-language gate tests: mixed-language outputs must not reach the dataset."""

from __future__ import annotations

import pytest

from thai_spatial.vlm.contracts import VlmOutputError, ensure_thai_surface, question_from_payload


def _question_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "question_th": "ถ้วยอยู่ทางซ้ายของจานหรือไม่",
        "answer_th": "ใช่",
        "answer_symbolic": {"type": "boolean", "value": True},
        "task_type": "relative_position",
        "difficulty_band": "easy",
        "reference_frame": "image",
        "visual_evidence": ["cup left of plate"],
        "spatial_operations": ["left_of"],
        "reasoning_th": "ถ้วยและจานอยู่คนละฝั่งของภาพ",
        "grounded_labels": ["ถ้วย", "จาน"],
        "uncertainty_flags": [],
    }
    payload.update(overrides)
    return payload


def test_thai_surface_accepts_thai_digits_and_acronyms() -> None:
    ensure_thai_surface("ถ้วยอยู่ในภาพ", "question_th")
    ensure_thai_surface("มี 3 ชิ้น", "question_th")
    ensure_thai_surface("BTS อยู่ใกล้", "question_th")


@pytest.mark.parametrize(
    "text",
    [
        "ไฟหน้าอยู่ bên trái",  # Vietnamese diacritics
        "ถ้วยอยู่ทางซ้ายของจานหรือไม่ answer",  # untranslated lower-case English
        "ถ้วยอยู่ทางซ้ายของจาน吗",  # CJK
    ],
)
def test_thai_surface_rejects_mixed_language(text: str) -> None:
    with pytest.raises(VlmOutputError):
        ensure_thai_surface(text, "question_th")


def test_question_payload_with_mixed_language_is_rejected() -> None:
    with pytest.raises(VlmOutputError):
        question_from_payload(_question_payload(question_th="ถ้วยอยู่ทางซ้าย của bên trái"))


def test_label_answer_fills_the_thai_surface_from_the_natural_answer() -> None:
    question = question_from_payload(
        _question_payload(
            question_th="สิ่งใดวางอยู่ทางซ้ายของจาน",
            answer_th="ถ้วย",
            answer_symbolic={"type": "label", "value": "ถ้วย"},
            grounded_labels=["ถ้วย", "จาน"],
        )
    )
    assert question.answer_symbolic.label_th == "ถ้วย"


def test_one_mixed_language_question_does_not_sink_the_image() -> None:
    from thai_spatial.vlm.contracts import generation_from_payload

    payload = {
        "image_suitability": "suitable",
        "suitability_reason": "ภาพนี้มีฉากที่เหมาะกับการถามเชิงพื้นที่",
        "cultural_relevance": "thai_context",
        "cultural_evidence": [],
        "uncertainty_flags": [],
        "questions": [
            _question_payload(),
            _question_payload(question_th="ถ้วยอยู่ทางซ้าย của bên trái"),
        ],
    }
    assessment = generation_from_payload(payload, image_id="img_" + "a" * 16)
    assert len(assessment.questions) == 1
    assert any(flag.startswith("dropped_invalid_questions") for flag in assessment.uncertainty_flags)
