"""VLM generator contract parsing, repair retry and error reporting."""

from __future__ import annotations

import json

import pytest

from thai_spatial.vlm import generator
from thai_spatial.vlm.contracts import VisionResponse

_VALID = {
    "image_suitability": "suitable",
    "suitability_reason": "A street market with clear spatial layout.",
    "cultural_relevance": "thai_cultural",
    "cultural_evidence": ["Thai script on a shop sign"],
    "uncertainty_flags": [],
    "questions": [
        {
            "question_th": "แผงขายผลไม้อยู่ทางซ้ายของร้านอาหารหรือไม่",
            "answer_th": "ใช่",
            "answer_symbolic": {"type": "boolean", "value": True},
            "task_type": "relative_position",
            "difficulty_band": "easy",
            "reference_frame": "image",
            "grounded_labels": ["แผงขายผลไม้", "ร้านอาหาร"],
            "visual_evidence": ["a fruit stall is visible left of the restaurant frontage"],
            "spatial_operations": ["left_of"],
            "reasoning_th": "แผงผลไม้และร้านอาหารอยู่คนละฝั่งของภาพ แผงผลไม้จึงอยู่ทางซ้าย",
            "uncertainty_flags": [],
        }
    ],
}


class _ScriptedClient:
    provider = "fake"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.requests: list[object] = []

    def complete(self, request: object) -> VisionResponse:
        self.requests.append(request)
        text = self._responses.pop(0)
        return VisionResponse(
            text=text, payload=None, provider="fake", model="fake-model", tokens_in=100, tokens_out=50, cost_usd=0.001
        )


def test_generate_image_parses_a_valid_contract(tmp_path) -> None:
    client = _ScriptedClient([json.dumps(_VALID)])
    image = tmp_path / "photo.png"
    image.write_bytes(b"not-really-an-image")
    result = generator.generate_image(
        client, image_id="img_" + "a" * 16, image_path=str(image), model="fake-model", constitution="constitution"
    )
    assert result.assessment.suitability.value == "suitable"
    assert len(result.assessment.questions) == 1
    assert result.call.tokens_in == 100 and result.call.tokens_out == 50
    assert result.repaired is False


def test_generate_image_repairs_one_malformed_response(tmp_path) -> None:
    client = _ScriptedClient(["not json", json.dumps(_VALID)])
    image = tmp_path / "photo.png"
    image.write_bytes(b"x")
    result = generator.generate_image(
        client, image_id="img_" + "a" * 16, image_path=str(image), model="fake-model", constitution="c"
    )
    assert result.repaired is True
    assert result.call.tokens_in == 200  # both calls are accounted
    assert len(client.requests) == 2


def test_generate_image_raises_with_raw_text_after_two_failures(tmp_path) -> None:
    client = _ScriptedClient(['{"image_suitability": "suitable"}', "still bad"])
    image = tmp_path / "photo.png"
    image.write_bytes(b"x")
    with pytest.raises(generator.GenerationError) as caught:
        generator.generate_image(
            client, image_id="img_" + "a" * 16, image_path=str(image), model="m", constitution="c"
        )
    assert caught.value.raw_text == "still bad"


def test_repair_request_names_the_contract_defect() -> None:
    from thai_spatial.vlm.prompts import generation_request, repair_request

    request = generation_request(image_id="img_" + "a" * 16, image_path="/tmp/x.jpg", model="m", constitution="c")
    repaired = repair_request(request, error="missing non-empty string field 'question_th'")
    assert "missing non-empty string field" in repaired.user_prompt
    assert repaired.temperature == 0.0


def test_salvage_partial_payload_keeps_complete_questions() -> None:
    payload = dict(_VALID)
    payload["questions"] = [_VALID["questions"][0]]
    text = json.dumps(payload, ensure_ascii=False)
    close = text.rfind("]")
    truncated = text[:close] + ', {"question_th": "ตัดกลาง'
    salvaged = generator._salvage_partial_payload(truncated)
    assert salvaged is not None
    assert len(salvaged["questions"]) == 1
    assert salvaged["uncertainty_flags"] == ["salvaged_partial_generation"]
    assessment = generator.generation_from_payload(salvaged, image_id="img_" + "a" * 16)
    assert len(assessment.questions) == 1
