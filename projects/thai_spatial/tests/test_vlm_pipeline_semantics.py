"""Pipeline wiring for answer contracts, difficulty policy and role-separated verification."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from tests import support
from thai_spatial.vlm.contracts import VisionResponse
from thai_spatial.vlm.pipeline import VlmPipelineConfig, run_pipeline

_IMAGE_ID = "img_" + "a" * 16


def _payload(question: dict) -> dict:
    return {
        "image_suitability": "suitable",
        "suitability_reason": "ภาพนี้มีฉากที่เหมาะกับการถามเชิงพื้นที่",
        "cultural_relevance": "thai_context",
        "cultural_evidence": [],
        "uncertainty_flags": [],
        "questions": [question],
    }


def _question(**overrides: object) -> dict:
    question = {
        "question_th": "ถ้วยอยู่ทางซ้ายของจานหรือไม่",
        "answer_th": "ใช่",
        "answer_symbolic": {"type": "boolean", "value": True},
        "task_type": "relative_position",
        "difficulty_band": "easy",
        "reference_frame": "image",
        "grounded_labels": ["ถ้วย", "จาน"],
        "visual_evidence": ["cup left of plate"],
        "spatial_operations": ["RELATE"],
        "reasoning_th": "ถ้วยและจานอยู่คนละฝั่งของภาพ ถ้วยจึงอยู่ทางซ้าย",
        "operation_steps": [{"step": 1, "primitive": "RELATE", "target": "ถ้วยกับจาน", "depends_on": []}],
        "uncertainty_flags": [],
    }
    question.update(overrides)
    return question


class _Client:
    provider = "fake"

    def __init__(self, generation: dict) -> None:
        self.generation = generation
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def complete(self, request: object) -> VisionResponse:
        stage = getattr(request, "metadata", {}).get("stage", "generation")
        with self._lock:
            self.calls.append(stage)
        payload = self.generation if stage == "generation" else {}
        return VisionResponse(
            text=json.dumps(payload),
            payload=payload,
            provider="fake",
            model="fake",
            tokens_in=10,
            tokens_out=5,
            cost_usd=0.0,
            latency_seconds=0.0,
        )


def _run(tmp_path: Path, client: _Client, **overrides: object):
    image = tmp_path / "image.png"
    support.write_test_image(image)
    record = support.make_image_record(image_id=_IMAGE_ID)
    config = VlmPipelineConfig(
        generation_model="fake",
        solver_model="fake",
        critic_model="fake",
        dataset_version="test",
        concurrency=1,
        answer_contract_enabled=True,
        difficulty_policy_enabled=True,
        skills_enabled=False,
        **overrides,  # type: ignore[arg-type]
    )
    return run_pipeline([(record, image)], client=client, config=config, constitution="c", cache=None)


def test_ordered_truth_for_single_entity_question_is_rejected_before_solving(tmp_path) -> None:
    question = _question(
        question_th="สิ่งใดวางอยู่ทางซ้ายของจาน",
        answer_th="ถ้วย",
        answer_symbolic={"type": "ordered", "value": ["ถ้วย", "จาน"]},
        task_type="depth_order",
        difficulty_band="hard",
        grounded_labels=["ถ้วย", "จาน"],
    )
    client = _Client(_payload(question))
    result = _run(tmp_path, client)
    assert result.qa_records == []
    codes = [
        code
        for outcome in result.outcomes
        for candidate in outcome.candidates
        for code in candidate["rejection_codes"]
    ]
    assert any(code.startswith("answer_contract:") for code in codes)
    assert client.calls == ["generation"]


def test_locate_plus_count_is_reclassified_not_hard_rejected(tmp_path) -> None:
    question = _question(
        question_th="มีจานกี่ใบที่วางอยู่บนโต๊ะ",
        answer_th="2",
        answer_symbolic={"type": "count", "value": 2},
        task_type="spatial_counting",
        difficulty_band="medium",
        operation_steps=[
            {"step": 1, "primitive": "LOCATE", "target": "จาน", "depends_on": []},
            {"step": 2, "primitive": "COUNT", "target": "จาน", "depends_on": [1]},
        ],
    )
    client = _Client(_payload(question))
    result = _run(tmp_path, client)
    assert result.qa_records == []
    codes = [
        code
        for outcome in result.outcomes
        for candidate in outcome.candidates
        for code in candidate["rejection_codes"]
    ]
    assert not any(code.startswith("difficulty:") for code in codes)
    candidate = result.outcomes[0].candidates[0]
    assert candidate["reclassified"] == {
        "declared": "medium",
        "supported": "easy",
        "codes": ["band_inflated"],
    }
    assert client.calls[0] == "generation"
