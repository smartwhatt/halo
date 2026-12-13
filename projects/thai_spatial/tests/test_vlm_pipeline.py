"""End-to-end VLM-first pipeline tests with a scripted multimodal client."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from tests import support
from thai_spatial.schemas import Domain, ImageRecord, ImageSource
from thai_spatial.vlm.contracts import VisionResponse
from thai_spatial.vlm.pipeline import ResultCache, VlmPipelineConfig, run_pipeline

_IMAGE_ID = "img_" + "a" * 16


def _generation_payload(
    *, questions: int = 2, suitability: str = "suitable", grounded: list[str] | None = None
) -> dict[str, object]:
    grounded = grounded or ["ถ้วย", "จาน"]
    bands = ("easy", "medium", "hard")
    task_types = ("relative_position", "logical_composition", "depth_order")

    def _question(index: int) -> dict[str, object]:
        band = bands[index % 3]
        if band == "easy":
            steps = [{"step": 1, "primitive": "RELATE", "target": "ถ้วยกับจาน", "depends_on": []}]
        elif band == "medium":
            steps = [
                {"step": 1, "primitive": "LOCATE", "target": "ถ้วย", "depends_on": []},
                {"step": 2, "primitive": "RELATE", "target": "ถ้วยกับจาน", "depends_on": [1]},
            ]
        else:
            steps = [
                {"step": 1, "primitive": "LOCATE", "target": "ถ้วย", "depends_on": []},
                {"step": 2, "primitive": "RELATE", "target": "ถ้วยกับจาน", "depends_on": [1]},
                {"step": 3, "primitive": "COUNT", "target": "วัตถุที่อยู่ซ้าย", "depends_on": [2]},
            ]
        return {
            "question_th": f"ถ้วยอยู่ทางซ้ายของจานหรือไม่ ({index})",
            "answer_th": "ใช่",
            "answer_symbolic": {"type": "boolean", "value": True},
            "task_type": task_types[index % 3],
            "difficulty_band": band,
            "reference_frame": "image",
            "grounded_labels": grounded,
            "visual_evidence": ["a cup is visible left of a plate"],
            "spatial_operations": [step["primitive"] for step in steps],
            "operation_steps": steps,
            "reasoning_th": "ถ้วยและจานอยู่คนละฝั่งของภาพ ถ้วยจึงอยู่ทางซ้าย",
            "uncertainty_flags": [],
        }

    return {
        "image_suitability": suitability,
        "suitability_reason": "ภาพนี้มีการจัดวางเชิงพื้นที่ชัดเจน" if suitability == "suitable" else "ภาพนี้ไม่มีฉากเชิงพื้นที่",
        "cultural_relevance": "thai_context",
        "cultural_evidence": [],
        "uncertainty_flags": [],
        "questions": [_question(index) for index in range(questions)] if suitability == "suitable" else [],
    }


def _solver_payload(value: bool = True) -> dict[str, object]:
    return {
        "answer_th": "ใช่" if value else "ไม่ใช่",
        "answer_symbolic": {"type": "boolean", "value": value},
        "confidence": 0.9,
        "reasoning_th": "เห็นได้จากภาพ",
        "ambiguity_flags": [],
    }


def _critic_payload(*, overall: bool = True) -> dict[str, object]:
    dimension = {"passed": True, "score": 4, "reason": "good"}
    failures = {"passed": False, "score": 2, "reason": "meaningless"}
    return {
        "meaningfulness": dimension if overall else failures,
        "thai_quality": dimension,
        "ambiguity": dimension,
        "cultural_grounding": dimension,
        "spatial_difficulty": dimension,
        "overall_pass": overall,
        "rejection_codes": [] if overall else ["meaningless"],
    }


class FakeVisionClient:
    provider = "fake"

    def __init__(self, payloads: dict[str, dict[str, object]]) -> None:
        """payloads: stage -> response payload for the single test image."""
        self._payloads = payloads
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def complete(self, request: object) -> VisionResponse:
        stage = request.metadata.get("stage", "generation")  # type: ignore[attr-defined]
        with self._lock:
            self.calls.append(stage)
        payload = self._payloads[stage]
        return VisionResponse(
            text=json.dumps(payload),
            payload=payload,
            provider="fake",
            model="fake-model",
            tokens_in=100,
            tokens_out=50,
            cost_usd=0.001,
            latency_seconds=0.01,
        )


def _config(**overrides: object) -> VlmPipelineConfig:
    base: dict[str, object] = {
        "generation_model": "fake-model",
        "solver_model": "fake-model",
        "critic_model": "fake-model",
        "dataset_version": "test",
        "concurrency": 1,
        "require_solver_agreement": True,
        "answer_contract_enabled": False,
        "difficulty_policy_enabled": False,
        "skills_enabled": False,
    }
    base.update(overrides)
    return VlmPipelineConfig(**base)  # type: ignore[arg-type]


def _run(tmp_path: Path, client: FakeVisionClient, **overrides: object) -> object:
    image = tmp_path / "image.png"
    support.write_test_image(image)
    record = support.make_image_record(image_id=_IMAGE_ID)
    return run_pipeline(
        [(record, image)],
        client=client,
        config=_config(**overrides),
        constitution="constitution",
        cache=None,
    )


def test_pipeline_accepts_critic_passed_and_solver_agreed_questions(tmp_path) -> None:
    client = FakeVisionClient(
        {
            "generation": _generation_payload(),
            "solver": _solver_payload(),
            "critic": _critic_payload(),
        }
    )
    result = _run(tmp_path, client)
    assert len(result.qa_records) == 2
    record = result.qa_records[0]
    assert record.generation.method == "vlm_first"
    assert record.vlm is not None
    assert record.vlm.agreement == "agree"
    assert record.vlm.generator is not None and record.vlm.generator.model == "fake-model"
    assert record.vlm.solver is not None and record.vlm.solver.confidence == 0.9
    assert record.vlm.critic is not None and record.vlm.critic.overall_pass is True
    assert record.verification.status.value == "verified"
    assert record.answer_symbolic.value is True
    stats = result.stats()
    assert stats["accepted_questions"] == 2
    assert stats["candidates_generated"] == 2
    assert stats["candidates_selected"] == 2
    assert stats["reasoning_diversity"] >= 2
    assert {candidate["status"] for candidate in result.outcomes[0].candidates} == {"selected"}


def test_pipeline_rejects_critic_failures(tmp_path) -> None:
    client = FakeVisionClient(
        {"generation": _generation_payload(), "solver": _solver_payload(), "critic": _critic_payload(overall=False)}
    )
    result = _run(tmp_path, client)
    assert result.qa_records == []
    codes = [rejection["code"] for outcome in result.outcomes for rejection in outcome.question_rejections]
    assert codes == ["critic_rejected", "critic_rejected"]


def test_pipeline_rejects_solver_disagreement(tmp_path) -> None:
    client = FakeVisionClient(
        {"generation": _generation_payload(), "solver": _solver_payload(value=False), "critic": _critic_payload()}
    )
    result = _run(tmp_path, client)
    assert result.qa_records == []
    codes = [rejection["code"] for outcome in result.outcomes for rejection in outcome.question_rejections]
    assert codes == ["solver_disagreement", "solver_disagreement"]


def test_pipeline_rejects_unsuitable_images_without_solving(tmp_path) -> None:
    client = FakeVisionClient({"generation": _generation_payload(suitability="unsuitable")})
    result = _run(tmp_path, client)
    assert result.qa_records == []
    assert result.outcomes[0].image_rejection is not None
    assert result.outcomes[0].image_rejection["code"] == "image_unsuitable"
    assert "solver" not in client.calls and "critic" not in client.calls


def test_exact_geometry_overrides_vlm_consensus(tmp_path) -> None:
    record = support.make_image_record(image_id=_IMAGE_ID)
    record.domain = Domain.RENDERED
    record.source = ImageSource.RENDERED
    scene = support.make_scene_graph([support.make_object("o1", "cup")], image_id=_IMAGE_ID)
    image = tmp_path / "rendered.png"
    support.write_test_image(image)
    client = FakeVisionClient(
        {
            "generation": _generation_payload(grounded=["ถ้วย", "จาน"]),
            "solver": _solver_payload(),
            "critic": _critic_payload(),
        }
    )
    result = run_pipeline(
        [(record, image)],
        client=client,
        config=_config(),
        constitution="c",
        scene_graphs={_IMAGE_ID: scene},
        cache=None,
    )
    assert result.qa_records == []
    codes = [rejection["code"] for outcome in result.outcomes for rejection in outcome.question_rejections]
    assert codes == ["exact_geometry_mismatch", "exact_geometry_mismatch"]


def test_cost_cap_stops_the_run(tmp_path) -> None:
    images: list[tuple[ImageRecord, Path]] = []
    for index in range(3):
        image = tmp_path / f"image-{index}.png"
        support.write_test_image(image)
        record = support.make_image_record(image_id="img_" + f"{index:016x}")
        images.append((record, image))
    client = FakeVisionClient(
        {"generation": _generation_payload(questions=1), "solver": _solver_payload(), "critic": _critic_payload()}
    )
    result = run_pipeline(
        images,
        client=client,
        config=_config(concurrency=1, max_cost_usd=0.0035),
        constitution="c",
        cache=None,
    )
    assert result.stopped_on_cost is True
    assert len(result.outcomes) == 2


def test_cache_resumes_without_new_calls(tmp_path) -> None:
    client = FakeVisionClient(
        {"generation": _generation_payload(questions=1), "solver": _solver_payload(), "critic": _critic_payload()}
    )
    cache = ResultCache(tmp_path / "cache.jsonl", _config().cache_key())
    image = tmp_path / "image.png"
    support.write_test_image(image)
    record = support.make_image_record(image_id=_IMAGE_ID)
    first = run_pipeline([(record, image)], client=client, config=_config(), constitution="c", cache=cache)
    calls_after_first = len(client.calls)
    second = run_pipeline([(record, image)], client=client, config=_config(), constitution="c", cache=cache)
    assert len(second.qa_records) == len(first.qa_records)
    assert second.cache_hits == 1
    assert len(client.calls) == calls_after_first


def test_object_reference_frame_questions_are_rejected(tmp_path) -> None:
    payload = _generation_payload(questions=1)
    payload["questions"][0]["reference_frame"] = "object"  # type: ignore[index]
    client = FakeVisionClient({"generation": payload, "solver": _solver_payload(), "critic": _critic_payload()})
    result = _run(tmp_path, client)
    assert result.qa_records == []
    codes = [rejection["code"] for outcome in result.outcomes for rejection in outcome.question_rejections]
    assert codes == ["object_frame_without_reference"]
