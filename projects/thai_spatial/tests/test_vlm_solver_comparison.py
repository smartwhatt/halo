"""Frozen-pool blind-solver comparison: prompts, references, aggregation and QC export.

Every provider call is replaced by an injected fake client, so these tests never touch
the network, a provider key or a candidate image file.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.vlm_solver_comparison import (
    CallSettings,
    SolverSpec,
    aggregate,
    answer_schema_hint,
    build_parser,
    build_solve_prompt,
    evaluate_pool,
    human_qc_rows,
    load_candidates,
    load_candidates_from_csv,
    main,
    match_references,
    parse_references,
    parse_solver_reply,
    run,
    write_human_qc,
)
from thai_spatial.schemas import AnswerType
from thai_spatial.vlm.contracts import VisionProviderError, VisionRequest, VisionResponse, VlmOutputError

_GENERATOR_REASONING_SENTINEL = "GENERATOR_REASONING_SENTINEL"
_GENERATOR_EVIDENCE_SENTINEL = "GENERATOR_EVIDENCE_SENTINEL"


class FakeVisionClient:
    """Offline `StructuredVisionClient` replaying canned payloads and recording requests."""

    provider = "fake"

    def __init__(
        self,
        payloads: list[dict[str, Any]],
        *,
        tokens_in: int = 1000,
        tokens_out: int = 200,
        cost_usd: float = 0.001,
        latency_seconds: float = 1.5,
        error: Exception | None = None,
    ) -> None:
        self.payloads = list(payloads)
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.cost_usd = cost_usd
        self.latency_seconds = latency_seconds
        self.error = error
        self.requests: list[VisionRequest] = []

    def complete(self, request: VisionRequest) -> VisionResponse:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        if not self.payloads:
            raise AssertionError("unexpected provider call: the fake client has no payload left")
        payload = self.payloads.pop(0)
        return VisionResponse(
            text=json.dumps(payload, ensure_ascii=False),
            payload=payload,
            provider=self.provider,
            model=request.model,
            tokens_in=self.tokens_in,
            tokens_out=self.tokens_out,
            cost_usd=self.cost_usd,
            latency_seconds=self.latency_seconds,
        )


def _symbolic(answer_type: str, value: object, label_th: str | None = None) -> dict[str, Any]:
    return {"type": answer_type, "value": value, "label_th": label_th}


def _payload(
    *,
    answer_th: str,
    symbolic: dict[str, Any],
    confidence: float = 0.9,
    flags: tuple[str, ...] = (),
    references: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "answer_th": answer_th,
        "answer_symbolic": symbolic,
        "confidence": confidence,
        "reasoning_th": "SOLVER_REASONING",
        "ambiguity_flags": list(flags),
        "referenced_entities": references or [],
    }


def _candidate(
    *,
    image_id: str,
    index: int,
    question_th: str,
    answer_th: str,
    symbolic: dict[str, Any],
    labels: tuple[str, ...],
    task_type: str = "spatial_counting",
    difficulty_band: str = "easy",
) -> dict[str, Any]:
    return {
        "candidate_index": index,
        "status": "selected",
        "question_th": question_th,
        "answer_th": answer_th,
        "answer_symbolic": symbolic,
        "task_type": task_type,
        "difficulty_band": difficulty_band,
        "reference_frame": "image",
        "reasoning_primitives": ["COUNT"],
        "operation_steps": [{"step": 1, "primitive": "COUNT", "target": "คนบนหลังช้าง", "depends_on": [], "detail": ""}],
        "reasoning_th": _GENERATOR_REASONING_SENTINEL,
        "visual_evidence": [_GENERATOR_EVIDENCE_SENTINEL],
        "grounded_labels": list(labels),
        "uncertainty_flags": [],
        "image_id": image_id,
        "image_path": f"/data/vlm_pilot/images/{image_id}.jpg",
        "requested_skill": "conditional_counting",
        "generator_model": "zai-org/GLM-5.3-Flash",
        "rejection_codes": [],
    }


def _write_candidates(directory: Path, records: list[dict[str, Any]]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "vlm_candidates.jsonl"
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
    return path


def _fixture_records() -> list[dict[str, Any]]:
    return [
        _candidate(
            image_id="img_aaa",
            index=0,
            question_th="บนหลังช้างมีคนนั่งอยู่กี่คน",
            answer_th="2 คน",
            symbolic=_symbolic("count", 2),
            labels=("ช้าง", "คนขี่ช้าง"),
        ),
        _candidate(
            image_id="img_bbb",
            index=0,
            question_th="เรืออยู่ทางซ้ายของบ้านหรือไม่",
            answer_th="ใช่",
            symbolic=_symbolic("boolean", True),
            labels=("เรือ", "บ้าน"),
            task_type="relative_position",
        ),
    ]


def _solvers() -> list[SolverSpec]:
    return [
        SolverSpec(
            name="glm",
            provider="baseten",
            model="zai-org/GLM-5.3-Flash",
            price_input_per_mtok=0.06,
            price_output_per_mtok=0.36,
        ),
        SolverSpec(
            name="qwen",
            provider="openrouter",
            model="qwen/qwen4-35b-a3b",
            price_input_per_mtok=0.024,
            price_output_per_mtok=0.144,
        ),
    ]


def _glm_payloads() -> list[dict[str, Any]]:
    return [
        _payload(
            answer_th="2 คน",
            symbolic=_symbolic("count", 2),
            references=[{"label_th": "ช้าง"}, {"label_th": "คนขี่ช้าง"}],
        ),
        _payload(
            answer_th="ใช่",
            symbolic=_symbolic("boolean", True),
            references=[{"label_th": "เรือ"}, {"label_th": "บ้าน"}],
        ),
    ]


def _qwen_payloads() -> list[dict[str, Any]]:
    return [
        _payload(
            answer_th="3 คน",
            symbolic=_symbolic("count", 3),
            confidence=0.4,
            flags=("occluded",),
            references=[{"label_th": "ช้าง"}],
        ),
        _payload(
            answer_th="ไม่ใช่",
            symbolic=_symbolic("boolean", False),
            confidence=0.3,
            flags=("blurry",),
            references=[],
        ),
    ]


def _evaluate_fixture(
    tmp_path: Path,
) -> tuple[list[dict[str, Any]], list[SolverSpec], list[dict[str, Any]], dict[str, FakeVisionClient]]:
    path = _write_candidates(tmp_path / "pilot_fixture", _fixture_records())
    candidates, file_info = load_candidates([(None, path)])
    clients = {"glm": FakeVisionClient(_glm_payloads()), "qwen": FakeVisionClient(_qwen_payloads())}
    records, skipped = evaluate_pool(
        candidates,
        _solvers(),
        clients,
        settings=CallSettings(),
        concurrency=2,
        results_path=tmp_path / "results.jsonl",
    )
    assert skipped == 0
    return records, _solvers(), file_info, clients


#: Every column the QC comparison export writes; CSV tests build rows from this shape.
_CSV_FIELDS = [
    "pair_id",
    "image_id",
    "config",
    "domain",
    "task_type",
    "difficulty_band",
    "skill",
    "old_question",
    "new_question",
    "new_answer_th",
    "new_answer_symbolic",
    "reasoning_primitives",
    "operation_steps",
    "generator_reasoning",
    "solver_answer",
    "old_rating",
    "new_rating",
    "preference",
    "status",
    "flags",
    "comment",
    "updated_at",
    "license",
    "attribution",
    "generator_model",
    "solver_model",
    "critic_model",
    "image_path",
    "source_url",
]

_ORIGINAL_SOLVER_ANSWER = {
    "answer_th": "2 คน",
    "answer_symbolic": _symbolic("count", 2),
    "confidence": 0.8,
    "reasoning_th": "ORIGINAL_SOLVER_REASONING",
    "ambiguity_flags": [],
}


def _csv_row(
    *,
    pair_id: str,
    image_id: str,
    config: str,
    question_th: str,
    answer_th: str,
    symbolic: dict[str, Any],
    operation_steps: str = "1 COUNT คนบนหลังช้าง: นับจำนวนคน",
    status: str = "selected",
    image_path: str | None = None,
    solver_answer: dict[str, Any] | None = None,
    task_type: str = "spatial_counting",
    difficulty_band: str = "easy",
) -> dict[str, str]:
    return {
        "pair_id": pair_id,
        "image_id": image_id,
        "config": config,
        "domain": "general_real",
        "task_type": task_type,
        "difficulty_band": difficulty_band,
        "skill": task_type,
        "old_question": "ในภาพมีช้างหรือไม่?",
        "new_question": question_th,
        "new_answer_th": answer_th,
        "new_answer_symbolic": json.dumps(symbolic, ensure_ascii=False),
        "reasoning_primitives": "COUNT",
        "operation_steps": operation_steps,
        "generator_reasoning": _GENERATOR_REASONING_SENTINEL,
        "solver_answer": "" if solver_answer is None else json.dumps(solver_answer, ensure_ascii=False),
        "old_rating": "",
        "new_rating": "",
        "preference": "",
        "status": status,
        "flags": "",
        "comment": "",
        "updated_at": "",
        "license": "cc-by-2.0",
        "attribution": "flickr",
        "generator_model": "zai-org/GLM-5.3-Flash",
        "solver_model": "",
        "critic_model": "",
        "image_path": f"/lanta/data/vlm_pilot/images/{image_id}.jpg" if image_path is None else image_path,
        "source_url": "https://example.test/photo",
    }


def _csv_fixture_rows() -> list[dict[str, str]]:
    return [
        _csv_row(
            pair_id="pilot::img_aaa::0",
            image_id="img_aaa",
            config="pilot",
            question_th="บนหลังช้างมีคนนั่งอยู่กี่คน",
            answer_th="2 คน",
            symbolic=_symbolic("count", 2),
            operation_steps=("1 COUNT คนบนหลังช้าง: นับจำนวนคน | 2 COUNT คนที่ผ่านการคัดกรอง <- 1: นับซ้ำเฉพาะคนที่ไม่ถูกบัง"),
            solver_answer=_ORIGINAL_SOLVER_ANSWER,
        ),
        _csv_row(
            pair_id="pilot::img_bbb::0",
            image_id="img_bbb",
            config="pilot",
            question_th="เรืออยู่ทางซ้ายของบ้านหรือไม่",
            answer_th="ใช่",
            symbolic=_symbolic("boolean", True),
            operation_steps="1 LOCATE เรือ: ระบุตำแหน่งเรือ | 2 RELATE เรือกับบ้าน <- 1: เทียบซ้าย-ขวา",
            task_type="relative_position",
        ),
        _csv_row(
            pair_id="pilot::img_rej::0",
            image_id="img_rej",
            config="",
            question_th="—",
            answer_th="—",
            symbolic=_symbolic("boolean", False),
            operation_steps="",
            status="image_rejected",
            image_path="",
        ),
    ]


def _write_csv(directory: Path, rows: list[dict[str, str]]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "qc_comparison_ratings.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _csv_payloads() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    glm = [
        _payload(
            answer_th="2 คน",
            symbolic=_symbolic("count", 2),
            references=[{"label_th": "ช้าง"}, {"label_th": "คนขี่ช้าง"}],
        ),
        _payload(
            answer_th="ใช่",
            symbolic=_symbolic("boolean", True),
            references=[{"label_th": "เรือ"}, {"label_th": "บ้าน"}],
        ),
    ]
    qwen = [
        _payload(
            answer_th="3 คน",
            symbolic=_symbolic("count", 3),
            confidence=0.4,
            flags=("occluded",),
            references=[{"label_th": "ช้าง"}],
        ),
        _payload(
            answer_th="ใช่",
            symbolic=_symbolic("boolean", True),
            references=[{"label_th": "เรือ"}, {"label_th": "บ้าน"}],
        ),
    ]
    return glm, qwen


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def test_comparison_prompt_is_the_canonical_blind_solver_contract() -> None:
    system_prompt, user_prompt = build_solve_prompt(
        "บนหลังช้างมีคนนั่งอยู่กี่คน", "spatial_counting", answer_schema_hint(AnswerType.COUNT)
    )
    combined = system_prompt + "\n" + user_prompt
    assert "referenced_entities" in user_prompt
    assert '"answer_symbolic"' in system_prompt and '"ambiguity_flags"' in system_prompt
    assert "attributes" in user_prompt and "point" in user_prompt
    assert "บนหลังช้างมีคนนั่งอยู่กี่คน" in user_prompt
    assert _GENERATOR_REASONING_SENTINEL not in combined
    assert _GENERATOR_EVIDENCE_SENTINEL not in combined
    assert "answer_th" in system_prompt


@pytest.mark.parametrize(
    ("answer_type", "token"),
    [
        (AnswerType.BOOLEAN, "boolean"),
        (AnswerType.COUNT, "count"),
        (AnswerType.DIRECTION, "direction"),
        (AnswerType.LABEL, "label"),
        (AnswerType.ORDERED, "ordered"),
    ],
)
def test_answer_schema_hint_names_every_supported_answer_type(answer_type: AnswerType, token: str) -> None:
    assert token in answer_schema_hint(answer_type)


def test_answer_schema_hint_refuses_a_type_outside_the_solver_ontology() -> None:
    with pytest.raises(ValueError, match="no answer shape"):
        answer_schema_hint(AnswerType.SET)


# ---------------------------------------------------------------------------
# Reference parsing
# ---------------------------------------------------------------------------


def test_parse_references_keeps_label_attributes_and_normalized_geometry() -> None:
    references, issues = parse_references(
        {
            "referenced_entities": [
                {
                    "surface_th": "ช้างตัวใหญ่",
                    "label_th": "ช้าง",
                    "attributes": ["สีเทา", "ลำตัวใหญ่"],
                    "bbox": [0.1, 0.2, 0.5, 0.8],
                    "point": [0.3, 0.5],
                }
            ]
        }
    )
    assert issues == []
    assert len(references) == 1
    reference = references[0]
    assert reference.label_th == "ช้าง"
    assert reference.surface_th == "ช้างตัวใหญ่"
    assert reference.attributes == ("สีเทา", "ลำตัวใหญ่")
    assert reference.bbox == (0.1, 0.2, 0.5, 0.8)
    assert reference.point == (0.3, 0.5)


def test_parse_references_keeps_the_entity_when_geometry_is_malformed() -> None:
    references, issues = parse_references(
        {"referenced_entities": [{"label_th": "ช้าง", "bbox": [0.5, 0.5], "point": [1.4, 0.2]}]}
    )
    assert [reference.label_th for reference in references] == ["ช้าง"]
    assert references[0].bbox is None
    assert references[0].point is None
    assert any("bbox" in issue for issue in issues)
    assert any("point" in issue for issue in issues)


def test_parse_references_drops_entries_without_a_label_and_reports_it() -> None:
    references, issues = parse_references({"referenced_entities": [{"attributes": ["สีแดง"]}, "not-an-object"]})
    assert references == []
    assert any("neither label_th" in issue for issue in issues)
    assert any("not an object" in issue for issue in issues)


def test_parse_references_requires_the_field_to_be_a_list() -> None:
    assert parse_references({}) == ([], ["referenced_entities field is missing"])
    references, issues = parse_references({"referenced_entities": "ช้าง"})
    assert references == []
    assert issues == ["referenced_entities must be a list"]
    legacy, legacy_issues = parse_references({"references": [{"label_th": "ช้าง"}]})
    assert [reference.label_th for reference in legacy] == ["ช้าง"]
    assert legacy_issues == []


def test_parse_solver_reply_requires_the_strict_answer_contract() -> None:
    with pytest.raises(VlmOutputError, match="answer_symbolic"):
        parse_solver_reply({"answer_th": "2 คน", "confidence": 0.9, "reasoning_th": "see the image"})
    answer, references, issues = parse_solver_reply(
        _payload(answer_th="2 คน", symbolic=_symbolic("count", 2), references=[{"label_th": "ช้าง"}])
    )
    assert answer.answer_symbolic.value == 2
    assert [reference.label_th for reference in references] == ["ช้าง"]
    assert issues == []


# ---------------------------------------------------------------------------
# Reference agreement
# ---------------------------------------------------------------------------


def _references(payload_refs: list[dict[str, Any]]) -> list[Any]:
    references, issues = parse_references({"referenced_entities": payload_refs})
    assert issues == []
    return references


def test_match_references_matches_an_attribute_to_the_generator_label() -> None:
    agreement = match_references(
        ["รถสีแดง", "ช้าง"],
        _references([{"label_th": "รถ", "attributes": ["สีแดง"]}, {"label_th": "ช้าง"}]),
    )
    assert agreement.recall == 1.0
    assert agreement.precision == 1.0
    assert agreement.f1 == 1.0
    assert agreement.entity_agreement is True
    assert ("รถสีแดง", "รถ") in agreement.matched


def test_match_references_reports_missing_and_unmatched_entities() -> None:
    agreement = match_references(["ขวดน้ำปลา", "ขวดซีอิ๊ว"], _references([{"label_th": "ขวดน้ำปลา"}]))
    assert agreement.recall == 0.5
    assert agreement.precision == 1.0
    assert agreement.missing == ("ขวดซีอิ๊ว",)
    assert agreement.unmatched_references == ()
    assert agreement.entity_agreement is False
    extra = match_references(["รถ"], _references([{"label_th": "ช้าง"}]))
    assert extra.recall == 0.0
    assert extra.unmatched_references == ("ช้าง",)


def test_match_references_never_matches_a_short_fragment_by_containment() -> None:
    agreement = match_references(["คน"], _references([{"label_th": "คนขี่ช้าง"}]))
    assert agreement.recall == 0.0
    assert agreement.missing == ("คน",)


# ---------------------------------------------------------------------------
# Pool evaluation
# ---------------------------------------------------------------------------


def _records_by_pair(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(record["pair_id"]): record for record in records}


def test_evaluate_pool_runs_both_solvers_on_the_same_blind_question(tmp_path: Path) -> None:
    records, _, _, clients = _evaluate_fixture(tmp_path)
    by_pair = _records_by_pair(records)
    first = by_pair["pilot_fixture:img_aaa:0"]
    assert first["config"] == "pilot_fixture"
    assert first["generator"]["grounded_labels"] == ["ช้าง", "คนขี่ช้าง"]
    assert first["generator"]["operation_chain"][0]["primitive"] == "COUNT"
    glm = first["solvers"]["glm"]
    qwen = first["solvers"]["qwen"]
    assert glm["valid"] is True and qwen["valid"] is True
    assert glm["agreement"] == "agree"
    assert glm["normalized_agreement"] is True
    assert glm["reference_agreement"]["recall"] == 1.0
    assert glm["reference_agreement"]["entity_agreement"] is True
    assert glm["ambiguous"] is False
    assert qwen["agreement"] == "disagree"
    assert qwen["normalized_agreement"] is False
    assert qwen["reference_agreement"]["recall"] == 0.5
    assert qwen["reference_agreement"]["missing"] == ["คนขี่ช้าง"]
    assert qwen["ambiguous"] is True
    comparison = first["comparison"]
    assert comparison["solver_pair"]["symbolic_agreement"] is False
    assert "solver_disagrees:qwen" in comparison["review_reasons"]
    assert "solver_ambiguous:qwen" in comparison["review_reasons"]
    assert "solvers_disagree_with_each_other" in comparison["review_reasons"]
    # Both solvers saw the same image + question prompt and never the generator's fields.
    glm_client, qwen_client = clients["glm"], clients["qwen"]
    assert len(glm_client.requests) == 2 and len(qwen_client.requests) == 2
    assert glm_client.requests[0].user_prompt == qwen_client.requests[0].user_prompt
    assert glm_client.requests[0].system_prompt == qwen_client.requests[0].system_prompt
    prompt = glm_client.requests[0].system_prompt + "\n" + glm_client.requests[0].user_prompt
    assert "บนหลังช้างมีคนนั่งอยู่กี่คน" in prompt
    assert _GENERATOR_REASONING_SENTINEL not in prompt
    assert _GENERATOR_EVIDENCE_SENTINEL not in prompt
    assert glm_client.requests[0].image_path.endswith("img_aaa.jpg")


def test_evaluate_pool_retries_one_invalid_output(tmp_path: Path) -> None:
    path = _write_candidates(tmp_path / "pilot", [_fixture_records()[0]])
    candidates, _ = load_candidates([(None, path)])
    invalid = {"answer_th": "2 คน"}
    client = FakeVisionClient([invalid, _glm_payloads()[0]])
    records, skipped = evaluate_pool(
        candidates,
        _solvers()[:1],
        {"glm": client},
        settings=CallSettings(attempts=2),
        concurrency=1,
    )
    assert skipped == 0
    evaluation = records[0]["solvers"]["glm"]
    assert evaluation["valid"] is True
    assert evaluation["attempts"] == 2
    assert len(client.requests) == 2


def test_evaluate_pool_marks_a_persistently_invalid_response(tmp_path: Path) -> None:
    path = _write_candidates(tmp_path / "pilot", [_fixture_records()[0]])
    candidates, _ = load_candidates([(None, path)])
    client = FakeVisionClient([{"answer_th": "2 คน"}, {"answer_th": "2 คน"}])
    records, _ = evaluate_pool(candidates, _solvers()[:1], {"glm": client}, settings=CallSettings(attempts=2))
    evaluation = records[0]["solvers"]["glm"]
    assert evaluation["valid"] is False
    assert evaluation["attempts"] == 2
    assert evaluation["error"].startswith("contract error")
    assert records[0]["comparison"]["review_reasons"] == ["invalid_solver_response:glm"]


def test_evaluate_pool_retries_a_provider_error_then_records_the_failure(tmp_path: Path) -> None:
    path = _write_candidates(tmp_path / "pilot", [_fixture_records()[0]])
    candidates, _ = load_candidates([(None, path)])
    client = FakeVisionClient([], error=VisionProviderError("HTTP 429: slow down"))
    records, _ = evaluate_pool(candidates, _solvers()[:1], {"glm": client}, settings=CallSettings(attempts=2))
    evaluation = records[0]["solvers"]["glm"]
    assert evaluation["valid"] is False
    assert evaluation["attempts"] == 2
    assert evaluation["error"].startswith("provider error")
    assert len(client.requests) == 2


def test_evaluate_pool_stops_launching_calls_at_the_cost_cap(tmp_path: Path) -> None:
    records = [_fixture_records()[0], _fixture_records()[1]]
    for index, record in enumerate(records):
        record["candidate_index"] = index
    path = _write_candidates(tmp_path / "pilot", records)
    candidates, _ = load_candidates([(None, path)])
    client = FakeVisionClient([_glm_payloads()[0], _glm_payloads()[1], _glm_payloads()[0]], cost_usd=0.5)
    pair_records, skipped_calls = evaluate_pool(
        candidates,
        _solvers()[:1],
        {"glm": client},
        settings=CallSettings(attempts=1),
        concurrency=1,
        max_cost_usd=0.4,
    )
    assert skipped_calls == 1
    assert len(pair_records) == 2
    by_pair = _records_by_pair(pair_records)
    skipped = by_pair["pilot:img_bbb:1"]["solvers"]["glm"]
    assert skipped["skipped"] is True
    assert skipped["error"] == "cost_cap_exceeded"


def test_evaluate_pool_resume_skips_recorded_pairs(tmp_path: Path) -> None:
    path = _write_candidates(tmp_path / "pilot", [_fixture_records()[0]])
    candidates, _ = load_candidates([(None, path)])
    results_path = tmp_path / "results.jsonl"
    first_client = FakeVisionClient([_glm_payloads()[0]])
    records, _ = evaluate_pool(
        candidates,
        _solvers()[:1],
        {"glm": first_client},
        settings=CallSettings(attempts=1),
        concurrency=1,
        results_path=results_path,
    )
    assert len(records) == 1
    fresh_client = FakeVisionClient([])
    new_records, skipped = evaluate_pool(
        candidates,
        _solvers()[:1],
        {"glm": fresh_client},
        settings=CallSettings(attempts=1),
        concurrency=1,
        results_path=results_path,
        skip_pair_ids=frozenset(record["pair_id"] for record in records),
    )
    assert new_records == []
    assert skipped == 0
    assert fresh_client.requests == []


# ---------------------------------------------------------------------------
# Aggregation and QC export
# ---------------------------------------------------------------------------


def test_aggregate_rates_per_solver_and_per_configuration(tmp_path: Path) -> None:
    records, solvers, file_info, _ = _evaluate_fixture(tmp_path)
    summary = aggregate(
        records,
        solvers=solvers,
        file_info=file_info,
        config_order=[str(info["config"]) for info in file_info],
        pool_size=2,
        started_at="2026-12-09T00:00:00Z",
        elapsed_seconds=12.5,
        skipped_calls=0,
        out_dir=tmp_path,
    )
    glm = summary["per_solver"]["glm"]
    qwen = summary["per_solver"]["qwen"]
    assert summary["frozen_pool"]["evaluated_candidates"] == 2
    assert summary["frozen_pool"]["images"] == 2
    assert summary["calls"]["attempted"] == 4
    assert glm["validity_rate"] == 1.0
    assert glm["exact_agreement_rate"] == 1.0
    assert glm["normalized_agreement_rate"] == 1.0
    assert glm["reference_recall_mean"] == 1.0
    assert glm["entity_agreement_rate"] == 1.0
    assert glm["ambiguity_rate"] == 0.0
    assert glm["cost_usd"] == 0.002
    assert glm["tokens_in"] == 2000
    assert qwen["validity_rate"] == 1.0
    assert qwen["exact_agreement_rate"] == 0.0
    assert qwen["exact_disagreement_rate"] == 1.0
    assert qwen["normalized_agreement_rate"] == 0.0
    assert qwen["reference_recall_mean"] == 0.25
    assert qwen["entity_agreement_rate"] == 0.0
    assert qwen["ambiguity_rate"] == 1.0
    between = summary["between_solvers"]
    assert between["both_valid"] == 2
    assert between["symbolic_agreement_rate"] == 0.0
    assert between["both_agree_with_generator"] == 0
    assert between["one_agrees_with_generator"] == 2
    assert between["ambiguity_disagreement"] == 2
    assert summary["per_config"]["pilot_fixture"]["candidates"] == 2
    assert summary["per_config"]["pilot_fixture"]["answer_types"] == {"count": 1, "boolean": 1}
    assert summary["per_config"]["pilot_fixture"]["per_solver"]["qwen"]["exact_disagree"] == 2
    assert len(summary["examples"]["disagreements"]["qwen"]) == 2
    assert summary["examples"]["disagreements"].get("glm") is None
    assert summary["ambiguity"]["any_solver_ambiguity"] == 2


def test_human_qc_rows_and_csv_carry_disagreements_and_ambiguity(tmp_path: Path) -> None:
    records, solvers, _, _ = _evaluate_fixture(tmp_path)
    names = [spec.name for spec in solvers]
    rows = human_qc_rows(records, names)
    assert len(rows) == 2
    by_pair = {row["pair_id"]: row for row in rows}
    first = by_pair["pilot_fixture:img_aaa:0"]
    assert first["question_th"] == "บนหลังช้างมีคนนั่งอยู่กี่คน"
    assert first["generator_answer_th"] == "2 คน"
    assert first["generator_entities"] == "ช้าง | คนขี่ช้าง"
    assert first["qwen_agreement"] == "disagree"
    assert first["qwen_answer_th"] == "3 คน"
    assert first["qwen_ambiguity_flags"] == "occluded"
    assert first["glm_agreement"] == "agree"
    assert first["ambiguous"] == "yes"
    assert "solver_ambiguous:qwen" in first["review_reasons"]
    path = tmp_path / "human_qc.csv"
    write_human_qc(path, rows, names)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        header = handle.readline().strip().split(",")
        assert "generator_answer_th" in header
        assert "generator_entities" in header
        assert "qwen_entities" in header
        assert "review_reasons" in header
    with path.open(encoding="utf-8-sig", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 2
    assert {row["question_th"] for row in csv_rows} == {
        "บนหลังช้างมีคนนั่งอยู่กี่คน",
        "เรืออยู่ทางซ้ายของบ้านหรือไม่",
    }


def test_human_qc_rows_skip_candidates_where_both_solvers_agree(tmp_path: Path) -> None:
    path = _write_candidates(tmp_path / "pilot", [_fixture_records()[0]])
    candidates, _ = load_candidates([(None, path)])
    clients = {"glm": FakeVisionClient([_glm_payloads()[0]]), "qwen": FakeVisionClient([_glm_payloads()[0]])}
    records, _ = evaluate_pool(candidates, _solvers(), clients, settings=CallSettings(), concurrency=2)
    assert human_qc_rows(records, ["glm", "qwen"]) == []


# ---------------------------------------------------------------------------
# CLI paths
# ---------------------------------------------------------------------------


def test_run_writes_results_summary_and_qc_with_injected_clients(tmp_path: Path) -> None:
    path = _write_candidates(tmp_path / "pilot_fixture", _fixture_records())
    out_dir = tmp_path / "out"
    args = build_parser().parse_args(
        ["--candidate-file", f"pilot_fixture={path}", "--out-dir", str(out_dir), "--concurrency", "2"]
    )
    clients = {"glm": FakeVisionClient(_glm_payloads()), "qwen": FakeVisionClient(_qwen_payloads())}
    summary = run(args, clients=clients)
    results = (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(results) == 2
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "human_qc.csv").is_file()
    assert summary["human_qc"]["rows"] == 2
    assert summary["frozen_pool"]["evaluated_candidates"] == 2
    on_disk = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert on_disk["per_solver"]["glm"]["exact_agreement_rate"] == 1.0
    assert on_disk["paths"]["human_qc"].endswith("human_qc.csv")


def test_main_dry_run_reports_the_frozen_pool_without_a_provider_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write_candidates(tmp_path / "pilot", _fixture_records())
    assert main(["--candidate-file", str(path), "--dry-run", "--out-dir", str(tmp_path / "out")]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["dry_run"] is True
    assert printed["frozen_pool"]["candidates"] == 2
    assert printed["planned_calls"] == 4
    assert {solver["name"] for solver in printed["solvers"]} == {"glm", "qwen"}


def test_main_reports_a_missing_candidate_artifact(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--candidate-file", str(tmp_path / "missing.jsonl")]) == 2
    assert "does not exist" in capsys.readouterr().err


def test_load_candidates_defaults_the_config_label_to_the_parent_directory(tmp_path: Path) -> None:
    path = _write_candidates(tmp_path / "variant_skills", [_fixture_records()[0]])
    candidates, file_info = load_candidates([(None, path)])
    assert candidates[0].config == "variant_skills"
    assert candidates[0].pair_id == "variant_skills:img_aaa:0"
    assert file_info[0]["candidates"] == 1
    assert len(file_info[0]["sha256"]) == 64


def test_load_candidates_rejects_duplicate_pair_ids(tmp_path: Path) -> None:
    path = _write_candidates(tmp_path / "pilot", [_fixture_records()[0]])
    with pytest.raises(ValueError, match="duplicate candidate pair id"):
        load_candidates([("pilot", path), ("pilot", path)])


# ---------------------------------------------------------------------------
# CSV pool
# ---------------------------------------------------------------------------


def test_load_candidates_from_csv_keeps_pool_identity_and_skips_rejected(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "source", _csv_fixture_rows())
    candidates, file_info = load_candidates_from_csv(path)
    assert [candidate.pair_id for candidate in candidates] == ["pilot::img_aaa::0", "pilot::img_bbb::0"]
    info = file_info[0]
    assert info["kind"] == "candidate_csv"
    assert info["rows"] == 3 and info["candidates"] == 2 and info["skipped_rows"] == 1
    assert info["skipped"][0]["pair_id"] == "pilot::img_rej::0"
    assert info["per_config"] == {"pilot": 2}
    assert info["selected"] == {"pilot": 2}
    assert info["original_solver_present"] == {"pilot": 1}
    assert len(info["sha256"]) == 64
    assert len(info["pool_fingerprint"]) == 64
    assert info["entity_source"]["kind"] == "operation_steps"
    first = candidates[0]
    assert first.config == "pilot" and first.image_id == "img_aaa"
    assert first.image_path.endswith("img_aaa.jpg")
    assert first.question.question_th == "บนหลังช้างมีคนนั่งอยู่กี่คน"
    assert first.question.answer_symbolic.value == 2
    assert first.question.grounded_labels == ["คนบนหลังช้าง", "คนที่ผ่านการคัดกรอง"]
    assert first.record["status"] == "selected" and first.record["selected"] is True
    assert first.record["original_solver_answer"]["answer_th"] == "2 คน"
    second = candidates[1]
    assert second.record["status"] == "selected" and second.record["selected"] is True
    assert second.record["original_solver_answer"] is None
    _, again = load_candidates_from_csv(path)
    assert again[0]["pool_fingerprint"] == info["pool_fingerprint"]


def test_load_candidates_from_csv_rewrites_the_image_root(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "source", _csv_fixture_rows())
    candidates, _ = load_candidates_from_csv(path, image_root=tmp_path / "images")
    assert candidates[0].image_path == str(tmp_path / "images" / "img_aaa.jpg")


def test_load_candidates_from_csv_enriches_grounded_labels_from_frozen_metadata(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "source", _csv_fixture_rows())
    root = tmp_path / "frozen"
    (root / "pilot").mkdir(parents=True)
    record = {
        "pair_id": "img_aaa::0",
        "variant_b": {
            "status": "selected",
            "metadata": {
                "grounded_labels": ["ช้าง", "คนขี่ช้าง"],
                "visual_evidence": ["คนสองคนนั่งบนหลังช้าง"],
                "uncertainty_flags": ["occluded"],
                "operation_steps": [
                    {"step": 1, "primitive": "COUNT", "target": "คนบนหลังช้าง", "depends_on": [], "detail": ""}
                ],
            },
        },
    }
    (root / "pilot" / "comparison.jsonl").write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    candidates, file_info = load_candidates_from_csv(path, entity_source=root)
    first, second = candidates
    assert first.question.grounded_labels == ["ช้าง", "คนขี่ช้าง"]
    assert first.record["entity_source"] == "frozen_metadata"
    assert first.record["operation_steps"][0]["primitive"] == "COUNT"
    assert second.question.grounded_labels == ["เรือ", "เรือกับบ้าน"]
    assert second.record["entity_source"] == "operation_steps"
    coverage = file_info[0]["entity_source"]
    assert coverage["kind"] == "frozen_metadata"
    assert coverage["matched"] == 1 and coverage["missing"] == 1
    assert coverage["configs"][0]["config"] == "pilot" and coverage["configs"][0]["found"] is True


def test_load_candidates_from_csv_rejects_missing_columns_and_duplicate_pair_ids(tmp_path: Path) -> None:
    missing = tmp_path / "missing.csv"
    missing.write_text("pair_id,image_id\npilot::img_aaa::0,img_aaa\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        load_candidates_from_csv(missing)
    rows = _csv_fixture_rows()
    rows[1]["pair_id"] = rows[0]["pair_id"]
    duplicate = _write_csv(tmp_path / "duplicate", rows)
    with pytest.raises(ValueError, match="duplicate candidate pair id"):
        load_candidates_from_csv(duplicate)


def test_run_on_csv_pool_solves_every_active_row_and_reports_the_focus_configuration(
    tmp_path: Path,
) -> None:
    path = _write_csv(tmp_path / "source", _csv_fixture_rows())
    out_dir = tmp_path / "out"
    args = build_parser().parse_args(
        [
            "--candidate-csv",
            str(path),
            "--out-dir",
            str(out_dir),
            "--concurrency",
            "1",
            "--focus-config",
            "pilot",
        ]
    )
    glm_payloads, qwen_payloads = _csv_payloads()
    clients = {"glm": FakeVisionClient(glm_payloads), "qwen": FakeVisionClient(qwen_payloads)}
    summary = run(args, clients=clients)
    results = [json.loads(line) for line in (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [record["pair_id"] for record in results] == ["pilot::img_aaa::0", "pilot::img_bbb::0"]
    first = results[0]
    assert first["config"] == "pilot"
    assert first["generator"]["grounded_labels"] == ["คนบนหลังช้าง", "คนที่ผ่านการคัดกรอง"]
    assert first["original_solver"]["present"] is True
    assert first["original_solver"]["agreement"] == "agree"
    assert first["solvers"]["glm"]["agreement"] == "agree"
    assert first["solvers"]["qwen"]["agreement"] == "disagree"
    assert first["solvers"]["glm"]["reference_agreement"]["recall"] == 0.5
    assert summary["frozen_pool"]["source"] == "candidate_csv"
    assert summary["frozen_pool"]["csv_rows"] == 3
    assert summary["frozen_pool"]["skipped_rows"] == 1
    assert len(summary["frozen_pool"]["pool_fingerprint"]) == 64
    assert summary["subgroups"]["coverage"]["candidates"] == 2
    assert summary["subgroups"]["coverage"]["original_solver_present"] == 1
    focus = summary["focus_config"]
    assert focus["config"] == "pilot"
    assert focus["coverage"]["candidates"] == 2 and focus["coverage"]["selected"] == 2
    assert focus["coverage"]["original_solver_present"] == 1
    assert len(focus["candidates"]) == 2
    assert summary["human_qc"]["rows"] == 2
    assert summary["human_qc"]["original_solver_rows"] == 1
    assert summary["human_qc"]["focus_rows"] == 2
    on_disk = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert on_disk["focus_config"]["config"] == "pilot"
    # Both solvers see the same blind prompt and nothing the generator answered.
    glm_prompt = clients["glm"].requests[0]
    qwen_prompt = clients["qwen"].requests[0]
    assert glm_prompt.user_prompt == qwen_prompt.user_prompt
    combined = glm_prompt.system_prompt + "\n" + glm_prompt.user_prompt
    assert "referenced_entities" in combined
    assert "บนหลังช้างมีคนนั่งอยู่กี่คน" in combined
    assert "2 คน" not in combined
    assert _GENERATOR_REASONING_SENTINEL not in combined
    with (out_dir / "human_qc.csv").open(encoding="utf-8-sig", newline="") as handle:
        qc_rows = list(csv.DictReader(handle))
    assert {row["pair_id"] for row in qc_rows} == {"pilot::img_aaa::0", "pilot::img_bbb::0"}
    by_pair = {row["pair_id"]: row for row in qc_rows}
    assert by_pair["pilot::img_aaa::0"]["original_solver_present"] == "yes"
    assert by_pair["pilot::img_aaa::0"]["qwen_agreement"] == "disagree"
    assert "focus_config_diagnostic" in by_pair["pilot::img_bbb::0"]["review_reasons"]


def test_main_dry_run_on_a_csv_reports_the_pool_identity(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write_csv(tmp_path / "source", _csv_fixture_rows())
    assert main(["--candidate-csv", str(path), "--dry-run", "--out-dir", str(tmp_path / "out")]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["dry_run"] is True
    assert printed["frozen_pool"]["source"] == "candidate_csv"
    assert printed["frozen_pool"]["candidates"] == 2
    assert printed["frozen_pool"]["csv_rows"] == 3
    assert printed["frozen_pool"]["skipped_rows"] == 1
    assert printed["planned_calls"] == 4


def test_run_refuses_mixing_pool_sources_or_csv_only_options(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "source", _csv_fixture_rows())
    args = build_parser().parse_args(["--candidate-csv", str(path), "--candidate-file", str(path)])
    with pytest.raises(ValueError, match="cannot be combined"):
        run(args, clients={})
    args = build_parser().parse_args(["--image-root", str(tmp_path)])
    with pytest.raises(ValueError, match="apply only to --candidate-csv"):
        run(args, clients={})
