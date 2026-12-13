"""Bounded one-shot repair: recoverability policy, the edit contract and provenance.

Every provider call in these tests is a local fake, so the stage runs offline. The
truth-change and claim-change payloads are the ones a real model is most likely to
return when it tries to "fix" a candidate; the parser must revert them instead of
silently shipping a different question.
"""

from __future__ import annotations

import json

import pytest

from thai_spatial.schemas import AnswerType, DifficultyBand, ReferenceFrame, SymbolicAnswer, TaskType
from thai_spatial.vlm.answer_contract import AnswerContractFinding
from thai_spatial.vlm.contracts import (
    OperationStep,
    SpatialPrimitive,
    VisionProviderError,
    VisionRequest,
    VisionResponse,
    VlmQuestion,
)
from thai_spatial.vlm.repair import (
    ANSWER_NOT_CANONICAL,
    DIFFICULTY_LABEL_UNSUPPORTED,
    FIELD_NOT_EDITABLE,
    GROUND_TRUTH_CHANGED,
    INVALID_PAYLOAD,
    INVALID_QUESTION,
    MAX_REPAIR_ATTEMPTS,
    NO_CHANGE,
    NON_RECOVERABLE_CODES,
    RECOVERABLE_CODES,
    REPAIR_PROMPT_VERSION,
    RepairBoundError,
    RepairDecision,
    RepairRecord,
    RepairStatus,
    build_repair_request,
    classify_rejection,
    load_repair_prompt,
    parse_repair_response,
    repair_candidate,
)

_REPAIRED_QUESTION_TH = "เรือลำนี้อยู่ทางซ้ายของร้านอาหารหรือไม่"
_ORIGINAL_QUESTION_TH = "เรืออยู่ทางซ้ายของร้านอาหารหรือไม่"

_FROZEN_PAYLOADS = [
    {"visual_evidence": ["another claim"]},
    {"spatial_operations": ["COUNT"]},
    {"operation_steps": [{"step": 1, "primitive": "LOCATE", "target": "เรือ"}]},
    {"grounded_labels": ["เรือ"]},
    {"reference_frame": "camera"},
    {"task_type": "spatial_counting"},
    {"requested_skill": None},
    {"uncertainty_flags": []},
]


def make_question(**overrides: object) -> VlmQuestion:
    fields: dict[str, object] = {
        "question_th": _ORIGINAL_QUESTION_TH,
        "answer_th": "ใช่",
        "answer_symbolic": SymbolicAnswer(type=AnswerType.BOOLEAN, value=True),
        "task_type": TaskType.RELATIVE_POSITION,
        "difficulty_band": DifficultyBand.EASY,
        "reference_frame": ReferenceFrame.IMAGE,
        "visual_evidence": ["เรืออยู่ทางซ้ายของร้านอาหาร"],
        "spatial_operations": ["RELATE"],
        "reasoning_th": "เรืออยู่ทางซ้ายของร้านอาหารในภาพ",
        "operation_steps": [OperationStep(step=1, primitive=SpatialPrimitive.RELATE, target="เรือกับร้านอาหาร")],
        "grounded_labels": ["เรือ", "ร้านอาหาร"],
    }
    fields.update(overrides)
    return VlmQuestion(**fields)


class _ScriptedClient:
    provider = "fake"

    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.requests: list[VisionRequest] = []

    def complete(self, request: VisionRequest) -> VisionResponse:
        self.requests.append(request)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        text = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
        return VisionResponse(
            text=text,
            payload=None,
            provider=self.provider,
            model=request.model,
            tokens_in=120,
            tokens_out=40,
            cost_usd=0.002,
        )


# ---------------------------------------------------------------------------
# Recoverability policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "code",
    [
        "unnatural_thai",
        "wrong_classifier",
        "ambiguous_question",
        "solver_ambiguity",
        "answer_contract:answer_type_mismatch",
        "answer_contract:answer_th_needs_canonicalization",
        "difficulty:band_inflated",
        "critic_ambiguity",
    ],
)
def test_recoverable_codes_allow_the_repair(code: str) -> None:
    decision = classify_rejection([code])
    assert decision.recoverable
    assert decision.recoverable_codes == (code,)
    assert decision.blocking_codes == ()
    assert decision.unknown_codes == ()


@pytest.mark.parametrize(
    "code",
    [
        "unsupported_visual_claim",
        "absent_object",
        "wrong_ground_truth",
        "solver_disagreement",
        "entity_reference_disagreement",
        "answer_contract:compound_question",
        "difficulty:missing_operation_steps",
        "skill:insufficient_dependency_depth",
        "critic_rejected",
    ],
)
def test_non_recoverable_codes_block_the_repair(code: str) -> None:
    decision = classify_rejection([code])
    assert not decision.recoverable
    assert decision.blocking_codes == (code,)


def test_aggregate_code_is_ignored_when_the_critic_detail_is_supplied() -> None:
    decision = classify_rejection(["critic_rejected", "unnatural_thai"])
    assert decision.recoverable
    assert decision.codes == ("critic_rejected", "unnatural_thai")
    assert decision.recoverable_codes == ("unnatural_thai",)


def test_aggregate_code_alone_blocks_because_its_reason_is_unknown() -> None:
    decision = classify_rejection(["critic_rejected"])
    assert not decision.recoverable
    assert decision.blocking_codes == ("critic_rejected",)
    assert "detailed rejection codes" in decision.reason


def test_any_blocking_code_wins_over_recoverable_codes() -> None:
    decision = classify_rejection(["unnatural_thai", "solver_disagreement", "band_inflated"])
    assert not decision.recoverable
    assert decision.recoverable_codes == ("unnatural_thai", "band_inflated")
    assert decision.blocking_codes == ("solver_disagreement",)
    assert "repair refused" in decision.reason


def test_unknown_code_fails_closed() -> None:
    decision = classify_rejection(["some_new_pipeline_code"])
    assert not decision.recoverable
    assert decision.unknown_codes == ("some_new_pipeline_code",)
    assert decision.blocking_codes == ()
    assert "(unknown)" in decision.reason


def test_no_codes_means_nothing_to_repair() -> None:
    decision = classify_rejection([])
    assert not decision.recoverable
    assert decision.codes == ()
    assert "nothing to repair" in decision.reason


def test_rejection_codes_are_deduplicated_in_order() -> None:
    decision = classify_rejection(["unnatural_thai", "band_inflated", "unnatural_thai"])
    assert decision.codes == ("unnatural_thai", "band_inflated")


def test_classification_sets_do_not_overlap() -> None:
    assert RECOVERABLE_CODES.isdisjoint(NON_RECOVERABLE_CODES)


# ---------------------------------------------------------------------------
# Repair request
# ---------------------------------------------------------------------------


def test_build_repair_request_names_the_defects_and_frozen_claim() -> None:
    question = make_question()
    request = build_repair_request(
        question,
        [AnswerContractFinding(code="answer_type_mismatch", detail="the question expects boolean")],
        image_path="/tmp/photo.png",
        model="repair-model",
    )
    assert request.model == "repair-model"
    assert request.image_path == "/tmp/photo.png"
    assert request.temperature == 0.0
    assert request.metadata == {"stage": "repair", "task_type": "relative_position"}
    assert "Repair prompt version" in request.system_prompt
    assert "answer_type_mismatch" in request.user_prompt
    assert _ORIGINAL_QUESTION_TH in request.user_prompt
    for frozen in ("visual_evidence", "operation_steps", "grounded_labels", "reference_frame"):
        assert frozen in request.user_prompt


def test_build_repair_request_rejects_a_missing_image() -> None:
    with pytest.raises(ValueError):
        build_repair_request(make_question(), ["unnatural_thai"], image_path=" ", model="m")


def test_build_repair_request_renders_critic_dimension_reasons_as_defects() -> None:
    request = build_repair_request(
        make_question(),
        [
            {"code": "thai_quality", "reason": "the classifier is unnatural"},
            {"passed": False, "score": 2, "reason": "two readings are possible"},
            AnswerContractFinding(code="answer_type_mismatch", detail="expected boolean"),
        ],
        image_path="/tmp/photo.png",
        model="repair-model",
    )
    assert "the classifier is unnatural" in request.user_prompt
    assert "two readings are possible" in request.user_prompt
    assert "expected boolean" in request.user_prompt


def test_repair_prompt_asset_is_loadable_and_versioned() -> None:
    prompt = load_repair_prompt()
    assert "vlm-repair/1.0" in prompt
    assert "Frozen fields" in prompt


# ---------------------------------------------------------------------------
# Response parser
# ---------------------------------------------------------------------------


def test_parser_accepts_a_wording_only_edit_and_keeps_the_claim() -> None:
    question = make_question()
    result = parse_repair_response(
        {
            "question_th": _REPAIRED_QUESTION_TH,
            "reasoning_th": "เรือลำนี้อยู่ทางซ้ายของร้านอาหารในภาพ",
        },
        original=question,
    )
    assert result.accepted
    assert result.changed_fields == ("question_th", "reasoning_th")
    repaired = result.question
    assert repaired is not None
    assert repaired.question_th == _REPAIRED_QUESTION_TH
    assert repaired.answer_symbolic == question.answer_symbolic
    assert repaired.answer_th == question.answer_th
    assert repaired.visual_evidence == question.visual_evidence
    assert repaired.operation_steps == question.operation_steps
    assert repaired.grounded_labels == question.grounded_labels
    assert repaired.reference_frame is question.reference_frame
    assert repaired.task_type is question.task_type


def test_parser_accepts_answer_surface_canonicalization() -> None:
    result = parse_repair_response({"answer_th": "ใช่ครับ"}, original=make_question())
    assert result.accepted
    assert result.changed_fields == ("answer_th",)


def test_parser_rejects_an_answer_surface_that_reads_a_different_truth() -> None:
    result = parse_repair_response({"answer_th": "ไม่ใช่"}, original=make_question())
    assert not result.accepted
    assert result.rejection_codes == (ANSWER_NOT_CANONICAL,)
    assert result.question is None


def test_parser_rejects_a_changed_ground_truth() -> None:
    result = parse_repair_response(
        {"answer_symbolic": {"type": "boolean", "value": False}, "answer_th": "ไม่ใช่"},
        original=make_question(),
    )
    assert not result.accepted
    assert result.rejection_codes == (GROUND_TRUTH_CHANGED,)
    assert "original truth" in result.reason


def test_parser_accepts_a_supported_type_normalization() -> None:
    question = make_question(
        question_th="เรืออยู่สูงกว่าหรือต่ำกว่ารถ",
        answer_th="สูงกว่า",
        answer_symbolic=SymbolicAnswer(type=AnswerType.LABEL, value="above", label_th="สูงกว่า"),
        task_type=TaskType.COMPARISON,
        visual_evidence=["เรือดูสูงกว่ารถในภาพ"],
        spatial_operations=["COMPARE"],
        reasoning_th="เรือดูสูงกว่ารถในภาพ",
        operation_steps=[OperationStep(step=1, primitive=SpatialPrimitive.COMPARE, target="เรือกับรถ")],
        grounded_labels=["เรือ", "รถ"],
    )
    result = parse_repair_response({"answer_symbolic": {"type": "direction", "value": "above"}}, original=question)
    assert result.accepted
    assert result.changed_fields == ("answer_symbolic",)
    repaired = result.question
    assert repaired is not None
    assert repaired.answer_symbolic.type is AnswerType.DIRECTION


def test_parser_rejects_a_type_normalization_that_changes_the_truth() -> None:
    question = make_question(
        question_th="เรืออยู่สูงกว่าหรือต่ำกว่ารถ",
        answer_th="สูงกว่า",
        answer_symbolic=SymbolicAnswer(type=AnswerType.LABEL, value="above", label_th="สูงกว่า"),
        task_type=TaskType.COMPARISON,
        visual_evidence=["เรือดูสูงกว่ารถในภาพ"],
        spatial_operations=["COMPARE"],
        reasoning_th="เรือดูสูงกว่ารถในภาพ",
        operation_steps=[OperationStep(step=1, primitive=SpatialPrimitive.COMPARE, target="เรือกับรถ")],
        grounded_labels=["เรือ", "รถ"],
    )
    result = parse_repair_response({"answer_symbolic": {"type": "direction", "value": "below"}}, original=question)
    assert not result.accepted
    assert result.rejection_codes == (GROUND_TRUTH_CHANGED,)


@pytest.mark.parametrize("payload", _FROZEN_PAYLOADS)
def test_parser_refuses_to_edit_a_frozen_claim_field(payload: dict[str, object]) -> None:
    result = parse_repair_response(payload, original=make_question())
    assert not result.accepted
    assert result.rejection_codes == (FIELD_NOT_EDITABLE,)
    assert "frozen" in result.reason


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question_th": _ORIGINAL_QUESTION_TH},
        {"answer_th": "ใช่", "reasoning_th": "เรืออยู่ทางซ้ายของร้านอาหารในภาพ"},
    ],
)
def test_parser_rejects_a_repair_that_changes_nothing(payload: dict[str, object]) -> None:
    result = parse_repair_response(payload, original=make_question())
    assert not result.accepted
    assert result.rejection_codes == (NO_CHANGE,)


@pytest.mark.parametrize("payload", ["not a json object", [], None])
def test_parser_rejects_a_non_object_payload(payload: object) -> None:
    result = parse_repair_response(payload, original=make_question())
    assert not result.accepted
    assert result.rejection_codes == (INVALID_PAYLOAD,)


@pytest.mark.parametrize(
    "payload",
    [
        {"question_th": "Where is the boat?"},
        {"answer_symbolic": {"type": "set", "value": ["เรือ"]}},
        {"difficulty_band": "impossible"},
    ],
)
def test_parser_rejects_an_invalid_repaired_record(payload: dict[str, object]) -> None:
    result = parse_repair_response(payload, original=make_question())
    assert not result.accepted
    assert result.rejection_codes == (INVALID_QUESTION,)


def test_parser_accepts_the_difficulty_label_the_chain_supports() -> None:
    question = make_question(difficulty_band=DifficultyBand.HARD)
    result = parse_repair_response({"difficulty_band": "easy"}, original=question)
    assert result.accepted
    assert result.changed_fields == ("difficulty_band",)
    repaired = result.question
    assert repaired is not None
    assert repaired.difficulty_band is DifficultyBand.EASY
    assert repaired.operation_steps == question.operation_steps


def test_parser_rejects_an_unsupported_difficulty_label() -> None:
    question = make_question(difficulty_band=DifficultyBand.HARD)
    result = parse_repair_response({"difficulty_band": "medium"}, original=question)
    assert not result.accepted
    assert result.rejection_codes == (DIFFICULTY_LABEL_UNSUPPORTED,)
    assert "easy" in result.reason


# ---------------------------------------------------------------------------
# One bounded attempt and its provenance
# ---------------------------------------------------------------------------


def test_repair_candidate_records_original_and_repaired_versions() -> None:
    client = _ScriptedClient([{"question_th": _REPAIRED_QUESTION_TH}])
    question = make_question()

    record = repair_candidate(
        client,
        image_path="/tmp/photo.png",
        model="repair-model",
        question=question,
        rejection_codes=["unnatural_thai"],
        findings=["unnatural_thai: the classifier is wrong"],
    )

    assert record.status is RepairStatus.APPLIED
    assert record.applied
    assert record.attempt == MAX_REPAIR_ATTEMPTS == 1
    assert record.changed_fields == ("question_th",)
    assert record.revert_reason is None
    assert record.original.question_th == _ORIGINAL_QUESTION_TH
    assert record.question is record.repaired
    assert record.question.question_th == _REPAIRED_QUESTION_TH
    assert record.call is not None and record.call.tokens_in == 120
    assert record.call.prompt_version == REPAIR_PROMPT_VERSION
    assert len(client.requests) == 1
    assert client.requests[0].metadata["stage"] == "repair"


def test_repair_candidate_skips_a_non_recoverable_candidate_without_a_call() -> None:
    client = _ScriptedClient([])
    record = repair_candidate(
        client,
        image_path="/tmp/photo.png",
        model="repair-model",
        question=make_question(),
        rejection_codes=["solver_disagreement", "unsupported_visual_claim"],
    )
    assert record.status is RepairStatus.SKIPPED
    assert not record.applied
    assert record.attempt == 0
    assert record.repaired is None
    assert record.question is record.original
    assert client.requests == []


def test_repair_candidate_reverts_a_truth_change_and_keeps_the_original() -> None:
    client = _ScriptedClient([{"answer_symbolic": {"type": "boolean", "value": False}, "answer_th": "ไม่ใช่"}])
    question = make_question()
    record = repair_candidate(
        client,
        image_path="/tmp/photo.png",
        model="repair-model",
        question=question,
        rejection_codes=["unnatural_thai"],
    )
    assert record.status is RepairStatus.REVERTED
    assert not record.applied
    assert record.attempt == 1
    assert record.repaired is None
    assert record.question is question
    assert record.revert_reason is not None
    assert GROUND_TRUTH_CHANGED in record.revert_reason


def test_repair_candidate_reverts_a_malformed_json_response() -> None:
    client = _ScriptedClient(["not json at all"])
    record = repair_candidate(
        client,
        image_path="/tmp/photo.png",
        model="repair-model",
        question=make_question(),
        rejection_codes=["unnatural_thai"],
    )
    assert record.status is RepairStatus.REVERTED
    assert record.revert_reason is not None
    assert "not a JSON object" in record.revert_reason
    assert record.call is not None


def test_repair_candidate_reverts_a_provider_failure() -> None:
    client = _ScriptedClient([VisionProviderError("provider is down")])
    record = repair_candidate(
        client,
        image_path="/tmp/photo.png",
        model="repair-model",
        question=make_question(),
        rejection_codes=["unnatural_thai"],
    )
    assert record.status is RepairStatus.REVERTED
    assert record.revert_reason is not None
    assert "provider is down" in record.revert_reason
    assert record.call is None


@pytest.mark.parametrize("revert", [False, True])
def test_repair_candidate_refuses_a_second_attempt(revert: bool) -> None:
    first_payload = (
        {"answer_symbolic": {"type": "boolean", "value": False}, "answer_th": "ไม่ใช่"}
        if revert
        else {"question_th": _REPAIRED_QUESTION_TH}
    )
    client = _ScriptedClient([first_payload])
    first = repair_candidate(
        client,
        image_path="/tmp/photo.png",
        model="repair-model",
        question=make_question(),
        rejection_codes=["unnatural_thai"],
    )
    assert first.attempt == 1
    with pytest.raises(RepairBoundError):
        repair_candidate(
            client,
            image_path="/tmp/photo.png",
            model="repair-model",
            question=make_question(),
            rejection_codes=["unnatural_thai"],
            previous=first,
        )
    assert len(client.requests) == 1


def test_repair_record_serializes_both_versions_and_its_revert_reason() -> None:
    client = _ScriptedClient([{"question_th": _REPAIRED_QUESTION_TH}])
    applied = repair_candidate(
        client,
        image_path="/tmp/photo.png",
        model="repair-model",
        question=make_question(),
        rejection_codes=["unnatural_thai"],
    )
    payload = applied.to_dict()
    assert payload["status"] == "applied"
    assert payload["attempt"] == 1
    assert payload["changed_fields"] == ["question_th"]
    assert payload["original"]["question_th"] == _ORIGINAL_QUESTION_TH
    assert payload["repaired"]["question_th"] == _REPAIRED_QUESTION_TH
    assert payload["revert_reason"] is None
    assert json.loads(json.dumps(payload, ensure_ascii=False)) == payload

    client = _ScriptedClient([{"answer_symbolic": {"type": "boolean", "value": False}}])
    reverted = repair_candidate(
        client,
        image_path="/tmp/photo.png",
        model="repair-model",
        question=make_question(),
        rejection_codes=["unnatural_thai"],
    )
    reverted_payload = reverted.to_dict()
    assert reverted_payload["status"] == "reverted"
    assert reverted_payload["repaired"] is None
    assert reverted_payload["revert_reason"]


def test_repair_record_enforces_its_attempt_bound() -> None:
    decision = classify_rejection(["unnatural_thai"])
    with pytest.raises(ValueError):
        RepairRecord(
            original=make_question(),
            decision=decision,
            status=RepairStatus.REVERTED,
            attempt=MAX_REPAIR_ATTEMPTS + 1,
            revert_reason="second attempt",
        )


def test_repair_decision_keeps_its_code_groups_consistent() -> None:
    with pytest.raises(ValueError):
        RepairDecision(
            codes=("unnatural_thai",),
            recoverable=True,
            recoverable_codes=("unnatural_thai",),
            blocking_codes=("solver_disagreement",),
            unknown_codes=(),
            reason="inconsistent",
        )
