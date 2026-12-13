"""Blind solver and independent critic stages: prompts, contracts and answer comparison.

Every provider call is replaced by `FakeVisionClient`, so these tests never touch the
network, a provider key or a sleep. The fake replays one canned `VisionResponse` and
keeps every `VisionRequest` so a test can inspect what the stage sent.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from thai_spatial.schemas import AnswerType, DifficultyBand, Direction, ReferenceFrame, SymbolicAnswer, TaskType
from thai_spatial.vlm.contracts import (
    Agreement,
    CriticDimension,
    CriticVerdict,
    SolverAnswer,
    VisionRequest,
    VisionResponse,
    VlmOutputError,
    VlmQuestion,
)
from thai_spatial.vlm.critic import (
    OVERALL_REJECTION_CODE,
    CriticOutcome,
    build_critic_prompt,
    critic_rejects,
    critique_question,
)
from thai_spatial.vlm.solver import (
    LOW_CONFIDENCE_THRESHOLD,
    SolverOutcome,
    blind_solve,
    build_solve_prompt,
    compare_answers,
    is_ambiguous,
)

_QUESTION_SENTINEL = "QUESTION_SENTINEL_อยู่ทางไหน"
_ANSWER_SENTINEL = "ANSWER_SENTINEL_ใช่"
_REASONING_SENTINEL = "REASONING_SENTINEL_เพราะเรืออยู่ซ้าย"
_EVIDENCE_SENTINEL = "EVIDENCE_SENTINEL_เห็นเรือ"
_OPERATION_SENTINEL = "OPERATION_SENTINEL_relation"
_UNCERTAINTY_SENTINEL = "UNCERTAINTY_SENTINEL_occluded"

_DIMENSION_NAMES = (
    "meaningfulness",
    "thai_quality",
    "ambiguity",
    "cultural_grounding",
    "spatial_difficulty",
)


class FakeVisionClient:
    """Offline `StructuredVisionClient` that replays one canned response and records requests."""

    provider = "fake"

    def __init__(
        self,
        *,
        payload: dict[str, Any] | None = None,
        text: str | None = None,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost_usd: float = 0.0,
        latency_seconds: float = 0.0,
    ) -> None:
        self.payload = payload
        if text is not None:
            self.text = text
        elif payload is not None:
            self.text = json.dumps(payload, ensure_ascii=False)
        else:
            self.text = ""
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.cost_usd = cost_usd
        self.latency_seconds = latency_seconds
        self.requests: list[VisionRequest] = []
        self.responses: list[VisionResponse] = []

    def complete(self, request: VisionRequest) -> VisionResponse:
        self.requests.append(request)
        response = VisionResponse(
            text=self.text,
            payload=self.payload,
            provider=self.provider,
            model=request.model,
            tokens_in=self.tokens_in,
            tokens_out=self.tokens_out,
            cost_usd=self.cost_usd,
            latency_seconds=self.latency_seconds,
        )
        self.responses.append(response)
        return response


def _question(**overrides: Any) -> VlmQuestion:
    values: dict[str, Any] = {
        "question_th": "เรืออยู่ทางซ้ายของบ้านหรือไม่",
        "answer_th": "ใช่",
        "answer_symbolic": SymbolicAnswer(type=AnswerType.BOOLEAN, value=True),
        "task_type": TaskType.RELATIVE_POSITION,
        "difficulty_band": DifficultyBand.EASY,
        "reference_frame": ReferenceFrame.IMAGE,
        "visual_evidence": ["เห็นเรืออยู่ทางซ้ายของบ้าน"],
        "spatial_operations": ["relative_position"],
        "reasoning_th": "เรืออยู่ทางซ้ายของบ้านเมื่อมองจากภาพ",
    }
    values.update(overrides)
    return VlmQuestion(**values)


def _solver(
    answer_type: AnswerType,
    value: bool | int | str | list[str] | None,
    *,
    answer_th: str = "ใช่",
    confidence: float = 0.91,
    label_th: str | None = None,
    ambiguity_flags: list[str] | None = None,
) -> SolverAnswer:
    return SolverAnswer(
        answer_th=answer_th,
        answer_symbolic=SymbolicAnswer(type=answer_type, value=value, label_th=label_th),
        confidence=confidence,
        reasoning_th="เรืออยู่ทางซ้ายของบ้านเมื่อมองจากภาพ",
        ambiguity_flags=list(ambiguity_flags or []),
    )


def _solve_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "answer_th": "ใช่",
        "answer_symbolic": {"type": "boolean", "value": True},
        "confidence": 0.93,
        "reasoning_th": "เรืออยู่ทางซ้ายของบ้านเมื่อมองจากภาพ",
        "ambiguity_flags": [],
    }
    payload.update(overrides)
    return payload


def _dimension(*, passed: bool = True, score: int = 4, reason: str = "looks correct") -> CriticDimension:
    return CriticDimension(passed=passed, score=score, reason=reason)


def _verdict(**overrides: Any) -> CriticVerdict:
    values: dict[str, Any] = {name: _dimension() for name in _DIMENSION_NAMES}
    values["overall_pass"] = True
    values["rejection_codes"] = []
    values.update(overrides)
    return CriticVerdict(**values)


def _critic_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        name: {"passed": True, "score": 4, "reason": f"{name} is acceptable"} for name in _DIMENSION_NAMES
    }
    payload["overall_pass"] = True
    payload["rejection_codes"] = []
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Solver prompts and blind solving
# ---------------------------------------------------------------------------


def test_build_solve_prompt_carries_question_and_answer_ontology() -> None:
    system, user = build_solve_prompt(
        "เรืออยู่ทางไหนเมื่อเทียบกับบ้าน",
        "relative_position",
        '{"type": "direction", "value": "<one of: left>"}',
    )
    assert "blind solver" in system
    for contract_key in ('"answer_th"', '"answer_symbolic"', '"confidence"', '"reasoning_th"', '"ambiguity_flags"'):
        assert contract_key in system
    for answer_type in ("boolean", "count", "label", "direction", "ordered"):
        assert answer_type in system
    for direction in Direction:
        assert direction.value in system
    assert "เรืออยู่ทางไหนเมื่อเทียบกับบ้าน" in user
    assert "relative_position" in user
    assert '{"type": "direction", "value": "<one of: left>"}' in user


def test_solve_prompt_excludes_generator_answer_reasoning_and_evidence() -> None:
    question = _question(
        question_th=_QUESTION_SENTINEL,
        answer_th=_ANSWER_SENTINEL,
        visual_evidence=[_EVIDENCE_SENTINEL],
        spatial_operations=[_OPERATION_SENTINEL],
        reasoning_th=_REASONING_SENTINEL,
        uncertainty_flags=[_UNCERTAINTY_SENTINEL],
    )
    client = FakeVisionClient(payload=_solve_payload())

    blind_solve(client, image_path="/tmp/fake.jpg", question=question, model="fake-model")

    assert len(client.requests) == 1
    request = client.requests[0]
    sent = request.system_prompt + "\n" + request.user_prompt
    assert _QUESTION_SENTINEL in sent
    for forbidden in (
        _ANSWER_SENTINEL,
        _REASONING_SENTINEL,
        _EVIDENCE_SENTINEL,
        _OPERATION_SENTINEL,
        _UNCERTAINTY_SENTINEL,
    ):
        assert forbidden not in sent
    assert request.metadata["stage"] == "solver"
    assert request.metadata["task_type"] == "relative_position"
    assert request.image_path == "/tmp/fake.jpg"
    assert request.model == "fake-model"
    assert request.temperature == 0.0
    assert request.max_tokens == 600


def test_blind_solve_returns_answer_and_provider_accounting() -> None:
    client = FakeVisionClient(
        payload=_solve_payload(confidence=0.82, ambiguity_flags=["roof_partly_hidden"]),
        tokens_in=321,
        tokens_out=45,
        cost_usd=0.00042,
        latency_seconds=1.25,
    )
    question = _question()

    outcome = blind_solve(
        client,
        image_path="/tmp/fake.jpg",
        question=question,
        model="fake-model",
        max_tokens=512,
        temperature=0.1,
    )

    assert isinstance(outcome, SolverOutcome)
    assert isinstance(outcome.answer, SolverAnswer)
    assert outcome.answer.answer_th == "ใช่"
    assert outcome.answer.answer_symbolic.type is AnswerType.BOOLEAN
    assert outcome.answer.answer_symbolic.value is True
    assert outcome.answer.confidence == pytest.approx(0.82)
    assert outcome.answer.ambiguity_flags == ["roof_partly_hidden"]
    assert outcome.response is client.responses[0]
    assert (outcome.response.tokens_in, outcome.response.tokens_out) == (321, 45)
    assert outcome.response.cost_usd == pytest.approx(0.00042)
    assert outcome.response.latency_seconds == pytest.approx(1.25)
    assert client.requests[0].max_tokens == 512
    assert client.requests[0].temperature == 0.1


def test_blind_solve_parses_response_text_when_payload_is_absent() -> None:
    client = FakeVisionClient(payload=None, text=json.dumps(_solve_payload(), ensure_ascii=False))

    outcome = blind_solve(client, image_path="/tmp/fake.jpg", question=_question(), model="fake-model")

    assert isinstance(outcome, SolverOutcome)
    assert outcome.answer.answer_symbolic.value is True
    assert outcome.response.payload is None


def test_blind_solve_propagates_contract_errors() -> None:
    missing_reasoning = _solve_payload()
    del missing_reasoning["reasoning_th"]
    with pytest.raises(VlmOutputError, match="reasoning_th"):
        blind_solve(
            FakeVisionClient(payload=missing_reasoning),
            image_path="/tmp/fake.jpg",
            question=_question(),
            model="fake-model",
        )

    with pytest.raises(VlmOutputError, match="confidence"):
        blind_solve(
            FakeVisionClient(payload=_solve_payload(confidence=1.5)),
            image_path="/tmp/fake.jpg",
            question=_question(),
            model="fake-model",
        )

    with pytest.raises(VlmOutputError, match="not valid JSON"):
        blind_solve(
            FakeVisionClient(payload=None, text="not json at all"),
            image_path="/tmp/fake.jpg",
            question=_question(),
            model="fake-model",
        )


def test_blind_solve_refuses_answer_type_outside_solver_ontology() -> None:
    question = _question(
        answer_symbolic=SymbolicAnswer(type=AnswerType.SET, value=["เรือ", "บ้าน"]),
    )
    client = FakeVisionClient(payload=_solve_payload())

    with pytest.raises(VlmOutputError, match="supports answer types"):
        blind_solve(client, image_path="/tmp/fake.jpg", question=question, model="fake-model")
    assert client.requests == []


# ---------------------------------------------------------------------------
# Answer comparison truth table
# ---------------------------------------------------------------------------


def test_compare_boolean_answers() -> None:
    expected = _question(answer_symbolic=SymbolicAnswer(type=AnswerType.BOOLEAN, value=True))

    agreement, reason = compare_answers(expected, _solver(AnswerType.BOOLEAN, True))
    assert agreement is Agreement.AGREE
    assert "boolean=True" in reason
    assert "confidence" not in reason

    agreement, reason = compare_answers(expected, _solver(AnswerType.BOOLEAN, False))
    assert agreement is Agreement.DISAGREE
    assert "boolean=True" in reason and "boolean=False" in reason


def test_compare_count_is_exact() -> None:
    expected = _question(answer_symbolic=SymbolicAnswer(type=AnswerType.COUNT, value=3))

    assert compare_answers(expected, _solver(AnswerType.COUNT, 3, answer_th="สาม"))[0] is Agreement.AGREE
    agreement, reason = compare_answers(expected, _solver(AnswerType.COUNT, 4, answer_th="สี่"))
    assert agreement is Agreement.DISAGREE
    assert "count=3" in reason and "count=4" in reason


def test_compare_label_ignores_case_and_spacing() -> None:
    expected = _question(
        answer_symbolic=SymbolicAnswer(type=AnswerType.LABEL, value="weirn", label_th="เถียงนา"),
    )

    agreement, _ = compare_answers(expected, _solver(AnswerType.LABEL, " Weirn ", label_th="เถียงนา"))
    assert agreement is Agreement.AGREE

    agreement, _ = compare_answers(expected, _solver(AnswerType.LABEL, "boat", label_th="เรือ"))
    assert agreement is Agreement.DISAGREE


def test_compare_direction_ignores_case() -> None:
    expected = _question(
        answer_symbolic=SymbolicAnswer(type=AnswerType.DIRECTION, value=Direction.LEFT),
    )

    assert compare_answers(expected, _solver(AnswerType.DIRECTION, "LEFT", answer_th="ทางซ้าย"))[0] is Agreement.AGREE
    assert compare_answers(expected, _solver(AnswerType.DIRECTION, "right", answer_th="ทางขวา"))[0] is (
        Agreement.DISAGREE
    )


def test_compare_ordered_uses_elementwise_surface_mapping() -> None:
    expected = _question(
        answer_symbolic=SymbolicAnswer(type=AnswerType.ORDERED, value=["o1", "o2", "o3"]),
    )
    surfaces = {"o1": ["เรือ"], "o2": ["บ้าน"], "o3": ["ต้นไม้"]}
    in_order = _solver(AnswerType.ORDERED, ["เรือ", "บ้าน", "ต้นไม้"], answer_th="เรือ บ้าน ต้นไม้")
    reversed_order = _solver(AnswerType.ORDERED, ["ต้นไม้", "บ้าน", "เรือ"], answer_th="ต้นไม้ บ้าน เรือ")

    agreement, _ = compare_answers(expected, in_order, symbolic_surfaces=surfaces)
    assert agreement is Agreement.AGREE
    agreement, reason = compare_answers(expected, reversed_order, symbolic_surfaces=surfaces)
    assert agreement is Agreement.DISAGREE
    assert "ordered=" in reason

    canonical = _solver(AnswerType.ORDERED, ["o1", "o2", "o3"], answer_th="เรือ บ้าน ต้นไม้")
    assert compare_answers(expected, canonical)[0] is Agreement.AGREE


def test_compare_different_symbolic_types_can_agree_through_thai_surface() -> None:
    boolean = _question(answer_symbolic=SymbolicAnswer(type=AnswerType.BOOLEAN, value=True))
    agreement, reason = compare_answers(boolean, _solver(AnswerType.LABEL, "ใช่", answer_th="ใช่", label_th="ใช่"))
    assert agreement is Agreement.AGREE
    assert "normalizes to the expected answer" in reason

    direction = _question(answer_symbolic=SymbolicAnswer(type=AnswerType.DIRECTION, value=Direction.LEFT))
    assert (
        compare_answers(direction, _solver(AnswerType.LABEL, "ซ้าย", answer_th="ซ้าย", label_th="ซ้าย"))[0]
        is Agreement.AGREE
    )

    count = _question(answer_symbolic=SymbolicAnswer(type=AnswerType.COUNT, value=2))
    assert (
        compare_answers(count, _solver(AnswerType.LABEL, "สอง", answer_th="สอง", label_th="สอง"))[0] is Agreement.AGREE
    )

    disagree = compare_answers(boolean, _solver(AnswerType.LABEL, "ไม่ใช่", answer_th="ไม่ใช่", label_th="ไม่ใช่"))
    assert disagree[0] is Agreement.DISAGREE


def test_compare_same_type_disagreement_never_falls_back_to_the_thai_surface() -> None:
    expected = _question(answer_symbolic=SymbolicAnswer(type=AnswerType.COUNT, value=2))
    agreement, _ = compare_answers(expected, _solver(AnswerType.COUNT, 3, answer_th="สอง"))
    assert agreement is Agreement.DISAGREE


def test_compare_reflects_confidence_and_ambiguity_without_changing_agreement() -> None:
    expected = _question(answer_symbolic=SymbolicAnswer(type=AnswerType.BOOLEAN, value=True))
    doubtful = _solver(
        AnswerType.BOOLEAN, True, answer_th="ใช่", confidence=0.2, ambiguity_flags=["object_partly_occluded"]
    )
    assert is_ambiguous(doubtful) is True

    agreement, reason = compare_answers(expected, doubtful)
    assert agreement is Agreement.AGREE
    assert "below" in reason
    assert "0.20" in reason
    assert "object_partly_occluded" in reason

    clean = _solver(AnswerType.BOOLEAN, True)
    assert is_ambiguous(clean) is False
    agreement, reason = compare_answers(expected, clean)
    assert agreement is Agreement.AGREE
    assert "ambiguity" not in reason

    disagreement, reason = compare_answers(expected, _solver(AnswerType.BOOLEAN, False, confidence=0.3))
    assert disagreement is Agreement.DISAGREE
    assert "below" in reason


def test_compare_returns_unverified_when_comparison_is_impossible() -> None:
    unknown_expected = _question(answer_symbolic=SymbolicAnswer(type="mystery", value="x"))  # type: ignore[arg-type]
    agreement, reason = compare_answers(unknown_expected, _solver(AnswerType.BOOLEAN, True))
    assert agreement is Agreement.UNVERIFIED
    assert "not in the answer ontology" in reason

    unknown_solver = SolverAnswer(
        answer_th="ไม่แน่ใจ",
        answer_symbolic=SymbolicAnswer(type="mystery", value="x"),  # type: ignore[arg-type]
        confidence=0.5,
        reasoning_th="ภาพไม่ชัด",
    )
    agreement, reason = compare_answers(
        _question(answer_symbolic=SymbolicAnswer(type=AnswerType.BOOLEAN, value=True)),
        unknown_solver,
    )
    assert agreement is Agreement.UNVERIFIED
    assert "does not normalize" in reason


def test_is_ambiguous_uses_the_documented_confidence_floor() -> None:
    assert is_ambiguous(_solver(AnswerType.BOOLEAN, True, confidence=0.49)) is True
    assert is_ambiguous(_solver(AnswerType.BOOLEAN, True, confidence=LOW_CONFIDENCE_THRESHOLD)) is False
    assert is_ambiguous(_solver(AnswerType.BOOLEAN, True, confidence=0.9, ambiguity_flags=["blur"])) is True


# ---------------------------------------------------------------------------
# Critic prompt, verdict parsing and rejection reasons
# ---------------------------------------------------------------------------


def test_build_critic_prompt_names_every_axis_and_the_rubric() -> None:
    question = _question()
    system, user = build_critic_prompt(question)

    for axis in _DIMENSION_NAMES:
        assert axis in system
    for contract_key in ('"overall_pass"', '"rejection_codes"', '"passed"', '"score"', '"reason"'):
        assert contract_key in system
    for rubric_phrase in (
        "operation chain",
        "classifier",
        "exactly one answer",
        "culturally plausible",
        "declared difficulty must match",
        "camera-perspective disclaimers",
        "answer leakage",
    ):
        assert rubric_phrase in system
    assert question.question_th in user
    assert question.answer_th in user
    assert '"reference_frame": "image"' in user
    assert '"task_type": "relative_position"' in user
    assert '"operation_steps"' in user


def test_critic_prompt_covers_every_contract_dimension() -> None:
    system, _ = build_critic_prompt(_question())
    for dimension_name in _verdict().dimensions():
        assert dimension_name in system


def test_critique_question_returns_verdict_and_provider_accounting() -> None:
    client = FakeVisionClient(
        payload=_critic_payload(overall_pass=False, rejection_codes=["not_spatial"]),
        tokens_in=400,
        tokens_out=90,
        cost_usd=0.0008,
        latency_seconds=2.5,
    )

    outcome = critique_question(client, image_path="/tmp/fake.jpg", question=_question(), model="fake-model")

    assert isinstance(outcome, CriticOutcome)
    assert isinstance(outcome.verdict, CriticVerdict)
    assert outcome.verdict.overall_pass is False
    assert outcome.verdict.rejection_codes == ["not_spatial"]
    assert outcome.verdict.meaningfulness.score == 4
    assert outcome.response is client.responses[0]
    assert (outcome.response.tokens_in, outcome.response.tokens_out) == (400, 90)
    assert outcome.response.cost_usd == pytest.approx(0.0008)
    assert outcome.response.latency_seconds == pytest.approx(2.5)
    request = client.requests[0]
    assert request.metadata["stage"] == "critic"
    assert request.image_path == "/tmp/fake.jpg"
    assert request.temperature == 0.0
    assert request.max_tokens == 700


def test_critique_question_propagates_invalid_payloads() -> None:
    missing_axis = _critic_payload()
    del missing_axis["cultural_grounding"]
    with pytest.raises(VlmOutputError, match="cultural_grounding"):
        critique_question(
            FakeVisionClient(payload=missing_axis),
            image_path="/tmp/fake.jpg",
            question=_question(),
            model="fake-model",
        )

    out_of_range = _critic_payload()
    out_of_range["ambiguity"] = {"passed": True, "score": 9, "reason": "too high"}
    with pytest.raises(VlmOutputError, match="score"):
        critique_question(
            FakeVisionClient(payload=out_of_range),
            image_path="/tmp/fake.jpg",
            question=_question(),
            model="fake-model",
        )


def test_critic_rejects_lists_failed_axes_then_codes() -> None:
    verdict = _verdict(
        overall_pass=False,
        meaningfulness=_dimension(passed=False, score=1, reason="only object recognition"),
        ambiguity=_dimension(passed=False, score=2, reason="two readings"),
        rejection_codes=["meaningless_question", "meaningfulness"],
    )

    reasons = critic_rejects(verdict)

    assert reasons == ["meaningfulness", "ambiguity", "meaningless_question"]


def test_critic_rejects_returns_nothing_when_overall_pass() -> None:
    assert critic_rejects(_verdict()) == []
    inconsistent = _verdict(meaningfulness=_dimension(passed=False, score=2))
    assert critic_rejects(inconsistent) == []


def test_critic_rejects_falls_back_to_overall_code_for_an_undetailed_rejection() -> None:
    verdict = _verdict(overall_pass=False)

    assert critic_rejects(verdict) == [OVERALL_REJECTION_CODE]
