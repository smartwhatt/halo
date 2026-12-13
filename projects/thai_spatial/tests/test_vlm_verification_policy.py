"""Role-separated verification policy: model bindings, escalation, consensus and ambiguity.

Every solver, critic and generator backend is an offline fake here: the policy takes
injected callables, so these tests never touch the network, a provider key or a retry
sleep. The fake records each `BlindSolveRequest` so a test can prove the generator's
answer never reaches the blind solver.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from thai_spatial.schemas import AnswerType, DifficultyBand, ReferenceFrame, SymbolicAnswer, TaskType
from thai_spatial.vlm.contracts import (
    Agreement,
    CriticDimension,
    CriticVerdict,
    SolverAnswer,
    VisionProviderError,
    VlmOutputError,
    VlmQuestion,
)
from thai_spatial.vlm.verification_policy import (
    BLIND_SOLVER_PAYLOAD_FIELDS,
    CRITIC_AMBIGUITY,
    CRITIC_MISSING,
    CRITIC_REJECTED,
    ESCALATION_ALWAYS,
    ESCALATION_HARD_QUESTION,
    ESCALATION_SOLVER_DISAGREEMENT,
    SECONDARY_SOLVER_AMBIGUITY,
    SECONDARY_SOLVER_DISAGREEMENT,
    SECONDARY_SOLVER_FAILED,
    SECONDARY_SOLVER_LOW_CONFIDENCE,
    SOLVER_AMBIGUITY,
    SOLVER_DISAGREEMENT,
    SOLVER_FAILED,
    SOLVER_LOW_CONFIDENCE,
    SOLVER_UNVERIFIED,
    BlindSolveRequest,
    CandidateVerification,
    ModelBackend,
    SecondaryTrigger,
    SolverReport,
    SolverRole,
    VerificationPolicy,
    VerificationPolicyError,
    validate_blind_solver_payload,
    verify_candidate,
)

_GENERATOR = ModelBackend(provider="baseten", model="zai-org/GLM-5.3-Flash")
_PRIMARY = ModelBackend(provider="openrouter", model="zai-org/GLM-5.3-Flash")
_SECONDARY = ModelBackend(provider="openrouter", model="qwen/qwen4-35b-a3b")
_CRITIC = ModelBackend(provider="nebius", model="Qwen/Qwen3.5-VL-32B")

_QUESTION_SENTINEL = "QUESTION_SENTINEL_เรืออยู่ทางไหน"
_ANSWER_SENTINEL = "ANSWER_SENTINEL_ใช่"
_REASONING_SENTINEL = "REASONING_SENTINEL_เพราะเรืออยู่ซ้าย"
_EVIDENCE_SENTINEL = "EVIDENCE_SENTINEL_เห็นเรือ"
_UNCERTAINTY_SENTINEL = "UNCERTAINTY_SENTINEL_occluded"

_DIMENSION_NAMES = (
    "meaningfulness",
    "thai_quality",
    "ambiguity",
    "cultural_grounding",
    "spatial_difficulty",
)
_USE_DEFAULT_CRITIC = object()


class FakeBlindSolver:
    """Injected blind-solver callable replaying one report per backend model."""

    def __init__(self, reports: dict[str, SolverReport | Exception]) -> None:
        self.reports = reports
        self.requests: list[BlindSolveRequest] = []

    def __call__(self, request: BlindSolveRequest) -> SolverReport:
        self.requests.append(request)
        report = self.reports[request.model]
        if isinstance(report, Exception):
            raise report
        return report


def _policy(**overrides: Any) -> VerificationPolicy:
    values: dict[str, Any] = {
        "generation_model": _GENERATOR,
        "primary_solver": _PRIMARY,
        "critic_model": _CRITIC,
        "secondary_solver": _SECONDARY,
    }
    values.update(overrides)
    return VerificationPolicy(**values)


def _question(*, band: DifficultyBand = DifficultyBand.EASY, **overrides: Any) -> VlmQuestion:
    values: dict[str, Any] = {
        "question_th": "เรืออยู่ทางซ้ายของบ้านหรือไม่",
        "answer_th": "ใช่",
        "answer_symbolic": SymbolicAnswer(type=AnswerType.BOOLEAN, value=True),
        "task_type": TaskType.RELATIVE_POSITION,
        "difficulty_band": band,
        "reference_frame": ReferenceFrame.IMAGE,
        "visual_evidence": ["เห็นเรืออยู่ทางซ้ายของบ้าน"],
        "spatial_operations": ["RELATE"],
        "reasoning_th": "เรืออยู่ทางซ้ายของบ้านเมื่อมองจากภาพ",
    }
    values.update(overrides)
    return VlmQuestion(**values)


def _answer(
    *,
    value: bool | int | str | list[str] | None = True,
    confidence: float = 0.9,
    flags: list[str] | None = None,
    answer_th: str = "ใช่",
) -> SolverAnswer:
    return SolverAnswer(
        answer_th=answer_th,
        answer_symbolic=SymbolicAnswer(type=AnswerType.BOOLEAN, value=value),
        confidence=confidence,
        reasoning_th="เรืออยู่ทางซ้ายของบ้านเมื่อมองจากภาพ",
        ambiguity_flags=list(flags or []),
    )


def _report(
    answer: SolverAnswer | None = None,
    *,
    tokens_in: int = 0,
    tokens_out: int = 0,
    cost_usd: float = 0.0,
) -> SolverReport:
    return SolverReport(
        answer=answer or _answer(),
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=cost_usd,
    )


def _dimension(*, passed: bool = True, score: int = 4, reason: str = "looks correct") -> CriticDimension:
    return CriticDimension(passed=passed, score=score, reason=reason)


def _critic(**overrides: Any) -> CriticVerdict:
    values: dict[str, Any] = {name: _dimension() for name in _DIMENSION_NAMES}
    values["overall_pass"] = True
    values["rejection_codes"] = []
    values.update(overrides)
    return CriticVerdict(**values)


def _run(
    policy: VerificationPolicy,
    solve: FakeBlindSolver,
    *,
    question: VlmQuestion | None = None,
    critic: Any = _USE_DEFAULT_CRITIC,
    image_path: str = "/tmp/fake.jpg",
) -> CandidateVerification:
    resolved_critic = _critic() if critic is _USE_DEFAULT_CRITIC else critic
    return verify_candidate(
        policy,
        image_path=image_path,
        question=question or _question(),
        critic=resolved_critic,
        solve=solve,
    )


# ---------------------------------------------------------------------------
# Model bindings and role separation
# ---------------------------------------------------------------------------


def test_roles_bind_to_independent_backends() -> None:
    policy = _policy()
    solver = FakeBlindSolver(
        {
            _PRIMARY.model: _report(tokens_in=100, tokens_out=20, cost_usd=0.001),
            _SECONDARY.model: _report(tokens_in=200, tokens_out=40, cost_usd=0.002),
        }
    )

    decision = _run(policy, solver, question=_question(band=DifficultyBand.HARD))

    assert decision.accepted is True
    assert [run.role for run in decision.runs] == [SolverRole.PRIMARY, SolverRole.SECONDARY]
    assert [run.provider for run in decision.runs] == [_PRIMARY.provider, _SECONDARY.provider]
    assert [run.model for run in decision.runs] == [_PRIMARY.model, _SECONDARY.model]
    assert (policy.generation_model, policy.primary_solver, policy.critic_model) == (
        _GENERATOR,
        _PRIMARY,
        _CRITIC,
    )


def test_policy_refuses_a_duplicate_secondary_solver_backend() -> None:
    with pytest.raises(VerificationPolicyError, match="secondary_solver duplicates primary_solver"):
        _policy(secondary_solver=_PRIMARY)


def test_strict_role_separation_refuses_a_shared_generation_and_solver_backend() -> None:
    with pytest.raises(VerificationPolicyError, match="strict role separation"):
        _policy(primary_solver=_GENERATOR, strict_role_separation=True)

    separated = _policy(strict_role_separation=True)
    assert separated.strict_role_separation is True


def test_policy_validates_the_confidence_threshold_and_escalation_bands() -> None:
    with pytest.raises(VerificationPolicyError, match="low_confidence_threshold"):
        _policy(low_confidence_threshold=1.5)

    with pytest.raises(VerificationPolicyError, match="escalation_bands is empty"):
        _policy(escalation_bands=frozenset())


def test_policy_refuses_enum_fields_that_are_not_the_enum() -> None:
    with pytest.raises(VerificationPolicyError, match="DifficultyBand"):
        _policy(escalation_bands=frozenset({"hard"}))
    with pytest.raises(VerificationPolicyError, match="SecondaryTrigger"):
        _policy(secondary_trigger="hard_or_disagreement")


def test_policy_serializes_its_role_bindings() -> None:
    payload = _policy().to_dict()

    assert payload["secondary_trigger"] == "hard_or_disagreement"
    assert payload["secondary_solver"] == {"provider": _SECONDARY.provider, "model": _SECONDARY.model}
    assert payload["escalation_bands"] == ["hard"]
    assert payload["primary_solver"] == {"provider": _PRIMARY.provider, "model": _PRIMARY.model}


# ---------------------------------------------------------------------------
# Blind solver requests never carry the generator's answer or reasoning
# ---------------------------------------------------------------------------


def test_blind_solver_request_carries_only_the_image_and_question() -> None:
    question = _question(
        band=DifficultyBand.HARD,
        question_th=_QUESTION_SENTINEL,
        answer_th=_ANSWER_SENTINEL,
        reasoning_th=_REASONING_SENTINEL,
        visual_evidence=[_EVIDENCE_SENTINEL],
        uncertainty_flags=[_UNCERTAINTY_SENTINEL],
    )
    solver = FakeBlindSolver({_PRIMARY.model: _report(), _SECONDARY.model: _report()})

    _run(_policy(), solver, question=question, critic=_critic())

    assert len(solver.requests) == 2
    for request in solver.requests:
        payload = request.to_payload()
        assert set(payload) == BLIND_SOLVER_PAYLOAD_FIELDS
        assert payload["question_th"] == _QUESTION_SENTINEL
        serialized = json.dumps(payload, ensure_ascii=False)
        for forbidden in (_ANSWER_SENTINEL, _REASONING_SENTINEL, _EVIDENCE_SENTINEL, _UNCERTAINTY_SENTINEL):
            assert forbidden not in serialized
    assert {field.name for field in dataclasses.fields(BlindSolveRequest)} == {
        "provider",
        "model",
        "image_path",
        "question_th",
        "task_type",
        "answer_type",
    }


def test_blind_payload_validation_rejects_generator_evidence_and_empty_fields() -> None:
    payload = {
        "image_path": "/tmp/fake.jpg",
        "question_th": "เรืออยู่ทางซ้ายของบ้านหรือไม่",
        "task_type": "relative_position",
        "answer_type": "boolean",
    }
    validate_blind_solver_payload(payload)

    for extra in ("answer_th", "reasoning_th", "visual_evidence", "operation_steps", "uncertainty_flags"):
        with pytest.raises(VerificationPolicyError, match="generator-side"):
            validate_blind_solver_payload({**payload, extra: "leaked"})
    with pytest.raises(VerificationPolicyError, match="non-empty string"):
        validate_blind_solver_payload({**payload, "question_th": "   "})
    with pytest.raises(VerificationPolicyError, match="non-empty string"):
        validate_blind_solver_payload({**payload, "answer_type": 3})


# ---------------------------------------------------------------------------
# Acceptance, accounting and escalation
# ---------------------------------------------------------------------------


def test_accepts_when_the_primary_solver_agrees_and_the_critic_passes() -> None:
    solver = FakeBlindSolver({_PRIMARY.model: _report(tokens_in=120, tokens_out=30, cost_usd=0.0012)})

    decision = _run(_policy(secondary_solver=None), solver)

    assert decision.accepted is True
    assert decision.rejection_codes == ()
    assert decision.agreement is Agreement.AGREE
    assert decision.calls == 1
    assert (decision.tokens_in, decision.tokens_out) == (120, 30)
    assert decision.cost_usd == pytest.approx(0.0012)
    assert decision.escalation_reason is None
    assert decision.primary_run is not None and decision.primary_run.model == _PRIMARY.model
    assert decision.secondary_run is None


def test_secondary_runs_for_a_hard_question_and_sums_cost() -> None:
    solver = FakeBlindSolver(
        {
            _PRIMARY.model: _report(tokens_in=100, tokens_out=20, cost_usd=0.001),
            _SECONDARY.model: _report(tokens_in=200, tokens_out=40, cost_usd=0.002),
        }
    )

    decision = _run(_policy(), solver, question=_question(band=DifficultyBand.HARD))

    assert decision.calls == 2
    assert decision.escalation_reason == ESCALATION_HARD_QUESTION
    assert decision.cost_usd == pytest.approx(0.003)
    assert (decision.tokens_in, decision.tokens_out) == (300, 60)
    assert decision.accepted is True


def test_secondary_runs_on_a_primary_disagreement() -> None:
    solver = FakeBlindSolver(
        {
            _PRIMARY.model: _report(_answer(value=False)),
            _SECONDARY.model: _report(_answer(value=False)),
        }
    )

    decision = _run(_policy(), solver)

    assert decision.calls == 2
    assert decision.escalation_reason == ESCALATION_SOLVER_DISAGREEMENT
    assert decision.accepted is False
    assert decision.rejection_codes == (SOLVER_DISAGREEMENT, SECONDARY_SOLVER_DISAGREEMENT)


def test_secondary_disagreement_rejects_the_candidate_as_ambiguous() -> None:
    solver = FakeBlindSolver(
        {
            _PRIMARY.model: _report(_answer(value=True)),
            _SECONDARY.model: _report(_answer(value=False)),
        }
    )

    decision = _run(_policy(), solver, question=_question(band=DifficultyBand.HARD))

    assert decision.accepted is False
    assert decision.rejection_codes == (SECONDARY_SOLVER_DISAGREEMENT,)
    assert decision.ambiguity_evidence == (SECONDARY_SOLVER_DISAGREEMENT,)
    assert decision.agreement is Agreement.DISAGREE


def test_secondary_agreement_is_configurable_off() -> None:
    solver = FakeBlindSolver(
        {
            _PRIMARY.model: _report(_answer(value=True)),
            _SECONDARY.model: _report(_answer(value=False)),
        }
    )

    decision = _run(_policy(require_secondary_agreement=False), solver, question=_question(band=DifficultyBand.HARD))

    assert decision.accepted is True
    assert decision.rejection_codes == ()
    assert decision.escalation_reason == ESCALATION_HARD_QUESTION


def test_trigger_disagreement_skips_the_secondary_on_a_hard_agreement() -> None:
    solver = FakeBlindSolver({_PRIMARY.model: _report()})

    decision = _run(
        _policy(secondary_trigger=SecondaryTrigger.DISAGREEMENT),
        solver,
        question=_question(band=DifficultyBand.HARD),
    )

    assert decision.calls == 1
    assert decision.escalation_reason is None
    assert decision.accepted is True


def test_trigger_hard_skips_the_secondary_on_an_easy_disagreement() -> None:
    solver = FakeBlindSolver({_PRIMARY.model: _report(_answer(value=False))})

    decision = _run(_policy(secondary_trigger=SecondaryTrigger.HARD), solver)

    assert decision.calls == 1
    assert decision.escalation_reason is None
    assert decision.rejection_codes == (SOLVER_DISAGREEMENT,)


def test_trigger_always_runs_the_secondary_on_an_easy_agreement() -> None:
    solver = FakeBlindSolver({_PRIMARY.model: _report(), _SECONDARY.model: _report()})

    decision = _run(_policy(secondary_trigger=SecondaryTrigger.ALWAYS), solver)

    assert decision.calls == 2
    assert decision.escalation_reason == ESCALATION_ALWAYS


def test_trigger_never_skips_the_secondary() -> None:
    solver = FakeBlindSolver({_PRIMARY.model: _report()})

    decision = _run(_policy(secondary_trigger=SecondaryTrigger.NEVER), solver)

    assert decision.calls == 1
    assert decision.escalation_reason is None


def test_escalation_bands_are_configurable() -> None:
    policy = _policy(
        secondary_trigger=SecondaryTrigger.HARD,
        escalation_bands=frozenset({DifficultyBand.MEDIUM}),
    )
    medium_solver = FakeBlindSolver({_PRIMARY.model: _report(), _SECONDARY.model: _report()})
    easy_solver = FakeBlindSolver({_PRIMARY.model: _report()})

    medium = _run(policy, medium_solver, question=_question(band=DifficultyBand.MEDIUM))
    easy = _run(policy, easy_solver, question=_question(band=DifficultyBand.EASY))

    assert medium.calls == 2
    assert medium.escalation_reason == ESCALATION_HARD_QUESTION
    assert easy.calls == 1


# ---------------------------------------------------------------------------
# Ambiguity rejects a candidate even when the answers agree
# ---------------------------------------------------------------------------


def test_critic_ambiguity_rejects_despite_solver_agreement() -> None:
    solver = FakeBlindSolver({_PRIMARY.model: _report(_answer())})
    lenient_critic = _critic(
        ambiguity=_dimension(passed=False, score=2, reason="two visible readings fit the question")
    )

    decision = _run(_policy(secondary_solver=None), solver, critic=lenient_critic)

    assert decision.accepted is False
    assert decision.rejection_codes == (CRITIC_AMBIGUITY,)
    assert decision.ambiguity_evidence == (CRITIC_AMBIGUITY,)
    assert decision.agreement is Agreement.AGREE
    assert decision.primary_run is not None
    assert decision.primary_run.agreement is Agreement.AGREE


def test_solver_ambiguity_flags_reject_despite_solver_agreement() -> None:
    solver = FakeBlindSolver({_PRIMARY.model: _report(_answer(flags=["two_boats_could_match"]))})

    decision = _run(_policy(secondary_solver=None), solver)

    assert decision.accepted is False
    assert decision.rejection_codes == (SOLVER_AMBIGUITY,)
    assert decision.agreement is Agreement.AGREE


def test_low_confidence_rejects_and_its_threshold_is_configurable() -> None:
    solver = FakeBlindSolver({_PRIMARY.model: _report(_answer(confidence=0.4))})

    strict = _run(_policy(secondary_solver=None), solver)
    lenient = _run(_policy(secondary_solver=None, low_confidence_threshold=0.3), solver)

    assert strict.rejection_codes == (SOLVER_LOW_CONFIDENCE,)
    assert strict.accepted is False
    assert lenient.accepted is True


def test_secondary_ambiguity_rejects_even_when_it_agrees() -> None:
    solver = FakeBlindSolver(
        {
            _PRIMARY.model: _report(_answer()),
            _SECONDARY.model: _report(_answer(confidence=0.2, flags=["blur"])),
        }
    )

    decision = _run(_policy(), solver, question=_question(band=DifficultyBand.HARD))

    assert decision.accepted is False
    assert decision.rejection_codes == (SECONDARY_SOLVER_AMBIGUITY, SECONDARY_SOLVER_LOW_CONFIDENCE)
    assert decision.agreement is Agreement.AGREE


def test_ambiguity_checking_can_be_disabled() -> None:
    policy = _policy(
        secondary_solver=None,
        reject_critic_ambiguity=False,
        reject_solver_ambiguity=False,
        reject_low_confidence=False,
    )
    solver = FakeBlindSolver({_PRIMARY.model: _report(_answer(confidence=0.1, flags=["blur"]))})
    lenient_critic = _critic(ambiguity=_dimension(passed=False, score=1, reason="two readings"))

    decision = _run(policy, solver, critic=lenient_critic)

    assert decision.accepted is True
    assert decision.rejection_codes == ()


# ---------------------------------------------------------------------------
# Wrong, unverifiable and missing evidence rejects
# ---------------------------------------------------------------------------


def test_primary_solver_failure_rejects_without_a_recorded_run() -> None:
    for failure in (VisionProviderError("provider timed out"), VlmOutputError("outside the contract")):
        solver = FakeBlindSolver({_PRIMARY.model: failure})

        decision = _run(_policy(), solver)

        assert decision.accepted is False
        assert decision.rejection_codes == (SOLVER_FAILED,)
        assert decision.calls == 0
        assert decision.runs == ()
        assert decision.agreement is Agreement.UNVERIFIED


def test_secondary_solver_failure_rejects_fail_closed() -> None:
    solver = FakeBlindSolver(
        {_PRIMARY.model: _report(), _SECONDARY.model: VisionProviderError("secondary endpoint down")}
    )

    decision = _run(_policy(), solver, question=_question(band=DifficultyBand.HARD))

    assert decision.accepted is False
    assert decision.rejection_codes == (SECONDARY_SOLVER_FAILED,)
    assert decision.calls == 1
    assert decision.primary_run is not None


def test_unverified_primary_answer_rejects() -> None:
    unverifiable = SolverAnswer(
        answer_th="ไม่แน่ใจ",
        answer_symbolic=SymbolicAnswer(type="mystery", value="x"),  # type: ignore[arg-type]
        confidence=0.8,
        reasoning_th="ภาพไม่ชัด",
    )
    solver = FakeBlindSolver({_PRIMARY.model: SolverReport(answer=unverifiable)})

    decision = _run(_policy(secondary_solver=None), solver)

    assert decision.accepted is False
    assert decision.rejection_codes == (SOLVER_UNVERIFIED,)
    assert decision.agreement is Agreement.UNVERIFIED


def test_critic_rejection_rejects_even_when_the_solvers_agree() -> None:
    solver = FakeBlindSolver({_PRIMARY.model: _report()})
    rejecting_critic = _critic(
        overall_pass=False,
        rejection_codes=["not_spatial"],
        meaningfulness=_dimension(passed=False, score=2, reason="recognition only"),
    )

    decision = _run(_policy(secondary_solver=None), solver, critic=rejecting_critic)

    assert decision.accepted is False
    assert decision.rejection_codes == (CRITIC_REJECTED,)
    assert decision.critic_passed is False


def test_missing_critic_rejects_a_candidate_even_when_the_solvers_agree() -> None:
    solver = FakeBlindSolver({_PRIMARY.model: _report()})

    decision = _run(_policy(secondary_solver=None), solver, critic=None)

    assert decision.accepted is False
    assert decision.rejection_codes == (CRITIC_MISSING,)
    assert decision.critic_passed is None


# ---------------------------------------------------------------------------
# Machine-readable decision
# ---------------------------------------------------------------------------


def test_decision_to_dict_is_machine_readable() -> None:
    solver = FakeBlindSolver(
        {
            _PRIMARY.model: _report(tokens_in=100, tokens_out=20, cost_usd=0.001),
            _SECONDARY.model: _report(_answer(confidence=0.7), tokens_in=200, tokens_out=40, cost_usd=0.002),
        }
    )

    decision = _run(_policy(), solver, question=_question(band=DifficultyBand.HARD))
    payload = decision.to_dict()

    assert payload["accepted"] is True
    assert payload["agreement"] == "agree"
    assert payload["escalation_reason"] == ESCALATION_HARD_QUESTION
    assert payload["calls"] == 2
    assert payload["cost_usd"] == pytest.approx(0.003)
    assert payload["ambiguity_evidence"] == []
    runs = payload["solver_runs"]
    assert [run["role"] for run in runs] == ["primary", "secondary"]
    assert [run["provider"] for run in runs] == [_PRIMARY.provider, _SECONDARY.provider]
    assert [run["model"] for run in runs] == [_PRIMARY.model, _SECONDARY.model]
    assert runs[0]["answer_symbolic"]["type"] == "boolean"
    assert runs[0]["answer_symbolic"]["value"] is True
    assert runs[1]["confidence"] == pytest.approx(0.7)
    assert [run["agreement"] for run in runs] == ["agree", "agree"]


def test_solver_report_refuses_negative_accounting() -> None:
    with pytest.raises(VerificationPolicyError, match="non-negative"):
        SolverReport(answer=_answer(), tokens_in=-1)


def test_verify_candidate_requires_an_image_path() -> None:
    with pytest.raises(VerificationPolicyError, match="image_path"):
        _run(_policy(secondary_solver=None), FakeBlindSolver({}), image_path="   ")
