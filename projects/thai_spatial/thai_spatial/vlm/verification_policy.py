"""Role-separated cross-model verification: which models run, escalate and decide.

The generator proposes a question and its answer; an independent critic judges the
question and one or two blind solvers answer the image-only question. This module owns
the policy that binds every role to its own provider+model backend, escalates to the
optional secondary solver for hard questions and primary disagreements, combines the
blind answers by consensus, and rejects ambiguity even when the generator and a solver
agree. The blind solver request carries only the image, the question text and the
answer shape; the generator's answer, reasoning and evidence never reach it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from ..schemas.qa import AnswerType, DifficultyBand, TaskType
from .contracts import (
    Agreement,
    CriticVerdict,
    SolverAnswer,
    VisionProviderError,
    VlmOutputError,
    VlmQuestion,
)
from .solver import LOW_CONFIDENCE_THRESHOLD, compare_answers

#: Rejection codes a failed blind solver run records; a failure always rejects.
SOLVER_FAILED = "solver_failed"
SECONDARY_SOLVER_FAILED = "secondary_solver_failed"
#: Rejection codes for a blind answer that does not confirm the generated answer.
SOLVER_DISAGREEMENT = "solver_disagreement"
SECONDARY_SOLVER_DISAGREEMENT = "secondary_solver_disagreement"
SOLVER_UNVERIFIED = "solver_unverified"
SECONDARY_SOLVER_UNVERIFIED = "secondary_solver_unverified"
#: Rejection codes for a candidate that stays ambiguous although the solvers agree.
SOLVER_AMBIGUITY = "solver_ambiguity"
SOLVER_LOW_CONFIDENCE = "solver_low_confidence"
SECONDARY_SOLVER_AMBIGUITY = "secondary_solver_ambiguity"
SECONDARY_SOLVER_LOW_CONFIDENCE = "secondary_solver_low_confidence"
CRITIC_AMBIGUITY = "critic_ambiguity"
#: Rejection codes from the critic's own verdict.
CRITIC_REJECTED = "critic_rejected"
CRITIC_MISSING = "critic_missing"
#: Rendered values of `CandidateVerification.escalation_reason`.
ESCALATION_ALWAYS = "always"
ESCALATION_HARD_QUESTION = "hard_question"
ESCALATION_SOLVER_DISAGREEMENT = "solver_disagreement"
#: Fields a blind-solver payload may carry; anything else is generator-side evidence.
BLIND_SOLVER_PAYLOAD_FIELDS = frozenset({"image_path", "question_th", "task_type", "answer_type"})
#: Rejection codes that describe ambiguity rather than a wrong or missing answer.
AMBIGUITY_CODES = frozenset(
    {
        CRITIC_AMBIGUITY,
        SOLVER_AMBIGUITY,
        SOLVER_LOW_CONFIDENCE,
        SECONDARY_SOLVER_AMBIGUITY,
        SECONDARY_SOLVER_LOW_CONFIDENCE,
        SECONDARY_SOLVER_DISAGREEMENT,
    }
)


class VerificationPolicyError(ValueError):
    """A verification policy binds an unusable role or asks for an impossible rule."""


class SolverRole(StrEnum):
    """Which blind solver produced a run."""

    PRIMARY = "primary"
    SECONDARY = "secondary"


class SecondaryTrigger(StrEnum):
    """When the optional secondary solver runs."""

    NEVER = "never"
    ALWAYS = "always"
    DISAGREEMENT = "disagreement"
    HARD = "hard"
    HARD_OR_DISAGREEMENT = "hard_or_disagreement"


@dataclass(frozen=True, kw_only=True)
class ModelBackend:
    """One provider and the exact model id that serves a verification role."""

    provider: str
    model: str

    def __post_init__(self) -> None:
        provider = self.provider.strip().casefold()
        model = self.model.strip()
        if not provider or not model:
            raise VerificationPolicyError(
                "a verification role needs both a provider name and an exact model id; one of them is empty"
            )
        object.__setattr__(self, "provider", provider)
        object.__setattr__(self, "model", model)

    def to_dict(self) -> dict[str, str]:
        return {"provider": self.provider, "model": self.model}


@dataclass(frozen=True, kw_only=True)
class VerificationPolicy:
    """Role-separated models plus the escalation, consensus and ambiguity rules.

    `secondary_trigger`, `escalation_bands` and `require_secondary_agreement` only take
    effect when `secondary_solver` is configured. `strict_role_separation` raises when
    two roles share a backend, so a run that claims independent verification actually
    uses independent models.
    """

    generation_model: ModelBackend
    primary_solver: ModelBackend
    critic_model: ModelBackend
    secondary_solver: ModelBackend | None = None
    secondary_trigger: SecondaryTrigger = SecondaryTrigger.HARD_OR_DISAGREEMENT
    escalation_bands: frozenset[DifficultyBand] = frozenset({DifficultyBand.HARD})
    require_secondary_agreement: bool = True
    require_critic_pass: bool = True
    reject_critic_ambiguity: bool = True
    reject_solver_ambiguity: bool = True
    reject_low_confidence: bool = True
    low_confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD
    strict_role_separation: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.low_confidence_threshold <= 1.0:
            raise VerificationPolicyError(
                f"low_confidence_threshold must be within [0, 1], got {self.low_confidence_threshold}"
            )
        if not isinstance(self.secondary_trigger, SecondaryTrigger):
            raise VerificationPolicyError(
                f"secondary_trigger must be a SecondaryTrigger, got {self.secondary_trigger!r}; "
                "convert the configured name with SecondaryTrigger(...)"
            )
        if any(not isinstance(band, DifficultyBand) for band in self.escalation_bands):
            raise VerificationPolicyError(
                f"escalation_bands must hold DifficultyBand values, got "
                f"{sorted(str(band) for band in self.escalation_bands)}; convert each name with DifficultyBand(...)"
            )
        roles: list[tuple[str, ModelBackend]] = [
            ("generation_model", self.generation_model),
            ("primary_solver", self.primary_solver),
            ("critic_model", self.critic_model),
        ]
        if self.secondary_solver is not None:
            roles.append(("secondary_solver", self.secondary_solver))
            if self.secondary_solver == self.primary_solver:
                raise VerificationPolicyError(
                    "secondary_solver duplicates primary_solver; a secondary verification run needs a "
                    "different provider+model backend"
                )
            hard_trigger = (SecondaryTrigger.HARD, SecondaryTrigger.HARD_OR_DISAGREEMENT)
            if not self.escalation_bands and self.secondary_trigger in hard_trigger:
                raise VerificationPolicyError(
                    f"escalation_bands is empty, so trigger {self.secondary_trigger.value!r} would never "
                    "escalate; name the difficulty bands that run the secondary solver"
                )
        if self.strict_role_separation:
            for index, (name, backend) in enumerate(roles):
                for other_name, other in roles[index + 1 :]:
                    if backend == other:
                        raise VerificationPolicyError(
                            f"{name} and {other_name} share backend {backend.provider}/{backend.model}; "
                            "strict role separation needs a different provider+model per role"
                        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_model": self.generation_model.to_dict(),
            "primary_solver": self.primary_solver.to_dict(),
            "critic_model": self.critic_model.to_dict(),
            "secondary_solver": self.secondary_solver.to_dict() if self.secondary_solver else None,
            "secondary_trigger": self.secondary_trigger.value,
            "escalation_bands": sorted(band.value for band in self.escalation_bands),
            "require_secondary_agreement": self.require_secondary_agreement,
            "require_critic_pass": self.require_critic_pass,
            "reject_critic_ambiguity": self.reject_critic_ambiguity,
            "reject_solver_ambiguity": self.reject_solver_ambiguity,
            "reject_low_confidence": self.reject_low_confidence,
            "low_confidence_threshold": self.low_confidence_threshold,
            "strict_role_separation": self.strict_role_separation,
        }


@dataclass(frozen=True, kw_only=True)
class BlindSolveRequest:
    """One blind-solver call routed to a backend, carrying only the image and question.

    `provider` and `model` route the call; the payload content a solver may serialize is
    only `image_path`, `question_th`, `task_type` and `answer_type`.
    """

    provider: str
    model: str
    image_path: str
    question_th: str
    task_type: TaskType
    answer_type: AnswerType

    def to_payload(self) -> dict[str, str]:
        """Return the content fields of the request after checking none of them leaks the answer."""
        payload = {
            "image_path": self.image_path,
            "question_th": self.question_th,
            "task_type": self.task_type.value,
            "answer_type": self.answer_type.value,
        }
        validate_blind_solver_payload(payload)
        return payload


@dataclass(frozen=True, kw_only=True)
class SolverReport:
    """What an injected blind-solver callable returns: the parsed answer and its call cost."""

    answer: SolverAnswer
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.tokens_in < 0 or self.tokens_out < 0 or self.cost_usd < 0.0:
            raise VerificationPolicyError("solver token and cost accounting must be non-negative")


#: A callable that runs one blind solve; the pipeline passes a client-backed adapter.
BlindSolver = Callable[[BlindSolveRequest], SolverReport]


@dataclass(frozen=True, kw_only=True)
class SolverRun:
    """One successful blind solve as the policy recorded it, agreement included."""

    role: SolverRole
    provider: str
    model: str
    answer: SolverAnswer
    agreement: Agreement
    reason: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role.value,
            "provider": self.provider,
            "model": self.model,
            "answer_th": self.answer.answer_th,
            "answer_symbolic": self.answer.answer_symbolic.to_dict(),
            "confidence": self.answer.confidence,
            "ambiguity_flags": list(self.answer.ambiguity_flags),
            "agreement": self.agreement.value,
            "agreement_reason": self.reason,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": self.cost_usd,
        }


@dataclass(frozen=True, kw_only=True)
class CandidateVerification:
    """The machine-readable verification decision for one generated candidate."""

    accepted: bool
    rejection_codes: tuple[str, ...]
    ambiguity_evidence: tuple[str, ...]
    runs: tuple[SolverRun, ...]
    agreement: Agreement
    escalation_reason: str | None = None
    critic_passed: bool | None = None

    @property
    def calls(self) -> int:
        """Successful blind-solver calls; a failed call is recorded as `*_solver_failed`."""
        return len(self.runs)

    @property
    def tokens_in(self) -> int:
        return sum(run.tokens_in for run in self.runs)

    @property
    def tokens_out(self) -> int:
        return sum(run.tokens_out for run in self.runs)

    @property
    def cost_usd(self) -> float:
        return sum(run.cost_usd for run in self.runs)

    @property
    def primary_run(self) -> SolverRun | None:
        return next((run for run in self.runs if run.role is SolverRole.PRIMARY), None)

    @property
    def secondary_run(self) -> SolverRun | None:
        return next((run for run in self.runs if run.role is SolverRole.SECONDARY), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "agreement": self.agreement.value,
            "rejection_codes": list(self.rejection_codes),
            "ambiguity_evidence": list(self.ambiguity_evidence),
            "escalation_reason": self.escalation_reason,
            "critic_passed": self.critic_passed,
            "calls": self.calls,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": round(self.cost_usd, 6),
            "solver_runs": [run.to_dict() for run in self.runs],
        }


def validate_blind_solver_payload(payload: Mapping[str, object]) -> None:
    """Raise if a blind-solver payload carries anything beyond the image and the question.

    The allowed fields are exactly `BLIND_SOLVER_PAYLOAD_FIELDS`; a value must be a
    non-empty string, so an empty or dropped question cannot silently reach a provider.
    """
    unexpected = sorted(set(payload) - BLIND_SOLVER_PAYLOAD_FIELDS)
    if unexpected:
        raise VerificationPolicyError(
            f"blind solver payload carries generator-side field(s) {unexpected}; a blind solve may see "
            f"only {', '.join(sorted(BLIND_SOLVER_PAYLOAD_FIELDS))}"
        )
    for name in sorted(BLIND_SOLVER_PAYLOAD_FIELDS):
        value = payload.get(name)
        if not isinstance(value, str) or not value.strip():
            raise VerificationPolicyError(f"blind solver payload field {name!r} must be a non-empty string")


def verify_candidate(
    policy: VerificationPolicy,
    *,
    image_path: str,
    question: VlmQuestion,
    critic: CriticVerdict | None,
    solve: BlindSolver,
) -> CandidateVerification:
    """Run the role-separated verification of one generated candidate.

    The primary solver always runs; the secondary runs when the policy's trigger fires
    (hard question or primary disagreement). Every blind solve receives only the image,
    the question text and the answer shape. A solver that returns a non-confirming answer,
    an unsupported one or a malformed/transport failure rejects the candidate; ambiguity
    from any solver or from the critic's ambiguity axis rejects it even when the answers
    agree. The returned decision records each run's model, answer, agreement, confidence
    and cost, the escalation reason and the rejection codes.
    """
    codes: list[str] = []
    runs: list[SolverRun] = []
    critic_passed = critic.overall_pass if critic is not None else None

    primary_request = _blind_request(policy.primary_solver, image_path=image_path, question=question)
    try:
        primary_report = solve(primary_request)
    except (VisionProviderError, VlmOutputError):
        codes.append(SOLVER_FAILED)
        return _decision(runs=runs, codes=codes, escalation_reason=None, critic_passed=critic_passed)
    primary_run = _solver_run(SolverRole.PRIMARY, policy.primary_solver, primary_report, question)
    runs.append(primary_run)

    escalation_reason = _escalation_reason(policy, question.difficulty_band, primary_run.agreement)
    secondary = policy.secondary_solver
    if escalation_reason is not None and secondary is not None:
        try:
            secondary_report = solve(_blind_request(secondary, image_path=image_path, question=question))
        except (VisionProviderError, VlmOutputError):
            codes.append(SECONDARY_SOLVER_FAILED)
        else:
            runs.append(_solver_run(SolverRole.SECONDARY, secondary, secondary_report, question))

    if primary_run.agreement is Agreement.DISAGREE:
        codes.append(SOLVER_DISAGREEMENT)
    elif primary_run.agreement is Agreement.UNVERIFIED:
        codes.append(SOLVER_UNVERIFIED)
    secondary_run = next((run for run in runs if run.role is SolverRole.SECONDARY), None)
    if secondary_run is not None and policy.require_secondary_agreement:
        if secondary_run.agreement is Agreement.DISAGREE:
            codes.append(SECONDARY_SOLVER_DISAGREEMENT)
        elif secondary_run.agreement is Agreement.UNVERIFIED:
            codes.append(SECONDARY_SOLVER_UNVERIFIED)
    for run in runs:
        codes.extend(_ambiguity_codes(policy, run))
    codes.extend(_critic_codes(policy, critic))
    return _decision(
        runs=runs,
        codes=codes,
        escalation_reason=escalation_reason,
        critic_passed=critic_passed,
    )


def _blind_request(backend: ModelBackend, *, image_path: str, question: VlmQuestion) -> BlindSolveRequest:
    """Build the blind-solver request from the question's text and answer shape only."""
    if not image_path.strip():
        raise VerificationPolicyError(
            f"image_path is empty for question {question.question_th!r}; a blind solve needs the image file"
        )
    return BlindSolveRequest(
        provider=backend.provider,
        model=backend.model,
        image_path=image_path,
        question_th=question.question_th,
        task_type=question.task_type,
        answer_type=question.answer_symbolic.type,
    )


def _solver_run(
    role: SolverRole,
    backend: ModelBackend,
    report: SolverReport,
    question: VlmQuestion,
) -> SolverRun:
    agreement, reason = compare_answers(question, report.answer)
    return SolverRun(
        role=role,
        provider=backend.provider,
        model=backend.model,
        answer=report.answer,
        agreement=agreement,
        reason=reason,
        tokens_in=report.tokens_in,
        tokens_out=report.tokens_out,
        cost_usd=report.cost_usd,
    )


def _escalation_reason(
    policy: VerificationPolicy,
    difficulty_band: DifficultyBand,
    primary_agreement: Agreement,
) -> str | None:
    """Name why the secondary solver runs, or None when it stays off for this candidate."""
    if policy.secondary_solver is None or policy.secondary_trigger is SecondaryTrigger.NEVER:
        return None
    if policy.secondary_trigger is SecondaryTrigger.ALWAYS:
        return ESCALATION_ALWAYS
    trigger = policy.secondary_trigger
    if primary_agreement is Agreement.DISAGREE and trigger in (
        SecondaryTrigger.DISAGREEMENT,
        SecondaryTrigger.HARD_OR_DISAGREEMENT,
    ):
        return ESCALATION_SOLVER_DISAGREEMENT
    if difficulty_band in policy.escalation_bands and trigger in (
        SecondaryTrigger.HARD,
        SecondaryTrigger.HARD_OR_DISAGREEMENT,
    ):
        return ESCALATION_HARD_QUESTION
    return None


def _ambiguity_codes(policy: VerificationPolicy, run: SolverRun) -> list[str]:
    """Rejection codes for one run's own doubt, even when its answer agrees with the generator."""
    if run.role is SolverRole.PRIMARY:
        flags_code = SOLVER_AMBIGUITY
        confidence_code = SOLVER_LOW_CONFIDENCE
    else:
        flags_code = SECONDARY_SOLVER_AMBIGUITY
        confidence_code = SECONDARY_SOLVER_LOW_CONFIDENCE
    codes: list[str] = []
    if policy.reject_solver_ambiguity and run.answer.ambiguity_flags:
        codes.append(flags_code)
    if policy.reject_low_confidence and run.answer.confidence < policy.low_confidence_threshold:
        codes.append(confidence_code)
    return codes


def _critic_codes(policy: VerificationPolicy, critic: CriticVerdict | None) -> list[str]:
    """Rejection codes from the independent critic; a missing critic is a rejection while required."""
    if critic is None:
        if policy.require_critic_pass or policy.reject_critic_ambiguity:
            return [CRITIC_MISSING]
        return []
    codes: list[str] = []
    if policy.reject_critic_ambiguity and not critic.ambiguity.passed:
        codes.append(CRITIC_AMBIGUITY)
    if policy.require_critic_pass and not critic.overall_pass:
        codes.append(CRITIC_REJECTED)
    return codes


def _combined_agreement(runs: Iterable[SolverRun]) -> Agreement:
    """The strictest agreement across runs: DISAGREE beats UNVERIFIED beats AGREE."""
    agreements = [run.agreement for run in runs]
    if not agreements:
        return Agreement.UNVERIFIED
    if any(agreement is Agreement.DISAGREE for agreement in agreements):
        return Agreement.DISAGREE
    if any(agreement is Agreement.UNVERIFIED for agreement in agreements):
        return Agreement.UNVERIFIED
    return Agreement.AGREE


def _decision(
    *,
    runs: list[SolverRun],
    codes: list[str],
    escalation_reason: str | None,
    critic_passed: bool | None,
) -> CandidateVerification:
    rejection_codes = tuple(dict.fromkeys(codes))
    return CandidateVerification(
        accepted=not rejection_codes,
        rejection_codes=rejection_codes,
        ambiguity_evidence=tuple(code for code in rejection_codes if code in AMBIGUITY_CODES),
        runs=tuple(runs),
        agreement=_combined_agreement(runs),
        escalation_reason=escalation_reason,
        critic_passed=critic_passed,
    )
