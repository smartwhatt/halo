"""Ordered validation-funnel accounting for VLM candidate rejection codes.

Every rejection code the VLM pipeline can record is mapped onto one of ten ordered
stages, from generation/schema failure to final diversity selection. `build_funnel`
turns per-candidate records into a monotone stage table with attempted, survived and
rejected counts, recoverable/non-recoverable splits, per-stage token and cost usage and
the split between candidates dropped by a precheck and candidates that reached the
blind solvers. Records are plain candidate dicts, so the pipeline, its stats and offline
artifact analysis share one definition instead of three.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from .answer_contract import ANSWER_CONTRACT_CODES
from .difficulty_policy import ViolationCode
from .repair import classify_rejection
from .skills import COMMON_REJECTION_CRITERIA, SKILL_SPECS
from .verification_policy import (
    CRITIC_AMBIGUITY,
    CRITIC_MISSING,
    CRITIC_REJECTED,
    SECONDARY_SOLVER_AMBIGUITY,
    SECONDARY_SOLVER_DISAGREEMENT,
    SECONDARY_SOLVER_FAILED,
    SECONDARY_SOLVER_LOW_CONFIDENCE,
    SECONDARY_SOLVER_UNVERIFIED,
    SOLVER_AMBIGUITY,
    SOLVER_DISAGREEMENT,
    SOLVER_FAILED,
    SOLVER_LOW_CONFIDENCE,
    SOLVER_UNVERIFIED,
)


class Stage(StrEnum):
    """One ordered stage of the candidate validation funnel."""

    GENERATION = "generation_schema"
    ANSWER_CONTRACT = "answer_contract"
    DIFFICULTY = "difficulty"
    SPATIAL_SKILL = "spatial_skill"
    THAI_LINGUISTIC = "thai_linguistic"
    SOLVER = "solver_disagreement"
    ENTITY_REFERENCE = "entity_reference"
    AMBIGUITY = "ambiguity"
    CRITIC = "critic_rejection"
    SELECTION = "final_selection"


#: Route a candidate takes through the pipeline; a stage's rejected cohort never reaches
#: a later stage, so the funnel is monotone by construction.
STAGE_ORDER: tuple[Stage, ...] = (
    Stage.GENERATION,
    Stage.ANSWER_CONTRACT,
    Stage.DIFFICULTY,
    Stage.SPATIAL_SKILL,
    Stage.THAI_LINGUISTIC,
    Stage.SOLVER,
    Stage.ENTITY_REFERENCE,
    Stage.AMBIGUITY,
    Stage.CRITIC,
    Stage.SELECTION,
)
_STAGE_INDEX = {stage: index for index, stage in enumerate(STAGE_ORDER)}
#: Stages that decide without ever calling a solver or critic.
PRECHECK_STAGES: frozenset[Stage] = frozenset(
    {Stage.GENERATION, Stage.ANSWER_CONTRACT, Stage.DIFFICULTY, Stage.SPATIAL_SKILL}
)
STAGE_LABELS: Mapping[Stage, str] = {
    Stage.GENERATION: "generation/schema failure",
    Stage.ANSWER_CONTRACT: "answer contract",
    Stage.DIFFICULTY: "difficulty policy",
    Stage.SPATIAL_SKILL: "spatial skill / structure",
    Stage.THAI_LINGUISTIC: "Thai linguistic quality",
    Stage.SOLVER: "solver disagreement/failure",
    Stage.ENTITY_REFERENCE: "entity/reference disagreement",
    Stage.AMBIGUITY: "ambiguity",
    Stage.CRITIC: "critic rejection",
    Stage.SELECTION: "final diversity selection",
}

RECOVERY_WORDING = "repair_wording"
RECOVERY_RETRY = "retry_check"
RECOVERY_GENERATION = "retry_generation"
RECOVERY_REBUILD = "rebuild_record"
RECOVERY_RETAG = "retag_skill"
RECOVERY_BAND = "replan_band"
RECOVERY_SELECTION = "diversify_selection"
RECOVERY_REANNOTATE = "reannotate_geometry"
RECOVERY_NONE = "none"

#: Codes selection.py's structural prechecks raise; they run before every policy that
#: could salvage a candidate, so they live in the spatial-skill stage.
_STRUCTURAL_CODES = (
    "missing_operation_steps",
    "existence_question",
    "recognition_only",
    "unconstrained_counting",
    "answer_leakage",
    "tautological",
)
#: Codes an artifact may carry from the pre-policy pipeline revisions (baseline runs).
_LEGACY_CODES: Mapping[str, Stage] = {"difficulty_operation_mismatch": Stage.DIFFICULTY}
#: Image-level (image_rejected) codes; a candidate never exists for them.
IMAGE_REJECTION_CODES = (
    "generation_failed",
    "affordance_missing",
    "image_affordance_rejected",
    "image_unsuitable",
    "image_uncertain",
)
_GENERATION_CODES = ("record_invalid", *IMAGE_REJECTION_CODES)
_SOLVER_CODES = (
    SOLVER_FAILED,
    SECONDARY_SOLVER_FAILED,
    SOLVER_DISAGREEMENT,
    SECONDARY_SOLVER_DISAGREEMENT,
    SOLVER_UNVERIFIED,
    SECONDARY_SOLVER_UNVERIFIED,
)
_AMBIGUITY_CODES = (
    CRITIC_AMBIGUITY,
    SOLVER_AMBIGUITY,
    SOLVER_LOW_CONFIDENCE,
    SECONDARY_SOLVER_AMBIGUITY,
    SECONDARY_SOLVER_LOW_CONFIDENCE,
)
_CRITIC_CODES = (
    CRITIC_REJECTED,
    CRITIC_MISSING,
    "critic_failed",
    "overall_pass",
    "critic_meaningfulness",
    "critic_cultural_grounding",
    "critic_spatial_difficulty",
)
_THAI_CODES = (
    "critic_thai_quality",
    "unnatural_thai",
    "thai_quality",
    "thai_wording",
    "translationese",
    "mixed_language",
    "language_leak",
    "non_thai_script",
    "untranslated_latin",
    "wrong_classifier",
    "classifier_wording",
    "repeated_camera_perspective_disclaimer",
    "question_too_long",
)
_ENTITY_REFERENCE_CODES = (
    "object_frame_without_reference",
    "exact_geometry_mismatch",
    "exact_geometry_unverified",
    "crosscheck_failed",
    "missing_reference",
    "extra_reference",
    "attribute_mismatch",
    "label_conflict",
    "geometry_mismatch",
    "invalid_geometry",
    "entity_reference_disagreement",
    "reference_disagreement",
    "reference_mismatch",
    "unresolved_intermediate_reference",
)
_SELECTION_CODES = ("not_selected",)
#: Free-form codes a critic verdict may list in its own `rejection_codes`.
_CRITIC_FREE_CODES = (
    "answer_leaked",
    "apparent_size_overclaim",
    "absent_object",
    "commonsense_comparison",
    "cultural_grounding",
    "grounding_failed",
    "invented_culture",
    "invented_object",
    "meaningless_question",
    "missing_grounded_labels",
    "not_spatial",
    "object_not_visible",
    "spatial_difficulty",
    "unsupported_visual_claim",
    "visual_claim_unsupported",
)
_THAI_KEYWORDS = ("thai", "language", "script", "wording", "classifier", "translation", "latin", "grammar", "spelling")
_AMBIGUITY_KEYWORDS = ("ambig", "unclear", "multiple_reading", "underdeter")


def _stage_by_code() -> dict[str, Stage]:
    """Bare code → stage; prefixed families are resolved before this table is consulted."""
    stages: dict[str, Stage] = {}
    for code in _GENERATION_CODES:
        stages[code] = Stage.GENERATION
    for code in ANSWER_CONTRACT_CODES:
        stages[code] = Stage.ANSWER_CONTRACT
    # Difficulty codes share bare names with structural/skill codes; prefixed difficulty
    # codes never reach this table, so the structural/skill entry wins below.
    for code in ViolationCode:
        stages[code.value] = Stage.DIFFICULTY
    for code in _SOLVER_CODES:
        stages[code] = Stage.SOLVER
    for code in _ENTITY_REFERENCE_CODES:
        stages[code] = Stage.ENTITY_REFERENCE
    for code in _AMBIGUITY_CODES:
        stages[code] = Stage.AMBIGUITY
    for code in _THAI_CODES:
        stages[code] = Stage.THAI_LINGUISTIC
    for code in _CRITIC_CODES:
        stages[code] = Stage.CRITIC
    for code in _CRITIC_FREE_CODES:
        stages[code] = Stage.CRITIC
    for code in _SELECTION_CODES:
        stages[code] = Stage.SELECTION
    for criterion in COMMON_REJECTION_CRITERIA:
        stages[criterion.code] = Stage.SPATIAL_SKILL
    for spec in SKILL_SPECS.values():
        for criterion in spec.rejection_criteria:
            stages[criterion.code] = Stage.SPATIAL_SKILL
    stages["skill_not_requested"] = Stage.SPATIAL_SKILL
    stages["skill_not_supported_by_any_requested"] = Stage.SPATIAL_SKILL
    # Structural prechecks own the bare collision names (missing_operation_steps).
    for code in _STRUCTURAL_CODES:
        stages[code] = Stage.SPATIAL_SKILL
    stages.update(_LEGACY_CODES)
    return stages


_CODE_STAGE: Mapping[str, Stage] = _stage_by_code()
#: Longest prefix first: a family prefix always beats a bare code.
_PREFIX_STAGE: tuple[tuple[str, Stage], ...] = (
    ("answer_contract:", Stage.ANSWER_CONTRACT),
    ("difficulty:", Stage.DIFFICULTY),
    ("skill_not_requested", Stage.SPATIAL_SKILL),
    ("skill_not_supported_by_any_requested", Stage.SPATIAL_SKILL),
    ("skill:", Stage.SPATIAL_SKILL),
    ("skill_", Stage.SPATIAL_SKILL),
    ("affordance:band_unsupported", Stage.DIFFICULTY),
    ("affordance:", Stage.SPATIAL_SKILL),
    ("reference:", Stage.ENTITY_REFERENCE),
    ("repair:", Stage.GENERATION),
    ("critic_thai", Stage.THAI_LINGUISTIC),
    ("critic_ambiguity", Stage.AMBIGUITY),
    ("critic_", Stage.CRITIC),
    ("secondary_solver_ambiguity", Stage.AMBIGUITY),
    ("secondary_solver_low_confidence", Stage.AMBIGUITY),
    ("secondary_solver_", Stage.SOLVER),
    ("solver_ambiguity", Stage.AMBIGUITY),
    ("solver_low_confidence", Stage.AMBIGUITY),
    ("solver_", Stage.SOLVER),
    ("image_", Stage.GENERATION),
    ("generation_", Stage.GENERATION),
    ("schema_", Stage.GENERATION),
)

#: Non-wording recovery routes, keyed by the bare code a prefixed family resolves to.
_ACTION_CODES: Mapping[str, str] = {
    "generation_failed": RECOVERY_GENERATION,
    "solver_failed": RECOVERY_RETRY,
    "secondary_solver_failed": RECOVERY_RETRY,
    "critic_failed": RECOVERY_RETRY,
    "critic_missing": RECOVERY_RETRY,
    "record_invalid": RECOVERY_REBUILD,
    "skill_not_requested": RECOVERY_RETAG,
    "skill_not_supported_by_any_requested": RECOVERY_RETAG,
    "not_selected": RECOVERY_SELECTION,
    "exact_geometry_unverified": RECOVERY_REANNOTATE,
}
#: QC-kit synthesized `critic_<dimension>` codes that name a repairable surface defect.
_SYNTHESIZED_WORDING_CODES = frozenset({"critic_thai_quality"})
#: QC-kit synthesized `critic_<dimension>` codes (and container verdicts) that name an
#: unfixable claim defect or carry no reason of their own.
_SYNTHESIZED_BLOCKING_CODES = frozenset(
    {
        "overall_pass",
        "critic_meaningfulness",
        "critic_cultural_grounding",
        "critic_spatial_difficulty",
        # Image-level codes: the image itself cannot carry a question, so no candidate repair helps.
        *IMAGE_REJECTION_CODES,
    }
)
_CODE_PREFIXES = ("answer_contract:", "difficulty:", "skill:", "critic:", "reference:", "affordance:", "repair:")


def classify_code(code: str) -> Stage | None:
    """Return the ordered funnel stage that raises one rejection code, or None if unknown."""
    if not isinstance(code, str):
        raise TypeError(f"a rejection code must be a string, got {type(code).__name__}")
    text = code.strip()
    if not text:
        return None
    if text in _CODE_STAGE:
        return _CODE_STAGE[text]
    for prefix, stage in _PREFIX_STAGE:
        if text.startswith(prefix):
            return stage
    lowered = text.casefold()
    if any(keyword in lowered for keyword in _THAI_KEYWORDS):
        return Stage.THAI_LINGUISTIC
    if any(keyword in lowered for keyword in _AMBIGUITY_KEYWORDS):
        return Stage.AMBIGUITY
    return None


def stage_for_codes(codes: Iterable[str]) -> Stage | None:
    """The earliest funnel stage among a candidate's rejection codes, or None if unresolved."""
    stages = [stage for stage in (classify_code(code) for code in codes) if stage is not None]
    return min(stages, key=lambda stage: _STAGE_INDEX[stage]) if stages else None


@dataclass(frozen=True, kw_only=True)
class Recovery:
    """How a rejected candidate could be recovered, and whether any route exists."""

    recoverable: bool
    action: str
    wording_repairable: bool = False
    known: bool = True


def _base_code(code: str) -> str:
    text = code.strip()
    for prefix in _CODE_PREFIXES:
        if text.startswith(prefix):
            return text[len(prefix) :]
    return text


def recoverability(code: str) -> Recovery:
    """Classify one rejection code's recovery potential.

    Wording-recoverable codes are decided by `repair.classify_rejection`, the pipeline's
    bounded-repair policy, so the funnel and the repair stage cannot disagree about
    which defects a rewrite can fix. Retry and replan routes are funnel-specific: they
    record that a later attempt (a failed call, a supported band, a skill retag or a
    per-tier quota change) could recover the same candidate without editing its claim.
    """
    text = code.strip()
    if not text:
        raise ValueError("a rejection code must be non-empty")
    if text.startswith("repair:"):
        return Recovery(recoverable=False, action=RECOVERY_NONE)
    base = _base_code(text)
    if text.startswith("affordance:band_unsupported"):
        return Recovery(recoverable=True, action=RECOVERY_BAND)
    action = _ACTION_CODES.get(base)
    if action is not None:
        return Recovery(recoverable=True, action=action)
    if base in _SYNTHESIZED_WORDING_CODES:
        return Recovery(recoverable=True, action=RECOVERY_WORDING, wording_repairable=True)
    if base in _SYNTHESIZED_BLOCKING_CODES:
        return Recovery(recoverable=False, action=RECOVERY_NONE)
    decision = classify_rejection([base])
    if decision.recoverable:
        return Recovery(recoverable=True, action=RECOVERY_WORDING, wording_repairable=True)
    return Recovery(recoverable=False, action=RECOVERY_NONE, known=not decision.unknown_codes)


def recovery_for_codes(codes: Iterable[str]) -> dict[str, Any]:
    """Aggregate recovery across every code a candidate recorded.

    A candidate is recoverable only when every code it recorded has a recovery route:
    one intrinsic defect (a leaked answer, a disputed answer, a structural non-spatial
    chain) blocks the candidate regardless of the other codes it also carries.
    """
    ordered = tuple(dict.fromkeys(code.strip() for code in codes if code.strip()))
    if not ordered:
        return {
            "recoverable": False,
            "actions": [],
            "wording_repairable": False,
            "blocking_codes": [],
            "unknown_codes": [],
        }
    recoveries = {code: recoverability(code) for code in ordered}
    blocking = [code for code, recovery in recoveries.items() if not recovery.recoverable]
    unknown = [code for code, recovery in recoveries.items() if not recovery.known]
    actions = sorted({recovery.action for recovery in recoveries.values() if recovery.recoverable})
    return {
        "recoverable": bool(actions) and not blocking,
        "actions": actions,
        "wording_repairable": any(recovery.wording_repairable for recovery in recoveries.values()),
        "blocking_codes": blocking,
        "unknown_codes": unknown,
    }


#: Codes that only exist once a solver call was attempted.
_SOLVER_ATTEMPT_CODES = frozenset(
    {
        SOLVER_FAILED,
        SECONDARY_SOLVER_FAILED,
        SOLVER_DISAGREEMENT,
        SECONDARY_SOLVER_DISAGREEMENT,
        SOLVER_UNVERIFIED,
        SECONDARY_SOLVER_UNVERIFIED,
        SOLVER_AMBIGUITY,
        SECONDARY_SOLVER_AMBIGUITY,
        SOLVER_LOW_CONFIDENCE,
        SECONDARY_SOLVER_LOW_CONFIDENCE,
    }
)
#: Codes that only exist once a critic call was attempted; the critic's own free-form
#: codes and the QC-kit's synthesized `critic_<dimension>` codes imply the same.
_CRITIC_ATTEMPT_CODES = frozenset({CRITIC_REJECTED, CRITIC_MISSING, CRITIC_AMBIGUITY, "critic_failed"})


@dataclass(frozen=True, kw_only=True)
class CandidateObservation:
    """One candidate's funnel-relevant state, normalized from an artifact record."""

    status: str
    rejection_codes: tuple[str, ...]
    image_id: str = ""
    question: str = ""
    solver_attempted: bool = False
    solver_succeeded: bool = False
    critic_attempted: bool = False
    solver_tokens_in: int = 0
    solver_tokens_out: int = 0
    solver_cost_usd: float = 0.0
    critic_tokens_in: int = 0
    critic_tokens_out: int = 0
    critic_cost_usd: float = 0.0
    usage_available: bool = False

    @classmethod
    def from_candidate(cls, record: Mapping[str, Any], *, config: str = "") -> CandidateObservation:
        """Normalize one `vlm_candidates.jsonl` row (or a compatible QC metadata block).

        Older runs stored the fallback path's solver fields as the sum of the solver and
        critic calls; those fields are corrected here so per-stage usage is additive.
        """
        codes = tuple(
            dict.fromkeys(str(code).strip() for code in record.get("rejection_codes") or [] if str(code).strip())
        )
        status = str(record.get("status") or "")
        verification = record.get("verification")
        critic = record.get("critic")
        solver_answer = record.get("solver_answer")
        base_codes = {_base_code(code) for code in codes}
        solver_attempted = bool(verification is not None or solver_answer or base_codes & _SOLVER_ATTEMPT_CODES)
        solver_succeeded = bool(solver_answer)
        critic_attempted = bool(
            critic
            or verification is not None
            or base_codes & _CRITIC_ATTEMPT_CODES
            or any(code.startswith("critic_") for code in codes)
        )
        solver_tokens_in = int(record.get("solver_tokens_in") or 0)
        solver_tokens_out = int(record.get("solver_tokens_out") or 0)
        solver_cost = float(record.get("solver_cost_usd") or 0.0)
        critic_tokens_in = int(record.get("critic_tokens_in") or 0)
        critic_tokens_out = int(record.get("critic_tokens_out") or 0)
        critic_cost = float(record.get("critic_cost_usd") or 0.0)
        usage_available = any(
            key in record for key in ("solver_tokens_in", "solver_tokens_out", "solver_cost_usd", "critic_tokens_in")
        )
        # Pre-policy-pipeline revision: solver_* is the whole post-precheck delta, which
        # includes the critic call. Subtract it so the two call blocks stay separable.
        if verification is None and critic is not None and solver_tokens_in:
            solver_tokens_in = max(0, solver_tokens_in - critic_tokens_in)
            solver_tokens_out = max(0, solver_tokens_out - critic_tokens_out)
            solver_cost = max(0.0, solver_cost - critic_cost)
        return cls(
            status=status,
            rejection_codes=codes,
            image_id=str(record.get("image_id") or ""),
            question=str(record.get("question_th") or ""),
            solver_attempted=solver_attempted,
            solver_succeeded=solver_succeeded,
            critic_attempted=critic_attempted,
            solver_tokens_in=solver_tokens_in,
            solver_tokens_out=solver_tokens_out,
            solver_cost_usd=solver_cost,
            critic_tokens_in=critic_tokens_in,
            critic_tokens_out=critic_tokens_out,
            critic_cost_usd=critic_cost,
            usage_available=usage_available,
        )

    @property
    def effective_codes(self) -> tuple[str, ...]:
        """The codes that decide this candidate, with an accepted-but-dropped candidate named."""
        if self.rejection_codes:
            return self.rejection_codes
        if self.status == "rejected":
            return (_SELECTION_CODES[0],)
        return ()

    def deciding_stage(self) -> Stage | None:
        """The earliest stage that rejects this candidate; None survives or is image-level."""
        if self.status == "selected" or self.status == "image_rejected":
            return None
        if not self.effective_codes:
            return None
        return stage_for_codes(self.effective_codes)

    def usage(self) -> dict[str, Any]:
        """Candidate-level token and cost usage, solver and critic separated."""
        return {
            "solver_tokens_in": self.solver_tokens_in,
            "solver_tokens_out": self.solver_tokens_out,
            "solver_cost_usd": round(self.solver_cost_usd, 6),
            "critic_tokens_in": self.critic_tokens_in,
            "critic_tokens_out": self.critic_tokens_out,
            "critic_cost_usd": round(self.critic_cost_usd, 6),
            "tokens_in": self.solver_tokens_in + self.critic_tokens_in,
            "tokens_out": self.solver_tokens_out + self.critic_tokens_out,
            "cost_usd": round(self.solver_cost_usd + self.critic_cost_usd, 6),
        }


def _empty_usage() -> dict[str, Any]:
    return {
        "tokens_in": 0,
        "tokens_out": 0,
        "cost_usd": 0.0,
        "solver_tokens_in": 0,
        "solver_tokens_out": 0,
        "solver_cost_usd": 0.0,
        "critic_tokens_in": 0,
        "critic_tokens_out": 0,
        "critic_cost_usd": 0.0,
        "candidates": 0,
    }


def _add_usage(target: dict[str, Any], usage: Mapping[str, Any]) -> None:
    for key in target:
        if key == "candidates":
            continue
        target[key] += usage[key]
    target["candidates"] += 1


def _call_usage(*, tokens_in: int, tokens_out: int, cost_usd: float) -> dict[str, Any]:
    """One paid call block in the same shape as per-candidate usage."""
    return {
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": round(cost_usd, 6),
        "solver_tokens_in": 0,
        "solver_tokens_out": 0,
        "solver_cost_usd": 0.0,
        "critic_tokens_in": 0,
        "critic_tokens_out": 0,
        "critic_cost_usd": 0.0,
        "candidates": 0,
    }


def _stage_row(
    stage: Stage,
    *,
    attempted: int,
    rejected: Sequence[CandidateObservation],
    rendered_codes: Mapping[str, int],
    candidates_with_codes: int,
    usage_available: bool,
) -> dict[str, Any]:
    recoverable = 0
    actions: Counter[str] = Counter()
    rejected_usage = _empty_usage()
    for observation in rejected:
        recovery = recovery_for_codes(observation.effective_codes)
        if recovery["recoverable"]:
            recoverable += 1
            actions.update(recovery["actions"])
        if usage_available and observation.usage_available:
            _add_usage(rejected_usage, observation.usage())
    survived = attempted - len(rejected)
    return {
        "stage": stage.value,
        "label": STAGE_LABELS[stage],
        "attempted": attempted,
        "survived": survived,
        "rejected": len(rejected),
        "recoverable": recoverable,
        "non_recoverable": len(rejected) - recoverable,
        "survival_rate": round(survived / attempted, 4) if attempted else None,
        "recovery_actions": dict(sorted(actions.items())),
        "codes_raised": dict(sorted(rendered_codes.items())),
        "candidates_with_codes": candidates_with_codes,
        "rejected_usage": rejected_usage if usage_available else None,
        "gate_usage": None,
    }


def build_funnel(
    observations: Sequence[CandidateObservation],
    *,
    config: str = "",
    generation_usage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the ordered stage table for one run's candidates.

    Attempted counts enter stage 1 with every generated candidate, each stage's survivors
    are the next stage's attempts, and a candidate is rejected at the earliest stage its
    codes name. Candidate-level usage is attributed to the stage that rejected the
    candidate; paid checks that do not decide a stage (the solver and critic calls) are
    reported as that stage's gate usage, and the image-scoped generation call is carried
    on stage 1 because a candidate artifact cannot attribute it.
    """
    decision: Counter[Stage] = Counter()
    rejected_by_stage: dict[Stage, list[CandidateObservation]] = {stage: [] for stage in STAGE_ORDER}
    unclassified: Counter[str] = Counter()
    resolved = 0
    usage_available = any(observation.usage_available for observation in observations)
    for observation in observations:
        if observation.status == "selected":
            continue
        stage = observation.deciding_stage()
        if stage is not None:
            decision[stage] += 1
            rejected_by_stage[stage].append(observation)
            resolved += 1
        else:
            for code in observation.effective_codes:
                if classify_code(code) is None:
                    unclassified[code] += 1
    raised: dict[Stage, Counter[str]] = {stage: Counter() for stage in STAGE_ORDER}
    raised_candidates: Counter[Stage] = Counter()
    for observation in observations:
        observation_stages = {classify_code(code) for code in observation.effective_codes}
        for stage in observation_stages:
            if stage is None or stage not in raised:
                continue
            raised_candidates[stage] += 1
            raised[stage].update(code for code in observation.effective_codes if classify_code(code) is stage)
    rows: list[dict[str, Any]] = []
    attempted = len(observations)
    for stage in STAGE_ORDER:
        row = _stage_row(
            stage,
            attempted=attempted,
            rejected=rejected_by_stage[stage],
            rendered_codes=raised[stage],
            candidates_with_codes=raised_candidates[stage],
            usage_available=usage_available,
        )
        attempted = row["survived"]
        rows.append(row)
    solver_gate = _empty_usage()
    critic_gate = _empty_usage()
    for observation in observations:
        if not (usage_available and observation.usage_available):
            continue
        if observation.solver_attempted:
            _add_usage(
                solver_gate,
                _call_usage(
                    tokens_in=observation.solver_tokens_in,
                    tokens_out=observation.solver_tokens_out,
                    cost_usd=observation.solver_cost_usd,
                ),
            )
        if observation.critic_attempted:
            _add_usage(
                critic_gate,
                _call_usage(
                    tokens_in=observation.critic_tokens_in,
                    tokens_out=observation.critic_tokens_out,
                    cost_usd=observation.critic_cost_usd,
                ),
            )
    # Paid gates: stage 6 owns the solver calls and stage 9 the critic calls; the critic's
    # verdict can also decide stages 5 and 8, but its spend is reported once, at its gate.
    solver_row = next(row for row in rows if row["stage"] == Stage.SOLVER.value)
    critic_row = next(row for row in rows if row["stage"] == Stage.CRITIC.value)
    solver_row["gate_usage"] = {**solver_gate, "kind": "solver"} if usage_available else None
    critic_row["gate_usage"] = {**critic_gate, "kind": "critic"} if usage_available else None
    if generation_usage is not None:
        rows[0]["gate_usage"] = {**dict(generation_usage), "kind": "generation"}
    selected = sum(1 for observation in observations if observation.status == "selected")
    reached_solver = sum(1 for observation in observations if observation.solver_attempted)
    solver_responses = sum(1 for observation in observations if observation.solver_succeeded)
    failures = [
        observation
        for observation in observations
        if observation.solver_attempted and not observation.solver_succeeded
    ]
    failure_codes: Counter[str] = Counter()
    for observation in failures:
        for code in observation.effective_codes:
            if classify_code(code) is Stage.SOLVER:
                failure_codes[code] += 1
    skipped_precheck = sum(
        1
        for observation in observations
        if not observation.solver_attempted and observation.deciding_stage() in PRECHECK_STAGES
    )
    precheck_breakdown = {
        stage.value: decision[stage] for stage in STAGE_ORDER if stage in PRECHECK_STAGES and decision[stage]
    }
    summary = {
        "config": config,
        "candidates": len(observations),
        "selected": selected,
        "rejected": len(observations) - selected,
        "decided": resolved,
        "unclassified_candidates": len(observations) - selected - resolved,
        "skipped_before_solver": skipped_precheck,
        "reached_solver_gate": reached_solver,
        "solver_responses": solver_responses,
        "solver_failures": len(failures),
        "solver_failure_codes": dict(sorted(failure_codes.items())),
        "reached_critic_gate": sum(1 for observation in observations if observation.critic_attempted),
        "precheck_rejections": precheck_breakdown,
        "unclassified_codes": dict(sorted(unclassified.items())),
        "usage_available": usage_available,
        "selected_cost_usd": round(
            sum(observation.usage()["cost_usd"] for observation in observations if observation.status == "selected"),
            6,
        ),
    }
    return {
        "config": config,
        "stage_order": [stage.value for stage in STAGE_ORDER],
        "stages": rows,
        "summary": summary,
    }


def funnel_stats(
    candidates: Iterable[Mapping[str, Any]],
    *,
    config: str = "",
    generation_usage: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convenience wrapper: build the funnel straight from candidate artifact records."""
    observations = [CandidateObservation.from_candidate(record, config=config) for record in candidates]
    return build_funnel(observations, config=config, generation_usage=generation_usage)


def recovery_by_code(
    observations: Sequence[CandidateObservation],
) -> list[dict[str, Any]]:
    """Recovery potential of every rejection code observed, most frequent first."""
    counts: Counter[str] = Counter()
    deciding: Counter[str] = Counter()
    for observation in observations:
        stage = observation.deciding_stage()
        for code in observation.effective_codes:
            counts[code] += 1
            if stage is not None and classify_code(code) == stage:
                deciding[code] += 1
    rows: list[dict[str, Any]] = []
    for code, count in counts.most_common():
        recovery = recoverability(code)
        stage = classify_code(code)
        rows.append(
            {
                "code": code,
                "stage": None if stage is None else stage.value,
                "count": count,
                "deciding_count": deciding[code],
                "recoverable": recovery.recoverable,
                "action": recovery.action,
                "wording_repairable": recovery.wording_repairable,
                "known": recovery.known,
            }
        )
    return rows
