"""Hard-versus-soft validation actions for VLM candidate rejection codes.

A code names a defect; `classify_code` maps it to an action, `decide` weighs a whole
candidate (hard reject, reclassify the kept question, score/repair, or defer for missing
evidence), `aggregate_candidates` summarises a run and `validation_metrics` scores the
validator against human labels.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from ..schemas.qa import DifficultyBand
from .contracts import VlmQuestion
from .difficulty_policy import ViolationCode, assess_difficulty
from .repair import RECOVERABLE_CODES

#: Version of the action mapping and its precedence rules; bump when either changes.
VALIDATION_POLICY_VERSION = "validation-policy/1.0"
#: Code families the pipeline prefixes onto a base defect code.
CODE_PREFIXES: tuple[str, ...] = (
    "answer_contract:",
    "difficulty:",
    "skill:",
    "reference:",
    "affordance:",
    "repair:",
)
#: Base prefix of a code that narrows an over-claimed band to what the image affords.
BAND_UNSUPPORTED_PREFIX = "band_unsupported"
#: Difficulty-policy violations that only explain how the structural count was reduced.
DIFFICULTY_DIAGNOSTIC_CODES = frozenset(
    violation.value
    for violation in ViolationCode
    if violation
    not in {
        ViolationCode.MISSING_OPERATION_STEPS,
        ViolationCode.BAND_INFLATED,
        ViolationCode.BAND_UNDERSTATED,
    }
)
#: Soft codes a bounded rewrite can remove: repair.py's recoverable codes plus the QC
#: kit's synthesized Thai-quality dimension, which names the same surface defect.
REPAIRABLE_SOFT_CODES = frozenset(RECOVERABLE_CODES) | frozenset({"critic_thai_quality"})
#: Quality-score deduction per distinct soft defect; a kept candidate may carry several.
SOFT_DEFECT_PENALTY = 0.1
#: Aggregate codes that only summarise detailed codes recorded elsewhere. They decide a
#: candidate only when they are all that is known, and fail closed in that case.
CONTAINER_CODES = frozenset({"critic_rejected", "not_selected"})
_BAND_ORDER = {DifficultyBand.EASY: 0, DifficultyBand.MEDIUM: 1, DifficultyBand.HARD: 2}


class ValidationAction(StrEnum):
    """What the validation policy does with one candidate."""

    ACCEPT = "accept"
    HARD_REJECT = "hard_reject"
    RECLASSIFY = "reclassify"
    SOFT_REPAIR = "soft_repair"
    INFORMATION = "information"


class Severity(StrEnum):
    """The seriousness of the decision a candidate's codes produced."""

    NONE = "none"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


_ACTION_SEVERITY: Mapping[ValidationAction, Severity] = {
    ValidationAction.ACCEPT: Severity.NONE,
    ValidationAction.HARD_REJECT: Severity.ERROR,
    ValidationAction.RECLASSIFY: Severity.WARNING,
    ValidationAction.SOFT_REPAIR: Severity.WARNING,
    ValidationAction.INFORMATION: Severity.INFO,
}


@dataclass(frozen=True, kw_only=True)
class CodeAction:
    """One family of rejection codes, the action it calls for and why."""

    codes: frozenset[str]
    action: ValidationAction
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe row a mapping report prints for this family."""
        return {
            "action": self.action.value,
            "severity": _ACTION_SEVERITY[self.action].value,
            "reason": self.reason,
            "codes": sorted(self.codes),
        }


_CODE_GROUPS: tuple[CodeAction, ...] = (
    CodeAction(
        action=ValidationAction.HARD_REJECT,
        reason=(
            "the claimed answer is wrong: the ground truth is contradicted or a blind solver answered differently"
        ),
        codes=frozenset(
            {
                "answer_contradicts_truth",
                "ground_truth_mismatch",
                "secondary_solver_disagreement",
                "solver_disagreement",
                "wrong_ground_truth",
            }
        ),
    ),
    CodeAction(
        action=ValidationAction.HARD_REJECT,
        reason=(
            "the question or answer claims something the image does not support "
            "(hallucination, absent object, invented culture, ungrounded reference)"
        ),
        codes=frozenset(
            {
                "absent_object",
                "apparent_size_overclaim",
                "attribute_disagreement",
                "commonsense_comparison",
                "cultural_grounding",
                "grounding_failed",
                "invented_culture",
                "invented_object",
                "meaningfulness",
                "meaningless_question",
                "missing_grounded_labels",
                "missing_grounded_references",
                "no_spatial_relation",
                "no_unique_reference",
                "not_spatial",
                "nothing_distinguishable",
                "object_not_visible",
                "unsupported_viewpoint",
                "unsupported_visual_claim",
                "visual_claim_unsupported",
            }
        ),
    ),
    CodeAction(
        action=ValidationAction.HARD_REJECT,
        reason=(
            "two plausible readings remain under the stated reference frame; ambiguity "
            "stays a hard defect even when the solvers agree"
        ),
        codes=frozenset(
            {
                "ambiguity",
                "ambiguous_question",
                "ambiguous_reference",
                "ambiguous_wording",
                "critic_ambiguity",
                "secondary_solver_ambiguity",
                "secondary_solver_low_confidence",
                "solver_ambiguity",
                "solver_low_confidence",
            }
        ),
    ),
    CodeAction(
        action=ValidationAction.HARD_REJECT,
        reason=(
            "the question and answer name different entities or references, or a "
            "reference cannot be resolved or cross-checked"
        ),
        codes=frozenset(
            {
                "attribute_mismatch",
                "crosscheck_failed",
                "entity_reference_disagreement",
                "exact_geometry_mismatch",
                "extra_reference",
                "geometry_mismatch",
                "invalid_geometry",
                "label_conflict",
                "missing_reference",
                "object_frame_without_reference",
                "reference_disagreement",
                "reference_mismatch",
                "unresolved_intermediate_reference",
            }
        ),
    ),
    CodeAction(
        action=ValidationAction.HARD_REJECT,
        reason=(
            "the answer cannot be read as an answer to the question: its type, truth or "
            "structure violates the answer contract"
        ),
        codes=frozenset(
            {
                "answer_adds_absent_constraint",
                "answer_th_contradicts_symbolic",
                "answer_th_not_normalizable",
                "answer_type_mismatch",
                "compound_question",
                "count_answer_approximate_or_range",
                "label_answer_is_reasoning",
                "label_answer_names_comparator",
                "ordered_answer_for_single_entity_question",
                "ordered_answer_without_order_cue",
                "ordered_item_not_named_in_question",
            }
        ),
    ),
    CodeAction(
        action=ValidationAction.HARD_REJECT,
        reason="the question text spells out the answer it asks for",
        codes=frozenset({"answer_leakage", "answer_leaked"}),
    ),
    CodeAction(
        action=ValidationAction.HARD_REJECT,
        reason=(
            "the question's operation chain does not exercise the spatial reasoning it "
            "declares (recognition-only, trivial, or an unmet skill structure)"
        ),
        codes=frozenset(
            {
                "answer_type_not_supported",
                "camera_disclaimer_not_transform",
                "count_not_uniquely_readable",
                "count_without_spatial_filter",
                "existence_question",
                "insufficient_dependency_depth",
                "insufficient_meaningful_operations",
                "insufficient_reference_hops",
                "missing_operation_steps",
                "missing_required_any_primitives",
                "missing_required_primitives",
                "non_depth_ordering",
                "ordered_answer_too_short",
                "perspective_not_relative_position",
                "recognition_only",
                "recognition_only_chain",
                "single_constraint_relabeled",
                "tautological",
                "tautological_combination",
                "trivial_aggregation",
                "trivial_relation",
                "unconstrained_counting",
                "unstable_order_evidence",
            }
        ),
    ),
    CodeAction(
        action=ValidationAction.HARD_REJECT,
        reason=(
            "a stage could not produce or validate the candidate (generation, schema, "
            "image, solver, critic or repair failure), or the critic rejected it without "
            "naming a repairable defect"
        ),
        codes=frozenset(
            {
                "affordance_missing",
                "critic_cultural_grounding",
                "critic_failed",
                "critic_meaningfulness",
                "critic_rejected",
                "critic_spatial_difficulty",
                "generation_failed",
                "image_affordance_rejected",
                "image_uncertain",
                "image_unsuitable",
                "overall_pass",
                "record_invalid",
                "secondary_solver_failed",
                "solver_failed",
            }
        ),
    ),
    CodeAction(
        action=ValidationAction.RECLASSIFY,
        reason=(
            "the declared difficulty band is not the band the operation chain supports; "
            "the question is kept and its band is corrected"
        ),
        codes=frozenset(
            {
                "band_inflated",
                "band_understated",
                "difficulty_label_mismatch",
                "difficulty_operation_mismatch",
            }
        ),
    ),
    CodeAction(
        action=ValidationAction.SOFT_REPAIR,
        reason=(
            "the Thai surface is unnatural, mis-classified, mixed-language or verbose; a "
            "wording rewrite can fix it without changing the claim"
        ),
        codes=frozenset(
            {
                "classifier_wording",
                "critic_thai_quality",
                "language_leak",
                "mixed_language",
                "non_thai_script",
                "question_too_long",
                "repeated_camera_perspective_disclaimer",
                "thai_quality",
                "thai_wording",
                "translationese",
                "unnatural_thai",
                "untranslated_latin",
                "wrong_classifier",
            }
        ),
    ),
    CodeAction(
        action=ValidationAction.SOFT_REPAIR,
        reason=(
            "a condition repeats or is implied by an earlier, stricter one; the question "
            "over-constrains a chain that does not need the repeated hop"
        ),
        codes=frozenset({"constraint_implied_by_other", "redundant_constraint", "redundant_constraints"}),
    ),
    CodeAction(
        action=ValidationAction.SOFT_REPAIR,
        reason=(
            "the chain carries an operation that does not feed the answer or a TRANSFORM "
            "without a dependency; it lowers the supported band but not the claim"
        ),
        codes=frozenset({"perceptual_only_inflation", "transform_without_dependency", "unused_operation"}),
    ),
    CodeAction(
        action=ValidationAction.SOFT_REPAIR,
        reason=(
            "the answer surface can be canonicalized into the contract's form, or the "
            "question has no recognised answer cue; normalization or a reword fixes it"
        ),
        codes=frozenset(
            {
                "answer_th_needs_canonicalization",
                "answer_type_undetermined",
                "comparison_axis_without_direction_ontology",
            }
        ),
    ),
    CodeAction(
        action=ValidationAction.SOFT_REPAIR,
        reason=(
            "the critic found the declared difficulty unsupported without naming a band "
            "mismatch; the question is kept and the label may be repaired"
        ),
        codes=frozenset({"spatial_difficulty"}),
    ),
    CodeAction(
        action=ValidationAction.INFORMATION,
        reason=(
            "the blind solver ran but did not confirm the answer; verification evidence is missing, not contradicted"
        ),
        codes=frozenset({"secondary_solver_unverified", "solver_unverified"}),
    ),
    CodeAction(
        action=ValidationAction.INFORMATION,
        reason="the critic verdict is missing, so the candidate has no independent assessment yet",
        codes=frozenset({"critic_missing"}),
    ),
    CodeAction(
        action=ValidationAction.INFORMATION,
        reason="the deterministic geometry check did not run, so the reference evidence is unverified",
        codes=frozenset({"exact_geometry_unverified"}),
    ),
    CodeAction(
        action=ValidationAction.INFORMATION,
        reason="selection or quota dropped the candidate; the candidate itself is neither wrong nor defective",
        codes=frozenset(
            {
                "missing_difficulty_tier",
                "not_selected",
                "skill_not_requested",
                "skill_not_supported_by_any_requested",
                "underrepresented_skill",
            }
        ),
    ),
)


def _build_action_index(groups: Sequence[CodeAction]) -> dict[str, CodeAction]:
    """Index one action family per base code; a code claimed twice raises at import."""
    index: dict[str, CodeAction] = {}
    for group in groups:
        for code in group.codes:
            if code in index:
                raise ValueError(
                    f"rejection code {code!r} is claimed by two validation actions; "
                    "give it exactly one action in the code-family table"
                )
            index[code] = group
    return index


_ACTION_INDEX = _build_action_index(_CODE_GROUPS)


@dataclass(frozen=True, kw_only=True)
class CodeClassification:
    """One rejection code resolved to the action, severity and reason it calls for."""

    code: str
    base_code: str
    action: ValidationAction
    severity: Severity
    known: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe classification."""
        return {
            "code": self.code,
            "base_code": self.base_code,
            "action": self.action.value,
            "severity": self.severity.value,
            "known": self.known,
            "reason": self.reason,
        }


def _split_family(code: str) -> tuple[str, str]:
    """Split a prefixed pipeline code into its family and its base defect code."""
    for prefix in CODE_PREFIXES:
        if code.startswith(prefix):
            return prefix.rstrip(":"), code[len(prefix) :]
    return "", code


def _classified(code: str, base: str, action: ValidationAction, reason: str) -> CodeClassification:
    return CodeClassification(
        code=code,
        base_code=base,
        action=action,
        severity=_ACTION_SEVERITY[action],
        known=True,
        reason=reason,
    )


def _unknown(code: str, base: str) -> CodeClassification:
    return CodeClassification(
        code=code,
        base_code=base,
        action=ValidationAction.HARD_REJECT,
        severity=Severity.ERROR,
        known=False,
        reason=(
            "unrecognised rejection code; fail-closed to a hard reject so an unknown "
            "defect can never pass the validation gate"
        ),
    )


def classify_code(code: str) -> CodeClassification:
    """Resolve one rejection code to its validation action, severity and reason.

    Prefixed pipeline codes resolve by their base code, so a `difficulty:` diagnostic is
    a quality note even where the bare skill code is a structural rejection. A failed
    repair, an affordance band over-claim and any unknown code have their own rule; an
    unknown code fails closed to a hard reject.
    """
    if not isinstance(code, str):
        raise TypeError(f"a rejection code must be a string, got {type(code).__name__}")
    text = code.strip()
    family, base = _split_family(text)
    if family == "repair":
        return _classified(
            text,
            base,
            ValidationAction.HARD_REJECT,
            "the one bounded repair attempt failed, so the candidate stays rejected",
        )
    if base.startswith(BAND_UNSUPPORTED_PREFIX):
        return _classified(
            text,
            base,
            ValidationAction.RECLASSIFY,
            "the image's affordance supports a lower difficulty band; keep the question and narrow the band",
        )
    if family == "difficulty" and base in DIFFICULTY_DIAGNOSTIC_CODES:
        return _classified(
            text,
            base,
            ValidationAction.SOFT_REPAIR,
            "the difficulty stage reported a composition diagnostic; it explains a reduced "
            "band but does not invalidate the question",
        )
    group = _ACTION_INDEX.get(base)
    if group is None:
        return _unknown(text, base)
    return _classified(text, base, group.action, group.reason)


def action_table() -> tuple[dict[str, Any], ...]:
    """Return the code-family to action mapping a validation report prints."""
    return tuple(group.to_dict() for group in _CODE_GROUPS)


@dataclass(frozen=True, kw_only=True)
class ReclassificationEvent:
    """A difficulty label corrected to the band the operation chain supports."""

    code: str
    declared_band: DifficultyBand | None
    supported_band: DifficultyBand

    def __post_init__(self) -> None:
        if not self.code.strip():
            raise ValueError("a reclassification event needs the code that raised it")
        if self.declared_band is not None and not isinstance(self.declared_band, DifficultyBand):
            raise ValueError("a reclassification event's declared band must be a DifficultyBand")
        if not isinstance(self.supported_band, DifficultyBand):
            raise ValueError("a reclassification event's supported band must be a DifficultyBand")

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe event a candidate record stores."""
        return {
            "code": self.code,
            "declared_band": None if self.declared_band is None else self.declared_band.value,
            "supported_band": self.supported_band.value,
        }


@dataclass(frozen=True, kw_only=True)
class ValidationDecision:
    """The validation verdict for one candidate: action, code groups, band and score."""

    action: ValidationAction
    severity: Severity
    adjusted_difficulty: DifficultyBand | None
    score: float
    repair_eligible: bool
    hard_codes: tuple[str, ...]
    reclassified: bool
    soft_codes: tuple[str, ...]
    info_codes: tuple[str, ...]
    reasons: tuple[str, ...]
    unknown_codes: tuple[str, ...] = ()
    reclassification: ReclassificationEvent | None = None
    policy_version: str = VALIDATION_POLICY_VERSION

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"ValidationDecision.score must be within [0, 1], got {self.score}")
        if self.severity is not _ACTION_SEVERITY[self.action]:
            raise ValueError("ValidationDecision.severity disagrees with its action")
        if self.action is ValidationAction.ACCEPT:
            if self.hard_codes or self.soft_codes or self.info_codes or self.reasons or self.repair_eligible:
                raise ValueError("an accepted decision carries no rejection code and no repair")
        elif not self.reasons:
            raise ValueError("a hard, reclassified, soft or unverified decision needs a reason")
        if self.action is ValidationAction.HARD_REJECT:
            if not self.hard_codes or self.repair_eligible:
                raise ValueError("a hard reject carries hard codes and is never repair-eligible")
        elif self.hard_codes:
            raise ValueError("a hard code forces a hard reject")
        if self.action is ValidationAction.SOFT_REPAIR and not self.soft_codes:
            raise ValueError("a soft-repair decision needs a soft code")
        if self.action is ValidationAction.INFORMATION and not self.info_codes:
            raise ValueError("an information decision needs an information code")
        if self.reclassified is not (self.action is ValidationAction.RECLASSIFY):
            raise ValueError("reclassified must be true exactly for a reclassify action")
        if self.reclassified:
            if self.adjusted_difficulty is None or self.reclassification is None:
                raise ValueError("a reclassification carries its event and adjusted difficulty")
        elif self.adjusted_difficulty is not None or self.reclassification is not None:
            raise ValueError("only a reclassification carries an adjusted difficulty")
        if not set(self.unknown_codes) <= set(self.hard_codes):
            raise ValueError("unknown codes fail closed into hard codes")

    @property
    def rejected(self) -> bool:
        """Whether the candidate must be dropped."""
        return self.action is ValidationAction.HARD_REJECT

    @property
    def kept(self) -> bool:
        """Whether the candidate is kept (after a relabel or a score/repair)."""
        return self.action in (ValidationAction.RECLASSIFY, ValidationAction.SOFT_REPAIR)

    @property
    def deferred(self) -> bool:
        """Whether the candidate is neither rejected nor accepted until evidence arrives."""
        return self.action is ValidationAction.INFORMATION

    @property
    def needs_evidence(self) -> bool:
        """Whether any recorded information code leaves the candidate unverified."""
        return bool(self.info_codes)

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe decision a candidate record and a report store."""
        return {
            "policy_version": self.policy_version,
            "action": self.action.value,
            "severity": self.severity.value,
            "adjusted_difficulty": (None if self.adjusted_difficulty is None else self.adjusted_difficulty.value),
            "score": round(self.score, 6),
            "repair_eligible": self.repair_eligible,
            "reclassified": self.reclassified,
            "reclassification": None if self.reclassification is None else self.reclassification.to_dict(),
            "hard_codes": list(self.hard_codes),
            "soft_codes": list(self.soft_codes),
            "info_codes": list(self.info_codes),
            "unknown_codes": list(self.unknown_codes),
            "reasons": list(self.reasons),
            "rejected": self.rejected,
            "kept": self.kept,
            "deferred": self.deferred,
            "needs_evidence": self.needs_evidence,
        }


def _normalise_codes(codes: Iterable[str]) -> tuple[str, ...]:
    """Strip and deduplicate a candidate's codes; one string is a caller mistake."""
    if isinstance(codes, str | bytes):
        raise TypeError("decide() takes an iterable of rejection codes, not one string")
    ordered: list[str] = []
    for code in codes:
        if not isinstance(code, str):
            raise TypeError(f"rejection codes must be strings, got {type(code).__name__}")
        text = code.strip()
        if text not in ordered:
            ordered.append(text)
    return tuple(ordered)


def _coerce_band(value: object, *, field: str) -> DifficultyBand:
    if isinstance(value, DifficultyBand):
        return value
    try:
        return DifficultyBand(str(value).strip())
    except ValueError as error:
        raise ValueError(f"{field} {value!r} is not a difficulty band") from error


def _nested_mapping(details: Mapping[str, Any] | None, *names: str) -> Mapping[str, Any] | None:
    if details is None:
        return None
    for name in names:
        value = details.get(name)
        if isinstance(value, Mapping):
            return value
    return None


def _declared_band(question: VlmQuestion | None, details: Mapping[str, Any] | None) -> DifficultyBand | None:
    if question is not None and getattr(question, "difficulty_band", None) is not None:
        return _coerce_band(question.difficulty_band, field="question.difficulty_band")
    if details is None:
        return None
    if details.get("declared_band") is not None:
        return _coerce_band(details["declared_band"], field="details.declared_band")
    nested = _nested_mapping(details, "difficulty_axes", "difficulty")
    if nested is not None and nested.get("declared_band") is not None:
        return _coerce_band(nested["declared_band"], field="details difficulty declared_band")
    return None


def _affordance_band(affordance: Mapping[str, Any]) -> DifficultyBand | None:
    bands = affordance.get("supported_difficulty_bands")
    if not isinstance(bands, list | tuple) or not bands:
        return None
    resolved = [_coerce_band(band, field="details.affordance supported band") for band in bands]
    return max(resolved, key=lambda band: _BAND_ORDER[band])


def _supported_band(
    question: VlmQuestion | None,
    details: Mapping[str, Any] | None,
    *,
    prefer_affordance: bool = False,
) -> DifficultyBand | None:
    """The band the evidence supports: recorded details first, then a fresh assessment.

    An affordance band over-claim is capped by the image's affordance bands, so
    `prefer_affordance` reads those before the structural difficulty record; every other
    band code reads the structural record first.
    """
    if details is not None:
        if details.get("supported_band") is not None:
            return _coerce_band(details["supported_band"], field="details.supported_band")
        nested = _nested_mapping(details, "difficulty_axes", "difficulty")
        structural = None
        if nested is not None and nested.get("supported_band") is not None:
            structural = _coerce_band(nested["supported_band"], field="details difficulty supported_band")
        affordance = _nested_mapping(details, "affordance")
        affordable = None if affordance is None else _affordance_band(affordance)
        if prefer_affordance:
            if affordable is not None:
                return affordable
            if structural is not None:
                return structural
        else:
            if structural is not None:
                return structural
            if affordable is not None:
                return affordable
    if question is not None:
        return assess_difficulty(question).supported_band
    return None


def _grouped_reason_lines(classifications: Sequence[CodeClassification]) -> dict[ValidationAction, list[str]]:
    """One line per action family a candidate's codes belong to, grouped by reason."""
    grouped: dict[ValidationAction, dict[str, list[str]]] = {
        action: {}
        for action in (
            ValidationAction.HARD_REJECT,
            ValidationAction.RECLASSIFY,
            ValidationAction.SOFT_REPAIR,
            ValidationAction.INFORMATION,
        )
    }
    for classification in classifications:
        grouped[classification.action].setdefault(classification.reason, []).append(classification.code)
    return {
        action: [f"{', '.join(codes)}: {reason}" for reason, codes in lines.items()]
        for action, lines in grouped.items()
    }


def decide(
    codes: Iterable[str],
    question: VlmQuestion | None = None,
    details: Mapping[str, Any] | None = None,
) -> ValidationDecision:
    """Decide what to do about one candidate from its recorded rejection codes.

    Hard codes reject; a difficulty-band mismatch reclassifies the kept question to the
    band the chain supports; soft codes are scored and repaired; information codes defer.
    Precedence is hard reject, then reclassify, then soft repair, then information. A band
    mismatch takes its supported band from `details` (a `supported_band` value, a
    `difficulty_axes`/`difficulty` record or an `affordance` record) or from `question`
    through the difficulty policy; without either it is deferred, never rejected. Pass the
    detailed codes behind `critic_rejected`; the aggregate carries no reason of its own.
    """
    if details is not None and not isinstance(details, Mapping):
        raise TypeError(f"details must be a mapping, got {type(details).__name__}")
    text_codes = _normalise_codes(codes)
    detailed = tuple(code for code in text_codes if code not in CONTAINER_CODES)
    classifications = tuple(classify_code(code) for code in (detailed or text_codes))
    hard = tuple(item for item in classifications if item.action is ValidationAction.HARD_REJECT)
    band = tuple(item for item in classifications if item.action is ValidationAction.RECLASSIFY)
    soft = tuple(item for item in classifications if item.action is ValidationAction.SOFT_REPAIR)
    info = tuple(item for item in classifications if item.action is ValidationAction.INFORMATION)
    lines = _grouped_reason_lines(classifications)
    reclassification: ReclassificationEvent | None = None
    deferred_band: tuple[CodeClassification, ...] = ()
    if hard:
        action = ValidationAction.HARD_REJECT
        reasons = [*lines[ValidationAction.HARD_REJECT], *lines[ValidationAction.RECLASSIFY]]
    else:
        prefer_affordance = any(item.base_code.startswith(BAND_UNSUPPORTED_PREFIX) for item in band)
        supported = _supported_band(question, details, prefer_affordance=prefer_affordance) if band else None
        if band and supported is None:
            deferred_band = band
        elif band and supported is not None:
            reclassification = ReclassificationEvent(
                code=band[0].code,
                declared_band=_declared_band(question, details),
                supported_band=supported,
            )
        if reclassification is not None:
            action = ValidationAction.RECLASSIFY
        elif soft:
            action = ValidationAction.SOFT_REPAIR
        elif info or deferred_band:
            action = ValidationAction.INFORMATION
        else:
            action = ValidationAction.ACCEPT
        reasons = []
        if reclassification is not None:
            declared = reclassification.declared_band
            declared_text = "no declared" if declared is None else f"the declared {declared.value}"
            reasons.append(
                f"{reclassification.code}: {declared_text} band is not supported and the chain "
                f"supports {reclassification.supported_band.value}; the question is kept and "
                f"reclassified to {reclassification.supported_band.value}"
            )
        elif deferred_band:
            deferred_text = ", ".join(item.code for item in deferred_band)
            reasons.append(
                f"{deferred_text}: the band mismatch has no supported-band evidence, so the "
                "candidate is deferred and not rejected"
            )
        elif band:
            reasons.extend(lines[ValidationAction.RECLASSIFY])
    reasons.extend(lines[ValidationAction.SOFT_REPAIR])
    reasons.extend(lines[ValidationAction.INFORMATION])
    if action is ValidationAction.ACCEPT:
        reasons = []
    info_codes = tuple(item.code for item in info) + tuple(item.code for item in deferred_band)
    soft_codes = tuple(item.code for item in soft)
    repair_eligible = bool(soft) and not hard and all(item.base_code in REPAIRABLE_SOFT_CODES for item in soft)
    return ValidationDecision(
        action=action,
        severity=_ACTION_SEVERITY[action],
        adjusted_difficulty=(reclassification.supported_band if reclassification is not None else None),
        score=0.0 if action is ValidationAction.HARD_REJECT else max(0.0, 1.0 - SOFT_DEFECT_PENALTY * len(soft)),
        repair_eligible=repair_eligible,
        hard_codes=tuple(item.code for item in hard),
        reclassified=reclassification is not None,
        soft_codes=soft_codes,
        info_codes=info_codes,
        reasons=tuple(reasons),
        unknown_codes=tuple(item.code for item in classifications if not item.known),
        reclassification=reclassification,
    )


def _record_details(record: Mapping[str, Any]) -> dict[str, Any]:
    """Collect the difficulty evidence a candidate artifact record carries."""
    details: dict[str, Any] = {}
    for name in ("difficulty_axes", "difficulty", "affordance"):
        value = record.get(name)
        if isinstance(value, Mapping):
            details[name] = value
    if record.get("difficulty_band") is not None:
        details["declared_band"] = record["difficulty_band"]
    return details


def aggregate_candidates(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate the validation decision of a whole candidate artifact.

    Each record is a `vlm_candidates.jsonl`-shaped row; a rejected row without codes is
    the quota drop `not_selected`. The summary counts every action and code, the band
    reclassifications and the before/after band mix, and keeps one row per candidate.
    """
    if isinstance(records, Mapping):
        raise TypeError("aggregate_candidates takes an iterable of records, not one record")
    rows: list[dict[str, Any]] = []
    action_counts: Counter[str] = Counter()
    hard_counts: Counter[str] = Counter()
    soft_counts: Counter[str] = Counter()
    info_counts: Counter[str] = Counter()
    bands_before: Counter[str] = Counter()
    bands_after: Counter[str] = Counter()
    reclassifications: list[dict[str, Any]] = []
    scores: list[float] = []
    repairable = 0
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"candidate records must be mappings, got {type(record).__name__}")
        status = str(record.get("status") or "")
        raw_codes = record.get("rejection_codes") or ()
        if isinstance(raw_codes, str):
            raise TypeError("a candidate record's rejection_codes must be a list, not one string")
        codes = tuple(str(code) for code in raw_codes if str(code).strip())
        if not codes and status == "rejected":
            codes = ("not_selected",)
        decision = decide(codes, details=_record_details(record))
        action_counts[decision.action.value] += 1
        hard_counts.update(decision.hard_codes)
        soft_counts.update(decision.soft_codes)
        info_counts.update(decision.info_codes)
        scores.append(decision.score)
        repairable += int(decision.repair_eligible)
        declared = record.get("difficulty_band")
        declared_text = "" if declared is None else str(declared)
        if declared_text:
            bands_before[declared_text] += 1
        adjusted = decision.adjusted_difficulty
        after_text = adjusted.value if adjusted is not None else declared_text
        if after_text:
            bands_after[after_text] += 1
        row: dict[str, Any] = {
            "index": index,
            "image_id": record.get("image_id"),
            "candidate_index": record.get("candidate_index"),
            "status": status,
            "codes": list(codes),
            "decision": decision.to_dict(),
        }
        if decision.reclassification is not None:
            event = {
                **decision.reclassification.to_dict(),
                "index": index,
                "image_id": record.get("image_id"),
                "candidate_index": record.get("candidate_index"),
            }
            reclassifications.append(event)
        rows.append(row)
    actions = {action.value: action_counts[action.value] for action in ValidationAction}
    return {
        "policy_version": VALIDATION_POLICY_VERSION,
        "candidates": len(rows),
        "actions": actions,
        "accepted": actions[ValidationAction.ACCEPT.value],
        "kept": actions[ValidationAction.RECLASSIFY.value] + actions[ValidationAction.SOFT_REPAIR.value],
        "rejected": actions[ValidationAction.HARD_REJECT.value],
        "deferred": actions[ValidationAction.INFORMATION.value],
        "needs_evidence": sum(1 for row in rows if row["decision"]["info_codes"]),
        "reclassified": len(reclassifications),
        "repairable": repairable,
        "score_mean": round(sum(scores) / len(scores), 6) if scores else None,
        "hard_codes": dict(sorted(hard_counts.items())),
        "soft_codes": dict(sorted(soft_counts.items())),
        "info_codes": dict(sorted(info_counts.items())),
        "bands_before": dict(sorted(bands_before.items())),
        "bands_after": dict(sorted(bands_after.items())),
        "reclassifications": reclassifications,
        "rows": rows,
    }


@dataclass(frozen=True, kw_only=True)
class ValidationMetrics:
    """Validator confusion counts and rates against human labels.

    A hard reject is the validator's positive prediction and `human_labels[i]` is True
    when a human would reject candidate i. Precision and recall score the rejections;
    `false_reject_rate` is the share of good candidates the validator rejected and
    `false_accept_rate` the share of kept candidates a human would reject. Deferred
    (information) decisions are outside the confusion matrix and counted in `deferred`.
    """

    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int
    deferred: int
    precision: float | None
    recall: float | None
    f1: float | None
    false_reject_rate: float | None
    false_accept_rate: float | None

    def __post_init__(self) -> None:
        for name in ("true_positive", "false_positive", "false_negative", "true_negative", "deferred"):
            if getattr(self, name) < 0:
                raise ValueError(f"ValidationMetrics.{name} must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe metric row a validation report prints."""

        def _rate(value: float | None) -> float | None:
            return None if value is None else round(value, 4)

        return {
            "true_positive": self.true_positive,
            "false_positive": self.false_positive,
            "false_negative": self.false_negative,
            "true_negative": self.true_negative,
            "deferred": self.deferred,
            "precision": _rate(self.precision),
            "recall": _rate(self.recall),
            "f1": _rate(self.f1),
            "false_reject_rate": _rate(self.false_reject_rate),
            "false_accept_rate": _rate(self.false_accept_rate),
        }


def validation_metrics(decisions: Sequence[ValidationDecision], human_labels: Sequence[bool]) -> ValidationMetrics:
    """Score a validator's decisions against human labels, one boolean label per decision.

    `human_labels[i]` is True when a human would reject candidate i. A hard reject is the
    positive prediction; a kept or accepted candidate is a negative one; a deferred
    decision is counted but excluded from the confusion matrix.
    """
    decisions = tuple(decisions)
    labels = tuple(human_labels)
    if len(decisions) != len(labels):
        raise ValueError(
            f"validation_metrics needs one label per decision, got {len(decisions)} decisions and {len(labels)} labels"
        )
    true_positive = false_positive = false_negative = true_negative = deferred = 0
    for decision, label in zip(decisions, labels, strict=True):
        if not isinstance(decision, ValidationDecision):
            raise TypeError(f"decisions must hold ValidationDecision values, got {type(decision).__name__}")
        if not isinstance(label, bool):
            raise TypeError(f"human labels must be booleans, got {type(label).__name__}")
        if decision.action is ValidationAction.INFORMATION:
            deferred += 1
            continue
        rejected = decision.action is ValidationAction.HARD_REJECT
        if rejected and label:
            true_positive += 1
        elif rejected:
            false_positive += 1
        elif label:
            false_negative += 1
        else:
            true_negative += 1
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else None
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else None
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    return ValidationMetrics(
        true_positive=true_positive,
        false_positive=false_positive,
        false_negative=false_negative,
        true_negative=true_negative,
        deferred=deferred,
        precision=precision,
        recall=recall,
        f1=f1,
        false_reject_rate=(
            false_positive / (false_positive + true_negative) if false_positive + true_negative else None
        ),
        false_accept_rate=(
            false_negative / (false_negative + true_negative) if false_negative + true_negative else None
        ),
    )
