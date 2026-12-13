"""Bounded one-shot repair for recoverable VLM candidate rejections.

A rejected candidate may be repaired once when its defect is Thai wording, ambiguous
phrasing, an answer type/normalization mismatch or a declared difficulty label: those
change without changing the image's visual claim or the question's ground truth.
Visual-claim, reference and solver-agreement failures are refused instead. The repaired
question is re-solved and re-criticised by the caller; this module only edits, validates
and records the one attempt, and never re-verifies it itself.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

from ..rewards.normalization import answers_equal
from ..schemas import DifficultyBand, SymbolicAnswer, VlmCall
from ..schemas.codec import encode
from .answer_contract import answer_contract_report, natural_answer_roundtrip, normalize_answer_contract
from .calls import call_info
from .contracts import (
    SUPPORTED_ANSWER_TYPES,
    StructuredVisionClient,
    VisionProviderError,
    VisionRequest,
    VlmOutputError,
    VlmQuestion,
    ensure_thai_surface,
    loads_provider_json,
)
from .difficulty_policy import assess_difficulty

logger = logging.getLogger(__name__)

#: Version of the repair policy and its prompt asset; bump when either changes.
REPAIR_PROMPT_VERSION = "vlm-repair/1.0"
#: A candidate is repaired at most once; the caller re-solves and re-criticises it after.
MAX_REPAIR_ATTEMPTS = 1
#: Project root (this file is thai_spatial/vlm/repair.py).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPAIR_PROMPT_PATH = _PROJECT_ROOT / "prompts" / "vlm_repair.md"

#: Editable fields in provenance order: wording, answer shape, reasoning, difficulty label.
EDITABLE_FIELDS: tuple[str, ...] = (
    "question_th",
    "answer_th",
    "answer_symbolic",
    "reasoning_th",
    "difficulty_band",
)
#: Rejection reasons `parse_repair_response` reports; stable, machine-readable names.
INVALID_PAYLOAD = "repair:invalid_payload"
FIELD_NOT_EDITABLE = "repair:field_not_editable"
INVALID_QUESTION = "repair:invalid_question"
NO_CHANGE = "repair:no_change"
GROUND_TRUTH_CHANGED = "repair:ground_truth_changed"
ANSWER_NOT_CANONICAL = "repair:answer_not_canonical"
ANSWER_CONTRACT_FAILED = "repair:answer_contract_failed"
DIFFICULTY_LABEL_UNSUPPORTED = "repair:difficulty_label_unsupported"
REPAIR_REJECTION_CODES: tuple[str, ...] = (
    INVALID_PAYLOAD,
    FIELD_NOT_EDITABLE,
    INVALID_QUESTION,
    NO_CHANGE,
    GROUND_TRUTH_CHANGED,
    ANSWER_NOT_CANONICAL,
    ANSWER_CONTRACT_FAILED,
    DIFFICULTY_LABEL_UNSUPPORTED,
)

#: Pipeline code families that prefix a base code; a bare and a prefixed code classify alike.
_CODE_PREFIXES: tuple[str, ...] = ("answer_contract:", "difficulty:", "skill:", "critic:")
#: Aggregate codes that summarize detail codes recorded elsewhere (`critic_rejected` is
#: appended whenever the critic's overall verdict fails). They are ignored when at least
#: one detailed code is supplied and block the repair on their own, because the reason
#: behind an aggregate code is never known.
CONTAINER_CODES: frozenset[str] = frozenset({"critic_rejected", "not_selected"})

#: Rejection codes a bounded repair may target. Each names a defect of the Thai surface,
#: the phrasing, the answer's canonical shape or the declared label, never of the claim.
RECOVERABLE_CODES: frozenset[str] = frozenset(
    {
        # Thai wording, classifier and language gate.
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
        # Ambiguity phrasing: one clearer wording removes the second reading.
        "ambiguity",
        "ambiguous_question",
        "ambiguous_wording",
        "ambiguous_reference",
        "critic_ambiguity",
        "solver_ambiguity",
        "secondary_solver_ambiguity",
        "solver_low_confidence",
        "secondary_solver_low_confidence",
        # Answer-contract type and normalization mismatches the canonical form can settle.
        "answer_type_mismatch",
        "answer_type_undetermined",
        "answer_th_needs_canonicalization",
        "answer_th_not_normalizable",
        "answer_th_contradicts_symbolic",
        "label_answer_names_comparator",
        "comparison_axis_without_direction_ontology",
        "label_answer_is_reasoning",
        "count_answer_approximate_or_range",
        "answer_adds_absent_constraint",
        "ordered_answer_without_order_cue",
        # A solver that could not match the type is a comparison/normalization mismatch.
        "solver_unverified",
        "secondary_solver_unverified",
        # Declared difficulty label that the unchanged operation chain does not support.
        "band_inflated",
        "band_understated",
        "perceptual_only_inflation",
        "difficulty_operation_mismatch",
        "difficulty_label_mismatch",
        "spatial_difficulty",
    }
)

#: Rejection codes no wording edit can fix; the candidate is dropped instead of repaired.
NON_RECOVERABLE_CODES: frozenset[str] = frozenset(
    {
        # Unsupported visual claim, absent object, invented culture or leaked answer.
        "answer_leakage",
        "answer_leaked",
        "unsupported_visual_claim",
        "visual_claim_unsupported",
        "absent_object",
        "object_not_visible",
        "invented_object",
        "missing_grounded_labels",
        "grounding_failed",
        "invented_culture",
        "cultural_grounding",
        "not_spatial",
        "meaningless_question",
        "meaningfulness",
        "commonsense_comparison",
        "apparent_size_overclaim",
        "missing_grounded_references",
        # Wrong ground truth or a truth the question cannot carry.
        "wrong_ground_truth",
        "ground_truth_mismatch",
        "answer_contradicts_truth",
        "solver_disagreement",
        "secondary_solver_disagreement",
        "compound_question",
        "ordered_answer_for_single_entity_question",
        "ordered_item_not_named_in_question",
        "ordered_answer_too_short",
        # Entity/reference disagreement (the question and answer name different objects).
        "entity_reference_disagreement",
        "reference_disagreement",
        "reference_mismatch",
        "missing_reference",
        "extra_reference",
        "attribute_disagreement",
        "unresolved_intermediate_reference",
        # Deterministic geometry or an unsupported reference frame.
        "exact_geometry_mismatch",
        "exact_geometry_unverified",
        "object_frame_without_reference",
        # Structural claim: the operation chain is what the question asks and cannot change.
        "missing_operation_steps",
        "recognition_only",
        "recognition_only_chain",
        "existence_question",
        "unconstrained_counting",
        "tautological",
        "trivial_aggregation",
        "trivial_relation",
        "single_constraint_relabeled",
        "redundant_constraints",
        "non_depth_ordering",
        "unsupported_viewpoint",
        "camera_disclaimer_not_transform",
        "insufficient_reference_hops",
        "count_without_spatial_filter",
        "count_not_uniquely_readable",
        "unstable_order_evidence",
        "perspective_not_relative_position",
        "answer_type_not_supported",
        "insufficient_meaningful_operations",
        "insufficient_dependency_depth",
        "missing_required_primitives",
        "missing_required_any_primitives",
        "skill_not_supported_by_any_requested",
        "skill_not_requested",
        # Stage or infrastructure failure; not a defect of the question text.
        "generation_failed",
        "critic_failed",
        "critic_missing",
        "solver_failed",
        "secondary_solver_failed",
        "record_invalid",
    }
)


class RepairStatus(StrEnum):
    """Where one candidate's bounded repair ended."""

    SKIPPED = "skipped"
    APPLIED = "applied"
    REVERTED = "reverted"


class RepairBoundError(ValueError):
    """A candidate was offered a second repair although its one attempt is recorded."""


@dataclass(frozen=True, kw_only=True)
class RepairDecision:
    """Whether the recorded rejection codes permit one bounded repair."""

    codes: tuple[str, ...]
    recoverable: bool
    recoverable_codes: tuple[str, ...]
    blocking_codes: tuple[str, ...]
    unknown_codes: tuple[str, ...]
    reason: str

    def __post_init__(self) -> None:
        if not self.reason.strip():
            raise ValueError("a repair decision needs a reason")
        expected = bool(self.recoverable_codes) and not self.blocking_codes and not self.unknown_codes
        if self.recoverable is not expected:
            raise ValueError("RepairDecision.recoverable disagrees with its code groups")

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe decision the pipeline records on a candidate."""
        return {
            "codes": list(self.codes),
            "recoverable": self.recoverable,
            "recoverable_codes": list(self.recoverable_codes),
            "blocking_codes": list(self.blocking_codes),
            "unknown_codes": list(self.unknown_codes),
            "reason": self.reason,
        }


@dataclass(frozen=True, kw_only=True)
class RepairParseResult:
    """One validated repair payload: the repaired question or the reason it was reverted."""

    accepted: bool
    question: VlmQuestion | None = None
    changed_fields: tuple[str, ...] = ()
    rejection_codes: tuple[str, ...] = ()
    reason: str = ""

    def __post_init__(self) -> None:
        if self.accepted:
            if self.question is None or not self.changed_fields or self.rejection_codes:
                raise ValueError("an accepted repair carries the repaired question and its changed fields")
        elif self.question is not None or not self.rejection_codes or not self.reason.strip():
            raise ValueError("a rejected repair carries rejection codes and no repaired question")

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe parse outcome for a candidate artifact."""
        return {
            "accepted": self.accepted,
            "question": None if self.question is None else encode(self.question),
            "changed_fields": list(self.changed_fields),
            "rejection_codes": list(self.rejection_codes),
            "reason": self.reason,
        }


@dataclass(frozen=True, kw_only=True)
class RepairRecord:
    """Provenance of one candidate's bounded repair: both versions, attempt and outcome."""

    original: VlmQuestion
    decision: RepairDecision
    status: RepairStatus = RepairStatus.SKIPPED
    attempt: int = 0
    repaired: VlmQuestion | None = None
    changed_fields: tuple[str, ...] = ()
    revert_reason: str | None = None
    prompt_version: str = REPAIR_PROMPT_VERSION
    call: VlmCall | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.attempt <= MAX_REPAIR_ATTEMPTS:
            raise ValueError(f"attempt must be within 0-{MAX_REPAIR_ATTEMPTS}, got {self.attempt}")
        if self.status is RepairStatus.SKIPPED:
            if self.attempt != 0 or self.decision.recoverable or self.repaired is not None:
                raise ValueError("a skipped repair records no attempt and no repaired question")
        elif not self.decision.recoverable or self.attempt != MAX_REPAIR_ATTEMPTS:
            raise ValueError("an attempted repair needs a recoverable decision and one used attempt")
        if self.status is RepairStatus.APPLIED and (
            self.repaired is None or not self.changed_fields or self.revert_reason is not None
        ):
            raise ValueError("an applied repair carries the repaired question, changed fields and no revert reason")
        if self.status is RepairStatus.REVERTED and (
            self.repaired is not None or self.changed_fields or not (self.revert_reason or "").strip()
        ):
            raise ValueError("a reverted repair keeps the original and names its revert reason")

    @property
    def applied(self) -> bool:
        """Whether the repaired question replaced the original candidate."""
        return self.status is RepairStatus.APPLIED

    @property
    def attempted(self) -> bool:
        """Whether the one repair attempt was spent (applied or reverted)."""
        return self.attempt > 0

    @property
    def rejection_codes(self) -> tuple[str, ...]:
        """The codes that motivated this repair record."""
        return self.decision.codes

    @property
    def question(self) -> VlmQuestion:
        """The candidate the caller re-verifies: the repaired version, else the original."""
        return self.repaired if self.repaired is not None else self.original

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe provenance the pipeline attaches to the accepted candidate."""
        return {
            "status": self.status.value,
            "attempt": self.attempt,
            "prompt_version": self.prompt_version,
            "rejection_codes": list(self.rejection_codes),
            "decision": self.decision.to_dict(),
            "changed_fields": list(self.changed_fields),
            "revert_reason": self.revert_reason,
            "original": encode(self.original),
            "repaired": None if self.repaired is None else encode(self.repaired),
            "call": None if self.call is None else encode(self.call),
        }


def _dedupe_codes(codes: Iterable[str]) -> tuple[str, ...]:
    ordered: list[str] = []
    for code in codes:
        if not isinstance(code, str):
            raise TypeError(f"rejection codes must be strings, got {type(code).__name__}")
        text = code.strip()
        if text and text not in ordered:
            ordered.append(text)
    return tuple(ordered)


def _base_code(code: str) -> str:
    for prefix in _CODE_PREFIXES:
        if code.startswith(prefix):
            return code[len(prefix) :]
    return code


def classify_rejection(codes: Iterable[str]) -> RepairDecision:
    """Decide whether a candidate's rejection codes permit its one bounded repair.

    Pass every code the stages produced, including the critic's detailed rejection codes
    and failed dimension names. Aggregate codes such as `critic_rejected` carry no reason
    of their own: they are ignored once a detailed code is supplied and block the repair
    when they are all that is known. A repair is allowed only when every classified code
    is recoverable; a blocking or unknown code refuses it, because an unknown defect
    cannot be assumed repairable without risking a changed claim or truth.
    """
    ordered = _dedupe_codes(codes)
    if not ordered:
        return RepairDecision(
            codes=(),
            recoverable=False,
            recoverable_codes=(),
            blocking_codes=(),
            unknown_codes=(),
            reason="no rejection codes were recorded, so there is nothing to repair",
        )
    detailed = [code for code in ordered if code not in CONTAINER_CODES]
    if not detailed:
        return RepairDecision(
            codes=ordered,
            recoverable=False,
            recoverable_codes=(),
            blocking_codes=ordered,
            unknown_codes=(),
            reason=(
                f"repair refused because {', '.join(ordered)} aggregate the detailed rejection codes; "
                "pass the critic's codes or failed dimensions so the defect can be classified"
            ),
        )
    recoverable: list[str] = []
    blocking: list[str] = []
    unknown: list[str] = []
    for code in detailed:
        base = _base_code(code)
        if base in RECOVERABLE_CODES:
            recoverable.append(code)
        elif base in NON_RECOVERABLE_CODES:
            blocking.append(code)
        else:
            unknown.append(code)
    if not blocking and not unknown:
        reason = f"repairable: {', '.join(recoverable)}"
    else:
        refused = [*blocking, *(f"{code} (unknown)" for code in unknown)]
        reason = f"repair refused because of {', '.join(refused)}"
    return RepairDecision(
        codes=ordered,
        recoverable=bool(recoverable) and not blocking and not unknown,
        recoverable_codes=tuple(recoverable),
        blocking_codes=tuple(blocking),
        unknown_codes=tuple(unknown),
        reason=reason,
    )


def load_repair_prompt(path: Path | str | None = None) -> str:
    """Read the repair prompt asset; an explicit path overrides the project default."""
    target = Path(path) if path is not None else DEFAULT_REPAIR_PROMPT_PATH
    text = target.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"repair prompt file {target} is empty")
    return text.strip()


def _finding_line(finding: object) -> str:
    """Render one recorded finding (a string, a mapping or a coded/reasoned object) as a line."""
    if isinstance(finding, str):
        return finding.strip()
    if isinstance(finding, Mapping):
        code = str(finding.get("code", "")).strip()
        detail = str(finding.get("detail") or finding.get("reason") or "").strip()
    else:
        code = str(getattr(finding, "code", "") or "").strip()
        detail = str(getattr(finding, "detail", "") or getattr(finding, "reason", "") or "").strip()
    if code and detail:
        return f"{code}: {detail}"
    return code or detail


def _finding_lines(findings: Iterable[object] | None) -> list[str]:
    lines: list[str] = []
    for finding in findings or ():
        line = _finding_line(finding)
        if line and line not in lines:
            lines.append(line)
    return lines


def _repair_context(question: VlmQuestion) -> dict[str, Any]:
    """The rejected candidate as the repair prompt shows it; claims and references included."""
    answer = question.answer_symbolic
    symbolic: dict[str, Any] = {"type": answer.type.value, "value": answer.value}
    if answer.label_th:
        symbolic["label_th"] = answer.label_th
    return {
        "question_th": question.question_th,
        "answer_th": question.answer_th,
        "answer_symbolic": symbolic,
        "task_type": question.task_type.value,
        "difficulty_band": question.difficulty_band.value,
        "reference_frame": question.reference_frame.value,
        "grounded_labels": list(question.grounded_labels),
        "visual_evidence": list(question.visual_evidence),
        "spatial_operations": list(question.spatial_operations),
        "operation_steps": [step.to_dict() for step in question.operation_steps],
        "reasoning_th": question.reasoning_th,
        "requested_skill": question.requested_skill,
        "uncertainty_flags": list(question.uncertainty_flags),
    }


def _repair_system_prompt(prompt_text: str | None = None) -> str:
    text = load_repair_prompt() if prompt_text is None else prompt_text.strip()
    if not text:
        raise ValueError("the repair system prompt must not be empty")
    return f"{text}\n\nRepair prompt version: {REPAIR_PROMPT_VERSION}."


def _repair_user_prompt(question: VlmQuestion, findings: Iterable[object] | None) -> str:
    defects = _finding_lines(findings) or ["(no detailed finding was recorded)"]
    context = json.dumps(_repair_context(question), ensure_ascii=False, sort_keys=True)
    return (
        "The candidate Thai spatial question below was rejected. Repair it with one targeted "
        "edit and return only the fields you change.\n\n"
        "Defects to fix:\n" + "\n".join(f"- {defect}" for defect in defects) + "\n\n"
        f"Candidate JSON:\n{context}\n\n"
        "Frozen by the contract and never edited: visual_evidence, spatial_operations, "
        "operation_steps, grounded_labels, reference_frame, task_type, requested_skill, "
        "uncertainty_flags. Return only one JSON object, no prose, no markdown and no code fence."
    )


def build_repair_prompt(question: VlmQuestion, findings: Iterable[object] | None = None) -> tuple[str, str]:
    """Return the (system, user) prompts for the single repair edit of `question`.

    The user prompt repeats the rejected candidate, the recorded defects and the frozen
    fields; the system prompt is the repair contract asset.
    """
    return _repair_system_prompt(), _repair_user_prompt(question, findings)


def build_repair_request(
    question: VlmQuestion,
    findings: Iterable[object] | None = None,
    *,
    image_path: str,
    model: str,
    prompt_text: str | None = None,
    max_tokens: int = 1600,
    temperature: float = 0.0,
) -> VisionRequest:
    """Build the one repair request for `question`; the image carries the visual claim."""
    if not image_path.strip():
        raise ValueError("a repair request needs the image file that carries the visual claim")
    if not model.strip():
        raise ValueError("a repair request needs the exact repair model id")
    return VisionRequest(
        model=model,
        system_prompt=_repair_system_prompt(prompt_text),
        user_prompt=_repair_user_prompt(question, findings),
        image_path=image_path,
        temperature=temperature,
        max_tokens=max_tokens,
        metadata={"stage": "repair", "task_type": question.task_type.value},
    )


def _rejected(code: str, detail: str) -> RepairParseResult:
    return RepairParseResult(accepted=False, rejection_codes=(code,), reason=f"{code}: {detail}")


def _symbolic_patch(raw: object, answer_th_patch: object, original: VlmQuestion) -> SymbolicAnswer:
    """Parse the repaired symbolic answer, injecting a LABEL surface the patch omits."""
    if not isinstance(raw, dict):
        raise VlmOutputError("field 'answer_symbolic' must be an object")
    payload = dict(raw)
    answer_type = str(payload.get("type", "")).strip().lower()
    valid = ", ".join(sorted(SUPPORTED_ANSWER_TYPES))
    if answer_type not in SUPPORTED_ANSWER_TYPES:
        raise VlmOutputError(f"answer_symbolic.type must be one of: {valid}")
    if answer_type == "label" and not payload.get("label_th"):
        natural = answer_th_patch if isinstance(answer_th_patch, str) else original.answer_th
        payload["label_th"] = natural.strip()
    try:
        answer = SymbolicAnswer.from_dict(payload)
    except (TypeError, ValueError) as error:
        raise VlmOutputError(f"malformed answer_symbolic: {error}") from error
    answer.validate()
    return answer


def _editable_changes(payload: dict[str, object], original: VlmQuestion) -> dict[str, object]:
    changes: dict[str, object] = {}
    for name in ("question_th", "answer_th", "reasoning_th"):
        if name in payload:
            value = payload[name]
            if not isinstance(value, str) or not value.strip():
                raise VlmOutputError(f"field {name!r} must be a non-empty string")
            changes[name] = value.strip()
    if "answer_symbolic" in payload:
        changes["answer_symbolic"] = _symbolic_patch(payload["answer_symbolic"], payload.get("answer_th"), original)
    if "difficulty_band" in payload:
        try:
            changes["difficulty_band"] = DifficultyBand(str(payload["difficulty_band"]).strip())
        except (TypeError, ValueError) as error:
            valid = ", ".join(member.value for member in DifficultyBand)
            raise VlmOutputError(f"field 'difficulty_band' must be one of: {valid}") from error
    return changes


def _changed_fields(original: VlmQuestion, repaired: VlmQuestion) -> tuple[str, ...]:
    return tuple(
        name for name in EDITABLE_FIELDS if encode(getattr(original, name)) != encode(getattr(repaired, name))
    )


def _truth_preserved(repaired: SymbolicAnswer, original: VlmQuestion) -> bool:
    """Whether the repaired symbolic answer still states the original truth.

    The answer contract's own canonical form counts as the same truth, so a supported
    type normalization (a comparison stored as LABEL becoming DIRECTION) is allowed; any
    other change of value or type is a changed ground truth.
    """
    if answers_equal(repaired, original.answer_symbolic):
        return True
    normalized = normalize_answer_contract(original)
    return normalized is not None and answers_equal(repaired, normalized.answer_symbolic)


def parse_repair_response(payload: object, *, original: VlmQuestion) -> RepairParseResult:
    """Validate one repair edit over `original` and refuse any claim or truth change.

    The payload is the changed-fields object the repair prompt requests. It may edit only
    `EDITABLE_FIELDS`; an edit to any frozen field is refused as a visual-claim or
    reference change. The merged record must still validate, keep the original ground
    truth, answer through the reward round-trip, satisfy the answer contract and, if the
    difficulty label changed, match the band the unchanged operation chain supports.
    """
    if not isinstance(payload, dict):
        return _rejected(INVALID_PAYLOAD, "the repair payload must be a JSON object")
    illegal = sorted(set(payload) - set(EDITABLE_FIELDS))
    if illegal:
        return _rejected(
            FIELD_NOT_EDITABLE,
            f"the repair may edit only {', '.join(EDITABLE_FIELDS)}, but the payload tries to edit "
            f"{', '.join(illegal)}; the visual claim, references and question identity are frozen",
        )
    try:
        changes = _editable_changes(payload, original)
    except (TypeError, ValueError) as error:
        return _rejected(INVALID_QUESTION, str(error))
    repaired = replace(original, **changes)
    try:
        repaired.validate()
        ensure_thai_surface(repaired.question_th, "question_th")
        ensure_thai_surface(repaired.answer_th, "answer_th", require_thai=False)
        ensure_thai_surface(repaired.reasoning_th, "reasoning_th")
    except VlmOutputError as error:
        return _rejected(INVALID_QUESTION, str(error))
    changed = _changed_fields(original, repaired)
    if not changed:
        return _rejected(NO_CHANGE, "the repair payload leaves every editable field unchanged")
    if not _truth_preserved(repaired.answer_symbolic, original):
        return _rejected(
            GROUND_TRUTH_CHANGED,
            f"the repaired symbolic answer {repaired.answer_symbolic.to_dict()!r} no longer states the "
            f"original truth {original.answer_symbolic.to_dict()!r}",
        )
    roundtrip_ok, roundtrip_detail = natural_answer_roundtrip(repaired)
    if not roundtrip_ok:
        return _rejected(ANSWER_NOT_CANONICAL, roundtrip_detail)
    contract = answer_contract_report(repaired)
    if not contract["clean"]:
        failures = [finding["code"] for finding in contract["findings"] if finding.get("severity") == "error"]
        return _rejected(
            ANSWER_CONTRACT_FAILED,
            f"the repaired question still violates the answer contract: {', '.join(failures)}",
        )
    if repaired.difficulty_band is not original.difficulty_band:
        assessment = assess_difficulty(repaired)
        if assessment.blocking_codes:
            return _rejected(
                DIFFICULTY_LABEL_UNSUPPORTED,
                f"the unchanged operation chain supports difficulty {assessment.supported_band.value}, "
                f"not {repaired.difficulty_band.value} ({', '.join(assessment.blocking_codes)})",
            )
    return RepairParseResult(
        accepted=True,
        question=repaired,
        changed_fields=changed,
        reason=f"repair changed {', '.join(changed)}",
    )


def repair_candidate(
    client: StructuredVisionClient,
    *,
    image_path: str,
    model: str,
    question: VlmQuestion,
    rejection_codes: Iterable[str],
    findings: Iterable[object] | None = None,
    previous: RepairRecord | None = None,
    prompt_text: str | None = None,
    max_tokens: int = 1600,
    temperature: float = 0.0,
) -> RepairRecord:
    """Spend the candidate's one repair attempt and record what happened to it.

    A candidate whose codes are not all recoverable makes no provider call and returns a
    skipped record. A provider, JSON or validation failure reverts to the original and
    records the reason. A validated repair returns an applied record; the caller must
    re-solve and re-criticise `record.question` independently, never reuse the rejection
    that started the repair. Passing a record that already spent its attempt raises
    `RepairBoundError`.
    """
    codes = _dedupe_codes(rejection_codes)
    if previous is not None and previous.attempt >= MAX_REPAIR_ATTEMPTS:
        raise RepairBoundError(
            f"the candidate already spent its one repair attempt ({previous.status.value}); "
            "re-solve and re-criticise the repaired question instead of repairing it again"
        )
    decision = classify_rejection(codes)
    if not decision.recoverable:
        logger.info("repair skipped: %s", decision.reason)
        return RepairRecord(original=question, decision=decision)
    request = build_repair_request(
        question,
        codes if findings is None else findings,
        image_path=image_path,
        model=model,
        prompt_text=prompt_text,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    try:
        response = client.complete(request)
    except VisionProviderError as error:
        return RepairRecord(
            original=question,
            decision=decision,
            status=RepairStatus.REVERTED,
            attempt=MAX_REPAIR_ATTEMPTS,
            revert_reason=f"the repair provider call failed: {error}",
        )
    call = call_info(response, prompt_version=REPAIR_PROMPT_VERSION)
    try:
        payload = response.payload if response.payload is not None else loads_provider_json(response.text)
    except VlmOutputError as error:
        return RepairRecord(
            original=question,
            decision=decision,
            status=RepairStatus.REVERTED,
            attempt=MAX_REPAIR_ATTEMPTS,
            revert_reason=f"the repair response is not a JSON object: {error}",
            call=call,
        )
    parsed = parse_repair_response(payload, original=question)
    if not parsed.accepted:
        return RepairRecord(
            original=question,
            decision=decision,
            status=RepairStatus.REVERTED,
            attempt=MAX_REPAIR_ATTEMPTS,
            revert_reason=parsed.reason,
            call=call,
        )
    return RepairRecord(
        original=question,
        decision=decision,
        status=RepairStatus.APPLIED,
        attempt=MAX_REPAIR_ATTEMPTS,
        repaired=parsed.question,
        changed_fields=parsed.changed_fields,
        call=call,
    )
