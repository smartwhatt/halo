"""Deterministic candidate checks and per-difficulty selection for VLM-first QA.

The VLM proposes candidates; this module decides whether each candidate's reasoning
chain is really spatial, whether its difficulty matches the work it asks for, and
whether the answer leaks into the question. Selection keeps the best independently
verified candidate per difficulty tier, prefers different spatial skills across the
selected questions, and never accepts a question just because the blind solver agreed
with the generator.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ..schemas.qa import AnswerType, DifficultyBand, TaskType
from .contracts import (
    RECOGNITION_PRIMITIVES,
    SpatialPrimitive,
    VlmQuestion,
)

#: Primitives that add a constraint or dependency rather than only identifying an entity.
CONSTRAINT_PRIMITIVES = frozenset(
    {
        SpatialPrimitive.FILTER,
        SpatialPrimitive.INTERSECT,
        SpatialPrimitive.EXCLUDE,
        SpatialPrimitive.ORDER,
        SpatialPrimitive.COMPARE,
        SpatialPrimitive.TRANSFORM,
    }
)
_WHITESPACE_RE = re.compile(r"\s+")
_THAI_PUNCTUATION_RE = re.compile(r"[\s,.;:!?\"'()\[\]{}]+")
_TAUTOLOGY_SPLIT_RE = re.compile(r"หรือ")
_CAMERA_DISCLAIMER_RE = re.compile(r"เมื่อมองจาก(?:ภาพ|มุมภาพ|ด้านหน้า|มุมกล้อง)")


def normalize_thai(text: str) -> str:
    """Lower-case and strip punctuation/spacing for deterministic comparisons."""
    return _THAI_PUNCTUATION_RE.sub("", text.strip().lower())


@dataclass(kw_only=True)
class CandidateEvaluation:
    """One generated candidate with its independent checks, solver and critic results."""

    question: VlmQuestion
    solver_answer: dict[str, Any] | None = None
    solver_confidence: float = 0.0
    critic: dict[str, Any] | None = None
    crosscheck: dict[str, Any] | None = None
    agreement: str = "unverified"
    solver_call: Any = None
    critic_call: Any = None
    generator_call: Any = None
    requested_skill: str | None = None
    requested_difficulty: str | None = None
    answer_contract: dict[str, Any] | None = None
    difficulty_axes: dict[str, Any] | None = None
    verification: dict[str, Any] | None = None
    affordance: dict[str, Any] | None = None
    reference_grounding: dict[str, Any] | None = None
    repair: dict[str, Any] | None = None
    soft_quality: dict[str, Any] | None = None
    reclassified: dict[str, Any] | None = None
    skill_support: dict[str, Any] | None = None
    canonical_answer: Any = None
    symbolic_surfaces: dict[str, list[str]] = field(default_factory=dict)
    validation_decision: dict[str, Any] | None = None
    entity_resolution: dict[str, Any] | None = None
    solver_tokens_in: int = 0
    solver_tokens_out: int = 0
    solver_cost_usd: float = 0.0
    critic_tokens_in: int = 0
    critic_tokens_out: int = 0
    critic_cost_usd: float = 0.0
    rejection_codes: list[str] = field(default_factory=list)
    style_flags: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return not self.rejection_codes


def _answer_leaks(question: VlmQuestion) -> bool:
    """Whether the natural answer is literally present in the question."""
    answer = normalize_thai(question.answer_th)
    # Choice questions legitimately name the options ("left or right?"); leakage means
    # a free-form label/set answer is spelled out in the prompt.
    if question.answer_symbolic.type not in (AnswerType.LABEL, AnswerType.SET):
        return False
    if len(answer) < 2:
        return False
    question_text = normalize_thai(question.question_th)
    return answer in question_text


def _is_tautology(question: VlmQuestion) -> bool:
    parts = [normalize_thai(part) for part in _TAUTOLOGY_SPLIT_RE.split(question.question_th)]
    parts = [part for part in parts if part]
    return len(parts) >= 2 and len(set(parts)) == 1


def structural_rejections(question: VlmQuestion) -> list[str]:
    """Deterministic reasons a candidate cannot be a meaningful spatial question."""
    steps = question.operation_steps
    primitives = [step.primitive for step in steps]
    codes: list[str] = []
    if not steps:
        codes.append("missing_operation_steps")
    if question.task_type is TaskType.EXISTENCE:
        codes.append("existence_question")
    if primitives and set(primitives) <= RECOGNITION_PRIMITIVES:
        codes.append("recognition_only")
    if question.task_type is TaskType.SPATIAL_COUNTING:
        # A bare count is recognition; it needs a spatial constraint or grouping.
        allowed = {SpatialPrimitive.COUNT, SpatialPrimitive.LOCATE, SpatialPrimitive.RELATE}
        if primitives and set(primitives) <= allowed:
            codes.append("unconstrained_counting")
    if _answer_leaks(question):
        codes.append("answer_leakage")
    if _is_tautology(question):
        codes.append("tautological")
    return codes


def difficulty_rejections(question: VlmQuestion) -> list[str]:
    """Whether the declared difficulty matches the number/dependencies of operations."""
    steps = question.operation_steps
    if not steps:
        return ["missing_operation_steps"]
    primitives = [step.primitive for step in steps]
    dependent_steps = sum(1 for step in steps[1:] if step.depends_on)
    constraint_count = sum(1 for primitive in primitives if primitive in CONSTRAINT_PRIMITIVES)
    band = question.difficulty_band
    if band is DifficultyBand.EASY:
        valid = len(steps) == 1
    elif band is DifficultyBand.MEDIUM:
        valid = len(steps) >= 2 and (dependent_steps >= 1 or len(set(primitives)) >= 2)
    else:
        valid = len(steps) >= 3 and (
            dependent_steps >= 2
            or primitives.count(SpatialPrimitive.TRANSFORM) > 0
            or question.task_type is TaskType.PERSPECTIVE
            or constraint_count >= 2
        )
    return [] if valid else ["difficulty_operation_mismatch"]


def style_flags(question: VlmQuestion) -> list[str]:
    """Non-blocking style observations the critic should also see."""
    flags: list[str] = []
    if _CAMERA_DISCLAIMER_RE.search(question.question_th):
        flags.append("repeated_camera_perspective_disclaimer")
    if len(question.question_th) > 240:
        flags.append("question_too_long")
    return flags


def reasoning_depth(question: VlmQuestion) -> int:
    """Depth of the dependency chain (1 for a flat single-step operation)."""
    depth: dict[int, int] = {}
    for step in question.operation_steps:
        depth[step.step] = 1 + max((depth[parent] for parent in step.depends_on), default=0)
    return max(depth.values(), default=0)


def critic_mean(critic: dict[str, Any] | None) -> float:
    dimensions = (critic or {}).get("dimensions")
    if not isinstance(dimensions, dict) or not dimensions:
        return 0.0
    scores = [float(dimension.get("score", 0)) for dimension in dimensions.values() if isinstance(dimension, dict)]
    return sum(scores) / len(scores) if scores else 0.0


def rank_score(evaluation: CandidateEvaluation) -> float:
    """Composite preference score; solver agreement is a gate, not sufficient evidence."""
    return (
        2.0 * critic_mean(evaluation.critic)
        + 1.5 * reasoning_depth(evaluation.question)
        + 1.0 * evaluation.solver_confidence
    )


def select_candidates(evaluations: list[CandidateEvaluation], *, max_selected: int = 3) -> list[CandidateEvaluation]:
    """Pick the best accepted candidate per difficulty tier with skill diversity."""
    eligible = [evaluation for evaluation in evaluations if evaluation.accepted]
    selected: list[CandidateEvaluation] = []
    used_tasks: set[str] = set()
    for band in (DifficultyBand.EASY, DifficultyBand.MEDIUM, DifficultyBand.HARD):
        tier = [evaluation for evaluation in eligible if evaluation.question.difficulty_band is band]
        tier.sort(
            key=lambda evaluation: (
                -rank_score(evaluation) - (2.0 if evaluation.question.task_type.value in used_tasks else 0.0),
                evaluation.question.question_th,
            )
        )
        # Prefer an unused task type within the tier when it is close in score.
        if tier:
            best = tier[0]
            for candidate in tier[1:]:
                if candidate.question.task_type.value in used_tasks:
                    continue
                if rank_score(candidate) >= rank_score(best) - 1.0:
                    best = candidate
                    break
            if any(best.question.question_th == item.question.question_th for item in selected):
                continue
            selected.append(best)
            used_tasks.add(best.question.task_type.value)
        if len(selected) >= max_selected:
            break
    # Fill remaining slots with the best verified candidates across tiers instead of
    # discarding valid questions solely because another candidate already covered a band.
    selected_ids = {id(evaluation) for evaluation in selected}
    remaining = sorted(
        (evaluation for evaluation in eligible if id(evaluation) not in selected_ids),
        key=lambda evaluation: (
            -rank_score(evaluation) - (2.0 if evaluation.question.task_type.value in used_tasks else 0.0),
            evaluation.question.question_th,
        ),
    )
    for evaluation in remaining:
        if len(selected) >= max_selected:
            break
        if any(evaluation.question.question_th == item.question.question_th for item in selected):
            continue
        selected.append(evaluation)
        used_tasks.add(evaluation.question.task_type.value)
    return selected


def aggregate_stats(evaluations: list[CandidateEvaluation], selected: list[CandidateEvaluation]) -> dict[str, Any]:
    """Candidate-level statistics for a run/pilot report."""
    bands = Counter(evaluation.question.difficulty_band.value for evaluation in evaluations)
    selected_bands = Counter(evaluation.question.difficulty_band.value for evaluation in selected)
    rejection_codes = Counter(code for evaluation in evaluations for code in evaluation.rejection_codes)
    primitives = Counter(
        step.primitive.value for evaluation in selected for step in evaluation.question.operation_steps
    )
    return {
        "candidates_generated": len(evaluations),
        "candidates_selected": len(selected),
        "candidates_accepted": sum(1 for evaluation in evaluations if evaluation.accepted),
        "candidates_by_band": dict(sorted(bands.items())),
        "selected_by_band": dict(sorted(selected_bands.items())),
        "candidate_rejection_codes": dict(sorted(rejection_codes.items())),
        "selected_reasoning_primitives": dict(sorted(primitives.items())),
        "selected_task_types": dict(
            Counter(evaluation.question.task_type.value for evaluation in selected).most_common()
        ),
        "reasoning_diversity": len(primitives),
    }


def candidate_record(
    evaluation: CandidateEvaluation, *, status: str, candidate_index: int, candidate_count: int
) -> dict[str, Any]:
    """Serialize one candidate for the analysis artifact (`vlm_candidates.jsonl`)."""
    question = evaluation.question
    return {
        "candidate_index": candidate_index,
        "candidates_generated": candidate_count,
        "status": status,
        "requested_skill": evaluation.requested_skill,
        "requested_difficulty": evaluation.requested_difficulty,
        "question_th": question.question_th,
        "answer_th": question.answer_th,
        "answer_symbolic": question.answer_symbolic.to_dict(),
        "task_type": question.task_type.value,
        "difficulty_band": question.difficulty_band.value,
        "reference_frame": question.reference_frame.value,
        "reasoning_primitives": [step.primitive.value for step in question.operation_steps],
        "operation_steps": [step.to_dict() for step in question.operation_steps],
        "reasoning_depth": reasoning_depth(question),
        "visual_evidence": list(question.visual_evidence),
        "reasoning_th": question.reasoning_th,
        "grounded_labels": list(question.grounded_labels),
        "uncertainty_flags": list(question.uncertainty_flags),
        "solver_answer": evaluation.solver_answer,
        "agreement": evaluation.agreement,
        "critic": evaluation.critic,
        "crosscheck": evaluation.crosscheck,
        "answer_contract": evaluation.answer_contract,
        "difficulty_axes": evaluation.difficulty_axes,
        "verification": evaluation.verification,
        "affordance": evaluation.affordance,
        "reference_grounding": evaluation.reference_grounding,
        "repair": evaluation.repair,
        "soft_quality": evaluation.soft_quality,
        "reclassified": evaluation.reclassified,
        "skill_support": evaluation.skill_support,
        "canonical_answer": (
            evaluation.canonical_answer.to_dict() if evaluation.canonical_answer is not None else None
        ),
        "symbolic_surfaces": evaluation.symbolic_surfaces,
        "validation_decision": evaluation.validation_decision,
        "entity_resolution": evaluation.entity_resolution,
        "solver_tokens_in": evaluation.solver_tokens_in,
        "solver_tokens_out": evaluation.solver_tokens_out,
        "solver_cost_usd": evaluation.solver_cost_usd,
        "critic_tokens_in": evaluation.critic_tokens_in,
        "critic_tokens_out": evaluation.critic_tokens_out,
        "critic_cost_usd": evaluation.critic_cost_usd,
        "rejection_codes": list(evaluation.rejection_codes),
        "style_flags": list(evaluation.style_flags),
        "scores": dict(evaluation.scores),
    }
