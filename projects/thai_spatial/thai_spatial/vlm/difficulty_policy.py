"""Deterministic difficulty policy for VLM-generated Thai spatial questions.

Difficulty is scored on three independent axes: structural complexity (what the typed
operation chain makes the solver compute), perceptual difficulty (how hard the visual
evidence is to read) and empirical-policy difficulty (how often a policy actually solved
it). Entity identification (LOCATE) never counts as a reasoning hop and perceptual or
vocabulary difficulty never raises the structural band, so an inflated hard label is
rejected with a machine-readable code instead of being trusted.

The structural band is decided by explicit composition clauses, not by a score
threshold; the per-axis scores exist so curriculum mixing can calibrate against them
later. Redundant constraints (a repeated condition, a constraint implied by an earlier
stricter one) and operations that do not feed the final answer are excluded from the
count, which is what makes "hard" mean genuine composition.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from enum import StrEnum
from typing import Any

from ..schemas import DifficultyBand, RelationType, SceneGraph
from .contracts import RECOGNITION_PRIMITIVES, OperationStep, SpatialPrimitive, VlmQuestion

#: Version of the policy that produced an assessment; bump when a rule changes band.
DIFFICULTY_POLICY_VERSION = "difficulty-policy/1.0"
#: Spatial predicates that can carry reasoning difficulty; LOCATE is identification only.
MEANINGFUL_PRIMITIVES = frozenset(
    {
        SpatialPrimitive.RELATE,
        SpatialPrimitive.COMPARE,
        SpatialPrimitive.FILTER,
        SpatialPrimitive.INTERSECT,
        SpatialPrimitive.EXCLUDE,
        SpatialPrimitive.COUNT,
        SpatialPrimitive.ORDER,
        SpatialPrimitive.TRANSFORM,
    }
)
#: Primitive operations that add a constraint rather than only a relation or aggregation.
CONSTRAINT_PRIMITIVES = frozenset(
    {
        SpatialPrimitive.FILTER,
        SpatialPrimitive.INTERSECT,
        SpatialPrimitive.EXCLUDE,
        SpatialPrimitive.COMPARE,
        SpatialPrimitive.ORDER,
        SpatialPrimitive.TRANSFORM,
    }
)
#: Primitives whose input must be produced by an earlier operation to be meaningful.
INPUT_REQUIRING_PRIMITIVES = frozenset({SpatialPrimitive.COUNT, SpatialPrimitive.INTERSECT, SpatialPrimitive.EXCLUDE})
#: Relational primitives; a dependent one is a resolved multi-hop reference.
RELATIONAL_PRIMITIVES = frozenset({SpatialPrimitive.RELATE, SpatialPrimitive.COMPARE})
_LOGIC_PRIMITIVES = frozenset({SpatialPrimitive.INTERSECT, SpatialPrimitive.EXCLUDE})
#: Primitives whose condition text can imply another constraint of the same primitive.
_CONDITION_PRIMITIVES = frozenset({SpatialPrimitive.FILTER, SpatialPrimitive.EXCLUDE, SpatialPrimitive.INTERSECT})
_OCCLUSION_RELATIONS = frozenset({RelationType.OCCLUDED_BY, RelationType.OCCLUDES})
_OCCLUSION_CONFIDENCE = 0.5
#: Minimum normalized length of a condition fragment before substring implication counts.
_MIN_CONDITION_CHARS = 4
_CONDITION_PUNCTUATION_RE = re.compile(r"[\s,.;:!?\"'()\[\]{}<>|]+")
_BAND_ORDER = {DifficultyBand.EASY: 0, DifficultyBand.MEDIUM: 1, DifficultyBand.HARD: 2}


class DifficultyAxis(StrEnum):
    """Which of the three independent difficulty axes an assessment reports."""

    STRUCTURAL = "structural"
    PERCEPTUAL = "perceptual"
    EMPIRICAL_POLICY = "empirical_policy"


class ViolationCode(StrEnum):
    """Stable machine-readable reasons a question's declared difficulty is suspect."""

    MISSING_OPERATION_STEPS = "missing_operation_steps"
    RECOGNITION_ONLY_CHAIN = "recognition_only_chain"
    TRIVIAL_AGGREGATION = "trivial_aggregation"
    REDUNDANT_CONSTRAINT = "redundant_constraint"
    CONSTRAINT_IMPLIED_BY_OTHER = "constraint_implied_by_other"
    UNUSED_OPERATION = "unused_operation"
    TRANSFORM_WITHOUT_DEPENDENCY = "transform_without_dependency"
    BAND_INFLATED = "band_inflated"
    BAND_UNDERSTATED = "band_understated"
    PERCEPTUAL_ONLY_INFLATION = "perceptual_only_inflation"


#: Codes that make the declared difficulty label unsupported (everything else is a
#: diagnostic note about how the structural count was reduced).
BLOCKING_CODES = frozenset(
    {
        ViolationCode.MISSING_OPERATION_STEPS,
        ViolationCode.BAND_INFLATED,
        ViolationCode.BAND_UNDERSTATED,
    }
)


@dataclass(frozen=True, kw_only=True)
class DifficultyPolicy:
    """Configurable thresholds and axis weights for the difficulty assessment.

    The structural thresholds are composition clauses, so raising one can only make a
    band harder to earn. Perceptual and empirical cut-offs are score thresholds in
    [0, 1] and are used for their own axis only; neither can raise the structural band.
    """

    version: str = DIFFICULTY_POLICY_VERSION
    #: Structural clauses (counts after redundant and unused operations are removed).
    medium_min_meaningful_operations: int = 2
    medium_min_dependency_depth: int = 2
    hard_min_meaningful_operations: int = 3
    hard_min_dependency_depth: int = 2
    hard_min_constraint_operations: int = 2
    #: Structural axis weights for its reported score.
    structural_operations_weight: float = 0.35
    structural_dependency_weight: float = 0.30
    structural_constraint_weight: float = 0.25
    structural_transform_weight: float = 0.10
    #: Perceptual axis: how hard the visual evidence is to read.
    perceptual_confidence_weight: float = 0.30
    perceptual_small_object_weight: float = 0.20
    perceptual_occlusion_weight: float = 0.20
    perceptual_crowding_weight: float = 0.10
    perceptual_uncertainty_weight: float = 0.10
    perceptual_depth_weight: float = 0.10
    perceptual_small_object_area_floor: float = 0.02
    perceptual_crowding_at_saturation: int = 4
    perceptual_uncertainty_at_saturation: int = 3
    perceptual_depth_layers_at_saturation: int = 3
    perceptual_easy_max: float = 0.34
    perceptual_medium_max: float = 0.66
    #: Empirical-policy axis: smoothed rollout success rate (higher success is easier).
    empirical_prior_strength: float = 5.0
    empirical_prior_easy_success: float = 0.85
    empirical_prior_medium_success: float = 0.60
    empirical_prior_hard_success: float = 0.35
    empirical_easy_min_success: float = 0.80
    empirical_medium_min_success: float = 0.55

    def __post_init__(self) -> None:
        if not self.version.strip():
            raise ValueError("difficulty policy version must be non-empty")
        if self.medium_min_meaningful_operations < 2:
            raise ValueError("medium_min_meaningful_operations must be at least 2")
        if self.hard_min_meaningful_operations < self.medium_min_meaningful_operations:
            raise ValueError("hard_min_meaningful_operations must not be below the medium minimum")
        if not 1 <= self.medium_min_dependency_depth <= self.hard_min_dependency_depth:
            raise ValueError("dependency-depth minimums must satisfy 1 <= medium <= hard")
        if self.hard_min_constraint_operations < 2:
            raise ValueError("hard_min_constraint_operations must be at least 2")
        for name in (
            "structural_operations_weight",
            "structural_dependency_weight",
            "structural_constraint_weight",
            "structural_transform_weight",
            "perceptual_confidence_weight",
            "perceptual_small_object_weight",
            "perceptual_occlusion_weight",
            "perceptual_crowding_weight",
            "perceptual_uncertainty_weight",
            "perceptual_depth_weight",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"difficulty policy weight {name} must be non-negative")
        if not 0.0 < self.perceptual_easy_max < self.perceptual_medium_max < 1.0:
            raise ValueError("perceptual band cut-offs must be increasing inside (0, 1)")
        if not 0.0 < self.perceptual_small_object_area_floor <= 1.0:
            raise ValueError("perceptual_small_object_area_floor must be inside (0, 1]")
        for name in (
            "perceptual_crowding_at_saturation",
            "perceptual_uncertainty_at_saturation",
            "perceptual_depth_layers_at_saturation",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"difficulty policy saturation {name} must be at least 1")
        if self.empirical_prior_strength <= 0.0:
            raise ValueError("empirical_prior_strength must be positive")
        for name in (
            "empirical_prior_easy_success",
            "empirical_prior_medium_success",
            "empirical_prior_hard_success",
            "empirical_easy_min_success",
            "empirical_medium_min_success",
        ):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"difficulty policy probability {name} must be inside (0, 1)")
        if not 0.0 < self.empirical_medium_min_success < self.empirical_easy_min_success < 1.0:
            raise ValueError("empirical success cut-offs must be increasing inside (0, 1)")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> DifficultyPolicy:
        """Build a policy from YAML; an undeclared key raises instead of being ignored."""
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ValueError(f"unknown difficulty policy key(s): {unknown}")
        return cls(**mapping)


DEFAULT_DIFFICULTY_POLICY = DifficultyPolicy()


@dataclass(frozen=True, kw_only=True)
class PerceptualSignals:
    """Image-side evidence about how hard the question's objects are to read.

    Only the visual side belongs here: detection confidence, object size, occlusion,
    crowding and depth layering. Question text and long sentences are not perceptual
    difficulty and are deliberately absent.
    """

    detection_confidence_mean: float = 1.0
    min_object_area: float = 0.10
    occlusion: bool = False
    depth_layers: int = 1
    distinct_objects: int = 2
    uncertainty_flags: int = 0

    def __post_init__(self) -> None:
        if not 0.0 <= self.detection_confidence_mean <= 1.0:
            raise ValueError("PerceptualSignals.detection_confidence_mean is outside [0, 1]")
        if not 0.0 <= self.min_object_area <= 1.0:
            raise ValueError("PerceptualSignals.min_object_area is outside [0, 1]")
        if self.depth_layers < 1:
            raise ValueError("PerceptualSignals.depth_layers must be at least 1")
        if self.distinct_objects < 0:
            raise ValueError("PerceptualSignals.distinct_objects must be non-negative")
        if self.uncertainty_flags < 0:
            raise ValueError("PerceptualSignals.uncertainty_flags must be non-negative")

    @classmethod
    def from_scene_graph(
        cls,
        scene_graph: SceneGraph,
        *,
        grounded_labels: Sequence[str] = (),
        uncertainty_flags: int = 0,
    ) -> PerceptualSignals:
        """Derive signals from an annotated scene graph, focusing on the question's objects."""
        matched = [scene_object for label in grounded_labels for scene_object in scene_graph.objects_by_label(label)]
        if not matched:
            matched = list(scene_graph.objects)
        matched_ids = {scene_object.object_id for scene_object in matched}
        confidence = (
            sum(scene_object.confidence for scene_object in matched) / len(matched)
            if matched
            else scene_graph.confidence
        )
        occlusion = any(
            relation.predicate in _OCCLUSION_RELATIONS
            and relation.confidence >= _OCCLUSION_CONFIDENCE
            and (not matched_ids or matched_ids & {relation.subject_id, relation.object_id})
            for relation in scene_graph.relations
        )
        return cls(
            detection_confidence_mean=confidence,
            min_object_area=min((scene_object.area for scene_object in matched), default=0.10),
            occlusion=occlusion,
            depth_layers=max(1, len(scene_graph.depth_layers)),
            distinct_objects=len(scene_graph.objects),
            uncertainty_flags=uncertainty_flags,
        )


@dataclass(frozen=True, kw_only=True)
class EmpiricalObservation:
    """Rollout evidence for the empirical-policy axis: attempts and successful solves."""

    attempts: int = 0
    successes: int = 0

    def __post_init__(self) -> None:
        if self.attempts < 0:
            raise ValueError("EmpiricalObservation.attempts must be non-negative")
        if not 0 <= self.successes <= self.attempts:
            raise ValueError("EmpiricalObservation.successes must be within [0, attempts]")


@dataclass(frozen=True, kw_only=True)
class OperationAnalysis:
    """Deterministic reading of one question's typed operation chain.

    Counts are computed after redundant conditions are dropped, and operations that do
    not feed the final step are reported separately rather than counted. `LOCATE` steps
    appear only in `recognition_steps`; they never appear in `meaningful_primitives`.
    """

    steps: int
    terminal_step: int | None
    meaningful_steps: tuple[int, ...]
    recognition_steps: tuple[int, ...]
    redundant_steps: tuple[int, ...]
    implied_steps: tuple[int, ...]
    trivial_steps: tuple[int, ...]
    unused_steps: tuple[int, ...]
    meaningful_primitives: tuple[SpatialPrimitive, ...]
    meaningful_operations: int
    dependent_operations: int
    constraint_operations: int
    logical_operations: int
    aggregation_operations: int
    relational_operations: int
    chain_depth: int
    meaningful_depth: int
    transform_with_dependencies: bool

    def to_record(self) -> dict[str, Any]:
        """Serialize for candidate provenance (`difficulty_axes`)."""
        return {
            "steps": self.steps,
            "terminal_step": self.terminal_step,
            "meaningful_steps": list(self.meaningful_steps),
            "recognition_steps": list(self.recognition_steps),
            "redundant_steps": list(self.redundant_steps),
            "implied_steps": list(self.implied_steps),
            "trivial_steps": list(self.trivial_steps),
            "unused_steps": list(self.unused_steps),
            "meaningful_primitives": [primitive.value for primitive in self.meaningful_primitives],
            "meaningful_operations": self.meaningful_operations,
            "dependent_operations": self.dependent_operations,
            "constraint_operations": self.constraint_operations,
            "logical_operations": self.logical_operations,
            "aggregation_operations": self.aggregation_operations,
            "relational_operations": self.relational_operations,
            "chain_depth": self.chain_depth,
            "meaningful_depth": self.meaningful_depth,
            "transform_with_dependencies": self.transform_with_dependencies,
        }


@dataclass(frozen=True, kw_only=True)
class AxisDifficulty:
    """One difficulty axis: its score, band, and why the band was chosen."""

    axis: DifficultyAxis
    score: float
    band: DifficultyBand
    justification: str
    features: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0:
            raise ValueError("AxisDifficulty.score is outside [0, 1]")
        if not self.justification.strip():
            raise ValueError("AxisDifficulty.justification must be non-empty")

    def feature(self, name: str) -> float:
        """Read one reported feature value; an unknown name raises."""
        for feature_name, value in self.features:
            if feature_name == name:
                return value
        raise KeyError(name)

    def to_record(self) -> dict[str, Any]:
        return {
            "axis": self.axis.value,
            "score": round(self.score, 6),
            "band": self.band.value,
            "justification": self.justification,
            "features": {name: round(value, 6) for name, value in self.features},
        }


@dataclass(frozen=True, kw_only=True)
class DifficultyViolation:
    """One stable reason the declared band or the chain composition is suspect."""

    code: ViolationCode
    axis: DifficultyAxis
    detail: str
    step: int | None = None

    def to_record(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "axis": self.axis.value,
            "detail": self.detail,
            "step": self.step,
        }


@dataclass(frozen=True, kw_only=True)
class DifficultyAssessment:
    """Three-axis difficulty assessment of one candidate question.

    `supported_band` is the band the structural chain earns; it, not the declared band,
    is what a correct label must equal. `accepted` is False when the declared band is
    inflated or understated (or the chain is missing), while diagnostic codes such as
    `redundant_constraint` explain how the structural count was reduced.
    """

    policy_version: str
    declared_band: DifficultyBand
    supported_band: DifficultyBand
    structural: AxisDifficulty
    perceptual: AxisDifficulty
    empirical_policy: AxisDifficulty
    operations: OperationAnalysis
    violations: tuple[DifficultyViolation, ...]

    @property
    def codes(self) -> tuple[str, ...]:
        """Every violation code, deduplicated in report order."""
        return tuple(dict.fromkeys(violation.code.value for violation in self.violations))

    @property
    def blocking_codes(self) -> tuple[str, ...]:
        """The codes that make the declared band unsupported."""
        return tuple(
            dict.fromkeys(violation.code.value for violation in self.violations if violation.code in BLOCKING_CODES)
        )

    @property
    def accepted(self) -> bool:
        """Whether the declared band is exactly the structurally supported band."""
        return not self.blocking_codes

    def axis(self, axis: DifficultyAxis) -> AxisDifficulty:
        """Read one axis by name."""
        if axis is DifficultyAxis.STRUCTURAL:
            return self.structural
        if axis is DifficultyAxis.PERCEPTUAL:
            return self.perceptual
        return self.empirical_policy

    def to_record(self) -> dict[str, Any]:
        """Serialize for candidate/pipeline provenance; always JSON-safe."""
        return {
            "policy_version": self.policy_version,
            "declared_band": self.declared_band.value,
            "supported_band": self.supported_band.value,
            "accepted": self.accepted,
            "axes": {
                DifficultyAxis.STRUCTURAL.value: self.structural.to_record(),
                DifficultyAxis.PERCEPTUAL.value: self.perceptual.to_record(),
                DifficultyAxis.EMPIRICAL_POLICY.value: self.empirical_policy.to_record(),
            },
            "operations": self.operations.to_record(),
            "violations": [violation.to_record() for violation in self.violations],
            "codes": list(self.codes),
            "blocking_codes": list(self.blocking_codes),
        }


def _normalise_condition(text: str) -> str:
    """Lower-case and strip punctuation/spacing so repeated Thai conditions compare equal."""
    return _CONDITION_PUNCTUATION_RE.sub("", text.strip().lower())


def _condition_key(step: OperationStep) -> tuple[str, str, str]:
    return (
        step.primitive.value,
        _normalise_condition(step.target),
        _normalise_condition(step.detail),
    )


def dependency_ancestors(question: VlmQuestion) -> dict[int, frozenset[int]]:
    """Map every operation step number to the step numbers it transitively depends on."""
    ancestors: dict[int, frozenset[int]] = {}
    for step in question.operation_steps:
        gathered: set[int] = set()
        for dependency in step.depends_on:
            gathered.add(dependency)
            gathered |= ancestors.get(dependency, frozenset())
        ancestors[step.step] = frozenset(gathered)
    return ancestors


def _redundant_conditions(question: VlmQuestion) -> dict[int, ViolationCode]:
    """Find constraints repeated verbatim or implied by an earlier stricter condition."""
    redundant: dict[int, ViolationCode] = {}
    seen: dict[tuple[str, str, str], int] = {}
    for step in question.operation_steps:
        if step.primitive in RECOGNITION_PRIMITIVES:
            continue
        key = _condition_key(step)
        if key in seen:
            redundant[step.step] = ViolationCode.REDUNDANT_CONSTRAINT
        else:
            seen[key] = step.step
    for step in question.operation_steps:
        if step.primitive is SpatialPrimitive.INTERSECT and not step.detail.strip() and len(step.depends_on) <= 1:
            redundant.setdefault(step.step, ViolationCode.CONSTRAINT_IMPLIED_BY_OTHER)
    conditions = [
        step
        for step in question.operation_steps
        if step.primitive in _CONDITION_PRIMITIVES and step.step not in redundant
    ]
    for earlier in conditions:
        earlier_detail = _normalise_condition(earlier.detail)
        for later in conditions:
            if later.step <= earlier.step or later.step in redundant:
                continue
            if later.primitive is not earlier.primitive:
                continue
            if _normalise_condition(later.target) != _normalise_condition(earlier.target):
                continue
            later_detail = _normalise_condition(later.detail)
            if len(later_detail) < _MIN_CONDITION_CHARS or later_detail == earlier_detail:
                continue
            # An earlier, stricter condition already enforces the later, broader one.
            if later_detail in earlier_detail:
                redundant[later.step] = ViolationCode.CONSTRAINT_IMPLIED_BY_OTHER
    return redundant


def analyze_operations(question: VlmQuestion) -> OperationAnalysis:
    """Read the typed chain into the counts the difficulty clauses use.

    `LOCATE` is identification, so it never counts as a meaningful operation. `COUNT`,
    `INTERSECT` and `EXCLUDE` only count when a meaningful operation feeds them
    (an unconstrained count is a trivial aggregation), redundant conditions are dropped,
    and operations outside the final answer's dependency path are reported as unused.
    """
    steps = list(question.operation_steps)
    if not steps:
        return OperationAnalysis(
            steps=0,
            terminal_step=None,
            meaningful_steps=(),
            recognition_steps=(),
            redundant_steps=(),
            implied_steps=(),
            trivial_steps=(),
            unused_steps=(),
            meaningful_primitives=(),
            meaningful_operations=0,
            dependent_operations=0,
            constraint_operations=0,
            logical_operations=0,
            aggregation_operations=0,
            relational_operations=0,
            chain_depth=0,
            meaningful_depth=0,
            transform_with_dependencies=False,
        )
    by_number = {step.step: step for step in steps}
    ancestors = dependency_ancestors(question)
    redundant = _redundant_conditions(question)
    provisional: dict[int, bool] = {}
    for step in steps:
        if step.primitive in RECOGNITION_PRIMITIVES or step.step in redundant:
            provisional[step.step] = False
        elif step.primitive in INPUT_REQUIRING_PRIMITIVES:
            provisional[step.step] = any(provisional.get(dependency, False) for dependency in ancestors[step.step])
        else:
            provisional[step.step] = True
    terminal_step = max(by_number)
    used = ancestors[terminal_step] | {terminal_step}
    meaningful = {
        step.step
        for step in steps
        if provisional[step.step] and step.step in used and step.primitive in MEANINGFUL_PRIMITIVES
    }
    meaningful_steps = tuple(step.step for step in steps if step.step in meaningful)
    meaningful_primitives = tuple(by_number[number].primitive for number in meaningful_steps)
    recognition_steps = tuple(step.step for step in steps if step.primitive in RECOGNITION_PRIMITIVES)
    redundant_steps = tuple(
        sorted(step for step, code in redundant.items() if code is ViolationCode.REDUNDANT_CONSTRAINT)
    )
    implied_steps = tuple(
        sorted(step for step, code in redundant.items() if code is ViolationCode.CONSTRAINT_IMPLIED_BY_OTHER)
    )
    trivial_steps = tuple(
        step.step
        for step in steps
        if step.step not in redundant and step.primitive in INPUT_REQUIRING_PRIMITIVES and not provisional[step.step]
    )
    unused_steps = tuple(
        step.step
        for step in steps
        if provisional[step.step] and step.primitive in MEANINGFUL_PRIMITIVES and step.step not in used
    )
    depth_all: dict[int, int] = {}
    depth_meaningful: dict[int, int] = {}
    for step in steps:
        depth_all[step.step] = 1 + max((depth_all.get(dependency, 0) for dependency in step.depends_on), default=0)
        depth_meaningful[step.step] = max(
            (depth_meaningful.get(dependency, 0) for dependency in step.depends_on), default=0
        ) + (1 if step.step in meaningful else 0)
    dependent_operations = sum(
        1 for number in meaningful_steps if any(parent in meaningful for parent in ancestors[number])
    )
    constraint_operations = sum(1 for primitive in meaningful_primitives if primitive in CONSTRAINT_PRIMITIVES)
    transform_with_dependencies = any(
        by_number[number].primitive is SpatialPrimitive.TRANSFORM and by_number[number].depends_on
        for number in meaningful_steps
    )
    return OperationAnalysis(
        steps=len(steps),
        terminal_step=terminal_step,
        meaningful_steps=meaningful_steps,
        recognition_steps=recognition_steps,
        redundant_steps=redundant_steps,
        implied_steps=implied_steps,
        trivial_steps=trivial_steps,
        unused_steps=unused_steps,
        meaningful_primitives=meaningful_primitives,
        meaningful_operations=len(meaningful_steps),
        dependent_operations=dependent_operations,
        constraint_operations=constraint_operations,
        logical_operations=sum(1 for primitive in meaningful_primitives if primitive in _LOGIC_PRIMITIVES),
        aggregation_operations=sum(1 for primitive in meaningful_primitives if primitive is SpatialPrimitive.COUNT),
        relational_operations=sum(1 for primitive in meaningful_primitives if primitive in RELATIONAL_PRIMITIVES),
        chain_depth=max(depth_all.values()),
        meaningful_depth=max(depth_meaningful.values(), default=0),
        transform_with_dependencies=transform_with_dependencies,
    )


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _normalised(count: float, saturation: int) -> float:
    return _clamp(count / saturation)


def _weighted_mean(pairs: Sequence[tuple[float, float]]) -> float:
    total_weight = sum(weight for _, weight in pairs)
    if total_weight <= 0.0:
        raise ValueError("difficulty axis weights must sum to a positive value")
    return _clamp(sum(value * weight for value, weight in pairs) / total_weight)


def _band_from_score(score: float, easy_max: float, medium_max: float) -> DifficultyBand:
    if score <= easy_max:
        return DifficultyBand.EASY
    if score <= medium_max:
        return DifficultyBand.MEDIUM
    return DifficultyBand.HARD


def _structural_axis(analysis: OperationAnalysis, policy: DifficultyPolicy) -> AxisDifficulty:
    """Band the chain by explicit composition clauses, scoring only the reported axis."""
    hard_clauses: list[str] = []
    if (
        analysis.meaningful_operations >= policy.hard_min_meaningful_operations
        and analysis.meaningful_depth >= policy.hard_min_dependency_depth
    ):
        hard_clauses.append(
            f"{analysis.meaningful_operations} meaningful operations in a dependency chain "
            f"of meaningful depth {analysis.meaningful_depth}"
        )
    if analysis.transform_with_dependencies:
        hard_clauses.append("a perspective TRANSFORM that depends on an earlier observation")
    if analysis.constraint_operations >= policy.hard_min_constraint_operations:
        hard_clauses.append(f"{analysis.constraint_operations} non-redundant constraint operations")
    if hard_clauses:
        band = DifficultyBand.HARD
        justification = "hard: " + "; ".join(hard_clauses)
    elif (
        analysis.meaningful_operations >= policy.medium_min_meaningful_operations
        and analysis.meaningful_depth >= policy.medium_min_dependency_depth
    ):
        band = DifficultyBand.MEDIUM
        justification = (
            f"medium: {analysis.meaningful_operations} meaningful operations with dependency depth "
            f"{analysis.meaningful_depth}"
        )
    elif analysis.meaningful_operations == 0:
        band = DifficultyBand.EASY
        justification = "easy: no meaningful spatial operation; LOCATE is identification only"
    else:
        band = DifficultyBand.EASY
        justification = f"easy: {analysis.meaningful_operations} meaningful operation(s) without genuine composition"
    if analysis.redundant_steps or analysis.implied_steps:
        ignored = len(analysis.redundant_steps) + len(analysis.implied_steps)
        justification += f"; {ignored} repeated/implied constraint(s) ignored"
    if analysis.unused_steps:
        justification += f"; {len(analysis.unused_steps)} operation(s) do not feed the answer and were ignored"
    if analysis.trivial_steps:
        justification += f"; {len(analysis.trivial_steps)} aggregation(s) with no meaningful input ignored"
    primitive_names = ", ".join(primitive.value for primitive in dict.fromkeys(analysis.meaningful_primitives))
    operation_feature = _normalised(analysis.meaningful_operations, policy.hard_min_meaningful_operations + 1)
    dependency_feature = _normalised(max(0, analysis.meaningful_depth - 1), max(1, policy.hard_min_dependency_depth))
    constraint_feature = _normalised(analysis.constraint_operations, policy.hard_min_constraint_operations)
    transform_feature = 1.0 if analysis.transform_with_dependencies else 0.0
    features = (
        ("meaningful_operations", operation_feature),
        ("dependency_depth", dependency_feature),
        ("constraint_operations", constraint_feature),
        ("transform_composition", transform_feature),
        ("redundant_operations", float(len(analysis.redundant_steps) + len(analysis.implied_steps))),
        ("unused_operations", float(len(analysis.unused_steps))),
        ("trivial_aggregations", float(len(analysis.trivial_steps))),
        ("recognition_steps", float(len(analysis.recognition_steps))),
        ("meaningful_primitives", float(len(set(analysis.meaningful_primitives)))),
    )
    score = _weighted_mean(
        [
            (operation_feature, policy.structural_operations_weight),
            (dependency_feature, policy.structural_dependency_weight),
            (constraint_feature, policy.structural_constraint_weight),
            (transform_feature, policy.structural_transform_weight),
        ]
    )
    if primitive_names:
        justification += f" ({primitive_names})"
    return AxisDifficulty(
        axis=DifficultyAxis.STRUCTURAL,
        score=score,
        band=band,
        justification=justification,
        features=features,
    )


def _perceptual_axis(
    question: VlmQuestion, signals: PerceptualSignals | None, policy: DifficultyPolicy
) -> AxisDifficulty:
    resolved = signals or PerceptualSignals(
        distinct_objects=max(2, len(question.grounded_labels)),
        uncertainty_flags=len(question.uncertainty_flags),
    )
    confidence = 1.0 - resolved.detection_confidence_mean
    small_object = _clamp(1.0 - resolved.min_object_area / policy.perceptual_small_object_area_floor)
    occlusion = 1.0 if resolved.occlusion else 0.0
    crowding = _normalised(max(0, resolved.distinct_objects - 2), policy.perceptual_crowding_at_saturation)
    uncertainty = _normalised(resolved.uncertainty_flags, policy.perceptual_uncertainty_at_saturation)
    depth = _normalised(max(0, resolved.depth_layers - 1), policy.perceptual_depth_layers_at_saturation)
    features = (
        ("detection_uncertainty", confidence),
        ("small_object", small_object),
        ("occlusion", occlusion),
        ("crowding", crowding),
        ("uncertainty_flags", uncertainty),
        ("depth_layering", depth),
    )
    score = _weighted_mean(
        [
            (confidence, policy.perceptual_confidence_weight),
            (small_object, policy.perceptual_small_object_weight),
            (occlusion, policy.perceptual_occlusion_weight),
            (crowding, policy.perceptual_crowding_weight),
            (uncertainty, policy.perceptual_uncertainty_weight),
            (depth, policy.perceptual_depth_weight),
        ]
    )
    band = _band_from_score(score, policy.perceptual_easy_max, policy.perceptual_medium_max)
    contributions = [f"{name}={value:.2f}" for name, value in features if value > 0.0] or [
        "no visibility risk above baseline"
    ]
    justification = f"{band.value}: perceptual score {score:.2f} from " + ", ".join(contributions)
    return AxisDifficulty(
        axis=DifficultyAxis.PERCEPTUAL,
        score=score,
        band=band,
        justification=justification,
        features=features,
    )


def _prior_success(structural_band: DifficultyBand, policy: DifficultyPolicy) -> float:
    if structural_band is DifficultyBand.EASY:
        return policy.empirical_prior_easy_success
    if structural_band is DifficultyBand.MEDIUM:
        return policy.empirical_prior_medium_success
    return policy.empirical_prior_hard_success


def _empirical_axis(
    structural_band: DifficultyBand, observation: EmpiricalObservation | None, policy: DifficultyPolicy
) -> AxisDifficulty:
    observed = observation or EmpiricalObservation()
    prior = _prior_success(structural_band, policy)
    smoothed_success = (prior * policy.empirical_prior_strength + observed.successes) / (
        policy.empirical_prior_strength + observed.attempts
    )
    score = 1.0 - _clamp(smoothed_success)
    band = _band_from_score(score, 1.0 - policy.empirical_easy_min_success, 1.0 - policy.empirical_medium_min_success)
    if observed.attempts:
        justification = (
            f"{band.value}: policy solved {observed.successes}/{observed.attempts}; prior success "
            f"{prior:.2f} for structural {structural_band.value}, smoothed {smoothed_success:.2f}"
        )
    else:
        justification = (
            f"{band.value}: no rollout sample yet; prior success {prior:.2f} for structural "
            f"{structural_band.value} (not evidence)"
        )
    features = (
        ("attempts", float(observed.attempts)),
        ("successes", float(observed.successes)),
        ("prior_success", prior),
        ("smoothed_success", smoothed_success),
    )
    return AxisDifficulty(
        axis=DifficultyAxis.EMPIRICAL_POLICY,
        score=score,
        band=band,
        justification=justification,
        features=features,
    )


def _composition_violations(analysis: OperationAnalysis) -> list[DifficultyViolation]:
    violations: list[DifficultyViolation] = []
    if analysis.steps == 0:
        violations.append(
            DifficultyViolation(
                code=ViolationCode.MISSING_OPERATION_STEPS,
                axis=DifficultyAxis.STRUCTURAL,
                detail="the candidate has no typed operation chain to assess",
            )
        )
        return violations
    if not analysis.meaningful_steps and analysis.recognition_steps:
        violations.append(
            DifficultyViolation(
                code=ViolationCode.RECOGNITION_ONLY_CHAIN,
                axis=DifficultyAxis.STRUCTURAL,
                detail="every operation is entity identification (LOCATE); identification is not reasoning",
            )
        )
    for step_number in analysis.trivial_steps:
        violations.append(
            DifficultyViolation(
                code=ViolationCode.TRIVIAL_AGGREGATION,
                axis=DifficultyAxis.STRUCTURAL,
                detail="an aggregation or logical combination has no meaningful operation as its input",
                step=step_number,
            )
        )
    for step_number in analysis.redundant_steps:
        violations.append(
            DifficultyViolation(
                code=ViolationCode.REDUNDANT_CONSTRAINT,
                axis=DifficultyAxis.STRUCTURAL,
                detail="the same condition is repeated by an earlier operation",
                step=step_number,
            )
        )
    for step_number in analysis.implied_steps:
        violations.append(
            DifficultyViolation(
                code=ViolationCode.CONSTRAINT_IMPLIED_BY_OTHER,
                axis=DifficultyAxis.STRUCTURAL,
                detail="a stricter earlier condition already implies this constraint",
                step=step_number,
            )
        )
    for step_number in analysis.unused_steps:
        violations.append(
            DifficultyViolation(
                code=ViolationCode.UNUSED_OPERATION,
                axis=DifficultyAxis.STRUCTURAL,
                detail="the operation does not contribute to the final answer",
                step=step_number,
            )
        )
    return violations


def _violations(
    question: VlmQuestion,
    analysis: OperationAnalysis,
    declared_band: DifficultyBand,
    structural: AxisDifficulty,
    perceptual: AxisDifficulty,
) -> tuple[DifficultyViolation, ...]:
    violations = _composition_violations(analysis)
    for step in question.operation_steps:
        if (
            step.primitive is SpatialPrimitive.TRANSFORM
            and step.step in analysis.meaningful_steps
            and not step.depends_on
        ):
            violations.append(
                DifficultyViolation(
                    code=ViolationCode.TRANSFORM_WITHOUT_DEPENDENCY,
                    axis=DifficultyAxis.STRUCTURAL,
                    detail="a perspective TRANSFORM must consume an earlier observation to count as hard",
                    step=step.step,
                )
            )
    declared_rank = _BAND_ORDER[declared_band]
    supported_rank = _BAND_ORDER[structural.band]
    if declared_rank > supported_rank:
        violations.append(
            DifficultyViolation(
                code=ViolationCode.BAND_INFLATED,
                axis=DifficultyAxis.STRUCTURAL,
                detail=(
                    f"declared {declared_band.value} but the operation chain supports "
                    f"{structural.band.value}: {structural.justification}"
                ),
            )
        )
        if declared_band is DifficultyBand.HARD and _BAND_ORDER[perceptual.band] >= declared_rank:
            violations.append(
                DifficultyViolation(
                    code=ViolationCode.PERCEPTUAL_ONLY_INFLATION,
                    axis=DifficultyAxis.PERCEPTUAL,
                    detail="hard is declared only because the visual evidence is hard to read",
                )
            )
    elif declared_rank < supported_rank:
        violations.append(
            DifficultyViolation(
                code=ViolationCode.BAND_UNDERSTATED,
                axis=DifficultyAxis.STRUCTURAL,
                detail=(
                    f"declared {declared_band.value} but the operation chain supports "
                    f"{structural.band.value}: {structural.justification}"
                ),
            )
        )
    return tuple(violations)


def score_empirical_difficulty(
    structural_band: DifficultyBand,
    *,
    observation: EmpiricalObservation | None = None,
    policy: DifficultyPolicy | None = None,
) -> AxisDifficulty:
    """Score how hard the policy finds a structural band, from observed rollout success."""
    settings = policy or DEFAULT_DIFFICULTY_POLICY
    return _empirical_axis(structural_band, observation, settings)


def assess_difficulty(
    question: VlmQuestion,
    *,
    policy: DifficultyPolicy | None = None,
    perceptual: PerceptualSignals | None = None,
    empirical: EmpiricalObservation | None = None,
) -> DifficultyAssessment:
    """Assess one candidate on the structural, perceptual and empirical-policy axes."""
    settings = policy or DEFAULT_DIFFICULTY_POLICY
    analysis = analyze_operations(question)
    structural = _structural_axis(analysis, settings)
    perceptual_axis = _perceptual_axis(question, perceptual, settings)
    empirical_axis = _empirical_axis(structural.band, empirical, settings)
    violations = _violations(question, analysis, question.difficulty_band, structural, perceptual_axis)
    return DifficultyAssessment(
        policy_version=settings.version,
        declared_band=question.difficulty_band,
        supported_band=structural.band,
        structural=structural,
        perceptual=perceptual_axis,
        empirical_policy=empirical_axis,
        operations=analysis,
        violations=violations,
    )


def difficulty_rejections(
    question: VlmQuestion,
    *,
    policy: DifficultyPolicy | None = None,
    perceptual: PerceptualSignals | None = None,
    empirical: EmpiricalObservation | None = None,
) -> list[str]:
    """Blocking codes for one candidate: empty when the declared band is supported.

    Diagnostic codes (redundant/implied/unused operations, trivial aggregations) are
    reported by `assess_difficulty` but do not reject on their own: they reduce the
    supported band, and the band mismatch is what the pipeline rejects.
    """
    assessment = assess_difficulty(question, policy=policy, perceptual=perceptual, empirical=empirical)
    return list(assessment.blocking_codes)
