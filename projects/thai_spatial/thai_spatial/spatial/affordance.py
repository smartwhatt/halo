"""Spatial Reasoning Affordance Score: how much practice one scene graph can support.

A graph is worth generating questions from when it offers enough distinguishable
entities, depth structure, reliable and varied relations, chained (multi-hop) object
pairs, uniquely referenceable objects and visual clarity. The score is a weighted
mean of those six components; admission adds hard floors, so a sparse or ambiguous
image is rejected instead of producing degenerate questions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any

from ..data.annotation.backends import reject_unknown_keys, require_mapping, require_probability
from ..schemas import SceneGraph, SceneObject, SpatialRelation
from .relations import overlap_ratio
from .scene_graph import relation_family


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _saturate(count: int, target: int) -> float:
    """Map a non-negative count to [0, 1], reaching 1 at `target`."""
    return _clamp(count / target)


@dataclass(frozen=True)
class AffordanceWeights:
    """Component weights plus the sub-weights of the relation and clarity formulas."""

    object_diversity: float = 0.20
    depth_diversity: float = 0.15
    relation_diversity: float = 0.20
    multi_hop_diversity: float = 0.15
    reference_uniqueness: float = 0.15
    visual_clarity: float = 0.15
    relation_family: float = 0.60
    relation_count: float = 0.40
    clarity_resolution: float = 0.25
    clarity_confidence: float = 0.35
    clarity_small_objects: float = 0.20
    clarity_occlusion: float = 0.20

    def __post_init__(self) -> None:
        for weight in fields(type(self)):
            require_probability(getattr(self, weight.name), f"affordance.weights.{weight.name}")
        component_weights = (
            self.object_diversity
            + self.depth_diversity
            + self.relation_diversity
            + self.multi_hop_diversity
            + self.reference_uniqueness
            + self.visual_clarity
        )
        if component_weights <= 0.0:
            raise ValueError("affordance.weights needs a positive component weight")
        if self.relation_family + self.relation_count <= 0.0:
            raise ValueError("affordance.weights needs a positive relation sub-weight")
        clarity = self.clarity_resolution + self.clarity_confidence
        if clarity + self.clarity_small_objects + self.clarity_occlusion <= 0.0:
            raise ValueError("affordance.weights needs a positive clarity sub-weight")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> AffordanceWeights:
        """Build the weights from YAML, refusing an unknown key."""
        reject_unknown_keys(mapping, {weight.name for weight in fields(cls)}, "affordance.weights")
        return cls(**mapping)


@dataclass(frozen=True)
class AffordanceThresholds:
    """Admission cut-offs: the total score, per-component floors and minimum counts."""

    admit_total: float = 0.60
    component_floor: float = 0.30
    min_objects: int = 3
    min_relations: int = 2
    min_unique_references: int = 2

    def __post_init__(self) -> None:
        require_probability(self.admit_total, "affordance.thresholds.admit_total")
        require_probability(self.component_floor, "affordance.thresholds.component_floor")
        for name in ("min_objects", "min_relations", "min_unique_references"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"affordance.thresholds.{name} must be a non-negative integer")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> AffordanceThresholds:
        """Build the thresholds from YAML, refusing an unknown key."""
        reject_unknown_keys(mapping, {field_setting.name for field_setting in fields(cls)}, "affordance.thresholds")
        return cls(**mapping)


@dataclass(frozen=True)
class AffordanceConfig:
    """Every knob of the Spatial Reasoning Affordance Score."""

    weights: AffordanceWeights = field(default_factory=AffordanceWeights)
    thresholds: AffordanceThresholds = field(default_factory=AffordanceThresholds)
    target_labels: int = 6
    target_depth_layers: int = 3
    target_relation_families: int = 5
    target_relation_count: int = 8
    target_multi_hop_pairs: int = 6
    reliable_relation_confidence: float = 0.50
    min_object_confidence: float = 0.50
    small_object_area: float = 0.01
    occlusion_overlap_ratio: float = 0.25
    good_resolution_px: int = 1024

    def __post_init__(self) -> None:
        if not isinstance(self.weights, AffordanceWeights):
            raise ValueError("affordance.weights must be an AffordanceWeights")
        if not isinstance(self.thresholds, AffordanceThresholds):
            raise ValueError("affordance.thresholds must be an AffordanceThresholds")
        for name in (
            "target_labels",
            "target_depth_layers",
            "target_relation_families",
            "target_relation_count",
            "target_multi_hop_pairs",
            "good_resolution_px",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"affordance.{name} must be a positive integer")
        require_probability(self.reliable_relation_confidence, "affordance.reliable_relation_confidence")
        require_probability(self.min_object_confidence, "affordance.min_object_confidence")
        require_probability(self.small_object_area, "affordance.small_object_area")
        require_probability(self.occlusion_overlap_ratio, "affordance.occlusion_overlap_ratio")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> AffordanceConfig:
        """Build the score config from the `affordance` YAML section, refusing an unknown key."""
        reject_unknown_keys(mapping, {setting.name for setting in fields(cls)}, "affordance")
        payload = dict(mapping)
        if "weights" in payload:
            payload["weights"] = AffordanceWeights.from_mapping(
                require_mapping(payload["weights"], "affordance.weights")
            )
        if "thresholds" in payload:
            payload["thresholds"] = AffordanceThresholds.from_mapping(
                require_mapping(payload["thresholds"], "affordance.thresholds")
            )
        return cls(**payload)


@dataclass(frozen=True)
class AffordanceScore:
    """The six component scores, their weighted total, the admission verdict and its reasons."""

    object_diversity: float
    depth_diversity: float
    relation_diversity: float
    multi_hop_diversity: float
    reference_uniqueness: float
    visual_clarity: float
    total: float
    admit: bool
    reasons: list[str]


def _coerce_config(config: AffordanceConfig | Mapping[str, Any] | None) -> AffordanceConfig:
    if config is None:
        return AffordanceConfig()
    if isinstance(config, AffordanceConfig):
        return config
    return AffordanceConfig.from_mapping(config)


def _relation_diversity(reliable: list[SpatialRelation], settings: AffordanceConfig) -> float:
    families = {relation_family(relation.predicate) for relation in reliable}
    family_score = _saturate(len(families), settings.target_relation_families)
    count_score = _saturate(len(reliable), settings.target_relation_count)
    weights = settings.weights
    total = weights.relation_family + weights.relation_count
    return _clamp((weights.relation_family * family_score + weights.relation_count * count_score) / total)


def _multi_hop_pairs(reliable: list[SpatialRelation]) -> int:
    """Count object pairs reachable in two edges through a shared neighbour object.

    A pair that also has a direct relation still offers a multi-hop question (the
    intermediate object is a different, harder route), so no pair is excluded.
    """
    adjacency: dict[str, set[str]] = {}
    for relation in reliable:
        adjacency.setdefault(relation.subject_id, set()).add(relation.object_id)
        adjacency.setdefault(relation.object_id, set()).add(relation.subject_id)
    pairs: set[tuple[str, str]] = set()
    for neighbours in adjacency.values():
        ordered = sorted(neighbours)
        for index, first in enumerate(ordered):
            for second in ordered[index + 1 :]:
                pairs.add((first, second) if first < second else (second, first))
    return len(pairs)


def _occluded_objects(objects: list[SceneObject], threshold: float) -> int:
    """Count objects whose box overlaps another's by at least `threshold` of the smaller box."""
    overlapping: set[str] = set()
    for first in range(len(objects)):
        for second in range(first + 1, len(objects)):
            if overlap_ratio(objects[first].bbox, objects[second].bbox) >= threshold:
                overlapping.add(objects[first].object_id)
                overlapping.add(objects[second].object_id)
    return len(overlapping)


def _reference_uniqueness(objects: list[SceneObject]) -> float:
    if not objects:
        return 0.0
    unique = sum(1 for scene_object in objects if scene_object.reference is not None and scene_object.reference.unique)
    return unique / len(objects)


def _visual_clarity(graph: SceneGraph, trusted: list[SceneObject], settings: AffordanceConfig) -> float:
    weights = settings.weights
    resolution = _saturate(min(graph.image_size), settings.good_resolution_px)
    confidence = _clamp(_mean([scene_object.confidence for scene_object in trusted]))
    objects = graph.objects
    small_fraction = sum(1 for scene_object in objects if scene_object.area < settings.small_object_area)
    small_objects = 1.0 - (small_fraction / len(objects) if objects else 0.0)
    occluded = _occluded_objects(objects, settings.occlusion_overlap_ratio)
    occlusion = 1.0 - (occluded / len(objects) if objects else 0.0)
    total = (
        weights.clarity_resolution + weights.clarity_confidence + weights.clarity_small_objects
    ) + weights.clarity_occlusion
    value = (
        weights.clarity_resolution * resolution
        + weights.clarity_confidence * confidence
        + weights.clarity_small_objects * small_objects
        + weights.clarity_occlusion * occlusion
    )
    return _clamp(value / total)


def _admission_reasons(
    components: dict[str, float],
    total: float,
    trusted: list[SceneObject],
    reliable: list[SpatialRelation],
    graph: SceneGraph,
    has_depth: bool,
    settings: AffordanceConfig,
) -> list[str]:
    thresholds = settings.thresholds
    reasons: list[str] = []
    if total < thresholds.admit_total:
        reasons.append(f"total {total:.3f} is below the admit threshold {thresholds.admit_total:.3f}")
    for name, value in components.items():
        if name == "depth_diversity" and not has_depth:
            continue  # an image without depth evidence is judged on what it does offer
        if value < thresholds.component_floor:
            reasons.append(f"{name} {value:.3f} is below the component floor {thresholds.component_floor:.3f}")
    if len(trusted) < thresholds.min_objects:
        reasons.append(f"{len(trusted)} trusted objects are below the minimum {thresholds.min_objects}")
    if len(reliable) < thresholds.min_relations:
        reasons.append(f"{len(reliable)} reliable relations are below the minimum {thresholds.min_relations}")
    unique_references = sum(
        1 for scene_object in graph.objects if scene_object.reference is not None and scene_object.reference.unique
    )
    if unique_references < thresholds.min_unique_references:
        reasons.append(
            f"{unique_references} unique references are below the minimum {thresholds.min_unique_references}"
        )
    return reasons


def score_affordance(
    graph: SceneGraph,
    config: AffordanceConfig | Mapping[str, Any] | None = None,
) -> AffordanceScore:
    """Score how much spatial-reasoning practice one scene graph affords."""
    settings = _coerce_config(config)
    trusted = [
        scene_object for scene_object in graph.objects if scene_object.confidence >= settings.min_object_confidence
    ]
    reliable = [
        relation for relation in graph.relations if relation.confidence >= settings.reliable_relation_confidence
    ]
    has_depth = any(scene_object.depth is not None for scene_object in graph.objects)
    components = {
        "object_diversity": _saturate(len({scene_object.label for scene_object in trusted}), settings.target_labels),
        "depth_diversity": _saturate(len(graph.depth_layers), settings.target_depth_layers),
        "relation_diversity": _relation_diversity(reliable, settings),
        "multi_hop_diversity": _saturate(_multi_hop_pairs(reliable), settings.target_multi_hop_pairs),
        "reference_uniqueness": _reference_uniqueness(graph.objects),
        "visual_clarity": _visual_clarity(graph, trusted, settings),
    }
    weights = settings.weights
    total_weight = sum(getattr(weights, name) for name in components)
    total = _clamp(sum(components[name] * getattr(weights, name) for name in components) / total_weight)
    reasons = _admission_reasons(components, total, trusted, reliable, graph, has_depth, settings)
    return AffordanceScore(**components, total=total, admit=not reasons, reasons=reasons)
