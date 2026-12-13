"""Confidence-aware scene-graph construction from one backend annotation.

The builder is the single place where detections become a `SceneGraph`: it filters
and clips boxes, assigns stable object ids, attaches ordinal depth (clustered from
relative depth or taken from a calibrated pipeline's exact layer hints), derives
relations with the frozen `relations` predicates, scores how unambiguously each
object can be referenced, and records the graph confidence and flags. Metric
geometry is kept only for `exact_3d` annotations.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from datetime import UTC, datetime
from typing import Any

from ..config import content_hash
from ..data.annotation.backends import (
    BackendAnnotation,
    DetectedObject,
    reject_unknown_keys,
    require_mapping,
    require_probability,
    require_sequence,
    require_text,
)
from ..schemas import (
    AnnotationProvenance,
    BackendRun,
    DepthInfo,
    DepthLayer,
    DetectionRef,
    ImageRecord,
    ObjectReference,
    ReferenceFrame,
    RelationType,
    SceneGraph,
    SceneObject,
    SpatialRelation,
    encode,
)
from .relations import (
    RELATION_FRAMES,
    RelationThresholds,
    bbox_area,
    evaluate_relation,
    inverse_relation,
)

#: Default predicate priority: earlier predicates are kept first when relation caps bind.
_DEFAULT_RELATION_PRIORITY: tuple[RelationType, ...] = (
    RelationType.LEFT_OF,
    RelationType.RIGHT_OF,
    RelationType.ABOVE,
    RelationType.BELOW,
    RelationType.IN_FRONT_OF,
    RelationType.BEHIND,
    RelationType.INSIDE,
    RelationType.CONTAINS,
    RelationType.NEAR,
    RelationType.FAR_FROM,
    RelationType.LARGER_THAN,
    RelationType.SMALLER_THAN,
    RelationType.TOUCHING,
    RelationType.OCCLUDES,
    RelationType.OCCLUDED_BY,
    RelationType.HORIZONTALLY_ALIGNED,
    RelationType.VERTICALLY_ALIGNED,
    RelationType.SAME_DEPTH_LAYER,
    RelationType.ON_PERSONS_LEFT,
    RelationType.ON_PERSONS_RIGHT,
    RelationType.IN_FRONT_OF_PERSON,
    RelationType.BEHIND_PERSON,
)

#: Predicates whose other endpoint must be the person, so both roles of a pair are tried.
_PERSON_CENTRIC: frozenset[RelationType] = frozenset(
    {
        RelationType.ON_PERSONS_LEFT,
        RelationType.ON_PERSONS_RIGHT,
        RelationType.IN_FRONT_OF_PERSON,
        RelationType.BEHIND_PERSON,
    }
)


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _relation_type(value: Any) -> RelationType:
    try:
        return RelationType(require_text(value, "scene_graph.relations.priority[]"))
    except ValueError as exc:
        allowed = ", ".join(relation.value for relation in RelationType)
        raise ValueError(
            f"scene_graph.relations.priority names unknown relation {value!r}; allowed are {allowed}"
        ) from exc


def relation_family(predicate: RelationType) -> frozenset[RelationType]:
    """Return the predicate's inverse family; a predicate and its inverse are one family."""
    return frozenset({predicate, inverse_relation(predicate)})


@dataclass(frozen=True)
class ObjectFloors:
    """Detection floors: a box below either floor never becomes an object."""

    min_score: float = 0.30
    min_bbox_area: float = 0.0005
    max_objects: int = 64

    def __post_init__(self) -> None:
        require_probability(self.min_score, "scene_graph.objects.min_score")
        if not 0.0 <= self.min_bbox_area <= 1.0:
            raise ValueError("scene_graph.objects.min_bbox_area is outside [0, 1]")
        if isinstance(self.max_objects, bool) or not isinstance(self.max_objects, int) or self.max_objects < 1:
            raise ValueError("scene_graph.objects.max_objects must be a positive integer")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> ObjectFloors:
        """Build the object floors from YAML, refusing an unknown key."""
        reject_unknown_keys(mapping, {field.name for field in fields(cls)}, "scene_graph.objects")
        return cls(**mapping)


@dataclass(frozen=True)
class RelationSettings:
    """Relation derivation: the confidence floor, caps, predicate priority and geometry thresholds."""

    min_confidence: float = 0.50
    max_per_object: int = 10
    max_total: int = 200
    priority: tuple[RelationType, ...] = field(default_factory=lambda: _DEFAULT_RELATION_PRIORITY)
    thresholds: RelationThresholds = field(default_factory=RelationThresholds)

    def __post_init__(self) -> None:
        require_probability(self.min_confidence, "scene_graph.relations.min_confidence")
        for name in ("max_per_object", "max_total"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"scene_graph.relations.{name} must be a non-negative integer")
        if not isinstance(self.priority, tuple) or not self.priority:
            raise ValueError("scene_graph.relations.priority must list at least one predicate")
        if len(set(self.priority)) != len(self.priority):
            raise ValueError("scene_graph.relations.priority repeats a predicate")
        if not isinstance(self.thresholds, RelationThresholds):
            raise ValueError("scene_graph.relations.thresholds must be RelationThresholds")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> RelationSettings:
        """Build relation settings from YAML, refusing an unknown key."""
        reject_unknown_keys(mapping, {field.name for field in fields(cls)}, "scene_graph.relations")
        payload = dict(mapping)
        if "priority" in payload:
            names = require_sequence(payload["priority"], "scene_graph.relations.priority")
            payload["priority"] = tuple(_relation_type(name) for name in names)
        if "thresholds" in payload:
            payload["thresholds"] = RelationThresholds.from_mapping(
                require_mapping(payload["thresholds"], "scene_graph.relations.thresholds")
            )
        return cls(**payload)


@dataclass(frozen=True)
class DepthSettings:
    """Depth-layer construction: the clustering gap and whether exact backend layers win."""

    layer_gap: float = 0.12
    use_backend_layers: bool = True
    default_confidence: float = 0.75

    def __post_init__(self) -> None:
        if not 0.0 < self.layer_gap <= 1.0:
            raise ValueError("scene_graph.depth.layer_gap must be in (0, 1]")
        if not isinstance(self.use_backend_layers, bool):
            raise ValueError("scene_graph.depth.use_backend_layers must be a boolean")
        require_probability(self.default_confidence, "scene_graph.depth.default_confidence")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> DepthSettings:
        """Build depth settings from YAML, refusing an unknown key."""
        reject_unknown_keys(mapping, {field.name for field in fields(cls)}, "scene_graph.depth")
        return cls(**mapping)


@dataclass(frozen=True)
class ReferenceSettings:
    """When an object counts as unambiguously referenceable."""

    min_attribute_confidence: float = 0.50
    min_center_delta: float = 0.15

    def __post_init__(self) -> None:
        require_probability(self.min_attribute_confidence, "scene_graph.reference.min_attribute_confidence")
        if not 0.0 < self.min_center_delta <= 1.0:
            raise ValueError("scene_graph.reference.min_center_delta must be in (0, 1]")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> ReferenceSettings:
        """Build reference settings from YAML, refusing an unknown key."""
        reject_unknown_keys(mapping, {field.name for field in fields(cls)}, "scene_graph.reference")
        return cls(**mapping)


@dataclass(frozen=True)
class FlagSettings:
    """Thresholds at which the builder raises a graph-level flag."""

    crowded_object_count: int = 12
    low_confidence_floor: float = 0.50

    def __post_init__(self) -> None:
        if isinstance(self.crowded_object_count, bool) or not isinstance(self.crowded_object_count, int):
            raise ValueError("scene_graph.flags.crowded_object_count must be an integer")
        if self.crowded_object_count < 1:
            raise ValueError("scene_graph.flags.crowded_object_count must be positive")
        require_probability(self.low_confidence_floor, "scene_graph.flags.low_confidence_floor")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> FlagSettings:
        """Build flag thresholds from YAML, refusing an unknown key."""
        reject_unknown_keys(mapping, {field.name for field in fields(cls)}, "scene_graph.flags")
        return cls(**mapping)


@dataclass(frozen=True)
class ConfidenceWeights:
    """How the four confidence signals combine into the graph confidence."""

    object: float = 0.35
    detection: float = 0.25
    depth: float = 0.25
    relation: float = 0.15
    missing_depth: float = 0.0
    missing_relations: float = 0.0

    def __post_init__(self) -> None:
        for name in ("object", "detection", "depth", "relation"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"scene_graph.confidence.{name} is outside [0, 1]")
        if self.object + self.detection + self.depth + self.relation <= 0.0:
            raise ValueError("scene_graph.confidence needs a positive weight")
        require_probability(self.missing_depth, "scene_graph.confidence.missing_depth")
        require_probability(self.missing_relations, "scene_graph.confidence.missing_relations")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> ConfidenceWeights:
        """Build graph-confidence weights from YAML, refusing an unknown key."""
        reject_unknown_keys(mapping, {field.name for field in fields(cls)}, "scene_graph.confidence")
        return cls(**mapping)


@dataclass(frozen=True)
class ProvenanceSettings:
    """The provenance the builder records on every graph."""

    pipeline_version: str = "0.1.0"
    created_at: str | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        require_text(self.pipeline_version, "scene_graph.provenance.pipeline_version")
        if self.created_at is not None:
            require_text(self.created_at, "scene_graph.provenance.created_at")
            if not self.created_at.endswith("Z"):
                raise ValueError("scene_graph.provenance.created_at must be an ISO-8601 UTC timestamp ending in Z")
            try:
                datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
            except ValueError as exc:
                raise ValueError(
                    "scene_graph.provenance.created_at must be an ISO-8601 UTC timestamp ending in Z"
                ) from exc
        if self.seed is not None and (isinstance(self.seed, bool) or not isinstance(self.seed, int)):
            raise ValueError("scene_graph.provenance.seed must be an integer or null")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> ProvenanceSettings:
        """Build provenance settings from YAML, refusing an unknown key."""
        reject_unknown_keys(mapping, {field.name for field in fields(cls)}, "scene_graph.provenance")
        return cls(**mapping)


@dataclass(frozen=True)
class SceneGraphConfig:
    """Every knob the scene-graph builder reads; `from_mapping` refuses an undeclared key."""

    objects: ObjectFloors = field(default_factory=ObjectFloors)
    relations: RelationSettings = field(default_factory=RelationSettings)
    depth: DepthSettings = field(default_factory=DepthSettings)
    reference: ReferenceSettings = field(default_factory=ReferenceSettings)
    flags: FlagSettings = field(default_factory=FlagSettings)
    confidence: ConfidenceWeights = field(default_factory=ConfidenceWeights)
    provenance: ProvenanceSettings = field(default_factory=ProvenanceSettings)

    def __post_init__(self) -> None:
        for name, expected in (
            ("objects", ObjectFloors),
            ("relations", RelationSettings),
            ("depth", DepthSettings),
            ("reference", ReferenceSettings),
            ("flags", FlagSettings),
            ("confidence", ConfidenceWeights),
            ("provenance", ProvenanceSettings),
        ):
            if not isinstance(getattr(self, name), expected):
                raise ValueError(f"scene_graph.{name} must be a {expected.__name__}")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> SceneGraphConfig:
        """Build the builder config from the `scene_graph` YAML section."""
        reject_unknown_keys(mapping, {field.name for field in fields(cls)}, "scene_graph")
        factories = {
            "objects": ObjectFloors,
            "relations": RelationSettings,
            "depth": DepthSettings,
            "reference": ReferenceSettings,
            "flags": FlagSettings,
            "confidence": ConfidenceWeights,
            "provenance": ProvenanceSettings,
        }
        return cls(
            **{
                name: factory.from_mapping(require_mapping(mapping[name], f"scene_graph.{name}"))
                for name, factory in factories.items()
                if name in mapping
            }
        )


def _coerce_config(config: SceneGraphConfig | Mapping[str, Any] | None) -> SceneGraphConfig:
    if config is None:
        return SceneGraphConfig()
    if isinstance(config, SceneGraphConfig):
        return config
    return SceneGraphConfig.from_mapping(config)


@dataclass(frozen=True)
class _CandidateObject:
    """A detection that survived the object floors, with its clipped box."""

    source_index: int
    detection: DetectedObject
    bbox: list[float]


@dataclass(frozen=True)
class _RelationCandidate:
    """One held relation claim, ranked by predicate priority and confidence."""

    priority: int
    predicate: RelationType
    subject: SceneObject
    other: SceneObject
    confidence: float
    reason: str
    frame: ReferenceFrame
    first_index: int
    second_index: int


def _relation_order(candidate: _RelationCandidate) -> tuple[int, float, int, int, str]:
    return (
        candidate.priority,
        -candidate.confidence,
        candidate.first_index,
        candidate.second_index,
        candidate.predicate.value,
    )


def _prefers(candidate: _RelationCandidate, incumbent: _RelationCandidate, first_object_id: str) -> bool:
    """Prefer the representation whose subject is the pair's first object, so one fact stays one row."""
    candidate_first = candidate.subject.object_id == first_object_id
    incumbent_first = incumbent.subject.object_id == first_object_id
    if candidate_first != incumbent_first:
        return candidate_first
    return _relation_order(candidate) < _relation_order(incumbent)


def _clip_bbox(bbox: list[float]) -> list[float] | None:
    """Clip a normalized box into [0, 1]; a box that collapses to zero area returns None."""
    x1, y1, x2, y2 = (max(0.0, min(1.0, coordinate)) for coordinate in bbox)
    if not (x1 < x2 and y1 < y2):
        return None
    return [x1, y1, x2, y2]


def _detection_run(annotation: BackendAnnotation) -> BackendRun:
    for run in annotation.backend_runs:
        if run.task == "detection":
            return run
    return annotation.backend_runs[0]


class SceneGraphBuilder:
    """Turn one backend annotation into a confidence-aware `SceneGraph`."""

    def __init__(self, config: SceneGraphConfig | Mapping[str, Any] | None = None) -> None:
        self._config = _coerce_config(config)
        self._thresholds = self._config.relations.thresholds

    def build(self, annotation: BackendAnnotation, image: ImageRecord) -> SceneGraph:
        """Build the graph for one image from its backend annotation."""
        annotation.validate()
        candidates = self._cook_objects(annotation)
        layer_mapping = self._depth_layer_mapping(candidates, annotation)
        objects = self._build_objects(candidates, annotation, layer_mapping)
        self._attach_references(objects)
        relations = self._derive_relations(objects)
        depth_layers = self._build_depth_layers(candidates, objects, layer_mapping)
        confidence = self._graph_confidence(objects, relations)
        graph = SceneGraph(
            image_id=image.image_id,
            image_size=[image.content.width, image.content.height],
            objects=objects,
            relations=relations,
            depth_layers=depth_layers,
            geometry=annotation.geometry,
            annotation=self._provenance(annotation),
            confidence=confidence,
            flags=self._flags(objects, annotation, confidence),
        )
        graph.validate()
        return graph

    def _cook_objects(self, annotation: BackendAnnotation) -> list[_CandidateObject]:
        floors = self._config.objects
        candidates: list[_CandidateObject] = []
        for source_index, detection in enumerate(annotation.objects):
            bbox = _clip_bbox(detection.bbox)
            if bbox is None or detection.score < floors.min_score:
                continue
            if bbox_area(bbox) < floors.min_bbox_area:
                continue
            candidates.append(_CandidateObject(source_index=source_index, detection=detection, bbox=bbox))
        candidates.sort(key=lambda candidate: (-candidate.detection.score, candidate.bbox[0], candidate.bbox[1]))
        return candidates[: floors.max_objects]

    def _depth_layer_mapping(
        self, candidates: list[_CandidateObject], annotation: BackendAnnotation
    ) -> dict[int, int]:
        depth_settings = self._config.depth
        with_depth = [candidate for candidate in candidates if candidate.detection.relative_depth is not None]
        if not with_depth:
            return {}
        hinted = {
            detection_index: hint.layer
            for hint in annotation.depth_layers
            for detection_index in hint.detection_indices
        }
        if (
            depth_settings.use_backend_layers
            and hinted
            and all(candidate.source_index in hinted for candidate in with_depth)
        ):
            return {candidate.source_index: hinted[candidate.source_index] for candidate in with_depth}
        ordered = sorted(
            with_depth, key=lambda candidate: (candidate.detection.relative_depth, candidate.source_index)
        )
        mapping: dict[int, int] = {}
        layer = -1
        previous: float | None = None
        for candidate in ordered:
            depth = candidate.detection.relative_depth
            if depth is None:  # filtered above; narrows the type without hiding a runtime case
                continue
            if previous is None or depth - previous > depth_settings.layer_gap:
                layer += 1
            mapping[candidate.source_index] = layer
            previous = depth
        return mapping

    def _build_objects(
        self,
        candidates: list[_CandidateObject],
        annotation: BackendAnnotation,
        layer_mapping: dict[int, int],
    ) -> list[SceneObject]:
        run = _detection_run(annotation)
        calibrated = annotation.geometry.source == "exact_3d"
        objects: list[SceneObject] = []
        for position, candidate in enumerate(candidates, start=1):
            detection = candidate.detection
            depth_info = None
            if candidate.source_index in layer_mapping and detection.relative_depth is not None:
                confidence = detection.depth_confidence
                if confidence is None:
                    confidence = self._config.depth.default_confidence
                depth_info = DepthInfo(
                    relative_depth=detection.relative_depth,
                    layer=layer_mapping[candidate.source_index],
                    confidence=confidence,
                    metric_depth_m=detection.metric_depth_m if calibrated else None,
                    position_3d=list(detection.position_3d) if calibrated and detection.position_3d else None,
                )
            objects.append(
                SceneObject(
                    object_id=f"o{position}",
                    label=detection.label,
                    label_th=detection.label_th,
                    bbox=list(candidate.bbox),
                    detection=DetectionRef(
                        backend=run.model,
                        score=detection.score,
                        class_id=detection.class_id,
                        model_revision=run.revision,
                    ),
                    confidence=detection.score,
                    aliases=list(detection.aliases),
                    attributes=list(detection.attributes),
                    mask=detection.mask,
                    depth=depth_info,
                )
            )
        return objects

    def _attach_references(self, objects: list[SceneObject]) -> None:
        for scene_object in objects:
            scene_object.reference = self._reference(scene_object, objects)

    def _reference(self, scene_object: SceneObject, objects: list[SceneObject]) -> ObjectReference:
        settings = self._config.reference
        floor = self._config.flags.low_confidence_floor
        if scene_object.confidence < floor:
            return ObjectReference(
                unique=False,
                score=scene_object.confidence,
                ambiguity_notes=[
                    f"detection confidence {scene_object.confidence:.2f} is below the {floor:.2f} confident floor"
                ],
            )
        peers = [
            other
            for other in objects
            if other.object_id != scene_object.object_id
            and (other.label == scene_object.label or scene_object.label in other.aliases)
            and other.confidence >= floor
        ]
        if not peers:
            return ObjectReference(unique=True, score=scene_object.confidence)
        distinguishing = self._distinguishing_attribute_confidence(
            scene_object, peers, settings.min_attribute_confidence
        )
        if distinguishing > 0.0:
            return ObjectReference(unique=True, score=min(scene_object.confidence, distinguishing))
        if self._position_separates(scene_object, peers, settings.min_center_delta):
            return ObjectReference(unique=True, score=scene_object.confidence)
        return ObjectReference(
            unique=False,
            score=min(1.0, scene_object.confidence / (len(peers) + 1)),
            ambiguity_notes=[
                f"{len(peers) + 1} confident instances share label {scene_object.label!r}",
                "no distinguishing attribute or separated position among them",
            ],
        )

    def _distinguishing_attribute_confidence(
        self, scene_object: SceneObject, peers: list[SceneObject], floor: float
    ) -> float:
        """Best confidence of an attribute no confident peer carries, or 0.0 when none distinguishes."""
        best = 0.0
        for attribute in scene_object.attributes:
            if attribute.confidence < floor:
                continue
            shared = any(
                peer_attribute.name == attribute.name and peer_attribute.value == attribute.value
                for peer in peers
                for peer_attribute in peer.attributes
            )
            if not shared:
                best = max(best, attribute.confidence)
        return best

    def _position_separates(self, scene_object: SceneObject, peers: list[SceneObject], min_delta: float) -> bool:
        centers = [peer.center for peer in peers]
        own = scene_object.center
        for axis in (0, 1):
            values = sorted(center[axis] for center in centers)
            if own[axis] < values[0] and values[0] - own[axis] >= min_delta:
                return True
            if own[axis] > values[-1] and own[axis] - values[-1] >= min_delta:
                return True
        return False

    def _derive_relations(self, objects: list[SceneObject]) -> list[SpatialRelation]:
        settings = self._config.relations
        best: dict[tuple[int, int, frozenset[RelationType]], _RelationCandidate] = {}
        for first in range(len(objects)):
            for second in range(first + 1, len(objects)):
                first_object, second_object = objects[first], objects[second]
                for priority, predicate in enumerate(settings.priority):
                    roles = [(first_object, second_object)]
                    if predicate in _PERSON_CENTRIC:
                        roles.append((second_object, first_object))
                    for subject, other in roles:
                        evidence = evaluate_relation(predicate, subject, other, self._thresholds)
                        if evidence is None or not evidence.holds:
                            continue
                        if evidence.confidence < settings.min_confidence:
                            continue
                        candidate = _RelationCandidate(
                            priority=priority,
                            predicate=predicate,
                            subject=subject,
                            other=other,
                            confidence=evidence.confidence,
                            reason=evidence.reason,
                            frame=ReferenceFrame(RELATION_FRAMES[predicate]),
                            first_index=first,
                            second_index=second,
                        )
                        key = (first, second, relation_family(predicate))
                        incumbent = best.get(key)
                        if incumbent is None or _prefers(candidate, incumbent, first_object.object_id):
                            best[key] = candidate
        # One selection round per predicate-rank: every predicate's best claim is
        # considered before any predicate's second claim, so a cap keeps relation
        # families diverse while still preferring the higher-priority predicates.
        by_predicate: dict[RelationType, list[_RelationCandidate]] = {}
        for candidate in best.values():
            by_predicate.setdefault(candidate.predicate, []).append(candidate)
        ranked = sorted(
            (rank, _relation_order(candidate), candidate)
            for group in by_predicate.values()
            for rank, candidate in enumerate(sorted(group, key=_relation_order))
        )
        relations: list[SpatialRelation] = []
        participation = {scene_object.object_id: 0 for scene_object in objects}
        for _, _, candidate in ranked:
            if len(relations) >= settings.max_total:
                break
            subject_id, object_id = candidate.subject.object_id, candidate.other.object_id
            if participation[subject_id] >= settings.max_per_object:
                continue
            if participation[object_id] >= settings.max_per_object:
                continue
            relations.append(
                SpatialRelation(
                    relation_id=f"r{len(relations) + 1}",
                    subject_id=subject_id,
                    predicate=candidate.predicate,
                    object_id=object_id,
                    frame=candidate.frame,
                    confidence=candidate.confidence,
                    evidence=[candidate.reason],
                )
            )
            participation[subject_id] += 1
            participation[object_id] += 1
        return relations

    def _build_depth_layers(
        self,
        candidates: list[_CandidateObject],
        objects: list[SceneObject],
        layer_mapping: dict[int, int],
    ) -> list[DepthLayer]:
        members: dict[int, list[tuple[str, float]]] = {}
        for candidate, scene_object in zip(candidates, objects, strict=True):
            depth = candidate.detection.relative_depth
            if candidate.source_index not in layer_mapping or depth is None:
                continue
            members.setdefault(layer_mapping[candidate.source_index], []).append((scene_object.object_id, depth))
        return [
            DepthLayer(
                layer=layer,
                object_ids=[object_id for object_id, _ in layer_members],
                depth_range=[min(depth for _, depth in layer_members), max(depth for _, depth in layer_members)],
            )
            for layer, layer_members in sorted(members.items())
        ]

    def _graph_confidence(self, objects: list[SceneObject], relations: list[SpatialRelation]) -> float:
        weights = self._config.confidence
        depth_confidences = [
            scene_object.depth.confidence for scene_object in objects if scene_object.depth is not None
        ]
        relation_confidences = [relation.confidence for relation in relations]
        depth_score = _mean(depth_confidences) if depth_confidences else weights.missing_depth
        relation_score = _mean(relation_confidences) if relations else weights.missing_relations
        scores = [
            weights.object * _mean([scene_object.confidence for scene_object in objects]),
            weights.detection * _mean([scene_object.detection.score for scene_object in objects]),
            weights.depth * depth_score,
            weights.relation * relation_score,
        ]
        total_weight = weights.object + weights.detection + weights.depth + weights.relation
        return _clamp(sum(scores) / total_weight)

    def _flags(self, objects: list[SceneObject], annotation: BackendAnnotation, confidence: float) -> list[str]:
        flags: list[str] = []
        if not objects:
            flags.append("no_objects")
        if not any(scene_object.depth is not None for scene_object in objects):
            flags.append("no_depth")
        if len(objects) >= self._config.flags.crowded_object_count:
            flags.append("crowded")
        if confidence < self._config.flags.low_confidence_floor:
            flags.append("low_confidence")
        if annotation.geometry.source != "exact_3d":
            flags.append("uncalibrated_geometry")
        return flags

    def _provenance(self, annotation: BackendAnnotation) -> AnnotationProvenance:
        settings = self._config.provenance
        created_at = settings.created_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        return AnnotationProvenance(
            created_at=created_at,
            pipeline_version=settings.pipeline_version,
            config_hash=content_hash(encode(self._config)),
            backends=list(annotation.backend_runs),
            seed=settings.seed,
        )


def build_scene_graph(
    annotation: BackendAnnotation,
    image: ImageRecord,
    config: SceneGraphConfig | Mapping[str, Any] | None = None,
) -> SceneGraph:
    """Build one image's scene graph from its backend annotation; `config` may be the YAML section."""
    return SceneGraphBuilder(config).build(annotation, image)
