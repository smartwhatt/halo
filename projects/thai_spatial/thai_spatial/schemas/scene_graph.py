"""Scene-graph records: objects, attributes, optional masks/depth/3D geometry and relations.

A scene graph is the contract between vision models and question generation. It
keeps exact 3D geometry optional and marked, so a rendered image can carry
calibrated camera data while an uncalibrated real image carries only ordinal
relative depth. Confidence is stored per object and per relation; downstream
scoring refuses to build questions from evidence below its configured threshold.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from .codec import Record, SchemaError
from .version import SCENE_GRAPH_SCHEMA_VERSION

_OBJECT_ID_RE = re.compile(r"^o[0-9]+$")
_RELATION_ID_RE = re.compile(r"^r[0-9]+$")


class RelationType(StrEnum):
    """Spatial predicates the curriculum can ask about. `relations.py` defines each one."""

    LEFT_OF = "left_of"
    RIGHT_OF = "right_of"
    ABOVE = "above"
    BELOW = "below"
    HORIZONTALLY_ALIGNED = "horizontally_aligned"
    VERTICALLY_ALIGNED = "vertically_aligned"
    IN_FRONT_OF = "in_front_of"
    BEHIND = "behind"
    SAME_DEPTH_LAYER = "same_depth_layer"
    INSIDE = "inside"
    CONTAINS = "contains"
    NEAR = "near"
    FAR_FROM = "far_from"
    TOUCHING = "touching"
    OCCLUDES = "occludes"
    OCCLUDED_BY = "occluded_by"
    LARGER_THAN = "larger_than"
    SMALLER_THAN = "smaller_than"
    ON_PERSONS_LEFT = "on_persons_left"
    ON_PERSONS_RIGHT = "on_persons_right"
    IN_FRONT_OF_PERSON = "in_front_of_person"
    BEHIND_PERSON = "behind_person"


class ReferenceFrame(StrEnum):
    """What a relation's left/right/front means."""

    IMAGE = "image"
    SCENE = "scene"
    OBJECT = "object"


@dataclass(kw_only=True)
class DetectionRef(Record):
    """Which detector produced an object and at what score."""

    backend: str
    score: float
    schema_version: str = SCENE_GRAPH_SCHEMA_VERSION
    class_id: str | None = None
    model_revision: str | None = None

    def validate(self) -> None:
        self.require_schema_version(SCENE_GRAPH_SCHEMA_VERSION)
        if not 0.0 <= self.score <= 1.0:
            raise SchemaError("DetectionRef.score is outside [0, 1]")
        if not self.backend:
            raise SchemaError("DetectionRef.backend is empty")


@dataclass(kw_only=True)
class MaskRef(Record):
    """A stored segmentation mask, referenced relative to the data root."""

    path: str
    format: Literal["png", "npz", "rle"]
    schema_version: str = SCENE_GRAPH_SCHEMA_VERSION
    confidence: float = 0.0

    def validate(self) -> None:
        self.require_schema_version(SCENE_GRAPH_SCHEMA_VERSION)
        if not self.path:
            raise SchemaError("MaskRef.path is empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise SchemaError("MaskRef.confidence is outside [0, 1]")


@dataclass(kw_only=True)
class DepthInfo(Record):
    """Relative depth of one object; metric depth only where the geometry is calibrated."""

    relative_depth: float
    layer: int
    confidence: float
    schema_version: str = SCENE_GRAPH_SCHEMA_VERSION
    metric_depth_m: float | None = None
    position_3d: list[float] | None = None

    def validate(self) -> None:
        self.require_schema_version(SCENE_GRAPH_SCHEMA_VERSION)
        if not 0.0 <= self.relative_depth <= 1.0:
            raise SchemaError("DepthInfo.relative_depth is outside [0, 1]")
        if self.layer < 0:
            raise SchemaError("DepthInfo.layer must be non-negative")
        if not 0.0 <= self.confidence <= 1.0:
            raise SchemaError("DepthInfo.confidence is outside [0, 1]")
        if self.position_3d is not None and len(self.position_3d) != 3:
            raise SchemaError("DepthInfo.position_3d must hold three coordinates")


@dataclass(kw_only=True)
class Attribute(Record):
    """A visual attribute such as colour, material, state or orientation."""

    name: str
    value: str
    confidence: float
    schema_version: str = SCENE_GRAPH_SCHEMA_VERSION

    def validate(self) -> None:
        self.require_schema_version(SCENE_GRAPH_SCHEMA_VERSION)
        if not self.name or not self.value:
            raise SchemaError("Attribute.name and value are required")
        if not 0.0 <= self.confidence <= 1.0:
            raise SchemaError("Attribute.confidence is outside [0, 1]")


@dataclass(kw_only=True)
class ObjectReference(Record):
    """Whether a question can refer to this object unambiguously."""

    unique: bool
    score: float
    schema_version: str = SCENE_GRAPH_SCHEMA_VERSION
    ambiguity_notes: list[str] = field(default_factory=list)

    def validate(self) -> None:
        self.require_schema_version(SCENE_GRAPH_SCHEMA_VERSION)
        if not 0.0 <= self.score <= 1.0:
            raise SchemaError("ObjectReference.score is outside [0, 1]")
        if self.unique and self.ambiguity_notes:
            raise SchemaError("ObjectReference: a unique reference carries no ambiguity notes")


@dataclass(kw_only=True)
class SceneObject(Record):
    """One grounded object with a normalized bounding box and optional geometry."""

    object_id: str
    label: str
    label_th: str
    bbox: list[float]
    detection: DetectionRef
    confidence: float
    schema_version: str = SCENE_GRAPH_SCHEMA_VERSION
    aliases: list[str] = field(default_factory=list)
    attributes: list[Attribute] = field(default_factory=list)
    mask: MaskRef | None = None
    depth: DepthInfo | None = None
    reference: ObjectReference | None = None

    def validate(self) -> None:
        self.require_schema_version(SCENE_GRAPH_SCHEMA_VERSION)
        if not _OBJECT_ID_RE.fullmatch(self.object_id):
            raise SchemaError("SceneObject.object_id must match 'o' + digits")
        if not self.label:
            raise SchemaError("SceneObject.label is empty")
        if len(self.bbox) != 4:
            raise SchemaError("SceneObject.bbox must hold [x1, y1, x2, y2]")
        x1, y1, x2, y2 = self.bbox
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            raise SchemaError("SceneObject.bbox must be normalized, ordered and inside [0, 1]")
        if not 0.0 <= self.confidence <= 1.0:
            raise SchemaError("SceneObject.confidence is outside [0, 1]")

    @property
    def center(self) -> tuple[float, float]:
        """Normalized center point of the bounding box."""
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)

    @property
    def area(self) -> float:
        """Normalized box area as a fraction of the image."""
        return (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1])


@dataclass(kw_only=True)
class SpatialRelation(Record):
    """A spatial predicate that held at annotation time, with its evidence and confidence."""

    relation_id: str
    subject_id: str
    predicate: RelationType
    object_id: str
    frame: ReferenceFrame
    confidence: float
    schema_version: str = SCENE_GRAPH_SCHEMA_VERSION
    evidence: list[str] = field(default_factory=list)

    def validate(self) -> None:
        self.require_schema_version(SCENE_GRAPH_SCHEMA_VERSION)
        if not _RELATION_ID_RE.fullmatch(self.relation_id):
            raise SchemaError("SpatialRelation.relation_id must match 'r' + digits")
        if not _OBJECT_ID_RE.fullmatch(self.subject_id) or not _OBJECT_ID_RE.fullmatch(self.object_id):
            raise SchemaError("SpatialRelation endpoints must be object ids")
        if self.subject_id == self.object_id:
            raise SchemaError("SpatialRelation endpoints must differ")
        if not 0.0 <= self.confidence <= 1.0:
            raise SchemaError("SpatialRelation.confidence is outside [0, 1]")


@dataclass(kw_only=True)
class DepthLayer(Record):
    """One ordinal depth layer, nearest first."""

    layer: int
    object_ids: list[str]
    schema_version: str = SCENE_GRAPH_SCHEMA_VERSION
    depth_range: list[float] | None = None

    def validate(self) -> None:
        self.require_schema_version(SCENE_GRAPH_SCHEMA_VERSION)
        if self.layer < 0:
            raise SchemaError("DepthLayer.layer must be non-negative")
        if any(not _OBJECT_ID_RE.fullmatch(object_id) for object_id in self.object_ids):
            raise SchemaError("DepthLayer.object_ids must be object ids")
        if self.depth_range is not None and len(self.depth_range) != 2:
            raise SchemaError("DepthLayer.depth_range must hold [near, far]")


@dataclass(kw_only=True)
class GeometryInfo(Record):
    """What kind of geometry the graph carries and whether metric claims are allowed."""

    source: Literal["exact_3d", "estimated_relative", "none"]
    schema_version: str = SCENE_GRAPH_SCHEMA_VERSION
    metric_geometry_available: bool = False
    units: str | None = None
    camera: dict[str, float] = field(default_factory=dict)

    def validate(self) -> None:
        self.require_schema_version(SCENE_GRAPH_SCHEMA_VERSION)
        if self.source == "exact_3d" and not self.metric_geometry_available:
            raise SchemaError("GeometryInfo: exact_3d geometry must set metric_geometry_available")
        if self.source != "exact_3d" and self.metric_geometry_available:
            raise SchemaError("GeometryInfo: metric geometry requires source exact_3d")


@dataclass(kw_only=True)
class BackendRun(Record):
    """One model invocation behind an annotation, kept for reproducibility."""

    task: Literal["detection", "segmentation", "depth", "attributes", "sidecar"]
    model: str
    revision: str
    schema_version: str = SCENE_GRAPH_SCHEMA_VERSION
    parameters: dict[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        self.require_schema_version(SCENE_GRAPH_SCHEMA_VERSION)
        if not self.model or not self.revision:
            raise SchemaError("BackendRun.model and revision are required")


@dataclass(kw_only=True)
class AnnotationProvenance(Record):
    """When, with which models and configuration a scene graph was produced."""

    created_at: str
    pipeline_version: str
    config_hash: str
    backends: list[BackendRun]
    schema_version: str = SCENE_GRAPH_SCHEMA_VERSION
    seed: int | None = None

    def validate(self) -> None:
        self.require_schema_version(SCENE_GRAPH_SCHEMA_VERSION)
        if not self.backends:
            raise SchemaError("AnnotationProvenance.backends is empty")
        if not self.pipeline_version:
            raise SchemaError("AnnotationProvenance.pipeline_version is empty")


@dataclass(kw_only=True)
class SceneGraph(Record):
    """Everything known about one image's spatial layout."""

    image_id: str
    image_size: list[int]
    objects: list[SceneObject]
    relations: list[SpatialRelation]
    depth_layers: list[DepthLayer]
    geometry: GeometryInfo
    annotation: AnnotationProvenance
    confidence: float
    schema_version: str = SCENE_GRAPH_SCHEMA_VERSION
    frame: ReferenceFrame = ReferenceFrame.IMAGE
    flags: list[str] = field(default_factory=list)

    def validate(self) -> None:
        self.require_schema_version(SCENE_GRAPH_SCHEMA_VERSION)
        if len(self.image_size) != 2 or min(self.image_size) <= 0:
            raise SchemaError("SceneGraph.image_size must hold [width, height] > 0")
        object_ids = [obj.object_id for obj in self.objects]
        if len(set(object_ids)) != len(object_ids):
            raise SchemaError("SceneGraph.object_ids must be unique")
        relation_ids = [relation.relation_id for relation in self.relations]
        if len(set(relation_ids)) != len(relation_ids):
            raise SchemaError("SceneGraph.relation_ids must be unique")
        known = set(object_ids)
        for relation in self.relations:
            missing = {relation.subject_id, relation.object_id} - known
            if missing:
                raise SchemaError(f"SpatialRelation {relation.relation_id} names unknown object(s) {sorted(missing)}")
        for layer in self.depth_layers:
            missing = set(layer.object_ids) - known
            if missing:
                raise SchemaError(f"DepthLayer {layer.layer} names unknown object(s) {sorted(missing)}")
        if not 0.0 <= self.confidence <= 1.0:
            raise SchemaError("SceneGraph.confidence is outside [0, 1]")

    def object_by_id(self, object_id: str) -> SceneObject:
        """Return the object with `object_id`; an unknown id raises."""
        for scene_object in self.objects:
            if scene_object.object_id == object_id:
                return scene_object
        raise KeyError(f"scene {self.image_id} has no object {object_id!r}")

    def objects_by_label(self, label: str) -> list[SceneObject]:
        """Return every object whose canonical label or alias matches `label`."""
        return [
            scene_object
            for scene_object in self.objects
            if scene_object.label == label or label in scene_object.aliases
        ]

    def depth_layer(self, layer: int) -> DepthLayer | None:
        """Return the ordinal depth layer `layer`, or None when it is not annotated."""
        for depth_layer in self.depth_layers:
            if depth_layer.layer == layer:
                return depth_layer
        return None
