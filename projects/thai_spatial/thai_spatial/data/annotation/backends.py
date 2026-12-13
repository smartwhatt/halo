"""Interchangeable vision-expert backends: one annotation contract for every image source.

A backend turns one image into a `BackendAnnotation`: detections plus whatever
optional evidence it can supply (per-object relative depth, masks, attributes,
exact 3D geometry) and the provenance of every model that ran. The sidecar backend
reads the exact annotation a rendered pipeline or a reviewer wrote; the synthetic
backend needs no model; `vision_models` holds the optional real-model adapters.
"""

from __future__ import annotations

import json
import math
import random
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, ClassVar, Protocol

from ...paths import data_root
from ...schemas import Attribute, BackendRun, GeometryInfo, ImageRecord, MaskRef

_SIDECAR_KEYS = frozenset(
    {"image_id", "source_key", "objects", "geometry", "depth_layers", "backend_runs", "depth_confidence"}
)
_SIDECAR_OBJECT_KEYS = frozenset(
    {
        "label",
        "label_th",
        "bbox",
        "score",
        "class_id",
        "aliases",
        "attributes",
        "mask",
        "relative_depth",
        "depth_confidence",
        "metric_depth_m",
        "position_3d",
    }
)
_SCENE_OBJECT_KEYS = frozenset({"label", "label_th", "bbox", "score", "relative_depth", "aliases", "attributes"})

_SYNTHETIC_MODEL = "synthetic"
_SYNTHETIC_REVISION = "1"

#: The demo scene `SyntheticBackend` annotates when the config supplies none: a person
#: beside a table with a cup, plate and bottle on it, every object near a different depth.
_BUILTIN_SCENE: tuple[Mapping[str, Any], ...] = (
    {"label": "table", "label_th": "โต๊ะ", "bbox": [0.20, 0.45, 0.85, 0.90], "relative_depth": 0.60},
    {"label": "cup", "label_th": "ถ้วย", "bbox": [0.25, 0.50, 0.34, 0.62], "relative_depth": 0.30},
    {"label": "plate", "label_th": "จาน", "bbox": [0.45, 0.55, 0.62, 0.66], "relative_depth": 0.34},
    {"label": "bottle", "label_th": "ขวด", "bbox": [0.70, 0.42, 0.78, 0.62], "relative_depth": 0.58},
    {"label": "chair", "label_th": "เก้าอี้", "bbox": [0.62, 0.70, 0.78, 0.95], "relative_depth": 0.15},
    {
        "label": "person",
        "label_th": "คน",
        "bbox": [0.05, 0.20, 0.18, 0.80],
        "relative_depth": 0.10,
        "attributes": [{"name": "facing", "value": "toward_camera", "confidence": 0.90}],
    },
)


def reject_unknown_keys(mapping: Mapping[str, Any], allowed: set[str] | frozenset[str], where: str) -> None:
    """Refuse a mapping that carries any key outside `allowed`, naming every extra key."""
    unknown = sorted(set(mapping) - set(allowed))
    if unknown:
        raise ValueError(f"{where} has unknown key(s) {unknown}; allowed keys are {sorted(allowed)}")


def annotation_section(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    """Return one mapping section of the annotation config; an absent section is empty."""
    value = config.get(name, {})
    if not isinstance(value, Mapping):
        raise ValueError(f"annotation config section {name!r} must be a mapping, got {type(value).__name__}")
    return value


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{where} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{where} must be finite")
    return number


def require_probability(value: Any, where: str) -> float:
    """Return `value` as a probability, raising when it is not a number in [0, 1]."""
    number = _number(value, where)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{where} is outside [0, 1]")
    return number


def _positive(value: Any, where: str) -> float:
    number = _number(value, where)
    if number <= 0.0:
        raise ValueError(f"{where} must be positive")
    return number


def _integer(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{where} must be an integer, got {type(value).__name__}")
    return value


def require_text(value: Any, where: str) -> str:
    """Return a non-empty string; anything else raises naming `where`."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a non-empty string")
    return value


def require_optional_text(value: Any, where: str) -> str | None:
    """Return None or a non-empty string; anything else raises naming `where`."""
    return None if value is None else require_text(value, where)


def require_mapping(value: Any, where: str) -> Mapping[str, Any]:
    """Return a string-keyed mapping; anything else raises naming `where`."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} must be a mapping, got {type(value).__name__}")
    return value


def require_sequence(value: Any, where: str) -> Sequence[Any]:
    """Return a sequence of values (a string or mapping is refused), naming `where` on failure."""
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise ValueError(f"{where} must be a list, got {type(value).__name__}")
    return value


def _bbox(value: Any, where: str) -> list[float]:
    coordinates = [_number(item, f"{where}[{index}]") for index, item in enumerate(require_sequence(value, where))]
    if len(coordinates) != 4:
        raise ValueError(f"{where} must hold [x1, y1, x2, y2]")
    x1, y1, x2, y2 = coordinates
    if not (x1 < x2 and y1 < y2):
        raise ValueError(f"{where} must be ordered with x1 < x2 and y1 < y2")
    return coordinates


def _vector3(value: Any, where: str) -> list[float]:
    coordinates = [_number(item, f"{where}[{index}]") for index, item in enumerate(require_sequence(value, where))]
    if len(coordinates) != 3:
        raise ValueError(f"{where} must hold three coordinates")
    return coordinates


class SidecarError(ValueError):
    """A sidecar annotation file is missing, malformed, or disagrees with its image."""


@dataclass(frozen=True, kw_only=True)
class DetectedObject:
    """One detection and the optional per-object evidence a backend can supply.

    `bbox` is normalized xyxy and may touch the image edge; the scene-graph builder
    clips it. Relative depth runs from 0 at the nearest point to 1 at the farthest
    and only ever accompanies non-metric geometry; `metric_depth_m` and `position_3d`
    are claims a calibrated (rendered) pipeline makes and are refused otherwise.
    """

    label: str
    label_th: str
    bbox: list[float]
    score: float
    class_id: str | None = None
    aliases: list[str] = field(default_factory=list)
    attributes: list[Attribute] = field(default_factory=list)
    mask: MaskRef | None = None
    relative_depth: float | None = None
    depth_confidence: float | None = None
    metric_depth_m: float | None = None
    position_3d: list[float] | None = None

    def validate(self) -> None:
        require_text(self.label, "DetectedObject.label")
        require_text(self.label_th, "DetectedObject.label_th")
        _bbox(self.bbox, "DetectedObject.bbox")
        require_probability(self.score, "DetectedObject.score")
        for attribute in self.attributes:
            if not isinstance(attribute, Attribute):
                raise ValueError("DetectedObject.attributes must hold Attribute records")
            attribute.validate()
        if self.mask is not None:
            if not isinstance(self.mask, MaskRef):
                raise ValueError("DetectedObject.mask must be a MaskRef record")
            self.mask.validate()
        if (self.relative_depth is None) != (self.depth_confidence is None):
            raise ValueError("DetectedObject needs relative_depth and depth_confidence together or neither")
        if self.relative_depth is not None:
            require_probability(self.relative_depth, "DetectedObject.relative_depth")
            require_probability(self.depth_confidence, "DetectedObject.depth_confidence")
        if self.metric_depth_m is not None:
            _positive(self.metric_depth_m, "DetectedObject.metric_depth_m")
        if self.position_3d is not None:
            _vector3(self.position_3d, "DetectedObject.position_3d")
        for alias in self.aliases:
            require_text(alias, "DetectedObject.aliases[]")


@dataclass(frozen=True, kw_only=True)
class DepthEstimate:
    """Per-detection relative depth (0 nearest, 1 farthest) returned by one depth expert."""

    relative_depths: dict[int, float]
    confidence: float

    def validate(self, detection_count: int) -> None:
        require_probability(self.confidence, "DepthEstimate.confidence")
        for index, depth in self.relative_depths.items():
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < detection_count:
                raise ValueError(f"DepthEstimate index {index!r} is outside the {detection_count} detections")
            require_probability(depth, f"DepthEstimate.relative_depths[{index}]")

    def apply(self, objects: Sequence[DetectedObject]) -> list[DetectedObject]:
        """Return the detections with this estimate attached to the indices it lists."""
        self.validate(len(objects))
        return [
            replace(scene_object, relative_depth=self.relative_depths[index], depth_confidence=self.confidence)
            if index in self.relative_depths
            else scene_object
            for index, scene_object in enumerate(objects)
        ]


@dataclass(frozen=True, kw_only=True)
class DepthLayerHint:
    """An exact ordinal depth layer (0 nearest) that a calibrated pipeline already assigned."""

    layer: int
    detection_indices: list[int]
    depth_range: list[float] | None = None

    def validate(self, detection_count: int) -> None:
        if isinstance(self.layer, bool) or not isinstance(self.layer, int) or self.layer < 0:
            raise ValueError("DepthLayerHint.layer must be a non-negative integer")
        if not self.detection_indices:
            raise ValueError("DepthLayerHint.detection_indices is empty")
        for index in self.detection_indices:
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < detection_count:
                raise ValueError(f"DepthLayerHint index {index!r} is outside the {detection_count} detections")
        if self.depth_range is not None:
            near, far = (require_probability(item, "DepthLayerHint.depth_range[]") for item in self.depth_range)
            if near > far:
                raise ValueError("DepthLayerHint.depth_range must be [near, far] with near <= far")


@dataclass(frozen=True, kw_only=True)
class BackendAnnotation:
    """Everything one backend run concluded about one image."""

    objects: list[DetectedObject]
    backend_runs: list[BackendRun]
    geometry: GeometryInfo = field(default_factory=lambda: GeometryInfo(source="none"))
    depth_layers: list[DepthLayerHint] = field(default_factory=list)

    def validate(self) -> None:
        self.geometry.validate()
        if not self.backend_runs:
            raise ValueError("BackendAnnotation.backend_runs is empty; every backend must declare the models it ran")
        for run in self.backend_runs:
            if not isinstance(run, BackendRun):
                raise ValueError("BackendAnnotation.backend_runs must hold BackendRun records")
            run.validate()
        calibrated = self.geometry.source == "exact_3d"
        for index, scene_object in enumerate(self.objects):
            if not isinstance(scene_object, DetectedObject):
                raise ValueError("BackendAnnotation.objects must hold DetectedObject records")
            scene_object.validate()
            claims_metric = scene_object.metric_depth_m is not None or scene_object.position_3d is not None
            if claims_metric and not calibrated:
                raise ValueError(
                    f"objects[{index}] claims metric geometry but the annotation source is "
                    f"{self.geometry.source!r}; use exact_3d geometry only for a calibrated pipeline"
                )
        if self.geometry.source == "none" and any(
            scene_object.relative_depth is not None for scene_object in self.objects
        ):
            raise ValueError(
                "annotation carries relative depth but geometry.source is 'none'; "
                "set it to estimated_relative (or exact_3d for a calibrated pipeline)"
            )
        hinted: set[int] = set()
        for hint in self.depth_layers:
            if not isinstance(hint, DepthLayerHint):
                raise ValueError("BackendAnnotation.depth_layers must hold DepthLayerHint records")
            hint.validate(len(self.objects))
            for index in hint.detection_indices:
                if index in hinted:
                    raise ValueError(f"depth layer hints list detection index {index} more than once")
                hinted.add(index)
                if self.objects[index].relative_depth is None:
                    raise ValueError(f"objects[{index}] sits in a depth layer but carries no relative depth")


class VisionBackend(ABC):
    """One interchangeable vision expert: an image in, a validated annotation out."""

    name: ClassVar[str]

    @abstractmethod
    def analyze(self, image_path: str, image: ImageRecord, config: Mapping[str, Any]) -> BackendAnnotation:
        """Annotate `image_path`; `config` is the resolved annotation config mapping."""


class ObjectDetector(Protocol):
    """Task expert that turns an image into detections."""

    name: str

    def backend_run(self, config: Mapping[str, Any]) -> BackendRun:
        """Return the provenance row for this model invocation."""

    def detect(self, image_path: str, image: ImageRecord, config: Mapping[str, Any]) -> list[DetectedObject]:
        """Detect objects in `image_path`."""


class ObjectSegmenter(Protocol):
    """Task expert that adds masks to already-detected objects."""

    name: str

    def backend_run(self, config: Mapping[str, Any]) -> BackendRun:
        """Return the provenance row for this model invocation."""

    def segment(
        self,
        image_path: str,
        image: ImageRecord,
        objects: Sequence[DetectedObject],
        config: Mapping[str, Any],
    ) -> list[DetectedObject]:
        """Return the detections with masks attached where segmentation succeeded."""


class DepthEstimator(Protocol):
    """Task expert that estimates per-detection relative depth."""

    name: str

    def backend_run(self, config: Mapping[str, Any]) -> BackendRun:
        """Return the provenance row for this model invocation."""

    def estimate(
        self,
        image_path: str,
        image: ImageRecord,
        objects: Sequence[DetectedObject],
        config: Mapping[str, Any],
    ) -> DepthEstimate:
        """Estimate relative depth for the detections in `objects`."""


@dataclass(frozen=True)
class SidecarSettings:
    """Where `SidecarBackend` finds the exact annotation written for one image."""

    path: str | None = None
    suffix: str = ".json"
    model: str | None = None
    revision: str | None = None
    depth_confidence: float = 1.0

    def __post_init__(self) -> None:
        if self.path is not None and (not isinstance(self.path, str) or not self.path):
            raise ValueError("sidecar.path must be a non-empty template or null")
        if not isinstance(self.suffix, str) or not self.suffix.startswith(".") or len(self.suffix) < 2:
            raise ValueError("sidecar.suffix must start with '.' (for example '.json')")
        require_optional_text(self.model, "sidecar.model")
        require_optional_text(self.revision, "sidecar.revision")
        if (self.model is None) != (self.revision is None):
            raise ValueError("sidecar.model and sidecar.revision must be set together")
        require_probability(self.depth_confidence, "sidecar.depth_confidence")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> SidecarSettings:
        """Build settings from the `sidecar` config section, refusing an unknown key."""
        reject_unknown_keys(mapping, {field.name for field in fields(cls)}, "sidecar")
        return cls(**mapping)

    def resolve_path(self, image_path: str, image: ImageRecord) -> Path:
        """Resolve the annotation path for one image, beside it or from the configured template."""
        if self.path is None:
            return Path(image_path).with_suffix(self.suffix)
        values = {
            "image_id": image.image_id,
            "stem": Path(image_path).stem,
            "image_path": image_path,
            "source": image.source.value,
        }
        try:
            rendered = self.path.format_map(values)
        except KeyError as exc:
            raise ValueError(
                f"sidecar.path {self.path!r} names unknown placeholder {exc.args[0]!r}; "
                "use {image_id}, {stem}, {image_path} or {source}"
            ) from exc
        resolved = Path(rendered).expanduser()
        return resolved if resolved.is_absolute() else data_root() / resolved


def read_sidecar(
    path: str | Path,
    *,
    expected_image_id: str | None = None,
    depth_confidence: float = 1.0,
    default_run: BackendRun | None = None,
) -> BackendAnnotation:
    """Read one sidecar JSON file into a validated annotation.

    The sidecar is the exact-annotation contract of the rendered and reviewed-image
    pipeline: a JSON object with `objects` plus optional `geometry`, `depth_layers`,
    `backend_runs`, `image_id` and a fallback `depth_confidence` for per-object depths.
    """
    require_probability(depth_confidence, "sidecar.depth_confidence")
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SidecarError(f"cannot read sidecar annotation {source}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SidecarError(f"sidecar annotation {source} is not valid JSON: {exc}") from exc
    try:
        return _parse_sidecar(
            payload,
            expected_image_id=expected_image_id,
            depth_confidence=depth_confidence,
            default_run=default_run,
        )
    except ValueError as exc:
        raise SidecarError(f"sidecar annotation {source}: {exc}") from exc


def _parse_sidecar(
    payload: Any,
    *,
    expected_image_id: str | None,
    depth_confidence: float,
    default_run: BackendRun | None,
) -> BackendAnnotation:
    sidecar = require_mapping(payload, "sidecar")
    reject_unknown_keys(sidecar, _SIDECAR_KEYS, "sidecar")
    if "objects" not in sidecar:
        raise ValueError("sidecar is missing its 'objects' list")
    object_payloads = require_sequence(sidecar["objects"], "sidecar.objects")
    fallback_depth_confidence = require_probability(
        sidecar.get("depth_confidence", depth_confidence), "sidecar.depth_confidence"
    )
    image_id = require_optional_text(sidecar.get("image_id"), "sidecar.image_id")
    if image_id is not None and expected_image_id is not None and image_id != expected_image_id:
        raise ValueError(f"image_id {image_id!r} does not match image {expected_image_id!r}")
    geometry = GeometryInfo(source="none")
    if "geometry" in sidecar:
        geometry = GeometryInfo.from_dict(require_mapping(sidecar["geometry"], "sidecar.geometry"))
    runs: list[BackendRun] = []
    if "backend_runs" in sidecar:
        runs = [
            BackendRun.from_dict(require_mapping(item, f"sidecar.backend_runs[{index}]"))
            for index, item in enumerate(require_sequence(sidecar["backend_runs"], "sidecar.backend_runs"))
        ]
    elif default_run is not None:
        runs = [default_run]
    else:
        raise ValueError(
            "sidecar carries no 'backend_runs' and the sidecar.model/revision config is unset; "
            "declare the model that produced the annotation"
        )
    objects = [
        _parse_sidecar_object(item, index=index, depth_confidence=fallback_depth_confidence)
        for index, item in enumerate(object_payloads)
    ]
    depth_layers = [
        _parse_depth_layer_hint(item, f"sidecar.depth_layers[{index}]")
        for index, item in enumerate(require_sequence(sidecar.get("depth_layers", []), "sidecar.depth_layers"))
    ]
    annotation = BackendAnnotation(objects=objects, backend_runs=runs, geometry=geometry, depth_layers=depth_layers)
    annotation.validate()
    return annotation


def _parse_sidecar_object(entry: Any, *, index: int, depth_confidence: float) -> DetectedObject:
    where = f"objects[{index}]"
    payload = require_mapping(entry, where)
    reject_unknown_keys(payload, _SIDECAR_OBJECT_KEYS, where)
    missing = sorted({"label", "label_th", "bbox", "score"} - set(payload))
    if missing:
        raise ValueError(f"{where} is missing required key(s) {missing}")
    relative_depth = payload.get("relative_depth")
    per_object_depth_confidence = payload.get("depth_confidence")
    if relative_depth is not None:
        relative_depth = require_probability(relative_depth, f"{where}.relative_depth")
        per_object_depth_confidence = (
            depth_confidence
            if per_object_depth_confidence is None
            else require_probability(per_object_depth_confidence, f"{where}.depth_confidence")
        )
    elif per_object_depth_confidence is not None:
        raise ValueError(f"{where}.depth_confidence is set without relative_depth")
    alias_payloads = require_sequence(payload.get("aliases", []), f"{where}.aliases")
    aliases = [require_text(alias, f"{where}.aliases[]") for alias in alias_payloads]
    attributes = [
        Attribute.from_dict(require_mapping(item, f"{where}.attributes[{position}]"))
        for position, item in enumerate(require_sequence(payload.get("attributes", []), f"{where}.attributes"))
    ]
    mask_payload = payload.get("mask")
    mask = None if mask_payload is None else MaskRef.from_dict(require_mapping(mask_payload, f"{where}.mask"))
    metric_depth_m = payload.get("metric_depth_m")
    metric_depth_m = None if metric_depth_m is None else _positive(metric_depth_m, f"{where}.metric_depth_m")
    position_3d = payload.get("position_3d")
    position_3d = None if position_3d is None else _vector3(position_3d, f"{where}.position_3d")
    return DetectedObject(
        label=require_text(payload["label"], f"{where}.label"),
        label_th=require_text(payload["label_th"], f"{where}.label_th"),
        bbox=_bbox(payload["bbox"], f"{where}.bbox"),
        score=require_probability(payload["score"], f"{where}.score"),
        class_id=require_optional_text(payload.get("class_id"), f"{where}.class_id"),
        aliases=aliases,
        attributes=attributes,
        mask=mask,
        relative_depth=relative_depth,
        depth_confidence=per_object_depth_confidence,
        metric_depth_m=metric_depth_m,
        position_3d=position_3d,
    )


def _parse_depth_layer_hint(entry: Any, where: str) -> DepthLayerHint:
    payload = require_mapping(entry, where)
    reject_unknown_keys(payload, {"layer", "detection_indices", "depth_range"}, where)
    missing = sorted({"layer", "detection_indices"} - set(payload))
    if missing:
        raise ValueError(f"{where} is missing required key(s) {missing}")
    indices = [
        _integer(item, f"{where}.detection_indices[]")
        for item in require_sequence(payload["detection_indices"], f"{where}.detection_indices")
    ]
    depth_range = payload.get("depth_range")
    parsed_range = (
        None
        if depth_range is None
        else [
            _number(item, f"{where}.depth_range[]") for item in require_sequence(depth_range, f"{where}.depth_range")
        ]
    )
    return DepthLayerHint(
        layer=_integer(payload["layer"], f"{where}.layer"),
        detection_indices=indices,
        depth_range=parsed_range,
    )


class SidecarBackend(VisionBackend):
    """Read the exact annotation a calibrated renderer or a reviewer wrote for one image."""

    name = "sidecar"

    def __init__(self, config: Mapping[str, Any]) -> None:
        SidecarSettings.from_mapping(annotation_section(config, "sidecar"))

    def analyze(self, image_path: str, image: ImageRecord, config: Mapping[str, Any]) -> BackendAnnotation:
        settings = SidecarSettings.from_mapping(annotation_section(config, "sidecar"))
        source = settings.resolve_path(image_path, image)
        if not source.is_file():
            raise SidecarError(
                f"sidecar annotation not found at {source}; write it beside the image, set sidecar.path, "
                "or use the composite backend for real images"
            )
        default_run = None
        if settings.model is not None:
            default_run = BackendRun(task="sidecar", model=settings.model, revision=settings.revision or "1")
        return read_sidecar(
            source,
            expected_image_id=image.image_id,
            depth_confidence=settings.depth_confidence,
            default_run=default_run,
        )


@dataclass(frozen=True)
class SyntheticSettings:
    """The deterministic demo/test scene `SyntheticBackend` annotates each image with."""

    scene: tuple[Mapping[str, Any], ...] | None = None
    jitter: float = 0.0
    detection_score: float = 0.92
    depth_confidence: float = 0.82

    def __post_init__(self) -> None:
        if self.scene is not None and not isinstance(self.scene, tuple):
            raise ValueError("synthetic.scene must be a list of object specs or null")
        require_probability(self.detection_score, "synthetic.detection_score")
        require_probability(self.depth_confidence, "synthetic.depth_confidence")
        jitter = _number(self.jitter, "synthetic.jitter")
        if not 0.0 <= jitter <= 0.25:
            raise ValueError("synthetic.jitter is outside [0, 0.25]")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> SyntheticSettings:
        """Build settings from the `synthetic` config section, refusing an unknown key."""
        reject_unknown_keys(mapping, {field.name for field in fields(cls)}, "synthetic")
        scene = mapping.get("scene")
        if scene is not None:
            scene = tuple(
                require_mapping(item, f"synthetic.scene[{index}]")
                for index, item in enumerate(require_sequence(scene, "synthetic.scene"))
            )
        return cls(**{**mapping, "scene": scene})


class SyntheticBackend(VisionBackend):
    """Deterministic annotation from image size/config and a small built-in scene; no model needed."""

    name = "synthetic"

    def __init__(self, config: Mapping[str, Any]) -> None:
        SyntheticSettings.from_mapping(annotation_section(config, "synthetic"))

    def analyze(self, image_path: str, image: ImageRecord, config: Mapping[str, Any]) -> BackendAnnotation:
        settings = SyntheticSettings.from_mapping(annotation_section(config, "synthetic"))
        objects = _synthetic_objects(settings, image)
        parameters = {"scene": "config" if settings.scene is not None else "builtin"}
        parameters["jitter"] = f"{settings.jitter:.3f}"
        annotation = BackendAnnotation(
            objects=objects,
            backend_runs=[
                BackendRun(
                    task="detection", model=_SYNTHETIC_MODEL, revision=_SYNTHETIC_REVISION, parameters=parameters
                )
            ],
            geometry=GeometryInfo(source="estimated_relative"),
        )
        annotation.validate()
        return annotation


def _synthetic_objects(settings: SyntheticSettings, image: ImageRecord) -> list[DetectedObject]:
    entries = settings.scene if settings.scene is not None else _BUILTIN_SCENE
    generator = random.Random(int(image.image_id[len("img_") :], 16)) if settings.jitter > 0.0 else None
    width, height = image.content.width, image.content.height
    objects: list[DetectedObject] = []
    for index, entry in enumerate(entries):
        where = f"synthetic.scene[{index}]"
        reject_unknown_keys(entry, _SCENE_OBJECT_KEYS, where)
        missing = sorted({"label", "label_th", "bbox"} - set(entry))
        if missing:
            raise ValueError(f"{where} is missing required key(s) {missing}")
        bbox = _scene_bbox(entry["bbox"], f"{where}.bbox", width, height)
        if generator is not None:
            bbox = _jitter_bbox(bbox, generator, settings.jitter, where)
        score = require_probability(entry.get("score", settings.detection_score), f"{where}.score")
        relative_depth = entry.get("relative_depth")
        if relative_depth is None:
            # Ground-plane proxy: an object whose box sits lower in the image is nearer.
            relative_depth = 1.0 - max(0.0, min(1.0, bbox[3]))
        else:
            relative_depth = require_probability(relative_depth, f"{where}.relative_depth")
        objects.append(
            DetectedObject(
                label=require_text(entry["label"], f"{where}.label"),
                label_th=require_text(entry["label_th"], f"{where}.label_th"),
                bbox=bbox,
                score=score,
                aliases=[
                    require_text(alias, f"{where}.aliases[]")
                    for alias in require_sequence(entry.get("aliases", []), f"{where}.aliases")
                ],
                attributes=[
                    Attribute.from_dict(require_mapping(item, f"{where}.attributes[{position}]"))
                    for position, item in enumerate(
                        require_sequence(entry.get("attributes", []), f"{where}.attributes")
                    )
                ],
                relative_depth=relative_depth,
                depth_confidence=settings.depth_confidence,
            )
        )
    return objects


def _scene_bbox(value: Any, where: str, width: int, height: int) -> list[float]:
    coordinates = _bbox(value, where)
    if any(coordinate > 1.0 for coordinate in coordinates):
        coordinates = [
            coordinates[0] / width,
            coordinates[1] / height,
            coordinates[2] / width,
            coordinates[3] / height,
        ]
    return coordinates


def _jitter_bbox(bbox: list[float], generator: random.Random, jitter: float, where: str) -> list[float]:
    shift_x = generator.uniform(-jitter, jitter)
    shift_y = generator.uniform(-jitter, jitter)
    shifted = (bbox[0] + shift_x, bbox[1] + shift_y, bbox[2] + shift_x, bbox[3] + shift_y)
    x1, y1, x2, y2 = (max(0.0, min(1.0, coordinate)) for coordinate in shifted)
    if not (x1 < x2 and y1 < y2):
        raise ValueError(f"{where} collapses after synthetic.jitter; use a smaller jitter or inset boxes")
    return [x1, y1, x2, y2]


class CompositeBackend(VisionBackend):
    """Run one vision expert per task: detection, then optional segmentation and depth.

    The expert objects are built from the config by `vision_models.build_backend`, so a
    heavy model loads once for the whole annotation run instead of once per image.
    """

    name = "composite"

    def __init__(
        self,
        detector: ObjectDetector | None,
        segmenter: ObjectSegmenter | None = None,
        depth_estimator: DepthEstimator | None = None,
    ) -> None:
        if detector is None:
            raise ValueError(
                "the composite backend needs a detector; set backend.detector (for example grounding_dino) "
                "or select the sidecar/synthetic backend"
            )
        self._detector = detector
        self._segmenter = segmenter
        self._depth_estimator = depth_estimator

    def analyze(self, image_path: str, image: ImageRecord, config: Mapping[str, Any]) -> BackendAnnotation:
        objects = self._detector.detect(image_path, image, config)
        runs = [self._detector.backend_run(config)]
        if self._segmenter is not None:
            objects = self._segmenter.segment(image_path, image, objects, config)
            runs.append(self._segmenter.backend_run(config))
        has_depth = False
        if self._depth_estimator is not None:
            estimate = self._depth_estimator.estimate(image_path, image, objects, config)
            objects = estimate.apply(objects)
            runs.append(self._depth_estimator.backend_run(config))
            has_depth = bool(estimate.relative_depths)
        annotation = BackendAnnotation(
            objects=objects,
            backend_runs=runs,
            geometry=GeometryInfo(source="estimated_relative" if has_depth else "none"),
        )
        annotation.validate()
        return annotation
