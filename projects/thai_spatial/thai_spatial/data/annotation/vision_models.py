"""Optional real-model adapters and the annotation-backend factory.

Grounding DINO (detection), SAM 2 (segmentation) and Depth Anything V2 (relative
depth) each need a heavy vision stack, so every third-party import happens inside
the call that needs it and a missing install raises a RuntimeError naming what to
install. Construction validates the config only, which keeps `build_backend`
usable in CPU-only environments; config errors surface before any model loads.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

from ...paths import data_root
from ...schemas import BackendRun, ImageRecord, MaskRef
from .backends import (
    CompositeBackend,
    DepthEstimate,
    DepthEstimator,
    DetectedObject,
    ObjectDetector,
    ObjectSegmenter,
    SidecarBackend,
    SyntheticBackend,
    VisionBackend,
    annotation_section,
    reject_unknown_keys,
    require_mapping,
    require_optional_text,
    require_probability,
    require_sequence,
    require_text,
)

_INSTALL_VISION = "pip install torch transformers pillow"
_BACKEND_NAMES = ("sidecar", "synthetic", "composite")


def _missing_dependency(feature: str, package: str) -> RuntimeError:
    """Return the RuntimeError a missing optional vision dependency raises."""
    return RuntimeError(
        f"{feature} needs {package}, which is not installed; install the vision dependencies "
        f"({_INSTALL_VISION}) or select the sidecar/synthetic backend in configs/data/annotation.yaml"
    )


def _torch(feature: str) -> Any:
    try:
        import torch  # noqa: PLC0415, RUF100  # optional heavy vision dependency
    except ImportError as exc:
        raise _missing_dependency(feature, "torch") from exc
    return torch


def _transformers(feature: str) -> Any:
    try:
        import transformers  # noqa: PLC0415, RUF100  # optional heavy vision dependency
    except ImportError as exc:
        raise _missing_dependency(feature, "transformers") from exc
    return transformers


def _transformers_attribute(transformers: Any, name: str, feature: str) -> Any:
    """Return one transformers symbol; an install too old to carry it raises."""
    try:
        return getattr(transformers, name)
    except AttributeError as exc:
        raise RuntimeError(
            f"{feature} needs transformers.{name}, which the installed transformers does not expose; "
            "upgrade it (pip install -U transformers)"
        ) from exc


def _pillow(feature: str) -> Any:
    try:
        from PIL import Image  # noqa: PLC0415, RUF100  # optional image dependency
    except ImportError as exc:
        raise _missing_dependency(feature, "Pillow") from exc
    return Image


def _numpy(feature: str) -> Any:
    try:
        import numpy  # noqa: PLC0415, RUF100  # optional dependency of the vision stack
    except ImportError as exc:
        raise _missing_dependency(feature, "numpy") from exc
    return numpy


def _load_picture(image_path: str, feature: str) -> Any:
    """Open one image as RGB; an unreadable path raises naming the backend."""
    camera = _pillow(feature)
    try:
        with camera.open(image_path) as handle:
            return handle.convert("RGB")
    except OSError as exc:
        raise RuntimeError(f"{feature} could not read image {image_path}: {exc}") from exc


def _move_to_device(inputs: Mapping[str, Any], device: Any) -> dict[str, Any]:
    """Move every tensor-like model input to `device`."""
    return {name: value.to(device) if hasattr(value, "to") else value for name, value in inputs.items()}


def _pixel_box(bbox: list[float], width: int, height: int) -> tuple[int, int, int, int] | None:
    """Convert a normalized xyxy box to integer pixel corners; an empty box returns None."""
    x1 = max(0, min(width, round(bbox[0] * width)))
    y1 = max(0, min(height, round(bbox[1] * height)))
    x2 = max(0, min(width, round(bbox[2] * width)))
    y2 = max(0, min(height, round(bbox[3] * height)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def _normalize_detector_label(label: str) -> str:
    """Lower-case a detector label and collapse its punctuation into single spaces."""
    cleaned = re.sub(r"[.,;:!?()\[\]{}\"']+", " ", label.strip().lower())
    return " ".join(cleaned.split())


@dataclass(frozen=True)
class PromptClass:
    """One grounded class phrase plus the canonical English and Thai labels recorded."""

    label: str
    label_th: str
    prompt: str
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        require_text(self.label, "grounding_dino.classes[].label")
        require_text(self.label_th, "grounding_dino.classes[].label_th")
        require_text(self.prompt, "grounding_dino.classes[].prompt")
        if not isinstance(self.aliases, tuple):
            raise ValueError("grounding_dino.classes[].aliases must be a tuple of strings")
        for alias in self.aliases:
            require_text(alias, "grounding_dino.classes[].aliases[]")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> PromptClass:
        """Build one class from YAML, refusing an unknown key."""
        reject_unknown_keys(mapping, {field.name for field in fields(cls)}, "grounding_dino.classes[]")
        payload = dict(mapping)
        if "aliases" in payload:
            payload["aliases"] = tuple(require_sequence(payload["aliases"], "grounding_dino.classes[].aliases"))
        return cls(**payload)

    @property
    def labels(self) -> set[str]:
        """Every lower-case surface form the detector may return for this class."""
        return {self.label.lower(), self.prompt.lower(), *(alias.lower() for alias in self.aliases)}


@dataclass(frozen=True)
class GroundingDinoSettings:
    """The `grounding_dino` config section: checkpoint, thresholds and grounded classes."""

    model: str = "IDEA-Research/grounding-dino-tiny"
    revision: str = "main"
    device: str = "cpu"
    box_threshold: float = 0.30
    text_threshold: float = 0.25
    classes: tuple[PromptClass, ...] = ()

    def __post_init__(self) -> None:
        require_text(self.model, "grounding_dino.model")
        require_text(self.revision, "grounding_dino.revision")
        require_text(self.device, "grounding_dino.device")
        require_probability(self.box_threshold, "grounding_dino.box_threshold")
        require_probability(self.text_threshold, "grounding_dino.text_threshold")
        if not isinstance(self.classes, tuple) or not self.classes:
            raise ValueError("grounding_dino.classes must list at least one class to ground")
        prompts = [prompt_class.prompt.lower() for prompt_class in self.classes]
        if len(set(prompts)) != len(prompts):
            raise ValueError("grounding_dino.classes repeats a prompt; every prompt must map to one label")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> GroundingDinoSettings:
        """Build settings from the `grounding_dino` config section, refusing an unknown key."""
        reject_unknown_keys(mapping, {field.name for field in fields(cls)}, "grounding_dino")
        payload = dict(mapping)
        if "classes" in payload:
            payload["classes"] = tuple(
                PromptClass.from_mapping(require_mapping(item, f"grounding_dino.classes[{index}]"))
                for index, item in enumerate(require_sequence(payload["classes"], "grounding_dino.classes"))
            )
        return cls(**payload)

    def match(self, detector_label: str) -> PromptClass:
        """Return the configured class a detector label names; an unknown label raises.

        Grounding DINO can merge adjacent prompt tokens into one label ("person woman",
        "market stall market"), so after an exact surface match the longest configured
        surface contained in the label wins. Only a label naming no configured class
        raises, which is the config-mismatch signal worth failing loud on.
        """
        matched = self.match_or_none(detector_label)
        if matched is not None:
            return matched
        configured = [prompt_class.prompt for prompt_class in self.classes]
        raise RuntimeError(
            f"Grounding DINO returned label {detector_label!r} outside grounding_dino.classes {configured}; "
            "add it to the classes list"
        )

    def match_or_none(self, detector_label: str) -> PromptClass | None:
        """Match a detector label, or return None for a label outside the vocabulary.

        Grounding DINO occasionally emits a low-confidence label that concatenates
        prompt tokens ("light", "childodle"); the detector skips those boxes instead
        of failing the whole image, while a label matching nothing at all still
        raises from `match`.
        """
        normalized = _normalize_detector_label(detector_label)
        if not normalized:
            return None
        for prompt_class in self.classes:
            if normalized in prompt_class.labels:
                return prompt_class
        best: tuple[int, PromptClass] | None = None
        for prompt_class in self.classes:
            for surface in prompt_class.labels:
                match = re.search(rf"(?<![a-z0-9]){re.escape(surface)}(?![a-z0-9])", normalized)
                if match is not None and (best is None or len(surface) > best[0]):
                    best = (len(surface), prompt_class)
        return best[1] if best is not None else None


@dataclass(frozen=True)
class Sam2Settings:
    """The `sam2` config section: the promptable segmentation checkpoint to load."""

    model: str = "facebook/sam2.1-hiera-tiny"
    revision: str = "main"
    device: str = "cpu"

    def __post_init__(self) -> None:
        require_text(self.model, "sam2.model")
        require_text(self.revision, "sam2.revision")
        require_text(self.device, "sam2.device")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> Sam2Settings:
        """Build settings from the `sam2` config section, refusing an unknown key."""
        reject_unknown_keys(mapping, {field.name for field in fields(cls)}, "sam2")
        return cls(**mapping)


@dataclass(frozen=True)
class DepthAnythingSettings:
    """The `depth_anything_v2` config section: the relative-depth checkpoint and its confidence."""

    model: str = "depth-anything/Depth-Anything-V2-Small-hf"
    revision: str = "main"
    device: str = "cpu"
    confidence: float = 0.70

    def __post_init__(self) -> None:
        require_text(self.model, "depth_anything_v2.model")
        require_text(self.revision, "depth_anything_v2.revision")
        require_text(self.device, "depth_anything_v2.device")
        require_probability(self.confidence, "depth_anything_v2.confidence")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> DepthAnythingSettings:
        """Build settings from the `depth_anything_v2` config section, refusing an unknown key."""
        reject_unknown_keys(mapping, {field.name for field in fields(cls)}, "depth_anything_v2")
        return cls(**mapping)


@dataclass(frozen=True)
class MaskStorageSettings:
    """The `storage` config section: whether mask files are written and where."""

    masks: bool = False
    mask_dir: str = "annotations/masks"
    mask_format: str = "png"

    def __post_init__(self) -> None:
        if not isinstance(self.masks, bool):
            raise ValueError("storage.masks must be a boolean")
        require_text(self.mask_dir, "storage.mask_dir")
        if self.mask_format != "png":
            raise ValueError("storage.mask_format must be 'png'; the SAM 2 adapter writes PNG masks")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> MaskStorageSettings:
        """Build settings from the `storage` config section, refusing an unknown key."""
        reject_unknown_keys(mapping, {field.name for field in fields(cls)}, "storage")
        return cls(**mapping)


@dataclass(frozen=True)
class BackendSelection:
    """The `backend` config section: the interchangeable backend and its composite stages."""

    kind: str = "sidecar"
    detector: str | None = None
    segmenter: str | None = None
    depth: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in _BACKEND_NAMES:
            raise ValueError(f"backend.kind is {self.kind!r}; choose one of {list(_BACKEND_NAMES)}")
        for name in ("detector", "segmenter", "depth"):
            require_optional_text(getattr(self, name), f"backend.{name}")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> BackendSelection:
        """Build settings from the `backend` config section, refusing an unknown key."""
        reject_unknown_keys(mapping, {field.name for field in fields(cls)}, "backend")
        return cls(**mapping)


class GroundingDinoDetector:
    """Grounding DINO zero-shot detector over the configured Thai scene classes."""

    name = "grounding_dino"

    def __init__(self, config: Mapping[str, Any]) -> None:
        GroundingDinoSettings.from_mapping(annotation_section(config, "grounding_dino"))
        self._cache: dict[tuple[str, str, str], tuple[Any, Any, Any]] = {}

    def backend_run(self, config: Mapping[str, Any]) -> BackendRun:
        """Return the provenance row for this detector."""
        settings = self._settings(config)
        return BackendRun(
            task="detection",
            model=settings.model,
            revision=settings.revision,
            parameters={
                "box_threshold": f"{settings.box_threshold:.2f}",
                "text_threshold": f"{settings.text_threshold:.2f}",
                "classes": str(len(settings.classes)),
            },
        )

    def detect(self, image_path: str, image: ImageRecord, config: Mapping[str, Any]) -> list[DetectedObject]:
        """Detect the configured classes in `image_path`."""
        settings = self._settings(config)
        torch, processor, model = self._load(settings)
        picture = _load_picture(image_path, "Grounding DINO")
        prompt = ". ".join(prompt_class.prompt for prompt_class in settings.classes) + "."
        inputs = processor(images=picture, text=prompt, return_tensors="pt")
        inputs = _move_to_device(inputs, torch.device(settings.device))
        with torch.no_grad():
            outputs = model(**inputs)
        # Current transformers names the box cut-off `threshold` and returns `text_labels`;
        # both spellings are read so an upgrade cannot silently drop detections.
        results = processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=settings.box_threshold,
            text_threshold=settings.text_threshold,
            target_sizes=[picture.size[::-1]],
        )[0]
        labels = results.get("text_labels", results.get("labels"))
        width, height = picture.size
        objects: list[DetectedObject] = []
        unmatched = 0
        for box, score, raw_label in zip(
            results["boxes"].cpu().tolist(), results["scores"].cpu().tolist(), labels, strict=True
        ):
            prompt_class = settings.match_or_none(str(raw_label))
            if prompt_class is None:
                unmatched += 1
                continue
            objects.append(
                DetectedObject(
                    label=prompt_class.label,
                    label_th=prompt_class.label_th,
                    bbox=[
                        float(box[0]) / width,
                        float(box[1]) / height,
                        float(box[2]) / width,
                        float(box[3]) / height,
                    ],
                    score=float(score),
                    class_id=prompt_class.prompt,
                    aliases=list(prompt_class.aliases),
                )
            )
        if not objects and unmatched:
            # Every box named a class outside the configured vocabulary: the config,
            # not this image, is wrong, so fail loud with the matching diagnostic.
            settings.match(str(labels[0]))
        for scene_object in objects:
            scene_object.validate()
        return objects

    def _settings(self, config: Mapping[str, Any]) -> GroundingDinoSettings:
        return GroundingDinoSettings.from_mapping(annotation_section(config, "grounding_dino"))

    def _load(self, settings: GroundingDinoSettings) -> tuple[Any, Any, Any]:
        key = (settings.model, settings.revision, settings.device)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        torch = _torch("Grounding DINO")
        transformers = _transformers("Grounding DINO")
        processor_class = _transformers_attribute(transformers, "AutoProcessor", "Grounding DINO")
        model_class = _transformers_attribute(transformers, "AutoModelForZeroShotObjectDetection", "Grounding DINO")
        processor = processor_class.from_pretrained(settings.model, revision=settings.revision)
        model = model_class.from_pretrained(settings.model, revision=settings.revision)
        model = model.to(torch.device(settings.device)).eval()
        self._cache[key] = (torch, processor, model)
        return self._cache[key]


class Sam2Segmenter:
    """SAM 2 box-prompted masks for detected objects; writes PNG masks when storage is enabled."""

    name = "sam2"

    def __init__(self, config: Mapping[str, Any]) -> None:
        Sam2Settings.from_mapping(annotation_section(config, "sam2"))
        MaskStorageSettings.from_mapping(annotation_section(config, "storage"))
        self._cache: dict[tuple[str, str, str], tuple[Any, Any, Any]] = {}

    def backend_run(self, config: Mapping[str, Any]) -> BackendRun:
        """Return the provenance row for this segmenter."""
        settings = self._settings(config)
        storage = MaskStorageSettings.from_mapping(annotation_section(config, "storage"))
        return BackendRun(
            task="segmentation",
            model=settings.model,
            revision=settings.revision,
            parameters={"masks_stored": "true" if storage.masks else "false"},
        )

    def segment(
        self,
        image_path: str,
        image: ImageRecord,
        objects: Sequence[DetectedObject],
        config: Mapping[str, Any],
    ) -> list[DetectedObject]:
        """Return the detections with a stored mask attached where storage is enabled."""
        storage = MaskStorageSettings.from_mapping(annotation_section(config, "storage"))
        if not objects or not storage.masks:
            return list(objects)
        settings = self._settings(config)
        torch, processor, model = self._load(settings)
        picture = _load_picture(image_path, "SAM 2")
        width, height = picture.size
        boxes: list[list[int]] = []
        for scene_object in objects:
            box = _pixel_box(scene_object.bbox, width, height)
            if box is None:
                raise RuntimeError(f"SAM 2 cannot segment {scene_object.label!r}: its box is empty after clipping")
            boxes.append(list(box))
        inputs = processor(images=picture, input_boxes=[boxes], return_tensors="pt")
        inputs = _move_to_device(inputs, torch.device(settings.device))
        with torch.no_grad():
            outputs = model(**inputs, multimask_output=False)
        masks = processor.post_process_masks(
            outputs.pred_masks, inputs["original_sizes"], inputs["reshaped_input_sizes"]
        )[0]
        iou_scores = getattr(outputs, "iou_scores", None)
        numpy = _numpy("SAM 2")
        camera = _pillow("SAM 2")
        mask_dir = Path(storage.mask_dir) / image.image_id
        target_dir = data_root() / mask_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        updated: list[DetectedObject] = []
        for index, scene_object in enumerate(objects):
            # Post-processed SAM masks are logits in the current transformers port, so 0.0
            # is the decision threshold; the point batch holds one mask per input box.
            binary = numpy.asarray(masks[index][0].detach().cpu() > 0.0, dtype="uint8") * 255
            mask_name = f"{index + 1:03d}.png"
            camera.fromarray(binary, mode="L").save(target_dir / mask_name)
            iou_score = None if iou_scores is None else float(iou_scores[0, index].detach().cpu().max())
            confidence = scene_object.score if iou_score is None else iou_score
            updated.append(
                replace(
                    scene_object,
                    mask=MaskRef(path=(mask_dir / mask_name).as_posix(), format="png", confidence=_clamp(confidence)),
                )
            )
        return updated

    def _settings(self, config: Mapping[str, Any]) -> Sam2Settings:
        return Sam2Settings.from_mapping(annotation_section(config, "sam2"))

    def _load(self, settings: Sam2Settings) -> tuple[Any, Any, Any]:
        key = (settings.model, settings.revision, settings.device)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        torch = _torch("SAM 2")
        transformers = _transformers("SAM 2")
        processor_class = _transformers_attribute(transformers, "Sam2Processor", "SAM 2")
        model_class = _transformers_attribute(transformers, "Sam2Model", "SAM 2")
        processor = processor_class.from_pretrained(settings.model, revision=settings.revision)
        model = model_class.from_pretrained(settings.model, revision=settings.revision)
        model = model.to(torch.device(settings.device)).eval()
        self._cache[key] = (torch, processor, model)
        return self._cache[key]


class DepthAnythingV2Estimator:
    """Depth Anything V2 Small relative depth, reduced to one median depth per detection box."""

    name = "depth_anything_v2"

    def __init__(self, config: Mapping[str, Any]) -> None:
        DepthAnythingSettings.from_mapping(annotation_section(config, "depth_anything_v2"))
        self._cache: dict[tuple[str, str, str], tuple[Any, Any, Any]] = {}

    def backend_run(self, config: Mapping[str, Any]) -> BackendRun:
        """Return the provenance row for this depth estimator."""
        settings = self._settings(config)
        return BackendRun(
            task="depth",
            model=settings.model,
            revision=settings.revision,
            parameters={"confidence": f"{settings.confidence:.2f}"},
        )

    def estimate(
        self,
        image_path: str,
        image: ImageRecord,
        objects: Sequence[DetectedObject],
        config: Mapping[str, Any],
    ) -> DepthEstimate:
        """Estimate relative depth for every detection box, nearest 0 and farthest 1."""
        settings = self._settings(config)
        if not objects:
            return DepthEstimate(relative_depths={}, confidence=settings.confidence)
        torch, processor, model = self._load(settings)
        picture = _load_picture(image_path, "Depth Anything V2")
        inputs = processor(images=picture, return_tensors="pt")
        inputs = _move_to_device(inputs, torch.device(settings.device))
        with torch.no_grad():
            outputs = model(**inputs)
        predicted = outputs.predicted_depth
        resized = torch.nn.functional.interpolate(
            predicted.unsqueeze(1),
            size=(picture.height, picture.width),
            mode="bicubic",
            align_corners=False,
        )
        numpy = _numpy("Depth Anything V2")
        depth = numpy.asarray(resized.squeeze(1).squeeze(0).detach().cpu(), dtype="float64")
        # Depth Anything V2's relative checkpoints predict inverse depth: larger means nearer.
        near, far = float(depth.min()), float(depth.max())
        scale = (far - near) or 1.0
        relative = 1.0 - (depth - near) / scale
        relative_depths: dict[int, float] = {}
        for index, scene_object in enumerate(objects):
            box = _pixel_box(scene_object.bbox, picture.width, picture.height)
            if box is None:
                continue
            x1, y1, x2, y2 = box
            region = relative[y1:y2, x1:x2]
            if region.size == 0:
                continue
            relative_depths[index] = float(numpy.clip(numpy.median(region), 0.0, 1.0))
        return DepthEstimate(relative_depths=relative_depths, confidence=settings.confidence)

    def _settings(self, config: Mapping[str, Any]) -> DepthAnythingSettings:
        return DepthAnythingSettings.from_mapping(annotation_section(config, "depth_anything_v2"))

    def _load(self, settings: DepthAnythingSettings) -> tuple[Any, Any, Any]:
        key = (settings.model, settings.revision, settings.device)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        torch = _torch("Depth Anything V2")
        transformers = _transformers("Depth Anything V2")
        # The official Depth Anything V2 Small weights are published in transformers
        # form as the `-hf` checkpoint, so the Auto classes read them directly.
        processor_class = _transformers_attribute(transformers, "AutoImageProcessor", "Depth Anything V2")
        model_class = _transformers_attribute(transformers, "AutoModelForDepthEstimation", "Depth Anything V2")
        processor = processor_class.from_pretrained(settings.model, revision=settings.revision)
        model = model_class.from_pretrained(settings.model, revision=settings.revision)
        model = model.to(torch.device(settings.device)).eval()
        self._cache[key] = (torch, processor, model)
        return self._cache[key]


_DETECTOR_CLASSES: dict[str, type[GroundingDinoDetector]] = {"grounding_dino": GroundingDinoDetector}
_SEGMENTER_CLASSES: dict[str, type[Sam2Segmenter]] = {"sam2": Sam2Segmenter}
_DEPTH_CLASSES: dict[str, type[DepthAnythingV2Estimator]] = {"depth_anything_v2": DepthAnythingV2Estimator}


def build_detector(name: str, config: Mapping[str, Any]) -> ObjectDetector:
    """Build the detector task expert `name`; an unknown name lists the supported ones."""
    factory = _DETECTOR_CLASSES.get(name)
    if factory is None:
        raise ValueError(f"unknown detector {name!r}; supported detectors are {sorted(_DETECTOR_CLASSES)}")
    return factory(config)


def build_segmenter(name: str, config: Mapping[str, Any]) -> ObjectSegmenter:
    """Build the segmenter task expert `name`; an unknown name lists the supported ones."""
    factory = _SEGMENTER_CLASSES.get(name)
    if factory is None:
        raise ValueError(f"unknown segmenter {name!r}; supported segmenters are {sorted(_SEGMENTER_CLASSES)}")
    return factory(config)


def build_depth_estimator(name: str, config: Mapping[str, Any]) -> DepthEstimator:
    """Build the depth task expert `name`; an unknown name lists the supported ones."""
    factory = _DEPTH_CLASSES.get(name)
    if factory is None:
        raise ValueError(f"unknown depth estimator {name!r}; supported estimators are {sorted(_DEPTH_CLASSES)}")
    return factory(config)


def build_backend(name: str, config: Mapping[str, Any]) -> VisionBackend:
    """Build the interchangeable annotation backend `name` from the annotation config mapping.

    `sidecar` and `synthetic` need no third-party package. `composite` builds one
    task expert per stage configured under `backend`; the experts validate their
    settings here and import their heavy stack only when an image is annotated.
    """
    if name not in _BACKEND_NAMES:
        raise ValueError(f"unknown annotation backend {name!r}; choose one of {list(_BACKEND_NAMES)}")
    selection = BackendSelection.from_mapping(annotation_section(config, "backend"))
    if selection.kind != name:
        raise ValueError(
            f"backend {name!r} does not match backend.kind {selection.kind!r} in the config; "
            "pass backend.kind as the name"
        )
    if name == "sidecar":
        return SidecarBackend(config)
    if name == "synthetic":
        return SyntheticBackend(config)
    return CompositeBackend(
        detector=build_detector(selection.detector, config) if selection.detector is not None else None,
        segmenter=build_segmenter(selection.segmenter, config) if selection.segmenter is not None else None,
        depth_estimator=(build_depth_estimator(selection.depth, config) if selection.depth is not None else None),
    )
