"""Annotation-backend contract tests: sidecar, synthetic, composite and model adapters."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from thai_spatial.config import load_config
from thai_spatial.data.annotation.backends import (
    BackendAnnotation,
    CompositeBackend,
    DepthEstimate,
    DepthLayerHint,
    DetectedObject,
    SidecarBackend,
    SidecarError,
    SidecarSettings,
    SyntheticBackend,
    SyntheticSettings,
    annotation_section,
    read_sidecar,
    reject_unknown_keys,
)
from thai_spatial.data.annotation.vision_models import (
    DepthAnythingV2Estimator,
    GroundingDinoDetector,
    GroundingDinoSettings,
    MaskStorageSettings,
    Sam2Segmenter,
    build_backend,
    build_detector,
)
from thai_spatial.paths import CONFIG_DIR
from thai_spatial.schemas import (
    Attribute,
    Attribution,
    BackendRun,
    ContentInfo,
    Domain,
    GeometryInfo,
    ImageRecord,
    ImageSource,
    LicenseDecision,
    LicenseInfo,
    MaskRef,
    Provenance,
)

TIMESTAMP = "2026-12-09T00:00:00Z"


def _image(*, image_id: str = "img_" + "a" * 16, width: int = 1024, height: int = 768) -> ImageRecord:
    return ImageRecord(
        image_id=image_id,
        domain=Domain.THAI_REAL,
        source=ImageSource.WIKIMEDIA_COMMONS,
        source_key="commons:File:Example.jpg",
        source_url="https://commons.wikimedia.org/wiki/File:Example.jpg",
        file_url="https://upload.wikimedia.org/example.jpg",
        license=LicenseInfo(
            id="cc-by-4.0",
            name="Creative Commons Attribution 4.0",
            decision=LicenseDecision.ALLOW,
            decision_reason="allowlisted",
            verified=True,
            verification_method="source_api",
            verified_at=TIMESTAMP,
        ),
        attribution=Attribution(
            attribution_text="Example Author, CC BY 4.0",
            source_page_url="https://example.org/page",
        ),
        content=ContentInfo(
            sha256="a" * 64,
            width=width,
            height=height,
            format="JPEG",
            bytes=1234,
            storage_path="images/example.jpg",
        ),
        provenance=Provenance(
            retrieved_at=TIMESTAMP,
            pipeline_version="0.1.0",
            config_hash="deadbeefdeadbeef",
        ),
    )


def _config(**sections: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "backend": {"kind": "synthetic", "detector": "grounding_dino", "segmenter": None, "depth": None},
        "sidecar": {
            "path": None,
            "suffix": ".json",
            "model": "rendered-pipeline",
            "revision": "1.0",
            "depth_confidence": 1.0,
        },
        "synthetic": {"scene": None, "jitter": 0.0, "detection_score": 0.92, "depth_confidence": 0.82},
        "grounding_dino": {
            "model": "IDEA-Research/grounding-dino-tiny",
            "revision": "main",
            "device": "cpu",
            "box_threshold": 0.30,
            "text_threshold": 0.25,
            "classes": [
                {"label": "cup", "label_th": "ถ้วย", "prompt": "cup", "aliases": ["mug"]},
                {"label": "plate", "label_th": "จาน", "prompt": "plate"},
            ],
        },
        "sam2": {"model": "facebook/sam2.1-hiera-tiny", "revision": "main", "device": "cpu"},
        "depth_anything_v2": {
            "model": "depth-anything/Depth-Anything-V2-Small-hf",
            "revision": "main",
            "device": "cpu",
            "confidence": 0.70,
        },
        "storage": {"masks": False, "mask_dir": "annotations/masks", "mask_format": "png"},
    }
    config.update(sections)
    return config


def _annotation_runs() -> list[BackendRun]:
    return [BackendRun(task="detection", model="synthetic", revision="1")]


def _detected(label: str = "cup", bbox: list[float] | None = None) -> DetectedObject:
    return DetectedObject(
        label=label,
        label_th="ถ้วย",
        bbox=bbox or [0.1, 0.1, 0.2, 0.2],
        score=0.9,
        relative_depth=0.1,
        depth_confidence=0.9,
    )


def _sidecar_payload() -> dict[str, Any]:
    return {
        "geometry": {
            "source": "exact_3d",
            "metric_geometry_available": True,
            "units": "m",
            "camera": {"fov_x_deg": 60.0},
        },
        "depth_layers": [{"layer": 0, "detection_indices": [0], "depth_range": [0.1, 0.1]}],
        "objects": [
            {
                "label": "cup",
                "label_th": "ถ้วย",
                "bbox": [0.10, 0.50, 0.20, 0.70],
                "score": 1.0,
                "class_id": "mug",
                "aliases": ["mug"],
                "attributes": [{"name": "colour", "value": "red", "confidence": 1.0}],
                "mask": {"path": "annotations/masks/cup.png", "format": "png", "confidence": 1.0},
                "relative_depth": 0.1,
                "depth_confidence": 1.0,
                "metric_depth_m": 0.4,
                "position_3d": [0.1, 0.2, 0.4],
            },
            {
                "label": "plate",
                "label_th": "จาน",
                "bbox": [0.50, 0.50, 0.70, 0.70],
                "score": 1.0,
                "relative_depth": 0.6,
            },
        ],
        "backend_runs": [{"task": "sidecar", "model": "blender-renderer", "revision": "1.2"}],
    }


def _write_sidecar(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


class TestDetectedObject:
    def test_accepts_a_full_detection_and_round_trips_values(self) -> None:
        scene_object = DetectedObject(
            label="cup",
            label_th="ถ้วย",
            bbox=[0.1, 0.2, 0.3, 0.4],
            score=0.8,
            class_id="mug",
            aliases=["mug"],
            attributes=[Attribute(name="colour", value="red", confidence=0.9)],
            mask=MaskRef(path="annotations/masks/cup.png", format="png", confidence=0.9),
            relative_depth=0.2,
            depth_confidence=0.85,
            metric_depth_m=1.5,
            position_3d=[0.1, 0.2, 1.5],
        )
        scene_object.validate()
        assert scene_object.label_th == "ถ้วย"
        assert scene_object.attributes[0].value == "red"

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"label": ""}, "label"),
            ({"label_th": ""}, "label_th"),
            ({"bbox": [0.4, 0.1, 0.2, 0.3]}, "ordered"),
            ({"bbox": [0.1, 0.1, 0.2]}, "x1, y1, x2, y2"),
            ({"score": 1.4}, "outside"),
            ({"relative_depth": 0.2, "depth_confidence": None}, "together"),
            ({"relative_depth": None}, "together"),
            ({"relative_depth": -0.1}, "outside"),
            ({"metric_depth_m": 0.0}, "positive"),
            ({"position_3d": [1.0, 2.0]}, "three coordinates"),
        ],
    )
    def test_refuses_malformed_detections(self, overrides: dict[str, Any], message: str) -> None:
        base = {
            "label": "cup",
            "label_th": "ถ้วย",
            "bbox": [0.1, 0.1, 0.2, 0.2],
            "score": 0.9,
            "relative_depth": 0.1,
            "depth_confidence": 0.9,
        }
        with pytest.raises(ValueError, match=message):
            DetectedObject(**{**base, **overrides}).validate()


class TestDepthEstimate:
    def test_apply_attaches_only_the_listed_detections(self) -> None:
        objects = [_detected(), _detected(), _detected()]
        estimate = DepthEstimate(relative_depths={0: 0.2, 2: 0.8}, confidence=0.7)
        updated = estimate.apply(objects)
        assert [scene_object.relative_depth for scene_object in updated] == [0.2, 0.1, 0.8]
        assert [scene_object.depth_confidence for scene_object in updated] == [0.7, 0.9, 0.7]

    def test_refuses_out_of_range_depth_and_index(self) -> None:
        with pytest.raises(ValueError, match="outside the 2 detections"):
            DepthEstimate(relative_depths={5: 0.5}, confidence=0.7).apply([_detected(), _detected()])
        with pytest.raises(ValueError, match="outside"):
            DepthEstimate(relative_depths={0: 1.5}, confidence=0.7).apply([_detected()])


class TestBackendAnnotation:
    def test_accepts_exact_geometry_and_rejects_metric_without_it(self) -> None:
        annotation = BackendAnnotation(
            objects=[_detected()], backend_runs=_annotation_runs(), geometry=GeometryInfo(source="estimated_relative")
        )
        annotation.validate()
        metric_object = DetectedObject(
            label="cup",
            label_th="ถ้วย",
            bbox=[0.1, 0.1, 0.2, 0.2],
            score=0.9,
            metric_depth_m=1.2,
        )
        with pytest.raises(ValueError, match="metric geometry"):
            BackendAnnotation(objects=[metric_object], backend_runs=_annotation_runs()).validate()

    def test_requires_provenance_and_depth_geometry_consistency(self) -> None:
        with pytest.raises(ValueError, match="backend_runs is empty"):
            BackendAnnotation(objects=[], backend_runs=[]).validate()
        with pytest.raises(ValueError, match="relative depth"):
            BackendAnnotation(objects=[_detected()], backend_runs=_annotation_runs()).validate()

    def test_depth_layer_hints_must_match_objects(self) -> None:
        with pytest.raises(ValueError, match="more than once"):
            BackendAnnotation(
                objects=[_detected(), _detected()],
                backend_runs=_annotation_runs(),
                geometry=GeometryInfo(source="estimated_relative"),
                depth_layers=[
                    DepthLayerHint(layer=0, detection_indices=[0]),
                    DepthLayerHint(layer=1, detection_indices=[0]),
                ],
            ).validate()
        with pytest.raises(ValueError, match="no relative depth"):
            BackendAnnotation(
                objects=[DetectedObject(label="cup", label_th="ถ้วย", bbox=[0.1, 0.1, 0.2, 0.2], score=0.9)],
                backend_runs=_annotation_runs(),
                geometry=GeometryInfo(source="estimated_relative"),
                depth_layers=[DepthLayerHint(layer=0, detection_indices=[0])],
            ).validate()


class TestSidecar:
    def test_read_sidecar_parses_exact_annotation(self, tmp_path: Path) -> None:
        source = _write_sidecar(tmp_path / "sidecars" / "img.json", _sidecar_payload())
        annotation = read_sidecar(source, default_run=_annotation_runs()[0])
        annotation.validate()
        assert annotation.geometry.source == "exact_3d"
        assert annotation.geometry.camera == {"fov_x_deg": 60.0}
        cup, plate = annotation.objects
        assert cup.metric_depth_m == 0.4
        assert cup.position_3d == [0.1, 0.2, 0.4]
        assert cup.attributes[0].name == "colour"
        assert cup.mask is not None and cup.mask.format == "png"
        assert plate.depth_confidence == 1.0  # fallback depth confidence
        assert annotation.depth_layers[0].detection_indices == [0]
        assert annotation.backend_runs[0].model == "blender-renderer"

    def test_sidecar_backend_reads_sibling_and_template_paths(self, tmp_path: Path) -> None:
        image = _image()
        image_path = tmp_path / "images" / "photo.png"
        _write_sidecar(image_path.with_suffix(".json"), _sidecar_payload())
        sibling_config = _config()
        sibling = SidecarBackend(sibling_config).analyze(str(image_path), image, sibling_config)
        assert sibling.geometry.source == "exact_3d"

        template_path = tmp_path / "annotations" / f"{image.image_id}.json"
        _write_sidecar(template_path, _sidecar_payload())
        template_config = copy.deepcopy(_config())
        template_config["sidecar"]["path"] = str(tmp_path / "annotations" / "{image_id}.json")
        template = SidecarBackend(template_config).analyze(str(image_path), image, template_config)
        assert [scene_object.label for scene_object in template.objects] == ["cup", "plate"]

    def test_sidecar_backend_reports_missing_files_and_bad_json(self, tmp_path: Path) -> None:
        config = _config()
        backend = SidecarBackend(config)
        with pytest.raises(SidecarError, match="not found"):
            backend.analyze(str(tmp_path / "missing.png"), _image(), config)
        bad = tmp_path / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        with pytest.raises(SidecarError, match="not valid JSON"):
            backend.analyze(str(tmp_path / "bad.png"), _image(), config)

    @pytest.mark.parametrize(
        ("mutate", "message"),
        [
            (lambda payload: payload["objects"][0].update({"unknown_key": 1}), "unknown key"),
            (lambda payload: payload["objects"][0].pop("label_th"), "missing required"),
            (lambda payload: payload.pop("objects"), "'objects'"),
            (lambda payload: payload.update({"image_id": "img_" + "b" * 16}), "does not match image"),
            (lambda payload: payload.update({"backend_runs": []}), "backend_runs"),
        ],
    )
    def test_read_sidecar_refuses_malformed_payloads(self, tmp_path: Path, mutate: Any, message: str) -> None:
        payload = _sidecar_payload()
        mutate(payload)
        source = _write_sidecar(tmp_path / "sidecar.json", payload)
        with pytest.raises(SidecarError, match=message):
            read_sidecar(source, expected_image_id="img_" + "a" * 16)
        with pytest.raises(SidecarError, match=message):
            read_sidecar(source, expected_image_id="img_" + "a" * 16, default_run=_annotation_runs()[0])

    def test_sidecar_settings_refuse_unknown_keys_and_bad_templates(self) -> None:
        with pytest.raises(ValueError, match="unknown key"):
            SidecarSettings.from_mapping({"nope": 1})
        with pytest.raises(ValueError, match="together"):
            SidecarSettings(model="renderer")
        with pytest.raises(ValueError, match="suffix"):
            SidecarSettings(suffix="json")
        with pytest.raises(ValueError, match="unknown placeholder"):
            SidecarSettings(path="{frame}.json").resolve_path("images/x.png", _image())


class TestSynthetic:
    def test_is_deterministic_and_covers_the_builtin_scene(self) -> None:
        config = _config()
        backend = SyntheticBackend(config)
        image = _image()
        first = backend.analyze("images/photo.png", image, config)
        second = backend.analyze("images/photo.png", image, config)
        assert first == second
        assert [scene_object.label for scene_object in first.objects] == [
            "table",
            "cup",
            "plate",
            "bottle",
            "chair",
            "person",
        ]
        assert first.geometry.source == "estimated_relative"
        assert {"table", "cup", "plate"} <= {scene_object.label for scene_object in first.objects}
        assert first.backend_runs[0].model == "synthetic"

    def test_jitter_is_deterministic_per_image(self) -> None:
        scene_config = _config()
        scene_config["synthetic"]["jitter"] = 0.05
        backend = SyntheticBackend(scene_config)
        first = backend.analyze("images/a.png", _image(), scene_config)
        repeat = backend.analyze("images/a.png", _image(), scene_config)
        other = backend.analyze("images/b.png", _image(image_id="img_" + "b" * 16), scene_config)
        assert first == repeat
        first_boxes = [scene_object.bbox for scene_object in first.objects]
        other_boxes = [scene_object.bbox for scene_object in other.objects]
        assert first_boxes != other_boxes

    def test_custom_scene_converts_pixel_boxes_and_derives_depth(self) -> None:
        scene_config = _config(
            synthetic={
                "scene": [
                    {
                        "label": "cup",
                        "label_th": "ถ้วย",
                        "bbox": [100, 200, 300, 400],
                        "score": 0.8,
                        "attributes": [{"name": "colour", "value": "red", "confidence": 0.9}],
                    }
                ],
                "jitter": 0.0,
                "detection_score": 0.92,
                "depth_confidence": 0.82,
            }
        )
        image = _image(width=1000, height=500)
        annotation = SyntheticBackend(scene_config).analyze("images/x.png", image, scene_config)
        cup = annotation.objects[0]
        assert cup.bbox == pytest.approx([0.1, 0.4, 0.3, 0.8])
        assert cup.relative_depth == pytest.approx(0.2)  # lower box is nearer
        assert cup.depth_confidence == 0.82
        assert cup.attributes[0].value == "red"

    def test_refuses_bad_scene_config(self) -> None:
        with pytest.raises(ValueError, match="unknown key"):
            SyntheticBackend(_config(synthetic={"scene": None, "jitter": 0.0, "detection_score": 0.9, "x": 1}))
        with pytest.raises(ValueError, match="jitter"):
            SyntheticBackend(_config(synthetic={"scene": None, "jitter": 0.5, "detection_score": 0.9}))
        with pytest.raises(ValueError, match="outside"):
            SyntheticBackend(_config(synthetic={"scene": None, "jitter": 0.0, "detection_score": 1.5}))
        bad_scene = _config(
            synthetic={"scene": [{"label": "cup", "label_th": "ถ้วย", "bbox": [0.1, 0.1, 0.2, 0.2], "nope": 1}]}
        )
        with pytest.raises(ValueError, match="unknown key"):
            SyntheticBackend(bad_scene).analyze("images/x.png", _image(), bad_scene)


class TestCompositeAndFactory:
    def test_factory_builds_runnable_backends(self) -> None:
        config = _config()
        synthetic = build_backend("synthetic", config)
        assert isinstance(synthetic, SyntheticBackend)
        assert synthetic.name == "synthetic"
        sidecar_config = _config(backend={"kind": "sidecar", "detector": None, "segmenter": None, "depth": None})
        assert isinstance(build_backend("sidecar", sidecar_config), SidecarBackend)
        composite_config = _config(
            backend={"kind": "composite", "detector": "grounding_dino", "segmenter": None, "depth": None}
        )
        composite = build_backend("composite", composite_config)
        assert isinstance(composite, CompositeBackend)
        assert composite.name == "composite"

    def test_factory_refuses_unknown_names_and_mismatched_kinds(self) -> None:
        config = _config()
        with pytest.raises(ValueError, match="unknown annotation backend"):
            build_backend("oracle", config)
        with pytest.raises(ValueError, match=r"does not match backend\.kind"):
            build_backend("sidecar", config)

    def test_composite_without_detector_fails_loudly(self) -> None:
        config = _config(backend={"kind": "composite", "detector": None, "segmenter": None, "depth": None})
        with pytest.raises(ValueError, match="needs a detector"):
            build_backend("composite", config)

    def test_composite_with_selected_experts_builds_without_heavy_dependencies(self) -> None:
        config = _config(backend={"kind": "composite", "detector": "grounding_dino", "segmenter": None, "depth": None})
        composite = build_backend("composite", config)
        assert isinstance(composite, CompositeBackend)

    def test_missing_vision_dependency_is_actionable(self) -> None:
        if importlib.util.find_spec("torch") is not None:
            pytest.skip("torch is installed, so the missing-dependency path cannot be exercised")
        config = _config()
        image = _image()
        with pytest.raises(RuntimeError, match="install the vision dependencies"):
            build_detector("grounding_dino", config).detect("images/x.png", image, config)
        storage_config = copy.deepcopy(config)
        storage_config["storage"]["masks"] = True
        segmenter = Sam2Segmenter(config)
        with pytest.raises(RuntimeError, match="install the vision dependencies"):
            segmenter.segment("images/x.png", image, [_detected()], storage_config)
        estimator = DepthAnythingV2Estimator(config)
        with pytest.raises(RuntimeError, match="install the vision dependencies"):
            estimator.estimate("images/x.png", image, [_detected()], config)

    def test_segmenter_skips_work_when_mask_storage_is_off(self) -> None:
        config = _config()
        image = _image()
        objects = [_detected()]
        assert Sam2Segmenter(config).segment("images/x.png", image, objects, config) == objects

    def test_adapter_settings_refuse_bad_config(self) -> None:
        bad_threshold = copy.deepcopy(_config())
        bad_threshold["grounding_dino"]["box_threshold"] = 1.5
        with pytest.raises(ValueError, match="box_threshold"):
            GroundingDinoDetector(bad_threshold)
        no_classes = copy.deepcopy(_config())
        no_classes["grounding_dino"]["classes"] = []
        with pytest.raises(ValueError, match="at least one class"):
            GroundingDinoDetector(no_classes)
        unknown_key = copy.deepcopy(_config())
        unknown_key["sam2"]["tile_size"] = 512
        with pytest.raises(ValueError, match="unknown key"):
            Sam2Segmenter(unknown_key)
        bad_mask_format = copy.deepcopy(_config())
        bad_mask_format["storage"]["mask_format"] = "npz"
        with pytest.raises(ValueError, match="mask_format"):
            MaskStorageSettings.from_mapping(bad_mask_format["storage"])
        bad_confidence = copy.deepcopy(_config())
        bad_confidence["depth_anything_v2"]["confidence"] = 2.0
        with pytest.raises(ValueError, match="confidence"):
            DepthAnythingV2Estimator(bad_confidence)
        with pytest.raises(ValueError, match="unknown detector"):
            build_detector("rtdetr", _config())

    def test_grounding_classes_map_detector_labels_to_thai(self) -> None:
        config = _config()
        settings = GroundingDinoSettings.from_mapping(config["grounding_dino"])
        assert settings.match("MUG").label == "cup"
        assert settings.match("plate.").label_th == "จาน"
        with pytest.raises(RuntimeError, match=r"outside grounding_dino\.classes"):
            settings.match("giraffe")

    def test_grounding_merged_token_labels_resolve_to_the_longest_prompt(self) -> None:
        settings = GroundingDinoSettings.from_mapping(
            {
                "model": "IDEA-Research/grounding-dino-tiny",
                "revision": "main",
                "classes": [
                    {"label": "person", "label_th": "คน", "prompt": "person"},
                    {"label": "woman", "label_th": "ผู้หญิง", "prompt": "woman"},
                    {"label": "market stall", "label_th": "แผงลอย", "prompt": "market stall"},
                    {"label": "market", "label_th": "ตลาด", "prompt": "market"},
                ],
            }
        )
        assert settings.match("person woman").label == "person"
        assert settings.match("market stall market").label == "market stall"
        assert settings.match("  WOMAN. ").label == "woman"
        assert settings.match_or_none("childodle") is None
        assert settings.match_or_none("light") is None
        assert settings.match_or_none("person woman").label == "person"


class TestHelpersAndConfigFile:
    def test_annotation_section_and_unknown_key_helper(self) -> None:
        assert annotation_section({}, "sidecar") == {}
        with pytest.raises(ValueError, match="must be a mapping"):
            annotation_section({"sidecar": []}, "sidecar")
        with pytest.raises(ValueError, match="unknown key"):
            reject_unknown_keys({"a": 1, "b": 2}, {"a"}, "demo")

    def test_committed_annotation_config_loads_and_builds(self) -> None:
        resolved = load_config(CONFIG_DIR / "data" / "annotation.yaml")
        config = resolved.data
        assert config["backend"]["kind"] in {"sidecar", "synthetic", "composite"}
        assert len(config["grounding_dino"]["classes"]) >= 4
        assert SyntheticSettings.from_mapping(config["synthetic"]).detection_score > 0.5
        backend = build_backend(config["backend"]["kind"], config)
        image = _image()
        annotation = backend.analyze("images/photo.png", image, config)
        assert annotation.objects
        assert annotation.backend_runs
