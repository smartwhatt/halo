"""Collector-written source annotations must be readable by the sidecar backend.

The collection pipeline writes `<data_root>/annotations/<source>/<image_id>.json` as
`{"image_id", "source_key", "objects": [...]}`; the annotation pipeline reads it with
`SidecarBackend` to build a scene graph. These tests pin that contract, including the
per-object dialect the Open Images adapter produces and the strictness of unknown keys.
"""

from __future__ import annotations

import json

import pytest

from thai_spatial.data.annotation.backends import (
    BackendAnnotation,
    SidecarBackend,
    SidecarError,
    read_sidecar,
)
from thai_spatial.schemas import BackendRun, Domain, ImageRecord, ImageSource


def _payload(image_id: str = "img_" + "a" * 16) -> dict:
    return {
        "image_id": image_id,
        "source_key": "openimages:0001",
        "objects": [
            {
                "label": "person",
                "label_th": "คน",
                "bbox": [0.10, 0.20, 0.40, 0.80],
                "score": 0.92,
                "class_id": "/m/01g317",
                "attributes": [
                    {"name": "occluded", "value": "false", "confidence": 1.0},
                    {"name": "truncated", "value": "false", "confidence": 1.0},
                    {"name": "classifier_th", "value": "คน", "confidence": 1.0},
                ],
            },
            {
                "label": "cup",
                "label_th": "ถ้วย",
                "bbox": [0.50, 0.55, 0.58, 0.64],
                "score": 0.81,
                "class_id": "/m/02p0szs",
                "attributes": [],
            },
        ],
    }


def test_collector_annotation_payload_is_readable(tmp_path) -> None:
    path = tmp_path / "img.json"
    path.write_text(json.dumps(_payload(), ensure_ascii=False), encoding="utf-8")
    annotation = read_sidecar(
        path,
        expected_image_id="img_" + "a" * 16,
        default_run=BackendRun(task="sidecar", model="open_images_v7", revision="v7"),
    )
    assert isinstance(annotation, BackendAnnotation)
    assert [detected.label for detected in annotation.objects] == ["person", "cup"]
    assert [detected.label_th for detected in annotation.objects] == ["คน", "ถ้วย"]
    assert annotation.objects[0].bbox == pytest.approx([0.10, 0.20, 0.40, 0.80])
    assert annotation.objects[0].score == pytest.approx(0.92)
    assert annotation.objects[0].class_id == "/m/01g317"
    assert annotation.backend_runs[0].model == "open_images_v7"


def test_source_key_is_the_only_extra_envelope_key_allowed(tmp_path) -> None:
    payload = _payload()
    payload["unexpected"] = "value"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SidecarError, match="unknown key"):
        read_sidecar(path, default_run=BackendRun(task="sidecar", model="open_images_v7", revision="v7"))


def test_annotation_without_backend_run_is_still_refused(tmp_path) -> None:
    path = tmp_path / "no-run.json"
    path.write_text(json.dumps(_payload()), encoding="utf-8")
    with pytest.raises(SidecarError, match="backend_runs"):
        read_sidecar(path)


def test_source_placeholder_resolves_collector_annotations(tmp_path, monkeypatch) -> None:
    """The collector layout `annotations/<source>/<image_id>.json` is addressable by template."""
    from tests import support

    data_root = tmp_path / "data"
    annotation_dir = data_root / "annotations" / "open_images"
    annotation_dir.mkdir(parents=True)
    image_id = "img_" + "b" * 16
    payload = _payload(image_id)
    (annotation_dir / f"{image_id}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("THAI_SPATIAL_DATA_ROOT", str(data_root))
    image = support.make_image_record(image_id=image_id)
    image = ImageRecord.from_dict(
        {
            **image.to_dict(),
            "domain": Domain.GENERAL_REAL.value,
            "source": ImageSource.OPEN_IMAGES.value,
        }
    )
    config = {
        "backend": {"kind": "sidecar"},
        "sidecar": {
            "path": "annotations/{source}/{image_id}.json",
            "model": "open_images_v7",
            "revision": "validation",
        },
    }
    backend = SidecarBackend(config)
    annotation = backend.analyze(str(data_root / "images" / "x.jpg"), image, config)
    assert [detected.label for detected in annotation.objects] == ["person", "cup"]
    assert annotation.backend_runs[0].model == "open_images_v7"
