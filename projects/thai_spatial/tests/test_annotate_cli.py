"""Annotation CLI tests: sidecar scene graphs, resume, statistics and failure handling."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image as PILImage

from scripts.annotate import main
from tests import support
from thai_spatial.schemas import Domain, ImageRecord, ImageSource, SceneGraph, read_jsonl

TIMESTAMP = "2026-12-09T00:00:00Z"


def _write_image(root: Path, image_id: str) -> ImageRecord:
    target = root / "images" / f"{image_id}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    PILImage.new("RGB", (128, 96), (40, 80, 120)).save(target, format="PNG")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    base = support.make_image_record(image_id=image_id)
    payload = base.to_dict()
    payload.update(
        {
            "domain": Domain.GENERAL_REAL.value,
            "source": ImageSource.OPEN_IMAGES.value,
            "source_key": image_id,
            "source_url": f"https://open-images.example/{image_id}",
            "file_url": f"https://open-images.example/{image_id}.jpg",
            "content": {
                **payload["content"],
                "sha256": digest,
                "width": 128,
                "height": 96,
                "storage_path": f"images/{image_id}.png",
            },
        }
    )
    return ImageRecord.from_dict(payload)


def _write_sidecar(root: Path, image_id: str) -> None:
    directory = root / "annotations" / "open_images"
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "image_id": image_id,
        "source_key": f"openimages:{image_id}",
        "objects": [
            {
                "label": "person",
                "label_th": "คน",
                "bbox": [0.10, 0.20, 0.35, 0.90],
                "score": 0.94,
                "class_id": "/m/01g317",
                "attributes": [
                    {"name": "classifier_th", "value": "คน", "confidence": 1.0},
                    {"name": "occluded", "value": "false", "confidence": 1.0},
                ],
            },
            {
                "label": "cup",
                "label_th": "ถ้วย",
                "bbox": [0.44, 0.55, 0.55, 0.66],
                "score": 0.88,
                "class_id": "/m/02p0szs",
                "attributes": [
                    {"name": "classifier_th", "value": "ใบ", "confidence": 1.0},
                ],
            },
        ],
    }
    (directory / f"{image_id}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _cli_args(tmp_path: Path, images: Path, output: Path, stats: Path, **overrides: object) -> list[str]:
    args = [
        "--images",
        str(images),
        "--output",
        str(output),
        "--data-root",
        str(tmp_path / "data"),
        "--backend",
        "sidecar",
        "--config",
        "configs/data/annotation.yaml",
        "--set",
        "sidecar.path=annotations/{source}/{image_id}.json",
        "--set",
        "sidecar.model=open_images_v7",
        "--set",
        "sidecar.revision=validation",
        "--stats",
        str(stats),
    ]
    return [str(item) for item in args]


def test_annotate_builds_sidecar_scene_graphs_and_resumes(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parent.parent)
    data = tmp_path / "data"
    image_ok = _write_image(data, "img_" + "c" * 16)
    image_missing = _write_image(data, "img_" + "d" * 16)
    _write_sidecar(data, image_ok.image_id)
    images_path = tmp_path / "images.jsonl"
    from thai_spatial.schemas import write_jsonl

    write_jsonl(images_path, [image_ok, image_missing])
    output = tmp_path / "scenes.jsonl"
    stats_path = tmp_path / "annotation_stats.json"
    assert main(_cli_args(tmp_path, images_path, output, stats_path)) == 0
    graphs = list(read_jsonl(output, SceneGraph))
    assert [graph.image_id for graph in graphs] == [image_ok.image_id]
    assert {obj.label for obj in graphs[0].objects} == {"person", "cup"}
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["images_annotated"] == 1
    assert stats["images_skipped"] == 0
    assert len(stats["errors"]) == 1
    assert stats["backend"] == "sidecar"
    assert stats["objects"] >= 2
    assert (tmp_path / "scenes.affordance.jsonl").is_file()
    assert (tmp_path / "annotation.resolved.yaml").is_file()

    # A rerun resumes: the annotated image is skipped, the missing one errors again,
    # and the already-produced scene keeps the run successful.
    assert main(_cli_args(tmp_path, images_path, output, stats_path)) == 0
    resumed = json.loads(stats_path.read_text(encoding="utf-8"))
    assert resumed["images_skipped"] == 1
    assert resumed["images_annotated"] == 0
    assert len(list(read_jsonl(output, SceneGraph))) == 1


def test_annotate_reports_failure_when_nothing_is_produced(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parent.parent)
    data = tmp_path / "data"
    image = _write_image(data, "img_" + "e" * 16)
    images_path = tmp_path / "images.jsonl"
    from thai_spatial.schemas import write_jsonl

    write_jsonl(images_path, [image])
    output = tmp_path / "scenes.jsonl"
    exit_code = main(_cli_args(tmp_path, images_path, output, tmp_path / "stats.json"))
    assert exit_code == 1
    assert not output.exists() or not output.read_text(encoding="utf-8").strip()
