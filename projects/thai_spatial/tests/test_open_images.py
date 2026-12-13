"""Open Images adapter tests: CSV join, box selection, annotations and URL caching.

The adapter reads plain CSV files, so the tests write small fixtures in `tmp_path`
and point the config at them; one test serves the same fixtures over a local HTTP
server to prove that URL sources are cached under the data root.
"""

from __future__ import annotations

import csv
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import pytest
import yaml

from thai_spatial.config import ResolvedConfig, load_config
from thai_spatial.data.annotation.backends import read_sidecar
from thai_spatial.data.collectors.license import LicensePolicy
from thai_spatial.data.collectors.open_images import OpenImagesAdapter, OpenImagesSettings, _download_urls
from thai_spatial.schemas import BackendRun, ImageSource, LicenseDecision, VerificationMethod

METADATA_COLUMNS = [
    "ImageID",
    "Subset",
    "OriginalURL",
    "OriginalLandingURL",
    "License",
    "AuthorProfileURL",
    "Author",
    "Title",
    "OriginalSize",
    "OriginalMD5",
    "Thumbnail300KURL",
    "Rotation",
]
BBOX_COLUMNS = [
    "ImageID",
    "Source",
    "LabelName",
    "Confidence",
    "XMin",
    "XMax",
    "YMin",
    "YMax",
    "IsOccluded",
    "IsTruncated",
    "IsGroupOf",
    "IsDepiction",
    "IsInside",
]
CLASS_COLUMNS = ["LabelName", "DisplayName"]

LABELS = {
    "/m/person": "Person",
    "/m/car": "Car",
    "/m/table": "Table",
    "/m/chair": "Chair",
    "/m/dog": "Dog",
    "/m/juice": "Juice",
    "/m/cocktail": "Cocktail",
    "/m/tablet": "Tablet",
}


def _metadata_row(image_id: str, *, author: str = "Alice", size: int = 123_456) -> dict[str, str]:
    return {
        "ImageID": image_id,
        "Subset": "validation",
        "OriginalURL": f"https://farm.example/{image_id}.jpg",
        "OriginalLandingURL": f"https://flickr.example/{image_id}",
        "License": "https://creativecommons.org/licenses/by/2.0/",
        "AuthorProfileURL": "https://flickr.example/author/",
        "Author": author,
        "Title": f"Scene {image_id}",
        "OriginalSize": str(size),
        "OriginalMD5": f"md5-{image_id}",
        "Thumbnail300KURL": "",
        "Rotation": "0",
    }


def _detection_row(
    image_id: str,
    label_id: str,
    confidence: float,
    box: tuple[float, float, float, float],
    *,
    occluded: int = 0,
    truncated: int = 0,
    group_of: int = 0,
    depiction: int = 0,
) -> dict[str, str]:
    xmin, xmax, ymin, ymax = box
    return {
        "ImageID": image_id,
        "Source": "xclick",
        "LabelName": label_id,
        "Confidence": str(confidence),
        "XMin": str(xmin),
        "XMax": str(xmax),
        "YMin": str(ymin),
        "YMax": str(ymax),
        "IsOccluded": str(occluded),
        "IsTruncated": str(truncated),
        "IsGroupOf": str(group_of),
        "IsDepiction": str(depiction),
        "IsInside": "0",
    }


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _fixture_csvs(tmp_path: Path) -> dict[str, Path]:
    metadata = [
        _metadata_row("img_a"),
        _metadata_row("img_b"),
        _metadata_row("img_c"),
        _metadata_row("img_d"),
        _metadata_row("img_e"),
        _metadata_row("img_f"),
        _metadata_row("img_g"),
    ]
    detections = [
        _detection_row("img_a", "/m/person", 0.9, (0.10, 0.30, 0.20, 0.40)),
        _detection_row("img_a", "/m/person", 0.9, (0.10, 0.30, 0.20, 0.40)),  # duplicate box
        _detection_row("img_a", "/m/table", 0.7, (0.50, 0.70, 0.10, 0.30), truncated=1),
        _detection_row("img_a", "/m/chair", 0.6, (0.10, 0.25, 0.60, 0.90), group_of=1),
        _detection_row("img_a", "/m/dog", 0.4, (0.70, 0.90, 0.50, 0.70)),  # below floor
        _detection_row("img_a", "/m/dog", 0.99, (0.70, 0.90, 0.50, 0.70), depiction=1),
        _detection_row("img_b", "/m/person", 0.9, (0.10, 0.30, 0.20, 0.40)),
        _detection_row("img_b", "/m/table", 0.9, (0.40, 0.60, 0.20, 0.40)),
        _detection_row("img_c", "/m/car", 0.95, (0.10, 0.40, 0.10, 0.50)),
        _detection_row("img_c", "/m/car", 0.80, (0.50, 0.80, 0.10, 0.50)),
        _detection_row("img_c", "/m/person", 0.90, (0.15, 0.25, 0.10, 0.45)),
        _detection_row("img_c", "/m/table", 0.70, (0.30, 0.60, 0.60, 0.85)),
        _detection_row("img_d", "/m/person", 0.90, (0.10, 0.30, 0.20, 0.40)),
        _detection_row("img_d", "/m/car", 0.99, (0.10, 0.30, 0.20, 0.40), depiction=1),
        _detection_row("img_d", "/m/table", 0.10, (0.10, 0.30, 0.20, 0.40)),
        _detection_row("img_f", "/m/person", 0.90, (0.10, 0.30, 0.20, 0.40)),
        _detection_row("img_f", "/m/table", 0.80, (0.40, 0.60, 0.20, 0.40)),
        _detection_row("img_f", "/m/juice", 0.70, (0.60, 0.80, 0.10, 0.30)),
        # img_g: one mapped label out of four, below the default mapped-label ratio.
        _detection_row("img_g", "/m/person", 0.90, (0.10, 0.30, 0.20, 0.40)),
        _detection_row("img_g", "/m/juice", 0.80, (0.40, 0.60, 0.20, 0.40)),
        _detection_row("img_g", "/m/cocktail", 0.70, (0.60, 0.80, 0.10, 0.30)),
        _detection_row("img_g", "/m/tablet", 0.60, (0.10, 0.30, 0.50, 0.70)),
    ]
    class_rows = [{"LabelName": label_id, "DisplayName": name} for label_id, name in LABELS.items()]
    return {
        "metadata": _write_csv(tmp_path / "metadata.csv", METADATA_COLUMNS, metadata),
        "bbox": _write_csv(tmp_path / "bbox.csv", BBOX_COLUMNS, detections),
        "classes": _write_csv(tmp_path / "classes.csv", CLASS_COLUMNS, class_rows),
    }


def _write_config(
    tmp_path: Path,
    csvs: dict[str, Path] | None = None,
    *,
    metadata_url: str | None = None,
    bbox_url: str | None = None,
    class_names_url: str | None = None,
    **overrides: object,
) -> ResolvedConfig:
    section: dict[str, object] = {
        "metadata_url": str(csvs["metadata"]) if csvs else metadata_url,
        "bbox_url": str(csvs["bbox"]) if csvs else bbox_url,
        "class_names_url": str(csvs["classes"]) if csvs else class_names_url,
        "image_url_template": "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg",
        "split": "validation",
        "user_agent": "thai-spatial-test/0.1",
        "min_objects": 3,
        "max_objects": 5,
        "preferred_labels": ["Person", "Car"],
        "confidence_floor": 0.5,
        "min_thai_label_ratio": 0.5,
        "max_api_interval_seconds": 0.0,
        "request_timeout": 5.0,
        "cache_dir": "cache/open_images",
    }
    section.update(overrides)
    path = tmp_path / "collect.yaml"
    path.write_text(yaml.safe_dump({"domain": "general_real", "open_images": section}), encoding="utf-8")
    return load_config(path)


def _trusted_policy() -> LicensePolicy:
    return LicensePolicy(trusted_license_sources=("wikimedia_commons", "flickr", "open_images"))


def test_join_selects_box_rich_images_and_extracts_annotations(tmp_path: Path) -> None:
    config = _write_config(tmp_path, _fixture_csvs(tmp_path))
    candidates = list(OpenImagesAdapter(config, tmp_path).iter_candidates(config, _trusted_policy()))
    assert [candidate.source_key for candidate in candidates] == ["img_a", "img_c", "img_f"]

    candidate = candidates[0]
    assert candidate.source is ImageSource.OPEN_IMAGES
    assert candidate.domain.value == "general_real"
    assert candidate.source_url == "https://flickr.example/img_a"
    assert candidate.file_url == "https://open-images-dataset.s3.amazonaws.com/validation/img_a.jpg"
    assert candidate.mime == "image/jpeg"
    assert candidate.bytes == 123_456
    assert candidate.caption == "Scene img_a"
    assert candidate.tags == ["Chair", "Person", "Table"]
    assert candidate.categories == ["open_images:validation"]
    assert candidate.source_query == "open_images:validation"
    assert candidate.license.id == "cc-by-2.0"
    assert candidate.license.verification_method is VerificationMethod.SOURCE_API
    assert candidate.license.decision is LicenseDecision.ALLOW
    assert candidate.attribution.author == "Alice"
    assert candidate.attribution.attribution_text == (
        "Alice, Creative Commons Attribution 2.0 (cc-by-2.0), via Open Images, https://flickr.example/img_a"
    )
    assert set(candidate.source_metadata) == {
        "original_url",
        "original_landing_url",
        "author_profile_url",
        "license_source",
    }
    assert candidate.source_metadata["license_source"] == "Open Images v7 metadata (CC BY 2.0 listed)"

    annotations = candidate.annotations or []
    assert [annotation["label"] for annotation in annotations] == ["Chair", "Person", "Table"]
    assert annotations[0] == {
        "label": "Chair",
        "label_th": "เก้าอี้",
        "bbox": [0.1, 0.6, 0.25, 0.9],
        "score": 0.6,
        "class_id": "/m/chair",
        "attributes": [
            {"name": "occluded", "value": "false", "confidence": 1.0},
            {"name": "truncated", "value": "false", "confidence": 1.0},
            {"name": "group_of", "value": "true", "confidence": 1.0},
            {"name": "classifier_th", "value": "ตัว", "confidence": 1.0},
        ],
    }
    assert annotations[1]["label_th"] == "คน"
    assert annotations[2]["label_th"] == "โต๊ะ"
    # The duplicate Person box is merged; the below-floor and depiction rows are dropped.
    assert [annotation["class_id"] for annotation in annotations].count("/m/person") == 1
    assert all(annotation["score"] >= 0.5 for annotation in annotations)
    assert all(annotation["class_id"] != "/m/dog" for annotation in annotations)
    assert annotations[2]["attributes"][1] == {"name": "truncated", "value": "true", "confidence": 1.0}
    assert candidates[1].annotations and len(candidates[1].annotations) == 4
    # A label without a Thai surface keeps the English label as documented fallback.
    fallback = candidates[2].annotations or []
    assert [annotation["label_th"] for annotation in fallback] == ["Juice", "คน", "โต๊ะ"]


def test_untrusted_policy_denies_open_images_claims(tmp_path: Path) -> None:
    config = _write_config(tmp_path, _fixture_csvs(tmp_path))
    candidates = list(OpenImagesAdapter(config, tmp_path).iter_candidates(config, LicensePolicy()))
    assert candidates
    assert all(candidate.license.decision is LicenseDecision.DENY for candidate in candidates)
    assert "aggregator" in candidates[0].license.decision_reason
    assert all(not candidate.license.verified for candidate in candidates)


def test_filter_below_min_objects_and_without_preferred_label(tmp_path: Path) -> None:
    csvs = _fixture_csvs(tmp_path)
    config = _write_config(tmp_path, csvs, min_objects=4, max_objects=5)
    candidates = list(OpenImagesAdapter(config, tmp_path).iter_candidates(config, _trusted_policy()))
    # img_b has 2 boxes, img_a has 3 (after merging): neither reaches the new four-object floor.
    assert [candidate.source_key for candidate in candidates] == ["img_c"]

    no_preferred = _write_config(tmp_path, csvs, min_objects=3, max_objects=5, preferred_labels=["Dog"])
    with pytest.raises(RuntimeError, match="no images"):
        list(OpenImagesAdapter(no_preferred, tmp_path).iter_candidates(no_preferred, _trusted_policy()))


class _CsvHandler(BaseHTTPRequestHandler):
    routes: ClassVar[dict[str, bytes]] = {}
    call_counts: ClassVar[dict[str, int]] = {}

    def do_GET(self) -> None:
        _CsvHandler.call_counts[self.path] = _CsvHandler.call_counts.get(self.path, 0) + 1
        body = _CsvHandler.routes.get(self.path)
        if body is None:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/csv")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture()
def csv_server() -> Iterator[str]:
    _CsvHandler.routes = {}
    _CsvHandler.call_counts = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CsvHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_url_csvs_are_downloaded_once_and_cached_under_the_data_root(tmp_path: Path, csv_server: str) -> None:
    csvs = _fixture_csvs(tmp_path)
    for name in ("metadata", "bbox", "classes"):
        _CsvHandler.routes[f"/{name}.csv"] = csvs[name].read_bytes()
    config = _write_config(
        tmp_path,
        metadata_url=f"{csv_server}/metadata.csv",
        bbox_url=f"{csv_server}/bbox.csv",
        class_names_url=f"{csv_server}/classes.csv",
    )
    first = list(OpenImagesAdapter(config, tmp_path).iter_candidates(config, _trusted_policy()))
    assert [candidate.source_key for candidate in first] == ["img_a", "img_c", "img_f"]
    calls_after_first = dict(_CsvHandler.call_counts)
    cache_dir = tmp_path / "cache" / "open_images"
    assert (cache_dir / "metadata.csv").is_file()
    assert (cache_dir / "bbox.csv").is_file()
    assert (cache_dir / "classes.csv").is_file()

    second = list(OpenImagesAdapter(config, tmp_path).iter_candidates(config, _trusted_policy()))
    assert [candidate.source_key for candidate in second] == ["img_a", "img_c", "img_f"]
    assert dict(_CsvHandler.call_counts) == calls_after_first


def test_missing_csv_column_fails_loud(tmp_path: Path) -> None:
    csvs = _fixture_csvs(tmp_path)
    metadata = csvs["metadata"]
    header, *rest = metadata.read_text(encoding="utf-8").splitlines()
    metadata.write_text("\n".join([line for line in [header, *rest]]) + "\n", encoding="utf-8")
    broken = csvs["metadata"].with_name("broken.csv")
    broken.write_text("\n".join(",".join(line.split(",")[:4]) for line in [header, *rest]) + "\n", encoding="utf-8")
    config = _write_config(tmp_path, {**csvs, "metadata": broken})
    with pytest.raises(ValueError, match="missing column"):
        list(OpenImagesAdapter(config, tmp_path).iter_candidates(config, _trusted_policy()))


def test_prefer_flickr_rendition_uses_the_cdn_with_s3_fallback() -> None:
    """The Flickr 1024 px rendition is primary and the S3 object stays as fallback."""
    base = {
        "metadata_url": "https://example.org/metadata.csv",
        "bbox_url": "https://example.org/bbox.csv",
        "class_names_url": "https://example.org/classes.csv",
        "image_url_template": "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg",
        "user_agent": "thai-spatial-test/0.1",
    }
    settings = OpenImagesSettings(**base, prefer_flickr_rendition=True)
    metadata = {
        "OriginalURL": "https://c5.staticflickr.com/1/125/321313101_baa21bff91_o.jpg",
        "Author": "Example Author",
        "OriginalLandingURL": "https://www.flickr.com/photos/example/321313101",
    }
    primary, fallbacks = _download_urls("img_a", metadata, settings)
    assert primary == "https://c5.staticflickr.com/1/125/321313101_baa21bff91_b.jpg"
    assert fallbacks == ["https://open-images-dataset.s3.amazonaws.com/validation/img_a.jpg"]

    plain = OpenImagesSettings(**base)
    primary_plain, fallbacks_plain = _download_urls("img_a", metadata, plain)
    assert primary_plain == "https://open-images-dataset.s3.amazonaws.com/validation/img_a.jpg"
    assert fallbacks_plain == []


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"cache_dir": "/tmp/open-images-cache"}, "relative to the data root"),
        ({"min_objects": 6, "max_objects": 3}, "min_objects"),
        (
            {"image_url_template": "https://open-images-dataset.s3.amazonaws.com/validation/x.jpg"},
            "image_url_template",
        ),
        ({"confidence_floor": 1.5}, "confidence_floor"),
        ({"min_thai_label_ratio": 1.5}, "min_thai_label_ratio"),
    ],
)
def test_malformed_settings_fail_loud(tmp_path: Path, overrides: dict[str, object], message: str) -> None:
    config = _write_config(tmp_path, _fixture_csvs(tmp_path), **overrides)
    with pytest.raises(ValueError, match=message):
        OpenImagesAdapter(config, tmp_path)


def test_thai_label_ratio_filters_sparse_thai_images(tmp_path: Path) -> None:
    csvs = _fixture_csvs(tmp_path)
    strict = _write_config(tmp_path, csvs, min_thai_label_ratio=1.0)
    strict_ids = [
        candidate.source_key
        for candidate in OpenImagesAdapter(strict, tmp_path).iter_candidates(strict, _trusted_policy())
    ]
    # img_f has one unmapped Juice box of three, so it fails a ratio of one.
    assert strict_ids == ["img_a", "img_c"]

    permissive = _write_config(tmp_path, csvs, min_thai_label_ratio=0.0)
    permissive_ids = [
        candidate.source_key
        for candidate in OpenImagesAdapter(permissive, tmp_path).iter_candidates(permissive, _trusted_policy())
    ]
    assert permissive_ids == ["img_a", "img_c", "img_f", "img_g"]


def test_annotations_round_trip_through_the_annotation_sidecar_reader(tmp_path: Path) -> None:
    config = _write_config(tmp_path, _fixture_csvs(tmp_path))
    candidates = list(OpenImagesAdapter(config, tmp_path).iter_candidates(config, _trusted_policy()))
    image_id = "img_" + "0" * 16
    # Exactly the payload the frozen pipeline writer emits for a source annotation.
    payload = {"image_id": image_id, "source_key": candidates[0].source_key, "objects": candidates[0].annotations}
    sidecar = tmp_path / "annotation.json"
    sidecar.write_text(json.dumps(payload), encoding="utf-8")
    annotation = read_sidecar(
        sidecar,
        expected_image_id=image_id,
        default_run=BackendRun(task="sidecar", model="open_images_v7", revision="validation-2018_04"),
    )
    assert [obj.label for obj in annotation.objects] == ["Chair", "Person", "Table"]
    chair = annotation.objects[0]
    assert (chair.label_th, chair.class_id, chair.score) == ("เก้าอี้", "/m/chair", 0.6)
    assert chair.bbox == [0.1, 0.6, 0.25, 0.9]
    assert {attribute.name for attribute in chair.attributes} == {
        "occluded",
        "truncated",
        "group_of",
        "classifier_th",
    }
    assert {(item.name, item.value) for item in chair.attributes} >= {
        ("occluded", "false"),
        ("group_of", "true"),
        ("classifier_th", "ตัว"),
    }
