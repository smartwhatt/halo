"""Open Images v7 adapter: box-rich general images from the official metadata.

The GCS CSV files are cached under the data root, joined on `ImageID` and filtered
to spatially rich scenes; their boxes become normalized `CandidateImage.annotations`
for the annotation sidecar backend. The license is the dataset's own listing, which
the record marks as `SOURCE_API` evidence and names in `source_metadata`.
"""

from __future__ import annotations

import csv
import logging
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.request import url2pathname

from ...config import ResolvedConfig
from ...schemas import Domain, ImageSource, VerificationMethod
from ...thai_labels import thai_classifier, thai_label
from .base import SOURCE_DISPLAY_NAMES, CandidateImage, SourceAdapter
from .download import DownloadConfig, DownloadError, HostRateLimiter, fetch_bytes
from .license import LicensePolicy, build_license_info, compose_attribution

logger = logging.getLogger(__name__)

#: The validation CSVs are about 15 MB and 25 MB; the cap leaves room for a split variant.
_CSV_MAX_BYTES = 256 * 1024**2
_METADATA_COLUMNS = frozenset(
    {
        "ImageID",
        "Subset",
        "OriginalURL",
        "OriginalLandingURL",
        "License",
        "AuthorProfileURL",
        "Author",
        "Title",
        "OriginalSize",
    }
)
_DETECTION_COLUMNS = frozenset(
    {
        "ImageID",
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
    }
)
_CLASS_COLUMNS = frozenset({"LabelName", "DisplayName"})
_SECTION_KEYS = frozenset(
    {
        "metadata_url",
        "bbox_url",
        "class_names_url",
        "image_url_template",
        "prefer_flickr_rendition",
        "split",
        "min_objects",
        "max_objects",
        "preferred_labels",
        "confidence_floor",
        "min_thai_label_ratio",
        "max_api_interval_seconds",
        "request_timeout",
        "cache_dir",
        "user_agent",
    }
)


@dataclass(frozen=True, kw_only=True)
class OpenImagesSettings:
    """The resolved `open_images` config section."""

    metadata_url: str
    bbox_url: str
    class_names_url: str
    image_url_template: str
    user_agent: str
    #: Use the Flickr CDN 1024 px rendition (from the metadata OriginalURL) as the
    #: primary download and the S3 object as fallback. The S3 bucket throttles
    #: sustained bursts, while the Flickr CDN does not share that limit.
    prefer_flickr_rendition: bool = False
    split: str = "validation"
    min_objects: int = 3
    max_objects: int = 12
    preferred_labels: tuple[str, ...] = ()
    confidence_floor: float = 0.5
    #: Minimum share of an image's boxes whose label has a Thai surface; below it the
    #: image yields too few askable objects once the verifier rejects English nouns.
    min_thai_label_ratio: float = 0.5
    max_api_interval_seconds: float = 0.3
    request_timeout: float = 60.0
    cache_dir: str = "cache/open_images"

    def __post_init__(self) -> None:
        if "{image_id}" not in self.image_url_template and not self.prefer_flickr_rendition:
            raise ValueError("open_images.image_url_template must contain {image_id}")
        if not isinstance(self.prefer_flickr_rendition, bool):
            raise ValueError("open_images.prefer_flickr_rendition must be a boolean")
        if not self.split:
            raise ValueError("open_images.split must name a dataset split")
        if not 1 <= self.min_objects <= self.max_objects:
            raise ValueError(
                f"open_images needs 1 <= min_objects <= max_objects, got {self.min_objects}..{self.max_objects}"
            )
        if not 0.0 <= self.confidence_floor <= 1.0:
            raise ValueError("open_images.confidence_floor must be within [0, 1]")
        if not 0.0 <= self.min_thai_label_ratio <= 1.0:
            raise ValueError("open_images.min_thai_label_ratio must be within [0, 1]")
        if not self.user_agent:
            raise ValueError("open_images.user_agent must identify the crawler")
        if Path(self.cache_dir).is_absolute():
            raise ValueError("open_images.cache_dir must be relative to the data root")
        if self.max_api_interval_seconds < 0.0:
            raise ValueError("open_images.max_api_interval_seconds must be non-negative")
        if self.request_timeout <= 0.0:
            raise ValueError("open_images.request_timeout must be positive")

    @classmethod
    def from_config(cls, config: ResolvedConfig) -> OpenImagesSettings:
        """Build from the `open_images` section of a resolved config, refusing unknown keys."""
        mapping = config.section("open_images")
        unknown = sorted(set(mapping) - _SECTION_KEYS)
        if unknown:
            raise ValueError(f"unknown open_images config key(s): {unknown}")
        optional = {
            "split",
            "min_objects",
            "max_objects",
            "preferred_labels",
            "confidence_floor",
            "min_thai_label_ratio",
            "max_api_interval_seconds",
            "request_timeout",
            "cache_dir",
            "prefer_flickr_rendition",
        }
        missing = sorted(_SECTION_KEYS - optional - set(mapping))
        if missing:
            raise ValueError(f"open_images config is missing required key(s): {missing}")
        preferred = mapping.get("preferred_labels", ())
        if not isinstance(preferred, list | tuple):
            raise ValueError("open_images.preferred_labels must be a list of class display names")
        return cls(
            metadata_url=str(mapping["metadata_url"]),
            bbox_url=str(mapping["bbox_url"]),
            class_names_url=str(mapping["class_names_url"]),
            image_url_template=str(mapping["image_url_template"]),
            user_agent=str(mapping["user_agent"]),
            prefer_flickr_rendition=bool(mapping.get("prefer_flickr_rendition", False)),
            split=str(mapping.get("split", "validation")),
            min_objects=int(mapping.get("min_objects", 3)),
            max_objects=int(mapping.get("max_objects", 12)),
            preferred_labels=tuple(str(label) for label in preferred),
            confidence_floor=float(mapping.get("confidence_floor", 0.5)),
            min_thai_label_ratio=float(mapping.get("min_thai_label_ratio", 0.5)),
            max_api_interval_seconds=float(mapping.get("max_api_interval_seconds", 0.3)),
            request_timeout=float(mapping.get("request_timeout", 60.0)),
            cache_dir=str(mapping.get("cache_dir", "cache/open_images")),
        )


def _require_columns(fieldnames: list[str] | None, required: frozenset[str], path: Path) -> None:
    present = set(fieldnames or ())
    missing = sorted(required - present)
    if missing:
        raise ValueError(f"Open Images CSV {path} is missing column(s): {missing}")


def _materialize(source: str, cache_dir: Path, settings: OpenImagesSettings, limiter: HostRateLimiter) -> Path:
    """Return a local path for a CSV source, caching a URL under the data root first."""
    if source.startswith(("http://", "https://")):
        name = Path(urlsplit(source).path).name
        if not name:
            raise ValueError(f"Open Images metadata URL {source!r} has no file name")
        target = cache_dir / name
        if target.is_file() and target.stat().st_size > 0:
            return target
        logger.info("downloading Open Images metadata %s", source)
        data = _download(source, settings, limiter)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".part")
        temporary.write_bytes(data)
        os.replace(temporary, target)
        return target
    path = Path(url2pathname(urlsplit(source).path)) if source.startswith("file://") else Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Open Images CSV not found at {path}; use a URL or an existing local path")
    return path


def _download(url: str, settings: OpenImagesSettings, limiter: HostRateLimiter) -> bytes:
    download = DownloadConfig(
        user_agent=settings.user_agent,
        min_host_interval_seconds=0.0,
        max_retries=3,
        timeout_seconds=settings.request_timeout,
        max_bytes=_CSV_MAX_BYTES,
        concurrency=1,
        accept="text/csv,application/csv,text/plain",
    )
    try:
        return fetch_bytes(url, download, limiter)
    except DownloadError as error:
        raise RuntimeError(f"Open Images metadata download failed ({error.code}) at {url}: {error.detail}") from error


def _read_class_names(path: Path) -> dict[str, str]:
    names: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _require_columns(reader.fieldnames, _CLASS_COLUMNS, path)
        for row in reader:
            label_id = (row.get("LabelName") or "").strip()
            if label_id:
                names[label_id] = (row.get("DisplayName") or label_id).strip()
    if not names:
        raise ValueError(f"Open Images class-name file {path} holds no labels")
    return names


def _read_metadata(path: Path, split: str) -> dict[str, dict[str, str]]:
    images: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _require_columns(reader.fieldnames, _METADATA_COLUMNS, path)
        for row in reader:
            image_id = (row.get("ImageID") or "").strip()
            row_split = (row.get("Subset") or "").strip()
            if not image_id or (row_split and row_split != split):
                continue
            images[image_id] = row
    if not images:
        raise ValueError(f"Open Images metadata file {path} has no rows for split {split!r}")
    return images


def _eligible(
    row: Mapping[str, str],
    confidence_floor: float,
) -> tuple[bool, float, tuple[float, float, float, float] | None]:
    """Whether a detection row is a real, confident box: not a depiction and inside the frame."""
    if row.get("IsDepiction") == "1":
        return False, 0.0, None
    try:
        confidence = float(row.get("Confidence") or 0.0)
    except ValueError:
        return False, 0.0, None
    if confidence < confidence_floor:
        return False, 0.0, None
    try:
        xmin, ymin, xmax, ymax = (float(row[column]) for column in ("XMin", "YMin", "XMax", "YMax"))
    except (KeyError, TypeError, ValueError):
        return False, 0.0, None
    if not (0.0 <= xmin < xmax <= 1.0 and 0.0 <= ymin < ymax <= 1.0):
        return False, 0.0, None
    return True, confidence, (round(xmin, 6), round(ymin, 6), round(xmax, 6), round(ymax, 6))


def _preferred_set(settings: OpenImagesSettings) -> frozenset[str]:
    return frozenset(label.casefold() for label in settings.preferred_labels)


def _select_image_ids(
    path: Path,
    settings: OpenImagesSettings,
    labels: Mapping[str, str],
    known_ids: set[str],
) -> dict[str, int]:
    """First pass: count eligible detections per image and keep box-rich scenes."""
    preferred = _preferred_set(settings)
    counts: dict[str, int] = {}
    preferred_hits: dict[str, int] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _require_columns(reader.fieldnames, _DETECTION_COLUMNS, path)
        for row in reader:
            image_id = (row.get("ImageID") or "").strip()
            if image_id not in known_ids:
                continue
            ok, _confidence, _box = _eligible(row, settings.confidence_floor)
            if not ok:
                continue
            counts[image_id] = counts.get(image_id, 0) + 1
            if preferred:
                label_id = (row.get("LabelName") or "").strip()
                display = labels.get(label_id, label_id).casefold()
                if display in preferred:
                    preferred_hits[image_id] = preferred_hits.get(image_id, 0) + 1
    selected: dict[str, int] = {}
    for image_id, count in counts.items():
        if not settings.min_objects <= count <= settings.max_objects:
            continue
        if preferred and not preferred_hits.get(image_id):
            continue
        selected[image_id] = count
    return selected


def _annotation(
    label: str,
    label_id: str,
    box: tuple[float, float, float, float],
    confidence: float,
    *,
    occluded: bool,
    truncated: bool,
    group_of: bool,
) -> dict[str, Any]:
    """Build one object in the annotation sidecar dialect the sidecar backend reads."""
    attributes: list[dict[str, Any]] = [
        {"name": "occluded", "value": _flag(occluded), "confidence": 1.0},
        {"name": "truncated", "value": _flag(truncated), "confidence": 1.0},
        {"name": "group_of", "value": _flag(group_of), "confidence": 1.0},
    ]
    classifier = thai_classifier(label)
    if classifier is not None:
        attributes.append({"name": "classifier_th", "value": classifier, "confidence": 1.0})
    return {
        "label": label,
        "label_th": thai_label(label) or label,
        "bbox": list(box),
        "score": confidence,
        "class_id": label_id,
        "attributes": attributes,
    }


def _flag(value: bool) -> str:
    return "true" if value else "false"


def _is_thai_mapped(annotation: Mapping[str, Any]) -> bool:
    return thai_label(str(annotation["label"])) is not None


def _collect_annotations(
    path: Path,
    settings: OpenImagesSettings,
    labels: Mapping[str, str],
    selected: set[str],
) -> dict[str, list[dict[str, Any]]]:
    """Second pass: extract deduplicated, ordered annotations for the selected images."""
    found: dict[str, dict[tuple[str, tuple[float, float, float, float]], dict[str, Any]]] = {
        image_id: {} for image_id in selected
    }
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        _require_columns(reader.fieldnames, _DETECTION_COLUMNS, path)
        for row in reader:
            image_id = (row.get("ImageID") or "").strip()
            if image_id not in selected:
                continue
            ok, confidence, box = _eligible(row, settings.confidence_floor)
            if not ok or box is None:
                continue
            label_id = (row.get("LabelName") or "").strip()
            key = (label_id, box)
            if key in found[image_id]:
                continue
            found[image_id][key] = _annotation(
                labels.get(label_id, label_id),
                label_id,
                box,
                confidence,
                occluded=row.get("IsOccluded") == "1",
                truncated=row.get("IsTruncated") == "1",
                group_of=row.get("IsGroupOf") == "1",
            )
    preferred = _preferred_set(settings)
    annotations: dict[str, list[dict[str, Any]]] = {}
    for image_id, entries in found.items():
        ordered = [entries[key] for key in sorted(entries)]
        if not settings.min_objects <= len(ordered) <= settings.max_objects:
            continue
        if preferred and not any(annotation["label"].casefold() in preferred for annotation in ordered):
            continue
        mapped = sum(1 for annotation in ordered if _is_thai_mapped(annotation))
        if mapped / len(ordered) < settings.min_thai_label_ratio:
            continue
        annotations[image_id] = ordered
    return annotations


def _config_domain(config: ResolvedConfig) -> Domain:
    value = config.get("domain")
    if not isinstance(value, str):
        raise ValueError(f"{config.source} must set a top-level domain for an Open Images collection")
    try:
        return Domain(value)
    except ValueError as error:
        raise ValueError(f"unknown domain {value!r} in {config.source}") from error


def _as_int(value: object) -> int | None:
    try:
        return int(value) if value is not None and str(value).strip() else None
    except (TypeError, ValueError):
        return None


def _download_urls(image_id: str, metadata: Mapping[str, Any], settings: OpenImagesSettings) -> tuple[str, list[str]]:
    """Return the primary and fallback download URLs for one Open Images image.

    With `prefer_flickr_rendition`, the metadata's Flickr OriginalURL is asked for its
    1024 px `_b` rendition and the S3 object stays as the fallback; otherwise S3 is
    the only URL.
    """
    s3_url = settings.image_url_template.format(image_id=image_id, split=settings.split)
    if not settings.prefer_flickr_rendition:
        return s3_url, []
    original = str(metadata.get("OriginalURL") or "").strip()
    if "_o." in original:
        rendition = original.replace("_o.", "_b.")
        if rendition != original:
            return rendition, [s3_url]
    return s3_url, []


def _build_candidate(
    image_id: str,
    metadata: Mapping[str, str],
    annotations: list[dict[str, Any]],
    settings: OpenImagesSettings,
    policy: LicensePolicy,
    domain: Domain,
) -> CandidateImage | None:
    source_url = (metadata.get("OriginalLandingURL") or "").strip() or (metadata.get("OriginalURL") or "").strip()
    if not source_url:
        logger.warning("skipping Open Images image %s without a landing page or original URL", image_id)
        return None
    license_info = build_license_info(
        (metadata.get("License") or "").strip() or None,
        policy=policy,
        source=ImageSource.OPEN_IMAGES,
        verification_method=VerificationMethod.SOURCE_API,
    )
    attribution = compose_attribution(
        author=(metadata.get("Author") or "").strip() or None,
        credit=None,
        license_info=license_info,
        source_url=source_url,
        source_name=SOURCE_DISPLAY_NAMES[ImageSource.OPEN_IMAGES],
    )
    source_metadata = {
        "original_url": (metadata.get("OriginalURL") or "").strip(),
        "original_landing_url": (metadata.get("OriginalLandingURL") or "").strip(),
        "author_profile_url": (metadata.get("AuthorProfileURL") or "").strip(),
        "license_source": "Open Images v7 metadata (CC BY 2.0 listed)",
    }
    tags = sorted({str(annotation["label"]) for annotation in annotations})
    primary_url, fallback_urls = _download_urls(image_id, metadata, settings)
    return CandidateImage(
        domain=domain,
        source=ImageSource.OPEN_IMAGES,
        source_key=image_id,
        source_url=source_url,
        file_url=primary_url,
        fallback_file_urls=fallback_urls,
        license=license_info,
        attribution=attribution,
        source_query=f"open_images:{settings.split}",
        mime="image/jpeg",
        bytes=_as_int(metadata.get("OriginalSize")),
        caption=(metadata.get("Title") or "").strip() or None,
        categories=[f"open_images:{settings.split}"],
        tags=tags,
        source_metadata=source_metadata,
        annotations=annotations,
    )


class OpenImagesAdapter(SourceAdapter):
    """Box-rich general images from the Open Images v7 validation split."""

    name = ImageSource.OPEN_IMAGES

    def __init__(self, config: ResolvedConfig, data_root: Path) -> None:
        """Validate the `open_images` section and bind the CSV cache to a data root."""
        OpenImagesSettings.from_config(config)
        self._data_root = Path(data_root)

    def iter_candidates(self, config: ResolvedConfig, policy: LicensePolicy) -> Iterator[CandidateImage]:
        """Yield selected images in image-id order with their normalized box annotations."""
        settings = OpenImagesSettings.from_config(config)
        domain = _config_domain(config)
        cache_dir = self._data_root / settings.cache_dir
        limiter = HostRateLimiter(settings.max_api_interval_seconds)
        metadata_path = _materialize(settings.metadata_url, cache_dir, settings, limiter)
        bbox_path = _materialize(settings.bbox_url, cache_dir, settings, limiter)
        class_names_path = _materialize(settings.class_names_url, cache_dir, settings, limiter)
        labels = _read_class_names(class_names_path)
        metadata = _read_metadata(metadata_path, settings.split)
        counts = _select_image_ids(bbox_path, settings, labels, set(metadata))
        annotations = _collect_annotations(bbox_path, settings, labels, set(counts))
        if not annotations:
            raise RuntimeError(
                f"Open Images selection found no images in the {settings.split!r} split with "
                f"{settings.min_objects}..{settings.max_objects} objects and a preferred label; "
                "check min_objects/max_objects/preferred_labels and the CSV URLs"
            )
        logger.info("Open Images selected %d of %d metadata images", len(annotations), len(metadata))
        for image_id in sorted(annotations):
            candidate = _build_candidate(image_id, metadata[image_id], annotations[image_id], settings, policy, domain)
            if candidate is not None:
                yield candidate
