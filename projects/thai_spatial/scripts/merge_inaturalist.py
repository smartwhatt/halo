"""Normalize the iNaturalist Thailand acquisition and merge it into the inventory.

The iNaturalist collector writes its manifest in the collector's own dialect: a
candidate `status`, collector/version/date provenance keys, an acquisition-root
storage path and a license dictionary it filled in while downloading. This driver
converts each row into a schema-valid `ImageRecord` — the license decision is
re-derived through the project allowlist from the raw per-photo CC-BY/CC0 statement
(iNaturalist's own open-data photo metadata is the evidence, so it is a trusted
license source and the decision is `source_api`), the ContentInfo is recomputed from
the stored rendition (SHA-256, dimensions, format, dHash, pHash), the storage path
moves under `images/thai_real/inaturalist/`, and the raw collector provenance is kept
in `Provenance.source_metadata`. Coordinates are the source observation's; the index
publishes no accuracy, so no precision is invented.

The GeoReSeT iNaturalist index is a rectangle (5.5-20.5 N, 97.0-106.0 E) wider than
Thailand, so a row whose GPS falls outside the project's Thailand bounding box is
refused as `non_thai_geo` instead of being relabelled Thai.

Accepted rows are appended to the target manifest atomically after the same exact
and perceptual dedupe the general merge tool applies, and a merge report with the
before/after domain and source inventory is written beside the raw manifest.

    python -m scripts.merge_inaturalist \
        --raw-manifest data_acq/inat/images.jsonl --images-dir data_acq/inat/images \
        --target-root data --acquisition-dir data_acq/inat --execute
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from scripts.merge_acquired_images import (
    DedupeIndex,
    MergeReport,
    append_records_atomically,
    inventory_counts,
    load_jsonl,
    manifest_line_count,
    sha256_file,
    validate_manifest_tail,
    write_json_atomically,
    write_records_atomically,
)
from thai_spatial.config import content_hash
from thai_spatial.data.collectors.license import (
    LICENSE_POLICY_PATH,
    LicensePolicy,
    build_license_info,
    load_license_policy,
    parse_license_text,
)
from thai_spatial.data.collectors.wikimedia import THAILAND_BOUNDS, build_thai_context, in_thailand
from thai_spatial.data.filtering.validation import ImageValidationConfig, ValidatedImage, validate_image_file
from thai_spatial.schemas import (
    Attribution,
    ContentInfo,
    Domain,
    GeoInfo,
    ImageRecord,
    ImageSource,
    LicenseDecision,
    Provenance,
    ThaiRelevance,
    ValidationStatus,
    VerificationMethod,
    image_id_from_sha256,
)
from thai_spatial.schemas.codec import SchemaError

#: The acquisition pipeline's own version, recorded in every provenance row.
PIPELINE_VERSION = "inaturalist-0.1.0"
#: Target-relative directory the stored renditions live in (flat, one file per image id).
STORAGE_DIRECTORY = "images/thai_real/inaturalist"
#: The schema-valid form of the raw collector manifest, written beside it on execute.
NORMALIZED_MANIFEST = "images.normalized.jsonl"
#: iNaturalist's public photo page; the collector records exactly this URL per row.
SOURCE_PAGE_URL = "https://www.inaturalist.org/photos/"
COUNTRY_CODE = "TH"
COUNTRY_NAME = "Thailand"
#: The collector stores iNaturalist's `medium` rendition, which is at most 500 px on
#: the long side; the full-size download thresholds would reject every row, and a
#: portrait rendition can be only ~180 px wide.
INATURALIST_VALIDATION = ImageValidationConfig(min_width=150, min_height=150, min_bytes=5_000)
#: iNaturalist renders an observation's sound recording on a fixed 2000x1000 canvas,
#: so its 500x250 medium is an audio spectrogram, not a photograph of a Thai place.
SPECTROGRAM_CANVAS = (2000, 1000)
SPECTROGRAM_RENDITION = (500, 250)
#: "<observer>, <raw license code>, via iNaturalist", or "CC0, via iNaturalist".
_ATTRIBUTION_LICENSE_RE = re.compile(r"(?:^|,\s*)(?P<claim>[^,]+?),\s*via\s+iNaturalist\s*$")
_ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$")
_GPS_SOURCE = "the GeoReSeT iNaturalist index row"


class RowRejected(ValueError):
    """A raw acquisition row that cannot become an accepted `ImageRecord`."""

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}")


@dataclass(frozen=True, kw_only=True)
class ConversionSettings:
    """What one conversion run holds fixed while it walks the raw manifest."""

    policy: LicensePolicy
    validation: ImageValidationConfig
    images_dir: Path
    config_hash: str
    include_audio_spectrograms: bool = False


def pipeline_config_hash(policy: LicensePolicy, *, validation: ImageValidationConfig) -> str:
    """Return the deterministic hash of the settings that shape this conversion."""
    return content_hash(
        {
            "pipeline_version": PIPELINE_VERSION,
            "source": ImageSource.INATURALIST.value,
            "storage_directory": STORAGE_DIRECTORY,
            "thailand_bounds": list(THAILAND_BOUNDS),
            "spectrogram_canvas": list(SPECTROGRAM_CANVAS),
            "spectrogram_rendition": list(SPECTROGRAM_RENDITION),
            "allow_families": list(policy.allow_families),
            "opt_in_families": list(policy.opt_in_families),
            "trusted_license_sources": list(policy.trusted_license_sources),
            "accept_opt_in": policy.accept_opt_in,
            "allowed_formats": list(validation.allowed_formats),
            "min_width": validation.min_width,
            "min_height": validation.min_height,
            "min_bytes": validation.min_bytes,
        }
    )


def load_raw_rows(path: Path) -> list[dict[str, Any]]:
    """Read a collector manifest, refusing an empty or mid-write file.

    A running collector appends one complete JSON line per photo; a file that is
    empty or does not end with a newline has no complete row set yet, so merging it
    would silently integrate a partial acquisition.
    """
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise RuntimeError(f"{path} holds no rows; the collector has not written a complete manifest yet")
    if not text.endswith("\n"):
        raise RuntimeError(f"{path} does not end with a newline; it is mid-write, rerun once the collector stops")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not rows:
        raise RuntimeError(f"{path} holds no complete rows")
    return rows


def _required_text(mapping: Mapping[str, Any], key: str, where: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise RowRejected("invalid", f"{where}.{key} is missing")
    return value


def _optional_text(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _text_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item]


def _photo_id(source_key: str) -> str:
    """Return the numeric iNaturalist photo id a source key names."""
    prefix, _, photo_id = source_key.partition(":")
    if prefix != ImageSource.INATURALIST.value or not photo_id.isdigit():
        raise RowRejected("invalid", f"source key {source_key!r} is not 'inaturalist:<photo id>'")
    return photo_id


def _license_claim_text(raw: Mapping[str, Any]) -> str:
    """Return the raw license code, cross-checking the collector's two copies of it.

    The collector writes the source's license code into the attribution line and a
    canonical id into the license dictionary. A license the source changed after the
    GeoReSeT index was built makes those disagree (the dictionary then claims CC0 for
    any non-CC-BY code), so the row is refused rather than admitted at the wrong
    license.
    """
    license_info = raw.get("license")
    attribution = raw.get("attribution")
    if not isinstance(license_info, Mapping) or not isinstance(attribution, Mapping):
        raise RowRejected("invalid", "license and attribution must both be objects")
    attribution_text = _required_text(attribution, "attribution_text", "attribution")
    match = _ATTRIBUTION_LICENSE_RE.search(attribution_text)
    if match is None:
        raise RowRejected("invalid", f"attribution text {attribution_text!r} does not name a license")
    claim_text = match.group("claim").strip()
    claim = parse_license_text(claim_text)
    if claim is None:
        raise RowRejected("license", f"unparseable license claim {claim_text!r}")
    recorded = parse_license_text(_required_text(license_info, "id", "license"))
    if recorded is None:
        raise RowRejected("invalid", f"license id {license_info.get('id')!r} is unparseable")
    if recorded.family != claim.family:
        raise RowRejected("license", f"attribution claims {claim.id} but the row records {recorded.id}")
    return claim_text


def _is_audio_spectrogram(raw_content: Mapping[str, Any], content: ValidatedImage) -> bool:
    """Whether a row is iNaturalist's generated spectrogram of a sound recording.

    The generator writes every spectrogram on the same 2000x1000 canvas, whose
    medium rendition is exactly 500x250; a photograph uploaded at that canvas would
    also have to be exactly 2:1 to be mistaken for one.
    """
    return (
        _optional_int(raw_content.get("width")),
        _optional_int(raw_content.get("height")),
    ) == SPECTROGRAM_CANVAS and (content.width, content.height) == SPECTROGRAM_RENDITION


def _coordinates(raw_geo: Mapping[str, Any]) -> tuple[float, float]:
    """Return the source coordinates, refusing missing or non-finite values."""
    values: list[float] = []
    for key in ("lat", "lon"):
        value = raw_geo.get(key)
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
            raise RowRejected("invalid", f"geo.{key} is missing or not a finite number")
        values.append(float(value))
    latitude, longitude = values
    return latitude, longitude


def _verified_at(raw: Mapping[str, Any], collected_at: str) -> str:
    """Return the collector's license verification timestamp, or the collection time."""
    license_info = raw.get("license") or {}
    value = license_info.get("verified_at") if isinstance(license_info, Mapping) else None
    if isinstance(value, str) and _ISO_UTC_RE.fullmatch(value):
        return value
    return collected_at


def _collected_at(raw: Mapping[str, Any]) -> str:
    """Return the collector's retrieval timestamp, which provenance requires."""
    provenance = raw.get("provenance")
    if not isinstance(provenance, Mapping):
        raise RowRejected("invalid", "provenance is missing")
    collected_at = provenance.get("collected_at")
    if not isinstance(collected_at, str) or not _ISO_UTC_RE.fullmatch(collected_at):
        raise RowRejected("invalid", "provenance.collected_at is missing or not an ISO-8601 UTC timestamp")
    return collected_at


def _source_page_url(raw: Mapping[str, Any], photo_id: str) -> str:
    """Return the photo page URL, which must be the one this photo id resolves to."""
    source_url = _required_text(raw, "source_url", "row")
    expected = f"{SOURCE_PAGE_URL}{photo_id}"
    if source_url != expected:
        raise RowRejected("invalid", f"source url {source_url!r} is not the photo page {expected!r}")
    return source_url


def _file_url(raw: Mapping[str, Any]) -> str:
    """Return the direct file URL, which must point at iNaturalist's own storage."""
    file_url = _required_text(raw, "file_url", "row")
    host = urlsplit(file_url).hostname or ""
    if not (
        host == "inaturalist.org"
        or host.endswith(".inaturalist.org")
        or host == "inaturalist-open-data.s3.amazonaws.com"
    ):
        raise RowRejected("invalid", f"file url {file_url!r} is not served by iNaturalist")
    return file_url


def convert_row(raw: Mapping[str, Any], settings: ConversionSettings) -> ImageRecord:
    """Convert one raw collector row into a validated `ImageRecord`.

    Raises `RowRejected` with the counter reason ("invalid", "missing_file",
    "hash_mismatch", "license", "non_thai_geo", "non_photographic") when the row cannot
    be admitted.
    """
    try:
        return _convert_row(raw, settings)
    except RowRejected:
        raise
    except (KeyError, TypeError, ValueError, SchemaError) as error:
        raise RowRejected("invalid", f"{type(error).__name__}: {error}") from error


def _convert_row(raw: Mapping[str, Any], settings: ConversionSettings) -> ImageRecord:
    if str(raw.get("source")) != ImageSource.INATURALIST.value:
        raise RowRejected("invalid", f"source {raw.get('source')!r} is not {ImageSource.INATURALIST.value!r}")
    if str(raw.get("domain")) != Domain.THAI_REAL.value:
        raise RowRejected("invalid", f"domain {raw.get('domain')!r} is not {Domain.THAI_REAL.value!r}")
    image_id = _required_text(raw, "image_id", "row")
    source_key = _required_text(raw, "source_key", "row")
    photo_id = _photo_id(source_key)
    source_page_url = _source_page_url(raw, photo_id)
    file_url = _file_url(raw)
    if source_page_url != raw.get("attribution", {}).get("source_page_url"):
        raise RowRejected("invalid", "attribution source page and source url disagree")
    collected_at = _collected_at(raw)
    claim_text = _license_claim_text(raw)
    license_info = build_license_info(
        claim_text,
        policy=settings.policy,
        source=ImageSource.INATURALIST,
        verification_method=VerificationMethod.SOURCE_API,
        verified_at=_verified_at(raw, collected_at),
    )
    if license_info.decision is not LicenseDecision.ALLOW:
        raise RowRejected("license", license_info.decision_reason)
    raw_geo = raw.get("geo")
    if not isinstance(raw_geo, Mapping):
        raise RowRejected("invalid", "geo is missing")
    latitude, longitude = _coordinates(raw_geo)
    if not in_thailand(latitude, longitude):
        raise RowRejected(
            "non_thai_geo",
            f"GPS {latitude:.5f}, {longitude:.5f} is outside the Thailand bounding box {THAILAND_BOUNDS}",
        )
    geo, thai_relevance = build_thai_context(latitude=latitude, longitude=longitude, gps_source=_GPS_SOURCE)
    if geo is None:
        raise RowRejected("invalid", "coordinates are not usable as geo evidence")
    source_file = settings.images_dir / f"{image_id}.jpg"
    if not source_file.is_file():
        raise RowRejected("missing_file", f"{source_file} does not exist")
    validation = validate_image_file(source_file, settings.validation)
    if not validation.ok or validation.image is None:
        reasons = "; ".join(f"{item.code}: {item.detail}" for item in validation.rejections)
        raise RowRejected("invalid", f"image validation failed ({reasons})")
    content = validation.image
    raw_content = raw.get("content")
    if not isinstance(raw_content, Mapping):
        raise RowRejected("invalid", "content is missing")
    raw_sha256 = raw_content.get("sha256")
    if not isinstance(raw_sha256, str) or raw_sha256 != content.sha256:
        raise RowRejected("hash_mismatch", f"raw sha256 {raw_sha256} != stored {content.sha256}")
    raw_storage_path = raw_content.get("storage_path")
    if not isinstance(raw_storage_path, str) or Path(raw_storage_path).name != f"{image_id}.jpg":
        raise RowRejected("invalid", f"content.storage_path {raw_storage_path!r} does not name {image_id}.jpg")
    if not settings.include_audio_spectrograms and _is_audio_spectrogram(raw_content, content):
        raise RowRejected(
            "non_photographic",
            f"iNaturalist audio spectrogram ({content.width}x{content.height} rendition of a "
            f"{SPECTROGRAM_CANVAS[0]}x{SPECTROGRAM_CANVAS[1]} sound canvas), not a photograph",
        )
    expected_image_id = image_id_from_sha256(content.sha256)
    if expected_image_id != image_id:
        raise RowRejected("hash_mismatch", f"image id {image_id} != content-addressed {expected_image_id}")
    raw_attribution = raw.get("attribution") or {}
    author = _optional_text(raw_attribution.get("author"))
    record = ImageRecord(
        image_id=image_id,
        domain=Domain.THAI_REAL,
        source=ImageSource.INATURALIST,
        source_key=source_key,
        source_url=source_page_url,
        file_url=file_url,
        license=license_info,
        attribution=Attribution(
            attribution_text=_required_text(raw_attribution, "attribution_text", "attribution"),
            source_page_url=source_page_url,
            author=author,
            license_url=license_info.url,
        ),
        content=ContentInfo(
            sha256=content.sha256,
            width=content.width,
            height=content.height,
            format=content.image_format,
            bytes=content.byte_size,
            storage_path=f"{STORAGE_DIRECTORY}/{image_id}.jpg",
            dhash=content.dhash,
            phash=content.phash,
        ),
        provenance=_build_provenance(
            raw,
            settings,
            photo_id=photo_id,
            collected_at=collected_at,
            claim_text=claim_text,
            author=author,
            latitude=latitude,
            longitude=longitude,
        ),
        geo=GeoInfo(
            country_code=geo.country_code,
            country=COUNTRY_NAME,
            latitude=geo.latitude,
            longitude=geo.longitude,
            precision_m=geo.precision_m,
            evidence=geo.evidence,
        ),
        thai_relevance=ThaiRelevance(label=thai_relevance.label, evidence=list(thai_relevance.evidence)),
        caption=_optional_text(raw.get("caption")),
        tags=_text_list(raw.get("tags")),
        categories=["iNaturalist"],
        status=ValidationStatus.ACCEPTED,
    )
    record.validate()
    return record


def _build_provenance(
    raw: Mapping[str, Any],
    settings: ConversionSettings,
    *,
    photo_id: str,
    collected_at: str,
    claim_text: str,
    author: str | None,
    latitude: float,
    longitude: float,
) -> Provenance:
    raw_provenance = raw.get("provenance") or {}
    raw_content = raw.get("content") or {}
    raw_geo = raw.get("geo") or {}
    raw_license = raw.get("license") or {}
    source_metadata = {
        "collector": _optional_text(raw_provenance.get("collector")) or "inaturalist",
        "collector_version": _optional_text(raw_provenance.get("collector_version")) or "0.1",
        "collected_at": collected_at,
        "inaturalist_photo_id": photo_id,
        "inaturalist_observer": author,
        "inaturalist_license": claim_text,
        "inaturalist_license_id": _optional_text(raw_license.get("id")),
        "inaturalist_photo_width": _optional_number(raw_content.get("width")),
        "inaturalist_photo_height": _optional_number(raw_content.get("height")),
        "raw_accuracy_m": _optional_number(raw_geo.get("accuracy_m")),
        "raw_file_url": _optional_text(raw.get("file_url")),
        "raw_storage_path": _optional_text(raw_content.get("storage_path")),
        "raw_geo": f"{latitude!r}, {longitude!r}",
    }
    return Provenance(
        retrieved_at=collected_at,
        pipeline_version=PIPELINE_VERSION,
        config_hash=settings.config_hash,
        source_query="georeset:thai_index_inat",
        source_metadata={key: value for key, value in source_metadata.items() if value},
    )


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _optional_number(value: Any) -> str | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return str(value)


def _completeness(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Count the license and attribution fields every accepted row must carry."""
    return {
        "license_verified": sum(1 for row in rows if row["license"]["verified"] is True),
        "license_url_present": sum(1 for row in rows if row["license"].get("url")),
        "attribution_text_present": sum(1 for row in rows if row["attribution"]["attribution_text"].strip()),
        "source_page_present": sum(1 for row in rows if row["attribution"]["source_page_url"].strip()),
        "author_named": sum(1 for row in rows if row["attribution"].get("author")),
        "coordinates_present": sum(
            1 for row in rows if row["geo"] is not None and row["geo"].get("latitude") is not None
        ),
    }


def merge_inaturalist(
    *,
    raw_manifest: Path,
    images_dir: Path,
    target_root: Path,
    acquisition_dir: Path,
    execute: bool,
    policy_path: Path = LICENSE_POLICY_PATH,
    include_audio_spectrograms: bool = False,
) -> dict[str, Any]:
    """Convert the raw iNaturalist manifest and merge it into `target_root`; return the report."""
    policy = load_license_policy(policy_path)
    validation = INATURALIST_VALIDATION
    settings = ConversionSettings(
        policy=policy,
        validation=validation,
        images_dir=images_dir,
        config_hash=pipeline_config_hash(policy, validation=validation),
        include_audio_spectrograms=include_audio_spectrograms,
    )
    target_manifest = target_root / "images.jsonl"
    target_stat = target_manifest.stat() if target_manifest.exists() else None
    target_rows = load_jsonl(target_manifest)
    index = DedupeIndex.from_rows(target_rows)
    target_image_ids = {str(row.get("image_id")) for row in target_rows}
    report = MergeReport(before=inventory_counts(target_rows))
    accepted: list[dict[str, Any]] = []
    duplicate_matches = {
        "exact_against_target": 0,
        "exact_against_batch": 0,
        "near_against_target": 0,
        "near_against_batch": 0,
    }
    normalized: list[dict[str, Any]] = []
    files_copied = 0
    files_present = 0
    files_pending = 0
    raw_rows = load_raw_rows(raw_manifest)
    for raw in raw_rows:
        try:
            record = convert_row(raw, settings)
        except RowRejected as rejected:
            setattr(report, f"skipped_{rejected.reason}", getattr(report, f"skipped_{rejected.reason}") + 1)
            report.record_skip(raw, rejected.detail, source=str(raw_manifest))
            continue
        row = record.to_dict()
        normalized.append(row)
        duplicate = index.match(row)
        if duplicate is not None:
            origin = "target" if duplicate.image_id in target_image_ids else "batch"
            if duplicate.kind == "near":
                report.skipped_near_duplicate += 1
                duplicate_matches[f"near_against_{origin}"] += 1
                report.record_skip(
                    raw, f"near-duplicate of {duplicate.image_id} ({duplicate.detail})", source=str(raw_manifest)
                )
            else:
                report.skipped_duplicate += 1
                duplicate_matches[f"exact_against_{origin}"] += 1
                report.record_skip(
                    raw, f"duplicate of {duplicate.image_id} ({duplicate.detail})", source=str(raw_manifest)
                )
            continue
        target_file = target_root / record.content.storage_path
        if target_file.exists():
            if sha256_file(target_file) != record.content.sha256:
                raise RuntimeError(f"{target_file} already exists with different content")
            files_present += 1
        elif execute:
            target_file.parent.mkdir(parents=True, exist_ok=True)
            source_file = images_dir / f"{record.image_id}.jpg"
            if source_file.resolve() != target_file.resolve():
                target_file.write_bytes(source_file.read_bytes())
            files_copied += 1
        else:
            files_pending += 1
        index.add(row)
        accepted.append(row)
        report.added += 1
        report.by_source[row["source"]] += 1
        report.by_license[row["license"]["id"]] += 1
    if execute and accepted:
        append_records_atomically(
            target_manifest,
            accepted,
            expected_mtime_ns=target_stat.st_mtime_ns if target_stat is not None else None,
            expected_size=target_stat.st_size if target_stat is not None else None,
        )
    report.after = inventory_counts([*target_rows, *accepted])
    acquisition_manifest = acquisition_dir / NORMALIZED_MANIFEST
    report_path = acquisition_dir / "merge_report.json"
    if execute:
        write_records_atomically(acquisition_manifest, normalized)
    payload = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "execute" if execute else "dry_run",
        "source": ImageSource.INATURALIST.value,
        "raw_manifest": str(raw_manifest),
        "images_dir": str(images_dir),
        "target_manifest": str(target_manifest),
        "acquisition_manifest": str(acquisition_manifest),
        "storage_directory": STORAGE_DIRECTORY,
        "license_claims": {"CC-BY": "cc-by-4.0", "CC0": "cc0-1.0"},
        "license_decision": LicenseDecision.ALLOW.value,
        "license_verification": (
            "source_api: iNaturalist open-data per-photo license, cross-checked against the GeoReSeT index row"
        ),
        "policy": {
            "allow_families": list(policy.allow_families),
            "opt_in_families": list(policy.opt_in_families),
            "trusted_license_sources": list(policy.trusted_license_sources),
            "accept_opt_in": policy.accept_opt_in,
        },
        "attribution": {
            "text": "the collector's attribution line kept verbatim",
            "author_source": "the observer name enriched from the iNaturalist open-data observers table",
        },
        "validation": {
            "min_width": validation.min_width,
            "min_height": validation.min_height,
            "min_bytes": validation.min_bytes,
            "allowed_formats": list(validation.allowed_formats),
            "reason": "the collector stores iNaturalist's medium rendition of at most 500 px",
        },
        "content_policy": {
            "exclude_audio_spectrograms": not settings.include_audio_spectrograms,
            "spectrogram_canvas": list(SPECTROGRAM_CANVAS),
            "rule": (
                "iNaturalist renders a sound observation on a fixed 2000x1000 canvas; its 500x250 "
                "medium is an audio spectrogram, not a photograph of a Thai place"
            ),
        },
        "geo": {
            "precision_m": None,
            "precision_note": "the GeoReSeT index records coordinates but no accuracy, so no precision is invented",
            "thailand_bounds": list(THAILAND_BOUNDS),
        },
        "rows_read": len(raw_rows),
        "converted": len(normalized),
        "files_copied": files_copied,
        "files_already_present": files_present,
        "files_pending_copy": files_pending,
        "completeness": _completeness(accepted),
        "duplicate_matches": duplicate_matches,
        **report.to_dict(),
    }
    if execute:
        payload["manifest_lines"] = manifest_line_count(target_manifest)
        payload["appended_validated"] = validate_manifest_tail(target_manifest, report.added)
        write_json_atomically(report_path, payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-manifest", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--target-root", type=Path, required=True)
    parser.add_argument("--acquisition-dir", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=LICENSE_POLICY_PATH)
    parser.add_argument("--execute", action="store_true", help="copy files, append records and write the report")
    parser.add_argument(
        "--include-audio-spectrograms",
        action="store_true",
        help="also merge iNaturalist sound spectrograms (excluded by default: they are not photographs)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = merge_inaturalist(
        raw_manifest=args.raw_manifest.resolve(),
        images_dir=args.images_dir.resolve(),
        target_root=args.target_root.resolve(),
        acquisition_dir=args.acquisition_dir.resolve(),
        execute=args.execute,
        policy_path=args.policy,
        include_audio_spectrograms=args.include_audio_spectrograms,
    )
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
