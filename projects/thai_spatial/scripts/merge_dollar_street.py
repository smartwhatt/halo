"""Normalize the Gapminder Dollar Street acquisition and merge it into the inventory.

The Dollar Street collector wrote its manifest in the collector's own dialect: a
candidate `status`, collector/version/date provenance keys and an acquisition-root
storage path. This driver converts each row into a schema-valid `ImageRecord` — the
license decision is re-derived through the project allowlist (Dollar Street is a
trusted license source, so the site's CC BY 4.0 statement decides), the ContentInfo
is recomputed from the stored JPEG (SHA-256, dimensions, format, dHash, pHash), the
storage path moves under `images/thai_real/dollar_street/`, and the raw collector
provenance is kept in `Provenance.source_metadata`. Geographic precision is a
country only: Dollar Street publishes no per-photo coordinates, so no coordinates
are invented.

Accepted rows are appended to the target manifest atomically after the same exact
and perceptual dedupe the general merge tool applies, and a merge report with the
before/after domain and source inventory is written beside the acquisition root.

    python -m scripts.merge_dollar_street --raw-manifest data_acq/dollarstreet/images.raw.jsonl \
        --images-dir data/images/thai_real/dollar_street --target-root data \
        --acquisition-dir data_acq/dollarstreet --execute
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
)
from thai_spatial.data.filtering.validation import ImageValidationConfig, validate_image_file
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
PIPELINE_VERSION = "dollarstreet-0.1.0"
#: Target-relative directory the stored JPEGs live in (flat, one file per image id).
STORAGE_DIRECTORY = "images/thai_real/dollar_street"
#: The verbatim attribution the Dollar Street CC BY 4.0 license requires.
ATTRIBUTION_TEXT = "Photo by Jonathan Taylor, Gapminder Dollar Street, CC BY 4.0"
#: The license claim the about page makes; the policy decides it.
LICENSE_CLAIM = "CC BY 4.0"
COUNTRY_CODE = "TH"
COUNTRY_NAME = "Thailand"
_RAW_LICENSE_STATEMENT = "Dollar Street about page states CC BY 4.0"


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


def pipeline_config_hash(policy: LicensePolicy, *, validation: ImageValidationConfig) -> str:
    """Return the deterministic hash of the settings that shape this conversion."""
    return content_hash(
        {
            "pipeline_version": PIPELINE_VERSION,
            "source": ImageSource.DOLLAR_STREET.value,
            "storage_directory": STORAGE_DIRECTORY,
            "license_claim": LICENSE_CLAIM,
            "allow_families": list(policy.allow_families),
            "opt_in_families": list(policy.opt_in_families),
            "trusted_license_sources": list(policy.trusted_license_sources),
            "accept_opt_in": policy.accept_opt_in,
            "allowed_formats": list(validation.allowed_formats),
            "min_width": validation.min_width,
            "min_height": validation.min_height,
        }
    )


def _family_slug(source_page_url: str) -> str:
    """Return the Dollar Street family slug a source page URL names."""
    slug = source_page_url.rstrip("/").rsplit("/", 1)[-1]
    return slug or "unknown-family"


def _required_text(mapping: Mapping[str, Any], key: str, where: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise RowRejected("invalid", f"{where}.{key} is missing")
    return value


def convert_row(raw: Mapping[str, Any], settings: ConversionSettings) -> ImageRecord:
    """Convert one raw collector row into a validated `ImageRecord`.

    Raises `RowRejected` with the counter reason ("invalid", "missing_file",
    "hash_mismatch", "license") when the row cannot be admitted.
    """
    try:
        return _convert_row(raw, settings)
    except RowRejected:
        raise
    except (KeyError, TypeError, ValueError, SchemaError) as error:
        raise RowRejected("invalid", f"{type(error).__name__}: {error}") from error


def _convert_row(raw: Mapping[str, Any], settings: ConversionSettings) -> ImageRecord:
    if str(raw.get("source")) != ImageSource.DOLLAR_STREET.value:
        raise RowRejected("invalid", f"source {raw.get('source')!r} is not {ImageSource.DOLLAR_STREET.value!r}")
    if str(raw.get("domain")) != Domain.THAI_REAL.value:
        raise RowRejected("invalid", f"domain {raw.get('domain')!r} is not {Domain.THAI_REAL.value!r}")
    image_id = _required_text(raw, "image_id", "row")
    source_key = _required_text(raw, "source_key", "row")
    source_page_url = _required_text(raw, "source_url", "row")
    file_url = _required_text(raw, "file_url", "row")
    source_file = settings.images_dir / f"{image_id}.jpg"
    if not source_file.is_file():
        raise RowRejected("missing_file", f"{source_file} does not exist")
    validation = validate_image_file(source_file, settings.validation)
    if not validation.ok or validation.image is None:
        reasons = "; ".join(f"{item.code}: {item.detail}" for item in validation.rejections)
        raise RowRejected("invalid", f"image validation failed ({reasons})")
    content = validation.image
    raw_content = raw.get("content") or {}
    raw_sha256 = raw_content.get("sha256")
    if raw_sha256 is not None and raw_sha256 != content.sha256:
        raise RowRejected("hash_mismatch", f"raw sha256 {raw_sha256} != stored {content.sha256}")
    expected_image_id = image_id_from_sha256(content.sha256)
    if expected_image_id != image_id:
        raise RowRejected("hash_mismatch", f"image id {image_id} != content-addressed {expected_image_id}")
    license_info = build_license_info(
        LICENSE_CLAIM,
        policy=settings.policy,
        source=ImageSource.DOLLAR_STREET,
        verification_method=VerificationMethod.MANUAL,
        verified_at=_verified_at(raw),
    )
    if license_info.decision is not LicenseDecision.ALLOW:
        raise RowRejected("license", license_info.decision_reason)
    raw_attribution = raw.get("attribution") or {}
    attribution_text = raw_attribution.get("attribution_text") or ATTRIBUTION_TEXT
    if not isinstance(attribution_text, str) or not attribution_text.strip():
        raise RowRejected("invalid", "attribution text is missing")
    family = _family_slug(source_page_url)
    provenance = _build_provenance(raw, settings, source_page_url, family, source_key)
    record = ImageRecord(
        image_id=image_id,
        domain=Domain.THAI_REAL,
        source=ImageSource.DOLLAR_STREET,
        source_key=source_key,
        source_url=source_page_url,
        file_url=file_url,
        license=license_info,
        attribution=Attribution(
            attribution_text=attribution_text,
            source_page_url=source_page_url,
            author=_optional_text(raw_attribution.get("author")) or "Jonathan Taylor",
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
        provenance=provenance,
        geo=GeoInfo(
            country_code=COUNTRY_CODE,
            country=COUNTRY_NAME,
            evidence=[
                f"Dollar Street family page {family} is in Thailand; "
                "the source publishes no per-photo coordinates, so none are recorded"
            ],
        ),
        thai_relevance=ThaiRelevance(
            label="thai",
            evidence=[f"Dollar Street family page {family} is in Thailand (country-level source metadata)"],
        ),
        caption=_optional_text(raw.get("caption")),
        tags=_text_list(raw.get("tags")),
        categories=["Gapminder Dollar Street"],
        status=ValidationStatus.ACCEPTED,
    )
    record.validate()
    return record


def _verified_at(raw: Mapping[str, Any]) -> str | None:
    license_info = raw.get("license") or {}
    verified_at = license_info.get("verified_at")
    if isinstance(verified_at, str) and verified_at.endswith("Z") and "T" in verified_at:
        return verified_at
    return None


def _optional_text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _text_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item]


def _build_provenance(
    raw: Mapping[str, Any],
    settings: ConversionSettings,
    source_page_url: str,
    family: str,
    source_key: str,
) -> Provenance:
    raw_provenance = raw.get("provenance") or {}
    retrieved_at = raw_provenance.get("collected_at")
    if not isinstance(retrieved_at, str) or not retrieved_at:
        raise RowRejected("invalid", "provenance.collected_at is missing")
    raw_attribution = raw.get("attribution") or {}
    media_id = source_key.split(":", 1)[-1]
    source_metadata = {
        "collector": _optional_text(raw_provenance.get("collector")) or "dollarstreet",
        "collector_version": _optional_text(raw_provenance.get("collector_version")) or "0.1",
        "collected_at": retrieved_at,
        "dollar_street_family": family,
        "dollar_street_media_id": media_id,
        "photographer": _optional_text(raw_attribution.get("author")) or "Jonathan Taylor",
        "license_statement": _RAW_LICENSE_STATEMENT,
        "raw_file_url": _optional_text(raw.get("file_url")) or "",
        "raw_provenance_url": _optional_text(raw_provenance.get("source_page_url")) or source_page_url,
    }
    return Provenance(
        retrieved_at=retrieved_at,
        pipeline_version=PIPELINE_VERSION,
        config_hash=settings.config_hash,
        source_query=f"dollarstreet:{family}",
        source_metadata={key: value for key, value in source_metadata.items() if value},
    )


def merge_dollar_street(
    *,
    raw_manifest: Path,
    images_dir: Path,
    target_root: Path,
    acquisition_dir: Path,
    execute: bool,
    policy_path: Path = LICENSE_POLICY_PATH,
) -> dict[str, Any]:
    """Convert the raw Dollar Street manifest and merge it into `target_root`; return the report."""
    policy = load_license_policy(policy_path)
    validation = ImageValidationConfig()
    settings = ConversionSettings(
        policy=policy,
        validation=validation,
        images_dir=images_dir,
        config_hash=pipeline_config_hash(policy, validation=validation),
    )
    target_manifest = target_root / "images.jsonl"
    target_stat = target_manifest.stat() if target_manifest.exists() else None
    target_rows = load_jsonl(target_manifest)
    index = DedupeIndex.from_rows(target_rows)
    report = MergeReport(before=inventory_counts(target_rows))
    accepted: list[dict[str, Any]] = []
    normalized: list[dict[str, Any]] = []
    files_copied = 0
    files_present = 0
    files_pending = 0
    raw_rows = load_jsonl(raw_manifest)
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
            if duplicate.kind == "near":
                report.skipped_near_duplicate += 1
                report.record_skip(
                    raw, f"near-duplicate of {duplicate.image_id} ({duplicate.detail})", source=str(raw_manifest)
                )
            else:
                report.skipped_duplicate += 1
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
                shutil.copy2(source_file, target_file)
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
    acquisition_manifest = acquisition_dir / "images.jsonl"
    report_path = acquisition_dir / "merge_report.json"
    if execute:
        write_records_atomically(acquisition_manifest, normalized)
    payload = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "execute" if execute else "dry_run",
        "source": ImageSource.DOLLAR_STREET.value,
        "raw_manifest": str(raw_manifest),
        "images_dir": str(images_dir),
        "target_manifest": str(target_manifest),
        "acquisition_manifest": str(acquisition_manifest),
        "storage_directory": STORAGE_DIRECTORY,
        "license_claim": LICENSE_CLAIM,
        "license_decision": LicenseDecision.ALLOW.value,
        "policy": {
            "allow_families": list(policy.allow_families),
            "opt_in_families": list(policy.opt_in_families),
            "trusted_license_sources": list(policy.trusted_license_sources),
            "accept_opt_in": policy.accept_opt_in,
        },
        "attribution_text": ATTRIBUTION_TEXT,
        "geo_precision": "country only (no coordinates published by the source)",
        "rows_read": len(raw_rows),
        "converted": len(normalized),
        "files_copied": files_copied,
        "files_already_present": files_present,
        "files_pending_copy": files_pending,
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = merge_dollar_street(
        raw_manifest=args.raw_manifest.resolve(),
        images_dir=args.images_dir.resolve(),
        target_root=args.target_root.resolve(),
        acquisition_dir=args.acquisition_dir.resolve(),
        execute=args.execute,
        policy_path=args.policy,
    )
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
