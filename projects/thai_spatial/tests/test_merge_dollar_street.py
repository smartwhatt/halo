"""Dollar Street acquisition merge: normalization, license mapping and inventory append.

The raw collector manifest is a separate dialect (candidate status, collector
provenance, acquisition-root storage paths), so these tests pin the conversion to a
schema-valid `ImageRecord`, the policy-derived CC BY 4.0 decision, the country-only
geo, the flat storage location, exact/perceptual dedupe, and the atomic append with
before/after inventory counts.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
from pathlib import Path

import pytest
from PIL import Image

from scripts.merge_dollar_street import (
    ATTRIBUTION_TEXT,
    STORAGE_DIRECTORY,
    ConversionSettings,
    RowRejected,
    convert_row,
    load_license_policy,
    merge_dollar_street,
    pipeline_config_hash,
)
from tests import support
from thai_spatial.data.collectors.license import LicensePolicy
from thai_spatial.data.filtering.validation import ImageValidationConfig
from thai_spatial.schemas import (
    Domain,
    ImageRecord,
    ImageSource,
    LicenseDecision,
    ValidationStatus,
)

FAMILY_URL = "https://www.gapminder.org/dollar-street/families/family-144"
COLLECTED_AT = "2026-12-10T00:00:00Z"


def _jpeg_bytes(seed: int) -> bytes:
    """Deterministic high-entropy JPEG: distinct seeds give distinct content hashes."""
    pixels = random.Random(seed).randbytes(800 * 600 * 3)
    image = Image.frombytes("RGB", (800, 600), pixels)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def _raw_row(path: Path, media_suffix: str) -> dict:
    data = path.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    image_id = f"img_{sha256[:16]}"
    media_id = f"5d4bedd4{media_suffix}"
    return {
        "image_id": image_id,
        "domain": "thai_real",
        "source": "dollar_street",
        "source_key": f"dollarstreet:{media_id}",
        "source_url": FAMILY_URL,
        "file_url": f"https://media.dollarstreet.org/{media_id}/{media_id}_2048.jpg",
        "license": {
            "id": "cc-by-4.0",
            "name": "Creative Commons Attribution 4.0 International",
            "decision": "allow",
            "decision_reason": "Dollar Street license statement CC BY 4.0",
            "verified": True,
            "verification_method": "manual",
            "verified_at": COLLECTED_AT,
            "url": "https://creativecommons.org/licenses/by/4.0/",
            "share_alike": False,
            "attribution_required": True,
            "commercial_ok": True,
            "derivatives_ok": True,
        },
        "attribution": {
            "attribution_text": ATTRIBUTION_TEXT,
            "source_page_url": FAMILY_URL,
            "author": "Jonathan Taylor",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
        },
        "content": {
            "bytes": len(data),
            "sha256": sha256,
            "format": "JPEG",
            "width": 800,
            "height": 600,
            "storage_path": f"data_store/acq/images/{image_id}.jpg",
            "schema_version": "image/1.0",
        },
        "provenance": {
            "collector": "dollarstreet",
            "collector_version": "0.1",
            "collected_at": COLLECTED_AT,
            "source_page_url": FAMILY_URL,
            "schema_version": "image/1.0",
        },
        "caption": "kitchen",
        "tags": ["kitchen"],
        "status": "candidate",
        "rejections": [],
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _acquisition(tmp_path: Path) -> tuple[Path, Path, Path, Path, list[dict]]:
    """Build a raw acquisition root, a target inventory and an acquisition report dir."""
    images_dir = tmp_path / "acq" / "images"
    raw_rows: list[dict] = []
    for index, suffix in enumerate(("a1", "b2", "c3"), start=1):
        data = _jpeg_bytes(index)
        image_id = f"img_{hashlib.sha256(data).hexdigest()[:16]}"
        path = images_dir / f"{image_id}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        raw_rows.append(_raw_row(path, suffix))
    raw_manifest = tmp_path / "acq" / "images.jsonl"
    _write_jsonl(raw_manifest, raw_rows)
    target_root = tmp_path / "data"
    target_root.mkdir()
    existing = support.make_image_record()
    _write_jsonl(target_root / "images.jsonl", [existing.to_dict()])
    acquisition_dir = tmp_path / "data_acq" / "dollarstreet"
    acquisition_dir.mkdir(parents=True)
    return images_dir, raw_manifest, target_root, acquisition_dir, raw_rows


def _settings(images_dir: Path, policy: LicensePolicy | None = None) -> ConversionSettings:
    chosen = policy or load_license_policy()
    return ConversionSettings(
        policy=chosen,
        validation=ImageValidationConfig(),
        images_dir=images_dir,
        config_hash=pipeline_config_hash(chosen, validation=ImageValidationConfig()),
    )


def test_convert_row_derives_a_schema_valid_record(tmp_path) -> None:
    images_dir, _, _, _, raw_rows = _acquisition(tmp_path)
    record = convert_row(raw_rows[0], _settings(images_dir))
    assert record.source is ImageSource.DOLLAR_STREET
    assert record.domain is Domain.THAI_REAL
    assert record.status is ValidationStatus.ACCEPTED
    assert record.license.id == "cc-by-4.0"
    assert record.license.decision is LicenseDecision.ALLOW
    assert record.license.verified is True
    assert record.attribution.attribution_text == ATTRIBUTION_TEXT
    assert record.attribution.author == "Jonathan Taylor"
    assert record.content.storage_path == f"{STORAGE_DIRECTORY}/{record.image_id}.jpg"
    assert len(record.content.sha256) == 64
    assert len(record.content.dhash or "") == 16 and len(record.content.phash or "") == 16
    assert record.geo is not None
    assert (record.geo.latitude, record.geo.longitude) == (None, None)
    assert record.geo.country_code == "TH"
    assert record.provenance.pipeline_version == "dollarstreet-0.1.0"
    assert record.provenance.retrieved_at == COLLECTED_AT
    assert record.provenance.source_metadata["collector"] == "dollarstreet"
    assert record.provenance.source_metadata["dollar_street_family"] == "family-144"
    assert record.provenance.source_metadata["dollar_street_media_id"] == "5d4bedd4a1"
    assert ImageRecord.from_dict(record.to_dict()).to_dict() == record.to_dict()


def test_convert_row_refuses_a_refused_license(tmp_path) -> None:
    images_dir, _, _, _, raw_rows = _acquisition(tmp_path)
    untrusted = LicensePolicy(trusted_license_sources=("wikimedia_commons", "flickr"))
    with pytest.raises(RowRejected) as rejected:
        convert_row(raw_rows[0], _settings(images_dir, untrusted))
    assert rejected.value.reason == "license"
    assert "aggregator" in str(rejected.value)


def test_merge_dry_run_then_execute_adds_rows_files_and_report(tmp_path) -> None:
    images_dir, raw_manifest, target_root, acquisition_dir, raw_rows = _acquisition(tmp_path)
    kwargs = {
        "raw_manifest": raw_manifest,
        "images_dir": images_dir,
        "target_root": target_root,
        "acquisition_dir": acquisition_dir,
    }
    dry = merge_dollar_street(**kwargs, execute=False)
    assert dry["mode"] == "dry_run"
    assert dry["rows_read"] == 3
    assert dry["converted"] == 3
    assert dry["added"] == 3
    assert dry["files_pending_copy"] == 3
    assert dry["before"]["total"] == 1
    assert dry["after"]["total"] == 4
    assert len((target_root / "images.jsonl").read_text().splitlines()) == 1
    assert not (target_root / STORAGE_DIRECTORY).exists()
    executed = merge_dollar_street(**kwargs, execute=True)
    assert executed["mode"] == "execute"
    assert executed["added"] == 3
    assert executed["files_copied"] == 3
    assert executed["files_already_present"] == 0
    assert executed["skipped_duplicate"] == 0
    assert executed["skipped_near_duplicate"] == 0
    assert executed["before"] == {
        "total": 1,
        "by_domain": {"thai_real": 1},
        "by_domain_source": {"thai_real/wikimedia_commons": 1},
    }
    assert executed["after"]["total"] == 4
    assert executed["after"]["by_domain"] == {"thai_real": 4}
    assert executed["after"]["by_domain_source"]["thai_real/dollar_street"] == 3
    assert executed["manifest_lines"] == 4
    assert executed["appended_validated"] == 3
    for raw in raw_rows:
        stored = target_root / STORAGE_DIRECTORY / f"{raw['image_id']}.jpg"
        assert stored.is_file()
        assert hashlib.sha256(stored.read_bytes()).hexdigest() == raw["content"]["sha256"]
    rows = [json.loads(line) for line in (target_root / "images.jsonl").read_text().splitlines()]
    assert len(rows) == 4
    dollar_rows = [row for row in rows if row["source"] == "dollar_street"]
    assert len(dollar_rows) == 3
    assert len({row["source_url"] for row in dollar_rows}) == 1  # the family page is shared by design
    for row in dollar_rows:
        ImageRecord.from_dict(row)
        assert row["content"]["storage_path"].startswith(f"{STORAGE_DIRECTORY}/")
    acquisition_rows = (acquisition_dir / "images.jsonl").read_text().splitlines()
    assert len(acquisition_rows) == 3
    report = json.loads((acquisition_dir / "merge_report.json").read_text())
    assert report["added"] == 3
    assert report["before"]["total"] == 1
    assert report["after"]["total"] == 4
    assert report["attribution_text"] == ATTRIBUTION_TEXT
    assert report["geo_precision"].startswith("country only")


def test_merge_is_idempotent_on_rerun(tmp_path) -> None:
    images_dir, raw_manifest, target_root, acquisition_dir, _ = _acquisition(tmp_path)
    kwargs = {
        "raw_manifest": raw_manifest,
        "images_dir": images_dir,
        "target_root": target_root,
        "acquisition_dir": acquisition_dir,
    }
    assert merge_dollar_street(**kwargs, execute=True)["added"] == 3
    second = merge_dollar_street(**kwargs, execute=True)
    assert second["added"] == 0
    assert second["skipped_duplicate"] == 3
    assert second["manifest_lines"] == 4
    assert second["files_already_present"] == 0  # duplicates are caught before the file placement step


def test_merge_skips_a_duplicate_inside_the_batch(tmp_path) -> None:
    images_dir, raw_manifest, target_root, acquisition_dir, raw_rows = _acquisition(tmp_path)
    _write_jsonl(raw_manifest, [*raw_rows, raw_rows[0]])
    report = merge_dollar_street(
        raw_manifest=raw_manifest,
        images_dir=images_dir,
        target_root=target_root,
        acquisition_dir=acquisition_dir,
        execute=True,
    )
    assert report["rows_read"] == 4
    assert report["converted"] == 4
    assert report["added"] == 3
    assert report["skipped_duplicate"] == 1
    assert report["manifest_lines"] == 4
