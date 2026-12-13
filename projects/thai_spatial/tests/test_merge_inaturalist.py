"""iNaturalist acquisition merge: normalization, license mapping and inventory append.

The raw collector manifest is a separate dialect (candidate status, collector
provenance, acquisition-root storage paths, an already-decided license dictionary),
so these tests pin the conversion to a schema-valid `ImageRecord`, the policy-derived
CC-BY/CC0 decision re-checked against the raw attribution line, the in-Thailand geo
evidence with no invented precision, the flat storage location, exact/perceptual
dedupe against the target, and the atomic append with before/after inventory counts.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
from pathlib import Path

import pytest
from PIL import Image

from scripts.merge_inaturalist import (
    INATURALIST_VALIDATION,
    PIPELINE_VERSION,
    STORAGE_DIRECTORY,
    ConversionSettings,
    RowRejected,
    convert_row,
    load_raw_rows,
    merge_inaturalist,
    pipeline_config_hash,
)
from tests import support
from thai_spatial.data.collectors.license import LicensePolicy, load_license_policy
from thai_spatial.data.filtering.validation import ImageValidationConfig, validate_image_bytes
from thai_spatial.schemas import (
    Domain,
    ImageRecord,
    ImageSource,
    LicenseDecision,
    ValidationStatus,
)

PHOTO_PAGE = "https://www.inaturalist.org/photos/"
COLLECTED_AT = "2026-12-10T00:00:00Z"
BANGKOK = (13.7563, 100.5018)
#: A GeoReSeT iNaturalist index point east of the project's Thailand bounding box.
OUTSIDE_THAILAND = (20.2679025654, 105.9065820649)
LICENSE_FIELDS = {
    "CC-BY": ("cc-by-4.0", "Creative Commons Attribution 4.0", "https://creativecommons.org/licenses/by/4.0/"),
    "CC0": ("cc0-1.0", "CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
}


def _image(seed: int, size: tuple[int, int] = (640, 480)) -> Image.Image:
    """Deterministic structured RGB image: distinct seeds give distinct pixels."""
    width, height = size
    image = Image.new("RGB", (width, height))
    pixels = image.load()
    for y in range(height):
        for x in range(0, width, 4):
            value = (x * 255 // width + y * 255 // height) % 256
            for offset in range(min(4, width - x)):
                pixels[x + offset, y] = (value, (value * 2) % 256, (value * 3) % 256)
    rng = random.Random(seed)
    for _ in range(6):
        left, top = rng.randrange(0, width - 100), rng.randrange(0, height - 100)
        color = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
        for y in range(top, top + 80):
            for x in range(left, left + 100):
                pixels[x, y] = color
    return image


def _jpeg_bytes(seed: int, *, quality: int = 90, size: tuple[int, int] = (640, 480)) -> bytes:
    """Deterministic high-entropy JPEG: distinct seeds give distinct content hashes."""
    buffer = io.BytesIO()
    _image(seed, size).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def _raw_row(
    path: Path,
    photo_id: str,
    *,
    license_code: str = "CC-BY",
    observer: str = "Test Observer",
    coordinates: tuple[float, float] = BANGKOK,
    meta_size: tuple[int, int] = (4032, 3024),
) -> dict:
    """Build one row in the dialect the iNaturalist collector writes."""
    data = path.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    image_id = f"img_{sha256[:16]}"
    license_id, license_name, license_url = LICENSE_FIELDS[license_code]
    author = observer if license_code == "CC-BY" else None
    attribution_text = f"© {observer}, {license_code}, via iNaturalist" if author else "CC0, via iNaturalist"
    return {
        "image_id": image_id,
        "domain": "thai_real",
        "source": "inaturalist",
        "source_key": f"inaturalist:{photo_id}",
        "source_url": f"{PHOTO_PAGE}{photo_id}",
        "file_url": f"https://inaturalist-open-data.s3.amazonaws.com/photos/{photo_id}/medium.jpg",
        "license": {
            "id": license_id,
            "name": license_name,
            "decision": "allow",
            "decision_reason": "iNaturalist open-data per-photo license",
            "verified": True,
            "verification_method": "source_api",
            "verified_at": COLLECTED_AT,
            "url": license_url,
            "share_alike": False,
            "attribution_required": author is not None,
            "commercial_ok": True,
            "derivatives_ok": True,
        },
        "attribution": {
            "attribution_text": attribution_text,
            "source_page_url": f"{PHOTO_PAGE}{photo_id}",
            "author": author,
            "license_url": license_url,
        },
        "content": {
            "bytes": len(data),
            "sha256": sha256,
            "format": "JPEG",
            "width": meta_size[0],
            "height": meta_size[1],
            "storage_path": f"data_acq/inat/images/{image_id}.jpg",
            "schema_version": "image/1.0",
        },
        "provenance": {
            "collector": "inaturalist",
            "collector_version": "0.1",
            "collected_at": COLLECTED_AT,
            "source_page_url": f"{PHOTO_PAGE}{photo_id}",
            "schema_version": "image/1.0",
        },
        "geo": {"lat": coordinates[0], "lon": coordinates[1], "accuracy_m": None},
        "caption": None,
        "tags": ["inaturalist", "thailand"],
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
    for index, photo_id in enumerate(("1001", "1002", "1003"), start=1):
        data = _jpeg_bytes(index)
        image_id = f"img_{hashlib.sha256(data).hexdigest()[:16]}"
        path = images_dir / f"{image_id}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        raw_rows.append(_raw_row(path, photo_id, license_code="CC0" if index == 3 else "CC-BY"))
    raw_manifest = tmp_path / "acq" / "images.jsonl"
    _write_jsonl(raw_manifest, raw_rows)
    target_root = tmp_path / "data"
    target_root.mkdir()
    _write_jsonl(target_root / "images.jsonl", [support.make_image_record().to_dict()])
    acquisition_dir = tmp_path / "data_acq" / "inat"
    acquisition_dir.mkdir(parents=True)
    return images_dir, raw_manifest, target_root, acquisition_dir, raw_rows


def _settings(images_dir: Path, policy: LicensePolicy | None = None) -> ConversionSettings:
    chosen = policy or load_license_policy()
    return ConversionSettings(
        policy=chosen,
        validation=INATURALIST_VALIDATION,
        images_dir=images_dir,
        config_hash=pipeline_config_hash(chosen, validation=INATURALIST_VALIDATION),
    )


def test_convert_row_derives_a_schema_valid_record(tmp_path) -> None:
    images_dir, _, _, _, raw_rows = _acquisition(tmp_path)
    record = convert_row(raw_rows[0], _settings(images_dir))
    assert record.source is ImageSource.INATURALIST
    assert record.domain is Domain.THAI_REAL
    assert record.status is ValidationStatus.ACCEPTED
    assert record.license.id == "cc-by-4.0"
    assert record.license.decision is LicenseDecision.ALLOW
    assert record.license.verified is True
    assert record.license.verification_method == "source_api"
    assert record.license.raw == "CC-BY"
    assert record.attribution.attribution_text == raw_rows[0]["attribution"]["attribution_text"]
    assert record.attribution.author == "Test Observer"
    assert record.attribution.source_page_url == f"{PHOTO_PAGE}1001"
    assert record.attribution.license_url == "https://creativecommons.org/licenses/by/4.0/"
    assert record.source_url == f"{PHOTO_PAGE}1001"
    assert record.content.storage_path == f"{STORAGE_DIRECTORY}/{record.image_id}.jpg"
    assert len(record.content.sha256) == 64
    assert len(record.content.dhash or "") == 16 and len(record.content.phash or "") == 16
    # The stored rendition's own dimensions, not the 4032x3024 source photo metadata.
    assert (record.content.width, record.content.height) == (640, 480)
    assert record.content.bytes == len((images_dir / f"{record.image_id}.jpg").read_bytes())
    assert record.geo is not None
    assert (record.geo.latitude, record.geo.longitude) == pytest.approx(BANGKOK)
    assert record.geo.precision_m is None
    assert record.geo.country_code == "TH"
    assert record.geo.country == "Thailand"
    assert any("GeoReSeT iNaturalist index row" in item for item in record.geo.evidence)
    assert record.thai_relevance is not None
    assert record.thai_relevance.label == "thai"
    assert any("inside the Thailand bounding box" in item for item in record.thai_relevance.evidence)
    assert record.provenance.pipeline_version == PIPELINE_VERSION
    assert record.provenance.retrieved_at == COLLECTED_AT
    assert record.provenance.source_query == "georeset:thai_index_inat"
    metadata = record.provenance.source_metadata
    assert metadata["collector"] == "inaturalist"
    assert metadata["inaturalist_photo_id"] == "1001"
    assert metadata["inaturalist_observer"] == "Test Observer"
    assert metadata["inaturalist_license"] == "CC-BY"
    assert metadata["inaturalist_license_id"] == "cc-by-4.0"
    assert metadata["inaturalist_photo_width"] == "4032"
    assert metadata["inaturalist_photo_height"] == "3024"
    assert metadata["raw_storage_path"] == raw_rows[0]["content"]["storage_path"]
    assert ImageRecord.from_dict(record.to_dict()).to_dict() == record.to_dict()


def test_convert_row_keeps_a_cc0_license_without_an_author(tmp_path) -> None:
    images_dir, _, _, _, raw_rows = _acquisition(tmp_path)
    record = convert_row(raw_rows[2], _settings(images_dir))
    assert record.license.id == "cc0-1.0"
    assert record.license.decision is LicenseDecision.ALLOW
    assert record.license.url == "https://creativecommons.org/publicdomain/zero/1.0/"
    assert record.attribution.author is None
    assert record.attribution.attribution_text == "CC0, via iNaturalist"
    assert record.attribution.source_page_url == f"{PHOTO_PAGE}1003"


def test_convert_row_refuses_a_license_the_attribution_contradicts(tmp_path) -> None:
    """The collector's derived license id must never override the source's own code.

    A photo re-licensed NC after the GeoReSeT index was built leaves the dictionary
    claiming CC0 while the attribution line still names CC-BY-NC; admitting it would
    store an NC image as CC0.
    """
    images_dir, _, _, _, raw_rows = _acquisition(tmp_path)
    raw = dict(raw_rows[0])
    raw["license"] = dict(raw["license"], id="cc0-1.0", name="CC0 1.0")
    raw["attribution"] = dict(raw["attribution"], attribution_text="© Test Observer, CC-BY-NC, via iNaturalist")
    with pytest.raises(RowRejected) as rejected:
        convert_row(raw, _settings(images_dir))
    assert rejected.value.reason == "license"
    assert "cc-by-nc-4.0" in str(rejected.value)


def test_convert_row_refuses_a_denied_claim_recorded_as_allowed(tmp_path) -> None:
    """The raw row's `decision: allow` is collector output, not evidence."""
    images_dir, _, _, _, raw_rows = _acquisition(tmp_path)
    raw = dict(raw_rows[0])
    raw["license"] = dict(raw["license"], id="cc-by-sa-4.0", name="Creative Commons Attribution-ShareAlike 4.0")
    raw["attribution"] = dict(raw["attribution"], attribution_text="© Test Observer, CC-BY-SA, via iNaturalist")
    assert raw["license"]["decision"] == "allow"
    with pytest.raises(RowRejected) as rejected:
        convert_row(raw, _settings(images_dir))
    assert rejected.value.reason == "license"
    assert "share-alike" in str(rejected.value)


def test_convert_row_refuses_an_untrusted_license_source(tmp_path) -> None:
    """Dropping inaturalist from the trusted list must deny its claims."""
    images_dir, _, _, _, raw_rows = _acquisition(tmp_path)
    untrusted = LicensePolicy(trusted_license_sources=("wikimedia_commons", "flickr"))
    with pytest.raises(RowRejected) as rejected:
        convert_row(raw_rows[0], _settings(images_dir, untrusted))
    assert rejected.value.reason == "license"


def test_convert_row_refuses_coordinates_outside_thailand(tmp_path) -> None:
    """The GeoReSeT index is wider than Thailand, so out-of-box rows are not relabelled."""
    images_dir, _, _, _, raw_rows = _acquisition(tmp_path)
    raw = dict(raw_rows[0])
    raw["geo"] = {"lat": OUTSIDE_THAILAND[0], "lon": OUTSIDE_THAILAND[1], "accuracy_m": None}
    with pytest.raises(RowRejected) as rejected:
        convert_row(raw, _settings(images_dir))
    assert rejected.value.reason == "non_thai_geo"


def test_convert_row_refuses_missing_or_inconsistent_files(tmp_path) -> None:
    images_dir, _, _, _, raw_rows = _acquisition(tmp_path)
    settings = _settings(images_dir)
    missing = dict(raw_rows[0])
    missing["image_id"] = "img_" + "f" * 16
    missing["content"] = dict(missing["content"], storage_path="data_acq/inat/images/img_" + "f" * 16 + ".jpg")
    with pytest.raises(RowRejected) as rejected:
        convert_row(missing, settings)
    assert rejected.value.reason == "missing_file"

    inconsistent = json.loads(json.dumps(raw_rows[0]))
    inconsistent["content"]["storage_path"] = "data_acq/inat/images/not-this-image.jpg"
    with pytest.raises(RowRejected) as rejected:
        convert_row(inconsistent, settings)
    assert rejected.value.reason == "invalid"


def test_convert_row_refuses_a_tampered_rendition(tmp_path) -> None:
    images_dir, _, _, _, raw_rows = _acquisition(tmp_path)
    record_path = images_dir / f"{raw_rows[0]['image_id']}.jpg"
    record_path.write_bytes(record_path.read_bytes() + b"tampered")
    with pytest.raises(RowRejected) as rejected:
        convert_row(raw_rows[0], _settings(images_dir))
    assert rejected.value.reason == "hash_mismatch"


def test_convert_row_refuses_a_non_inaturalist_source(tmp_path) -> None:
    images_dir, _, _, _, raw_rows = _acquisition(tmp_path)
    raw = dict(raw_rows[0], source="wikimedia_commons")
    with pytest.raises(RowRejected) as rejected:
        convert_row(raw, _settings(images_dir))
    assert rejected.value.reason == "invalid"


def test_merge_dry_run_then_execute_adds_rows_files_and_report(tmp_path) -> None:
    images_dir, raw_manifest, target_root, acquisition_dir, raw_rows = _acquisition(tmp_path)
    outside = json.loads(json.dumps(raw_rows[0]))
    outside["source_key"] = "inaturalist:9999"
    outside["source_url"] = f"{PHOTO_PAGE}9999"
    outside["attribution"]["source_page_url"] = f"{PHOTO_PAGE}9999"
    outside["geo"] = {"lat": OUTSIDE_THAILAND[0], "lon": OUTSIDE_THAILAND[1], "accuracy_m": None}
    _write_jsonl(raw_manifest, [*raw_rows[:2], outside, raw_rows[2], raw_rows[0]])
    kwargs = {
        "raw_manifest": raw_manifest,
        "images_dir": images_dir,
        "target_root": target_root,
        "acquisition_dir": acquisition_dir,
    }
    dry = merge_inaturalist(**kwargs, execute=False)
    assert dry["mode"] == "dry_run"
    assert dry["rows_read"] == 5
    assert dry["converted"] == 4
    assert dry["added"] == 3
    assert dry["skipped_non_thai_geo"] == 1
    assert dry["skipped_duplicate"] == 1
    assert dry["files_pending_copy"] == 3
    assert dry["before"]["total"] == 1
    assert dry["after"]["total"] == 4
    assert len((target_root / "images.jsonl").read_text().splitlines()) == 1
    assert not (target_root / STORAGE_DIRECTORY).exists()
    assert not (acquisition_dir / "merge_report.json").exists()

    executed = merge_inaturalist(**kwargs, execute=True)
    assert executed["mode"] == "execute"
    assert executed["added"] == 3
    assert executed["files_copied"] == 3
    assert executed["files_already_present"] == 0
    assert executed["skipped_duplicate"] == 1
    assert executed["skipped_near_duplicate"] == 0
    assert executed["before"] == {
        "total": 1,
        "by_domain": {"thai_real": 1},
        "by_domain_source": {"thai_real/wikimedia_commons": 1},
    }
    assert executed["after"] == {
        "total": 4,
        "by_domain": {"thai_real": 4},
        "by_domain_source": {"thai_real/inaturalist": 3, "thai_real/wikimedia_commons": 1},
    }
    assert executed["manifest_lines"] == 4
    assert executed["appended_validated"] == 3
    assert executed["by_source"] == {"inaturalist": 3}
    assert executed["by_license"] == {"cc-by-4.0": 2, "cc0-1.0": 1}
    assert executed["completeness"] == {
        "license_verified": 3,
        "license_url_present": 3,
        "attribution_text_present": 3,
        "source_page_present": 3,
        "author_named": 2,
        "coordinates_present": 3,
    }
    for raw in raw_rows:
        stored = target_root / STORAGE_DIRECTORY / f"{raw['image_id']}.jpg"
        assert stored.is_file()
        assert hashlib.sha256(stored.read_bytes()).hexdigest() == raw["content"]["sha256"]
    rows = [json.loads(line) for line in (target_root / "images.jsonl").read_text().splitlines()]
    assert len(rows) == 4
    inaturalist_rows = [row for row in rows if row["source"] == "inaturalist"]
    assert len(inaturalist_rows) == 3
    expected_pages = {f"{PHOTO_PAGE}{photo_id}" for photo_id in ("1001", "1002", "1003")}
    assert {row["source_url"] for row in inaturalist_rows} == expected_pages
    for row in inaturalist_rows:
        ImageRecord.from_dict(row)
        assert row["content"]["storage_path"].startswith(f"{STORAGE_DIRECTORY}/")
        assert row["domain"] == "thai_real"
    acquisition_rows = (acquisition_dir / "images.normalized.jsonl").read_text().splitlines()
    assert len(acquisition_rows) == 4
    report = json.loads((acquisition_dir / "merge_report.json").read_text())
    assert report["added"] == 3
    assert report["skipped_non_thai_geo"] == 1
    assert report["before"]["total"] == 1
    assert report["after"]["total"] == 4
    assert report["license_claims"] == {"CC-BY": "cc-by-4.0", "CC0": "cc0-1.0"}
    assert report["geo"]["precision_m"] is None
    assert report["raw_manifest"] == str(raw_manifest)
    assert not list(target_root.glob(".*.tmp"))


def test_merge_is_idempotent_on_rerun(tmp_path) -> None:
    images_dir, raw_manifest, target_root, acquisition_dir, _ = _acquisition(tmp_path)
    kwargs = {
        "raw_manifest": raw_manifest,
        "images_dir": images_dir,
        "target_root": target_root,
        "acquisition_dir": acquisition_dir,
    }
    assert merge_inaturalist(**kwargs, execute=True)["added"] == 3
    second = merge_inaturalist(**kwargs, execute=True)
    assert second["added"] == 0
    assert second["skipped_duplicate"] == 3
    assert second["manifest_lines"] == 4
    assert second["files_copied"] == 0


def test_merge_refuses_an_empty_or_mid_write_raw_manifest(tmp_path) -> None:
    """A still-running collector must never be merged as a partial acquisition."""
    images_dir, raw_manifest, target_root, acquisition_dir, raw_rows = _acquisition(tmp_path)
    kwargs = {
        "images_dir": images_dir,
        "target_root": target_root,
        "acquisition_dir": acquisition_dir,
    }
    raw_manifest.write_text("", encoding="utf-8")
    with pytest.raises(RuntimeError, match="no rows"):
        merge_inaturalist(raw_manifest=raw_manifest, **kwargs, execute=False)
    raw_manifest.write_text(json.dumps(raw_rows[0]), encoding="utf-8")
    with pytest.raises(RuntimeError, match="mid-write"):
        merge_inaturalist(raw_manifest=raw_manifest, **kwargs, execute=False)
    raw_manifest.write_text("\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="no rows"):
        load_raw_rows(raw_manifest)


def test_merge_skips_near_duplicates_of_the_target(tmp_path) -> None:
    """A re-encoded copy of an inventory image is skipped, not duplicated."""
    raw_bytes = _jpeg_bytes(1, quality=70)
    target_bytes = _jpeg_bytes(1, quality=92)
    assert hashlib.sha256(raw_bytes).digest() != hashlib.sha256(target_bytes).digest()
    target = tmp_path / "data"
    target.mkdir()
    existing = support.make_image_record().to_dict()
    validated = validate_image_bytes(target_bytes, ImageValidationConfig())
    assert validated.image is not None
    existing["content"].update(
        {
            "sha256": validated.image.sha256,
            "width": validated.image.width,
            "height": validated.image.height,
            "dhash": validated.image.dhash,
            "phash": validated.image.phash,
        }
    )
    _write_jsonl(target / "images.jsonl", [existing])
    source = tmp_path / "acq"
    images_dir = source / "images"
    image_id = f"img_{hashlib.sha256(raw_bytes).hexdigest()[:16]}"
    (images_dir).mkdir(parents=True)
    (images_dir / f"{image_id}.jpg").write_bytes(raw_bytes)
    raw_rows = [_raw_row(images_dir / f"{image_id}.jpg", "2001")]
    _write_jsonl(source / "images.jsonl", raw_rows)
    acquisition_dir = tmp_path / "data_acq" / "inat"
    acquisition_dir.mkdir(parents=True)
    report = merge_inaturalist(
        raw_manifest=source / "images.jsonl",
        images_dir=images_dir,
        target_root=target,
        acquisition_dir=acquisition_dir,
        execute=True,
    )
    assert report["added"] == 0
    assert report["skipped_near_duplicate"] == 1
    assert report["duplicate_matches"]["near_against_target"] == 1
    assert report["duplicate_matches"]["near_against_batch"] == 0
    assert report["details"][0]["reason"].startswith("near-duplicate")
    assert len((target / "images.jsonl").read_text().splitlines()) == 1
    assert not (target / STORAGE_DIRECTORY).exists()


def test_merge_skips_an_exact_sha_duplicate_of_the_target(tmp_path) -> None:
    images_dir, raw_manifest, target_root, acquisition_dir, raw_rows = _acquisition(tmp_path)
    existing = support.make_image_record().to_dict()
    existing["content"]["sha256"] = raw_rows[0]["content"]["sha256"]
    existing["content"]["bytes"] = raw_rows[0]["content"]["bytes"]
    _write_jsonl(target_root / "images.jsonl", [existing])
    report = merge_inaturalist(
        raw_manifest=raw_manifest,
        images_dir=images_dir,
        target_root=target_root,
        acquisition_dir=acquisition_dir,
        execute=True,
    )
    assert report["skipped_duplicate"] == 1
    assert report["duplicate_matches"]["exact_against_target"] == 1
    assert report["added"] == 2
    assert report["details"][0]["reason"].startswith("duplicate of")


def test_merge_skips_a_duplicate_inside_the_batch(tmp_path) -> None:
    images_dir, raw_manifest, target_root, acquisition_dir, raw_rows = _acquisition(tmp_path)
    _write_jsonl(raw_manifest, [*raw_rows, raw_rows[0]])
    report = merge_inaturalist(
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
    assert report["duplicate_matches"]["exact_against_batch"] == 1
    assert report["manifest_lines"] == 4


def _spectrogram_row(tmp_path: Path, photo_id: str = "3001") -> tuple[Path, dict]:
    """A raw row for iNaturalist's 500x250 medium of a 2000x1000 sound spectrogram."""
    images_dir = tmp_path / "acq" / "images"
    data = _jpeg_bytes(7, size=(500, 250))
    image_id = f"img_{hashlib.sha256(data).hexdigest()[:16]}"
    path = images_dir / f"{image_id}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return images_dir, _raw_row(path, photo_id, meta_size=(2000, 1000))


def test_convert_row_skips_audio_spectrograms_by_default(tmp_path) -> None:
    """iNaturalist renders sounds on a 2000x1000 canvas; that file is not a photo."""
    images_dir, raw = _spectrogram_row(tmp_path)
    with pytest.raises(RowRejected) as rejected:
        convert_row(raw, _settings(images_dir))
    assert rejected.value.reason == "non_photographic"
    included = ConversionSettings(
        policy=load_license_policy(),
        validation=INATURALIST_VALIDATION,
        images_dir=images_dir,
        config_hash=pipeline_config_hash(load_license_policy(), validation=INATURALIST_VALIDATION),
        include_audio_spectrograms=True,
    )
    record = convert_row(raw, included)
    assert (record.content.width, record.content.height) == (500, 250)


def test_convert_row_keeps_a_two_to_one_photograph(tmp_path) -> None:
    """Only the generated 2000x1000 canvas is a spectrogram, not every panoramic photo."""
    images_dir = tmp_path / "acq" / "images"
    data = _jpeg_bytes(8, size=(640, 320))
    image_id = f"img_{hashlib.sha256(data).hexdigest()[:16]}"
    path = images_dir / f"{image_id}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    raw = _raw_row(path, "3002", meta_size=(2048, 1024))
    record = convert_row(raw, _settings(images_dir))
    assert record.source is ImageSource.INATURALIST


def test_merge_reports_audio_spectrograms_separately(tmp_path) -> None:
    images_dir, raw_manifest, target_root, acquisition_dir, raw_rows = _acquisition(tmp_path)
    _, spectrogram = _spectrogram_row(tmp_path)
    _write_jsonl(raw_manifest, [*raw_rows, spectrogram])
    kwargs = {
        "raw_manifest": raw_manifest,
        "images_dir": images_dir,
        "target_root": target_root,
        "acquisition_dir": acquisition_dir,
    }
    report = merge_inaturalist(**kwargs, execute=False)
    assert report["rows_read"] == 4
    assert report["converted"] == 3
    assert report["skipped_non_photographic"] == 1
    assert report["content_policy"]["exclude_audio_spectrograms"] is True
    included = merge_inaturalist(**kwargs, execute=True, include_audio_spectrograms=True)
    assert included["added"] == 4
    assert included["skipped_non_photographic"] == 0
    assert included["content_policy"]["exclude_audio_spectrograms"] is False
    assert included["completeness"]["coordinates_present"] == 4
    assert (target_root / STORAGE_DIRECTORY / f"{spectrogram['image_id']}.jpg").is_file()
