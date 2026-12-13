"""Offline tests for the YFCC100M Thai acquisition.

The metadata file, the image bytes and the network are fixtures: a fake transport
maps recorded YFCC URLs to Pillow-generated JPEG bytes (or raises `DownloadError`),
so license filtering, attribution/provenance, validation, dedupe, resume, retry and
the stats/manifest ledgers are pinned without a single network call.
"""

from __future__ import annotations

import functools
import hashlib
import io
import json
import random
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from tests.support import make_content, make_image_record
from thai_spatial.data.collectors import yfcc100m
from thai_spatial.data.collectors.download import DownloadConfig, DownloadError
from thai_spatial.data.collectors.license import build_license_info
from thai_spatial.data.filtering.validation import ImageValidationConfig
from thai_spatial.schemas import (
    ImageRecord,
    ImageSource,
    LicenseDecision,
    VerificationMethod,
    read_jsonl,
)

LICENSE_NAMES = {
    "by/2.0": "Attribution License",
    "by-sa/2.0": "Attribution-ShareAlike License",
    "by-nc/2.0": "Attribution-NonCommercial License",
    "by-nd/2.0": "Attribution-NoDerivs License",
    "by-nc-sa/2.0": "Attribution-NonCommercial-ShareAlike License",
    "by-nc-nd/2.0": "Attribution-NonCommercial-NoDerivs License",
}
PAGE_URL = "http://www.flickr.com/photos/12345@N00/{photo_id}/"


# -- fixtures -------------------------------------------------------------
def _download_url(photo_id: str, secret: str = "deadbeef") -> str:
    return f"http://farm1.staticflickr.com/1/{photo_id}_{secret}.jpg"


def _medium_url(url: str) -> str:
    suffix = Path(url).suffix
    return f"{url[: -len(suffix)]}_b{suffix}"


def _row(
    photo_id: str,
    license_slug: str = "by/2.0",
    *,
    download_url: str | None = None,
    page_url: str | None = None,
    license_url: str | None = None,
    title: str = "Bangkok temple",
    tags: str = "bangkok,thailand,temple",
    latitude: float = 13.75,
    longitude: float = 100.5,
    nickname: str = "Alice Photographer",
    uid: str = "12345@N00",
    accuracy: str = "16",
) -> dict[str, Any]:
    return {
        "photo_id": photo_id,
        "uid": uid,
        "nickname": nickname,
        "latitude": latitude,
        "longitude": longitude,
        "accuracy": accuracy,
        "license_name": LICENSE_NAMES.get(license_slug, "Attribution License"),
        "license_url": license_url or f"http://creativecommons.org/licenses/{license_slug}/",
        "page_url": page_url or PAGE_URL.format(photo_id=photo_id),
        "download_url": download_url or _download_url(photo_id),
        "title": title,
        "tags": tags,
        "date_taken": "2007-12-31 18:00:00.0",
    }


def _write_metadata(tmp_path: Path, rows: list[Mapping[str, Any]], *, malformed_lines: int = 0) -> Path:
    path = tmp_path / "yfcc_thailand.jsonl"
    lines = [json.dumps(row, ensure_ascii=False) for row in rows]
    lines.extend("this is not json" for _ in range(malformed_lines))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@functools.cache
def _jpeg(seed: int = 1, width: int = 800, height: int = 600) -> bytes:
    pixels = random.Random(seed).randbytes(width * height * 3)
    image = Image.frombytes("RGB", (width, height), pixels)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=80)
    return buffer.getvalue()


@functools.cache
def _bmp(seed: int = 1, width: int = 800, height: int = 600) -> bytes:
    pixels = random.Random(seed).randbytes(width * height * 3)
    buffer = io.BytesIO()
    Image.frombytes("RGB", (width, height), pixels).save(buffer, format="BMP")
    return buffer.getvalue()


class FakeTransport:
    """Recorded-URL transport: bytes, a queue of outcomes, or a raised DownloadError."""

    def __init__(self, responses: Mapping[str, Any]) -> None:
        self.responses = dict(responses)
        self.calls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        if url not in self.responses:
            raise DownloadError("http_404", f"no fixture response for {url}")
        value = self.responses[url]
        if isinstance(value, list):
            value = value.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value


class FlakyTransport:
    """Succeed only after a fixed number of retryable failures."""

    def __init__(self, data: bytes, failures: int) -> None:
        self.data = data
        self.failures = failures
        self.calls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        if len(self.calls) <= self.failures:
            raise DownloadError("timeout", "fake timeout")
        return self.data


class ForbiddenTransport:
    """Fail the test if any download is attempted (proves resume skipped everything)."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.calls.append(url)
        raise AssertionError(f"unexpected download attempt: {url}")


def _settings(tmp_path: Path, rows: list[Mapping[str, Any]], **overrides: Any) -> yfcc100m.YfccSettings:
    metadata = _write_metadata(tmp_path, rows)
    values: dict[str, Any] = {
        "metadata_path": metadata,
        "output_root": tmp_path / "data_acq" / "yfcc",
        "existing_images_path": None,
        "concurrency": 2,
        "batch_size": 2,
        "validation": ImageValidationConfig(),
        "retry_passes": 1,
        "retry_delay_seconds": 0.0,
        "log_interval_seconds": 3600.0,
        "limit": None,
    }
    values.update(overrides)
    return yfcc100m.YfccSettings(**values)


def _run(settings: yfcc100m.YfccSettings, transport: Any) -> dict[str, Any]:
    return yfcc100m.run_acquisition(settings, transport=transport, sleep=lambda seconds: None)


def _records(root: Path) -> list[ImageRecord]:
    path = root / "images.jsonl"
    return list(read_jsonl(path, ImageRecord)) if path.is_file() else []


def _rejections(root: Path) -> list[dict[str, Any]]:
    path = root / "rejects.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _state(root: Path) -> dict[str, Any]:
    return json.loads((root / "state.json").read_text(encoding="utf-8"))


def _stats(root: Path) -> dict[str, Any]:
    return json.loads((root / "stats.json").read_text(encoding="utf-8"))


# -- URL and license rules ------------------------------------------------
def test_rendition_urls_prefers_medium_and_keeps_the_original() -> None:
    original = "http://farm1.staticflickr.com/1/301644_3590ba3adb.jpg"
    assert yfcc100m.rendition_urls(original) == [
        "http://farm1.staticflickr.com/1/301644_3590ba3adb_b.jpg",
        original,
    ]
    assert yfcc100m.rendition_urls("http://example.org/photo.PNG") == [
        "http://example.org/photo_b.PNG",
        "http://example.org/photo.PNG",
    ]
    assert yfcc100m.rendition_urls("http://example.org/photo.gif") == ["http://example.org/photo.gif"]
    assert yfcc100m.rendition_urls("http://example.org/already_b.jpg") == ["http://example.org/already_b.jpg"]
    assert yfcc100m.rendition_urls("") == []
    assert yfcc100m.rendition_urls("http://example.org/photo.jpg?token=1") == [
        "http://example.org/photo_b.jpg?token=1",
        "http://example.org/photo.jpg?token=1",
    ]


@pytest.mark.parametrize(
    ("raw", "expected_id", "expected_decision"),
    [
        ("http://creativecommons.org/licenses/by/2.0/", "cc-by-2.0", LicenseDecision.ALLOW),
        ("http://creativecommons.org/licenses/by-sa/2.0/", "cc-by-sa-2.0", LicenseDecision.ALLOW),
        ("https://creativecommons.org/publicdomain/zero/1.0/", "cc0-1.0", LicenseDecision.ALLOW),
        ("https://creativecommons.org/publicdomain/mark/1.0/", "public-domain", LicenseDecision.ALLOW),
        ("http://creativecommons.org/licenses/by-nc/2.0/", "cc-by-nc-2.0", LicenseDecision.DENY),
        ("http://creativecommons.org/licenses/by-nd/2.0/", "cc-by-nd-2.0", LicenseDecision.DENY),
        ("http://creativecommons.org/licenses/by-nc-sa/2.0/", "cc-by-nc-sa-2.0", LicenseDecision.DENY),
        ("http://creativecommons.org/licenses/by-nc-nd/2.0/", "cc-by-nc-nd-2.0", LicenseDecision.DENY),
        ("", "unknown", LicenseDecision.DENY),
    ],
)
def test_allowlist_decisions(raw: str, expected_id: str, expected_decision: LicenseDecision) -> None:
    policy = yfcc100m.build_default_policy()
    info = build_license_info(
        raw,
        policy=policy,
        source=ImageSource.YFCC,
        verification_method=VerificationMethod.SOURCE_API,
    )
    assert info.id == expected_id
    assert info.decision is expected_decision
    assert policy.admits(info.decision) is (expected_decision is LicenseDecision.ALLOW)


def test_share_alike_is_only_allowed_through_the_opt_in() -> None:
    strict = yfcc100m.build_default_policy(accept_share_alike=False)
    info = build_license_info(
        "http://creativecommons.org/licenses/by-sa/2.0/",
        policy=strict,
        source=ImageSource.YFCC,
        verification_method=VerificationMethod.SOURCE_API,
    )
    assert info.decision is LicenseDecision.OPT_IN
    assert not strict.admits(info.decision)


# -- metadata scan and candidate construction -----------------------------
def test_scan_metadata_counts_licenses_and_bad_rows(tmp_path: Path) -> None:
    metadata = _write_metadata(
        tmp_path,
        [
            _row("1", "by/2.0"),
            _row("2", "by-sa/2.0"),
            _row("3", "by-nc/2.0"),
            _row("4", "by-nd/2.0"),
            _row("5", "by-nc-sa/2.0"),
            _row("6", license_url="http://example.org/unknown-license"),
            _row("7", latitude=0.0, longitude=0.0),
            _row("1", "by/2.0"),
        ],
        malformed_lines=1,
    )
    scan = yfcc100m.scan_metadata(metadata, yfcc100m.build_default_policy())
    assert scan.rows == 9
    assert scan.malformed_rows == 1
    assert scan.outside_thailand_rows == 1
    assert scan.duplicate_photo_ids == 1
    assert scan.allowed_rows == 2
    assert scan.allowed_by_license == {"cc-by-2.0": 1, "cc-by-sa-2.0": 1}
    assert scan.excluded_unknown_license == 1
    assert sum(scan.excluded_by_license_name.values()) == 3


def test_candidates_preserve_metadata_attribution_and_thai_evidence(tmp_path: Path) -> None:
    metadata = _write_metadata(
        tmp_path,
        [
            _row("1", "by/2.0"),
            _row("2", "by-sa/2.0", title="วัดพระแก้ว", tags="กรุงเทพ,thailand", nickname="Somchai"),
            _row("3", "by-nc/2.0"),
        ],
    )
    candidates = list(yfcc100m.iter_candidates(metadata, yfcc100m.build_default_policy()))
    assert [candidate.source_key for candidate in candidates] == ["1", "2"]
    first = candidates[0]
    assert first.file_url == _medium_url(_download_url("1"))
    assert first.fallback_file_urls == [_download_url("1")]
    assert first.source is ImageSource.YFCC
    assert first.license.id == "cc-by-2.0"
    assert first.attribution.author == "Alice Photographer"
    assert first.attribution.source_page_url == PAGE_URL.format(photo_id="1")
    assert first.source_query == "yfcc100m"
    assert first.source_metadata["source_label"] == "yfcc100m"
    assert first.source_metadata["dataset"] == "yfcc100m"
    assert first.source_metadata["photo_id"] == "1"
    assert first.geo is not None and first.geo.latitude == pytest.approx(13.75)
    assert first.thai_relevance is not None
    assert first.thai_relevance.label == "thai"
    assert first.thai_relevance.cultural_relevance is True
    assert any("inside Thailand bounds" in line for line in first.thai_relevance.evidence)
    assert any("Bangkok".lower() in line.lower() for line in first.thai_relevance.evidence)
    second = candidates[1]
    assert second.thai_relevance is not None
    assert any("Thai script" in line for line in second.thai_relevance.evidence)
    assert second.thai_relevance.cultural_relevance is True


# -- end-to-end acquisition ----------------------------------------------
def test_accepted_records_preserve_attribution_provenance_and_ledgers(tmp_path: Path) -> None:
    rows = [
        _row("301644", "by/2.0"),
        _row("301648", "by-sa/2.0", title="วัดพระแก้ว", tags="กรุงเทพ,thailand", nickname="Somchai"),
    ]
    settings = _settings(tmp_path, rows)
    transport = FakeTransport(
        {
            _medium_url(_download_url("301644")): _jpeg(seed=1),
            _medium_url(_download_url("301648")): _jpeg(seed=2),
        }
    )
    summary = _run(settings, transport)
    root = settings.output_root

    assert summary["counts"]["accepted_this_run"] == 2
    assert summary["counts"]["rejected_this_run"] == 0
    assert summary["remaining_candidates"] == 0
    assert summary["status"] == "completed"
    assert summary["acceptance"]["by_license"] == {"cc-by-2.0": 1, "cc-by-sa-2.0": 1}
    assert summary["acceptance"]["with_thai_script"] == 1
    assert summary["acceptance"]["with_thai_cues"] >= 1
    assert len(transport.calls) == 2

    records = {record.source_key: record for record in _records(root)}
    assert set(records) == {"301644", "301648"}
    for photo_id, seed in (("301644", 1), ("301648", 2)):
        record = records[photo_id]
        expected_sha = hashlib.sha256(_jpeg(seed=seed)).hexdigest()
        assert record.image_id == f"img_{expected_sha[:16]}"
        assert record.content.sha256 == expected_sha
        assert record.content.storage_path.startswith("images/")
        assert (root / record.content.storage_path).read_bytes() == _jpeg(seed=seed)
        assert record.source is ImageSource.YFCC
        assert record.source_url == PAGE_URL.format(photo_id=photo_id)
        assert record.file_url == _medium_url(_download_url(photo_id))
        assert record.license.decision is LicenseDecision.ALLOW
        assert record.license.verified is True
        assert record.geo is not None and record.geo.country_code == "TH"
        assert record.thai_relevance is not None and record.thai_relevance.label == "thai"
        assert record.provenance.source_query == "yfcc100m"
        assert record.provenance.pipeline_version == yfcc100m.PIPELINE_VERSION
        assert record.provenance.source_metadata["download_url"] == _medium_url(_download_url(photo_id))
        assert record.provenance.source_metadata["rendition_used"] == "medium"
        assert record.provenance.source_metadata["license_url"].endswith("/2.0/")
    by_record = records["301644"]
    assert by_record.license.id == "cc-by-2.0"
    assert by_record.attribution.author == "Alice Photographer"
    assert "Alice Photographer" in by_record.attribution.attribution_text
    assert by_record.source_url in by_record.attribution.attribution_text
    assert by_record.attribution.license_url.endswith("/by/2.0/")
    thai_record = records["301648"]
    assert thai_record.attribution.author == "Somchai"
    assert thai_record.provenance.source_metadata["thai_script"] == "true"
    assert thai_record.caption == "วัดพระแก้ว"

    stats = _stats(root)
    assert stats["source"] == "yfcc100m"
    assert stats["status"] == "completed"
    assert stats["metadata"]["allowed_rows"] == 2
    assert stats["acceptance"]["unique_accepted"] == 2
    assert stats["acceptance"]["bytes_total"] == len(_jpeg(seed=1)) + len(_jpeg(seed=2))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source"] == "yfcc100m"
    assert manifest["pipeline_version"] == yfcc100m.PIPELINE_VERSION
    assert manifest["counts"]["accepted"] == 2
    assert manifest["counts"]["metadata_rows"] == 2
    assert manifest["bytes_accepted"] == stats["acceptance"]["bytes_total"]
    assert _state(root)["status"] == "completed"
    assert _rejections(root) == []


def test_license_excluded_rows_are_never_fetched(tmp_path: Path) -> None:
    rows = [
        _row("1", "by-nc/2.0"),
        _row("2", "by-nd/2.0"),
        _row("3", license_url="http://example.org/unknown-license"),
    ]
    settings = _settings(tmp_path, rows)
    transport = ForbiddenTransport()
    summary = _run(settings, transport)
    assert summary["counts"]["accepted_this_run"] == 0
    assert summary["counts"]["rejected_this_run"] == 0
    assert summary["metadata"]["allowed_rows"] == 0
    assert summary["metadata"]["excluded_unknown_license"] == 1
    assert sum(summary["metadata"]["excluded_by_license_name"].values()) == 2
    assert transport.calls == []
    assert _rejections(settings.output_root) == []


def test_validation_rejects_corrupt_tiny_and_wrong_format_bytes(tmp_path: Path) -> None:
    rows = [_row("1"), _row("2"), _row("3"), _row("4"), _row("5")]
    settings = _settings(tmp_path, rows)
    transport = FakeTransport(
        {
            _medium_url(_download_url("1")): b"<html>" + b"x" * 30_000,
            _medium_url(_download_url("2")): _jpeg(seed=2, width=320, height=240),
            _medium_url(_download_url("3")): _bmp(seed=3),
            _medium_url(_download_url("4")): b"\xff\xd8\xff\xd9",
            _medium_url(_download_url("5")): _jpeg(seed=5),
        }
    )
    summary = _run(settings, transport)
    assert summary["counts"]["accepted_this_run"] == 1
    codes = {row["code"] for row in _rejections(settings.output_root)}
    assert {
        "corrupt_image",
        "resolution_below_minimum",
        "unsupported_format",
        "file_too_small",
    } <= codes
    assert summary["rejection_counts"]["corrupt_image"] == 1
    assert summary["rejection_counts"]["resolution_below_minimum"] == 1
    assert summary["rejection_counts"]["unsupported_format"] == 1
    assert summary["rejection_counts"]["file_too_small"] == 1
    assert len(_records(settings.output_root)) == 1


def test_within_run_dedupe_by_photo_id_and_sha256(tmp_path: Path) -> None:
    rows = [_row("100"), _row("200"), _row("100")]
    settings = _settings(tmp_path, rows)
    same_image = _jpeg(seed=7)
    transport = FakeTransport(
        {
            _medium_url(_download_url("100")): same_image,
            _medium_url(_download_url("200")): same_image,
        }
    )
    summary = _run(settings, transport)
    assert summary["counts"]["accepted_this_run"] == 1
    assert summary["counts"]["rejected_this_run"] == 1
    assert summary["metadata"]["duplicate_photo_ids"] == 1
    assert summary["remaining_candidates"] == 0
    rejections = _rejections(settings.output_root)
    assert len(rejections) == 1
    assert rejections[0]["code"] == "duplicate_exact"
    assert rejections[0]["candidate_id"] == "yfcc:200"
    assert len(_records(settings.output_root)) == 1


def test_dedupe_against_existing_collection(tmp_path: Path) -> None:
    rows = [_row("111"), _row("222"), _row("333"), _row("444")]
    existing = [
        _existing_record(source_key="111", source_url=PAGE_URL.format(photo_id="111")),
        _existing_record(source_key="other", source_url=PAGE_URL.format(photo_id="222")),
        _existing_record(
            source_key="other-2", source_url="http://example.org/other", sha256=hashlib.sha256(_jpeg(7)).hexdigest()
        ),
    ]
    existing_path = tmp_path / "images.jsonl"
    existing_path.write_text(
        "".join(json.dumps(record.to_dict(), ensure_ascii=False) + "\n" for record in existing),
        encoding="utf-8",
    )
    settings = _settings(tmp_path, rows, existing_images_path=existing_path)
    transport = FakeTransport(
        {
            _medium_url(_download_url("333")): _jpeg(seed=7),
            _medium_url(_download_url("444")): _jpeg(seed=4),
        }
    )
    summary = _run(settings, transport)
    assert summary["counts"]["accepted_this_run"] == 1
    assert summary["counts"]["skipped_existing"] == 2
    # The two pre-fetch dedupe skips and the post-fetch byte duplicate are rejection records.
    assert summary["counts"]["rejected_this_run"] == 3
    assert summary["rejection_counts"] == {"duplicate_existing": 2, "duplicate_exact": 1}
    assert summary["dedupe_index"]["existing_records_loaded"] == 3
    assert {record.source_key for record in _records(settings.output_root)} == {"444"}
    assert len(transport.calls) == 2
    assert all(
        url == _medium_url(_download_url("333")) or url == _medium_url(_download_url("444")) for url in transport.calls
    )
    rejections = _rejections(settings.output_root)
    codes = {row["candidate_id"]: row["code"] for row in rejections}
    assert codes == {"yfcc:111": "duplicate_existing", "yfcc:222": "duplicate_existing", "yfcc:333": "duplicate_exact"}


def test_resume_skips_accepted_and_rejected_rows(tmp_path: Path) -> None:
    rows = [_row("1"), _row("2")]
    settings = _settings(tmp_path, rows)
    first = FakeTransport(
        {
            _medium_url(_download_url("1")): _jpeg(seed=1),
            _medium_url(_download_url("2")): DownloadError("http_404", "gone"),
            _download_url("2"): DownloadError("http_404", "gone"),
        }
    )
    first_summary = _run(settings, first)
    assert first_summary["counts"]["accepted_this_run"] == 1
    assert first_summary["counts"]["rejected_this_run"] == 1
    assert len(first.calls) == 3

    second = ForbiddenTransport()
    second_summary = _run(settings, second)
    assert second.calls == []
    assert second_summary["counts"]["accepted_this_run"] == 0
    assert second_summary["counts"]["skipped_processed"] == 2
    assert second_summary["counts"]["accepted_total"] == 1
    assert second_summary["counts"]["rejected_total"] == 1
    assert second_summary["remaining_candidates"] == 0
    assert len(_records(settings.output_root)) == 1
    assert len(_rejections(settings.output_root)) == 1
    assert _state(settings.output_root)["status"] == "completed"


def test_transient_download_failure_is_retried_in_a_later_pass(tmp_path: Path) -> None:
    settings = _settings(tmp_path, [_row("1")], retry_passes=1)
    transport = FlakyTransport(_jpeg(seed=1), failures=2)
    summary = _run(settings, transport)
    assert summary["counts"]["accepted_this_run"] == 1
    assert summary["counts"]["rejected_this_run"] == 0
    assert summary["counts"]["retryable_this_run"] == 1
    assert summary["counts"]["retryable_pending"] == 0
    assert len(transport.calls) == 3
    assert _rejections(settings.output_root) == []
    assert len(_records(settings.output_root)) == 1


def test_permanent_download_failure_is_recorded_and_not_retried(tmp_path: Path) -> None:
    settings = _settings(tmp_path, [_row("1")], retry_passes=2)
    transport = FakeTransport(
        {
            _medium_url(_download_url("1")): DownloadError("http_404", "gone"),
            _download_url("1"): DownloadError("http_404", "gone"),
        }
    )
    summary = _run(settings, transport)
    assert summary["counts"]["accepted_this_run"] == 0
    assert summary["counts"]["rejected_this_run"] == 1
    assert summary["counts"]["retryable_this_run"] == 0
    assert len(transport.calls) == 2
    rejections = _rejections(settings.output_root)
    assert rejections[0]["code"] == "download_failed:all_sources_failed[http_404]"
    assert rejections[0]["stage"] == "download"


def test_rendition_falls_back_to_the_original(tmp_path: Path) -> None:
    settings = _settings(tmp_path, [_row("1")])
    transport = FakeTransport(
        {
            _medium_url(_download_url("1")): DownloadError("http_404", "no medium rendition"),
            _download_url("1"): _jpeg(seed=11),
        }
    )
    summary = _run(settings, transport)
    assert summary["counts"]["accepted_this_run"] == 1
    record = _records(settings.output_root)[0]
    assert record.file_url == _download_url("1")
    assert record.provenance.source_metadata["rendition_used"] == "original"


def test_limit_stops_the_run_and_a_resume_continues(tmp_path: Path) -> None:
    rows = [_row("100"), _row("200"), _row("300")]
    limited = _settings(tmp_path, rows, limit=1)
    first_transport = FakeTransport(
        {
            _medium_url(_download_url("100")): _jpeg(seed=1),
            _medium_url(_download_url("200")): _jpeg(seed=2),
            _medium_url(_download_url("300")): _jpeg(seed=3),
        }
    )
    first = _run(limited, first_transport)
    assert first["counts"]["accepted_this_run"] == 1
    assert first["status"] == "limit_reached"
    assert len(_records(limited.output_root)) == 1
    assert _state(limited.output_root)["status"] == "limit_reached"

    full = _settings(tmp_path, rows, limit=None)
    second_transport = FakeTransport(
        {
            _medium_url(_download_url("100")): _jpeg(seed=1),
            _medium_url(_download_url("200")): _jpeg(seed=2),
            _medium_url(_download_url("300")): _jpeg(seed=3),
        }
    )
    second = _run(full, second_transport)
    assert second["counts"]["accepted_this_run"] == 2
    assert second["counts"]["accepted_total"] == 3
    assert second["status"] == "completed"
    assert len(_records(limited.output_root)) == 3
    assert sorted(record.source_key for record in _records(limited.output_root)) == ["100", "200", "300"]


def test_cli_defaults_and_missing_metadata_exit_code(tmp_path: Path) -> None:
    from scripts import collect_yfcc100m as cli

    parser = cli.build_parser()
    args = parser.parse_args([])
    assert args.metadata == cli.DEFAULT_METADATA
    assert args.output_root == cli.DEFAULT_OUTPUT_ROOT
    assert args.existing_images == cli.DEFAULT_EXISTING_IMAGES
    assert args.share_alike is True
    assert args.limit is None

    overridden = parser.parse_args(["--limit", "50", "--concurrency", "3", "--no-share-alike"])
    assert overridden.limit == 50
    assert overridden.concurrency == 3
    assert overridden.share_alike is False

    missing = tmp_path / "missing.jsonl"
    assert cli.main(["--metadata", str(missing), "--no-existing-dedupe", "--output-root", str(tmp_path / "out")]) == 2

    metadata = tmp_path / "metadata.jsonl"
    metadata.write_text("", encoding="utf-8")
    settings = cli._settings(
        parser.parse_args(
            [
                "--metadata",
                str(metadata),
                "--output-root",
                str(tmp_path / "out"),
                "--no-existing-dedupe",
                "--limit",
                "3",
            ]
        )
    )
    assert settings.policy.accept_opt_in is True
    assert settings.concurrency == 12
    assert settings.limit == 3
    assert isinstance(settings.download, DownloadConfig)


def _existing_record(*, source_key: str, source_url: str, sha256: str = "a" * 64) -> ImageRecord:
    record = make_image_record()
    return replace(
        record,
        source=ImageSource.YFCC,
        source_key=source_key,
        source_url=source_url,
        content=replace(make_content(), sha256=sha256, bytes=1234),
    )
