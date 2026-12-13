"""YFCC100M adapter tests: metadata mapping, license decisions and rendition URLs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from thai_spatial.config import ConfigError, load_config
from thai_spatial.data.collectors.license import LicensePolicy
from thai_spatial.data.collectors.yfcc import YfccAdapter, rendition_urls
from thai_spatial.schemas import ImageSource, LicenseDecision

_TRUSTED = ("wikimedia_commons", "flickr", "yfcc")


def _candidate_row(photo_id: str, *, license_slug: str = "by", version: str = "2.0") -> dict[str, object]:
    return {
        "photo_id": photo_id,
        "uid": "user@N01",
        "nickname": "Example Photographer",
        "latitude": 13.7563,
        "longitude": 100.5018,
        "accuracy": "16",
        "license_name": f"{license_slug.upper()} License",
        "license_url": f"https://creativecommons.org/licenses/{license_slug}/{version}/",
        "page_url": f"https://www.flickr.com/photos/example/{photo_id}/",
        "download_url": f"http://farm1.staticflickr.com/1/{photo_id}_abcdef.jpg",
        "title": "Bangkok market",
        "tags": "bangkok,market",
        "date_taken": "2009-01-01 10:00:00.0",
    }


def _write_fixture(tmp_path: Path) -> Path:
    data_root = tmp_path / "data"
    reports = data_root / "reports"
    reports.mkdir(parents=True)
    rows = [
        _candidate_row("101"),
        _candidate_row("102", license_slug="by-sa", version="4.0"),
        _candidate_row("103", license_slug="by-nc-nd", version="2.0"),
    ]
    (reports / "yfcc_thailand.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    config_path = tmp_path / "collect.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "domain": "thai_real",
                "yfcc": {"candidates_path": "reports/yfcc_thailand.jsonl", "label": "yfcc100m"},
                "licenses": {"trusted_license_sources": list(_TRUSTED)},
            }
        ),
        encoding="utf-8",
    )
    return data_root, load_config(config_path)


def test_yfcc_adapter_maps_metadata_and_license_decisions(tmp_path: Path) -> None:
    data_root, config = _write_fixture(tmp_path)
    adapter = YfccAdapter(config, data_root)
    policy = LicensePolicy(trusted_license_sources=_TRUSTED)
    candidates = list(adapter.iter_candidates(config, policy))
    assert [candidate.source_key for candidate in candidates] == ["101", "102", "103"]
    by_candidate = {candidate.source_key: candidate for candidate in candidates}
    first = by_candidate["101"]
    assert first.source is ImageSource.YFCC
    assert first.license.id == "cc-by-2.0"
    assert first.license.decision is LicenseDecision.ALLOW
    assert first.geo is not None and first.geo.country_code == "TH"
    assert first.thai_relevance is not None and first.thai_relevance.label == "thai"
    assert first.file_url.endswith("_abcdef_b.jpg")
    assert first.fallback_file_urls == ["http://farm1.staticflickr.com/1/101_abcdef.jpg"]
    assert first.attribution.author == "Example Photographer"
    assert by_candidate["102"].license.decision is LicenseDecision.OPT_IN
    assert by_candidate["103"].license.decision is LicenseDecision.DENY


def test_yfcc_adapter_admits_share_alike_with_opt_in(tmp_path: Path) -> None:
    data_root, config = _write_fixture(tmp_path)
    adapter = YfccAdapter(config, data_root)
    policy = LicensePolicy(trusted_license_sources=_TRUSTED, accept_opt_in=True)
    candidates = list(adapter.iter_candidates(config, policy))
    by_candidate = {candidate.source_key: candidate for candidate in candidates}
    assert by_candidate["102"].license.decision is LicenseDecision.ALLOW


def test_yfcc_adapter_requires_the_candidates_file(tmp_path: Path) -> None:
    (tmp_path / "collect.yaml").write_text(
        yaml.safe_dump({"domain": "thai_real", "yfcc": {"candidates_path": "missing.jsonl"}}),
        encoding="utf-8",
    )
    config = load_config(tmp_path / "collect.yaml")
    with pytest.raises(ConfigError, match="candidates file not found"):
        YfccAdapter(config, tmp_path / "data")


def test_rendition_urls_prefers_the_b_rendition() -> None:
    assert rendition_urls("http://farm1.staticflickr.com/1/29060_e90c2a0c1c.jpg") == [
        "http://farm1.staticflickr.com/1/29060_e90c2a0c1c_b.jpg",
        "http://farm1.staticflickr.com/1/29060_e90c2a0c1c.jpg",
    ]
