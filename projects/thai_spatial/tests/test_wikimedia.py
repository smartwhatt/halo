"""Wikimedia Commons adapter tests.

All API traffic is a recorded fixture behind the injectable client, so these tests
pin discovery pagination, batch sizes, extmetadata parsing, license mapping,
thumbnail fallback, Thai evidence and the end-to-end pipeline path without a
network call.
"""

from __future__ import annotations

import io
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar

import pytest
import yaml
from PIL import Image

from thai_spatial.config import ConfigError, load_config
from thai_spatial.data.collectors import wikimedia
from thai_spatial.data.collectors.download import DownloadConfig
from thai_spatial.data.collectors.license import LicensePolicy
from thai_spatial.data.collectors.pipeline import (
    REJECT_LICENSE_DENIED,
    CollectionConfig,
    ImageCollectionPipeline,
)
from thai_spatial.data.collectors.wikimedia import (
    BITMAP_MIMES,
    MAX_INFO_TITLE_CHARS,
    MAX_INFO_TITLES,
    SEARCH_OFFSET_LIMIT,
    THAILAND_BOUNDS,
    WikimediaAdapter,
    WikimediaApiError,
    WikimediaClient,
    WikimediaMetadataError,
    build_thai_context,
    clean_html,
    in_thailand,
    parse_coordinate,
    parse_wikimedia_settings,
)
from thai_spatial.data.filtering.dedup import DedupConfig
from thai_spatial.data.filtering.validation import ImageValidationConfig
from thai_spatial.schemas import Domain, ImageRecord, ImageSource, LicenseDecision, read_jsonl

API_URL = "https://commons.example.org/w/api.php"
USER_AGENT = "thai-spatial-test/0.1 (Halo Competition tests; contact: test@example.org)"
SEARCH = 'deepcat:"Markets in Thailand" filetype:bitmap'
ORIGINAL_URL = "https://upload.example.org/wikipedia/commons/a/af/Original.jpg"
THUMB_URL = "https://thumb.example.org/wikipedia/commons/thumb/a/af/Original.jpg/1280px-Original.jpg"
PAGE_URL = "https://commons.example.org/wiki/File:Original.jpg"


# -- config and fixture plumbing ------------------------------------------
def _config(tmp_path, section: Mapping[str, Any]):
    path = tmp_path / "collect.yaml"
    path.write_text(yaml.safe_dump({"wikimedia": dict(section)}), encoding="utf-8")
    return load_config(path)


def _base_section(**overrides: Any) -> dict[str, Any]:
    section: dict[str, Any] = {
        "api_url": API_URL,
        "user_agent": USER_AGENT,
        "min_api_interval_seconds": 0.0,
        "queries": [{"domain": "thai_real", "search": SEARCH, "max_results": 2}],
    }
    for key, value in overrides.items():
        if value is None:
            section.pop(key, None)
        else:
            section[key] = value
    return section


def _entry(value: str) -> dict[str, str]:
    return {"value": value, "source": "commons-metadata", "hidden": ""}


def _extmetadata(**overrides: str | None) -> dict[str, Any]:
    values: dict[str, Any] = {
        "License": "cc-by-4.0",
        "LicenseShortName": "CC BY 4.0",
        "Artist": '<a href="https://commons.example.org/wiki/User:Alice">Alice &amp; Bob</a>',
        "Credit": '<span class="int-own-work" lang="en">Own work</span>',
        "ImageDescription": '<a href="https://example.org">Khaosan Road</a>. A &amp; B market',
        "ObjectName": "Market 01",
        "Categories": "Markets in Thailand|Bangkok",
        "DateTimeOriginal": "2016-02-27 05:37",
    }
    values.update(overrides)
    return {key: _entry(str(value)) for key, value in values.items() if value is not None}


def _image_info(
    *,
    url: str = ORIGINAL_URL,
    thumburl: str | None = THUMB_URL,
    width: int = 4000,
    height: int = 3000,
    thumbwidth: int | None = 1280,
    thumbheight: int | None = 960,
    size: int = 500_000,
    mime: str = "image/jpeg",
    extmetadata: Mapping[str, Any] | None = None,
    metadata: list[dict[str, Any]] | None = None,
    descriptionurl: str | None = PAGE_URL,
) -> dict[str, Any]:
    info: dict[str, Any] = {
        "url": url,
        "width": width,
        "height": height,
        "size": size,
        "mime": mime,
        "sha1": "abc123",
        "extmetadata": dict(_extmetadata()) if extmetadata is None else dict(extmetadata),
    }
    if descriptionurl is not None:
        info["descriptionurl"] = descriptionurl
    if thumburl is not None:
        info["thumburl"] = thumburl
    if thumbwidth is not None:
        info["thumbwidth"] = thumbwidth
    if thumbheight is not None:
        info["thumbheight"] = thumbheight
    if metadata is not None:
        info["metadata"] = metadata
    return info


def _search_response(titles: list[str], *, continuation: Mapping[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "batchcomplete": "",
        "query": {"search": [{"title": title} for title in titles], "searchinfo": {"totalhits": len(titles)}},
    }
    if continuation is not None:
        payload["continue"] = dict(continuation)
    return payload


def _category_response(
    members: list[dict[str, Any]], *, continuation: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    payload: dict[str, Any] = {"batchcomplete": "", "query": {"categorymembers": members}}
    if continuation is not None:
        payload["continue"] = dict(continuation)
    return payload


def _file(title: str) -> dict[str, Any]:
    return {"title": title, "ns": 6}


def _subcategory(title: str) -> dict[str, Any]:
    return {"title": title, "ns": 14}


class WikimediaFixture:
    """Scripted responses for one adapter run; records nothing itself."""

    def __init__(self) -> None:
        self.search_pages: list[dict[str, Any]] = []
        self.category_pages: dict[str, list[dict[str, Any]]] = {}
        self.geo_results: list[dict[str, Any]] = []
        self.geo_errors: dict[str, tuple[str, str]] = {}
        self.info_by_title: dict[str, dict[str, Any]] = {}
        self.missing_titles: set[str] = set()

    def __call__(self, request: Mapping[str, Any]) -> dict[str, Any]:
        if request.get("list") == "search":
            return self.search_pages.pop(0) if self.search_pages else {"query": {"search": []}}
        if request.get("list") == "categorymembers":
            pages = self.category_pages.get(str(request.get("cmtitle")), [])
            return pages.pop(0) if pages else {"query": {"categorymembers": []}}
        if request.get("list") == "geosearch":
            bbox = str(request.get("gsbbox", ""))
            if bbox in self.geo_errors:
                code, info = self.geo_errors[bbox]
                return {"error": {"code": code, "info": info}}
            return {"batchcomplete": "", "query": {"geosearch": list(self.geo_results)}}
        if request.get("prop") == "imageinfo":
            pages: dict[str, Any] = {}
            for index, title in enumerate(str(request.get("titles", "")).split("|")):
                page: dict[str, Any] = {"title": title, "pageid": 9000 + index}
                if title in self.missing_titles:
                    page["missing"] = ""
                elif title in self.info_by_title:
                    page["imageinfo"] = [self.info_by_title[title]]
                pages[str(9000 + index)] = page
            return {"batchcomplete": "", "query": {"pages": pages}}
        raise AssertionError(f"unexpected Wikimedia request: {request}")


class FakeWikimediaClient:
    """Injectable stand-in for `WikimediaClient`; records every request."""

    def __init__(self, fixture: WikimediaFixture) -> None:
        self.fixture = fixture
        self.calls: list[dict[str, Any]] = []

    def get_json(self, params: Mapping[str, Any]) -> dict[str, Any]:
        request = dict(params)
        self.calls.append(request)
        response = self.fixture(request)
        api_error = response.get("error") if isinstance(response, Mapping) else None
        if isinstance(api_error, Mapping):
            raise WikimediaApiError(str(api_error.get("code", "api_error")), str(api_error.get("info", "")))
        return response


def _build_adapter(
    tmp_path, fixture: WikimediaFixture, **overrides: Any
) -> tuple[WikimediaAdapter, Any, FakeWikimediaClient]:
    config = _config(tmp_path, _base_section(**overrides))
    client = FakeWikimediaClient(fixture)
    return WikimediaAdapter(config, client=client), config, client


def _info_calls(client: FakeWikimediaClient) -> list[dict[str, Any]]:
    return [call for call in client.calls if call.get("prop") == "imageinfo"]


# -- parsing helpers ------------------------------------------------------
def test_clean_html_strips_tags_unescapes_and_keeps_thai() -> None:
    assert clean_html('<a href="x">A &amp; B</a>.') == "A & B."
    assert clean_html("<bdi><span title='t'>Diego Delso</span></bdi>") == "Diego Delso"
    assert clean_html("<span>ตลาดนัด</span>") == "ตลาดนัด"
    assert clean_html(None) is None
    assert clean_html("   ") is None


def test_parse_coordinate_accepts_decimal_dms_and_rejects_garbage() -> None:
    assert parse_coordinate("13.758988") == pytest.approx(13.758988)
    assert parse_coordinate("13° 45' 32\" N") == pytest.approx(13.7589, abs=1e-3)
    assert parse_coordinate("100°30′W") == pytest.approx(-100.5)
    assert parse_coordinate("not a coordinate") is None
    assert parse_coordinate(None) is None


def test_in_thailand_uses_the_bounding_box() -> None:
    south, west, north, east = THAILAND_BOUNDS
    assert in_thailand((south + north) / 2, (west + east) / 2)
    assert in_thailand(13.7563, 100.5018)
    assert not in_thailand(52.52, 13.405)
    assert not in_thailand(south - 0.1, (west + east) / 2)


def test_build_thai_context_labels_gps_script_and_context() -> None:
    geo, relevance = build_thai_context(latitude=13.7563, longitude=100.5018)
    assert geo is not None and geo.country_code == "TH"
    assert relevance.label == "thai"
    assert relevance.cultural_relevance is False
    assert any("inside the Thailand bounding box" in evidence for evidence in relevance.evidence)

    geo, relevance = build_thai_context(
        categories=("Markets in Thailand",),
        text_fields=(("description", "ตลาดนัด"),),
    )
    assert geo is None
    assert relevance.label == "thai"
    assert relevance.cultural_relevance is True
    assert any("category names Thailand" in evidence for evidence in relevance.evidence)
    assert any("Thai script in description" in evidence for evidence in relevance.evidence)

    _, relevance = build_thai_context(text_fields=(("description", "ตลาดนัด"),), latitude=52.52, longitude=13.405)
    assert relevance.label == "thai_context"

    _, relevance = build_thai_context(latitude=52.52, longitude=13.405)
    assert relevance.label == "not_thai"
    assert any("outside the Thailand bounding box" in evidence for evidence in relevance.evidence)


# -- settings -------------------------------------------------------------
def test_settings_defaults_and_unknown_keys() -> None:
    settings = parse_wikimedia_settings({"api_url": API_URL, "user_agent": USER_AGENT})
    assert settings.thumb_width == 1280
    assert settings.min_api_interval_seconds == pytest.approx(1.1)
    assert settings.request_timeout == pytest.approx(30.0)
    assert settings.verify_ssl is True
    assert settings.max_files_per_query == 200
    assert settings.queries == () and settings.category_roots == ()
    with pytest.raises(ConfigError, match="unknown wikimedia config key"):
        parse_wikimedia_settings({"api_url": API_URL, "user_agent": USER_AGENT, "extra": 1})
    with pytest.raises(ConfigError, match="api_url"):
        parse_wikimedia_settings({"user_agent": USER_AGENT})
    with pytest.raises(ConfigError, match="max_depth"):
        parse_wikimedia_settings(
            {
                "api_url": API_URL,
                "user_agent": USER_AGENT,
                "category_roots": [{"domain": "thai_real", "category": "X", "max_depth": 4}],
            }
        )
    with pytest.raises(ConfigError, match="domain"):
        parse_wikimedia_settings(
            {
                "api_url": API_URL,
                "user_agent": USER_AGENT,
                "queries": [{"domain": "not-a-domain", "search": "x"}],
            }
        )


def test_adapter_requires_its_section(tmp_path) -> None:
    path = tmp_path / "collect.yaml"
    path.write_text("other: {}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="wikimedia"):
        WikimediaAdapter(load_config(path))


# -- metadata -> candidate ------------------------------------------------
def test_search_result_to_candidate_parses_license_attribution_and_thumbnail(tmp_path) -> None:
    title = "File:Bangkok market.jpg"
    fixture = WikimediaFixture()
    fixture.search_pages.append(_search_response([title]))
    fixture.info_by_title[title] = _image_info(
        extmetadata=_extmetadata(GPSLatitude="13.758988", GPSLongitude="100.497018")
    )
    adapter, config, client = _build_adapter(tmp_path, fixture)

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.candidate_id == f"wikimedia_commons:{title}"
    assert candidate.domain is Domain.THAI_REAL
    assert candidate.source is ImageSource.WIKIMEDIA_COMMONS
    assert candidate.source_key == title
    assert candidate.source_url == PAGE_URL
    assert candidate.file_url == THUMB_URL
    assert candidate.mime == "image/jpeg"
    assert (candidate.width, candidate.height) == (1280, 960)
    assert candidate.bytes is None
    assert candidate.caption == "Market 01"
    assert candidate.description == "Khaosan Road. A & B market"
    assert candidate.attribution.author == "Alice & Bob"
    assert candidate.attribution.credit == "Own work"
    assert candidate.attribution.source_page_url == PAGE_URL
    assert candidate.license.id == "cc-by-4.0"
    assert candidate.license.raw == "CC BY 4.0"
    assert candidate.license.decision is LicenseDecision.ALLOW
    candidate.license.validate()
    assert candidate.source_metadata["modification"] == "scaled to 1280px wide"
    assert candidate.source_metadata["original_width"] == "4000"
    assert candidate.thai_relevance is not None
    assert candidate.thai_relevance.label == "thai"
    assert candidate.thai_relevance.cultural_relevance is True
    assert candidate.geo is not None and candidate.geo.country_code == "TH"

    search_call, info_call = client.calls
    assert search_call["list"] == "search"
    assert search_call["srnamespace"] == 6
    assert search_call["srsearch"] == SEARCH
    assert search_call["srlimit"] == 2
    assert info_call["action"] == "query"
    assert info_call["prop"] == "imageinfo"
    assert info_call["iiurlwidth"] == 1280
    assert "extmetadata" in str(info_call["iiprop"])
    assert info_call["titles"] == title


@pytest.mark.parametrize(
    "thumburl",
    [
        ORIGINAL_URL,
        f"{ORIGINAL_URL}?utm_source=commons.example.org&utm_content=thumbnail_unscaled",
    ],
)
def test_unscaled_thumbnail_of_a_too_narrow_original_is_skipped(tmp_path, thumburl: str) -> None:
    """A sub-640 px original cannot pass validation, so the adapter skips it
    instead of downloading the original URL (which Commons answers with 429)."""
    title = "File:Narrow market.jpg"
    fixture = WikimediaFixture()
    fixture.search_pages.append(_search_response([title]))
    fixture.info_by_title[title] = _image_info(
        url=f"{ORIGINAL_URL}?utm_source=commons.example.org&utm_content=original",
        thumburl=thumburl,
        width=432,
        height=644,
        thumbwidth=1280,
        thumbheight=1908,
    )
    adapter, config, _ = _build_adapter(tmp_path, fixture)

    assert list(adapter.iter_candidates(config, LicensePolicy())) == []


@pytest.mark.parametrize(
    "thumburl",
    [
        ORIGINAL_URL,
        f"{ORIGINAL_URL}?utm_source=commons.example.org&utm_content=thumbnail_unscaled",
    ],
)
def test_unscaled_thumbnail_requests_a_640px_rendition(tmp_path, thumburl: str) -> None:
    """A narrow-but-storable original gets an explicit 640 px scaled rendition."""
    title = "File:Narrow market.jpg"
    fixture = WikimediaFixture()
    fixture.search_pages.append(_search_response([title]))
    fixture.info_by_title[title] = _image_info(
        url=f"{ORIGINAL_URL}?utm_source=commons.example.org&utm_content=original",
        thumburl=thumburl,
        width=1000,
        height=800,
        thumbwidth=1280,
        thumbheight=1024,
    )
    adapter, config, _ = _build_adapter(tmp_path, fixture)

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.file_url == (
        "https://upload.example.org/wikipedia/commons/thumb/a/af/Original.jpg/1280px-Original.jpg"
    )
    assert (candidate.width, candidate.height) == (1280, 1024)
    assert candidate.source_metadata["modification"] == "scaled to 1280px wide"


@pytest.mark.parametrize(
    ("license_overrides", "accept_opt_in", "expected"),
    [
        ({"License": "cc-by-4.0", "LicenseShortName": "CC BY 4.0"}, False, LicenseDecision.ALLOW),
        ({"License": "cc0", "LicenseShortName": "CC0"}, False, LicenseDecision.ALLOW),
        ({"License": "pd", "LicenseShortName": "Public domain"}, False, LicenseDecision.ALLOW),
        ({"License": "cc-by-sa-4.0", "LicenseShortName": "CC BY-SA 4.0"}, False, LicenseDecision.OPT_IN),
        ({"License": "cc-by-sa-4.0", "LicenseShortName": "CC BY-SA 4.0"}, True, LicenseDecision.ALLOW),
        ({"License": "cc-by-nc-4.0", "LicenseShortName": "CC BY-NC 4.0"}, False, LicenseDecision.DENY),
    ],
)
def test_license_mapping_uses_short_name_or_machine_code(
    tmp_path, license_overrides: dict[str, str], accept_opt_in: bool, expected: LicenseDecision
) -> None:
    title = "File:License case.jpg"
    fixture = WikimediaFixture()
    fixture.search_pages.append(_search_response([title]))
    fixture.info_by_title[title] = _image_info(extmetadata=_extmetadata(**license_overrides))
    adapter, config, _ = _build_adapter(tmp_path, fixture)

    candidates = list(adapter.iter_candidates(config, LicensePolicy(accept_opt_in=accept_opt_in)))

    assert len(candidates) == 1
    assert candidates[0].license.decision is expected
    assert candidates[0].license.raw == license_overrides["LicenseShortName"]


def test_machine_code_is_the_fallback_raw_claim(tmp_path) -> None:
    title = "File:Machine code.jpg"
    fixture = WikimediaFixture()
    fixture.search_pages.append(_search_response([title]))
    fixture.info_by_title[title] = _image_info(extmetadata=_extmetadata(License="cc-by-4.0", LicenseShortName=None))
    adapter, config, _ = _build_adapter(tmp_path, fixture)

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert len(candidates) == 1
    assert candidates[0].license.id == "cc-by-4.0"
    assert candidates[0].license.raw == "cc-by-4.0"


@pytest.mark.parametrize(
    "extmetadata",
    [
        {"License": "gfdl", "LicenseShortName": None},
        {"License": None, "LicenseShortName": "Copyrighted free use"},
        {"License": None, "LicenseShortName": None},
    ],
)
def test_unparseable_license_claim_is_skipped(tmp_path, extmetadata: dict[str, Any]) -> None:
    title = "File:Bad license.jpg"
    fixture = WikimediaFixture()
    fixture.search_pages.append(_search_response([title]))
    fixture.info_by_title[title] = _image_info(extmetadata=_extmetadata(**extmetadata))
    adapter, config, _ = _build_adapter(tmp_path, fixture)

    assert list(adapter.iter_candidates(config, LicensePolicy())) == []


@pytest.mark.parametrize("mime", ["image/svg+xml", "application/pdf", "image/tiff", "video/webm"])
def test_non_supported_mime_is_skipped(tmp_path, mime: str) -> None:
    title = "File:Not a photo"
    fixture = WikimediaFixture()
    fixture.search_pages.append(_search_response([title]))
    fixture.info_by_title[title] = _image_info(mime=mime)
    adapter, config, _ = _build_adapter(tmp_path, fixture)

    assert list(adapter.iter_candidates(config, LicensePolicy())) == []


@pytest.mark.parametrize("mime", sorted(BITMAP_MIMES))
def test_supported_bitmap_mimes_are_yielded(tmp_path, mime: str) -> None:
    title = "File:Supported bitmap"
    fixture = WikimediaFixture()
    fixture.search_pages.append(_search_response([title]))
    fixture.info_by_title[title] = _image_info(mime=mime)
    adapter, config, _ = _build_adapter(tmp_path, fixture)

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert len(candidates) == 1
    assert candidates[0].mime == mime


def test_missing_metadata_fails_loud(tmp_path) -> None:
    title = "File:Malformed.jpg"
    fixture = WikimediaFixture()
    fixture.search_pages.append(_search_response([title]))
    fixture.info_by_title[title] = _image_info(descriptionurl=None)
    adapter, config, _ = _build_adapter(tmp_path, fixture)

    with pytest.raises(WikimediaMetadataError, match="page URL"):
        list(adapter.iter_candidates(config, LicensePolicy()))


def test_missing_pages_are_skipped(tmp_path) -> None:
    title = "File:Deleted.jpg"
    fixture = WikimediaFixture()
    fixture.search_pages.append(_search_response([title]))
    fixture.missing_titles.add(title)
    adapter, config, _ = _build_adapter(tmp_path, fixture)

    assert list(adapter.iter_candidates(config, LicensePolicy())) == []


# -- Thai evidence --------------------------------------------------------
def test_extmetadata_gps_builds_geo_info_and_thai_label(tmp_path) -> None:
    title = "File:Somewhere.jpg"
    fixture = WikimediaFixture()
    fixture.search_pages.append(_search_response([title]))
    fixture.info_by_title[title] = _image_info(
        extmetadata=_extmetadata(
            Categories="Markets|Streets",
            LicenseShortName="CC BY 4.0",
            GPSLatitude="13.758988",
            GPSLongitude="100.497018",
        )
    )
    adapter, config, _ = _build_adapter(
        tmp_path, fixture, queries=[{"domain": "thai_real", "search": "market filetype:bitmap", "max_results": 1}]
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.geo is not None
    assert candidate.geo.latitude == pytest.approx(13.758988)
    assert candidate.geo.longitude == pytest.approx(100.497018)
    assert candidate.geo.country_code == "TH"
    assert candidate.thai_relevance is not None
    assert candidate.thai_relevance.label == "thai"
    assert candidate.thai_relevance.cultural_relevance is False


def test_exif_gps_is_used_when_extmetadata_has_none(tmp_path) -> None:
    title = "File:Exif geo.jpg"
    fixture = WikimediaFixture()
    fixture.search_pages.append(_search_response([title]))
    fixture.info_by_title[title] = _image_info(
        extmetadata=_extmetadata(Categories="Markets", GPSLatitude=None, GPSLongitude=None),
        metadata=[{"name": "GPSLatitude", "value": "13.75"}, {"name": "GPSLongitude", "value": "100.5"}],
    )
    adapter, config, _ = _build_adapter(
        tmp_path, fixture, queries=[{"domain": "thai_real", "search": "market filetype:bitmap", "max_results": 1}]
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert candidates[0].geo is not None and candidates[0].geo.country_code == "TH"
    assert any("EXIF" in evidence for evidence in candidates[0].geo.evidence)


@pytest.mark.parametrize(
    ("extmetadata", "expected_label"),
    [
        ({"Categories": "Markets", "GPSLatitude": "52.52", "GPSLongitude": "13.405"}, "not_thai"),
        (
            {
                "Categories": "Markets",
                "GPSLatitude": "52.52",
                "GPSLongitude": "13.405",
                "ImageDescription": "ตลาดไทย",
            },
            "thai_context",
        ),
    ],
)
def test_gps_outside_thailand_is_not_thai_origin(tmp_path, extmetadata: dict[str, Any], expected_label: str) -> None:
    title = "File:Foreign.jpg"
    fixture = WikimediaFixture()
    fixture.search_pages.append(_search_response([title]))
    fixture.info_by_title[title] = _image_info(extmetadata=_extmetadata(**extmetadata))
    adapter, config, _ = _build_adapter(
        tmp_path, fixture, queries=[{"domain": "general_real", "search": "market filetype:bitmap", "max_results": 1}]
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert candidates[0].thai_relevance is not None
    assert candidates[0].thai_relevance.label == expected_label
    assert candidates[0].geo is not None
    assert candidates[0].geo.country_code is None


def test_thai_script_and_category_path_are_cultural_evidence(tmp_path) -> None:
    title = "File:Thai market.jpg"
    fixture = WikimediaFixture()
    fixture.search_pages.append(_search_response([title]))
    fixture.info_by_title[title] = _image_info(
        extmetadata=_extmetadata(
            Categories="Markets|Bangkok",
            ImageDescription="ตลาดนัดยามเช้า",
            GPSLatitude=None,
            GPSLongitude=None,
        )
    )
    adapter, config, _ = _build_adapter(tmp_path, fixture)

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert len(candidates) == 1
    relevance = candidates[0].thai_relevance
    assert relevance is not None
    assert relevance.label == "thai"
    assert relevance.cultural_relevance is True
    assert any("Thai script in description" in evidence for evidence in relevance.evidence)


# -- discovery pagination -------------------------------------------------
def test_search_pagination_follows_continue_token(tmp_path) -> None:
    titles = ["File:A.jpg", "File:B.jpg", "File:C.jpg"]
    fixture = WikimediaFixture()
    fixture.search_pages.extend(
        [
            _search_response(titles[:2], continuation={"sroffset": 2, "continue": "gsroffset||"}),
            _search_response(titles[2:]),
        ]
    )
    for title in titles:
        fixture.info_by_title[title] = _image_info()
    adapter, config, client = _build_adapter(
        tmp_path, fixture, queries=[{"domain": "thai_real", "search": SEARCH, "max_results": 3}]
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert [candidate.source_key for candidate in candidates] == titles
    search_calls = [call for call in client.calls if call.get("list") == "search"]
    assert len(search_calls) == 2
    assert search_calls[0]["srlimit"] == 3
    assert search_calls[1]["sroffset"] == 2
    assert search_calls[1]["continue"] == "gsroffset||"
    assert search_calls[1]["srlimit"] == 1


def test_search_stops_at_the_offset_limit(tmp_path) -> None:
    fixture = WikimediaFixture()
    fixture.search_pages.append(
        _search_response(["File:A.jpg"], continuation={"sroffset": SEARCH_OFFSET_LIMIT, "continue": "gsroffset||"})
    )
    fixture.info_by_title["File:A.jpg"] = _image_info()
    adapter, config, client = _build_adapter(
        tmp_path, fixture, queries=[{"domain": "thai_real", "search": SEARCH, "max_results": 5000}]
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert len(candidates) == 1
    assert len([call for call in client.calls if call.get("list") == "search"]) == 1


def test_metadata_is_requested_in_batches_of_at_most_50(tmp_path) -> None:
    assert MAX_INFO_TITLES == 50
    titles = [f"File:Market {index}.jpg" for index in range(MAX_INFO_TITLES + 1)]
    fixture = WikimediaFixture()
    fixture.search_pages.append(_search_response(titles))
    for title in titles:
        fixture.info_by_title[title] = _image_info()
    adapter, config, client = _build_adapter(
        tmp_path, fixture, queries=[{"domain": "thai_real", "search": SEARCH, "max_results": len(titles)}]
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert len(candidates) == len(titles)
    batches = [len(str(call["titles"]).split("|")) for call in _info_calls(client)]
    assert batches == [MAX_INFO_TITLES, 1]


def test_imageinfo_batch_splits_when_encoded_titles_would_exceed_the_url_limit(tmp_path) -> None:
    # Long Thai file names percent-encode to many characters; the adapter must split
    # the batch before Wikimedia answers HTTP 414 (URI Too Long).
    titles = [f"File:ภาพวัดและตลาดนัดที่ยาวมาก {index}.jpg" for index in range(30)]
    fixture = WikimediaFixture()
    fixture.search_pages.append(_search_response(titles))
    for title in titles:
        fixture.info_by_title[title] = _image_info()
    adapter, config, client = _build_adapter(
        tmp_path, fixture, queries=[{"domain": "thai_real", "search": SEARCH, "max_results": len(titles)}]
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert len(candidates) == len(titles)
    info_calls = _info_calls(client)
    assert len(info_calls) > 1
    seen: list[str] = []
    for call in info_calls:
        batch_titles = str(call["titles"]).split("|")
        seen.extend(batch_titles)
        encoded = sum(len(urllib.parse.quote(title, safe="")) for title in batch_titles) + len(batch_titles) - 1
        assert encoded <= MAX_INFO_TITLE_CHARS
    assert seen == titles


def _geo_section(default_regions: list[dict[str, float]], **overrides: object) -> dict[str, object]:
    section: dict[str, object] = {
        "domain": "thai_real",
        "regions": default_regions,
        "cell_degrees": 0.05,
        "max_cells": 10,
        "max_results": 3,
        "max_split_depth": 1,
    }
    section.update(overrides)
    return section


def test_geo_grid_sweeps_cells_and_yields_unique_titles(tmp_path) -> None:
    titles = ["File:Geo A.jpg", "File:Geo B.jpg"]
    fixture = WikimediaFixture()
    fixture.geo_results = [{"title": title, "ns": 6} for title in titles]
    for title in titles:
        fixture.info_by_title[title] = _image_info()
    region = {"south": 13.70, "west": 100.40, "north": 13.80, "east": 100.50}
    adapter, config, client = _build_adapter(tmp_path, fixture, queries=[], geo_grids=[_geo_section([region])])

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert [candidate.source_key for candidate in candidates] == titles
    geo_calls = [call for call in client.calls if call.get("list") == "geosearch"]
    assert len(geo_calls) == 4  # 0.1° region / 0.05° cells
    assert all("gsbbox" in call for call in geo_calls)


def test_geo_grid_retries_a_busy_search_cluster(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from thai_spatial.data.collectors import wikimedia as wikimedia_module

    fixture = WikimediaFixture()
    fixture.geo_results = [{"title": "File:Geo E.jpg", "ns": 6}]
    fixture.info_by_title["File:Geo E.jpg"] = _image_info()
    region = {"south": 13.70, "west": 100.40, "north": 13.80, "east": 100.50}

    class BusyOnceClient(FakeWikimediaClient):
        def __init__(self) -> None:
            super().__init__(fixture)
            self.busy = True

        def get_json(self, params: Mapping[str, Any]) -> dict[str, Any]:
            if params.get("list") == "geosearch" and self.busy:
                self.busy = False
                self.calls.append(dict(params))
                raise WikimediaApiError("cirrussearch-too-busy-error", "Search is currently too busy")
            return super().get_json(params)

    sleeps: list[float] = []
    monkeypatch.setattr(wikimedia_module.time, "sleep", lambda seconds: sleeps.append(seconds))
    config = _config(tmp_path, _base_section(queries=[], geo_grids=[_geo_section([region], api_interval_seconds=0)]))
    adapter = WikimediaAdapter(config, client=BusyOnceClient())

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert [candidate.source_key for candidate in candidates] == ["File:Geo E.jpg"]
    assert 20.0 in sleeps


def test_geo_grid_splits_a_cell_the_api_calls_too_big(tmp_path) -> None:
    fixture = WikimediaFixture()
    fixture.geo_results = [{"title": "File:Geo C.jpg", "ns": 6}]
    fixture.info_by_title["File:Geo C.jpg"] = _image_info()
    coarse = "13.900000|100.400000|13.700000|100.600000"
    fixture.geo_errors[coarse] = ("toobig", "Bounding box is too big")
    region = {"south": 13.70, "west": 100.40, "north": 13.90, "east": 100.60}
    adapter, config, client = _build_adapter(
        tmp_path, fixture, queries=[], geo_grids=[_geo_section([region], cell_degrees=0.2, max_cells=10)]
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert [candidate.source_key for candidate in candidates] == ["File:Geo C.jpg"]
    geo_calls = [call for call in client.calls if call.get("list") == "geosearch"]
    assert len(geo_calls) == 5  # coarse cell failed, then four quadrants


def test_geo_grid_respects_the_cell_budget(tmp_path) -> None:
    fixture = WikimediaFixture()
    fixture.geo_results = [{"title": "File:Geo D.jpg", "ns": 6}]
    fixture.info_by_title["File:Geo D.jpg"] = _image_info()
    region = {"south": 13.70, "west": 100.40, "north": 13.90, "east": 100.60}
    adapter, config, client = _build_adapter(
        tmp_path, fixture, queries=[], geo_grids=[_geo_section([region], max_cells=2)]
    )

    list(adapter.iter_candidates(config, LicensePolicy()))

    geo_calls = [call for call in client.calls if call.get("list") == "geosearch"]
    assert len(geo_calls) == 2


def test_geo_grid_config_validation(tmp_path) -> None:
    fixture = WikimediaFixture()
    region = {"south": 13.70, "west": 100.40, "north": 13.80, "east": 100.50}
    for overrides, needle in (
        ({"cell_degrees": 0.9}, "cell_degrees"),
        ({"max_split_depth": 9}, "max_split_depth"),
        ({"regions": [{"south": 14.0, "west": 100.4, "north": 13.0, "east": 100.5}]}, "south < north"),
        ({"max_results": 501}, "max_results"),
    ):
        with pytest.raises(ConfigError, match=needle):
            _build_adapter(tmp_path, fixture, queries=[], geo_grids=[_geo_section([region], **overrides)])


def test_category_bfs_respects_depth_depth_caps_and_cycles(tmp_path) -> None:
    root = "Category:Markets in Thailand"
    sub = "Category:Markets in Bangkok"
    fixture = WikimediaFixture()
    fixture.category_pages[root] = [
        _category_response(
            [
                _file("File:F1.jpg"),
                _file("File:F2.jpg"),
                _file("File:F3.jpg"),
                _subcategory(sub),
            ]
        )
    ]
    fixture.category_pages[sub] = [
        _category_response(
            [
                _file("File:F4.jpg"),
                _file("File:F5.jpg"),
                _file("File:F6.jpg"),
                _subcategory("Category:Deeper"),
                _subcategory(root),
            ]
        )
    ]
    for index in range(1, 7):
        fixture.info_by_title[f"File:F{index}.jpg"] = _image_info()
    adapter, config, client = _build_adapter(
        tmp_path,
        fixture,
        queries=None,
        category_roots=[{"domain": "thai_real", "category": "Markets in Thailand", "max_depth": 1, "max_files": 5}],
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert [candidate.source_key for candidate in candidates] == [f"File:F{index}.jpg" for index in range(1, 6)]
    category_calls = [call for call in client.calls if call.get("list") == "categorymembers"]
    assert [call["cmtitle"] for call in category_calls] == [root, sub]
    assert all(call["cmtype"] == "file|subcat" for call in category_calls)
    assert all(call["cmlimit"] == 500 for call in category_calls)
    assert candidates[3].source_query == "category:Markets in Thailand"
    assert candidates[3].categories[:2] == ["Markets in Thailand", "Markets in Bangkok"]


def test_category_traversal_caps_the_category_count(tmp_path) -> None:
    root = "Category:Markets in Thailand"
    fixture = WikimediaFixture()
    fixture.category_pages[root] = [
        _category_response(
            [
                _subcategory("Category:Sub A"),
                _subcategory("Category:Sub B"),
                _subcategory("Category:Sub C"),
            ]
        )
    ]
    fixture.category_pages["Category:Sub A"] = [_category_response([_file("File:From A.jpg")])]
    fixture.category_pages["Category:Sub B"] = [_category_response([_file("File:From B.jpg")])]
    fixture.info_by_title["File:From A.jpg"] = _image_info()
    fixture.info_by_title["File:From B.jpg"] = _image_info()
    adapter, config, client = _build_adapter(
        tmp_path,
        fixture,
        queries=None,
        category_roots=[
            {
                "domain": "thai_real",
                "category": "Markets in Thailand",
                "max_depth": 2,
                "max_files": 5,
                "max_categories": 2,
            }
        ],
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert [candidate.source_key for candidate in candidates] == ["File:From A.jpg"]
    category_calls = [call for call in client.calls if call.get("list") == "categorymembers"]
    assert [call["cmtitle"] for call in category_calls] == [root, "Category:Sub A"]


def test_category_pagination_follows_cmcontinue(tmp_path) -> None:
    root = "Category:Markets in Thailand"
    fixture = WikimediaFixture()
    fixture.category_pages[root] = [
        _category_response([_file("File:F1.jpg")], continuation={"cmcontinue": "next-page"}),
        _category_response([_file("File:F2.jpg")]),
    ]
    fixture.info_by_title["File:F1.jpg"] = _image_info()
    fixture.info_by_title["File:F2.jpg"] = _image_info()
    adapter, config, client = _build_adapter(
        tmp_path,
        fixture,
        queries=None,
        category_roots=[{"domain": "thai_real", "category": "Markets in Thailand", "max_files": 2}],
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert [candidate.source_key for candidate in candidates] == ["File:F1.jpg", "File:F2.jpg"]
    category_calls = [call for call in client.calls if call.get("list") == "categorymembers"]
    assert len(category_calls) == 2
    assert category_calls[1]["cmcontinue"] == "next-page"


def test_dedupe_skips_repeated_titles_within_a_run(tmp_path) -> None:
    title = "File:Shared.jpg"
    fixture = WikimediaFixture()
    fixture.search_pages.extend([_search_response([title]), _search_response([title])])
    fixture.info_by_title[title] = _image_info()
    adapter, config, client = _build_adapter(
        tmp_path,
        fixture,
        queries=[
            {"domain": "thai_real", "search": 'deepcat:"Markets in Thailand"', "max_results": 1},
            {"domain": "general_real", "search": 'deepcat:"Markets"', "max_results": 1},
        ],
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert [candidate.source_key for candidate in candidates] == [title]
    assert len(_info_calls(client)) == 1
    assert len([call for call in client.calls if call.get("list") == "search"]) == 2

    fixture.search_pages.extend([_search_response([title]), _search_response([title])])
    rerun = list(adapter.iter_candidates(config, LicensePolicy()))
    assert [candidate.source_key for candidate in rerun] == [title]
    assert len(_info_calls(client)) == 2


# -- client behaviour -----------------------------------------------------
class _FakeHttpResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def read(self) -> bytes:
        return self._payload


def _install_urlopen(monkeypatch: pytest.MonkeyPatch, outcomes: list[Any]) -> list[urllib.request.Request]:
    requests: list[urllib.request.Request] = []

    def urlopen(request: urllib.request.Request, timeout: float | None = None, context: Any = None) -> Any:
        requests.append(request)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return _FakeHttpResponse(outcome)

    monkeypatch.setattr(wikimedia.urllib.request, "urlopen", urlopen)
    return requests


def test_client_sends_identifying_user_agent_and_parses_json(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = _install_urlopen(monkeypatch, [json.dumps({"query": {"search": []}}).encode()])
    client = WikimediaClient(api_url=API_URL, user_agent=USER_AGENT, min_interval_seconds=0.0)

    assert client.get_json({"action": "query", "list": "search"}) == {"query": {"search": []}}
    assert requests[0].get_header("User-agent") == USER_AGENT
    assert "format=json" in requests[0].full_url
    assert "list=search" in requests[0].full_url


def test_client_honours_retry_after_on_429(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(
        wikimedia,
        "time",
        type(
            "FakeTime",
            (),
            {
                "monotonic": staticmethod(lambda: 100.0),
                "sleep": staticmethod(sleeps.append),
            },
        ),
    )
    throttled = urllib.error.HTTPError(API_URL, 429, "Too Many Requests", {"Retry-After": "2"}, io.BytesIO(b""))
    _install_urlopen(monkeypatch, [throttled, json.dumps({"ok": 1}).encode()])
    client = WikimediaClient(api_url=API_URL, user_agent=USER_AGENT, min_interval_seconds=0.0)

    assert client.get_json({"action": "query"}) == {"ok": 1}
    assert sleeps == [2.0]


def test_client_raises_api_errors_and_non_retryable_status(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_urlopen(monkeypatch, [json.dumps({"error": {"code": "badvalue", "info": "bad"}}).encode()])
    client = WikimediaClient(api_url=API_URL, user_agent=USER_AGENT, min_interval_seconds=0.0)
    with pytest.raises(WikimediaApiError, match="badvalue"):
        client.get_json({"action": "query"})

    missing = urllib.error.HTTPError(API_URL, 404, "Not Found", {}, io.BytesIO(b""))
    _install_urlopen(monkeypatch, [missing])
    with pytest.raises(WikimediaApiError, match="http_404"):
        client.get_json({"action": "query"})


def test_client_spaces_calls_by_the_configured_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_urlopen(monkeypatch, [b"{}", b"{}"])
    client = WikimediaClient(api_url=API_URL, user_agent=USER_AGENT, min_interval_seconds=0.05)
    started = time.monotonic()
    client.get_json({"action": "query"})
    client.get_json({"action": "query"})
    assert time.monotonic() - started >= 0.045


# -- end to end through the frozen pipeline ------------------------------
class _ImageHandler(BaseHTTPRequestHandler):
    routes: ClassVar[dict[str, bytes]] = {}

    def do_GET(self) -> None:
        body = _ImageHandler.routes.get(self.path)
        if body is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture()
def image_server() -> Iterator[tuple[str, dict[str, bytes]]]:
    _ImageHandler.routes = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ImageHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}", _ImageHandler.routes
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _png_bytes(seed: int, size: tuple[int, int] = (64, 48)) -> bytes:
    image = Image.new("RGB", size)
    pixels = image.load()
    value = seed * 37
    for x in range(size[0]):
        for y in range(size[1]):
            pixels[x, y] = ((x * 7 + value) % 256, (y * 5 + value * 3) % 256, (x * y + value) % 256)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_adapter_candidates_collect_through_the_pipeline(tmp_path, image_server) -> None:
    base, routes = image_server
    routes["/a.png"] = _png_bytes(1)
    routes["/b.png"] = _png_bytes(2)
    routes["/c.png"] = _png_bytes(3)
    routes["/denied.png"] = _png_bytes(4)
    routes["/thumb-a.png"] = routes["/a.png"]
    routes["/thumb-b.png"] = routes["/b.png"]
    routes["/thumb-c.png"] = routes["/c.png"]
    routes["/thumb-denied.png"] = routes["/denied.png"]
    titles = ["File:A.jpg", "File:B.jpg", "File:C.jpg", "File:Denied.jpg"]
    licenses = [
        ("cc-by-4.0", "CC BY 4.0"),
        ("cc0", "CC0"),
        ("pd", "Public domain"),
        ("cc-by-nc-4.0", "CC BY-NC 4.0"),
    ]
    fixture = WikimediaFixture()
    fixture.search_pages.append(_search_response(titles))
    for title, (code, short_name) in zip(titles, licenses, strict=True):
        name = title.removeprefix("File:").removesuffix(".jpg").lower()
        fixture.info_by_title[title] = _image_info(
            url=f"{base}/{name}.png",
            thumburl=f"{base}/thumb-{name}.png",
            width=1280,
            height=960,
            extmetadata=_extmetadata(License=code, LicenseShortName=short_name, Categories="Markets in Thailand"),
        )
    config = _config(tmp_path, _base_section(queries=[{"domain": "thai_real", "search": SEARCH, "max_results": 4}]))
    adapter = WikimediaAdapter(config, client=FakeWikimediaClient(fixture))
    collection = CollectionConfig(
        domain=Domain.THAI_REAL,
        storage_prefix="thai_real/wikimedia_commons",
        validation=ImageValidationConfig(min_width=32, min_height=24, min_bytes=100, allowed_formats=("PNG",)),
        dedup=DedupConfig(duplicate_max_hamming=2, group_max_hamming=10),
        download=DownloadConfig(
            user_agent=USER_AGENT,
            min_host_interval_seconds=0.0,
            max_retries=1,
            backoff_base_seconds=0.01,
            timeout_seconds=5.0,
            max_bytes=5_000_000,
            concurrency=2,
        ),
        max_run_bytes=5_000_000,
        min_free_bytes=0,
        batch_size=4,
    )
    pipeline = ImageCollectionPipeline(
        data_root=tmp_path / "data",
        config=collection,
        policy=LicensePolicy(),
        config_hash=config.sha256,
        run_id="wikimedia-e2e",
    )

    manifest = pipeline.run(adapter, config, limit=10)

    assert manifest.counts["discovered"] == 4
    assert manifest.counts["accepted"] == 3
    assert manifest.rejection_counts[REJECT_LICENSE_DENIED] == 1
    records = list(read_jsonl(tmp_path / "data" / "images.jsonl", ImageRecord))
    assert len(records) == 3
    assert all((tmp_path / "data" / record.content.storage_path).is_file() for record in records)
    assert all(record.source is ImageSource.WIKIMEDIA_COMMONS for record in records)
    assert all("Wikimedia Commons" in record.attribution.attribution_text for record in records)
    assert all(record.provenance.source_query == SEARCH for record in records)
    assert all(record.provenance.source_metadata["modification"] == "scaled to 1280px wide" for record in records)
    assert {record.license.id for record in records} == {"cc-by-4.0", "cc0-1.0", "public-domain"}
