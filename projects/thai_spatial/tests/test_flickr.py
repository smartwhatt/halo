"""Flickr adapter tests.

The Flickr API is key-gated and its 2026 third-party search access is unstable, so
these tests pin the recorded search shape, license-id mapping, attribution and
static-URL construction, pagination caps, geo/bbox request parameters, the missing
key refusal and the graceful stop on a third-party refusal — all offline.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

import pytest
import yaml

from thai_spatial.config import ConfigError, load_config
from thai_spatial.data.collectors import flickr
from thai_spatial.data.collectors.flickr import (
    DEFAULT_LICENSE_IDS,
    FLICKR_LICENSE_RAW,
    MAX_RESULTS_PER_SEARCH,
    FlickrAdapter,
    FlickrApiError,
    FlickrClient,
    parse_flickr_settings,
)
from thai_spatial.data.collectors.license import LicensePolicy
from thai_spatial.schemas import Domain, ImageSource, LicenseDecision

API_URL = "https://api.flickr.example.org/services/rest/"
API_KEY_ENV = "FLICKR_API_KEY"
API_KEY = "test-api-key"
USER_AGENT = "thai-spatial-test/0.1 (Halo Competition tests; contact: test@example.org)"
PAGE_URL = "https://www.flickr.com/photos/12345@N02/123456789/"


# -- config and fixture plumbing ------------------------------------------
@pytest.fixture(autouse=True)
def _api_key_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(API_KEY_ENV, API_KEY)


def _config(tmp_path, section: Mapping[str, Any]):
    path = tmp_path / "collect.yaml"
    path.write_text(yaml.safe_dump({"flickr": dict(section)}), encoding="utf-8")
    return load_config(path)


def _base_section(**overrides: Any) -> dict[str, Any]:
    section: dict[str, Any] = {
        "api_url": API_URL,
        "api_key_env": API_KEY_ENV,
        "max_api_interval_seconds": 0.0,
        "queries": [{"domain": "thai_real", "text": "Bangkok market", "max_results": 2}],
    }
    for key, value in overrides.items():
        if value is None:
            section.pop(key, None)
        else:
            section[key] = value
    return section


def _photo(**overrides: Any) -> dict[str, Any]:
    photo: dict[str, Any] = {
        "id": "123456789",
        "owner": "12345@N02",
        "secret": "abcdef",
        "server": "65535",
        "title": "Bangkok street market",
        "license": "4",
        "ownername": "Alice Photographer",
        "description": {"_content": "A market in Bangkok"},
        "date_taken": "2024-01-02 03:04:05",
        "tags": "market bangkok food",
        "latitude": "13.7563",
        "longitude": "100.5018",
        "accuracy": "16",
        "o_width": "4000",
        "o_height": "3000",
        "url_b": "https://live.staticflickr.example.org/65535/123456789_abcdef_b.jpg",
        "width_b": "1024",
        "height_b": "768",
        "url_z": "https://live.staticflickr.example.org/65535/123456789_abcdef_z.jpg",
        "width_z": "640",
        "height_z": "480",
    }
    photo.update(overrides)
    return photo


def _photos_response(
    photos: list[dict[str, Any]],
    *,
    page: int = 1,
    pages: int = 1,
    per_page: int = 250,
) -> dict[str, Any]:
    return {
        "photos": {
            "page": page,
            "pages": pages,
            "perpage": per_page,
            "total": len(photos),
            "photo": photos,
        },
        "stat": "ok",
    }


class FakeFlickrClient:
    """Injectable stand-in for `FlickrClient`; records every method/params pair."""

    def __init__(self, responses: list[dict[str, Any] | Exception]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get_json(self, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        self.calls.append((method, dict(params)))
        response = self.responses.pop(0) if self.responses else {"photos": {"photo": [], "pages": 0}}
        if isinstance(response, Exception):
            raise response
        return response


def _build_adapter(
    tmp_path, client: FakeFlickrClient, **overrides: Any
) -> tuple[FlickrAdapter, Any, FakeFlickrClient]:
    config = _config(tmp_path, _base_section(**overrides))
    return FlickrAdapter(config, client=client), config, client


def _search_calls(client: FakeFlickrClient) -> list[dict[str, Any]]:
    return [params for method, params in client.calls if method == "flickr.photos.search"]


# -- license mapping ------------------------------------------------------
@pytest.mark.parametrize(
    ("flickr_license", "expected_id", "expected_decision"),
    [
        ("4", "cc-by-2.0", LicenseDecision.ALLOW),
        ("9", "cc0-1.0", LicenseDecision.ALLOW),
        ("10", "public-domain", LicenseDecision.ALLOW),
        ("11", "cc-by-4.0", LicenseDecision.ALLOW),
        ("5", "cc-by-sa-2.0", LicenseDecision.OPT_IN),
        ("12", "cc-by-sa-4.0", LicenseDecision.OPT_IN),
        ("7", "public-domain", LicenseDecision.ALLOW),
        ("8", "public-domain", LicenseDecision.ALLOW),
        ("2", "cc-by-nc-2.0", LicenseDecision.DENY),
    ],
)
def test_every_flickr_license_id_maps_to_a_policy_claim(
    tmp_path, flickr_license: str, expected_id: str, expected_decision: LicenseDecision
) -> None:
    client = FakeFlickrClient([_photos_response([_photo(license=flickr_license)])])
    adapter, config, _ = _build_adapter(
        tmp_path,
        client,
        queries=[
            {
                "domain": "thai_real",
                "text": "Bangkok market",
                "license_ids": [int(flickr_license)],
                "max_results": 1,
            }
        ],
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert len(candidates) == 1
    assert candidates[0].license.id == expected_id
    assert candidates[0].license.decision is expected_decision
    assert candidates[0].source is ImageSource.FLICKR
    assert _search_calls(client)[0]["license"] == flickr_license


def test_unmapped_or_unreadable_license_ids_are_skipped(tmp_path) -> None:
    photos = [_photo(id="1", license="99"), _photo(id="2", license="not-a-number")]
    adapter, config, _ = _build_adapter(tmp_path, FakeFlickrClient([_photos_response(photos)]))

    assert list(adapter.iter_candidates(config, LicensePolicy())) == []


def test_license_filter_is_always_sent_and_defaults_to_the_allowlist(tmp_path) -> None:
    client = FakeFlickrClient([_photos_response([_photo()])])
    adapter, config, _ = _build_adapter(tmp_path, client)

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert len(candidates) == 1
    assert _search_calls(client)[0]["license"] == ",".join(str(license_id) for license_id in DEFAULT_LICENSE_IDS)
    assert DEFAULT_LICENSE_IDS == (4, 9, 10, 11)


# -- candidate construction ----------------------------------------------
def test_photo_attribution_static_url_and_metadata(tmp_path) -> None:
    adapter, config, client = _build_adapter(tmp_path, FakeFlickrClient([_photos_response([_photo()])]))

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.domain is Domain.THAI_REAL
    assert candidate.source is ImageSource.FLICKR
    assert candidate.source_key == "123456789"
    assert candidate.source_url == PAGE_URL
    assert candidate.file_url == "https://live.staticflickr.example.org/65535/123456789_abcdef_b.jpg"
    assert candidate.mime == "image/jpeg"
    assert (candidate.width, candidate.height) == (1024, 768)
    assert candidate.caption == "Bangkok street market"
    assert candidate.description == "A market in Bangkok"
    assert candidate.tags == ["market", "bangkok", "food"]
    assert candidate.attribution.author == "Alice Photographer"
    assert candidate.attribution.source_page_url == PAGE_URL
    assert "cc-by-2.0" in candidate.attribution.attribution_text
    assert "Flickr" in candidate.attribution.attribution_text
    assert candidate.license.url == "https://creativecommons.org/licenses/by/2.0/"
    assert candidate.source_metadata["flickr_license_id"] == "4"
    assert candidate.source_metadata["original_width"] == "4000"
    assert candidate.source_metadata["modification"] == "scaled to 1024px wide"
    assert candidate.source_metadata["date_taken"] == "2024-01-02 03:04:05"
    assert candidate.geo is not None and candidate.geo.country_code == "TH"
    assert candidate.thai_relevance is not None and candidate.thai_relevance.label == "thai"
    assert _search_calls(client)[0]["extras"].startswith("license,owner_name,geo")


def test_preferred_size_z_uses_the_z_rendition(tmp_path) -> None:
    adapter, config, _ = _build_adapter(tmp_path, FakeFlickrClient([_photos_response([_photo()])]), preferred_size="z")

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert candidates[0].file_url.endswith("_z.jpg")
    assert (candidates[0].width, candidates[0].height) == (640, 480)
    assert candidates[0].source_metadata["modification"] == "scaled to 640px wide"


def test_static_url_is_constructed_when_flickr_returns_no_rendition_url(tmp_path) -> None:
    photo = _photo()
    del photo["url_b"]
    del photo["url_z"]
    adapter, config, _ = _build_adapter(tmp_path, FakeFlickrClient([_photos_response([photo])]))

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert candidates[0].file_url == "https://live.staticflickr.com/65535/123456789_abcdef_b.jpg"


def test_photo_without_any_image_url_is_skipped(tmp_path) -> None:
    photo = _photo()
    for key in ("url_b", "url_z", "server", "secret"):
        photo.pop(key)
    adapter, config, _ = _build_adapter(tmp_path, FakeFlickrClient([_photos_response([photo])]))

    assert list(adapter.iter_candidates(config, LicensePolicy())) == []


def test_missing_ownername_uses_owner_as_author(tmp_path) -> None:
    photo = _photo()
    del photo["ownername"]
    adapter, config, _ = _build_adapter(tmp_path, FakeFlickrClient([_photos_response([photo])]))

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert candidates[0].attribution.author == "12345@N02"


# -- geo and Thai evidence ------------------------------------------------
def candidate_country(candidates: list[Any]) -> str | None:
    assert len(candidates) == 1
    geo = candidates[0].geo
    assert geo is not None
    return geo.country_code


def test_geo_query_sends_flickr_geo_parameters_and_labels_thailand(tmp_path) -> None:
    client = FakeFlickrClient([_photos_response([_photo()])])
    adapter, config, _ = _build_adapter(
        tmp_path,
        client,
        queries=[
            {
                "domain": "thai_real",
                "text": "market",
                "geo": {"lat": 13.7563, "lon": 100.5018, "radius_km": 20},
                "max_results": 1,
            }
        ],
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    params = _search_calls(client)[0]
    assert params["lat"] == pytest.approx(13.7563)
    assert params["lon"] == pytest.approx(100.5018)
    assert params["radius"] == pytest.approx(20.0)
    assert params["radius_units"] == "km"
    assert params["has_geo"] == 1
    assert params["accuracy"] == 11
    assert candidate_country(candidates) == "TH"
    assert candidates[0].thai_relevance is not None
    assert candidates[0].thai_relevance.label == "thai"


def test_bbox_query_sends_the_bbox_parameter(tmp_path) -> None:
    client = FakeFlickrClient([_photos_response([_photo()])])
    adapter, config, _ = _build_adapter(
        tmp_path,
        client,
        queries=[{"domain": "thai_real", "bbox": [98.0, 12.0, 101.0, 14.0], "max_results": 1}],
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert _search_calls(client)[0]["bbox"] == "98.0,12.0,101.0,14.0"
    assert len(candidates) == 1


@pytest.mark.parametrize(
    ("overrides", "expected_label", "expected_cultural"),
    [
        ({"title": "ตลาดนัด"}, "thai", True),
        ({"description": {"_content": "ตลาดเช้า"}}, "thai", True),
        ({"tags": "ตลาด เช้า"}, "thai", True),
    ],
)
def test_thai_script_marks_cultural_relevance(
    tmp_path, overrides: dict[str, Any], expected_label: str, expected_cultural: bool
) -> None:
    photo = _photo(latitude=None, longitude=None, **overrides)
    adapter, config, _ = _build_adapter(
        tmp_path,
        FakeFlickrClient([_photos_response([photo])]),
        queries=[{"domain": "general_real", "text": "street market", "max_results": 1}],
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    relevance = candidates[0].thai_relevance
    assert relevance is not None
    assert relevance.label == expected_label
    assert relevance.cultural_relevance is expected_cultural
    assert relevance.evidence


def test_general_photo_without_thai_evidence_is_unknown(tmp_path) -> None:
    photo = _photo(latitude=None, longitude=None, title="Street market", description=None, tags="street")
    adapter, config, _ = _build_adapter(
        tmp_path,
        FakeFlickrClient([_photos_response([photo])]),
        queries=[{"domain": "general_real", "text": "street market", "max_results": 1}],
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    relevance = candidates[0].thai_relevance
    assert relevance is not None
    assert relevance.label == "unknown"
    assert relevance.cultural_relevance is False


# -- pagination -----------------------------------------------------------
def test_search_paginates_until_max_results(tmp_path) -> None:
    photos = [_photo(id=str(index)) for index in range(1, 4)]
    client = FakeFlickrClient(
        [
            _photos_response(photos[:2], page=1, pages=3),
            _photos_response(photos[2:], page=2, pages=3),
        ]
    )
    adapter, config, _ = _build_adapter(
        tmp_path,
        client,
        per_page=2,
        queries=[{"domain": "thai_real", "text": "market", "max_results": 3}],
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert [candidate.source_key for candidate in candidates] == ["1", "2", "3"]
    calls = _search_calls(client)
    assert [call["page"] for call in calls] == [1, 2]
    assert all(call["per_page"] == 2 for call in calls)


def test_search_stops_at_flickrs_4000_result_cap(tmp_path) -> None:
    def full_page(page: int) -> dict[str, Any]:
        photos = [_photo(id=str(page * 1000 + index)) for index in range(250)]
        return _photos_response(photos, page=page, pages=20, per_page=250)

    client = FakeFlickrClient([full_page(page) for page in range(1, 21)])
    adapter, config, _ = _build_adapter(
        tmp_path,
        client,
        per_page=250,
        queries=[{"domain": "thai_real", "text": "market", "max_results": MAX_RESULTS_PER_SEARCH}],
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert len(candidates) == MAX_RESULTS_PER_SEARCH
    assert len(_search_calls(client)) == MAX_RESULTS_PER_SEARCH // 250


def test_duplicate_photos_across_queries_are_yielded_once(tmp_path) -> None:
    photo = _photo()
    client = FakeFlickrClient([_photos_response([photo]), _photos_response([photo])])
    adapter, config, _ = _build_adapter(
        tmp_path,
        client,
        queries=[
            {"domain": "thai_real", "text": "Bangkok market", "max_results": 1},
            {"domain": "thai_real", "text": "Thailand food", "max_results": 1},
        ],
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert [candidate.source_key for candidate in candidates] == ["123456789"]
    assert len(_search_calls(client)) == 2


# -- key gating and graceful failure -------------------------------------
def test_missing_api_key_refuses_the_source(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    config = _config(tmp_path, _base_section())

    with pytest.raises(ConfigError, match=API_KEY_ENV):
        FlickrAdapter(config)


def test_custom_api_key_environment_variable_is_honoured(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUSTOM_FLICKR_KEY", raising=False)
    config = _config(tmp_path, _base_section(api_key_env="CUSTOM_FLICKR_KEY"))
    with pytest.raises(ConfigError, match="CUSTOM_FLICKR_KEY"):
        FlickrAdapter(config)

    monkeypatch.setenv("CUSTOM_FLICKR_KEY", "custom-key")
    adapter = FlickrAdapter(config, client=FakeFlickrClient([_photos_response([_photo()])]))

    assert adapter.name is ImageSource.FLICKR
    assert len(list(adapter.iter_candidates(config, LicensePolicy()))) == 1


@pytest.mark.parametrize("error_code", sorted({4, 22, 100}))
def test_third_party_refusal_stops_discovery_gracefully(
    tmp_path, error_code: int, caplog: pytest.LogCaptureFixture
) -> None:
    client = FakeFlickrClient([FlickrApiError(error_code, "third-party access refused")])
    adapter, config, _ = _build_adapter(tmp_path, client)

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert candidates == []
    assert any("Flickr refused discovery" in record.message for record in caplog.records)


def test_refusal_after_a_page_keeps_the_page_it_already_has(tmp_path) -> None:
    client = FakeFlickrClient(
        [
            _photos_response([_photo()], page=1, pages=3),
            FlickrApiError(22, "refused"),
        ]
    )
    adapter, config, _ = _build_adapter(
        tmp_path, client, queries=[{"domain": "thai_real", "text": "market", "max_results": 10}]
    )

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert [candidate.source_key for candidate in candidates] == ["123456789"]


def test_other_api_errors_fail_loud(tmp_path) -> None:
    client = FakeFlickrClient([FlickrApiError(105, "service unavailable")])
    adapter, config, _ = _build_adapter(tmp_path, client)

    with pytest.raises(FlickrApiError, match="105"):
        list(adapter.iter_candidates(config, LicensePolicy()))


# -- settings -------------------------------------------------------------
def test_settings_defaults_and_unknown_keys() -> None:
    settings = parse_flickr_settings({"api_url": API_URL, "api_key_env": API_KEY_ENV})
    assert settings.per_page == 250
    assert settings.preferred_size == "b"
    assert settings.max_api_interval_seconds == pytest.approx(1.0)
    assert settings.request_timeout == pytest.approx(30.0)
    assert settings.max_results_per_query == 500
    assert settings.queries == ()
    with pytest.raises(ConfigError, match="unknown flickr config key"):
        parse_flickr_settings({"api_url": API_URL, "api_key_env": API_KEY_ENV, "extra": 1})
    with pytest.raises(ConfigError, match="api_url"):
        parse_flickr_settings({"api_key_env": API_KEY_ENV})


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (
            {"queries": [{"domain": "thai_real", "text": "x", "geo": {"lat": 13.0, "lon": 100.0, "radius_km": 40}}]},
            "radius",
        ),
        (
            {
                "queries": [
                    {
                        "domain": "thai_real",
                        "text": "x",
                        "geo": {"lat": 13.0, "lon": 100.0, "radius_km": 5},
                        "bbox": [98.0, 12.0, 101.0, 14.0],
                    }
                ]
            },
            "both geo and bbox",
        ),
        ({"queries": [{"domain": "thai_real", "text": "x", "license_ids": [99]}]}, "license_ids"),
        ({"queries": [{"domain": "thai_real"}]}, "text, geo or bbox"),
        (
            {"queries": [{"domain": "thai_real", "text": "x", "max_results": MAX_RESULTS_PER_SEARCH + 1}]},
            "max_results",
        ),
        (
            {
                "per_page": 300,
                "queries": [{"domain": "thai_real", "geo": {"lat": 13.0, "lon": 100.0, "radius_km": 5}}],
            },
            "geo query",
        ),
        ({"preferred_size": "q"}, "preferred_size"),
    ],
)
def test_queries_are_validated_loudly(tmp_path, overrides: dict[str, Any], match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        parse_flickr_settings({**_base_section(), **overrides})


def test_adapter_requires_its_section(tmp_path) -> None:
    path = tmp_path / "collect.yaml"
    path.write_text("other: {}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="flickr"):
        FlickrAdapter(load_config(path))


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

    def urlopen(request: urllib.request.Request, timeout: float | None = None) -> Any:
        requests.append(request)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return _FakeHttpResponse(outcome)

    monkeypatch.setattr(flickr.urllib.request, "urlopen", urlopen)
    return requests


def test_client_sends_method_key_and_json_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = _install_urlopen(monkeypatch, [json.dumps({"photos": {"photo": []}}).encode()])
    client = FlickrClient(api_url=API_URL, api_key=API_KEY, user_agent=USER_AGENT, min_interval_seconds=0.0)

    assert client.get_json("flickr.photos.search", {"text": "market"}) == {"photos": {"photo": []}}
    url = requests[0].full_url
    assert "method=flickr.photos.search" in url
    assert f"api_key={API_KEY}" in url
    assert "format=json" in url
    assert "nojsoncallback=1" in url
    assert "text=market" in url
    assert requests[0].get_header("User-agent") == USER_AGENT


def test_client_raises_flickr_stat_fail_with_its_code(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = json.dumps({"stat": "fail", "code": 22, "message": "third-party search not allowed"})
    _install_urlopen(monkeypatch, [payload.encode()])
    client = FlickrClient(api_url=API_URL, api_key=API_KEY, min_interval_seconds=0.0)

    with pytest.raises(FlickrApiError, match="22"):
        client.get_json("flickr.photos.search", {"text": "market"})


def test_client_spaces_calls_by_the_configured_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_urlopen(monkeypatch, [b"{}", b"{}"])
    client = FlickrClient(api_url=API_URL, api_key=API_KEY, min_interval_seconds=0.05)
    started = time.monotonic()
    client.get_json("flickr.photos.search", {"text": "market"})
    client.get_json("flickr.photos.search", {"text": "market"})
    assert time.monotonic() - started >= 0.045


def test_license_mapping_covers_the_ids_the_adapter_can_request() -> None:
    assert set(DEFAULT_LICENSE_IDS) <= set(FLICKR_LICENSE_RAW)
    assert FLICKR_LICENSE_RAW[4].startswith("Creative Commons Attribution")
    assert FLICKR_LICENSE_RAW[9] == "CC0 1.0"
    assert "Public domain" in FLICKR_LICENSE_RAW[7]
    assert "Public domain" in FLICKR_LICENSE_RAW[8]
