"""Openverse adapter tests: field mapping, aggregator verification and anonymous limits.

All HTTP is replaced by an injected fetcher, so the tests exercise the real
pagination and candidate mapping without touching the network.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
import yaml

from thai_spatial.config import ResolvedConfig, load_config
from thai_spatial.data.collectors.download import DownloadError
from thai_spatial.data.collectors.license import LicensePolicy
from thai_spatial.data.collectors.openverse import (
    ANONYMOUS_MAX_DEPTH,
    OpenverseAdapter,
)
from thai_spatial.schemas import ImageSource, LicenseDecision, VerificationMethod


def _result(
    result_id: str,
    *,
    license_slug: str = "by",
    license_version: str = "4.0",
    title: str = "A living room",
) -> dict[str, object]:
    return {
        "id": result_id,
        "title": title,
        "creator": "Alice",
        "creator_url": "https://example.org/alice",
        "license": license_slug,
        "license_version": license_version,
        "license_url": f"https://creativecommons.org/licenses/{license_slug}/{license_version}/",
        "foreign_landing_url": f"https://example.org/photos/{result_id}",
        "url": f"https://cdn.example.org/{result_id}.jpg",
        "thumbnail": f"https://cdn.example.org/thumb/{result_id}.jpg",
        "width": 1024,
        "height": 768,
        "filesize": 123_456,
        "filetype": "jpg",
        "attribution": f'"{title}" by Alice is licensed under a Creative Commons license',
        "source": "flickr",
        "tags": [{"name": "room"}, {"name": "chair"}],
        "detail_url": f"https://api.openverse.org/v1/images/{result_id}/",
    }


def _write_config(tmp_path: Path, *, queries: list[dict[str, object]], page_size: int = 20) -> ResolvedConfig:
    path = tmp_path / "collect.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "openverse": {
                    "api_url": "https://api.openverse.org/v1/images/",
                    "user_agent": "thai-spatial-test/0.1",
                    "page_size": page_size,
                    "max_api_interval_seconds": 0.0,
                    "request_timeout": 5.0,
                    "queries": queries,
                }
            }
        ),
        encoding="utf-8",
    )
    return load_config(path)


def _one_query(**overrides: object) -> list[dict[str, object]]:
    query: dict[str, object] = {
        "domain": "general_real",
        "q": "living room",
        "license": "cc0,pdm,by,by-sa",
        "max_results": 5,
    }
    query.update(overrides)
    return [query]


class _PagedFetcher:
    """Serve synthetic result pages and record the URLs the adapter asks for."""

    def __init__(self, *, result_factory=_result) -> None:
        self.urls: list[str] = []
        self._result_factory = result_factory

    def __call__(self, url: str) -> dict[str, object]:
        self.urls.append(url)
        query = parse_qs(urlparse(url).query)
        page = int(query["page"][0])
        page_size = int(query["page_size"][0])
        results = [self._result_factory(f"id-{page}-{index}") for index in range(page_size)]
        return {"result_count": 240, "page": page, "page_size": page_size, "results": results}


def test_candidate_mapping_records_aggregator_verification(tmp_path: Path) -> None:
    fetcher = _PagedFetcher()
    config = _write_config(tmp_path, queries=_one_query(max_results=1))
    adapter = OpenverseAdapter(config, fetch_json=fetcher)
    candidates = list(adapter.iter_candidates(config, LicensePolicy()))
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.source is ImageSource.OPENVERSE
    assert candidate.domain.value == "general_real"
    assert candidate.source_key == "id-1-0"
    assert candidate.source_url == "https://example.org/photos/id-1-0"
    assert candidate.file_url == "https://cdn.example.org/id-1-0.jpg"
    assert candidate.mime == "image/jpeg"
    assert (candidate.width, candidate.height, candidate.bytes) == (1024, 768, 123_456)
    assert candidate.caption == "A living room"
    assert candidate.tags == ["room", "chair"]
    assert candidate.source_query == "living room"
    assert candidate.license.id == "cc-by-4.0"
    assert candidate.license.verification_method is VerificationMethod.AGGREGATOR
    assert candidate.license.decision is LicenseDecision.DENY
    assert "aggregator" in candidate.license.decision_reason
    assert candidate.attribution.author == "Alice"
    assert "Openverse" in candidate.attribution.attribution_text
    assert candidate.source_metadata["openverse_id"] == "id-1-0"
    assert candidate.source_metadata["provider"] == "flickr"
    assert candidate.source_metadata["license_slug"] == "by"
    assert candidate.source_metadata["license_version"] == "4.0"


def test_aggregator_stance_controls_the_decision(tmp_path: Path) -> None:
    fetcher = _PagedFetcher()
    config = _write_config(tmp_path, queries=_one_query(max_results=1))
    adapter = OpenverseAdapter(config, fetch_json=fetcher)
    denying = list(adapter.iter_candidates(config, LicensePolicy()))
    assert denying[0].license.decision is LicenseDecision.DENY

    opted_in = list(adapter.iter_candidates(config, LicensePolicy(aggregator_claims="opt_in")))
    assert opted_in[0].license.decision is LicenseDecision.OPT_IN

    admitted = list(adapter.iter_candidates(config, LicensePolicy(aggregator_claims="opt_in", accept_opt_in=True)))
    assert admitted[0].license.decision is LicenseDecision.OPT_IN
    assert LicensePolicy(aggregator_claims="opt_in", accept_opt_in=True).admits(admitted[0].license.decision)


@pytest.mark.parametrize(
    ("slug", "version", "license_id"),
    [
        ("cc0", "1.0", "cc0-1.0"),
        ("pdm", "1.0", "public-domain"),
        ("by", "4.0", "cc-by-4.0"),
        ("by-sa", "3.0", "cc-by-sa-3.0"),
    ],
)
def test_license_slugs_map_to_canonical_ids(tmp_path: Path, slug: str, version: str, license_id: str) -> None:
    fetcher = _PagedFetcher(
        result_factory=lambda result_id: _result(result_id, license_slug=slug, license_version=version)
    )
    config = _write_config(tmp_path, queries=_one_query(max_results=1))
    adapter = OpenverseAdapter(config, fetch_json=fetcher)
    candidate = next(adapter.iter_candidates(config, LicensePolicy(aggregator_claims="opt_in")))
    assert candidate.license.id == license_id


def test_pagination_honours_max_results_and_depth_cap(tmp_path: Path) -> None:
    bounded = _PagedFetcher()
    config = _write_config(tmp_path, queries=_one_query(max_results=45))
    candidates = list(OpenverseAdapter(config, fetch_json=bounded).iter_candidates(config, LicensePolicy()))
    assert len(candidates) == 45
    assert [int(parse_qs(urlparse(url).query)["page"][0]) for url in bounded.urls] == [1, 2, 3]

    capped = _PagedFetcher()
    capped_config = _write_config(tmp_path, queries=_one_query(max_results=1000))
    capped_candidates = list(
        OpenverseAdapter(capped_config, fetch_json=capped).iter_candidates(capped_config, LicensePolicy())
    )
    assert len(capped_candidates) == ANONYMOUS_MAX_DEPTH
    assert len(capped.urls) == ANONYMOUS_MAX_DEPTH // capped_config.section("openverse")["page_size"]
    assert parse_qs(urlparse(capped.urls[-1]).query)["page"] == [str(len(capped.urls))]


def test_request_url_carries_query_license_and_page_size(tmp_path: Path) -> None:
    fetcher = _PagedFetcher()
    config = _write_config(tmp_path, queries=_one_query(max_results=1), page_size=7)
    list(OpenverseAdapter(config, fetch_json=fetcher).iter_candidates(config, LicensePolicy()))
    query = parse_qs(urlparse(fetcher.urls[0]).query)
    assert query["q"] == ["living room"]
    assert query["license"] == ["cc0,pdm,by,by-sa"]
    assert query["license_type"] == ["commercial,modification"]
    assert query["page_size"] == ["7"]
    assert query["page"] == ["1"]


def test_duplicate_results_across_queries_are_yielded_once(tmp_path: Path) -> None:
    class _RepeatingFetcher:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, url: str) -> dict[str, object]:
            self.calls += 1
            return {"results": [_result("same-id")]}

    queries = _one_query(max_results=1) + _one_query(q="another room", max_results=1)
    config = _write_config(tmp_path, queries=queries)
    candidates = list(
        OpenverseAdapter(config, fetch_json=_RepeatingFetcher()).iter_candidates(config, LicensePolicy())
    )
    assert len(candidates) == 1
    assert candidates[0].source_key == "same-id"


def test_page_size_above_anonymous_limit_fails_loud(tmp_path: Path) -> None:
    config = _write_config(tmp_path, queries=_one_query(), page_size=21)
    with pytest.raises(ValueError, match="page_size"):
        OpenverseAdapter(config)


def test_anonymous_401_is_reported_with_the_remedy(tmp_path: Path) -> None:
    class _RefusingFetcher:
        def __call__(self, url: str) -> dict[str, object]:
            raise DownloadError("http_401", "pagination depth may not exceed 240 for anonymous requests")

    config = _write_config(tmp_path, queries=_one_query(max_results=1))
    adapter = OpenverseAdapter(config, fetch_json=_RefusingFetcher())
    with pytest.raises(RuntimeError, match="anonymous"):
        list(adapter.iter_candidates(config, LicensePolicy()))


def test_unknown_query_keys_fail_loud(tmp_path: Path) -> None:
    config = _write_config(tmp_path, queries=_one_query(page=3))
    with pytest.raises(ValueError, match="unknown key"):
        OpenverseAdapter(config)


def test_source_and_category_filters_reach_the_request_url(tmp_path: Path) -> None:
    fetcher = _PagedFetcher()
    config = _write_config(
        tmp_path,
        queries=_one_query(q="floating market", source="flickr", category="photograph", max_results=1),
    )
    adapter = OpenverseAdapter(config, fetch_json=fetcher)
    list(adapter.iter_candidates(config, LicensePolicy()))
    query = parse_qs(urlparse(fetcher.urls[0]).query)
    assert query["source"] == ["flickr"]
    assert query["category"] == ["photograph"]


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self, *_args: object) -> bytes:
        return self._payload

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False


def test_oauth_token_is_fetched_and_sent_on_requests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from thai_spatial.data.collectors import openverse as openverse_module
    from thai_spatial.data.collectors.download import HostRateLimiter
    from thai_spatial.data.collectors.openverse import OpenverseSettings, _fetch_json_http, _request_token

    monkeypatch.setenv("OPENVERSE_CLIENT_ID", "client-id")
    monkeypatch.setenv("OPENVERSE_CLIENT_SECRET", "client-secret")
    requests: list[object] = []

    def fake_urlopen(request: object, timeout: float = 30.0) -> _FakeResponse:
        requests.append(request)
        url = getattr(request, "full_url", "")
        if url.endswith("auth_tokens/token/"):
            return _FakeResponse(b'{"access_token": "tok-123", "expires_in": 3600}')
        return _FakeResponse(b'{"results": []}')

    monkeypatch.setattr(openverse_module, "_urlopen", fake_urlopen)
    settings = OpenverseSettings.from_config(_write_config(tmp_path, queries=_one_query(max_results=1)))
    token = _request_token(settings)
    assert token == "tok-123"
    assert getattr(requests[0], "data", b"").startswith(b"grant_type=client_credentials")

    _fetch_json_http(
        "https://api.openverse.org/v1/images/?q=market",
        settings=settings,
        limiter=HostRateLimiter(0.0),
        token=token,
    )
    search_request = requests[-1]
    assert search_request.headers.get("Authorization") == "Bearer tok-123"


def test_oauth_is_optional_and_falls_back_to_anonymous(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from thai_spatial.data.collectors.openverse import OpenverseSettings, _request_token

    monkeypatch.delenv("OPENVERSE_CLIENT_ID", raising=False)
    monkeypatch.delenv("OPENVERSE_CLIENT_SECRET", raising=False)
    settings = OpenverseSettings.from_config(_write_config(tmp_path, queries=_one_query(max_results=1)))
    assert _request_token(settings) is None
