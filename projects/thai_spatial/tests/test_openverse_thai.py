"""Thai Openverse expansion tests: query grid, evidence, budget, checkpoint, dedupe.

Search pages come from an injected fetcher and image bytes from a local HTTP server,
so pagination, provenance enrichment, request budget stops, checkpoint resume and the
written artifacts are exercised without touching the Openverse API.
"""

from __future__ import annotations

import io
import json
import threading
import urllib.error
from collections.abc import Iterator, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import parse_qs, urlparse

import pytest
import yaml
from PIL import Image

from thai_spatial.config import ResolvedConfig, load_config
from thai_spatial.data.collectors.download import DownloadConfig, HostRateLimiter
from thai_spatial.data.collectors.license import LicensePolicy
from thai_spatial.data.collectors.openverse import OpenverseQuery, OpenverseSettings
from thai_spatial.data.collectors.openverse_thai import (
    THAI_LOCATIONS,
    OpenverseThailandAdapter,
    RequestBudget,
    RequestBudgetExhausted,
    build_openverse_config,
    build_thai_queries,
    describe_openverse_plan,
    fetch_json_http,
    query_unit_key,
)
from thai_spatial.data.collectors.pipeline import CollectionConfig
from thai_spatial.data.collectors.wikimedia_expansion import (
    AcquisitionPipeline,
    PlanCheckpoint,
    load_existing_records,
)
from thai_spatial.data.filtering.dedup import DedupConfig
from thai_spatial.data.filtering.validation import ImageValidationConfig
from thai_spatial.schemas import Domain, ImageRecord, ImageSource, LicenseDecision, read_jsonl

USER_AGENT = "thai-spatial-test/0.1 (Halo Competition tests; contact: test@example.org)"
OPTED_IN = LicensePolicy(aggregator_claims="opt_in", accept_opt_in=True)


# -- fixtures ------------------------------------------------------------
def _base_config(tmp_path: Path) -> ResolvedConfig:
    path = tmp_path / "openverse.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "openverse": {
                    "api_url": "https://api.openverse.org/v1/images/",
                    "user_agent": USER_AGENT,
                    "page_size": 20,
                    "max_api_interval_seconds": 0.0,
                    "request_timeout": 5.0,
                    "queries": [],
                }
            }
        ),
        encoding="utf-8",
    )
    return load_config(path)


def _config(tmp_path: Path, queries: tuple[OpenverseQuery, ...]) -> ResolvedConfig:
    return build_openverse_config(_base_config(tmp_path), queries)


def _one_query(**overrides: Any) -> OpenverseQuery:
    values: dict[str, Any] = {"q": "Bangkok street", "domain": Domain.THAI_REAL, "max_results": 3}
    values.update(overrides)
    return OpenverseQuery(**values)


def _result(
    result_id: str,
    *,
    title: str = "Bangkok market",
    tags: tuple[str, ...] = ("bangkok",),
    license_slug: str = "by",
    license_version: str = "4.0",
    url: str = "https://cdn.example.org/image.jpg",
    source: str = "flickr",
) -> dict[str, object]:
    return {
        "id": result_id,
        "title": title,
        "creator": "Alice",
        "license": license_slug,
        "license_version": license_version,
        "license_url": f"https://creativecommons.org/licenses/{license_slug}/{license_version}/",
        "foreign_landing_url": f"https://www.flickr.com/photos/alice/{result_id}",
        "url": url,
        "thumbnail": f"https://cdn.example.org/thumb/{result_id}.jpg",
        "width": 1024,
        "height": 768,
        "filesize": 123_456,
        "filetype": "jpg",
        "attribution": f'"{title}" by Alice is licensed under a Creative Commons license',
        "source": source,
        "tags": [{"name": tag} for tag in tags],
        "detail_url": f"https://api.openverse.org/v1/images/{result_id}/",
    }


class FakeOpenverseFetcher:
    """Serve recorded result pages per query, counting the URLs it was asked for."""

    def __init__(self, pages: Mapping[str, list[list[dict[str, object]]] | Exception]) -> None:
        self.pages = dict(pages)
        self.urls: list[str] = []

    def __call__(self, url: str) -> dict[str, Any]:
        self.urls.append(url)
        parsed = urlparse(url)
        query = parse_qs(parsed.query)
        text = query["q"][0]
        page = int(query["page"][0])
        page_size = int(query["page_size"][0])
        fixture = self.pages[text]
        if isinstance(fixture, Exception):
            raise fixture
        results = fixture[page - 1] if page <= len(fixture) else []
        return {"result_count": 240, "page": page, "page_size": page_size, "results": results}


def _collection_config() -> CollectionConfig:
    return CollectionConfig(
        domain=Domain.THAI_REAL,
        storage_prefix="thai_real/openverse",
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


# -- query grid and plan -------------------------------------------------
def test_thai_query_grid_is_unique_and_uses_thai_terms(tmp_path: Path) -> None:
    queries = build_thai_queries(locations=("Bangkok", "Chiang Mai"), include_thailand=False)

    assert len(queries) == 2 * (10 + 4)
    assert len({query.q for query in queries}) == len(queries)
    assert all(query.domain is Domain.THAI_REAL for query in queries)
    assert all(query.q.startswith(("Bangkok ", "Chiang Mai ")) for query in queries)
    assert any("ตลาด" in query.q for query in queries)
    assert all(query.license_filter == "cc0,pdm,by,by-sa" for query in queries)
    with pytest.raises(ValueError, match="within \\[1, 240\\]"):
        build_thai_queries(max_results=241)


def test_openverse_config_replaces_queries_and_describes_the_plan(tmp_path: Path) -> None:
    config = _config(tmp_path, (_one_query(), _one_query(q="Chiang Mai temple", max_results=40)))
    settings = OpenverseSettings.from_config(config)
    plan = describe_openverse_plan(config)

    assert len(settings.queries) == 2
    assert plan["queries"] == 2
    assert plan["estimated_requests"] == 1 + 2
    assert plan["max_results"] == 43


def test_default_query_grid_covers_every_locality() -> None:
    queries = build_thai_queries()
    assert len({query.q for query in queries}) == len(queries)
    for location in THAI_LOCATIONS:
        assert any(query.q.startswith(f"{location} ") for query in queries)
    assert any(query.q.startswith("Thailand ") for query in queries)
    assert query_unit_key(queries[0]).startswith("openverse:")


# -- provenance enrichment ----------------------------------------------
def test_adapter_records_place_name_and_flickr_provenance(tmp_path: Path) -> None:
    query = _one_query(max_results=3)
    config = _config(tmp_path, (query,))
    fetcher = FakeOpenverseFetcher(
        {
            query.q: [
                [
                    _result("place-id", title="Bangkok street scene", tags=("bangkok",)),
                    _result("script-id", title="ตลาดนัด", tags=()),
                    _result("plain-id", title="market stall", tags=("food",)),
                ]
            ]
        }
    )
    telemetry: dict[str, Any] = {}
    adapter = OpenverseThailandAdapter(config, fetch_json=fetcher, telemetry=telemetry, min_evidence="place")

    candidates = list(adapter.iter_candidates(config, OPTED_IN))

    assert [candidate.source_key for candidate in candidates] == ["place-id", "script-id"]
    place, script = candidates
    assert place.thai_relevance is not None
    assert place.thai_relevance.label == "thai"
    assert any("Thai place name" in line for line in place.thai_relevance.evidence)
    assert any("Bangkok street" in line for line in place.thai_relevance.evidence)
    assert place.source_metadata["provenance_evidence"] == "thai_place_name"
    assert place.source_metadata["flickr_photo_url"] == "https://www.flickr.com/photos/alice/place-id"
    assert "Openverse" in place.attribution.attribution_text
    assert place.license.id == "cc-by-4.0"
    assert place.license.decision is LicenseDecision.OPT_IN
    assert script.source_metadata["provenance_evidence"] == "thai_script"
    assert telemetry["rejected_insufficient_evidence"] == 1
    assert telemetry["requests_used"] == 1


def test_wikimedia_rehosted_results_are_skipped(tmp_path: Path) -> None:
    query = _one_query(q="Bangkok temple", max_results=2)
    config = _config(tmp_path, (query,))
    fetcher = FakeOpenverseFetcher(
        {
            query.q: [
                [
                    _result("flickr-id", title="Bangkok temple", url="https://live.staticflickr.com/1.jpg"),
                    _result(
                        "commons-id",
                        title="Bangkok temple",
                        url="https://upload.wikimedia.org/wikipedia/commons/a/ab/Temple.jpg",
                    ),
                ]
            ]
        }
    )
    telemetry: dict[str, Any] = {}
    adapter = OpenverseThailandAdapter(config, fetch_json=fetcher, telemetry=telemetry)

    candidates = list(adapter.iter_candidates(config, OPTED_IN))

    assert [candidate.source_key for candidate in candidates] == ["flickr-id"]
    assert telemetry["rejected_wikimedia_rehosted"] == 1


def test_min_evidence_query_accepts_query_only_results(tmp_path: Path) -> None:
    query = _one_query(q="Bangkok street", max_results=1)
    config = _config(tmp_path, (query,))
    fetcher = FakeOpenverseFetcher({query.q: [[_result("plain-id", title="market stall", tags=("food",))]]})
    adapter = OpenverseThailandAdapter(config, fetch_json=fetcher, min_evidence="query")

    candidates = list(adapter.iter_candidates(config, OPTED_IN))

    assert len(candidates) == 1
    assert candidates[0].source_metadata["provenance_evidence"] == "query_only"
    assert candidates[0].thai_relevance is not None
    assert candidates[0].thai_relevance.label == "thai"


# -- checkpoint and request budget --------------------------------------
def test_adapter_resumes_at_next_query_after_a_failure(tmp_path: Path) -> None:
    first = _one_query(q="Bangkok street")
    second = _one_query(q="Chiang Mai temple")
    config = _config(tmp_path, (first, second))
    checkpoint = PlanCheckpoint(tmp_path / "checkpoint.jsonl")
    first_fetcher = FakeOpenverseFetcher(
        {
            first.q: [[_result("first-id", title="Bangkok market")]],
            second.q: RuntimeError("Openverse returned HTTP 429"),
        }
    )
    telemetry: dict[str, Any] = {}
    adapter = OpenverseThailandAdapter(config, fetch_json=first_fetcher, checkpoint=checkpoint, telemetry=telemetry)
    assert [candidate.source_key for candidate in adapter.iter_candidates(config, OPTED_IN)] == ["first-id"]
    assert checkpoint.is_done(query_unit_key(first))
    assert not checkpoint.is_done(query_unit_key(second))
    assert telemetry["query_failures"] == 1

    resumed_fetcher = FakeOpenverseFetcher(
        {
            first.q: AssertionError("completed query must not be refetched"),
            second.q: [[_result("second-id", title="Chiang Mai temple")]],
        }
    )
    resumed = OpenverseThailandAdapter(
        config, fetch_json=resumed_fetcher, checkpoint=PlanCheckpoint(tmp_path / "checkpoint.jsonl")
    )
    assert [candidate.source_key for candidate in resumed.iter_candidates(config, OPTED_IN)] == ["second-id"]
    assert all("Bangkok+street" not in url for url in resumed_fetcher.urls)


def test_request_budget_stops_between_pages_and_leaves_query_pending(tmp_path: Path) -> None:
    query = _one_query(q="Bangkok market", max_results=25)
    config = _config(tmp_path, (query,))
    results = [_result(f"budget-{index}", title="Bangkok market") for index in range(20)]
    fetcher = FakeOpenverseFetcher({query.q: [results, [_result("budget-page-2", title="Bangkok market")]]})
    checkpoint = PlanCheckpoint(tmp_path / "checkpoint.jsonl")
    telemetry: dict[str, Any] = {}
    adapter = OpenverseThailandAdapter(
        config,
        fetch_json=fetcher,
        checkpoint=checkpoint,
        telemetry=telemetry,
        max_requests=1,
    )

    candidates = list(adapter.iter_candidates(config, OPTED_IN))

    assert len(candidates) == 20
    assert telemetry["stopped"] == "request_budget_exhausted"
    assert telemetry["requests_used"] == 1
    assert not checkpoint.is_done(query_unit_key(query))


def test_request_budget_refuses_requests_past_the_limit() -> None:
    budget = RequestBudget(limit=2)
    budget.consume("https://api.openverse.org/v1/images/?q=a")
    budget.consume("https://api.openverse.org/v1/images/?q=b")
    assert budget.exhausted
    assert budget.used == 2
    with pytest.raises(RequestBudgetExhausted):
        budget.consume("https://api.openverse.org/v1/images/?q=c")


# -- HTTP transport ------------------------------------------------------
class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def read(self, _size: int | None = None) -> bytes:
        return self.payload

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_fetch_json_http_retries_429_then_succeeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = OpenverseSettings.from_config(_config(tmp_path, (_one_query(),)))
    sleeps: list[float] = []
    monkeypatch.setattr("thai_spatial.data.collectors.openverse_thai.time.sleep", sleeps.append)
    throttled = urllib.error.HTTPError(
        "https://api.openverse.org", 429, "Too Many Requests", {"Retry-After": "3"}, io.BytesIO(b"")
    )
    responses: list[Any] = [throttled, _FakeResponse(b'{"results": []}')]

    def fake_urlopen(*args: object, **kwargs: object) -> Any:
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr("thai_spatial.data.collectors.openverse_thai.urllib.request.urlopen", fake_urlopen)

    data = fetch_json_http(
        "https://api.openverse.org/v1/images/?q=Bangkok+street",
        settings=settings,
        limiter=HostRateLimiter(0.0),
    )

    assert data == {"results": []}
    # The retry sleeps the Retry-After window, and the rate limiter then waits out the
    # penalty it recorded for the throttled host.
    assert sleeps[0] == 3.0
    assert abs(sleeps[1] - 3.0) < 0.1


def test_fetch_json_http_rejects_an_unexpected_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = OpenverseSettings.from_config(_config(tmp_path, (_one_query(),)))
    monkeypatch.setattr(
        "thai_spatial.data.collectors.openverse_thai.urllib.request.urlopen",
        lambda *args, **kwargs: _FakeResponse(b'{"detail": "nope"}'),
    )
    with pytest.raises(RuntimeError, match="unexpected payload"):
        fetch_json_http(
            "https://api.openverse.org/v1/images/?q=Bangkok+street",
            settings=settings,
            limiter=HostRateLimiter(0.0),
        )


# -- end to end through the acquisition pipeline ------------------------
def test_openverse_pipeline_writes_artifacts_and_dedupes(
    tmp_path: Path, image_server: tuple[str, dict[str, bytes]]
) -> None:
    base, routes = image_server
    png_new = _png_bytes(1)
    png_other = _png_bytes(2)
    routes["/a.png"] = png_new
    routes["/b.png"] = png_new  # same bytes as A under a different Openverse id
    routes["/c.png"] = png_other
    routes["/nc.png"] = _png_bytes(3)

    query = _one_query(q="Bangkok street", max_results=4)
    config = _config(tmp_path, (query,))
    fetcher = FakeOpenverseFetcher(
        {
            query.q: [
                [
                    _result("a-id", title="Bangkok market", url=f"{base}/a.png"),
                    _result("b-id", title="Bangkok market view", url=f"{base}/b.png"),
                    _result("c-id", title="Bangkok street", url=f"{base}/c.png"),
                    _result("nc-id", title="Bangkok market", url=f"{base}/nc.png", license_slug="by-nc"),
                ]
            ]
        }
    )
    root = tmp_path / "openverse"
    telemetry: dict[str, Any] = {}
    pipeline = AcquisitionPipeline(
        data_root=root,
        config=_collection_config(),
        policy=OPTED_IN,
        config_hash=config.sha256,
        run_id="openverse-e2e",
        source="openverse",
        telemetry=telemetry,
    )
    adapter = OpenverseThailandAdapter(config, fetch_json=fetcher, telemetry=telemetry)

    manifest = pipeline.run(adapter, config)

    records = list(read_jsonl(root / "images.jsonl", ImageRecord))
    assert {record.source_key for record in records} == {"a-id", "c-id"}
    assert all(record.source is ImageSource.OPENVERSE for record in records)
    assert all("Openverse" in record.attribution.attribution_text for record in records)
    rejects = [json.loads(line) for line in (root / "rejects.jsonl").read_text().splitlines()]
    codes = {row["candidate_id"]: row["code"] for row in rejects}
    assert codes["openverse:b-id"] == "duplicate_exact"
    assert codes["openverse:nc-id"] == "license_denied"
    stats = json.loads((root / "stats.json").read_text(encoding="utf-8"))
    assert stats["counts"]["accepted_total_unique"] == 2
    assert stats["licenses"] == {"cc-by-4.0": 2}
    assert stats["rejections"]["duplicate_exact"] == 1
    assert stats["rejections"]["license_denied"] == 1
    assert stats["thai_evidence"]["thai_place_name"] == 2
    assert stats["discovery"]["requests_used"] == 1
    assert manifest.counts["accepted"] == 2


def test_known_openverse_ids_are_skipped_before_download(
    tmp_path: Path, image_server: tuple[str, dict[str, bytes]]
) -> None:
    base, routes = image_server
    routes["/known.png"] = _png_bytes(5)
    query = _one_query(q="Bangkok street", max_results=1)
    config = _config(tmp_path, (query,))
    fetcher = FakeOpenverseFetcher({query.q: [[_result("known-id", title="Bangkok market", url=f"{base}/known.png")]]})
    canonical = tmp_path / "canonical"
    canonical.mkdir()
    known = _known_record("known-id")
    (canonical / "images.jsonl").write_text(json.dumps(known.to_dict()) + "\n", encoding="utf-8")
    known_records = load_existing_records([canonical])
    telemetry: dict[str, Any] = {}
    adapter = OpenverseThailandAdapter(
        config,
        fetch_json=fetcher,
        known_ids={f"openverse:{record.source_key}" for record in known_records},
        telemetry=telemetry,
    )

    candidates = list(adapter.iter_candidates(config, OPTED_IN))

    assert candidates == []
    assert telemetry["skipped_known"] == 1
    assert len(fetcher.urls) == 1


def _known_record(source_key: str) -> ImageRecord:
    from tests.support import make_attribution, make_content, make_license, make_provenance

    return ImageRecord(
        image_id="img_" + "c" * 16,
        domain=Domain.THAI_REAL,
        source=ImageSource.OPENVERSE,
        source_key=source_key,
        source_url="https://www.flickr.com/photos/alice/known",
        file_url="https://cdn.example.org/known.jpg",
        license=make_license(),
        attribution=make_attribution(),
        content=make_content(),
        provenance=make_provenance(),
    )
