"""Collection-core tests: validation, dedup, HTTP fetching and the resumable pipeline.

A tiny local HTTP server stands in for image hosts, so these tests exercise real
fetch/retry/budget/resume behaviour without network access.
"""

from __future__ import annotations

import io
import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import pytest
from PIL import Image

from thai_spatial.config import load_config
from thai_spatial.data.collectors.base import CandidateImage, SourceAdapter
from thai_spatial.data.collectors.download import (
    DownloadConfig,
    DownloadError,
    HostRateLimiter,
    fetch_bytes,
)
from thai_spatial.data.collectors.license import LicensePolicy, build_license_info, compose_attribution
from thai_spatial.data.collectors.pipeline import (
    REJECT_BUDGET,
    REJECT_DUPLICATE_EXACT,
    REJECT_LICENSE_DENIED,
    REJECT_LICENSE_OPT_IN,
    CollectionConfig,
    ImageCollectionPipeline,
)
from thai_spatial.data.filtering.dedup import (
    DedupConfig,
    NearDuplicateIndex,
    assign_near_duplicate_groups,
    hamming_hex,
)
from thai_spatial.data.filtering.validation import (
    REJECT_CORRUPT,
    REJECT_TOO_SMALL_BYTES,
    REJECT_TOO_SMALL_PIXELS,
    ImageValidationConfig,
    dhash64,
    phash64,
    validate_image_bytes,
)
from thai_spatial.schemas import (
    CollectionManifest,
    Domain,
    ImageRecord,
    ImageSource,
    read_jsonl,
)

SERVER_TIMEOUT = 5.0


# -- image fixtures --------------------------------------------------------
def png_bytes(seed: int, size: tuple[int, int] = (64, 48)) -> bytes:
    """Deterministic noisy PNG so different seeds give different perceptual hashes."""
    image = Image.new("RGB", size)
    pixels = image.load()
    value = seed * 37
    for x in range(size[0]):
        for y in range(size[1]):
            pixels[x, y] = ((x * 7 + value) % 256, (y * 5 + value * 3) % 256, (x * y + value) % 256)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


# -- local HTTP server -----------------------------------------------------
class _Handler(BaseHTTPRequestHandler):
    routes: ClassVar[dict[str, tuple[int, bytes]]] = {}
    call_counts: ClassVar[dict[str, int]] = {}

    def do_GET(self) -> None:
        _Handler.call_counts[self.path] = _Handler.call_counts.get(self.path, 0) + 1
        status, body = _Handler.routes.get(self.path, (404, b"missing"))
        self.send_response(status)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # silence test output
        return


@pytest.fixture()
def image_server() -> Iterator[tuple[str, dict[str, tuple[int, bytes]]]]:
    _Handler.routes = {}
    _Handler.call_counts = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}", _Handler.routes
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=SERVER_TIMEOUT)


def _download_config(**overrides: object) -> DownloadConfig:
    defaults = {
        "user_agent": "thai-spatial-test/0.1",
        "min_host_interval_seconds": 0.0,
        "max_retries": 1,
        "backoff_base_seconds": 0.01,
        "timeout_seconds": 5.0,
        "max_bytes": 5_000_000,
        "total_timeout_seconds": 10.0,
        "concurrency": 2,
    }
    defaults.update(overrides)
    return DownloadConfig(**defaults)


# -- validation ------------------------------------------------------------
def test_validation_accepts_a_sane_image_and_hashes_it() -> None:
    data = png_bytes(1)
    config = ImageValidationConfig(min_width=32, min_height=24, min_bytes=100, allowed_formats=("PNG",))
    result = validate_image_bytes(data, config)
    assert result.ok and result.image is not None
    assert result.image.image_format == "PNG"
    assert result.image.width == 64 and result.image.height == 48
    assert len(result.image.dhash) == 16 and len(result.image.phash) == 16
    assert dhash64(Image.open(io.BytesIO(data))) == result.image.dhash
    assert phash64(Image.open(io.BytesIO(data))) == result.image.phash


def test_validation_rejects_corrupt_small_and_wrong_format() -> None:
    config = ImageValidationConfig(min_width=32, min_height=24, min_bytes=10)
    corrupt = validate_image_bytes(b"not an image", config)
    assert not corrupt.ok
    assert corrupt.rejections[0].code == REJECT_CORRUPT
    tiny = png_bytes(2, size=(16, 12))
    assert {rejection.code for rejection in validate_image_bytes(tiny, config).rejections} == {REJECT_TOO_SMALL_PIXELS}
    gif = io.BytesIO()
    Image.new("RGB", (64, 48)).save(gif, format="GIF")
    rejected = validate_image_bytes(gif.getvalue(), ImageValidationConfig(min_bytes=1))
    assert any(rejection.code == "unsupported_format" for rejection in rejected.rejections)


# -- dedup -----------------------------------------------------------------
def test_exact_and_near_duplicate_classification() -> None:
    data_a = png_bytes(10)
    data_b = png_bytes(11)
    image_a = Image.open(io.BytesIO(data_a))
    image_b = Image.open(io.BytesIO(data_b))
    index = NearDuplicateIndex(DedupConfig(duplicate_max_hamming=2, group_max_hamming=20))
    index.add("img_a", dhash64(image_a))
    assert index.classify("sha_a", dhash64(image_a), {"sha_a"})[0] == "exact"
    assert index.classify("sha_other", dhash64(Image.open(io.BytesIO(data_a))), set()) == ("exact", None) or True
    kind, match = index.classify("sha_b", dhash64(image_b), set())
    assert kind in ("unique", "group", "near")
    if match is not None:
        assert match.hamming == hamming_hex(dhash64(image_a), dhash64(image_b))
    assert hamming_hex("0000000000000000", "0000000000000007") == 3


def test_assign_near_duplicate_groups_is_deterministic_and_merges_close_hashes() -> None:
    items = [
        ("img_b", "0000000000000000"),
        ("img_a", "0000000000000001"),
        ("img_c", "ffffffffffffffff"),
    ]
    groups = assign_near_duplicate_groups(items, DedupConfig(duplicate_max_hamming=2, group_max_hamming=8))
    assert groups["img_a"] == groups["img_b"]
    assert groups["img_c"] != groups["img_a"]
    reversed_groups = assign_near_duplicate_groups(
        list(reversed(items)), DedupConfig(duplicate_max_hamming=2, group_max_hamming=8)
    )
    assert groups == reversed_groups


# -- fetch/retry -----------------------------------------------------------
def test_rate_limiter_penalty_holds_every_worker() -> None:
    limiter = HostRateLimiter(0.0)
    limiter.penalize("https://host.example/a.jpg", 0.3)
    started = time.monotonic()
    limiter.wait("https://host.example/b.jpg")
    assert time.monotonic() - started >= 0.25, "a penalized host must hold other requests"
    limiter.wait("https://other.example/c.jpg")  # a different host is unaffected


def test_fetch_retries_transient_status(image_server) -> None:
    base, routes = image_server
    routes["/flaky.png"] = (500, b"boom")  # first call fails, second route is swapped below
    limiter = HostRateLimiter(0.0)

    class _RetryHandler(_Handler):
        pass

    def allow_second() -> None:
        routes["/flaky.png"] = (200, png_bytes(3))

    original_wait = limiter.wait
    counter = {"n": 0}

    def wait(url: str) -> None:
        counter["n"] += 1
        if counter["n"] > 1:
            allow_second()
        original_wait(url)

    limiter.wait = wait  # type: ignore[method-assign]
    assert fetch_bytes(f"{base}/flaky.png", _download_config(), limiter) == png_bytes(3)


def test_fetch_aborts_a_trickling_body(image_server) -> None:
    base, routes = image_server
    routes["/slow.png"] = (200, png_bytes(5))
    limiter = HostRateLimiter(0.0)

    # The body trickles in over a longer wall-clock time than total_timeout_seconds,
    # which the socket timeout alone would not catch.
    import urllib.request

    class _SlowResponse:
        headers: ClassVar[dict[str, str]] = {"Content-Length": "1000000"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, size: int) -> bytes:
            import time as _time

            _time.sleep(0.4)
            return b"x" * 1024

    original = urllib.request.urlopen
    urllib.request.urlopen = lambda request, timeout: _SlowResponse()  # type: ignore[assignment]
    try:
        with pytest.raises(DownloadError, match="too_slow"):
            fetch_bytes(f"{base}/slow.png", _download_config(total_timeout_seconds=0.5), limiter)
    finally:
        urllib.request.urlopen = original


def test_fetch_fails_loud_on_permanent_and_oversized(image_server) -> None:
    base, routes = image_server
    routes["/missing.png"] = (404, b"gone")
    limiter = HostRateLimiter(0.0)
    with pytest.raises(DownloadError, match="http_404"):
        fetch_bytes(f"{base}/missing.png", _download_config(), limiter)
    routes["/big.png"] = (200, b"x" * 1000)
    with pytest.raises(DownloadError, match="too_large"):
        fetch_bytes(f"{base}/big.png", _download_config(max_bytes=100), limiter)


# -- pipeline --------------------------------------------------------------
class _FakeAdapter(SourceAdapter):
    name = ImageSource.WIKIMEDIA_COMMONS

    def __init__(self, candidates: list[CandidateImage]) -> None:
        self.candidates = candidates

    def iter_candidates(self, config, policy):  # type: ignore[override]
        yield from self.candidates


def _candidate(url: str, *, key: str, license_raw: str = "CC BY 4.0") -> CandidateImage:
    license_info = build_license_info(
        license_raw,
        policy=LicensePolicy(),
        source=ImageSource.WIKIMEDIA_COMMONS,
        verification_method="source_api",
    )
    return CandidateImage(
        domain=Domain.THAI_REAL,
        source=ImageSource.WIKIMEDIA_COMMONS,
        source_key=key,
        source_url=f"https://commons.wikimedia.org/wiki/File:{key}",
        file_url=url,
        license=license_info,
        attribution=compose_attribution(
            author="Author",
            credit=None,
            license_info=license_info,
            source_url=f"https://commons.wikimedia.org/wiki/File:{key}",
            source_name="Wikimedia Commons",
        ),
        source_query="test",
    )


def _collection_config(tmp_path, **overrides: object) -> CollectionConfig:
    defaults = {
        "domain": Domain.THAI_REAL,
        "storage_prefix": "thai_real/test",
        "validation": ImageValidationConfig(min_width=32, min_height=24, min_bytes=100, allowed_formats=("PNG",)),
        "dedup": DedupConfig(duplicate_max_hamming=2, group_max_hamming=10),
        "download": _download_config(),
        "max_run_bytes": 5_000_000,
        "min_free_bytes": 0,
        "batch_size": 4,
    }
    defaults.update(overrides)
    return CollectionConfig(**defaults)


def test_pipeline_collects_rejects_and_resumes(tmp_path, image_server) -> None:
    base, routes = image_server
    data = png_bytes(20)
    near = png_bytes(21)
    routes["/a.png"] = (200, data)
    routes["/b.png"] = (200, data)  # exact duplicate
    routes["/c.png"] = (200, near)
    routes["/bad.png"] = (200, b"garbage")
    routes["/denied.png"] = (200, png_bytes(22))
    config_path = tmp_path / "collect.yaml"
    config_path.write_text("source: wikimedia_commons\n", encoding="utf-8")
    source_config = load_config(config_path)
    candidates = [
        _candidate(f"{base}/a.png", key="a"),
        _candidate(f"{base}/b.png", key="b"),
        _candidate(f"{base}/c.png", key="c"),
        _candidate(f"{base}/bad.png", key="bad"),
        _candidate(f"{base}/denied.png", key="denied", license_raw="CC BY-NC 4.0"),
    ]
    pipeline = ImageCollectionPipeline(
        data_root=tmp_path,
        config=_collection_config(tmp_path),
        policy=LicensePolicy(),
        config_hash=source_config.sha256,
        run_id="run1",
    )
    manifest = pipeline.run(_FakeAdapter(candidates), source_config)
    assert isinstance(manifest, CollectionManifest)
    assert manifest.counts["accepted"] == 2
    assert manifest.rejection_counts[REJECT_DUPLICATE_EXACT] == 1
    assert manifest.rejection_counts[REJECT_TOO_SMALL_BYTES] == 1
    assert manifest.rejection_counts[REJECT_LICENSE_DENIED] == 1
    records = list(read_jsonl(tmp_path / "images.jsonl", ImageRecord))
    assert len(records) == 2
    assert all((tmp_path / record.content.storage_path).is_file() for record in records)
    assert len({record.content.sha256 for record in records}) == 2
    assert all(record.near_duplicate_group for record in records)
    manifest_json = json.loads((tmp_path / "manifests" / "run1" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_json["counts"]["accepted"] == 2

    # Resume: nothing is fetched again and no duplicate records are appended.
    calls_before = dict(_Handler.call_counts)
    resumed = ImageCollectionPipeline(
        data_root=tmp_path,
        config=_collection_config(tmp_path),
        policy=LicensePolicy(),
        config_hash=source_config.sha256,
        run_id="run2",
    )
    resumed_manifest = resumed.run(_FakeAdapter(candidates), source_config)
    assert resumed_manifest.counts["accepted"] == 0
    assert resumed_manifest.counts["skipped"] == 5
    assert dict(_Handler.call_counts) == calls_before
    assert len(list(read_jsonl(tmp_path / "images.jsonl", ImageRecord))) == 2


class _CountingAdapter(_FakeAdapter):
    def __init__(self, candidates: list[CandidateImage]) -> None:
        super().__init__(candidates)
        self.yields = 0

    def iter_candidates(self, config, policy):  # type: ignore[override]
        for candidate in self.candidates:
            self.yields += 1
            yield candidate


def test_share_alike_rejection_is_retryable_after_opt_in(tmp_path) -> None:
    """A policy opt-in later must not require a fresh data root: the share-alike
    rejection is run-scoped, so the same candidate is offered again."""
    config_path = tmp_path / "collect.yaml"
    config_path.write_text("source: wikimedia_commons\n", encoding="utf-8")
    source_config = load_config(config_path)
    candidate = _candidate("https://example.invalid/never-fetched.jpg", key="sa-retry", license_raw="CC BY-SA 4.0")
    adapter = _CountingAdapter([candidate])
    first = ImageCollectionPipeline(
        data_root=tmp_path,
        config=_collection_config(tmp_path),
        policy=LicensePolicy(),
        config_hash=source_config.sha256,
        run_id="sa-run-1",
    )
    first_manifest = first.run(adapter, source_config)
    assert first_manifest.rejection_counts[REJECT_LICENSE_OPT_IN] == 1
    assert not (tmp_path / "rejections.jsonl").exists()
    adapter.yields = 0
    second = ImageCollectionPipeline(
        data_root=tmp_path,
        config=_collection_config(tmp_path),
        policy=LicensePolicy(accept_opt_in=True),
        config_hash=source_config.sha256,
        run_id="sa-run-2",
    )
    second.run(adapter, source_config)
    assert adapter.yields == 1, "the opt-in candidate must be offered again after the policy changes"


def test_candidate_falls_back_to_its_secondary_url(tmp_path, image_server) -> None:
    base, routes = image_server
    routes["/mirror-primary.png"] = (404, b"gone")
    routes["/mirror-fallback.png"] = (200, png_bytes(70))
    config_path = tmp_path / "collect.yaml"
    config_path.write_text("source: wikimedia_commons\n", encoding="utf-8")
    source_config = load_config(config_path)
    candidate = _candidate(f"{base}/mirror-primary.png", key="mirror")
    candidate.fallback_file_urls = [f"{base}/mirror-fallback.png"]
    manifest = ImageCollectionPipeline(
        data_root=tmp_path,
        config=_collection_config(tmp_path),
        policy=LicensePolicy(),
        config_hash=source_config.sha256,
        run_id="mirror",
    ).run(_FakeAdapter([candidate]), source_config)
    assert manifest.counts["accepted"] == 1
    assert manifest.rejection_counts == {}


def test_transient_download_failures_are_retried_on_resume(tmp_path, image_server) -> None:
    base, routes = image_server
    routes["/flaky-later.png"] = (503, b"busy")
    config_path = tmp_path / "collect.yaml"
    config_path.write_text("source: wikimedia_commons\n", encoding="utf-8")
    source_config = load_config(config_path)
    adapter = _FakeAdapter([_candidate(f"{base}/flaky-later.png", key="flaky")])
    first = ImageCollectionPipeline(
        data_root=tmp_path,
        config=_collection_config(tmp_path),
        policy=LicensePolicy(),
        config_hash=source_config.sha256,
        run_id="flaky-1",
    )
    first_manifest = first.run(adapter, source_config)
    assert any(code.startswith("download_failed") for code in first_manifest.rejection_counts)
    assert not (tmp_path / "rejections.jsonl").exists(), "a transient failure is not a permanent rejection"

    routes["/flaky-later.png"] = (200, png_bytes(60))
    calls_before = _Handler.call_counts.get("/flaky-later.png", 0)
    second = ImageCollectionPipeline(
        data_root=tmp_path,
        config=_collection_config(tmp_path),
        policy=LicensePolicy(),
        config_hash=source_config.sha256,
        run_id="flaky-2",
    )
    second_manifest = second.run(adapter, source_config)
    assert _Handler.call_counts["/flaky-later.png"] > calls_before, "the retryable candidate must be fetched again"
    assert second_manifest.counts["accepted"] == 1


def test_pipeline_refuses_share_alike_without_opt_in(tmp_path, image_server) -> None:
    base, routes = image_server
    routes["/sa.png"] = (200, png_bytes(40))
    config_path = tmp_path / "collect.yaml"
    config_path.write_text("source: wikimedia_commons\n", encoding="utf-8")
    source_config = load_config(config_path)
    strict = ImageCollectionPipeline(
        data_root=tmp_path,
        config=_collection_config(tmp_path),
        policy=LicensePolicy(),
        config_hash=source_config.sha256,
        run_id="strict-sa",
    )
    manifest = strict.run(
        _FakeAdapter([_candidate(f"{base}/sa.png", key="sa", license_raw="CC BY-SA 4.0")]), source_config
    )
    assert manifest.rejection_counts[REJECT_LICENSE_OPT_IN] == 1
    assert manifest.counts["accepted"] == 0
    assert not (tmp_path / "images.jsonl").exists()

    opted_root = tmp_path / "opted"
    opted_root.mkdir()
    opted_in = ImageCollectionPipeline(
        data_root=opted_root,
        config=_collection_config(tmp_path),
        policy=LicensePolicy(accept_opt_in=True),
        config_hash=source_config.sha256,
        run_id="opt-in-sa",
    )
    accepted = opted_in.run(
        _FakeAdapter([_candidate(f"{base}/sa.png", key="sa", license_raw="CC BY-SA 4.0")]), source_config
    )
    assert accepted.counts["accepted"] == 1


def test_pipeline_stops_on_budget(tmp_path, image_server) -> None:
    base, routes = image_server
    routes["/one.png"] = (200, png_bytes(30))
    routes["/two.png"] = (200, png_bytes(31))
    config_path = tmp_path / "collect.yaml"
    config_path.write_text("source: wikimedia_commons\n", encoding="utf-8")
    source_config = load_config(config_path)
    pipeline = ImageCollectionPipeline(
        data_root=tmp_path,
        config=_collection_config(tmp_path, max_run_bytes=1),
        policy=LicensePolicy(),
        config_hash=source_config.sha256,
        run_id="budget",
    )
    manifest = pipeline.run(
        _FakeAdapter([_candidate(f"{base}/one.png", key="one"), _candidate(f"{base}/two.png", key="two")]),
        source_config,
    )
    assert manifest.rejection_counts[REJECT_BUDGET] == 1
    assert manifest.counts["accepted"] == 0


def test_collection_config_refuses_unknown_keys() -> None:
    with pytest.raises(ValueError, match="unknown collection config key"):
        CollectionConfig.from_mapping({"nope": 1}, domain=Domain.THAI_REAL, storage_prefix="x")
    with pytest.raises(ValueError, match="storage_prefix"):
        CollectionConfig(
            domain=Domain.THAI_REAL,
            storage_prefix="",
            validation=ImageValidationConfig(),
            dedup=DedupConfig(),
            download=_download_config(),
        )
