"""Wikimedia Commons expansion tests: plan building, checkpointed GeoSearch, dedupe.

Every Commons API call goes through an injected fake client and every image download
through a local HTTP server, so discovery cells, splitting, known-title filtering,
external-dataset dedupe and the written artifacts are exercised without a network
call.
"""

from __future__ import annotations

import io
import json
import shutil
import threading
from collections.abc import Iterator, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest
import yaml
from PIL import Image

from tests.support import make_image_record
from thai_spatial.config import ResolvedConfig, load_config
from thai_spatial.data.collectors.download import DownloadConfig
from thai_spatial.data.collectors.license import LicensePolicy
from thai_spatial.data.collectors.pipeline import CollectionConfig
from thai_spatial.data.collectors.wikimedia import (
    THAI_PLACE_MARKERS,
    WikimediaApiError,
    _split_geo_cell,
    parse_wikimedia_settings,
)
from thai_spatial.data.collectors.wikimedia_expansion import (
    CATEGORY_EXPANSION_ROOTS,
    CITY_GEO_REGIONS,
    DEEPCAT_EXPANSION_QUERIES,
    AcquisitionPipeline,
    PlanCheckpoint,
    WikimediaExpansionAdapter,
    build_expansion_config,
    build_expansion_section,
    describe_expansion_plan,
    geo_cells,
    geo_unit_key,
    known_source_keys,
    load_existing_records,
    thai_evidence_tier,
)
from thai_spatial.data.filtering.dedup import DedupConfig
from thai_spatial.data.filtering.validation import ImageValidationConfig
from thai_spatial.schemas import Domain, GeoInfo, ImageRecord, ImageSource, ThaiRelevance, read_jsonl

API_URL = "https://commons.example.org/w/api.php"
USER_AGENT = "thai-spatial-test/0.1 (Halo Competition tests; contact: test@example.org)"


# -- fixtures ------------------------------------------------------------
def _wikimedia_config(
    tmp_path: Path,
    *,
    geo_grids: list[dict[str, Any]] | None = None,
    queries: list[dict[str, Any]] | None = None,
    category_roots: list[dict[str, Any]] | None = None,
) -> ResolvedConfig:
    section: dict[str, Any] = {
        "api_url": API_URL,
        "user_agent": USER_AGENT,
        "min_api_interval_seconds": 0.0,
        "thumb_width": 1280,
        "request_timeout": 5.0,
        "verify_ssl": True,
        "queries": queries or [],
        "category_roots": category_roots or [],
        "geo_grids": geo_grids or [],
    }
    path = tmp_path / "wikimedia.yaml"
    path.write_text(yaml.safe_dump({"wikimedia": section}), encoding="utf-8")
    return load_config(path)


def _grid(
    regions: list[tuple[float, float, float, float]],
    *,
    cell: float = 0.1,
    max_cells: int = 50,
    max_results: int = 500,
    depth: int = 2,
    interval: float = 0.0,
) -> dict[str, Any]:
    return {
        "domain": "thai_real",
        "regions": [
            {"south": south, "west": west, "north": north, "east": east} for south, west, north, east in regions
        ],
        "cell_degrees": cell,
        "max_cells": max_cells,
        "max_results": max_results,
        "max_split_depth": depth,
        "api_interval_seconds": interval,
    }


def _bbox(cell: tuple[float, float, float, float, int]) -> str:
    south, west, north, east, _depth = cell
    return f"{north:.6f}|{west:.6f}|{south:.6f}|{east:.6f}"


def _entry(value: str) -> dict[str, str]:
    return {"value": value}


def _page(
    title: str,
    *,
    thumb_url: str,
    license_code: str = "cc-by-4.0",
    license_short: str = "CC BY 4.0",
    latitude: str | None = None,
    longitude: str | None = None,
    description: str | None = None,
    categories: str = "Markets in Thailand",
) -> dict[str, Any]:
    extmetadata: dict[str, Any] = {
        "License": _entry(license_code),
        "LicenseShortName": _entry(license_short),
        "Artist": _entry("Alice"),
        "Credit": _entry("Own work"),
        "ImageDescription": _entry(description or title),
        "ObjectName": _entry(title),
        "Categories": _entry(categories),
    }
    if latitude is not None and longitude is not None:
        extmetadata["GPSLatitude"] = _entry(latitude)
        extmetadata["GPSLongitude"] = _entry(longitude)
    return {
        "title": title,
        "pageid": 1,
        "imageinfo": [
            {
                "url": "https://upload.example.org/original.jpg",
                "descriptionurl": "https://commons.example.org/wiki/" + title.replace(" ", "_"),
                "width": 1600,
                "height": 1200,
                "size": 500_000,
                "mime": "image/jpeg",
                "sha1": "0" * 40,
                "thumburl": thumb_url,
                "thumbwidth": 1280,
                "thumbheight": 960,
                "extmetadata": extmetadata,
            }
        ],
    }


class FakeWikimediaClient:
    """Answers GeoSearch and imageinfo calls from recorded fixtures, counting calls."""

    def __init__(self) -> None:
        self.geosearch: dict[str, list[dict[str, Any]]] = {}
        self.errors: dict[str, Exception] = {}
        self.pages: dict[str, dict[str, Any]] = {}
        self.geosearch_calls: list[str] = []
        self.imageinfo_calls: list[list[str]] = []

    def get_json(self, params: Mapping[str, Any]) -> dict[str, Any]:
        if params.get("list") == "geosearch":
            bbox = str(params["gsbbox"])
            self.geosearch_calls.append(bbox)
            if bbox in self.errors:
                raise self.errors[bbox]
            return {"batchcomplete": "", "query": {"geosearch": self.geosearch.get(bbox, [])}}
        if params.get("prop") == "imageinfo":
            titles = str(params["titles"]).split("|")
            self.imageinfo_calls.append(titles)
            pages = {}
            for index, title in enumerate(titles):
                page = self.pages.get(title)
                pages[str(index)] = page if page is not None else {"title": title, "missing": ""}
            return {"query": {"pages": pages}}
        raise AssertionError(f"unexpected Commons API parameters: {params}")


def _collection_config() -> CollectionConfig:
    return CollectionConfig(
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


# -- plan building -------------------------------------------------------
def test_expansion_plan_keeps_config_regions_and_adds_priority_grid(tmp_path: Path) -> None:
    config = _wikimedia_config(tmp_path, geo_grids=[_grid([(17.0, 97.3, 17.3, 97.6)], max_cells=40)])
    expanded = build_expansion_config(config, mode="all", max_cells=7, cell_degrees=0.1)
    plan = describe_expansion_plan(expanded)

    assert len(plan["searches"]) == len(DEEPCAT_EXPANSION_QUERIES)
    assert plan["category_roots"] == [root[0] for root in CATEGORY_EXPANSION_ROOTS]
    assert len(plan["geo_grids"]) == 2
    priority_cells = geo_cells([region[1:] for region in CITY_GEO_REGIONS], 0.1)
    assert plan["geo_grids"][0]["cells"] == len(priority_cells)
    assert plan["geo_grids"][0]["max_cells_this_run"] == 7
    settings = parse_wikimedia_settings(expanded.section("wikimedia"))
    assert settings.geo_grids[1].regions == ((17.0, 97.3, 17.3, 97.6),)
    assert settings.geo_grids[1].max_cells == 7
    assert plan["planned_units"] == 7 + min(9, 7) + len(DEEPCAT_EXPANSION_QUERIES) + len(CATEGORY_EXPANSION_ROOTS)


def test_expansion_plan_modes_drop_unrequested_units(tmp_path: Path) -> None:
    config = _wikimedia_config(tmp_path, geo_grids=[_grid([(13.7, 100.4, 13.8, 100.5)])])
    geo_only = describe_expansion_plan(build_expansion_config(config, mode="geo"))
    assert geo_only["searches"] == []
    assert geo_only["category_roots"] == []
    assert len(geo_only["geo_grids"]) == 2

    category_only = describe_expansion_plan(build_expansion_config(config, mode="category"))
    assert category_only["geo_grids"] == []
    assert len(category_only["searches"]) == len(DEEPCAT_EXPANSION_QUERIES)


def test_geo_cells_tile_a_region_and_have_stable_keys() -> None:
    cells = geo_cells([(13.7, 100.4, 13.9, 100.7)], 0.1)
    assert len(cells) == 6
    assert len({geo_unit_key(cell) for cell in cells}) == 6
    area = sum((north - south) * (east - west) for south, west, north, east, _depth in cells)
    assert area == pytest.approx(0.2 * 0.3)
    assert all(depth == 0 for *_box, depth in cells)


def test_expansion_section_refuses_unknown_mode(tmp_path: Path) -> None:
    config = _wikimedia_config(tmp_path)
    with pytest.raises(ValueError, match="plan mode"):
        build_expansion_section(config.section("wikimedia"), mode="everything")


# -- checkpoint and canonical dedupe ------------------------------------
def test_checkpoint_roundtrip_and_repeated_mark(tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.jsonl"
    checkpoint = PlanCheckpoint(path)
    checkpoint.mark("geo:1,d0")
    checkpoint.mark("geo:1,d0")
    checkpoint.mark("search:markets")

    reloaded = PlanCheckpoint(path)
    assert reloaded.is_done("geo:1,d0")
    assert reloaded.is_done("search:markets")
    assert not reloaded.is_done("geo:2,d0")
    assert reloaded.completed == 2
    assert reloaded.last_completed == "search:markets"


def test_load_existing_records_reads_each_image_once(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    record = make_image_record(image_id="img_" + "a" * 16)
    (first / "images.jsonl").write_text(json.dumps(record.to_dict()) + "\n", encoding="utf-8")
    (second / "images.jsonl").write_text(json.dumps(record.to_dict()) + "\n", encoding="utf-8")
    records = load_existing_records([first, second, tmp_path / "missing"])
    assert [item.image_id for item in records] == [record.image_id]
    assert known_source_keys(records, ImageSource.WIKIMEDIA_COMMONS) == {record.source_key}


# -- checkpointed GeoSearch discovery -----------------------------------
def test_adapter_resumes_checkpointed_cell_and_skips_known_titles(tmp_path: Path) -> None:
    grid = _grid([(13.7, 100.4, 13.9, 100.5)])
    config = _wikimedia_config(tmp_path, geo_grids=[grid])
    cells = geo_cells([(13.7, 100.4, 13.9, 100.5)], 0.1)
    first, second = cells
    client = FakeWikimediaClient()
    client.geosearch[_bbox(first)] = [
        {"title": "File:New market.jpg"},
        {"title": "File:Known.jpg"},
    ]
    client.geosearch[_bbox(second)] = [{"title": "File:Second cell.jpg"}]
    for title in ("File:New market.jpg", "File:Second cell.jpg", "File:Known.jpg"):
        client.pages[title] = _page(title, thumb_url=f"https://thumb.example.org/{title[5:]}.jpg")
    checkpoint = PlanCheckpoint(tmp_path / "checkpoint.jsonl")
    checkpoint.mark(geo_unit_key(second))
    telemetry: dict[str, Any] = {}

    adapter = WikimediaExpansionAdapter(
        config,
        client=client,
        checkpoint=checkpoint,
        known_titles=["File:Known.jpg"],
        telemetry=telemetry,
    )
    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert [candidate.source_key for candidate in candidates] == ["File:New market.jpg"]
    assert client.geosearch_calls == [_bbox(first)]
    assert client.imageinfo_calls == [["File:New market.jpg"]]
    assert checkpoint.is_done(geo_unit_key(first))
    assert telemetry["skipped_known_titles"] == 1
    assert telemetry["completed_units"] == 2


def test_adapter_splits_a_too_big_cell_without_marking_the_parent(tmp_path: Path) -> None:
    grid = _grid([(13.7, 100.4, 13.8, 100.5)], depth=1)
    config = _wikimedia_config(tmp_path, geo_grids=[grid])
    parent = (13.7, 100.4, 13.8, 100.5, 0)
    client = FakeWikimediaClient()
    client.errors[_bbox(parent)] = WikimediaApiError("toobig", "Bounding box is too big")
    children = _split_geo_cell(*parent)
    for index, child in enumerate(children):
        title = f"File:Quadrant {index}.jpg"
        client.geosearch[_bbox(child)] = [{"title": title}]
        client.pages[title] = _page(title, thumb_url=f"https://thumb.example.org/q{index}.jpg")
    checkpoint = PlanCheckpoint(tmp_path / "checkpoint.jsonl")
    adapter = WikimediaExpansionAdapter(config, client=client, checkpoint=checkpoint)

    candidates = list(adapter.iter_candidates(config, LicensePolicy()))

    assert len(candidates) == 4
    assert {candidate.source_key for candidate in candidates} == {f"File:Quadrant {index}.jpg" for index in range(4)}
    assert not checkpoint.is_done(geo_unit_key(parent))
    assert all(checkpoint.is_done(geo_unit_key(child)) for child in children)


def test_adapter_records_thai_evidence_from_geosearch_metadata(tmp_path: Path) -> None:
    grid = _grid([(13.7, 100.4, 13.8, 100.5)])
    config = _wikimedia_config(tmp_path, geo_grids=[grid])
    cell = geo_cells([(13.7, 100.4, 13.8, 100.5)], 0.1)[0]
    client = FakeWikimediaClient()
    client.geosearch[_bbox(cell)] = [{"title": "File:ตลาดนัด.jpg"}]
    client.pages["File:ตลาดนัด.jpg"] = _page(
        "File:ตลาดนัด.jpg",
        thumb_url="https://thumb.example.org/market.jpg",
        latitude="13.7563",
        longitude="100.5018",
        description="ตลาดนัดกลางคืน",
    )
    adapter = WikimediaExpansionAdapter(config, client=client)

    candidate = next(iter(adapter.iter_candidates(config, LicensePolicy())))

    assert isinstance(candidate.geo, GeoInfo)
    assert candidate.geo.country_code == "TH"
    assert any("inside the Thailand bounding box" in line for line in candidate.thai_relevance.evidence)
    assert candidate.thai_relevance is not None
    assert candidate.thai_relevance.label == "thai"
    assert candidate.thai_relevance.cultural_relevance is True
    assert any("Thai script" in line for line in candidate.thai_relevance.evidence)
    assert "Markets in Thailand" in candidate.categories


# -- end-to-end through the acquisition pipeline ------------------------
def test_acquisition_pipeline_writes_artifacts_and_dedupes_against_canonical(
    tmp_path: Path, image_server: tuple[str, dict[str, bytes]]
) -> None:
    base, routes = image_server
    png_new = _png_bytes(1)
    png_other = _png_bytes(2)
    routes["/thumb-a.png"] = png_new
    routes["/thumb-b.png"] = png_new  # same bytes as A: exact duplicate
    routes["/thumb-c.png"] = png_other
    routes["/thumb-d.png"] = png_new  # different title, same bytes as canonical A

    grid = _grid([(13.7, 100.4, 13.8, 100.5)])
    config = _wikimedia_config(tmp_path, geo_grids=[grid])
    cell = geo_cells([(13.7, 100.4, 13.8, 100.5)], 0.1)[0]
    client = FakeWikimediaClient()
    client.geosearch[_bbox(cell)] = [{"title": "File:A.jpg"}, {"title": "File:B.jpg"}, {"title": "File:C.jpg"}]
    for name, route in (("A", "a"), ("B", "b"), ("C", "c")):
        client.pages[f"File:{name}.jpg"] = _page(
            f"File:{name}.jpg",
            thumb_url=f"{base}/thumb-{route}.png",
            latitude="13.7563",
            longitude="100.5018",
        )
    root = tmp_path / "wiki"
    collection = _collection_config()
    first = AcquisitionPipeline(
        data_root=root,
        config=collection,
        policy=LicensePolicy(),
        config_hash=config.sha256,
        run_id="run-1",
        source="wikimedia_commons",
    )
    first.run(WikimediaExpansionAdapter(config, client=client), config)

    records = list(read_jsonl(root / "images.jsonl", ImageRecord))
    assert len(records) == 2
    assert all((root / record.content.storage_path).is_file() for record in records)
    rejects = [json.loads(line) for line in (root / "rejects.jsonl").read_text().splitlines()]
    assert [row["candidate_id"] for row in rejects] == ["wikimedia_commons:File:B.jpg"]
    assert rejects[0]["code"] == "duplicate_exact"
    stats = json.loads((root / "stats.json").read_text(encoding="utf-8"))
    assert stats["counts"]["accepted_total_unique"] == 2
    assert stats["licenses"] == {"cc-by-4.0": 2}
    assert stats["rejections"]["duplicate_exact"] == 1
    assert stats["thai_evidence"]["gps_inside_thailand"] == 2

    # A second run deduplicates against a copy of the canonical dataset: known candidate
    # ids are skipped before download, and a new title with duplicate bytes is rejected.
    canonical = tmp_path / "canonical"
    canonical.mkdir()
    shutil.copy(root / "images.jsonl", canonical / "images.jsonl")
    known_records = load_existing_records([canonical])
    client.pages["File:D.jpg"] = _page(
        "File:D.jpg", thumb_url=f"{base}/thumb-d.png", latitude="13.7563", longitude="100.5018"
    )
    client.geosearch[_bbox(cell)] = [
        {"title": "File:A.jpg"},
        {"title": "File:B.jpg"},
        {"title": "File:C.jpg"},
        {"title": "File:D.jpg"},
    ]
    second_root = tmp_path / "wiki-second"
    second = AcquisitionPipeline(
        data_root=second_root,
        config=collection,
        policy=LicensePolicy(),
        config_hash=config.sha256,
        run_id="run-2",
        source="wikimedia_commons",
        known_records=known_records,
    )
    second.run(WikimediaExpansionAdapter(config, client=client), config)

    second_stats = json.loads((second_root / "stats.json").read_text(encoding="utf-8"))
    assert second_stats["counts"]["accepted_total_unique"] == 0
    assert second_stats["counts"]["skipped_already_collected"] == 2
    assert second_stats["counts"]["fetched"] == 2
    assert second_stats["known_dataset_records"] == 2
    second_rejects = [json.loads(line) for line in (second_root / "rejects.jsonl").read_text().splitlines()]
    assert [row["source_key"] for row in second_rejects] == ["File:B.jpg", "File:D.jpg"]
    assert {row["code"] for row in second_rejects} == {"duplicate_exact"}


def test_thai_evidence_tier_ranks_the_strongest_signal() -> None:
    gps_record = make_image_record()
    gps_record.geo = GeoInfo(
        country_code="TH", latitude=13.75, longitude=100.5, evidence=["GPS from Commons metadata"]
    )
    assert thai_evidence_tier(gps_record) == "gps_inside_thailand"

    script_record = make_image_record()
    script_record.thai_relevance = ThaiRelevance(
        label="thai", cultural_relevance=True, evidence=["Thai script in title"]
    )
    assert thai_evidence_tier(script_record) == "thai_script"

    place_record = make_image_record()
    place_record.thai_relevance = ThaiRelevance(
        label="thai", cultural_relevance=True, evidence=["category names Thailand: Markets in Thailand"]
    )
    assert thai_evidence_tier(place_record) == "thai_place_name"

    query_record = make_image_record()
    query_record.thai_relevance = ThaiRelevance(
        label="thai", cultural_relevance=False, evidence=["discovery query names Thailand: Bangkok street"]
    )
    assert thai_evidence_tier(query_record) == "query_only"

    declared = make_image_record()
    declared.provenance.source_metadata["provenance_evidence"] = "thai_place_name"
    assert thai_evidence_tier(declared) == "thai_place_name"

    bare = make_image_record()
    assert thai_evidence_tier(bare) == "none"
    assert "bangkok" in THAI_PLACE_MARKERS
