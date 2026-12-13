"""Resumable Thai Commons expansion beyond the canonical collected pool.

The frozen Wikimedia adapter discovers and maps File pages; this module drives that
machinery as checkpointed discovery units - one GeoSearch cell, deepcat search or
category root each - so a multi-hour sweep resumes without repeating API calls. Every
candidate is filtered against the canonical dataset's File titles, then downloaded,
validated and deduplicated by the frozen pipeline into the expansion's own data root.

`AcquisitionPipeline`, `PlanCheckpoint` and `load_existing_records` are shared with the
Openverse expansion root: both roots write one record layout, never the canonical root.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections import deque
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from ...config import ResolvedConfig, content_hash
from ...schemas import CollectionRejection, ImageRecord, ImageSource, read_jsonl
from .base import CandidateImage, SourceAdapter
from .license import LicensePolicy, utc_now
from .pipeline import ImageCollectionPipeline
from .wikimedia import (
    GEOSEARCH_BUSY_BACKOFFS,
    GEOSEARCH_BUSY_CODES,
    GEOSEARCH_LIMIT,
    GEOSEARCH_MAX_SPLIT_DEPTH,
    WikimediaAdapter,
    WikimediaApiError,
    _CategoryPlan,
    _DiscoveredTitle,
    _GeoGridPlan,
    _SearchPlan,
    _split_geo_cell,
    _title_key,
    in_thailand,
    names_thai_place,
    parse_wikimedia_settings,
)

logger = logging.getLogger(__name__)

#: Thailand's land area as (south, west, north, east) boxes for the broad GeoSearch
#: sweep. The boxes overlap on purpose: a cell is only fetched once per run.
THAILAND_LAND_REGIONS: tuple[tuple[float, float, float, float], ...] = (
    (17.0, 97.3, 20.5, 101.5),
    (14.0, 101.0, 18.5, 105.7),
    (13.0, 98.5, 17.0, 101.5),
    (12.0, 100.8, 14.5, 103.0),
    (9.5, 98.0, 12.5, 100.5),
    (5.6, 99.5, 9.5, 102.5),
)

#: Urban boxes swept before the regional sweep: GeoSearch is densest there, so the
#: first hour of a run collects city scenes instead of sparse forest cells.
CITY_GEO_REGIONS: tuple[tuple[str, float, float, float, float], ...] = (
    ("Bangkok", 13.50, 100.28, 14.05, 100.78),
    ("Chiang Mai", 18.68, 98.85, 18.92, 99.12),
    ("Chiang Rai", 19.82, 99.72, 20.02, 99.98),
    ("Phuket", 7.72, 98.24, 8.18, 98.50),
    ("Krabi", 7.95, 98.65, 8.22, 98.95),
    ("Ayutthaya", 14.28, 100.48, 14.48, 100.68),
    ("Khon Kaen", 16.32, 102.72, 16.58, 102.98),
    ("Pattaya", 12.82, 100.82, 13.12, 101.08),
    ("Sukhothai", 16.92, 99.72, 17.12, 99.92),
    ("Kanchanaburi", 13.92, 99.42, 14.12, 99.68),
    ("Hat Yai", 6.98, 100.38, 7.12, 100.58),
    ("Udon Thani", 17.32, 102.68, 17.52, 102.92),
    ("Nakhon Ratchasima", 14.88, 102.02, 15.08, 102.22),
    ("Ubon Ratchathani", 15.18, 104.72, 15.32, 104.92),
    ("Mae Hong Son", 19.22, 97.88, 19.38, 98.02),
    ("Trang", 7.48, 99.52, 7.62, 99.68),
    ("Rayong", 12.62, 101.22, 12.78, 101.38),
    ("Ko Samui", 9.42, 99.92, 9.62, 100.12),
    ("Hua Hin", 12.48, 99.88, 12.62, 100.02),
    ("Lampang", 18.22, 99.42, 18.38, 99.58),
    ("Phitsanulok", 16.72, 100.18, 16.92, 100.38),
    ("Nakhon Si Thammarat", 8.32, 99.88, 8.52, 100.08),
    ("Surat Thani", 9.08, 99.22, 9.22, 99.42),
    ("Betong", 5.72, 100.98, 5.88, 101.12),
    ("Pattani", 6.82, 101.18, 6.96, 101.38),
    ("Narathiwat", 6.38, 101.78, 6.52, 101.92),
)

#: GeoSearch accepts cells up to about 0.1 degrees and caps one call at 500 results;
#: dense cells are split up to the frozen adapter's depth limit.
DEFAULT_CELL_DEGREES = 0.1
DEFAULT_GEOSEARCH_INTERVAL_SECONDS = 4.0
DEFAULT_PRIORITY_MAX_CELLS = 400
DEFAULT_SWEEP_MAX_CELLS = 1200
MAX_GEOSEARCH_PAGES = 4

#: Deepcat searches widen the themes the canonical run covered (its query list is
#: preserved in `configs/data/collect_thai.yaml`); each is a CatPagination-expanded
#: search over a Commons category tree.
DEEPCAT_EXPANSION_QUERIES: tuple[str, ...] = (
    'deepcat:"Landscapes of Thailand" filetype:bitmap',
    'deepcat:"Nature of Thailand" filetype:bitmap',
    'deepcat:"National parks of Thailand" filetype:bitmap',
    'deepcat:"Beaches of Thailand" filetype:bitmap',
    'deepcat:"Islands of Thailand" filetype:bitmap',
    'deepcat:"Waterfalls of Thailand" filetype:bitmap',
    'deepcat:"Rivers of Thailand" filetype:bitmap',
    'deepcat:"Mountains of Thailand" filetype:bitmap',
    'deepcat:"Bridges in Thailand" filetype:bitmap',
    'deepcat:"Railway stations in Thailand" filetype:bitmap',
    'deepcat:"Airports in Thailand" filetype:bitmap',
    'deepcat:"Rice fields in Thailand" filetype:bitmap',
    'deepcat:"Fishing in Thailand" filetype:bitmap',
    'deepcat:"Northern Thailand" filetype:bitmap',
    'deepcat:"Northeast Thailand" filetype:bitmap',
    'deepcat:"Southern Thailand" filetype:bitmap',
)

#: Category roots traversed after the GeoSearch sweep; depth and breadth caps keep a
#: single uploader's archive from dominating a theme.
CATEGORY_EXPANSION_ROOTS: tuple[tuple[str, int, int, int], ...] = (
    ("Landscapes of Thailand", 1, 800, 25),
    ("Nature of Thailand", 1, 800, 25),
    ("National parks of Thailand", 1, 800, 25),
    ("Beaches of Thailand", 1, 600, 20),
    ("Islands of Thailand", 1, 600, 20),
    ("Waterfalls of Thailand", 1, 600, 20),
    ("Rivers of Thailand", 1, 600, 20),
    ("Mountains of Thailand", 1, 500, 15),
    ("Bridges in Thailand", 1, 500, 15),
    ("Railway stations in Thailand", 1, 500, 15),
    ("Airports in Thailand", 1, 500, 15),
    ("Rice fields in Thailand", 1, 500, 15),
    ("Fishing in Thailand", 1, 400, 10),
    ("Streets in Thailand", 1, 800, 25),
)

#: Discovery plan modes the scripts expose.
PLAN_MODES = ("all", "geo", "category")

#: Candidate Thai-evidence tiers, strongest first; the acquisition stats report them.
THAI_EVIDENCE_TIERS = (
    "gps_inside_thailand",
    "thai_script",
    "thai_place_name",
    "cultural_category",
    "query_only",
    "none",
)


def geo_cells(
    regions: Iterable[tuple[float, float, float, float]], cell_degrees: float
) -> list[tuple[float, float, float, float, int]]:
    """Split bounding boxes into `cell_degrees` GeoSearch cells at depth 0."""
    cells: list[tuple[float, float, float, float, int]] = []
    for south, west, north, east in regions:
        # The epsilon keeps exact multiples (0.1 / 0.05) from rounding up a row.
        rows = max(1, math.ceil((north - south) / cell_degrees - 1e-9))
        columns = max(1, math.ceil((east - west) / cell_degrees - 1e-9))
        for row in range(rows):
            cell_south = south + row * cell_degrees
            cell_north = min(north, cell_south + cell_degrees)
            for column in range(columns):
                cell_west = west + column * cell_degrees
                cell_east = min(east, cell_west + cell_degrees)
                cells.append((cell_south, cell_west, cell_north, cell_east, 0))
    return cells


def geo_unit_key(cell: tuple[float, float, float, float, int]) -> str:
    """Stable checkpoint key for one GeoSearch cell."""
    south, west, north, east, depth = cell
    return f"geo:{south:.6f},{west:.6f},{north:.6f},{east:.6f}:d{depth}"


def search_unit_key(plan: _SearchPlan) -> str:
    """Stable checkpoint key for one search plan."""
    return f"search:{plan.search}:max{plan.max_results}"


def category_unit_key(root: _CategoryPlan) -> str:
    """Stable checkpoint key for one category traversal."""
    return f"category:{root.category}:d{root.max_depth}:f{root.max_files}:c{root.max_categories}"


class PlanCheckpoint:
    """Append-only record of completed discovery units, reloaded on every rerun."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._units: dict[str, str] = {}
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                unit = row.get("unit")
                if isinstance(unit, str) and unit:
                    self._units[unit] = str(row.get("completed_at", ""))

    def is_done(self, unit: str) -> bool:
        """Whether a previous run completed `unit`."""
        return unit in self._units

    def mark(self, unit: str, *, detail: str = "") -> None:
        """Record `unit` as complete; a repeated mark is a no-op."""
        if unit in self._units:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {"unit": unit, "completed_at": utc_now(), "detail": detail}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._units[unit] = row["completed_at"]

    @property
    def completed(self) -> int:
        """Number of units completed across all runs."""
        return len(self._units)

    @property
    def last_completed(self) -> str | None:
        """The most recently completed unit, if any."""
        return next(reversed(self._units), None) if self._units else None


def load_existing_records(roots: Iterable[str | Path]) -> list[ImageRecord]:
    """Load the accepted records of the given roots, unique by image id.

    The canonical root (`data/images.jsonl`) comes first so its record wins when the
    same image also appears in an expansion root, and a missing root is skipped so a
    first run before the canonical merge still works.
    """
    by_image: dict[str, ImageRecord] = {}
    for root in roots:
        path = Path(root) / "images.jsonl"
        if not path.is_file():
            logger.warning("existing dataset root %s has no images.jsonl; skipping it", root)
            continue
        for record in read_jsonl(path, ImageRecord):
            by_image.setdefault(record.image_id, record)
    return list(by_image.values())


def known_source_keys(records: Iterable[ImageRecord], source: ImageSource) -> set[str]:
    """Source keys (Commons File titles, Openverse ids) of `source` already collected."""
    return {record.source_key for record in records if record.source is source}


def thai_evidence_tier(record: ImageRecord) -> str:
    """Classify one accepted record's strongest recorded Thai-provenance evidence."""
    declared = record.provenance.source_metadata.get("provenance_evidence")
    if declared in THAI_EVIDENCE_TIERS:
        return declared
    geo = record.geo
    if (
        geo is not None
        and geo.latitude is not None
        and geo.longitude is not None
        and in_thailand(geo.latitude, geo.longitude)
    ):
        return "gps_inside_thailand"
    evidence = " ".join(record.thai_relevance.evidence) if record.thai_relevance is not None else ""
    if "Thai script" in evidence:
        return "thai_script"
    if "category names Thailand" in evidence or names_thai_place(" ".join(record.categories)):
        return "thai_place_name"
    if record.thai_relevance is not None and record.thai_relevance.cultural_relevance:
        return "cultural_category"
    if record.thai_relevance is not None and record.thai_relevance.label in ("thai", "thai_context"):
        return "query_only"
    return "none"


def render_stats_lines(stats: Mapping[str, Any], *, stats_path: Path, log_hint: str) -> list[str]:
    """Render one expansion root's live stats as printable summary lines."""
    counts = stats.get("counts", {})
    lines = [
        f"source: {stats.get('source')}",
        f"root: {stats.get('data_root')}",
        f"accepted_total_unique: {counts.get('accepted_total_unique', 0)} "
        f"(this run {counts.get('accepted_this_run', 0)})",
        f"downloaded_this_run: {counts.get('fetched', 0)} discovered_this_run: {counts.get('discovered', 0)}",
        f"rejected_permanent_total: {counts.get('rejected_total_permanent', 0)} "
        f"retryable_failures_this_run: {counts.get('retryable_failures_this_run', 0)}",
        f"skipped_already_collected_this_run: {counts.get('skipped_already_collected', 0)}",
    ]
    for label, key in (("licenses", "licenses"), ("rejections", "rejections"), ("thai_evidence", "thai_evidence")):
        table = stats.get(key) or {}
        if table:
            lines.append(label + ": " + ", ".join(f"{name}={value}" for name, value in sorted(table.items())))
    discovery = stats.get("discovery") or {}
    if discovery.get("planned_units") is not None:
        lines.append(
            f"discovery: planned={discovery.get('planned_units')} "
            f"completed_units={discovery.get('checkpoint_completed_units')} "
            f"current={discovery.get('current_unit')}"
        )
    lines.append(f"stats: {stats_path}")
    lines.append(f"monitor: tail -f {log_hint}")
    return lines


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write `payload` to `path` through a temporary file, so a reader never sees half."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class AcquisitionPipeline(ImageCollectionPipeline):
    """The frozen pipeline plus external-dataset dedup and live stats/reject artifacts.

    `known_records` seeds the exact-hash map, the near-duplicate index and the observed
    candidate set, so a new image that duplicates the canonical dataset is rejected
    instead of stored a second time. `stats.json` and `rejects.jsonl` sit beside
    `images.jsonl` in the expansion root and are refreshed often enough to monitor a
    detached run.
    """

    #: Seconds between stats writes while the run makes progress.
    STATS_INTERVAL_SECONDS = 10.0

    def __init__(
        self,
        *,
        data_root: Path,
        config: Any,
        policy: LicensePolicy,
        config_hash: str,
        run_id: str,
        source: str,
        known_records: Iterable[ImageRecord] = (),
        progress: PlanCheckpoint | None = None,
        telemetry: Mapping[str, Any] | None = None,
    ) -> None:
        root = Path(data_root)
        root.mkdir(parents=True, exist_ok=True)
        self._source_name = source
        self._stats_path = root / "stats.json"
        self._rejects_path = root / "rejects.jsonl"
        self._known_records = list(known_records)
        self._progress = progress
        self._telemetry = telemetry if telemetry is not None else {}
        self._license_totals: dict[str, int] = {}
        self._rejection_totals: dict[str, int] = {}
        self._evidence_totals: dict[str, int] = {}
        self._accepted_before = 0
        self._rejected_before = 0
        self._canonical_rejections = 0
        self._retryable_failures = 0
        self._last_stats_write = 0.0
        self._started_at = utc_now()
        self._started_monotonic = time.monotonic()
        super().__init__(
            data_root=root,
            config=config,
            policy=policy,
            config_hash=config_hash,
            run_id=run_id,
        )
        for record in self._known_records:
            self._observe(record)
        self.write_stats()

    # -- persisted state ---------------------------------------------------
    def _load_state(self) -> None:
        super()._load_state()
        self._accepted_before = len(self._sha_to_image)
        if self.images_path.exists():
            for record in read_jsonl(self.images_path, ImageRecord):
                self._license_totals[record.license.id] = self._license_totals.get(record.license.id, 0) + 1
                tier = thai_evidence_tier(record)
                self._evidence_totals[tier] = self._evidence_totals.get(tier, 0) + 1
        if self.rejections_path.exists():
            for rejection in read_jsonl(self.rejections_path, CollectionRejection):
                self._rejection_totals[rejection.code] = self._rejection_totals.get(rejection.code, 0) + 1
                self._rejected_before += 1

    # -- artifacts ---------------------------------------------------------
    def _persist_accepted(self, record: ImageRecord) -> None:
        super()._persist_accepted(record)
        self._license_totals[record.license.id] = self._license_totals.get(record.license.id, 0) + 1
        tier = thai_evidence_tier(record)
        self._evidence_totals[tier] = self._evidence_totals.get(tier, 0) + 1
        self._maybe_write_stats()

    def _persist_rejection(
        self, candidate: CandidateImage, code: str, stage: str, detail: str, *, retryable: bool = False
    ) -> None:
        super()._persist_rejection(candidate, code, stage, detail, retryable=retryable)
        if retryable:
            self._retryable_failures += 1
        else:
            self._canonical_rejections += 1
            self._rejection_totals[code] = self._rejection_totals.get(code, 0) + 1
            self._append_jsonl(
                self._rejects_path,
                {
                    "candidate_id": candidate.candidate_id,
                    "source": candidate.source.value,
                    "source_key": candidate.source_key,
                    "source_url": candidate.source_url,
                    "file_url": candidate.file_url,
                    "source_query": candidate.source_query,
                    "license_id": candidate.license.id,
                    "license_decision": candidate.license.decision.value,
                    "thai_label": candidate.thai_relevance.label if candidate.thai_relevance else None,
                    "code": code,
                    "stage": stage,
                    "detail": detail,
                    "rejected_at": utc_now(),
                },
            )
        self._maybe_write_stats()

    def _maybe_write_stats(self) -> None:
        now = time.monotonic()
        if now - self._last_stats_write >= self.STATS_INTERVAL_SECONDS:
            self.write_stats()

    def write_stats(self) -> None:
        """Rewrite `stats.json` from the in-memory counters (cumulative for this root)."""
        self._last_stats_write = time.monotonic()
        accepted = self._accepted_before + self.stats.accepted
        payload: dict[str, Any] = {
            "source": self._source_name,
            "data_root": str(self.data_root),
            "run_id": self.run_id,
            "generated_at": utc_now(),
            "started_at": self._started_at,
            "elapsed_seconds": round(time.monotonic() - self._started_monotonic, 1),
            "config_hash": self.config_hash,
            "pipeline_version": self.pipeline_version,
            "counts": {
                "discovered": self.stats.discovered,
                "fetched": self.stats.fetched,
                "accepted_this_run": self.stats.accepted,
                "accepted_total_unique": accepted,
                "rejected_this_run": sum(self.stats.rejection_counts.values()),
                "rejected_total_permanent": self._rejected_before + self._canonical_rejections,
                "retryable_failures_this_run": self._retryable_failures,
                "skipped_already_collected": self.stats.skipped,
            },
            "licenses": dict(sorted(self._license_totals.items())),
            "rejections": dict(sorted(self._rejection_totals.items())),
            "thai_evidence": dict(sorted(self._evidence_totals.items())),
            "bytes_accepted_this_run": self.stats.bytes_accepted,
            "known_dataset_records": len(self._known_records),
            "discovery": {
                **self._telemetry,
                "checkpoint_completed_units": self._progress.completed if self._progress is not None else None,
                "checkpoint_last_completed": self._progress.last_completed if self._progress is not None else None,
            },
        }
        _atomic_write_json(self._stats_path, payload)

    def run(
        self,
        adapter: SourceAdapter,
        source_config: ResolvedConfig,
        *,
        limit: int | None = None,
        query_plan: list[str] | None = None,
    ) -> Any:
        """Run the pipeline and always leave a current `stats.json` behind."""
        try:
            return super().run(adapter, source_config, limit=limit, query_plan=query_plan)
        finally:
            self.write_stats()


def build_expansion_section(
    base_section: Mapping[str, Any],
    *,
    mode: str = "all",
    cell_degrees: float | None = None,
    max_cells: int | None = None,
    max_results: int | None = None,
    split_depth: int | None = None,
    geosearch_interval: float | None = None,
) -> dict[str, Any]:
    """Build the `wikimedia` config section for an expansion run.

    Connection and politeness settings come from `base_section`; the discovery plan is
    the module's GeoSearch grid plus deepcat/category top-up, so an expansion never
    repeats the canonical run's query list. Existing `geo_grids` in `base_section` keep
    their tuned regions and are swept after the priority city grid.
    """
    if mode not in PLAN_MODES:
        raise ValueError(f"expansion plan mode must be one of {PLAN_MODES}, got {mode!r}")
    section = dict(base_section)
    cell = float(cell_degrees if cell_degrees is not None else DEFAULT_CELL_DEGREES)
    interval = float(geosearch_interval if geosearch_interval is not None else DEFAULT_GEOSEARCH_INTERVAL_SECONDS)
    grids: list[dict[str, Any]] = []
    if mode in ("all", "geo"):
        priority_cells = geo_cells((region[1:] for region in CITY_GEO_REGIONS), cell)
        priority_max = min(DEFAULT_PRIORITY_MAX_CELLS, max(1, len(priority_cells)))
        if max_cells is not None:
            priority_max = max(1, min(max_cells, priority_max))
        grids.append(
            {
                "domain": "thai_real",
                "regions": [
                    {"south": south, "west": west, "north": north, "east": east}
                    for _, south, west, north, east in CITY_GEO_REGIONS
                ],
                "cell_degrees": cell,
                "max_cells": priority_max,
                "max_results": GEOSEARCH_LIMIT if max_results is None else min(GEOSEARCH_LIMIT, max_results),
                "max_split_depth": GEOSEARCH_MAX_SPLIT_DEPTH if split_depth is None else split_depth,
                "api_interval_seconds": interval,
            }
        )
        raw_grids = base_section.get("geo_grids")
        sweep_regions: list[dict[str, float]] = [
            {"south": south, "west": west, "north": north, "east": east}
            for south, west, north, east in THAILAND_LAND_REGIONS
        ]
        sweep_source = raw_grids if isinstance(raw_grids, list) and raw_grids else None
        sweep: dict[str, Any] = {
            "domain": "thai_real",
            "regions": sweep_regions,
            "cell_degrees": cell,
            "max_cells": DEFAULT_SWEEP_MAX_CELLS if max_cells is None else max_cells,
            "max_results": GEOSEARCH_LIMIT if max_results is None else min(GEOSEARCH_LIMIT, max_results),
            "max_split_depth": GEOSEARCH_MAX_SPLIT_DEPTH if split_depth is None else split_depth,
            "api_interval_seconds": interval,
        }
        if sweep_source is not None:
            # Keep the config's tuned regions while applying this run's overrides.
            first = dict(sweep_source[0])
            sweep.update({key: first[key] for key in ("regions", "cell_degrees") if key in first})
            for key in ("api_interval_seconds", "max_split_depth"):
                if geosearch_interval is None and key in first:
                    sweep[key] = first[key]
            if max_cells is None and "max_cells" in first:
                sweep["max_cells"] = first["max_cells"]
        grids.append(sweep)
    section["geo_grids"] = grids
    section["queries"] = [
        {"domain": "thai_real", "search": query, "max_results": 800}
        for query in (DEEPCAT_EXPANSION_QUERIES if mode in ("all", "category") else ())
    ]
    section["category_roots"] = [
        {
            "domain": "thai_real",
            "category": category,
            "max_depth": depth,
            "max_files": max_files,
            "max_categories": max_categories,
        }
        for category, depth, max_files, max_categories in (
            CATEGORY_EXPANSION_ROOTS if mode in ("all", "category") else ()
        )
    ]
    section.setdefault("max_files_per_query", 2000)
    return section


def build_expansion_config(config: ResolvedConfig, **options: Any) -> ResolvedConfig:
    """Return `config` with its `wikimedia` section replaced by the expansion plan."""
    section = build_expansion_section(config.section("wikimedia"), **options)
    data = {**config.data, "wikimedia": section}
    return ResolvedConfig(data=data, source=config.source, sha256=content_hash(data))


def describe_expansion_plan(config: ResolvedConfig) -> dict[str, Any]:
    """Summarize an expansion config's discovery plan without any network call."""
    settings = parse_wikimedia_settings(config.section("wikimedia"))
    grids = []
    for grid in settings.geo_grids:
        cells = geo_cells(grid.regions, grid.cell_degrees)
        grids.append(
            {
                "cells": len(cells),
                "max_cells_this_run": min(len(cells), grid.max_cells),
                "cell_degrees": grid.cell_degrees,
                "max_results": grid.max_results,
                "api_interval_seconds": grid.api_interval_seconds,
            }
        )
    return {
        "searches": [plan.search for plan in settings.queries],
        "category_roots": [root.category for root in settings.category_roots],
        "geo_grids": grids,
        "planned_units": sum(entry["max_cells_this_run"] for entry in grids)
        + len(settings.queries)
        + len(settings.category_roots),
    }


class WikimediaExpansionAdapter(WikimediaAdapter):
    """Drive the frozen Commons adapter as checkpointed discovery units.

    One unit is a GeoSearch cell (splitting capped/oversized cells like the frozen
    adapter), a deepcat search plan or a category traversal. A unit is marked complete
    only after all its candidates were handed to the pipeline, so an interrupted run
    repeats at most the unit that was in flight.
    """

    def __init__(
        self,
        config: ResolvedConfig,
        *,
        client: Any = None,
        checkpoint: PlanCheckpoint | None = None,
        known_titles: Iterable[str] = (),
        telemetry: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(config, client=client)
        self._checkpoint = checkpoint
        self._known_titles = {_title_key(title) for title in known_titles}
        self._telemetry = telemetry if telemetry is not None else {}
        self._telemetry.setdefault("source", ImageSource.WIKIMEDIA_COMMONS.value)
        self._skipped_known_titles = 0
        self._units_started = 0
        self._last_geosearch_at: float | None = None
        self._telemetry["known_titles"] = len(self._known_titles)
        self._telemetry["planned_units"] = self.planned_units

    @property
    def settings(self) -> Any:
        """The adapter's frozen plan settings (search/category/geo plans)."""
        return self._settings

    @property
    def planned_units(self) -> int:
        """Initial discovery units this plan can run (splits may add GeoSearch units)."""
        total = len(self._settings.queries) + len(self._settings.category_roots)
        for grid in self._settings.geo_grids:
            total += min(len(geo_cells(grid.regions, grid.cell_degrees)), grid.max_cells)
        return total

    def iter_candidates(self, config: ResolvedConfig, policy: LicensePolicy) -> Iterator[CandidateImage]:
        """Yield candidates unit by unit: GeoSearch grids, deepcat searches, categories."""
        self._seen_titles = set()
        for grid in self._settings.geo_grids:
            yield from self._iter_geo_grid(grid, policy)
        for plan in self._settings.queries:
            yield from self._iter_unit(search_unit_key(plan), self._search_titles(plan), policy)
        for root in self._settings.category_roots:
            yield from self._iter_unit(
                category_unit_key(root),
                self._category_titles(root),
                policy,
            )
        if self._skipped_known_titles:
            logger.info("skipped %d discovered File title(s) already in the dataset", self._skipped_known_titles)
            self._telemetry["skipped_known_titles"] = self._skipped_known_titles

    # -- unit checkpointing ------------------------------------------------
    def _note_unit(self, unit: str) -> None:
        self._units_started += 1
        self._telemetry["current_unit"] = unit
        self._telemetry["units_started"] = self._units_started
        if self._units_started % 20 == 1:
            logger.info("discovery unit %d: %s", self._units_started, unit)

    def _mark(self, unit: str) -> None:
        if self._checkpoint is not None:
            self._checkpoint.mark(unit)
            self._telemetry["completed_units"] = self._checkpoint.completed
            self._telemetry["last_completed_unit"] = unit

    def _iter_unit(
        self, unit: str, discovered: Iterator[_DiscoveredTitle], policy: LicensePolicy
    ) -> Iterator[CandidateImage]:
        """Yield one discovery unit's candidates, then record it complete."""
        self._note_unit(unit)
        try:
            yield from self._iter_plan(discovered, policy)
        except WikimediaApiError as error:
            logger.warning("discovery unit %s failed (%s); left pending for a rerun", unit, error)
            return
        self._mark(unit)

    def _iter_plan(self, discovered: Iterator[_DiscoveredTitle], policy: LicensePolicy) -> Iterator[CandidateImage]:
        """Filter out File titles already accepted in the canonical or expansion roots."""

        def unseen() -> Iterator[_DiscoveredTitle]:
            for item in discovered:
                if _title_key(item.title) in self._known_titles:
                    self._skipped_known_titles += 1
                    self._telemetry["skipped_known_titles"] = self._skipped_known_titles
                    continue
                yield item

        yield from super()._iter_plan(unseen(), policy)

    # -- GeoSearch sweep ---------------------------------------------------
    def _iter_geo_grid(self, grid: _GeoGridPlan, policy: LicensePolicy) -> Iterator[CandidateImage]:
        cells: deque[tuple[float, float, float, float, int]] = deque(geo_cells(grid.regions, grid.cell_degrees))
        issued = 0
        while cells and issued < grid.max_cells:
            cell = cells.popleft()
            unit = geo_unit_key(cell)
            if self._checkpoint is not None and self._checkpoint.is_done(unit):
                continue
            issued += 1
            self._note_unit(unit)
            south, west, north, east, depth = cell
            bbox = f"{north:.6f}|{west:.6f}|{south:.6f}|{east:.6f}"
            try:
                data = self._geosearch_page(grid, bbox)
            except WikimediaApiError as error:
                if error.code == "toobig" and depth < grid.max_split_depth:
                    cells.extend(_split_geo_cell(south, west, north, east, depth))
                    continue
                logger.warning("skipping geo cell %s: %s", bbox, error)
                continue
            results = data.get("query", {}).get("geosearch", [])
            if not isinstance(results, list):
                results = []
            if len(results) >= grid.max_results and depth < grid.max_split_depth:
                cells.extend(_split_geo_cell(south, west, north, east, depth))
                continue
            titles = list(results)
            page = data
            pages = 1
            while isinstance(page.get("continue"), Mapping) and pages < MAX_GEOSEARCH_PAGES:
                params = {"gsbbox": bbox, **page["continue"]}
                try:
                    page = self._geosearch_request(grid, params)
                except WikimediaApiError as error:
                    logger.warning("geo continuation failed for %s: %s", bbox, error)
                    break
                page_results = page.get("query", {}).get("geosearch", [])
                if isinstance(page_results, list):
                    titles.extend(page_results)
                pages += 1
            discovered = (
                _DiscoveredTitle(
                    title=result["title"],
                    domain=grid.domain,
                    source_query=f"geosearch:{north:.3f},{west:.3f},{south:.3f},{east:.3f}",
                )
                for result in titles
                if isinstance(result, Mapping) and isinstance(result.get("title"), str) and result["title"]
            )
            yield from self._iter_plan(discovered, policy)
            self._mark(unit)
        if issued >= grid.max_cells and cells:
            logger.info(
                "geo grid stopped at max_cells=%d; rerun to continue at %d pending cell(s)",
                grid.max_cells,
                len(cells),
            )

    def _geosearch_page(self, grid: _GeoGridPlan, bbox: str) -> dict[str, Any]:
        return self._geosearch_request(
            grid,
            {
                "action": "query",
                "list": "geosearch",
                "gsnamespace": 6,
                "gslimit": grid.max_results,
                "gsbbox": bbox,
            },
        )

    def _geosearch_request(self, grid: _GeoGridPlan, params: Mapping[str, Any]) -> dict[str, Any]:
        """Fetch one GeoSearch page, pacing the endpoint and retrying its busy errors."""
        for attempt in range(len(GEOSEARCH_BUSY_BACKOFFS) + 1):
            if self._last_geosearch_at is not None:
                pause = grid.api_interval_seconds - (time.monotonic() - self._last_geosearch_at)
                if pause > 0.0:
                    time.sleep(pause)
            self._last_geosearch_at = time.monotonic()
            try:
                return self._client.get_json(dict(params))
            except WikimediaApiError as error:
                if error.code not in GEOSEARCH_BUSY_CODES or attempt >= len(GEOSEARCH_BUSY_BACKOFFS):
                    raise
                delay = GEOSEARCH_BUSY_BACKOFFS[attempt]
                logger.warning("geo search busy (%s); retrying in %.0fs", error.code, delay)
                time.sleep(delay)
        raise AssertionError("unreachable: the busy retry loop either returns or re-raises")
