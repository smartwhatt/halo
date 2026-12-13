"""Collect a resumable Thai Commons expansion into its own data root.

    python -m scripts.collect_wikimedia_expansion --data-root data_acq/wiki \
        --existing data --limit 6000

The canonical root (`--existing`) is read only for dedupe against its File titles,
content hashes and near-duplicate hashes; every write stays under `--data-root`
(`images.jsonl`, `images/`, `rejects.jsonl`, `stats.json`, `checkpoint.jsonl`). A
rerun resumes at the first incomplete discovery unit, so a throttled or interrupted
sweep continues instead of restarting.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.collect import load_license_policy
from thai_spatial.config import ConfigError, ResolvedConfig, content_hash, load_config
from thai_spatial.data.collectors.license import LicensePolicy
from thai_spatial.data.collectors.pipeline import CollectionConfig
from thai_spatial.data.collectors.wikimedia_expansion import (
    PLAN_MODES,
    AcquisitionPipeline,
    PlanCheckpoint,
    WikimediaExpansionAdapter,
    build_expansion_config,
    describe_expansion_plan,
    known_source_keys,
    load_existing_records,
    render_stats_lines,
)
from thai_spatial.paths import CONFIG_DIR, PROJECT_ROOT
from thai_spatial.schemas import Domain, ImageRecord, ImageSource

DEFAULT_CONFIG_PATH = CONFIG_DIR / "data" / "collect_thai_geo.yaml"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data_acq" / "wiki"
DEFAULT_EXISTING_ROOTS = (PROJECT_ROOT / "data",)
STORAGE_PREFIX = "thai_real/wikimedia_commons"

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Return the CLI parser for one Wikimedia expansion run."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.collect_wikimedia_expansion",
        description="Collect a resumable Thai Commons expansion (GeoSearch + category/deepcat).",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help=f"base config YAML supplying API/download settings (default: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT), help="expansion root to write")
    parser.add_argument(
        "--existing",
        action="append",
        default=None,
        help="canonical data root whose images.jsonl is deduplicated against; repeatable "
        f"(default: {DEFAULT_EXISTING_ROOTS[0]})",
    )
    parser.add_argument(
        "--plan",
        choices=PLAN_MODES,
        default="all",
        help="discovery plan: GeoSearch grids, deepcat/category top-up or both (default: all)",
    )
    parser.add_argument("--limit", type=int, default=None, help="stop after this many accepted images")
    parser.add_argument("--max-cells", type=int, default=None, help="GeoSearch cells fetched per grid this run")
    parser.add_argument("--cell-degrees", type=float, default=None, help="GeoSearch cell size in degrees")
    parser.add_argument("--max-results", type=int, default=None, help="GeoSearch results per cell (max 500)")
    parser.add_argument("--split-depth", type=int, default=None, help="GeoSearch dense-cell split depth")
    parser.add_argument(
        "--geosearch-interval",
        type=float,
        default=None,
        help="seconds between GeoSearch calls (the CirrusSearch endpoint throttles clients)",
    )
    parser.add_argument("--run-id", default=None, help="manifest directory name (default: timestamped)")
    parser.add_argument(
        "--strict-license",
        action="store_true",
        help="keep CC BY-SA out (the frozen strict policy); default admits the approved share-alike opt-in",
    )
    parser.add_argument(
        "--restart-discovery",
        action="store_true",
        help="ignore a previous checkpoint and re-walk every discovery unit (accepted images still skip)",
    )
    parser.add_argument(
        "--max-consecutive-failures",
        type=int,
        default=None,
        help="stop after this many consecutive download failures (long detached runs want a higher "
        "tolerance than the config's value)",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config key that the config file already declares; repeatable",
    )
    parser.add_argument("--print-only", action="store_true", help="print the resolved discovery plan and stop")
    return parser


def _timestamped_run_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"


def _existing_roots(values: Sequence[str] | None) -> list[Path]:
    roots = [Path(value).expanduser() for value in (values or DEFAULT_EXISTING_ROOTS)]
    return [root.resolve() for root in roots]


def _with_collection_value(config: ResolvedConfig, key: str, value: Any) -> ResolvedConfig:
    """Set one collection setting the config file may not declare."""
    collection = dict(config.section("collection"))
    collection[key] = value
    data = {**config.data, "collection": collection}
    return ResolvedConfig(data=data, source=config.source, sha256=content_hash(data))


def _effective_config(args: argparse.Namespace) -> ResolvedConfig:
    base = load_config(args.config, overrides=list(args.override))
    if args.max_consecutive_failures is not None:
        base = _with_collection_value(base, "max_consecutive_failures", args.max_consecutive_failures)
    return build_expansion_config(
        base,
        mode=args.plan,
        cell_degrees=args.cell_degrees,
        max_cells=args.max_cells,
        max_results=args.max_results,
        split_depth=args.split_depth,
        geosearch_interval=args.geosearch_interval,
    )


def _collection_config(config: ResolvedConfig) -> CollectionConfig:
    try:
        return CollectionConfig.from_mapping(
            config.section("collection"),
            domain=Domain.THAI_REAL,
            storage_prefix=STORAGE_PREFIX,
        )
    except ValueError as error:
        raise ConfigError(f"{config.source}: invalid collection section: {error}") from error


def _load_known_records(existing_roots: Sequence[Path]) -> list[ImageRecord]:
    records = load_existing_records(existing_roots)
    logger.info(
        "deduplicating against %d existing record(s) from %s",
        len(records),
        ", ".join(str(root) for root in existing_roots),
    )
    return records


def _policy(config: ResolvedConfig, *, strict: bool) -> LicensePolicy:
    return load_license_policy(config, accept_opt_in=not strict)


def plan_lines(config: ResolvedConfig, data_root: Path, existing_roots: Sequence[Path]) -> list[str]:
    """Render the resolved discovery plan without touching the network or the data root."""
    plan = describe_expansion_plan(config)
    lines = [
        f"source: {ImageSource.WIKIMEDIA_COMMONS.value}",
        f"config: {config.source} (sha256 {config.sha256})",
        f"data_root: {data_root}",
        f"existing: {[str(root) for root in existing_roots]}",
        f"searches: {len(plan['searches'])}",
        f"category_roots: {len(plan['category_roots'])}",
        f"planned_units: {plan['planned_units']}",
    ]
    for index, grid in enumerate(plan["geo_grids"]):
        lines.append(
            f"geo_grid[{index}]: cells={grid['cells']} this_run={grid['max_cells_this_run']} "
            f"cell_degrees={grid['cell_degrees']} max_results={grid['max_results']} "
            f"interval={grid['api_interval_seconds']}s"
        )
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; returns the process exit code."""
    args = build_parser().parse_args(argv)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    data_root = Path(args.data_root).expanduser()
    existing_roots = _existing_roots(args.existing)
    try:
        config = _effective_config(args)
        if args.print_only:
            for line in plan_lines(config, data_root, existing_roots):
                print(line)
            return 0
        collection = _collection_config(config)
        policy = _policy(config, strict=args.strict_license)
        plan = describe_expansion_plan(config)
        known_records = _load_known_records(existing_roots)
        known_titles = known_source_keys(known_records, ImageSource.WIKIMEDIA_COMMONS)
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.limit is not None and args.limit < 1:
        print("error: --limit must be at least 1", file=sys.stderr)
        return 2
    data_root.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or _timestamped_run_id("wiki-expansion")
    config.write_snapshot(data_root / "manifests" / run_id)
    checkpoint_path = data_root / "checkpoint.jsonl"
    if args.restart_discovery and checkpoint_path.exists():
        logger.warning("restarting discovery: ignoring %s", checkpoint_path)
        checkpoint_path.rename(checkpoint_path.with_name(f"{checkpoint_path.name}.{run_id}.bak"))
    checkpoint = PlanCheckpoint(checkpoint_path)
    telemetry: dict[str, Any] = {
        "plan_mode": args.plan,
        "planned_units": plan["planned_units"],
        "searches": len(plan["searches"]),
        "category_roots": len(plan["category_roots"]),
        "geo_grids": plan["geo_grids"],
    }
    adapter = WikimediaExpansionAdapter(
        config,
        checkpoint=checkpoint,
        known_titles=known_titles,
        telemetry=telemetry,
    )
    pipeline = AcquisitionPipeline(
        data_root=data_root,
        config=collection,
        policy=policy,
        config_hash=config.sha256,
        run_id=run_id,
        source=ImageSource.WIKIMEDIA_COMMONS.value,
        known_records=known_records,
        progress=checkpoint,
        telemetry=telemetry,
    )
    logger.info(
        "starting %s into %s (plan=%s, %d planned units, limit=%s, known titles=%d)",
        ImageSource.WIKIMEDIA_COMMONS.value,
        data_root,
        args.plan,
        adapter.planned_units,
        args.limit,
        len(known_titles),
    )
    query_plan = plan["searches"] + [f"category:{name}" for name in plan["category_roots"]]
    query_plan += [
        f"geosearch:grid[{index}] cells={grid['cells']} swept={grid['max_cells_this_run']} "
        f"cell_degrees={grid['cell_degrees']}"
        for index, grid in enumerate(plan["geo_grids"])
    ]
    manifest = pipeline.run(adapter, config, limit=args.limit, query_plan=query_plan)
    stats = json.loads((data_root / "stats.json").read_text(encoding="utf-8"))
    for line in render_stats_lines(stats, stats_path=data_root / "stats.json", log_hint=str(data_root / "log.txt")):
        print(line)
    print(f"manifest: {pipeline.manifest_dir / 'manifest.json'}")
    print(f"run: {manifest.run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
