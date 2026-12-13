"""Collect a resumable Thai Openverse expansion into its own data root.

    python -m scripts.collect_openverse_thai --data-root data_acq/openverse \
        --existing data data_acq/wiki --limit 3000 --max-requests 850

The query grid crosses Thai localities with scene types; each query is one checkpointed
unit through the frozen Openverse adapter, so a rerun resumes at the next query after a
rate-limit stop. The canonical and Wikimedia expansion roots are read only for dedupe;
every write stays under `--data-root` (`images.jsonl`, `images/`, `rejects.jsonl`,
`stats.json`, `checkpoint.jsonl`). Anonymous access is used: 100 metadata requests per
minute and 1000 per day, which `--max-requests` keeps the run inside.

License claims come from Openverse aggregator metadata, so the run trusts them only
under the project's approved opt-in policy: every record keeps its license id, license
URL, attribution and the Openverse/Flickr landing pages it came from.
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
from thai_spatial.data.collectors.openverse_thai import (
    DEFAULT_MAX_QUERY_FAILURES,
    DEFAULT_MAX_REQUESTS,
    DEFAULT_MAX_RESULTS_PER_QUERY,
    OpenverseThailandAdapter,
    build_openverse_config,
    build_thai_queries,
    describe_openverse_plan,
)
from thai_spatial.data.collectors.pipeline import CollectionConfig
from thai_spatial.data.collectors.wikimedia_expansion import (
    AcquisitionPipeline,
    PlanCheckpoint,
    load_existing_records,
    render_stats_lines,
)
from thai_spatial.paths import CONFIG_DIR, PROJECT_ROOT
from thai_spatial.schemas import Domain, ImageRecord, ImageSource

DEFAULT_CONFIG_PATH = CONFIG_DIR / "data" / "collect_thai_openverse.yaml"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data_acq" / "openverse"
DEFAULT_EXISTING_ROOTS = (PROJECT_ROOT / "data", PROJECT_ROOT / "data_acq" / "wiki")
STORAGE_PREFIX = "thai_real/openverse"
MIN_EVIDENCE_CHOICES = ("script", "place", "query")

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Return the CLI parser for one Openverse expansion run."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.collect_openverse_thai",
        description="Collect a resumable Thai Openverse expansion (location x scene queries).",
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
        help="data root whose images.jsonl is deduplicated against; repeatable "
        f"(default: {' '.join(str(root) for root in DEFAULT_EXISTING_ROOTS)})",
    )
    parser.add_argument("--limit", type=int, default=None, help="stop after this many accepted images")
    parser.add_argument(
        "--max-results-per-query",
        type=int,
        default=DEFAULT_MAX_RESULTS_PER_QUERY,
        help=f"results requested per query (default: {DEFAULT_MAX_RESULTS_PER_QUERY}, max 240)",
    )
    parser.add_argument(
        "--max-requests",
        type=int,
        default=DEFAULT_MAX_REQUESTS,
        help=f"metadata request allowance for this run (default: {DEFAULT_MAX_REQUESTS}; "
        "anonymous Openverse allows 1000/day)",
    )
    parser.add_argument(
        "--min-evidence",
        choices=MIN_EVIDENCE_CHOICES,
        default="place",
        help="weakest Thai-provenance evidence a result may carry: script, place name or query only (default: place)",
    )
    parser.add_argument("--run-id", default=None, help="manifest directory name (default: timestamped)")
    parser.add_argument(
        "--strict-license",
        action="store_true",
        help="refuse aggregator-verified and share-alike claims (the frozen strict policy)",
    )
    parser.add_argument(
        "--restart-discovery",
        action="store_true",
        help="ignore a previous checkpoint and re-walk every query (accepted images still skip)",
    )
    parser.add_argument(
        "--max-consecutive-failures",
        type=int,
        default=None,
        help="stop after this many consecutive download failures (long detached runs want a higher "
        "tolerance than the config's default)",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config key that the config file already declares; repeatable",
    )
    parser.add_argument("--print-only", action="store_true", help="print the resolved query plan and stop")
    return parser


def _timestamped_run_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"


def _existing_roots(values: Sequence[str] | None) -> list[Path]:
    roots = [Path(value).expanduser() for value in (values or DEFAULT_EXISTING_ROOTS)]
    return [root.resolve() for root in roots]


def _with_aggregator_opt_in(config: ResolvedConfig) -> ResolvedConfig:
    """Trust Openverse's aggregator license metadata under the approved opt-in policy."""
    licenses = dict(config.data.get("licenses") or {})
    if licenses.get("aggregator_claims") == "opt_in":
        return config
    licenses["aggregator_claims"] = "opt_in"
    data = {**config.data, "licenses": licenses}
    return ResolvedConfig(data=data, source=config.source, sha256=content_hash(data))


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
    if not args.strict_license:
        base = _with_aggregator_opt_in(base)
    queries = build_thai_queries(max_results=args.max_results_per_query)
    return build_openverse_config(base, queries)


def _collection_config(config: ResolvedConfig) -> CollectionConfig:
    try:
        return CollectionConfig.from_mapping(
            config.section("collection"),
            domain=Domain.THAI_REAL,
            storage_prefix=STORAGE_PREFIX,
        )
    except ValueError as error:
        raise ConfigError(f"{config.source}: invalid collection section: {error}") from error


def _known_candidate_ids(records: Sequence[ImageRecord]) -> set[str]:
    return {f"{record.source.value}:{record.source_key}" for record in records}


def plan_lines(config: ResolvedConfig, data_root: Path, existing_roots: Sequence[Path]) -> list[str]:
    """Render the resolved query plan without touching the network or the data root."""
    plan = describe_openverse_plan(config)
    return [
        f"source: {ImageSource.OPENVERSE.value}",
        f"config: {config.source} (sha256 {config.sha256})",
        f"data_root: {data_root}",
        f"existing: {[str(root) for root in existing_roots]}",
        f"queries: {plan['queries']}",
        f"max_results_total: {plan['max_results']}",
        f"estimated_requests: {plan['estimated_requests']}",
        f"page_size: {plan['page_size']}",
        f"license_filter: {plan['license_filter']}",
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; returns the process exit code."""
    args = build_parser().parse_args(argv)
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    data_root = Path(args.data_root).expanduser()
    existing_roots = _existing_roots(args.existing)
    if args.limit is not None and args.limit < 1:
        print("error: --limit must be at least 1", file=sys.stderr)
        return 2
    try:
        config = _effective_config(args)
        if args.print_only:
            for line in plan_lines(config, data_root, existing_roots):
                print(line)
            return 0
        collection = _collection_config(config)
        policy = load_license_policy(config, accept_opt_in=not args.strict_license)
        plan = describe_openverse_plan(config)
        known_records = load_existing_records(existing_roots)
    except (ConfigError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    logger.info(
        "deduplicating against %d existing record(s) from %s",
        len(known_records),
        ", ".join(str(root) for root in existing_roots),
    )
    data_root.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or _timestamped_run_id("openverse-expansion")
    config.write_snapshot(data_root / "manifests" / run_id)
    checkpoint_path = data_root / "checkpoint.jsonl"
    if args.restart_discovery and checkpoint_path.exists():
        logger.warning("restarting discovery: ignoring %s", checkpoint_path)
        checkpoint_path.rename(checkpoint_path.with_name(f"{checkpoint_path.name}.{run_id}.bak"))
    checkpoint = PlanCheckpoint(checkpoint_path)
    telemetry: dict[str, Any] = {
        "queries": plan["queries"],
        "estimated_requests": plan["estimated_requests"],
    }
    adapter = OpenverseThailandAdapter(
        config,
        checkpoint=checkpoint,
        known_ids=_known_candidate_ids(known_records),
        telemetry=telemetry,
        min_evidence=args.min_evidence,
        max_requests=args.max_requests,
        max_query_failures=DEFAULT_MAX_QUERY_FAILURES,
    )
    pipeline = AcquisitionPipeline(
        data_root=data_root,
        config=collection,
        policy=policy,
        config_hash=config.sha256,
        run_id=run_id,
        source=ImageSource.OPENVERSE.value,
        known_records=known_records,
        progress=checkpoint,
        telemetry=telemetry,
    )
    logger.info(
        "starting %s into %s (%d queries, evidence>=%s, limit=%s, max_requests=%s)",
        ImageSource.OPENVERSE.value,
        data_root,
        plan["queries"],
        args.min_evidence,
        args.limit,
        args.max_requests,
    )
    manifest = pipeline.run(
        adapter,
        config,
        limit=args.limit,
        query_plan=[query.q for query in adapter.settings.queries],
    )
    stats = json.loads((data_root / "stats.json").read_text(encoding="utf-8"))
    for line in render_stats_lines(stats, stats_path=data_root / "stats.json", log_hint=str(data_root / "log.txt")):
        print(line)
    print(f"manifest: {pipeline.manifest_dir / 'manifest.json'}")
    print(f"run: {manifest.run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
