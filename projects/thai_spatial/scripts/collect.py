"""Run one image source through the frozen collection pipeline.

    python -m scripts.collect --source open_images --config configs/data/collect_general.yaml \
        --data-root data_store/general --limit 500

The CLI resolves the config snapshot, applies the license policy, builds the
collection settings the pipeline consumes and dispatches to the source adapter;
`--print-only` shows that resolved plan without touching the network or creating
the data root. A rerun into the same data root resumes where the previous run
stopped, because the pipeline skips candidates already accepted or rejected.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from thai_spatial.config import ConfigError, ResolvedConfig, deep_merge, load_config, load_yaml
from thai_spatial.data.collectors.base import SourceAdapter
from thai_spatial.data.collectors.license import LicensePolicy
from thai_spatial.data.collectors.pipeline import CollectionConfig, ImageCollectionPipeline
from thai_spatial.data.collectors.report import write_contact_sheet
from thai_spatial.paths import CONFIG_DIR, DEFAULT_DATA_ROOT
from thai_spatial.paths import data_root as default_data_root
from thai_spatial.schemas import CollectionManifest, Domain, ImageRecord, ImageSource, read_jsonl

DEFAULT_CONFIG_PATHS: dict[ImageSource, Path] = {
    ImageSource.WIKIMEDIA_COMMONS: CONFIG_DIR / "data" / "collect_thai.yaml",
    ImageSource.FLICKR: CONFIG_DIR / "data" / "collect_thai.yaml",
    ImageSource.OPENVERSE: CONFIG_DIR / "data" / "collect_thai_openverse.yaml",
    ImageSource.OPEN_IMAGES: CONFIG_DIR / "data" / "collect_general.yaml",
    ImageSource.YFCC: CONFIG_DIR / "data" / "collect_thai_yfcc.yaml",
}
LICENSE_POLICY_PATH = CONFIG_DIR / "data" / "license_policy.yaml"

#: Source modules are imported on demand: an adapter owned by another branch must
#: not break collection from the sources that are present.
_ADAPTER_TARGETS: dict[ImageSource, tuple[str, str]] = {
    ImageSource.WIKIMEDIA_COMMONS: ("thai_spatial.data.collectors.wikimedia", "WikimediaAdapter"),
    ImageSource.FLICKR: ("thai_spatial.data.collectors.flickr", "FlickrAdapter"),
    ImageSource.OPENVERSE: ("thai_spatial.data.collectors.openverse", "OpenverseAdapter"),
    ImageSource.OPEN_IMAGES: ("thai_spatial.data.collectors.open_images", "OpenImagesAdapter"),
    ImageSource.YFCC: ("thai_spatial.data.collectors.yfcc", "YfccAdapter"),
}
#: Config section each source's adapter reads; the Wikimedia source uses the shorter name.
_CONFIG_SECTIONS: dict[ImageSource, str] = {
    ImageSource.WIKIMEDIA_COMMONS: "wikimedia",
    ImageSource.FLICKR: "flickr",
    ImageSource.OPENVERSE: "openverse",
    ImageSource.OPEN_IMAGES: "open_images",
    ImageSource.YFCC: "yfcc",
}
COLLECTABLE_SOURCES: tuple[ImageSource, ...] = tuple(_ADAPTER_TARGETS)
_QUERY_TEXT_KEYS = ("q", "search", "text", "category")


@dataclass(frozen=True, kw_only=True)
class CollectionPlan:
    """Everything a collection run resolved before it touches the network."""

    source: ImageSource
    config: ResolvedConfig
    config_path: Path
    data_root: Path
    domain: Domain
    storage_prefix: str
    collection: CollectionConfig
    policy: LicensePolicy
    run_id: str
    limit: int | None
    query_plan: list[str]


@dataclass(frozen=True, kw_only=True)
class CollectionRun:
    """One finished run and the artifacts it wrote."""

    plan: CollectionPlan
    manifest: CollectionManifest
    manifest_path: Path
    contact_sheet_path: Path | None


def build_adapter(source: ImageSource, config: ResolvedConfig, data_root: Path) -> SourceAdapter:
    """Construct the adapter for `source`, importing its module only when it is used."""
    module_name, class_name = _ADAPTER_TARGETS[source]
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise ConfigError(
            f"source {source.value!r} is unavailable: cannot import {module_name} ({error}); "
            "the adapter module must be present to collect from this source"
        ) from error
    adapter_class = getattr(module, class_name)
    try:
        if source in (ImageSource.OPEN_IMAGES, ImageSource.YFCC):
            return adapter_class(config, data_root)
        return adapter_class(config)
    except ConfigError:
        raise
    except ValueError as error:
        raise ConfigError(f"source {source.value!r} rejected its config: {error}") from error


def resolve_data_root(value: str | Path | None, *, create: bool) -> Path:
    """Resolve `--data-root` (or the project default); only a real run creates it."""
    if value is None:
        return default_data_root() if create else DEFAULT_DATA_ROOT
    path = Path(value).expanduser().resolve()
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def load_license_policy(config: ResolvedConfig, *, accept_opt_in: bool) -> LicensePolicy:
    """Merge the project's policy file with the config's optional `licenses` section."""
    base = load_yaml(LICENSE_POLICY_PATH)
    base_licenses = base.get("licenses")
    if not isinstance(base_licenses, Mapping):
        raise ConfigError(f"{LICENSE_POLICY_PATH} must hold a top-level licenses mapping")
    overlay = config.get("licenses", {})
    if not isinstance(overlay, Mapping):
        raise ConfigError(f"{config.source}: licenses must be a mapping")
    merged = deep_merge(base_licenses, overlay)
    if accept_opt_in:
        merged["accept_opt_in"] = True
    try:
        return LicensePolicy.from_mapping(merged)
    except ValueError as error:
        raise ConfigError(f"{config.source}: invalid license policy: {error}") from error


def resolve_domain(config: ResolvedConfig, override: str | Domain | None = None) -> Domain:
    """Return the run's curriculum domain, preferring an explicit override."""
    value: object = override if override is not None else config.get("domain")
    if not isinstance(value, str):
        raise ConfigError(f"{config.source} must set a top-level domain (thai_real|general_real|rendered)")
    try:
        return Domain(value)
    except ValueError as error:
        raise ConfigError(f"{config.source} has unknown domain {value!r}") from error


def _query_plan(config: ResolvedConfig, source: ImageSource) -> list[str]:
    section = config.get(_CONFIG_SECTIONS[source])
    queries: list[str] = []
    if isinstance(section, Mapping):
        for group in ("queries", "category_roots"):
            entries = section.get(group)
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if isinstance(entry, str):
                    queries.append(entry)
                elif isinstance(entry, Mapping):
                    text = next(
                        (entry[key] for key in _QUERY_TEXT_KEYS if isinstance(entry.get(key), str) and entry[key]),
                        "",
                    )
                    if text:
                        queries.append(text)
        if source is ImageSource.OPEN_IMAGES:
            queries.append(f"open_images:{section.get('split', 'validation')}")
    return queries


def _resolve_config_path(source: ImageSource, config_path: str | Path | None) -> Path:
    if config_path is not None:
        return Path(config_path).expanduser().resolve()
    return DEFAULT_CONFIG_PATHS[source]


def _validate_run_id(run_id: str) -> str:
    if not run_id or run_id in {".", ".."} or any(character in run_id for character in "/\\"):
        raise ConfigError(f"run id {run_id!r} must be a plain directory name")
    return run_id


def build_plan(
    *,
    source: ImageSource,
    config_path: str | Path | None = None,
    data_root: str | Path | None = None,
    limit: int | None = None,
    accept_opt_in: bool = False,
    run_id: str | None = None,
    domain: str | Domain | None = None,
    create_data_root: bool = True,
) -> CollectionPlan:
    """Resolve the source, config, policy and pipeline settings for one collection run."""
    if source not in _ADAPTER_TARGETS:
        choices = [candidate.value for candidate in COLLECTABLE_SOURCES]
        raise ConfigError(f"source {source.value!r} is not collectable; choose one of {choices}")
    resolved_path = _resolve_config_path(source, config_path)
    if not resolved_path.is_file():
        raise ConfigError(f"config file not found: {resolved_path}")
    config = load_config(resolved_path)
    configuration_domain = resolve_domain(config, domain)
    policy = load_license_policy(config, accept_opt_in=accept_opt_in)
    storage_prefix = f"{configuration_domain.value}/{source.value}"
    try:
        collection = CollectionConfig.from_mapping(
            config.section("collection"),
            domain=configuration_domain,
            storage_prefix=storage_prefix,
        )
    except ValueError as error:
        raise ConfigError(f"{resolved_path}: invalid collection section: {error}") from error
    if limit is not None and limit < 1:
        raise ConfigError(f"--limit must be at least 1, got {limit}")
    resolved_run_id = _validate_run_id(run_id or f"{source.value}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}")
    return CollectionPlan(
        source=source,
        config=config,
        config_path=resolved_path,
        data_root=resolve_data_root(data_root, create=create_data_root),
        domain=configuration_domain,
        storage_prefix=storage_prefix,
        collection=collection,
        policy=policy,
        run_id=resolved_run_id,
        limit=limit,
        query_plan=_query_plan(config, source),
    )


def accepted_records_for_run(data_root: Path, manifest: CollectionManifest) -> list[ImageRecord]:
    """Return the accepted records this run wrote, ordered by image id."""
    run_log = data_root / "manifests" / manifest.run_id / f"{manifest.source}.jsonl"
    accepted_ids: set[str] = set()
    if run_log.is_file():
        for line in run_log.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") == "accepted" and row.get("image_id"):
                accepted_ids.add(str(row["image_id"]))
    if not accepted_ids and manifest.counts.get("accepted", 0):
        raise FileNotFoundError(f"run log {run_log} is missing the accepted records of {manifest.run_id}")
    records = sorted(
        (record for record in read_jsonl(data_root / "images.jsonl", ImageRecord) if record.image_id in accepted_ids),
        key=lambda record: record.image_id,
    )
    if len(records) != len(accepted_ids):
        raise RuntimeError(
            f"run log {run_log} names {len(accepted_ids)} accepted image(s) but {data_root / 'images.jsonl'} holds "
            f"{len(records)} of them"
        )
    return records


def execute_plan(plan: CollectionPlan, *, contact_sheet: str | Path | None = None) -> CollectionRun:
    """Run the collection pipeline for `plan`, optionally writing a contact sheet."""
    adapter = build_adapter(plan.source, plan.config, plan.data_root)
    pipeline = ImageCollectionPipeline(
        data_root=plan.data_root,
        config=plan.collection,
        policy=plan.policy,
        config_hash=plan.config.sha256,
        run_id=plan.run_id,
    )
    manifest = pipeline.run(adapter, plan.config, limit=plan.limit, query_plan=plan.query_plan)
    manifest_path = pipeline.manifest_dir / "manifest.json"
    sheet_path: Path | None = None
    if contact_sheet is not None:
        records = accepted_records_for_run(plan.data_root, manifest)
        sheet_path = write_contact_sheet(records, plan.data_root, Path(contact_sheet).expanduser())
    return CollectionRun(plan=plan, manifest=manifest, manifest_path=manifest_path, contact_sheet_path=sheet_path)


def _human_bytes(size: int) -> str:
    if size < 1024**2:
        return f"{size / 1024:.1f} KiB"
    return f"{size / 1024**2:.1f} MiB"


def plan_lines(plan: CollectionPlan) -> list[str]:
    """Render the resolved plan as printable lines."""
    collection = plan.collection
    validation = collection.validation
    download = collection.download
    policy = plan.policy
    return [
        f"source: {plan.source.value}",
        f"config: {plan.config.source} (sha256 {plan.config.sha256})",
        f"adapter: {_ADAPTER_TARGETS[plan.source][0]}.{_ADAPTER_TARGETS[plan.source][1]}",
        f"domain: {plan.domain.value}",
        f"storage_prefix: {plan.storage_prefix}",
        f"data_root: {plan.data_root}",
        f"run_id: {plan.run_id}",
        f"limit: {plan.limit if plan.limit is not None else 'none'}",
        f"license policy: allow={list(policy.allow_families)} opt_in={list(policy.opt_in_families)} "
        f"accept_opt_in={policy.accept_opt_in} aggregator_claims={policy.aggregator_claims} "
        f"trusted={list(policy.trusted_license_sources)}",
        f"validation: {validation.min_width}x{validation.min_height} px min, "
        f"{validation.min_bytes}-{validation.max_bytes} bytes, formats={list(validation.allowed_formats)}",
        f"dedup: duplicate_max_hamming={collection.dedup.duplicate_max_hamming} "
        f"group_max_hamming={collection.dedup.group_max_hamming}",
        f"download: user_agent={download.user_agent!r} "
        f"min_host_interval={download.min_host_interval_seconds}s concurrency={download.concurrency} "
        f"max_bytes={download.max_bytes} max_retries={download.max_retries}",
        f"budget: max_run_bytes={collection.max_run_bytes} batch_size={collection.batch_size}",
        f"queries: {plan.query_plan or '—'}",
    ]


def summary_lines(run: CollectionRun) -> list[str]:
    """Render one finished run's counts, license/rejection breakdown and outputs."""
    manifest = run.manifest
    counts = manifest.counts
    lines = [
        f"source: {manifest.source}",
        f"run: {manifest.run_id}",
        f"discovered={counts.get('discovered', 0)} fetched={counts.get('fetched', 0)} "
        f"accepted={counts.get('accepted', 0)} rejected={sum(manifest.rejection_counts.values())} "
        f"skipped={counts.get('skipped', 0)}",
        f"bytes_accepted: {manifest.bytes_accepted} ({_human_bytes(manifest.bytes_accepted)})",
        f"elapsed: {manifest.duration_seconds:.1f}s",
    ]
    if manifest.license_counts:
        breakdown = ", ".join(f"{key}={value}" for key, value in sorted(manifest.license_counts.items()))
        lines.append(f"licenses: {breakdown}")
    if manifest.rejection_counts:
        lines.append(
            "rejections: " + ", ".join(f"{key}={value}" for key, value in sorted(manifest.rejection_counts.items()))
        )
    if manifest.errors:
        lines.append("errors: " + "; ".join(manifest.errors))
    if run.contact_sheet_path is not None:
        lines.append(f"contact_sheet: {run.contact_sheet_path}")
    lines.append(f"manifest: {run.manifest_path}")
    return lines


def _contact_sheet_path(value: str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else (Path.cwd() / path).resolve()


def build_parser() -> argparse.ArgumentParser:
    """Return the CLI parser for one collection run."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.collect",
        description="Collect images from one source into a data root through the frozen pipeline.",
    )
    parser.add_argument("--source", required=True, choices=[source.value for source in COLLECTABLE_SOURCES])
    parser.add_argument(
        "--config",
        default=None,
        help="config YAML; defaults to configs/data/collect_thai.yaml for Wikimedia/Flickr and "
        "collect_general.yaml for Open Images/Openverse",
    )
    parser.add_argument("--data-root", default=None, help="writable data root (default: project data_store)")
    parser.add_argument("--limit", type=int, default=None, help="stop once this many images are accepted")
    parser.add_argument("--run-id", default=None, help="manifest directory name (default: <source>-<UTC timestamp>)")
    parser.add_argument(
        "--accept-opt-in",
        action="store_true",
        help="admit CC BY-SA and aggregator-verified claims the policy marks as opt-in",
    )
    parser.add_argument("--contact-sheet", default=None, help="write an HTML contact sheet of this run's images")
    parser.add_argument("--print-only", action="store_true", help="print the resolved plan without a run")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; returns the process exit code."""
    args = build_parser().parse_args(argv)
    source = ImageSource(args.source)
    try:
        plan = build_plan(
            source=source,
            config_path=args.config,
            data_root=args.data_root,
            limit=args.limit,
            accept_opt_in=args.accept_opt_in,
            run_id=args.run_id,
            create_data_root=not args.print_only,
        )
        if args.print_only:
            for line in plan_lines(plan):
                print(line)
            return 0
        run = execute_plan(plan, contact_sheet=_contact_sheet_path(args.contact_sheet))
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for line in summary_lines(run):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
