"""Prepare the combined real+rendered post-training data from the private unified package.

The CPU-only path: verify the pinned package revision (downloading it only with ``--download``),
recover the native ImageRecord/QARecord files and their image files under the export root, then
write the combined system-prompt file, build the mixed 75/25 RL prompt pool, the fixed validation
selection and the sealed test selection, each with a deterministic manifest. No GPU and no Halo
import; ``--download`` is the only network path, and the dataset revision must be pinned so a run
can never read the repository head.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from thai_spatial.config import ConfigError
from thai_spatial.data.export.halo_rows import ExportError
from thai_spatial.data.ingest.combined_sets import (
    DEFAULT_COMBINED_CONFIG,
    RECORDS_DIR,
    CombinedPreparationError,
    build_combined_sets,
    configuration_hash,
    load_combined_config,
    read_package_qa_rows,
    sha256_file,
    snapshot_package,
)
from thai_spatial.data.ingest.unified_package import (
    DEFAULT_CONFIG_PATH,
    UnifiedPackageError,
    dataset_config,
    load_config_document,
    package_directory,
)
from thai_spatial.data.ingest.unified_recovery import RecoveryError, recover_unified_records
from thai_spatial.schemas import ImageRecord, QARecord, SchemaError, read_jsonl

#: The export directory name under the data root when ``--export-dir`` is not given.
DEFAULT_EXPORT_DIR = "combined-v1"

#: The package metadata files whose hashes identify the snapshot a run read.
PACKAGE_MANIFEST = "metadata/manifest.json"
PACKAGE_CHECKSUMS = "metadata/checksums.json"


def build_parser() -> argparse.ArgumentParser:
    """The preparation command's argument parser."""
    parser = argparse.ArgumentParser(
        prog="prepare_combined_posttrain",
        description="Verify the pinned unified package, recover its records and build the combined "
        "real+rendered RL pool and fixed evaluation sets with sealed manifests.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="pinned dataset YAML")
    parser.add_argument(
        "--combined-config",
        type=Path,
        default=DEFAULT_COMBINED_CONFIG,
        help="combined YAML holding the Thai system prompt and the rollout/pool/eval settings",
    )
    parser.add_argument(
        "--data-root", type=Path, required=True, help="root holding the raw package cache and the export"
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help=f"artifact root (default: <data-root>/{DEFAULT_EXPORT_DIR})",
    )
    parser.add_argument(
        "--raw-cache",
        type=Path,
        default=None,
        help="override the config's raw-cache directory (resolved under --data-root when relative)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="fetch the pinned revision from the Hub (network) and verify every sealed sha256",
    )
    parser.add_argument(
        "--limit-qa", type=int, default=None, help="debug: recover only the first N native question ids"
    )
    parser.add_argument(
        "--pool-rows", type=int, default=None, help="debug: override the configured RL pool size"
    )
    parser.add_argument(
        "--eval-per-source",
        type=int,
        default=None,
        help="debug: override the configured per-source size of both evaluation selections",
    )
    return parser


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    """Verify the package, recover its records and build every combined set; returns the summary."""
    config = dataset_config(load_config_document(args.config), config_path=args.config)
    combined = load_combined_config(args.combined_config)
    data_root = Path(args.data_root).expanduser().resolve()
    data_root.mkdir(parents=True, exist_ok=True)
    export = (
        Path(args.export_dir).expanduser().resolve()
        if args.export_dir is not None
        else data_root / DEFAULT_EXPORT_DIR
    )
    raw_cache = (
        Path(args.raw_cache).expanduser().resolve()
        if args.raw_cache is not None
        else data_root / config.raw_cache
    )
    package = package_directory(config, raw_cache)
    revision, revision_source, _package_manifest = snapshot_package(
        config, package, download=args.download
    )
    export.mkdir(parents=True, exist_ok=True)
    recovered = recover_unified_records(package, export, extract_images=True, limit_qa=args.limit_qa)
    images = list(read_jsonl(export / RECORDS_DIR / "images.jsonl", ImageRecord))
    qa = list(read_jsonl(export / RECORDS_DIR / "qa.jsonl", QARecord))
    unified_qa = read_package_qa_rows(package)
    dataset_block = {
        "repo_id": config.repo_id,
        "revision": revision,
        "revision_source": revision_source,
        "dataset_version": config.dataset_version,
        "schema_version": config.schema_version,
        "private": config.private,
        "package": {
            "manifest_sha256": sha256_file(package / PACKAGE_MANIFEST),
            "checksums_sha256": sha256_file(package / PACKAGE_CHECKSUMS),
        },
    }
    config_sha256 = sha256_file(args.config)
    combined_sha256 = sha256_file(args.combined_config)
    config_hash = configuration_hash(config, combined)
    sets = build_combined_sets(
        images,
        qa,
        unified_qa,
        recovered=recovered,
        export_dir=export,
        dataset=dataset_block,
        combined=combined,
        config_path=str(args.config),
        config_sha256=config_sha256,
        combined_config_path=str(args.combined_config),
        combined_config_sha256=combined_sha256,
        config_hash=config_hash,
        limit_qa=args.limit_qa,
        pool_rows=args.pool_rows,
        eval_per_source=args.eval_per_source,
    )
    return {
        "dataset": dataset_block,
        "config": {
            "path": str(args.config),
            "sha256": config_sha256,
            "combined_path": str(args.combined_config),
            "combined_sha256": combined_sha256,
            "hash": config_hash,
        },
        "data_root": str(data_root),
        "export_dir": str(export),
        "raw_cache": str(raw_cache),
        "package_dir": str(package),
        "download": bool(args.download),
        "system_prompt": sets["system_prompt"],
        "ingest": {
            "images": recovered.images,
            "qa": recovered.qa,
            "images_by_source": recovered.images_by_source,
            "qa_by_source": recovered.qa_by_source,
            "qa_by_split": recovered.qa_by_split,
            "limit_qa": args.limit_qa,
        },
        "counts": sets["counts"],
        "ids_sha256": sets["ids_sha256"],
        "paths": sets["paths"],
        "manifests": sets["manifests"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the preparation; returns 0 on success and 2 on a refused input or package."""
    args = build_parser().parse_args(argv)
    try:
        summary = prepare(args)
    except (
        CombinedPreparationError,
        ConfigError,
        ExportError,
        RecoveryError,
        SchemaError,
        UnifiedPackageError,
        FileNotFoundError,
    ) as exc:
        print(f"prepare_combined_posttrain: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
