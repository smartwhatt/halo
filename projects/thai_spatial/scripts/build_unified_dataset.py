"""Build the unified Thai spatial-reasoning package from the two staged source partitions.

Reads the frozen real-image snapshot and the rendered 3D-scene snapshot from the staged
source roots, maps every row into the unified contract, writes the image/QA/scene/QUARANTINE
tables, then writes the package metadata (manifest, checksums, statistics, membership,
schema documentation, quality report) and the dataset card. Deletes each consumed source
shard after it is processed unless ``--keep-sources`` is given, because the two source
snapshots and the package do not fit on the build host's disk at the same time.

    python -m scripts.build_unified_dataset \\
        --real-root data_store/sources/real \\
        --rendered-root data_store/sources/rendered \\
        --out-dir data_store/unified_v1
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from thai_spatial.data.unified.build import (
    DEFAULT_DATASET_VERSION,
    DEFAULT_SHARD_BYTES,
    BuildConfig,
    build_unified_dataset,
)
from thai_spatial.data.unified.dataset_card import write_dataset_card
from thai_spatial.data.unified.package import write_package_checksums, write_package_metadata

#: The project directory that owns the staged sources and the build output.
PROJECT_DIR = Path(__file__).resolve().parents[1]

#: Staged source roots, relative to the project directory.
DEFAULT_REAL_ROOT = PROJECT_DIR / "data_store" / "sources" / "real"
DEFAULT_RENDERED_ROOT = PROJECT_DIR / "data_store" / "sources" / "rendered"
DEFAULT_OUT_DIR = PROJECT_DIR / "data_store" / "unified_v1"


def build_parser() -> argparse.ArgumentParser:
    """The build command's argument parser."""
    parser = argparse.ArgumentParser(
        prog="build_unified_dataset",
        description="Merge the frozen real-image and rendered-3D partitions into one unified package.",
    )
    parser.add_argument("--real-root", type=Path, default=DEFAULT_REAL_ROOT, help="staged real-partition root")
    parser.add_argument("--rendered-root", type=Path, default=DEFAULT_RENDERED_ROOT, help="staged rendered root")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="package directory (must be empty)")
    parser.add_argument("--dataset-version", default=DEFAULT_DATASET_VERSION)
    parser.add_argument("--seed", type=int, default=42, help="dedup/statistics seed recorded in the manifest")
    parser.add_argument("--shard-bytes", type=int, default=DEFAULT_SHARD_BYTES, help="target Parquet shard size")
    parser.add_argument("--keep-sources", action="store_true", help="keep the consumed source shards (uses more disk)")
    parser.add_argument("--limit-rendered-files", type=int, default=None, help="debug: only the first N shards")
    parser.add_argument("--limit-real-image-shards", type=int, default=None, help="debug: only the first N shards")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the build; returns 0 on success and 2 on a refused input or invalid source record."""
    args = build_parser().parse_args(argv)
    config = BuildConfig(
        real_root=args.real_root.expanduser().resolve(),
        rendered_root=args.rendered_root.expanduser().resolve(),
        out_dir=args.out_dir.expanduser().resolve(),
        dataset_version=args.dataset_version,
        seed=args.seed,
        shard_bytes=args.shard_bytes,
        delete_consumed_sources=not args.keep_sources,
        limit_rendered_files=args.limit_rendered_files,
        limit_real_image_shards=args.limit_real_image_shards,
    )
    try:
        result = build_unified_dataset(config)
        metadata = write_package_metadata(result, code_version=_code_version())
        card = write_dataset_card(
            result.out_dir,
            manifest=metadata.manifest,
            stats=metadata.stats,
            membership=metadata.membership,
            licenses=metadata.licenses,
        )
        write_package_checksums(result.out_dir)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"build_unified_dataset: {exc}", file=sys.stderr)
        return 2
    summary = result.to_dict()
    summary["card"] = str(card)
    summary["manifest"] = str(result.out_dir / "metadata" / "manifest.json")
    summary["stats"] = str(result.out_dir / "metadata" / "stats.json")
    summary["checksums"] = str(result.out_dir / "metadata" / "checksums.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _code_version() -> str:
    """The git commit of the checkout this command runs in, or ``unknown`` outside git."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(PROJECT_DIR), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        )
    except OSError:
        return "unknown"
    return completed.stdout.strip() if completed.returncode == 0 else "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
