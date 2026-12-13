"""Build the question-semantics-corrected unified-v1.1.0 package from a published v1.0.0 package.

    python -m scripts.build_corrected_dataset \\
        --source-package data_store/unified_v1 \\
        --out-dir data_store/unified_v1_1

The source package is verified against its recorded checksums before anything is written, the
output directory must be fresh, and image/scene shards are copied byte-for-byte so the publisher
uploads only the changed QA and metadata files. `--skip-images` is a test/inspection aid: it
writes the metadata and QA tables plus `metadata/images_not_copied.json` instead of the image and
scene payloads, and produces a package that must not be published.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from thai_spatial.data.unified.corrected_package import (
    DATASET_VERSION,
    SOURCE_DATASET_VERSION,
    build_corrected_package,
)

#: The project directory that owns the built packages.
PROJECT_DIR = Path(__file__).resolve().parents[1]

#: Default package directories, relative to the project directory.
DEFAULT_SOURCE_PACKAGE = PROJECT_DIR / "data_store" / "unified_v1"
DEFAULT_OUT_DIR = PROJECT_DIR / "data_store" / "unified_v1_1"


def build_parser() -> argparse.ArgumentParser:
    """The corrected-build command's argument parser."""
    parser = argparse.ArgumentParser(
        prog="build_corrected_dataset",
        description="Build unified-v1.1.0 by applying the question-semantics corrections to a v1.0.0 package.",
    )
    parser.add_argument("--source-package", type=Path, default=DEFAULT_SOURCE_PACKAGE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dataset-version", default=DATASET_VERSION)
    parser.add_argument(
        "--source-dataset-version",
        default=SOURCE_DATASET_VERSION,
        help="the version the source package must record (default: %(default)s)",
    )
    parser.add_argument(
        "--skip-images",
        action="store_true",
        help="do not copy image/scene shards (test/inspection only; the result must not be published)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the corrected build; returns 0 on success and 2 on a refused source or target."""
    args = build_parser().parse_args(argv)
    source_package = args.source_package.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    try:
        result = build_corrected_package(
            source_package,
            out_dir,
            source_dataset_version=args.source_dataset_version,
            dataset_version=args.dataset_version,
            copy_images=not args.skip_images,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"build_corrected_dataset: {exc}", file=sys.stderr)
        return 2
    summary = {
        "out_dir": str(result.out_dir),
        "dataset_version": args.dataset_version,
        "counts": result.counts,
        "corrected": result.corrected,
        "quarantined": result.quarantined,
        "manifest": str(result.manifest_path),
        "corrections_manifest": str(result.corrections_manifest),
        "copied_images": not args.skip_images,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
