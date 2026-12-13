"""Prepare every deterministic post-training artifact from the private frozen real-image dataset.

The CPU-only path: verify the frozen Hub revision (downloading it only with --download), recover
validated ImageRecord/QARecord files and image files under the data root, then build the frozen SFT,
validation, offline-RL pool and mixed-training sets under the export root, each with a sealed
manifest. No GPU, no Halo import; the only network path is --download.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from thai_spatial.config import ConfigError, content_hash
from thai_spatial.data.export.halo_rows import ExportError
from thai_spatial.data.ingest.errors import IngestError
from thai_spatial.data.ingest.frozen_package import (
    DEFAULT_CONFIG_PATH,
    FrozenDatasetConfig,
    download_package,
    load_config_document,
    package_directory,
    resolve_api_revision,
    verify_package,
)
from thai_spatial.data.ingest.posttrain_sets import (
    GRPO_OUTPUT,
    GrpoInputs,
    PosttrainTargets,
    build_posttrain_sets,
)
from thai_spatial.data.ingest.record_recovery import recover_records
from thai_spatial.evaluation.config import load_eval_config
from thai_spatial.paths import CONFIG_DIR
from thai_spatial.paths import data_root as default_data_root
from thai_spatial.schemas import SchemaError

#: The environment variable a private-repository download reads its Hub token from.
HF_TOKEN_ENV = "HF_TOKEN"

#: The default export layout under the data root.
DEFAULT_EXPORT_DIR = "exports/posttrain-v1"

#: The evaluation config that owns the system prompt training and inference both send.
DEFAULT_SYSTEM_PROMPT_CONFIG = CONFIG_DIR / "eval" / "eval.yaml"


def build_parser() -> argparse.ArgumentParser:
    """The preparation command's argument parser."""
    parser = argparse.ArgumentParser(
        prog="prepare_posttrain",
        description="Verify the frozen real-image package, recover its records and build the frozen "
        "post-training sets with sealed manifests.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="preparation YAML config")
    parser.add_argument("--data-root", type=Path, default=None, help="root for images, records and raw cache")
    parser.add_argument(
        "--export-dir", type=Path, default=None, help=f"artifact root (default: data/<{DEFAULT_EXPORT_DIR}>)"
    )
    parser.add_argument("--raw-cache", type=Path, default=None, help="override the config's raw-cache directory")
    parser.add_argument(
        "--download",
        action="store_true",
        help="fetch the frozen revision from the Hub (network) and verify every sealed sha256",
    )
    parser.add_argument(
        "--system-prompt-config",
        type=Path,
        default=DEFAULT_SYSTEM_PROMPT_CONFIG,
        help="eval YAML whose system_prompt every SFT row opens with (single home of the prompt text)",
    )
    parser.add_argument("--seed", type=int, default=None, help="override the config's sampling seed")
    parser.add_argument("--thai-reasoning", type=Path, default=None, help="curated Thai reasoning SFT JSONL")
    parser.add_argument("--thai-replay", type=Path, default=None, help="optional Thai instruction replay SFT JSONL")
    parser.add_argument(
        "--grpo",
        action="store_true",
        help="join a calibration rollout set into Halo offline-GRPO image groups",
    )
    parser.add_argument("--completions", type=Path, default=None, help="rollout completions JSONL (policy-stamped)")
    parser.add_argument("--rewards", type=Path, default=None, help="scored reward JSONL, one row per completion")
    parser.add_argument(
        "--qa-selection",
        type=Path,
        default=None,
        help="calibration pool manifest with qa_ids, or a QA JSONL naming the questions to export",
    )
    parser.add_argument(
        "--grpo-out",
        type=Path,
        default=None,
        help=f"offline-GRPO JSONL to write (default: <export dir>/{GRPO_OUTPUT})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the preparation; returns 0 on success, 2 on a refused input or package."""
    args = build_parser().parse_args(argv)
    try:
        summary = prepare(args)
    except (ConfigError, ExportError, IngestError, SchemaError, FileNotFoundError) as exc:
        print(f"prepare_posttrain: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _grpo_inputs(args: argparse.Namespace, export: Path) -> GrpoInputs | None:
    """The offline-GRPO inputs a ``--grpo`` run joins; options outside that mode are refused, not ignored."""
    given = {
        "--completions": args.completions,
        "--rewards": args.rewards,
        "--qa-selection": args.qa_selection,
        "--grpo-out": args.grpo_out,
    }
    if not args.grpo:
        stray = sorted(name for name, value in given.items() if value is not None)
        if stray:
            raise IngestError(f"{stray} need --grpo; the offline-GRPO join does not run otherwise")
        return None
    missing = sorted(name for name, value in given.items() if value is None and name != "--grpo-out")
    if missing:
        raise IngestError(f"--grpo needs {missing}")
    return GrpoInputs(
        completions=args.completions,
        rewards=args.rewards,
        qa_selection=args.qa_selection,
        out=args.grpo_out or export / GRPO_OUTPUT,
    )


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    """Verify the package, recover the records and build every sealed post-training artifact."""
    document = load_config_document(args.config)
    dataset_config = FrozenDatasetConfig.from_mapping(document["dataset"])
    posttrain_mapping = dict(document["posttrain"])
    seed = args.seed if args.seed is not None else posttrain_mapping.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise IngestError("a sampling seed is required: pass --seed or set posttrain.seed in the config")
    posttrain_mapping["seed"] = seed
    targets = PosttrainTargets.from_mapping(posttrain_mapping)
    prompt_config = load_eval_config(args.system_prompt_config)
    root = Path(args.data_root).expanduser().resolve() if args.data_root else default_data_root()
    root.mkdir(parents=True, exist_ok=True)
    export = Path(args.export_dir).expanduser().resolve() if args.export_dir else root / DEFAULT_EXPORT_DIR
    raw_cache = Path(args.raw_cache).expanduser().resolve() if args.raw_cache else root / dataset_config.raw_cache
    package = package_directory(dataset_config, raw_cache)
    if args.download:
        resolve_api_revision(dataset_config, token=os.environ.get(HF_TOKEN_ENV) or None)
        download_package(dataset_config, package, token=os.environ.get(HF_TOKEN_ENV) or None)
    verified = verify_package(dataset_config, package)
    dataset_block = {
        "repo_id": dataset_config.repo_id,
        "revision": dataset_config.revision,
        "dataset_version": dataset_config.dataset_version,
        "schema_version": dataset_config.schema_version,
        "private": dataset_config.private,
        "api": verified["api"],
        "files": verified["files"],
    }
    config_hash = content_hash({"dataset": dataset_config.to_mapping(), "posttrain": targets.to_mapping()})
    recovered = recover_records(
        dataset_config,
        package,
        root,
        dataset=dataset_block,
        config_hash=config_hash,
    )
    sets = build_posttrain_sets(
        recovered.images,
        recovered.qa,
        data_root=root,
        export_dir=export,
        targets=targets,
        dataset=dataset_block,
        config_hash=config_hash,
        system_prompt=prompt_config.system_prompt,
        prompt_version=prompt_config.prompt_version,
        prompt_source=str(args.system_prompt_config),
        thai_reasoning=args.thai_reasoning,
        thai_replay=args.thai_replay,
        grpo=_grpo_inputs(args, export),
    )
    counts = recovered.manifest["counts"]
    return {
        "dataset": {
            "repo_id": dataset_config.repo_id,
            "revision": verified["api"]["sha"] if verified["api"] else dataset_config.revision,
            "api_verified": verified["api"] is not None,
            "private": dataset_config.private,
            "files_verified": len(verified["files"]),
            "bytes": verified["bytes"],
            "counts": verified["counts"],
        },
        "config": {
            "path": str(args.config),
            "hash": config_hash,
            "seed": targets.seed,
            "targets": targets.to_mapping(),
        },
        "data_root": str(root),
        "export_dir": str(export),
        "ingest": {
            "images": counts["images"],
            "image_bytes": counts["image_bytes"],
            "images_without_qa": counts["images_without_qa"],
            "qa": counts["qa"],
            "qa_by_split": counts["qa_by_split"],
            "qa_by_answer_type": recovered.manifest["qa"]["by_answer_type"],
            "qa_by_task_type": recovered.manifest["qa"]["by_task_type"],
            "qa_by_band": recovered.manifest["qa"]["by_band"],
            "audit_rows": counts["audit_rows"],
            "image_format_repairs": recovered.manifest["repairs"]["image_format"]["count"],
            "manifest": "manifests/ingest_manifest.json",
        },
        "sets": sets["counts"],
        "exclusion": sets["exclusion"],
        "thai_text": sets["thai_text"],
        "offline_grpo": sets["offline_grpo"],
        "targets_met": sets["targets_met"],
        "paths": sets["paths"],
        "system_prompt": sets["system_prompt"],
        "halo_compatibility": sets["halo_compatibility"],
        "manifests": sets["manifests"],
    }


if __name__ == "__main__":
    raise SystemExit(main())
