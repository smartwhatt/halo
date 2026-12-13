"""Export command: images + QA records into Halo SFT-VLM JSONL, offline-GRPO JSONL and a dataset repo.

Run from the project root:

    python -m scripts.export_halo --images data_store/images/image.jsonl \\
        --qa data_store/qa/qa.jsonl --completions data_store/rollouts/completions.jsonl \\
        --rewards data_store/rollouts/rewards.jsonl --out-dir data_store/exports/v1 \\
        --dataset-version v1

The command writes, under ``--out-dir``:

- ``halo/sft/{train,val,test}.jsonl`` — Halo SFT-VLM rows (one per QA record of that split).
- ``halo/offline_grpo/{train,val,test}.jsonl`` — Halo offline-GRPO image groups, split by the
  near-duplicate group hash (only when completions and rewards are given).
- ``data/*.parquet``, ``README.md`` and ``dataset_manifest.json`` — the HuggingFace dataset repo.
- ``halo_export_manifest.json`` — the export inputs, the answer format and the row counts.

Nothing is uploaded; ``scripts/publish_hf.py`` owns publishing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from thai_spatial.config import ConfigError, load_config
from thai_spatial.data.export.halo_offline_grpo import (
    SPLIT_NAMES,
    OfflineExport,
    build_offline_grpo_rows,
    write_halo_offline_grpo_jsonl,
)
from thai_spatial.data.export.halo_rows import (
    DEFAULT_ANSWER_CLOSE,
    DEFAULT_ANSWER_OPEN,
    DEFAULT_REASONING_PREFIX,
    AnswerFormat,
    ExportError,
)
from thai_spatial.data.export.halo_sft import build_sft_rows, write_halo_sft_jsonl
from thai_spatial.data.export.hf_dataset import DATASET_MANIFEST_FILE, export_dataset
from thai_spatial.schemas import ImageRecord, QARecord, SchemaError, read_jsonl

#: The manifest describing the export itself, beside the dataset manifest Halo's schema owns.
HALO_EXPORT_MANIFEST_FILE = "halo_export_manifest.json"

#: The Halo JSONL tree under the export root.
HALO_EXPORT_DIR = "halo"


def build_parser() -> argparse.ArgumentParser:
    """The export command's argument parser."""
    parser = argparse.ArgumentParser(
        prog="export_halo",
        description="Export collected images + Thai QA records into Halo SFT-VLM JSONL, offline-GRPO "
        "JSONL and a HuggingFace dataset repository.",
    )
    parser.add_argument("--images", required=True, type=Path, help="image.jsonl (ImageRecord lines)")
    parser.add_argument("--qa", required=True, type=Path, help="qa.jsonl (QARecord lines)")
    parser.add_argument("--out-dir", required=True, type=Path, help="export root (also the dataset repo root)")
    parser.add_argument("--dataset-version", required=True, help="version string recorded in the manifest")
    parser.add_argument("--seed", type=int, default=42, help="seed of the offline-GRPO group-hash split")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="offline-GRPO val split fraction")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="offline-GRPO test split fraction")
    parser.add_argument(
        "--config-snapshot",
        type=Path,
        default=None,
        help="directory of resolved YAML configs whose content hashes the manifest records",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="data root holding the stored images (default: THAI_SPATIAL_DATA_ROOT or data_store/)",
    )
    parser.add_argument("--completions", type=Path, default=None, help="sampled completions JSONL")
    parser.add_argument("--rewards", type=Path, default=None, help="scored reward JSONL, one per completion")
    parser.add_argument(
        "--drop-degenerate", action="store_true", help="drop offline-GRPO groups whose rewards are all equal"
    )
    parser.add_argument("--min-group-size", type=int, default=2, help="least completions per offline-GRPO group")
    parser.add_argument("--max-group-size", type=int, default=16, help="most completions per offline-GRPO group")
    parser.add_argument(
        "--group-size", type=int, default=None, help="expected completions per group (default: require equal sizes)"
    )
    parser.add_argument("--copy-images", action="store_true", help="copy image files into the dataset repo")
    parser.add_argument("--overwrite", action="store_true", help="replace a previous export in --out-dir")
    parser.add_argument(
        "--no-check-images", action="store_true", help="do not require each referenced image file to exist"
    )
    parser.add_argument("--reasoning-prefix", default=DEFAULT_REASONING_PREFIX, help="assistant reasoning label")
    parser.add_argument("--answer-open", default=DEFAULT_ANSWER_OPEN, help="opening tag of the final answer")
    parser.add_argument("--answer-close", default=DEFAULT_ANSWER_CLOSE, help="closing tag of the final answer")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the export; returns a process exit code (2 on a refused input)."""
    args = build_parser().parse_args(argv)
    try:
        summary = export(args)
    except (ConfigError, ExportError, SchemaError) as exc:
        print(f"export_halo: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def export(args: argparse.Namespace) -> dict[str, Any]:
    """Load the inputs, build every row, then write the dataset repo, the Halo JSONL and the manifests."""
    _check_arguments(args)
    answer_format = AnswerFormat(
        reasoning_prefix=args.reasoning_prefix,
        answer_open=args.answer_open,
        answer_close=args.answer_close,
    )
    images = list(read_jsonl(args.images, ImageRecord))
    qa = list(read_jsonl(args.qa, QARecord))
    if not images or not qa:
        raise ExportError(f"inputs hold {len(images)} images and {len(qa)} QA records; both must be non-empty")
    check_images = not args.no_check_images
    config_hashes = load_config_hashes(args.config_snapshot) if args.config_snapshot else {}
    inputs = {
        "images": _file_record(args.images),
        "qa": _file_record(args.qa),
        "completions": _file_record(args.completions) if args.completions else None,
        "rewards": _file_record(args.rewards) if args.rewards else None,
    }
    # Every row is built and validated before the first byte is written, so a bad input leaves no partial export.
    sft_rows = _build_halo_sft(
        images,
        qa,
        answer_format=answer_format,
        data_root=args.data_root,
        check_image_paths=check_images,
    )
    offline = _build_halo_grpo(images, qa, args, check_image_paths=check_images)
    created_at = _utc_now()
    out_dir: Path = args.out_dir.expanduser().resolve()
    manifest = export_dataset(
        images,
        qa,
        out_dir,
        args.dataset_version,
        seed=args.seed,
        config_hashes=config_hashes,
        data_root=args.data_root,
        copy_images=args.copy_images,
        check_image_paths=check_images,
        source_manifest_hashes=[record["sha256"] for record in inputs.values() if record is not None],
        created_at=created_at,
        overwrite=args.overwrite,
    )
    if args.overwrite:
        _clear_halo_exports(out_dir)
    sft_summary = _write_halo_sft(out_dir, sft_rows, answer_format=answer_format, check_image_paths=check_images)
    if offline is not None:
        _write_halo_grpo(out_dir, offline)
    _write_export_manifest(
        out_dir / HALO_EXPORT_MANIFEST_FILE,
        {
            "dataset_version": args.dataset_version,
            "created_at": created_at,
            "pipeline": "thai_spatial scripts.export_halo",
            "seed": args.seed,
            "val_ratio": args.val_ratio,
            "test_ratio": args.test_ratio,
            "answer_format": answer_format.to_dict(),
            "inputs": inputs,
            "config_hashes": config_hashes,
            "halo_sft": sft_summary,
            "halo_offline_grpo": _offline_summary(offline) if offline is not None else None,
            "dataset_manifest": DATASET_MANIFEST_FILE,
        },
    )
    return {
        "out_dir": str(out_dir),
        "dataset_version": manifest.dataset_version,
        "dataset": {
            "qa_by_split": manifest.qa_by_split,
            "total_images": manifest.total_images,
            "total_qa": manifest.total_qa,
            "manifest": str(out_dir / DATASET_MANIFEST_FILE),
        },
        "halo_sft": sft_summary,
        "halo_offline_grpo": _offline_summary(offline) if offline is not None else None,
        "answer_format": answer_format.to_dict(),
    }


def load_config_hashes(directory: str | Path) -> dict[str, str]:
    """Content hashes of every YAML config under ``directory``, keyed by its path relative to the directory."""
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise ExportError(f"--config-snapshot {root} is not a directory")
    files = sorted(path for path in root.rglob("*.yaml") if path.is_file())
    if not files:
        raise ExportError(f"--config-snapshot {root} holds no YAML config files")
    return {path.relative_to(root).as_posix(): load_config(path).sha256 for path in files}


def _check_arguments(args: argparse.Namespace) -> None:
    if (args.completions is None) != (args.rewards is None):
        raise ExportError("--completions and --rewards go together; give both to export offline-GRPO rows")
    if args.test_ratio < 0 or args.val_ratio < 0:
        raise ExportError(f"--test-ratio and --val-ratio must be non-negative, got {args.test_ratio}/{args.val_ratio}")
    if args.test_ratio + args.val_ratio >= 1.0:
        raise ExportError(f"--test-ratio={args.test_ratio} + --val-ratio={args.val_ratio} leaves no train fraction")
    if not 1 <= args.min_group_size <= args.max_group_size:
        raise ExportError(
            f"--min-group-size={args.min_group_size} must not exceed --max-group-size={args.max_group_size}"
        )
    if args.group_size is not None and not args.min_group_size <= args.group_size <= args.max_group_size:
        raise ExportError(f"--group-size={args.group_size} is outside [{args.min_group_size}, {args.max_group_size}]")


def _clear_halo_exports(out_dir: Path) -> None:
    """Remove this command's own Halo trees before an overwriting export (the dataset roots are replaced there)."""
    halo_dir = out_dir / HALO_EXPORT_DIR
    if halo_dir.is_dir():
        shutil.rmtree(halo_dir)
    (out_dir / HALO_EXPORT_MANIFEST_FILE).unlink(missing_ok=True)


def _build_halo_sft(
    images: list[ImageRecord],
    qa: list[QARecord],
    *,
    answer_format: AnswerFormat,
    data_root: str | Path | None,
    check_image_paths: bool,
) -> dict[str, list[dict[str, Any]]]:
    """Build and validate the SFT rows of every split; the train split must not be empty."""
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    for split in SPLIT_NAMES:
        rows = build_sft_rows(
            images,
            qa,
            data_root=data_root,
            answer_format=answer_format,
            splits=frozenset({split}),
            check_image_paths=check_image_paths,
        )
        if rows:
            rows_by_split[split] = rows
    if not rows_by_split.get("train"):
        raise ExportError(
            "the QA input has no train-split record, so Halo SFT would have no training rows; assign splits "
            "upstream or check QARecord.split"
        )
    return rows_by_split


def _write_halo_sft(
    out_dir: Path,
    rows_by_split: dict[str, list[dict[str, Any]]],
    *,
    answer_format: AnswerFormat,
    check_image_paths: bool,
) -> dict[str, Any]:
    """Write one JSONL per split present and return the counts summary."""
    counts: dict[str, int] = {}
    domains: Counter[str] = Counter()
    task_types: Counter[str] = Counter()
    files: dict[str, str] = {}
    for split, rows in rows_by_split.items():
        path = out_dir / HALO_EXPORT_DIR / "sft" / f"{split}.jsonl"
        write_halo_sft_jsonl(path, rows, answer_format=answer_format, check_image_paths=check_image_paths)
        counts[split] = len(rows)
        files[split] = str(path)
        domains.update(row["domain"] for row in rows)
        task_types.update(row["task_type"] for row in rows)
    return {
        "rows_by_split": counts,
        "rows_by_domain": dict(sorted(domains.items())),
        "rows_by_task_type": dict(sorted(task_types.items())),
        "files": files,
    }


def _build_halo_grpo(
    images: list[ImageRecord],
    qa: list[QARecord],
    args: argparse.Namespace,
    *,
    check_image_paths: bool,
) -> OfflineExport | None:
    """Join the completions and rewards into validated groups; ``None`` when they were not given."""
    if args.completions is None or args.rewards is None:
        return None
    return build_offline_grpo_rows(
        images,
        qa,
        _read_dict_rows(args.completions),
        _read_dict_rows(args.rewards),
        data_root=args.data_root,
        seed=args.seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        min_group_size=args.min_group_size,
        max_group_size=args.max_group_size,
        group_size=args.group_size,
        drop_degenerate=args.drop_degenerate,
        check_image_paths=check_image_paths,
    )


def _write_halo_grpo(out_dir: Path, offline: OfflineExport) -> None:
    """Write one JSONL per offline-GRPO split present."""
    for split in SPLIT_NAMES:
        rows = offline.rows_by_split[split]
        if rows:
            write_halo_offline_grpo_jsonl(out_dir / HALO_EXPORT_DIR / "offline_grpo" / f"{split}.jsonl", rows)


def _offline_summary(offline: OfflineExport) -> dict[str, Any]:
    return {
        "rows_by_split": {split: len(rows) for split, rows in offline.rows_by_split.items()},
        "group_size": offline.group_size,
        "dropped_degenerate": offline.dropped_degenerate,
        "groups_without_completions": offline.groups_without_completions,
        "total_groups": offline.total_rows,
    }


def _read_dict_rows(path: Path) -> list[dict[str, Any]]:
    """The reward/rollout agent's JSONL rows as mappings, naming the offending line."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ExportError(f"{path}:{line_number}: not valid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ExportError(f"{path}:{line_number}: expected a JSON object, got {type(row).__name__}")
            rows.append(row)
    return rows


def _write_export_manifest(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _file_record(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    return {"path": str(target), "sha256": _sha256_file(target), "bytes": target.stat().st_size}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


if __name__ == "__main__":
    raise SystemExit(main())
