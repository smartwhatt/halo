"""Merge one collected data root into another, content-addressed and resumable.

Collected images are content-addressed and their records carry data-root-relative
storage paths, so merging two collection roots is a file copy plus an append with a
SHA-256 dedupe. Re-running is safe: records already present in the target are
skipped. Source annotations (`annotations/<source>/<image_id>.json`) and rejection
logs are merged too, so the target remains a single self-consistent dataset.

    python -m scripts.merge_datasets --source data_store/pilot --target /data/thai
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from thai_spatial.schemas import CollectionRejection, ImageRecord, read_jsonl


def _load_images(root: Path) -> list[ImageRecord]:
    path = root / "images.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{root} has no images.jsonl")
    return list(read_jsonl(path, ImageRecord))


def _append_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for line in lines:
            handle.write(line + "\n")
        handle.flush()


def _copy_if_missing(source: Path, target: Path) -> bool:
    """Copy a file, skipping an identical existing target; returns whether bytes were copied."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return False
    shutil.copy2(source, target)
    return True


def merge_datasets(
    source: Path,
    target: Path,
    *,
    dry_run: bool = False,
    merge_rejections: bool = True,
) -> dict[str, Any]:
    """Merge `source` into `target`; returns the run statistics."""
    source_images = _load_images(source)
    target_images = _load_images(target) if (target / "images.jsonl").exists() else []
    known_sha = {record.content.sha256 for record in target_images}
    known_candidates = {f"{record.source.value}:{record.source_key}" for record in target_images}
    stats: dict[str, Any] = {
        "source_records": len(source_images),
        "target_records_before": len(target_images),
        "merged": 0,
        "skipped_duplicates": 0,
        "files_copied": 0,
        "bytes_copied": 0,
        "annotations_copied": 0,
        "rejections_merged": 0,
    }
    merged_records: list[ImageRecord] = []
    for record in source_images:
        candidate_id = f"{record.source.value}:{record.source_key}"
        annotation = source / "annotations" / record.source.value / f"{record.image_id}.json"
        annotation_target = target / "annotations" / record.source.value / annotation.name
        if record.content.sha256 in known_sha or candidate_id in known_candidates:
            stats["skipped_duplicates"] += 1
            if annotation.is_file() and not dry_run and _copy_if_missing(annotation, annotation_target):
                stats["annotations_copied"] += 1
            continue
        source_file = source / record.content.storage_path
        target_file = target / record.content.storage_path
        if not source_file.is_file():
            raise FileNotFoundError(f"{record.image_id}: stored file {source_file} is missing")
        if not dry_run:
            if _copy_if_missing(source_file, target_file):
                stats["files_copied"] += 1
                stats["bytes_copied"] += record.content.bytes
            if annotation.is_file() and _copy_if_missing(annotation, annotation_target):
                stats["annotations_copied"] += 1
        known_sha.add(record.content.sha256)
        known_candidates.add(candidate_id)
        merged_records.append(record)
        stats["merged"] += 1
    if merged_records and not dry_run:
        lines = [json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True) for record in merged_records]
        _append_lines(target / "images.jsonl", lines)
    if merge_rejections:
        source_rejections = source / "rejections.jsonl"
        target_rejections = target / "rejections.jsonl"
        if source_rejections.exists():
            seen: set[str] = set()
            if target_rejections.exists():
                seen = {rejection.candidate_id for rejection in read_jsonl(target_rejections, CollectionRejection)}
            fresh = []
            for rejection in read_jsonl(source_rejections, CollectionRejection):
                if rejection.candidate_id in seen:
                    continue
                seen.add(rejection.candidate_id)
                fresh.append(json.dumps(rejection.to_dict(), ensure_ascii=False, sort_keys=True))
            if fresh and not dry_run:
                _append_lines(target_rejections, fresh)
            stats["rejections_merged"] = len(fresh)
    stats["target_records_after"] = stats["target_records_before"] + stats["merged"]
    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="data root to merge from")
    parser.add_argument("--target", type=Path, required=True, help="data root to merge into")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-rejections", action="store_true", help="skip merging rejection logs")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        stats = merge_datasets(
            args.source.resolve(), args.target.resolve(), dry_run=args.dry_run, merge_rejections=not args.no_rejections
        )
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    for key, value in stats.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
