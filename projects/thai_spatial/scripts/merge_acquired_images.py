"""Merge separately downloaded acquisition roots into the main image collection.

Each acquisition root is a directory with `images.jsonl` and an `images/` tree written
by a collector. The merge validates every record against the image schema, re-checks
the license decision, verifies file hashes, deduplicates exact copies (image id,
source key, SHA-256) and near copies (every carried perceptual hash within the dedup threshold)
against the target and the other sources, copies files into the target tree and
appends records atomically. Dry-run by default.

    python -m scripts.merge_acquired_images --target-root data \
        --source-root data_acq/yfcc --source-root data_acq/wiki --execute
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from thai_spatial.data.filtering.dedup import DedupConfig
from thai_spatial.schemas import ImageRecord

#: Windows longer than this keep the manifest diff reviewable.
_MAX_DETAILS = 200


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load one JSON-lines file; a missing file is an empty collection."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    """Stream one file through SHA-256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory_counts(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the domain and domain+source row counts an inventory report quotes."""
    by_domain: Counter[str] = Counter()
    by_pair: Counter[str] = Counter()
    total = 0
    for row in rows:
        total += 1
        domain = str(row.get("domain", ""))
        source = str(row.get("source", ""))
        by_domain[domain] += 1
        by_pair[f"{domain}/{source}"] += 1
    return {
        "total": total,
        "by_domain": dict(sorted(by_domain.items())),
        "by_domain_source": dict(sorted(by_pair.items())),
    }


@dataclass(frozen=True, kw_only=True)
class DuplicateHit:
    """Why a candidate row duplicates an image already in the inventory."""

    kind: Literal["exact", "near"]
    image_id: str
    detail: str


class DedupeIndex:
    """Exact and perceptual identity of accepted images, used to skip duplicates."""

    _EXACT_KEYS = ("image_id", "source_key")
    _HASH_KEYS = ("dhash", "phash")

    def __init__(self, duplicate_max_hamming: int | None = None) -> None:
        self._duplicate_max_hamming = (
            DedupConfig().duplicate_max_hamming if duplicate_max_hamming is None else duplicate_max_hamming
        )
        self._exact: dict[tuple[str, str], str] = {}
        self._hashes: dict[str, dict[str, int]] = {name: {} for name in self._HASH_KEYS}
        self._sha256: dict[str, str] = {}

    @classmethod
    def from_rows(cls, rows: Iterable[Mapping[str, Any]], *, duplicate_max_hamming: int | None = None) -> DedupeIndex:
        """Build an index over already accepted rows."""
        index = cls(duplicate_max_hamming=duplicate_max_hamming)
        for row in rows:
            index.add(row)
        return index

    def add(self, row: Mapping[str, Any]) -> None:
        """Index one accepted row (a repeated image id is ignored)."""
        image_id = str(row.get("image_id") or "")
        if not image_id:
            return
        for key in self._EXACT_KEYS:
            value = row.get(key)
            if value:
                self._exact.setdefault((key, str(value)), image_id)
        content = row.get("content") or {}
        sha256 = content.get("sha256")
        if sha256:
            self._sha256.setdefault(str(sha256), image_id)
        for name in self._HASH_KEYS:
            value = content.get(name)
            if value:
                self._hashes[name][image_id] = int(value, 16)

    def match(self, row: Mapping[str, Any]) -> DuplicateHit | None:
        """Return the known image a candidate row duplicates, or None."""
        for key in self._EXACT_KEYS:
            value = row.get(key)
            if not value:
                continue
            known = self._exact.get((key, str(value)))
            if known is not None:
                return DuplicateHit(kind="exact", image_id=known, detail=key)
        content = row.get("content") or {}
        sha256 = content.get("sha256")
        if sha256:
            known = self._sha256.get(str(sha256))
            if known is not None:
                return DuplicateHit(kind="exact", image_id=known, detail="sha256")
        within: dict[str, dict[str, int]] = {}
        for name in self._HASH_KEYS:
            value = content.get(name)
            if not value or not self._hashes[name]:
                continue
            candidate = int(value, 16)
            within[name] = {
                known_id: distance
                for known_id, known_hash in self._hashes[name].items()
                if (distance := (candidate ^ known_hash).bit_count()) <= self._duplicate_max_hamming
            }
        if not within:
            return None
        # A single hash matching is not enough: low-information images (sky, walls)
        # collide on dHash alone, so a perceptual duplicate must agree on every
        # hash the candidate carries, about the same image.
        common = set.intersection(*(set(candidates) for candidates in within.values()))
        if not common:
            return None
        known_id = min(common, key=lambda candidate_id: (sum(d[candidate_id] for d in within.values()), candidate_id))
        detail = ", ".join(f"{name} hamming {distances[known_id]}" for name, distances in sorted(within.items()))
        return DuplicateHit(kind="near", image_id=known_id, detail=detail)


def append_records_atomically(
    path: Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    expected_mtime_ns: int | None = None,
    expected_size: int | None = None,
) -> int:
    """Validate and append rows through a temp file + replace; return the row count.

    Every row is decoded through `ImageRecord` first, so a malformed row never
    reaches the manifest. The replace is guarded by the caller's read state: when
    the file changed since it was read, the merge aborts instead of dropping the
    other writer's records.
    """
    new_rows = [row for row in rows]
    if not new_rows:
        return 0
    encoded: list[bytes] = []
    for row in new_rows:
        encoded.append((json.dumps(ImageRecord.from_dict(dict(row)).to_dict(), ensure_ascii=False) + "\n").encode())
    if expected_mtime_ns is not None or expected_size is not None:
        stat = path.stat() if path.exists() else None
        current_mtime = stat.st_mtime_ns if stat is not None else None
        current_size = stat.st_size if stat is not None else None
        if (expected_mtime_ns, expected_size) != (current_mtime, current_size):
            raise RuntimeError(f"{path} changed while the merge ran; rerun to include the other writer's rows")
    existing = path.read_bytes() if path.exists() else b""
    if existing and not existing.endswith(b"\n"):
        raise RuntimeError(f"{path} does not end with a newline; refusing to append")
    backup = path.with_suffix(".jsonl.bak")
    if path.exists() and not backup.exists():
        shutil.copy2(path, backup)
    descriptor, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(existing)
            for line in encoded:
                handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return len(encoded)


def write_records_atomically(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Write rows as validated JSON lines through a temp file + replace."""
    decoded = [ImageRecord.from_dict(dict(row)).to_dict() for row in rows]
    encoded = [json.dumps(row, ensure_ascii=False) + "\n" for row in decoded]
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.writelines(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return len(encoded)


def write_json_atomically(path: Path, payload: Mapping[str, Any]) -> None:
    """Write one JSON document through a temp file + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def manifest_line_count(path: Path) -> int:
    """Count the non-empty JSON lines in one manifest."""
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def validate_manifest_tail(path: Path, count: int) -> int:
    """Re-decode the last `count` manifest lines; return how many validated."""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    tail = lines[-count:] if count else []
    for line in tail:
        ImageRecord.from_dict(json.loads(line))
    return len(tail)


@dataclass
class MergeReport:
    """Counts for one merge run, including every skip reason and the inventory shift."""

    added: int = 0
    skipped_duplicate: int = 0
    skipped_near_duplicate: int = 0
    skipped_invalid: int = 0
    skipped_license: int = 0
    skipped_missing_file: int = 0
    skipped_hash_mismatch: int = 0
    skipped_non_thai_geo: int = 0
    skipped_non_photographic: int = 0
    by_source: Counter[str] = field(default_factory=Counter)
    by_license: Counter[str] = field(default_factory=Counter)
    details: list[dict[str, str]] = field(default_factory=list)
    before: dict[str, Any] = field(default_factory=dict)
    after: dict[str, Any] = field(default_factory=dict)

    def record_skip(self, row: Mapping[str, Any], reason: str, *, source: str) -> None:
        """Count one skipped row and keep a reviewable detail line."""
        if len(self.details) < _MAX_DETAILS:
            self.details.append({"source": source, "image_id": str(row.get("image_id", "")), "reason": reason})

    def to_dict(self) -> dict[str, Any]:
        return {
            "added": self.added,
            "skipped_duplicate": self.skipped_duplicate,
            "skipped_near_duplicate": self.skipped_near_duplicate,
            "skipped_invalid": self.skipped_invalid,
            "skipped_license": self.skipped_license,
            "skipped_missing_file": self.skipped_missing_file,
            "skipped_hash_mismatch": self.skipped_hash_mismatch,
            "skipped_non_thai_geo": self.skipped_non_thai_geo,
            "skipped_non_photographic": self.skipped_non_photographic,
            "by_source": dict(self.by_source),
            "by_license": dict(self.by_license),
            "before": self.before,
            "after": self.after,
            "details": self.details,
        }


def merge_sources(
    *,
    target_root: Path,
    source_roots: Sequence[Path],
    execute: bool,
    accept_opt_in: bool = False,
) -> dict[str, Any]:
    """Merge acquisition roots into `target_root`; return the report."""
    target_images_path = target_root / "images.jsonl"
    target_stat = target_images_path.stat() if target_images_path.exists() else None
    target_rows = load_jsonl(target_images_path)
    index = DedupeIndex.from_rows(target_rows)
    report = MergeReport(before=inventory_counts(target_rows))
    new_rows: list[dict[str, Any]] = []
    for source_root in source_roots:
        rows = load_jsonl(source_root / "images.jsonl")
        for row in rows:
            try:
                record = ImageRecord.from_dict(row)
            except Exception as error:
                report.skipped_invalid += 1
                report.record_skip(row, f"invalid: {error}", source=str(source_root))
                continue
            license_info = row.get("license") or {}
            decision = license_info.get("decision")
            allowed = decision == "allow" or (accept_opt_in and decision == "opt_in")
            if not allowed or license_info.get("verified") is not True:
                report.skipped_license += 1
                report.record_skip(row, "license", source=str(source_root))
                continue
            duplicate = index.match(row)
            if duplicate is not None:
                if duplicate.kind == "near":
                    report.skipped_near_duplicate += 1
                    report.record_skip(
                        row, f"near-duplicate of {duplicate.image_id} ({duplicate.detail})", source=str(source_root)
                    )
                else:
                    report.skipped_duplicate += 1
                    report.record_skip(
                        row, f"duplicate of {duplicate.image_id} ({duplicate.detail})", source=str(source_root)
                    )
                continue
            source_file = source_root / record.content.storage_path
            if not source_file.is_file():
                report.skipped_missing_file += 1
                report.record_skip(row, "missing file", source=str(source_root))
                continue
            digest = sha256_file(source_file)
            if record.content.sha256 and digest != record.content.sha256:
                report.skipped_hash_mismatch += 1
                report.record_skip(row, "hash mismatch", source=str(source_root))
                continue
            target_file = target_root / record.content.storage_path
            if execute:
                target_file.parent.mkdir(parents=True, exist_ok=True)
                if not target_file.exists():
                    shutil.copy2(source_file, target_file)
            index.add(row)
            new_rows.append(row)
            report.added += 1
            report.by_source[str(row.get("source"))] += 1
            report.by_license[str(license_info.get("id"))] += 1
    if execute and new_rows:
        append_records_atomically(
            target_images_path,
            new_rows,
            expected_mtime_ns=target_stat.st_mtime_ns if target_stat is not None else None,
            expected_size=target_stat.st_size if target_stat is not None else None,
        )
    report.after = inventory_counts([*target_rows, *new_rows])
    return report.to_dict()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, action="append", required=True)
    parser.add_argument("--execute", action="store_true", help="copy files and append records (default: dry run)")
    parser.add_argument(
        "--accept-opt-in",
        action="store_true",
        help="also merge licence decisions recorded as opt_in (kept marked in each record)",
    )
    parser.add_argument("--report", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = merge_sources(
        target_root=args.target_root.resolve(),
        source_roots=[path.resolve() for path in args.source_root],
        execute=args.execute,
        accept_opt_in=args.accept_opt_in,
    )
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if args.report is not None:
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
