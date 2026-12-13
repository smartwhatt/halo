"""Rebuild the frozen clean-validation document from the pinned v1.1.0 QA tables.

The combined arm froze its clean validation set with `thai_spatial.data.unified.clean_eval`
(per-source 400, seed 42, `val` split). The selection is deterministic, so rerunning this
script against dataset revision 6c696f3c reproduces the document byte for byte; the
selection hash in its builder manifest identifies it.

    python build_clean_val.py --qa-dir <dir with val/test parquet> --out-dir <dir>

Writes `clean_combined_val.json` (the self-contained document `scripts/evaluate_combined.py`
scores) and `clean_eval_summary.json`, and prints a small machine-readable report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

#: This file lives at competition/hero-20261213/repro/; the repo root is three levels up.
REPO_ROOT = Path(__file__).resolve().parents[3]

#: The project package that owns the clean-evaluation selection.
PROJECT_DIR = REPO_ROOT / "projects" / "thai_spatial"

#: QA rows read per Parquet batch.
QA_BATCH_ROWS = 8_192

#: Defaults frozen by the combined arm's `configs/posttrain/combined.yaml`.
PER_SOURCE = 400
SEED = 42

sys.path.insert(0, str(PROJECT_DIR))

from thai_spatial.data.unified.clean_eval import build_clean_eval_manifests  # noqa: E402


def _iter_qa_rows(qa_dir: Path) -> Iterator[dict[str, Any]]:
    """Stream every packaged QA row in sorted shard order."""
    shards = sorted(qa_dir.glob("*.parquet"))
    if not shards:
        raise SystemExit(f"build_clean_val: {qa_dir} holds no QA Parquet shards")
    for path in shards:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=QA_BATCH_ROWS):
            yield from batch.to_pylist()


def build_document(qa_dir: Path, *, per_source: int = PER_SOURCE, seed: int = SEED) -> tuple[Any, dict[str, Any]]:
    """Build both clean-evaluation documents and their summary from one QA directory."""
    clean = build_clean_eval_manifests(_iter_qa_rows(qa_dir), per_source=per_source, seed=seed)
    return clean, clean.summary


def _write_json(path: Path, payload: Any) -> None:
    """Write deterministic UTF-8 JSON with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def _ids_sha256(ids: list[str]) -> str:
    """A stable hash over sorted ids."""
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Build the frozen clean-validation document and print its identity."""
    parser = argparse.ArgumentParser(prog="build_clean_val", description=__doc__.splitlines()[0])
    parser.add_argument("--qa-dir", required=True, type=Path, help="directory holding the val and test QA parquet shards")
    parser.add_argument("--out-dir", required=True, type=Path, help="directory for the manifest documents")
    parser.add_argument("--per-source", type=int, default=PER_SOURCE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    clean, summary = build_document(args.qa_dir, per_source=args.per_source, seed=args.seed)
    val = clean.documents["clean_combined_val"]
    question_ids = [row["question_id"] for row in val["rows"]]

    _write_json(args.out_dir / "clean_combined_val.json", val)
    _write_json(args.out_dir / "clean_eval_summary.json", summary)

    report = {
        "out_dir": str(args.out_dir),
        "split": val["split"],
        "sealed": val["sealed"],
        "rows": len(val["rows"]),
        "realized": val["manifest"]["realized"],
        "per_source": args.per_source,
        "seed": args.seed,
        "selection_sha256": val["manifest"]["selection_sha256"],
        "question_ids_sha256": _ids_sha256(question_ids),
        "native_qa_ids_sha256": _ids_sha256(list(val["native_qa_ids"].values())),
    }
    print(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
