"""Merge parallel bulk-generation shards into one pilot directory.

`vlm_generate --shard-index/--shard-count` splits the image list; this script combines
the per-shard QA, candidate, rejection and stats artifacts so a bulk run behaves like a
single pilot and can feed the comparison builder and QC kit.

    python -m scripts.vlm_merge_shards --shards data/bulk/shard-0 data/bulk/shard-1 \
        --out-dir data/bulk/merged
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_FILES = ("vlm_qa.jsonl", "vlm_candidates.jsonl", "vlm_question_rejections.jsonl", "vlm_image_rejections.jsonl")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def merge_stats(stats_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-shard counters into one summary; rates are recomputed from totals."""
    if not stats_list:
        return {}
    images = sum(int(stat.get("images_processed", 0)) for stat in stats_list)
    accepted_images = sum(int(stat.get("accepted_images", 0)) for stat in stats_list)
    accepted_questions = sum(int(stat.get("accepted_questions", 0)) for stat in stats_list)
    cost = sum(float(stat.get("cost_usd", 0)) for stat in stats_list)
    counters: dict[str, Counter[str]] = {
        "task_types": Counter(),
        "difficulty": Counter(),
        "question_rejection_codes": Counter(),
        "candidate_rejection_codes": Counter(),
        "selected_reasoning_primitives": Counter(),
    }
    for stat in stats_list:
        for name, counter in counters.items():
            counter.update(stat.get(name, {}) or {})
    candidates_generated = sum(int(stat.get("candidates_generated", 0)) for stat in stats_list)
    candidates_selected = sum(int(stat.get("candidates_selected", 0)) for stat in stats_list)
    return {
        "dataset_version": stats_list[0].get("dataset_version"),
        "images_processed": images,
        "accepted_images": accepted_images,
        "image_acceptance_rate": round(accepted_images / images, 4) if images else None,
        "accepted_questions": accepted_questions,
        "valid_questions_per_image": round(accepted_questions / images, 3) if images else None,
        "rejected_questions": sum(int(stat.get("rejected_questions", 0)) for stat in stats_list),
        "question_rejection_codes": dict(counters["question_rejection_codes"]),
        "dropped_invalid_questions": sum(int(stat.get("dropped_invalid_questions", 0)) for stat in stats_list),
        "task_types": dict(counters["task_types"]),
        "difficulty": dict(counters["difficulty"]),
        "candidates_generated": candidates_generated,
        "candidates_selected": candidates_selected,
        "candidate_rejection_codes": dict(counters["candidate_rejection_codes"]),
        "selected_reasoning_primitives": dict(counters["selected_reasoning_primitives"]),
        "reasoning_diversity": len(counters["selected_reasoning_primitives"]),
        "cost_usd": round(cost, 6),
        "cost_per_accepted_question": round(cost / accepted_questions, 6) if accepted_questions else None,
        "shards": len(stats_list),
        "shard_stats": stats_list,
    }


def merge_shards(shards: list[Path], out_dir: Path) -> dict[str, Any]:
    """Write merged artifacts from every shard directory and return merged stats."""
    merged = {name: [] for name in _FILES}
    stats_list: list[dict[str, Any]] = []
    for shard in shards:
        for name in _FILES:
            merged[name].extend(_load_jsonl(shard / name))
        stats_path = shard / "vlm_stats.json"
        if stats_path.exists():
            stats_list.append(json.loads(stats_path.read_text(encoding="utf-8")))
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in merged.items():
        with (out_dir / name).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats = merge_stats(stats_list)
    (out_dir / "vlm_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stats = merge_shards([path.resolve() for path in args.shards], args.out_dir.resolve())
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
