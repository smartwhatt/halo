"""Export cumulative Tier B from completed hero shards and summarize coverage."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=Path("data/hero_hybrid/state.json"))
    parser.add_argument("--manifest", type=Path, default=Path("data/images.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/hero_hybrid"))
    args = parser.parse_args()
    state = json.loads(args.state.read_text())
    labels = {}
    if args.manifest.is_file():
        for row in rows(args.manifest):
            labels[str(row.get("image_id"))] = (row.get("thai_relevance") or {}).get("label", "unknown")
    merged = {}
    done = []
    cost = 0.0
    for shard in state.get("shards", []):
        if shard.get("status") != "done":
            continue
        done.append(shard)
        cost += float(shard.get("cost") or 0.0)
        path = args.out_dir / f"shard-{shard['index']:03d}" / "final.jsonl"
        if not path.is_file():
            continue
        for row in rows(path):
            key = (str(row.get("image_id")), str(row.get("question_th")))
            merged[key] = row
    out = list(merged.values())
    (args.out_dir / "tier_b_latest.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in out), encoding="utf-8"
    )
    summary = {
        "shards_done": len(done),
        "images_done": sum(int(shard.get("images") or 0) for shard in done),
        "qa_tier_b": len(out),
        "qa_by_image_thai": dict(Counter(labels.get(str(row.get("image_id")), "unknown") for row in out)),
        "qa_by_program_kind": dict(Counter(str((row.get("program") or {}).get("kind")) for row in out)),
        "spent_usd": round(
            sum(float(shard.get("cost") or 0.0) for shard in state.get("shards", []) if shard.get("status") == "done"),
            4,
        ),
        "runner_spent_usd": state.get("spent_usd"),
        "budget_usd": state.get("budget_usd"),
        "pending_shards": sum(shard.get("status") == "pending" for shard in state.get("shards", [])),
    }
    (args.out_dir / "summary_latest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
