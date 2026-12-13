"""Build a blind assessment bundle from a vlm_candidates.jsonl run."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

run = Path(sys.argv[1])
out = Path(sys.argv[2])
rows = [json.loads(line) for line in (run / "vlm_candidates.jsonl").read_text().splitlines() if line.strip()]
selected = [row for row in rows if row.get("status") == "selected"]
rejected = [row for row in rows if row.get("status") == "rejected"]
random.Random(11).shuffle(rejected)
sample = selected + rejected[:50]
candidates = []
for index, row in enumerate(sample):
    candidates.append(
        {
            "candidate_id": f"iter50::{index}::{row.get('image_id')}",
            "image_id": row.get("image_id"),
            "config": "iter50_advisory",
            "status": row.get("status"),
            "question": row.get("question_th"),
            "answer_th": row.get("answer_th"),
            "answer_symbolic": row.get("answer_symbolic"),
            "task_type": row.get("task_type"),
            "difficulty_band": row.get("difficulty_band"),
            "image": {"preview": ""},
        }
    )
out.write_text(json.dumps({"candidates": candidates}, ensure_ascii=False), encoding="utf-8")
print("sample", len(candidates), "selected", len(selected), "rejected", len(rejected[:50]))
