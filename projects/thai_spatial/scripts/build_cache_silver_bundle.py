"""Build a blind-assessment bundle from cached per-image generation outcomes."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

cache = Path(sys.argv[1])
out = Path(sys.argv[2])
images = Path(sys.argv[3])
rows = [json.loads(line) for line in cache.read_text().splitlines() if line.strip()]
by_image: dict[str, dict] = {}
for row in rows:
    by_image.setdefault(str(row.get("image_id")), row)
selected: list[dict] = []
rejected: list[dict] = []
for row in by_image.values():
    outcome = row.get("outcome") or {}
    for qa in outcome.get("qa_records") or []:
        record = dict(qa)
        record.setdefault("status", "selected")
        record["_image_id"] = row.get("image_id")
        selected.append(record)
    for candidate in outcome.get("candidates") or []:
        if candidate.get("status") != "selected":
            record = dict(candidate)
            record.setdefault("status", "rejected")
            record["_image_id"] = row.get("image_id")
            rejected.append(record)
random.Random(17).shuffle(rejected)
sample = selected + rejected[:20]
candidates = []
for index, row in enumerate(sample):
    candidates.append(
        {
            "candidate_id": f"iter50b::{index}::{row['_image_id']}",
            "image_id": row["_image_id"],
            "config": "iter50b_strict_partial",
            "status": row["status"],
            "question": row.get("question_th"),
            "answer_th": row.get("answer_th"),
            "answer_symbolic": row.get("answer_symbolic"),
            "task_type": row.get("task_type"),
            "difficulty_band": row.get("difficulty_band"),
            "image": {"preview": ""},
        }
    )
out.write_text(json.dumps({"candidates": candidates}, ensure_ascii=False), encoding="utf-8")
print("sample", len(candidates), "selected", len(selected), "rejected_sample", len(rejected[:20]))
