"""Task-specific silver-quality diagnostics for a generation run."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def candidate_index(cache: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in load_jsonl(cache):
        for qa in (row.get("outcome") or {}).get("qa_records") or []:
            index[qa["question_th"]] = qa
    return index


def report(silver: list[dict[str, Any]], candidates: dict[str, dict[str, Any]]) -> dict[str, Any]:
    by_task: dict[str, dict[str, Any]] = defaultdict(lambda: defaultdict(float))
    by_answer: dict[str, dict[str, Any]] = defaultdict(lambda: defaultdict(float))
    unmatched = 0
    for row in silver:
        if row.get("status") != "selected":
            continue
        record = candidates.get(row["question"])
        if not record:
            unmatched += 1
            continue
        groups = [
            by_task[str(record.get("task_type") or "unknown")],
            by_answer[str((record.get("answer_symbolic") or {}).get("type") or "unknown")],
        ]
        for group in groups:
            group["accepted"] += 1
            if row.get("quarantine"):
                group["quarantine"] += 1
                continue
            verdict = row.get("verdict")
            if verdict == "correct":
                group["usable"] += 1
                group["correct"] += 1
            elif verdict == "incorrect":
                group["usable"] += 1
                group["incorrect"] += 1
            else:
                group["unsure"] += 1
            if row.get("ambiguous"):
                group["ambiguous"] += 1
            if row.get("thai_quality") is not None:
                group["thai_sum"] += float(row["thai_quality"])
                group["thai_n"] += 1

    def finish(groups: dict[str, dict[str, Any]]) -> dict[str, Any]:
        result = {}
        for name, values in sorted(groups.items()):
            usable = int(values["usable"])
            result[name] = {
                "accepted": int(values["accepted"]),
                "usable": usable,
                "correct": int(values["correct"]),
                "incorrect": int(values["incorrect"]),
                "unsure": int(values["unsure"]),
                "quarantine": int(values["quarantine"]),
                "ambiguous": int(values["ambiguous"]),
                "usable_correctness": round(values["correct"] / usable, 3) if usable else None,
                "quarantine_rate": round(values["quarantine"] / values["accepted"], 3) if values["accepted"] else None,
                "mean_thai": round(values["thai_sum"] / values["thai_n"], 2) if values["thai_n"] else None,
            }
        return result

    return {"by_task_type": finish(by_task), "by_answer_type": finish(by_answer), "unmatched": unmatched}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--silver", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = report(load_jsonl(args.silver), candidate_index(args.cache))
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
