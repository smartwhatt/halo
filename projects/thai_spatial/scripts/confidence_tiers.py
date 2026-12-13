"""Assign A/B/C confidence tiers from generation and verification evidence."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

RELIABLE_TASKS = {
    "relative_position",
    "multi_hop",
    "logical_composition",
    "perspective",
    "comparison",
    "spatial_counting",
}
UNRELIABLE_TASKS = {"depth_order"}
UNRELIABLE_ANSWERS = {"ordered"}


def load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def qa_key(record: dict[str, Any]) -> tuple[str, str]:
    return (str(record.get("image_id")), str(record.get("question_th")))


def candidate_map(records: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    result = {}
    for record in records:
        result[(str(record.get("image_id")), str(record.get("question_th")))] = record
    return result


def assign(
    candidates: list[dict[str, Any]],
    metamorphic: dict[str, bool],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    tier_a: list[dict[str, Any]] = []
    tier_b: list[dict[str, Any]] = []
    tier_c: list[dict[str, Any]] = []
    for candidate in candidates:
        selected = candidate.get("status") == "selected"
        answer = candidate.get("answer_symbolic") or {}
        answer_type = str(answer.get("type") or "unknown")
        task = str(candidate.get("task_type") or "unknown")
        verification = candidate.get("verification") or {}
        accepted = selected and bool(verification.get("accepted", selected))
        meta = metamorphic.get(str(candidate.get("question_th")))
        tier = "C"
        if accepted:
            tier = "B"
            reliable = (
                task in RELIABLE_TASKS and task not in UNRELIABLE_TASKS and answer_type not in UNRELIABLE_ANSWERS
            )
            if reliable:
                if answer_type == "direction" and meta is not True:
                    tier = "B"
                elif meta is False:
                    tier = "C"
                else:
                    tier = "A"
        record = dict(candidate)
        record["confidence_tier"] = tier
        record["metamorphic_pass"] = meta
        (tier_a if tier == "A" else tier_b if tier == "B" else tier_c).append(record)
    summary = {
        "tier_a": len(tier_a),
        "tier_b": len(tier_b),
        "tier_c": len(tier_c),
        "tier_a_task_types": dict(Counter(str(record.get("task_type")) for record in tier_a)),
        "tier_a_answer_types": dict(
            Counter(str((record.get("answer_symbolic") or {}).get("type")) for record in tier_a)
        ),
    }
    return tier_a, tier_b, tier_c, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--metamorphic", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    source = args.cache or args.run_dir / "vlm_candidates.jsonl"
    if args.cache:
        records = []
        for image in load(args.cache):
            records.extend(image.get("outcome", {}).get("candidates") or [])
    else:
        records = load(source)
    metamorphic = json.loads(args.metamorphic.read_text()) if args.metamorphic else {}
    tier_a, tier_b, tier_c, summary = assign(records, {str(key): bool(value) for key, value in metamorphic.items()})
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("tier_a", tier_a), ("tier_b", tier_b), ("tier_c", tier_c)):
        (out / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
