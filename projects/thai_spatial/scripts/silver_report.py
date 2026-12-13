"""Proxy validator metrics against independent multi-model silver labels.

Silver labels come from scripts.silver_assess (assessors never saw generator answers or
production validator decisions). They are automated review evidence, not human ground
truth. This command joins silver verdicts to the production decisions, writes the label
CSV consumed by scripts.validator_metrics, and reports configuration-level yield,
estimated correctness, false rejects/accepts and cost per valid question.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_decisions(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("items") if isinstance(payload, dict) else payload
    decisions: dict[str, dict[str, Any]] = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        candidate_id = row.get("pair_id") or row.get("candidate_id")
        if candidate_id:
            decisions[str(candidate_id)] = row
    return decisions


def _write_labels(silver: list[dict[str, Any]], out_dir: Path) -> Path:
    path = out_dir / "silver_labels_for_metrics.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "candidate_id",
                "verdict",
                "ambiguous",
                "thai_quality",
                "actual_difficulty",
                "grounding_ok",
                "notes",
            ],
        )
        writer.writeheader()
        for row in silver:
            if row.get("quarantine") or row.get("verdict") not in ("correct", "incorrect"):
                continue
            writer.writerow(
                {
                    "candidate_id": row.get("candidate_id"),
                    "verdict": row["verdict"],
                    "ambiguous": 1 if row.get("ambiguous") else 0,
                    "thai_quality": row.get("thai_quality"),
                    "actual_difficulty": row.get("actual_difficulty"),
                    "grounding_ok": "" if row.get("grounding_ok") is None else int(bool(row["grounding_ok"])),
                    "notes": "silver multi-model assessment; not human",
                }
            )
    return path


def summarize(
    silver: list[dict[str, Any]],
    decisions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    by_config: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "candidates": 0,
            "accepted": 0,
            "silver_correct": 0,
            "silver_incorrect": 0,
            "silver_unsure": 0,
            "quarantined": 0,
            "false_accepts": 0,
            "false_rejects": 0,
            "ambiguous": 0,
            "thai_scores": [],
            "cost_usd": 0.0,
        }
    )
    for row in silver:
        config = str(row.get("config") or "unknown")
        bucket = by_config[config]
        bucket["candidates"] += 1
        decision = decisions.get(str(row.get("candidate_id")), {})
        automated = str(decision.get("status") or decision.get("automated_status") or row.get("status") or "").lower()
        accepted = automated in ("selected", "accept", "accepted")
        if accepted:
            bucket["accepted"] += 1
        if row.get("quarantine"):
            bucket["quarantined"] += 1
            continue
        verdict = row.get("verdict")
        if verdict == "correct":
            bucket["silver_correct"] += 1
            if not accepted:
                bucket["false_rejects"] += 1
        elif verdict == "incorrect":
            bucket["silver_incorrect"] += 1
            if accepted:
                bucket["false_accepts"] += 1
        else:
            bucket["silver_unsure"] += 1
        if row.get("ambiguous"):
            bucket["ambiguous"] += 1
        if row.get("thai_quality") is not None:
            bucket["thai_scores"].append(float(row["thai_quality"]))
        bucket["cost_usd"] += float(row.get("cost_usd") or 0.0)
    report = {}
    for config, bucket in sorted(by_config.items()):
        labeled = bucket["silver_correct"] + bucket["silver_incorrect"]
        accepted_judged = bucket["silver_correct"] + bucket["silver_incorrect"]
        report[config] = {
            "candidates": bucket["candidates"],
            "accepted": bucket["accepted"],
            "quarantined": bucket["quarantined"],
            "silver_correct": bucket["silver_correct"],
            "silver_incorrect": bucket["silver_incorrect"],
            "silver_unsure": bucket["silver_unsure"],
            "estimated_correctness_accepted": (
                round(bucket["silver_correct"] / accepted_judged, 4) if accepted_judged else None
            ),
            "false_accepts": bucket["false_accepts"],
            "false_rejects": bucket["false_rejects"],
            "ambiguity_rate": (round(bucket["ambiguous"] / max(1, labeled), 4) if labeled else None),
            "mean_thai_quality": (
                round(sum(bucket["thai_scores"]) / len(bucket["thai_scores"]), 2) if bucket["thai_scores"] else None
            ),
            "cost_usd": round(bucket["cost_usd"], 4),
            "assessment_cost_per_valid": (
                round(bucket["cost_usd"] / bucket["silver_correct"], 6) if bucket["silver_correct"] else None
            ),
        }
    total_labeled = sum(b["silver_correct"] + b["silver_incorrect"] for b in by_config.values())
    total_correct = sum(b["silver_correct"] for b in by_config.values())
    total_quarantine = sum(1 for row in silver if row.get("quarantine"))
    return {
        "silver_labels": len(silver),
        "labeled": total_labeled,
        "quarantined": total_quarantine,
        "overall_correctness": round(total_correct / total_labeled, 4) if total_labeled else None,
        "by_config": report,
        "verdict_counts": dict(Counter(row.get("verdict") for row in silver)),
        "note": "Silver labels are independent multi-model automated assessments, not human verification.",
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--silver", type=Path, default=_PROJECT_ROOT / "data_store/silver_assessment/results.jsonl")
    parser.add_argument("--decisions", type=Path, default=_PROJECT_ROOT / "data_store/qc_variants2/records.json")
    parser.add_argument("--out-dir", type=Path, default=_PROJECT_ROOT / "data_store/silver_report")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    silver = _load_jsonl(args.silver.resolve())
    decisions = _load_decisions(args.decisions.resolve())
    labels = _write_labels(silver, out_dir)
    summary = summarize(silver, decisions)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metrics_out = out_dir / "validator_metrics"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.validator_metrics",
            "--labels",
            str(labels),
            "--decisions",
            str(args.decisions.resolve()),
            "--out",
            str(metrics_out),
        ],
        check=False,
    )
    lines = [
        "# Silver-label proxy assessment",
        "",
        "These are independent multi-model automated labels, not human verification.",
        "",
        f"- candidates assessed: {summary['silver_labels']}",
        f"- labeled: {summary['labeled']} · quarantined: {summary['quarantined']}",
        f"- overall estimated correctness: {summary['overall_correctness']}",
        "",
        "| config | accepted | silver correct | silver incorrect | est. correctness | "
        "false accepts | false rejects | ambiguity | Thai quality | cost |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for config, row in summary["by_config"].items():
        lines.append(
            f"| {config} | {row['accepted']} | {row['silver_correct']} | {row['silver_incorrect']} | "
            f"{row['estimated_correctness_accepted']} | {row['false_accepts']} | {row['false_rejects']} | "
            f"{row['ambiguity_rate']} | {row['mean_thai_quality']} | ${row['cost_usd']} |"
        )
    (out_dir / "silver_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
