"""Provisional silver labels from two independent blind solvers (frozen pool).

Each candidate was blind-solved by GLM-5.3-Flash and Qwen4 without seeing the generator
answer. Definite agreement/disagreement forms a low-cost silver label; split or invalid
solver cases stay unsure. This is automated review evidence, not human ground truth and
not a substitute for the full multimodal assessor rubric.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_decisions(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("items") if isinstance(payload, dict) else payload
    return {str(row.get("pair_id") or row.get("candidate_id")): row for row in rows or [] if isinstance(row, dict)}


def build_labels(results: list[dict[str, Any]], decisions: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    labels = []
    for row in results:
        solvers = row.get("solvers") or {}
        valid = [solver for solver in solvers.values() if isinstance(solver, dict) and solver.get("valid")]
        agreements = [solver.get("agreement") for solver in valid]
        agree = sum(1 for value in agreements if value == "agree")
        disagree = sum(1 for value in agreements if value == "disagree")
        if len(valid) >= 2 and agree >= 2:
            verdict = "correct"
        elif len(valid) >= 2 and disagree >= 2:
            verdict = "incorrect"
        elif len(valid) == 1 and agreements and agreements[0] == "agree":
            verdict = "correct"
        elif len(valid) == 1 and agreements and agreements[0] == "disagree":
            verdict = "incorrect"
        else:
            verdict = "unsure"
        ambiguity = bool(row.get("comparison", {}).get("ambiguous")) or any(
            solver.get("ambiguity_flags") for solver in valid
        )
        decision = decisions.get(str(row.get("pair_id")), {})
        automated = str(decision.get("status") or decision.get("automated_status") or row.get("status") or "").lower()
        labels.append(
            {
                "candidate_id": row.get("pair_id"),
                "config": row.get("config"),
                "status": row.get("status"),
                "accepted": bool(row.get("selected")) or automated in ("selected", "accept", "accepted"),
                "verdict": verdict,
                "ambiguous": 1 if ambiguity else 0,
                "agreement_count": agree,
                "disagreement_count": disagree,
                "valid_solvers": len(valid),
                "cost_usd": sum(float(solver.get("cost_usd") or 0.0) for solver in valid),
            }
        )
    return labels


def summarize(labels: list[dict[str, Any]]) -> dict[str, Any]:
    by_config: dict[str, dict[str, Any]] = defaultdict(lambda: Counter())
    for row in labels:
        bucket = by_config[str(row.get("config"))]
        bucket["labels"] += 1
        bucket[f"verdict_{row['verdict']}"] += 1
        bucket[f"accepted_{int(bool(row['accepted']))}"] += 1
        bucket[f"ambiguous_{int(bool(row['ambiguous']))}"] += 1
        if row["accepted"] and row["verdict"] == "correct":
            bucket["accepted_correct"] += 1
        if row["accepted"] and row["verdict"] == "incorrect":
            bucket["accepted_incorrect"] += 1
        if not row["accepted"] and row["verdict"] == "correct":
            bucket["rejected_correct"] += 1
        if not row["accepted"] and row["verdict"] == "incorrect":
            bucket["rejected_incorrect"] += 1
    report: dict[str, Any] = {}
    for config, counts in sorted(by_config.items()):
        judged = counts["accepted_correct"] + counts["accepted_incorrect"]
        report[config] = {
            "labels": counts["labels"],
            "accepted": counts["accepted_1"],
            "accepted_correct": counts["accepted_correct"],
            "accepted_incorrect": counts["accepted_incorrect"],
            "rejected_correct": counts["rejected_correct"],
            "rejected_incorrect": counts["rejected_incorrect"],
            "unsure": counts["verdict_unsure"],
            "estimated_correctness_accepted": round(counts["accepted_correct"] / judged, 4) if judged else None,
            "false_accepts": counts["accepted_incorrect"],
            "false_rejects": counts["rejected_correct"],
            "ambiguity": counts["ambiguous_1"],
        }
    total = Counter()
    for config in report.values():
        for key in (
            "labels",
            "accepted",
            "accepted_correct",
            "accepted_incorrect",
            "rejected_correct",
            "rejected_incorrect",
            "unsure",
            "false_accepts",
            "false_rejects",
            "ambiguity",
        ):
            total[key] += int(config.get(key, 0))
    judged_total = total["accepted_correct"] + total["accepted_incorrect"]
    return {
        "labels": total["labels"],
        "accepted": total["accepted"],
        "estimated_correctness_accepted": round(total["accepted_correct"] / judged_total, 4) if judged_total else None,
        "false_accepts": total["false_accepts"],
        "false_rejects": total["false_rejects"],
        "unsure": total["unsure"],
        "by_config": report,
        "note": "Provisional dual-solver silver labels; automated, not human.",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--results", type=Path, default=_PROJECT_ROOT / "data_store/solver_comparison_current/results.jsonl"
    )
    parser.add_argument("--decisions", type=Path, default=_PROJECT_ROOT / "data_store/qc_variants2/records.json")
    parser.add_argument("--out-dir", type=Path, default=_PROJECT_ROOT / "data_store/silver_from_solvers")
    args = parser.parse_args(argv)
    labels = build_labels(_load_jsonl(args.results.resolve()), _load_decisions(args.decisions.resolve()))
    summary = summarize(labels)
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "labels.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[key for key in labels[0] if key != "cost_usd"])
        writer.writeheader()
        for row in labels:
            writer.writerow({key: value for key, value in row.items() if key != "cost_usd"})
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
