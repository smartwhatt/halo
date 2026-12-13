"""Score real and rendered completions with one reward and write Halo offline-GRPO rewards.

    python -m scripts.score_combined_completions --qa qa.jsonl --completions completions.jsonl \
        --config configs/rl/rewards.yaml --output rewards.jsonl --summary summary.json

Input rows are `{"qa_id", "sample_index", "completion"}` read by the real-image scorer's
`read_completions`, so both CLIs accept the same file. Output rows carry the source label for
diagnostics; the summary reports overall and per-source statistics and group saturation.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scripts.score_completions import CompletionRow, read_completions
from thai_spatial.config import ConfigError, ResolvedConfig, load_config
from thai_spatial.rewards.combined import RewardBreakdown, is_rendered, score_combined_completion
from thai_spatial.rewards.components import RewardConfig
from thai_spatial.schemas import QARecord, read_jsonl

#: Diagnostics source label per QA domain, and the per-source summary keys in this order.
_SOURCES = ("real", "rendered")
_ROUND_DIGITS = 6


def read_qa(path: str | Path) -> dict[str, QARecord]:
    """Read validated QA records by qa_id; a repeated qa_id raises `ValueError` naming it."""
    records: dict[str, QARecord] = {}
    for record in read_jsonl(path, QARecord):
        if record.qa_id in records:
            raise ValueError(f"{path}: duplicate qa_id {record.qa_id!r}")
        records[record.qa_id] = record
    return records


def score_rows(
    completions: Sequence[CompletionRow],
    qa_by_id: Mapping[str, QARecord],
    config: RewardConfig,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Score completions in deterministic (qa_id, sample_index) order; unknown ids and repeats raise."""
    ordered = sorted(completions, key=lambda row: (row.qa_id, row.sample_index))
    seen: set[tuple[str, int]] = set()
    for row in ordered:
        if row.qa_id not in qa_by_id:
            raise ValueError(f"completions line {row.source_line}: unknown qa_id {row.qa_id!r}")
        key = (row.qa_id, row.sample_index)
        if key in seen:
            raise ValueError(
                f"completions line {row.source_line}: duplicate (qa_id={row.qa_id!r}, sample_index={row.sample_index})"
            )
        seen.add(key)
    if limit is not None:
        ordered = ordered[:limit]
    rows: list[dict[str, Any]] = []
    for row in ordered:
        qa = qa_by_id[row.qa_id]
        breakdown = score_combined_completion(row.completion, qa, config)
        rows.append(_reward_row(row, qa, breakdown))
    return rows


def summarize(rows: Sequence[Mapping[str, Any]], *, resolved: ResolvedConfig | None = None) -> dict[str, Any]:
    """Aggregate scored rows overall and per source: reward shape, rates, component means, group saturation."""
    summary: dict[str, Any] = {
        "count": len(rows),
        "reward": _stats([float(row["reward"]) for row in rows]),
        "correctness_rate": _mean([1.0 if row["correct"] else 0.0 for row in rows]),
        "compliance_rate": _mean([1.0 if row["compliant"] else 0.0 for row in rows]),
        "components": _component_means(rows),
        "groups": _group_stats(rows),
        "sources": {
            source: _source_summary([row for row in rows if row["source"] == source]) for source in _SOURCES
        },
        "warnings": _warnings(rows),
    }
    if resolved is not None:
        summary["config"] = {"path": resolved.source, "sha256": resolved.sha256}
    return summary


def main(argv: list[str] | None = None) -> int:
    """Entry point; configuration, join and reward errors exit through argparse with status 2."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    try:
        resolved = load_config(args.config)
        reward_config = RewardConfig.from_mapping(resolved.data)
        qa_by_id = read_qa(args.qa)
        completions = read_completions(args.completions)
        rows = score_rows(completions, qa_by_id, reward_config, limit=args.limit)
    except (ConfigError, ValueError) as exc:
        parser.error(str(exc))
    _write_jsonl(Path(args.output), rows)
    _write_json(Path(args.summary), summarize(rows, resolved=resolved))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.score_combined_completions",
        description="Score real and rendered rollout completions with the combined deterministic reward.",
    )
    parser.add_argument("--qa", required=True, help="QA records JSONL (QARecord schema, either source)")
    parser.add_argument(
        "--completions",
        required=True,
        help='completions JSONL rows {"qa_id": str, "sample_index": int, "completion": str}',
    )
    parser.add_argument("--config", required=True, help="reward YAML config (configs/rl/rewards.yaml)")
    parser.add_argument("--output", required=True, help="rewards JSONL path to write")
    parser.add_argument("--summary", required=True, help="summary JSON path to write")
    parser.add_argument("--limit", type=int, default=None, help="score at most N completions after ordering")
    return parser


def _source(qa: QARecord) -> str:
    return "rendered" if is_rendered(qa) else "real"


def _reward_row(completion: CompletionRow, qa: QARecord, breakdown: RewardBreakdown) -> dict[str, Any]:
    where = f"reward row ({completion.qa_id}, sample_index {completion.sample_index})"
    reward = _finite(breakdown.total, f"{where}: reward")
    components = {name: _finite(score, f"{where}: component {name}") for name, score in breakdown.components.items()}
    weights = {name: _finite(weight, f"{where}: weight {name}") for name, weight in breakdown.weights.items()}
    language_score = _finite(breakdown.language_score, f"{where}: language_score")
    return {
        "qa_id": completion.qa_id,
        "sample_index": completion.sample_index,
        "reward": _round(reward),
        "correct": breakdown.correct,
        "compliant": breakdown.compliant,
        "components": {name: _round(score) for name, score in sorted(components.items())},
        "weights": {name: _round(weight) for name, weight in sorted(weights.items())},
        "language_score": _round(language_score),
        "extracted": breakdown.extracted,
        "issues": list(breakdown.issues),
        "source": _source(qa),
    }


def _finite(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{where} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{where} is not finite ({number!r})")
    return number


def _source_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "count": len(rows),
        "reward": _stats([float(row["reward"]) for row in rows]),
        "correctness_rate": _mean([1.0 if row["correct"] else 0.0 for row in rows]),
        "compliance_rate": _mean([1.0 if row["compliant"] else 0.0 for row in rows]),
        "components": _component_means(rows),
        "groups": _group_stats(rows),
    }


def _component_means(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    names = sorted({name for row in rows for name in row["components"]})
    return {
        name: _round(_mean([float(row["components"][name]) for row in rows if name in row["components"]]))
        for name in names
    }


def _group_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rewards_by_group: dict[str, set[float]] = {}
    for row in rows:
        rewards_by_group.setdefault(str(row["qa_id"]), set()).add(float(row["reward"]))
    count = len(rewards_by_group)
    saturated = sum(1 for rewards in rewards_by_group.values() if len(rewards) == 1)
    return {
        "count": count,
        "saturated": saturated,
        "saturated_rate": _round(saturated / count) if count else 0.0,
    }


def _warnings(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    if not rows:
        return ["no completions were scored"]
    rewards = [float(row["reward"]) for row in rows]
    if len(rewards) > 1 and len(set(rewards)) == 1:
        return [f"all rewards are identical ({rewards[0]:.6f}); check the config, the completions and the qa join"]
    return []


def _stats(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    ordered = sorted(values)
    return {
        "mean": _round(_mean(ordered)),
        "median": _round(_median(ordered)),
        "min": _round(ordered[0]),
        "max": _round(ordered[-1]),
    }


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _median(ordered: Sequence[float]) -> float:
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _round(value: float) -> float:
    rounded = round(float(value), _ROUND_DIGITS)
    return 0.0 if rounded == 0.0 else rounded


# Same JSONL/JSON encoding as scripts/score_completions.py: sorted keys and a trailing newline
# keep two runs over the same inputs byte-identical.
def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
