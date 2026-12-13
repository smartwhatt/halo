"""Join QA records with rollout completions, score them, write offline-GRPO rewards.

Run from the project root:

    python -m scripts.score_completions \
        --qa data/qa.jsonl --completions runs/rollouts/completions.jsonl \
        --config configs/rl/rewards.yaml \
        --output runs/rollouts/rewards.jsonl --summary runs/rollouts/summary.json

Completions JSONL rows are `{"qa_id", "sample_index", "completion"}`; extra fields
are ignored. Output rows are ordered by (qa_id, sample_index), so two runs over the
same inputs produce byte-identical rewards and summaries. The summary holds per-sample
reward and component statistics plus per-question group statistics for empirical
difficulty; the reward JSONL row contract is fixed.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thai_spatial.config import ConfigError, ResolvedConfig, load_config
from thai_spatial.rewards.components import RewardConfig
from thai_spatial.rewards.composite import RewardBreakdown, score_completion
from thai_spatial.schemas import QARecord, read_jsonl

_PERCENTILES = (10, 50, 90)
_ROUND_DIGITS = 6


@dataclass(frozen=True)
class CompletionRow:
    """One rollout completion read from the completions JSONL."""

    qa_id: str
    sample_index: int
    completion: str
    source_line: int


def read_completions(path: str | Path) -> list[CompletionRow]:
    """Read completions JSONL; a malformed row raises `ValueError` naming its line."""
    rows: list[CompletionRow] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(_decode_completion(stripped, path, line_number))
    return rows


def score_rows(
    completions: Sequence[CompletionRow],
    qa_by_id: Mapping[str, QARecord],
    config: RewardConfig,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Score completions in deterministic (qa_id, sample_index) order; unknown ids raise."""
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
    return [_reward_row(row, score_completion(row.completion, qa_by_id[row.qa_id], config)) for row in ordered]


def summarize(rows: Sequence[Mapping[str, Any]], *, resolved: ResolvedConfig | None = None) -> dict[str, Any]:
    """Aggregate scored rows: component stats, per-question group statistics and warnings.

    Group statistics are computed per `qa_id` over that question's scored samples: they
    are what the empirical-difficulty analysis needs (a mixed group is a usable GRPO
    row, a zero-variance group carries no policy gradient, an all-wrong group is a
    label-review candidate). The reward JSONL row contract is not changed by them.
    """
    rewards = [float(row["reward"]) for row in rows]
    component_names = sorted({name for row in rows for name in row["components"]})
    summary: dict[str, Any] = {
        "count": len(rows),
        "reward": _stats(rewards),
        "components": {
            name: _stats([float(row["components"][name]) for row in rows if name in row["components"]])
            for name in component_names
        },
        "correctness_rate": _mean([1.0 if row["correct"] else 0.0 for row in rows]),
        "compliance_rate": _mean([1.0 if row["compliant"] else 0.0 for row in rows]),
        "issue_counts": dict(sorted(Counter(issue for row in rows for issue in row["issues"]).items())),
        "groups": _group_statistics(rows),
        "warnings": _warnings(rows, rewards),
    }
    if resolved is not None:
        summary["config"] = {"path": resolved.source, "sha256": resolved.sha256}
    return summary


def _group_statistics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-`qa_id` group statistics for empirical difficulty; a row without `qa_id` raises."""
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for position, row in enumerate(rows):
        qa_id = row.get("qa_id")
        if not isinstance(qa_id, str) or not qa_id:
            raise ValueError(f"scored row {position} has no qa_id; group statistics need the QA group key")
        groups.setdefault(qa_id, []).append(row)
    component_names = sorted({name for row in rows for name in row["components"]})
    if not groups:
        return {
            "num_groups": 0,
            "num_samples": 0,
            "mean_group_size": 0.0,
            "mixed_reward_group_rate": 0.0,
            "zero_variance_group_rate": 0.0,
            "all_wrong_group_rate": 0.0,
            "mean_group_success": 0.0,
            "group_reward": _stats([]),
            "component_means": {},
        }
    group_rewards = [[float(row["reward"]) for row in group] for group in groups.values()]
    group_success = [_mean([1.0 if row["correct"] else 0.0 for row in group]) for group in groups.values()]
    group_reward_means = [_mean(rewards) for rewards in group_rewards]
    return {
        "num_groups": len(groups),
        "num_samples": len(rows),
        "mean_group_size": _round(len(rows) / len(groups)),
        "mixed_reward_group_rate": _mean([1.0 if 0.0 < success < 1.0 else 0.0 for success in group_success]),
        "zero_variance_group_rate": _mean([1.0 if len(set(rewards)) == 1 else 0.0 for rewards in group_rewards]),
        "all_wrong_group_rate": _mean([1.0 if success == 0.0 else 0.0 for success in group_success]),
        "mean_group_success": _mean(group_success),
        "group_reward": _stats(group_reward_means),
        "component_means": {
            name: _round(_mean([float(row["components"][name]) for row in rows if name in row["components"]]))
            for name in component_names
        },
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point; configuration and join errors exit through argparse with status 2."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")
    try:
        resolved = load_config(args.config)
        reward_config = RewardConfig.from_mapping(resolved.data)
        qa_by_id = {record.qa_id: record for record in read_jsonl(args.qa, QARecord)}
        completions = read_completions(args.completions)
        rows = score_rows(completions, qa_by_id, reward_config, limit=args.limit)
    except (ConfigError, ValueError) as exc:
        parser.error(str(exc))
    _write_jsonl(Path(args.output), rows)
    summary = summarize(rows, resolved=resolved)
    _write_json(Path(args.summary), summary)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.score_completions",
        description="Score rollout completions with the deterministic Thai spatial reward.",
    )
    parser.add_argument("--qa", required=True, help="QA records JSONL (QARecord schema)")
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


def _decode_completion(stripped: str, path: str | Path, line_number: int) -> CompletionRow:
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}:{line_number}: completion row must be a JSON object")
    qa_id = data.get("qa_id")
    sample_index = data.get("sample_index")
    completion = data.get("completion")
    if not isinstance(qa_id, str) or not qa_id.strip():
        raise ValueError(f"{path}:{line_number}: qa_id must be a non-empty string")
    if isinstance(sample_index, bool) or not isinstance(sample_index, int) or sample_index < 0:
        raise ValueError(f"{path}:{line_number}: sample_index must be a non-negative integer")
    if not isinstance(completion, str):
        raise ValueError(f"{path}:{line_number}: completion must be a string")
    return CompletionRow(qa_id=qa_id, sample_index=sample_index, completion=completion, source_line=line_number)


def _reward_row(completion: CompletionRow, breakdown: RewardBreakdown) -> dict[str, Any]:
    return {
        "qa_id": completion.qa_id,
        "sample_index": completion.sample_index,
        "reward": _round(breakdown.total),
        "components": {name: _round(score) for name, score in sorted(breakdown.components.items())},
        "correct": breakdown.correct,
        "compliant": breakdown.compliant,
        "language_score": _round(breakdown.language_score),
        "extracted_answer": breakdown.extracted,
        "issues": list(breakdown.issues),
    }


def _warnings(rows: Sequence[Mapping[str, Any]], rewards: list[float]) -> list[str]:
    if not rows:
        return ["no completions were scored"]
    if len(rewards) > 1 and len(set(rewards)) == 1:
        return [f"all rewards are identical ({rewards[0]:.6f}); check the config, the completions and the qa join"]
    return []


def _stats(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p10": 0.0, "p50": 0.0, "p90": 0.0, "min": 0.0, "max": 0.0}
    ordered = sorted(values)
    return {
        "mean": _round(_mean(ordered)),
        "p10": _round(_percentile(ordered, 10)),
        "p50": _round(_percentile(ordered, 50)),
        "p90": _round(_percentile(ordered, 90)),
        "min": _round(ordered[0]),
        "max": _round(ordered[-1]),
    }


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _percentile(ordered: Sequence[float], percentile: int) -> float:
    if len(ordered) == 1:
        return ordered[0]
    position = (percentile / 100.0) * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _round(value: float) -> float:
    rounded = round(float(value), _ROUND_DIGITS)
    return 0.0 if rounded == 0.0 else rounded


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
