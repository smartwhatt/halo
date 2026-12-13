"""Calibrate question difficulty from policy rollouts and freeze the RL pool.

Run from the project root after `scripts.score_completions.py` has written the rewards:

    python -m scripts.calibrate_difficulty \
        --qa data/qa/train.jsonl \
        --completions /runs/<experiment>/rollouts.jsonl \
        --rewards /runs/<experiment>/rewards.jsonl \
        --output-dir /runs/analysis/calibration

It writes `calibration.json` (overall and per-slice metrics), `per_question.csv` and
`aggregates.csv` (spreadsheet views), `pool_manifest.json` (the frozen RL pool: qa_ids,
seed, behaviour-policy stamp and input hashes) and `exclusions.json` (the all-wrong
groups flagged for label review). Everything is CPU-only and deterministic: the same
input files and flags produce byte-identical artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from thai_spatial.config import ConfigError
from thai_spatial.data.ingest.manifests import sha256_file
from thai_spatial.evaluation.calibration import (
    DEFAULT_CHARS_PER_TOKEN,
    DEFAULT_POOL_ROWS,
    DEFAULT_REWARD_THRESHOLD,
    DEFAULT_SEED,
    DEFAULT_SUCCESS_WINDOW,
    DEFAULT_TOKEN_CAP,
    Calibration,
    PoolSelection,
    aggregate,
    build_pool_manifest,
    calibrate,
    exclusion_document,
    question_rows,
    read_rewards,
    read_rollouts,
    select_pool,
    verify_behaviour_policy,
)
from thai_spatial.evaluation.config import load_eval_config
from thai_spatial.evaluation.predictions import CompletionScorer, load_qa_records
from thai_spatial.paths import CONFIG_DIR

#: The calibration artifact's schema version.
CALIBRATION_SCHEMA_VERSION = "difficulty_calibration/1.0"

DEFAULT_EVAL_CONFIG_PATH = CONFIG_DIR / "eval" / "eval.yaml"

#: Column order of `per_question.csv`; the pool columns trail the per-question metrics.
_PER_QUESTION_FIELDS = (
    "qa_id",
    "answer_type",
    "difficulty",
    "domain",
    "task_type",
    "num_samples",
    "num_correct",
    "success_rate",
    "mixed_reward",
    "zero_variance",
    "all_correct",
    "all_wrong",
    "unique_answers",
    "answer_entropy_bits",
    "answer_entropy_normalized",
    "answer_disagreement",
    "reward_mean",
    "reward_std",
    "reward_p10",
    "reward_p50",
    "reward_p90",
    "reward_min",
    "reward_max",
    "compliance_rate",
    "thai_reasoning_rate",
    "thai_final_answer_rate",
    "parseable_rate",
    "chars_p50",
    "chars_p90",
    "chars_max",
    "tokens_p50",
    "tokens_p90",
    "tokens_max",
    "truncation_rate",
    "in_pool",
    "exclusion",
)

#: Column order of `aggregates.csv`, one row per (scope, slice value).
_AGGREGATE_FIELDS = (
    "scope",
    "value",
    "num_questions",
    "num_samples",
    "num_correct",
    "sample_success_rate",
    "mean_success_rate",
    "mixed_group_rate",
    "saturated_group_rate",
    "all_wrong_group_rate",
    "zero_variance_group_rate",
    "mean_answer_entropy_bits",
    "mean_answer_entropy_normalized",
    "mean_answer_disagreement",
    "mean_unique_answers",
    "group_p50",
    "group_p90",
    "group_max",
    "reward_mean",
    "reward_std",
    "reward_p10",
    "reward_p50",
    "reward_p90",
    "reward_min",
    "reward_max",
    "compliance_rate",
    "thai_reasoning_rate",
    "thai_final_answer_rate",
    "parseable_rate",
    "truncation_rate",
    "chars_p50",
    "chars_p90",
    "chars_max",
    "tokens_p50",
    "tokens_p90",
    "tokens_max",
)

_AGGREGATE_SCOPES = ("by_answer_type", "by_difficulty", "by_domain", "by_task_type")


def build_parser() -> argparse.ArgumentParser:
    """Return the CLI parser; every path is an input and no run path is baked into the code."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.calibrate_difficulty",
        description="Calibrate question difficulty from rollout groups and freeze the stratified RL pool.",
    )
    parser.add_argument("--qa", required=True, type=Path, help="QA records JSONL (QARecord schema)")
    parser.add_argument(
        "--completions",
        required=True,
        type=Path,
        help='rollout JSONL rows {"qa_id", "sample_index", "completion", ...}',
    )
    parser.add_argument(
        "--rewards",
        required=True,
        type=Path,
        help='rewards JSONL rows {"qa_id", "sample_index", "reward", "correct"?, "components"?}',
    )
    parser.add_argument(
        "--eval-config",
        type=Path,
        default=DEFAULT_EVAL_CONFIG_PATH,
        help="evaluation YAML whose extraction policy and Thai thresholds score the rollouts",
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="directory for the calibration artifacts")
    parser.add_argument(
        "--reward-threshold",
        type=float,
        default=DEFAULT_REWARD_THRESHOLD,
        help="reward cut that stands in for the correctness flag when a reward row has none",
    )
    parser.add_argument(
        "--token-cap",
        type=int,
        default=DEFAULT_TOKEN_CAP,
        help="sampling cap the rollouts were generated with, used to detect truncation",
    )
    parser.add_argument(
        "--chars-per-token",
        type=float,
        default=DEFAULT_CHARS_PER_TOKEN,
        help="characters per token used to estimate lengths when a row records no token count",
    )
    parser.add_argument(
        "--pool-rows",
        type=int,
        default=DEFAULT_POOL_ROWS,
        help="number of non-saturated questions to freeze into the RL pool",
    )
    parser.add_argument(
        "--success-min",
        type=float,
        default=DEFAULT_SUCCESS_WINDOW[0],
        help="lowest policy success rate a pool candidate may have",
    )
    parser.add_argument(
        "--success-max",
        type=float,
        default=DEFAULT_SUCCESS_WINDOW[1],
        help="highest policy success rate a pool candidate may have",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="deterministic selector seed")
    parser.add_argument(
        "--stamp-field",
        default=None,
        help="rollout row key holding the behaviour-policy stamp (default: any of policy/stamp/behaviour_policy)",
    )
    parser.add_argument(
        "--expect-stamp",
        default=None,
        help="JSON object, JSON file or rollout run manifest the rollouts' behaviour-policy stamp must match",
    )
    return parser


def _source_entry(path: Path) -> dict[str, Any]:
    """One manifest source entry: the path as given, its byte size and its SHA-256."""
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _load_expected_stamp(value: str | None) -> Mapping[str, Any] | str | None:
    """Read `--expect-stamp`: a policy stamp, or a rollout run manifest holding one under `policy`.

    The value is an existing JSON file or a literal JSON value. A full `--manifest-out`
    manifest from `scripts.generate_rollouts.py` is accepted directly: its `policy` member
    is the stamp the rollout rows carry.
    """
    if value is None:
        return None
    path = Path(value)
    text = path.read_text(encoding="utf-8") if path.is_file() else value
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--expect-stamp is neither a JSON file nor a JSON value: {exc}") from exc
    if isinstance(parsed, str) and parsed.strip():
        return parsed
    if isinstance(parsed, Mapping):
        if isinstance(parsed.get("policy"), Mapping):
            return {str(key): item for key, item in parsed["policy"].items()}
        return {str(key): item for key, item in parsed.items()}
    raise ValueError("--expect-stamp must hold a JSON object or a non-empty string")


def _calibration_document(
    calibration: Calibration,
    selection: PoolSelection,
    *,
    args: argparse.Namespace,
    sources: Mapping[str, Mapping[str, Any]],
    behaviour_policy_stamp: Mapping[str, Any] | str | None,
    token_lengths_estimated: bool,
) -> dict[str, Any]:
    """Build the metrics JSON: settings, input identity and the aggregate calibration."""
    aggregates = aggregate(calibration)
    group_sizes = aggregates["overall"]["group_sizes"]
    warnings: list[str] = []
    correctness_sources = dict(sorted(calibration.correctness_sources.items()))
    if correctness_sources.get("threshold"):
        warnings.append(
            f"{correctness_sources['threshold']} reward row(s) carried no correctness signal and were scored "
            f"correct at reward >= {args.reward_threshold}; rescore with scripts.score_completions.py for exact groups"
        )
    if group_sizes is not None and group_sizes["p50"] != group_sizes["max"]:
        warnings.append(
            f"rollout groups are uneven ({int(group_sizes['p50'])} to {int(group_sizes['max'])} samples per "
            "question); success rates of uneven groups are not directly comparable across questions"
        )
    if token_lengths_estimated:
        warnings.append(
            f"some completions recorded no token count; their lengths were estimated at "
            f"{args.chars_per_token} characters per token"
        )
    if selection.all_wrong:
        warnings.append(
            f"{len(selection.all_wrong)} question group(s) have no correct rollout; listed in exclusions.json "
            "for label review"
        )
    if selection.saturated:
        warnings.append(f"{len(selection.saturated)} saturated question group(s) were excluded from the pool")
    if len(selection.outside_window):
        warnings.append(
            f"{len(selection.outside_window)} question group(s) fall outside the success window but are neither "
            "all-correct nor all-wrong; they were excluded from the pool"
        )
    document: dict[str, Any] = {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "settings": {
            "reward_threshold": args.reward_threshold,
            "token_cap": args.token_cap,
            "chars_per_token": args.chars_per_token,
            "success_window": [args.success_min, args.success_max],
            "pool_rows": args.pool_rows,
            "seed": args.seed,
        },
        "behaviour_policy_stamp": behaviour_policy_stamp,
        "sources": {name: dict(source) for name, source in sorted(sources.items())},
        "correctness_sources": correctness_sources,
        "num_questions": len(calibration.questions),
        "num_samples": len(calibration.samples),
        **aggregates,
        "warnings": warnings,
    }
    return document


def _csv_cell(value: Any) -> str:
    """Render one CSV cell: booleans as true/false, numbers rounded, missing values empty."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        rounded = round(value, 6)
        return repr(0.0 if rounded == 0.0 else rounded)
    return str(value)


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="raise", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_cell(row.get(field)) for field in fields})


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _per_question_rows(calibration: Calibration, selection: PoolSelection) -> list[dict[str, Any]]:
    """Per-question CSV rows with the pool flags resolved from the selection."""
    selected = {question.qa_id for question in selection.questions}
    all_wrong = {question.qa_id for question in selection.all_wrong}
    saturated = {question.qa_id for question in selection.saturated}
    rows = []
    for row in question_rows(calibration):
        qa_id = row["qa_id"]
        exclusion = "all_wrong" if qa_id in all_wrong else "saturated" if qa_id in saturated else ""
        if not exclusion and qa_id not in selected:
            exclusion = "outside_window"
        rows.append({**row, "in_pool": qa_id in selected, "exclusion": exclusion})
    return rows


def _aggregate_csv_rows(aggregates: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Flatten the nested aggregates into one row per (scope, slice value)."""
    rows: list[dict[str, Any]] = []
    for scope in ("overall", *_AGGREGATE_SCOPES):
        groups = {"": aggregates[scope]} if scope == "overall" else aggregates[scope]
        for value in sorted(groups):
            stats = groups[value]
            row: dict[str, Any] = {"scope": scope, "value": value}
            for field in _AGGREGATE_FIELDS:
                if field in {"scope", "value"}:
                    continue
                row[field] = stats.get(field)
            for group, prefix in (
                ("group_sizes", "group"),
                ("reward", "reward"),
                ("completion_chars", "chars"),
                ("completion_tokens", "tokens"),
            ):
                nested = stats.get(group) or {}
                for key, nested_value in nested.items():
                    column = f"{prefix}_{key}"
                    if column in _AGGREGATE_FIELDS:
                        row[column] = nested_value
            rows.append(row)
    return rows


def _console_summary(document: Mapping[str, Any], selection: PoolSelection, output_dir: Path) -> str:
    overall = document["overall"]
    return "\n".join(
        [
            f"calibrated {document['num_questions']} question group(s) / {document['num_samples']} rollout(s)",
            f"overall: success_rate={overall['sample_success_rate']:.4f} "
            f"mixed_group_rate={overall['mixed_group_rate']:.4f} "
            f"entropy_bits={overall['mean_answer_entropy_bits']:.4f} "
            f"compliance={overall['compliance_rate']:.4f} "
            f"thai_reasoning={overall['thai_reasoning_rate']:.4f} "
            f"tokens_p50={overall['completion_tokens']['p50']:.1f} "
            f"truncation={overall['truncation_rate']:.4f}",
            f"pool: {len(selection.questions)} selected of {selection.num_eligible} eligible; "
            f"{len(selection.all_wrong)} all-wrong group(s) flagged for label review, "
            f"{len(selection.saturated)} saturated, {len(selection.outside_window)} outside the window",
            f"wrote {output_dir / 'calibration.json'}",
        ]
    )


def run(args: argparse.Namespace) -> int:
    """Calibrate, select the pool and write every artifact."""
    config = load_eval_config(args.eval_config)
    scorer = CompletionScorer.from_config(config)
    qa_by_id = load_qa_records(args.qa)
    rollouts = read_rollouts(args.completions, stamp_field=args.stamp_field)
    behaviour_policy_stamp = verify_behaviour_policy(rollouts, _load_expected_stamp(args.expect_stamp))
    rewards = read_rewards(args.rewards)
    token_lengths_estimated = any(rollout.completion_tokens is None for rollout in rollouts)
    calibration = calibrate(
        qa_by_id=qa_by_id,
        rollouts=rollouts,
        rewards=rewards,
        scorer=scorer,
        reward_threshold=args.reward_threshold,
        token_cap=args.token_cap,
        chars_per_token=args.chars_per_token,
    )
    selection = select_pool(
        calibration,
        rows=args.pool_rows,
        success_window=(args.success_min, args.success_max),
        seed=args.seed,
    )
    sources = {
        "qa": _source_entry(args.qa),
        "completions": _source_entry(args.completions),
        "rewards": _source_entry(args.rewards),
        "eval_config": _source_entry(args.eval_config),
    }
    document = _calibration_document(
        calibration,
        selection,
        args=args,
        sources=sources,
        behaviour_policy_stamp=behaviour_policy_stamp,
        token_lengths_estimated=token_lengths_estimated,
    )
    output_dir = Path(args.output_dir)
    _write_json(output_dir / "calibration.json", document)
    _write_csv(
        output_dir / "per_question.csv",
        _PER_QUESTION_FIELDS,
        _per_question_rows(calibration, selection),
    )
    _write_csv(
        output_dir / "aggregates.csv",
        _AGGREGATE_FIELDS,
        _aggregate_csv_rows(document),
    )
    _write_json(
        output_dir / "pool_manifest.json",
        build_pool_manifest(
            selection,
            seed=args.seed,
            requested_rows=args.pool_rows,
            success_window=(args.success_min, args.success_max),
            behaviour_policy_stamp=behaviour_policy_stamp,
            sources=sources,
        ),
    )
    _write_json(
        output_dir / "exclusions.json",
        exclusion_document(selection, behaviour_policy_stamp=behaviour_policy_stamp, sources=sources),
    )
    print(_console_summary(document, selection, output_dir))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line, run the calibration and map a data/config error to exit code 2."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.pool_rows < 1:
        parser.error("--pool-rows must be a positive integer")
    if not 0.0 <= args.reward_threshold <= 1.0:
        parser.error("--reward-threshold must lie in [0, 1]")
    if args.token_cap < 1:
        parser.error("--token-cap must be a positive integer")
    if args.chars_per_token <= 0.0:
        parser.error("--chars-per-token must be positive")
    try:
        return run(args)
    except (ConfigError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
