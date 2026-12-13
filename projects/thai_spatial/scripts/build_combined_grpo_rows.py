"""Build the combined offline-GRPO JSONL from the scored behaviour-policy rollouts.

Joins the RL pool QA records, the recovered image records, one completion per rollout sample and
its reward into Halo's offline-GRPO image groups, one group per pool question with a uniform
completion count, then writes the validated JSONL per split. The export is refused rather than
silently shortened: a non-uniform group size, a missing reward join or a duplicate rollout id all
stop the run.

    python -m scripts.build_combined_grpo_rows \\
        --qa <export>/rl/pool_combined_2000.jsonl \\
        --images <export>/records/images.jsonl \\
        --completions <rollout dir>/completions.jsonl \\
        --rewards <rollout dir>/rewards.jsonl \\
        --data-root <export> --output <export>/rl/offline_grpo/train.jsonl

The export directory keeps Halo's fixed file names: ``train.jsonl`` (the train job's dataset),
``val.jsonl`` and ``test.jsonl`` beside it, and one ``build.manifest.json`` describing all three.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from thai_spatial.data.export.halo_offline_grpo import (
    SPLIT_NAMES,
    build_offline_grpo_rows,
    write_halo_offline_grpo_jsonl,
)
from thai_spatial.data.export.halo_rows import ExportError, require_finite_reward
from thai_spatial.data.ingest.combined_sets import (
    DEFAULT_COMBINED_CONFIG,
    CombinedConfig,
    CombinedPreparationError,
    load_combined_config,
    prompt_file_text,
    sha256_file,
    sha256_text,
    write_manifest,
)
from thai_spatial.schemas import ImageRecord, QARecord, SchemaError, read_jsonl

#: Version of the combined offline-GRPO export layout, recorded in its manifest.
GRPO_EXPORT_VERSION = "combined-grpo/1.0.0"

#: Defaults matching the combined config and Halo's offline image-GRPO recipe.
DEFAULT_SEED = 42
DEFAULT_GROUP_SIZE = 8

#: The manifest name the export directory keeps, beside the three split files.
BUILD_MANIFEST = "build.manifest.json"

#: Reward values are rounded before counting so a float artefact cannot split one reward value.
_REWARD_DIGITS = 6


class GrpoRowsError(ValueError):
    """The scored rollouts cannot become one combined offline-GRPO export."""


def _read_rows(path: str | Path, name: str) -> list[dict[str, Any]]:
    """Read one JSONL input, naming the offending line; an absent or empty file is refused."""
    target = Path(path)
    if not target.is_file():
        raise GrpoRowsError(f"the {name} input {target} does not exist")
    rows: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise GrpoRowsError(f"{target}:{line_number}: not valid JSON: {exc}") from exc
            if not isinstance(row, Mapping):
                raise GrpoRowsError(f"{target}:{line_number}: a {name} row must be a JSON object")
            rows.append(dict(row))
    if not rows:
        raise GrpoRowsError(f"the {name} input {target} holds no rows")
    return rows


def _row_identity(row: Mapping[str, Any], position: int, kind: str) -> tuple[str, int]:
    """The ``(qa_id, sample_index)`` a completion or reward row names, refused when malformed."""
    qa_id = row.get("qa_id")
    sample_index = row.get("sample_index")
    if not isinstance(qa_id, str) or not qa_id:
        raise GrpoRowsError(f"{kind} row {position} has no non-empty qa_id")
    if isinstance(sample_index, bool) or not isinstance(sample_index, int) or sample_index < 0:
        raise GrpoRowsError(f"{kind} row {position} has no non-negative integer sample_index")
    return qa_id, sample_index


def _group_completions(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[int, str]]:
    """Index the completion rows by question and sample, refusing a duplicate or blank completion."""
    grouped: dict[str, dict[int, str]] = {}
    for position, row in enumerate(rows):
        qa_id, sample_index = _row_identity(row, position, "completion")
        completion = row.get("completion")
        if not isinstance(completion, str) or not completion.strip():
            raise GrpoRowsError(f"completion row {position}: completion must be a non-empty string")
        samples = grouped.setdefault(qa_id, {})
        if sample_index in samples:
            raise GrpoRowsError(f"the completions repeat ({qa_id}, sample_index {sample_index})")
        samples[sample_index] = completion
    return grouped


def _group_rewards(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[int, float]]:
    """Index the reward rows by question and sample, refusing a duplicate or non-finite reward."""
    grouped: dict[str, dict[int, float]] = {}
    for position, row in enumerate(rows):
        qa_id, sample_index = _row_identity(row, position, "reward")
        reward = require_finite_reward(row.get("reward"), f"reward row {position}")
        samples = grouped.setdefault(qa_id, {})
        if sample_index in samples:
            raise GrpoRowsError(f"the rewards repeat ({qa_id}, sample_index {sample_index})")
        samples[sample_index] = reward
    return grouped


def _require_pool(qa: Sequence[QARecord]) -> dict[str, QARecord]:
    """Index the RL pool's QA records by id; a repeated id makes the rollout join ambiguous."""
    index: dict[str, QARecord] = {}
    for record in qa:
        if record.qa_id in index:
            raise GrpoRowsError(f"the QA pool repeats qa_id {record.qa_id}")
        index[record.qa_id] = record
    return index


def _check_rollout_coverage(
    pool: Mapping[str, QARecord],
    completion_groups: Mapping[str, Mapping[int, str]],
    reward_groups: Mapping[str, Mapping[int, float]],
    *,
    group_size: int,
) -> None:
    """Refuse rollouts that cannot form one uniform, reward-joined export."""
    unknown = sorted(set(completion_groups) - set(pool))
    if unknown:
        raise GrpoRowsError(
            f"the completions name {len(unknown)} question(s) outside the QA pool, first {unknown[0]!r}"
        )
    sizes = {qa_id: len(samples) for qa_id, samples in completion_groups.items()}
    distinct = sorted(set(sizes.values()))
    if len(distinct) > 1:
        detail = ", ".join(f"{qa_id}={size}" for qa_id, size in list(sizes.items())[:5])
        raise GrpoRowsError(
            f"the completion groups differ in size ({detail}); one offline-GRPO export needs the same "
            "number of completions per group"
        )
    if not distinct or distinct[0] != group_size:
        raise GrpoRowsError(
            f"each completion group holds {distinct[0] if distinct else 0} samples, not the requested "
            f"group size {group_size}"
        )
    unknown_rewards = sorted(set(reward_groups) - set(pool))
    if unknown_rewards:
        raise GrpoRowsError(
            f"the rewards name {len(unknown_rewards)} question(s) outside the QA pool, first {unknown_rewards[0]!r}"
        )
    joined = 0
    for qa_id, samples in completion_groups.items():
        rewards = reward_groups.get(qa_id, {})
        joined += sum(1 for sample_index in samples if sample_index in rewards)
    if joined == 0:
        raise GrpoRowsError(
            "the rewards join none of the completions; score the rollouts with the combined reward before "
            "building the offline-GRPO export"
        )


def _input_entry(path: str | Path) -> dict[str, Any]:
    """One manifest input entry: the path as given, its byte size and its SHA-256."""
    target = Path(path)
    return {"path": str(target), "bytes": target.stat().st_size, "sha256": sha256_file(target)}


def _output_entry(path: Path, rows: int) -> dict[str, Any]:
    """One manifest output entry: its path, row count, byte size and SHA-256."""
    return {"path": str(path), "rows": rows, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _require_prompt_file(path: str | Path | None, combined: CombinedConfig) -> dict[str, Any] | None:
    """The supplied prompt file's identity, after proving its text is the configured prompt."""
    if path is None:
        return None
    target = Path(path)
    if not target.is_file():
        raise GrpoRowsError(f"the system prompt file {target} does not exist")
    text = target.read_text(encoding="utf-8")
    if text != prompt_file_text(combined):
        raise GrpoRowsError(
            f"the system prompt file {target} does not match the configured combined prompt; regenerate it "
            "with the preparation so the rollouts and this export share one wording"
        )
    return {"path": str(target), "sha256": sha256_file(target)}


def _reward_summary(rewards: Sequence[float]) -> dict[str, Any]:
    """The reward distribution of one split (or the whole export), rounded for stable reporting."""
    if not rewards:
        return {"count": 0, "min": None, "max": None, "mean": None, "nonzero": 0, "distribution": {}}
    rounded = [round(value, _REWARD_DIGITS) for value in rewards]
    counts = Counter(rounded)
    return {
        "count": len(rounded),
        "min": round(min(rounded), _REWARD_DIGITS),
        "max": round(max(rounded), _REWARD_DIGITS),
        "mean": round(sum(rounded) / len(rounded), _REWARD_DIGITS),
        "nonzero": sum(1 for value in rounded if value != 0.0),
        "distribution": {f"{value:g}": counts[value] for value in sorted(counts)},
    }


def _export_rewards(rows_by_split: Mapping[str, Sequence[Mapping[str, Any]]], split: str) -> list[float]:
    """Every reward of one split, in row and completion order."""
    return [float(reward) for row in rows_by_split[split] for reward in row["rewards"]]


def _prompt_text(prompt_file_entry: dict[str, Any] | None) -> str | None:
    """The system instruction text the exporter inserts, exactly as rollout and evaluation send it.

    The rollout loader strips the prompt file, so the training row must carry the stripped text too.
    """
    if prompt_file_entry is None:
        return None
    path = Path(str(prompt_file_entry["path"]))
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise GrpoRowsError(f"system prompt file {path} is empty")
    return text


def build_grpo_rows(
    *,
    qa_path: str | Path,
    images_path: str | Path,
    completions_path: str | Path,
    rewards_path: str | Path,
    data_root: str | Path,
    output: str | Path,
    seed: int = DEFAULT_SEED,
    group_size: int = DEFAULT_GROUP_SIZE,
    val_ratio: float = 0.0,
    test_ratio: float = 0.0,
    val_output: str | Path | None = None,
    test_output: str | Path | None = None,
    system_prompt_file: str | Path | None = None,
    combined_config_path: str | Path = DEFAULT_COMBINED_CONFIG,
    drop_degenerate: bool = False,
) -> dict[str, Any]:
    """Join the scored rollouts into Halo offline-GRPO rows and write one JSONL per split.

    Raises `GrpoRowsError` for an empty pool, a non-uniform completion group, a repeated rollout
    id, a reward file that joins no completion, or a prompt file that differs from the configured
    combined prompt.
    """
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 2:
        raise GrpoRowsError(f"group_size must be an integer of at least 2, got {group_size!r}")
    combined = load_combined_config(combined_config_path)
    prompt_file_entry = _require_prompt_file(system_prompt_file, combined)
    qa = list(read_jsonl(qa_path, QARecord))
    images = list(read_jsonl(images_path, ImageRecord))
    if not qa:
        raise GrpoRowsError(f"the QA pool input {qa_path} holds no records")
    pool = _require_pool(qa)
    completions = _read_rows(completions_path, "completions")
    rewards = _read_rows(rewards_path, "rewards")
    completion_groups = _group_completions(completions)
    reward_groups = _group_rewards(rewards)
    _check_rollout_coverage(pool, completion_groups, reward_groups, group_size=group_size)
    export = build_offline_grpo_rows(
        images,
        qa,
        completions,
        rewards,
        data_root=data_root,
        seed=seed,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        min_group_size=group_size,
        max_group_size=group_size,
        group_size=group_size,
        drop_degenerate=drop_degenerate,
        check_image_paths=True,
        system_prompt=_prompt_text(prompt_file_entry),
    )
    train_output = Path(output).expanduser().resolve()
    directory = train_output.parent
    outputs = {
        "train": train_output,
        "val": Path(val_output).expanduser().resolve() if val_output is not None else directory / "val.jsonl",
        "test": Path(test_output).expanduser().resolve() if test_output is not None else directory / "test.jsonl",
    }
    written = {
        split: write_halo_offline_grpo_jsonl(path, export.rows_by_split[split]) for split, path in outputs.items()
    }
    output_entries = {split: _output_entry(outputs[split], written[split]) for split in SPLIT_NAMES}
    rows_by_split = {split: len(export.rows_by_split[split]) for split in SPLIT_NAMES}
    manifest_path = directory / BUILD_MANIFEST
    manifest = {
        "manifest_version": 1,
        "grpo_export_version": GRPO_EXPORT_VERSION,
        "seed": seed,
        "group_size": group_size,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "splits": rows_by_split,
        "groups": export.total_rows,
        "groups_without_completions": export.groups_without_completions,
        "dropped_degenerate": export.dropped_degenerate,
        "system_prompt": {
            "sha256": sha256_text(combined.system_prompt),
            "prompt_version": combined.prompt_version,
        },
        "system_prompt_file": prompt_file_entry,
        "inputs": {
            "qa": _input_entry(qa_path),
            "images": _input_entry(images_path),
            "completions": _input_entry(completions_path),
            "rewards": _input_entry(rewards_path),
        },
        "outputs": output_entries,
        "reward_distribution": _reward_summary(
            [reward for split in SPLIT_NAMES for reward in _export_rewards(export.rows_by_split, split)]
        ),
    }
    write_manifest(manifest_path, manifest)
    return {
        "group_size": group_size,
        "groups": export.total_rows,
        "rows_per_split": rows_by_split,
        "rewards": manifest["reward_distribution"],
        "dropped_degenerate": export.dropped_degenerate,
        "groups_without_completions": export.groups_without_completions,
        "system_prompt": manifest["system_prompt"],
        "inputs": {name: entry["path"] for name, entry in manifest["inputs"].items()},
        "outputs": {split: entry["path"] for split, entry in output_entries.items()},
        "manifest": str(manifest_path),
    }


def build_parser() -> argparse.ArgumentParser:
    """The offline-GRPO export command's argument parser."""
    parser = argparse.ArgumentParser(
        prog="build_combined_grpo_rows",
        description="Join the scored behaviour-policy rollouts into Halo offline-GRPO image groups.",
    )
    parser.add_argument("--qa", type=Path, required=True, help="RL pool QA JSONL written by the preparation")
    parser.add_argument("--images", type=Path, required=True, help="recovered ImageRecord JSONL")
    parser.add_argument("--completions", type=Path, required=True, help="rollout completions JSONL")
    parser.add_argument("--rewards", type=Path, required=True, help="scored rewards JSONL, one row per completion")
    parser.add_argument("--data-root", type=Path, required=True, help="export root the images/ storage is relative to")
    parser.add_argument(
        "--output", type=Path, required=True, help="offline-GRPO train JSONL; val/test and the manifest sit beside it"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="seed of the group-hash split")
    parser.add_argument("--group-size", type=int, default=DEFAULT_GROUP_SIZE, help="completions per QA group")
    parser.add_argument("--val-output", type=Path, default=None, help="override the default sibling val.jsonl")
    parser.add_argument("--test-output", type=Path, default=None, help="override the default sibling test.jsonl")
    parser.add_argument(
        "--val-ratio", type=float, default=0.0, help="optional share of near-duplicate groups held out for val"
    )
    parser.add_argument(
        "--test-ratio", type=float, default=0.0, help="optional share of near-duplicate groups held out for test"
    )
    parser.add_argument(
        "--drop-degenerate",
        action="store_true",
        help="drop groups whose rewards are all exactly equal (calibration-saturated groups)",
    )
    parser.add_argument(
        "--system-prompt-file",
        type=Path,
        default=None,
        help="optional prompt file to verify against the combined config before exporting",
    )
    parser.add_argument(
        "--combined-config",
        type=Path,
        default=DEFAULT_COMBINED_CONFIG,
        help="combined YAML whose system prompt and version the export manifest records",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the export; returns 0 on success and 2 on a refused input."""
    args = build_parser().parse_args(argv)
    try:
        summary = build_grpo_rows(
            qa_path=args.qa,
            images_path=args.images,
            completions_path=args.completions,
            rewards_path=args.rewards,
            data_root=args.data_root,
            output=args.output,
            seed=args.seed,
            group_size=args.group_size,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            val_output=args.val_output,
            test_output=args.test_output,
            system_prompt_file=args.system_prompt_file,
            drop_degenerate=args.drop_degenerate,
            combined_config_path=args.combined_config,
        )
    except (GrpoRowsError, ExportError, SchemaError, CombinedPreparationError, FileNotFoundError) as exc:
        print(f"build_combined_grpo_rows: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
