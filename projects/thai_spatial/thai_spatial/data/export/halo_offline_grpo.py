"""Halo offline-GRPO JSONL: one group (one QA record) per row, completions and rewards joined.

The row shape and the image-run rules are verified against the Halo checkout:

- The three data columns are hard-coded: ``prompt``, ``completions``, ``rewards``. Only
  ``images_field`` is a YAML key (``halo/configs/grpo_offline.py:18-30``, whose class comment says
  the prompt column "is always ``prompt``"). Under an image run the group's images fill the prompt's
  placeholders in order, and a completion carrying an image raises (``halo/trainers/grpo/offline/
  group_rows.py:174-214``; ``agent-docs/training-methods/grpo/offline.md:34-46``).
- ``rewards`` are raw per-completion floats, one per completion; Halo normalizes them per group,
  clips the advantages, and raises on a non-finite reward or a length mismatch
  (``agent-docs/training-methods/grpo/offline.md:12-31``).
- Each completion carries its text as one ``{"type": "text", "text": ...}`` part, the shape Halo's
  image-GRPO path renders; a plain-string content produces no advantage or gradient there.
- ``max_prompt_length`` counts the expanded image tokens and drops an over-budget group rather than
  cutting it, so the exporter keeps each image in the prompt only (``offline.md:34-46``).

Groups are split by the image's ``near_duplicate_group``: a SHA-256 of the group id and the seed
chooses train/val/test, so a near-duplicate group can never straddle two splits however the input is
ordered, and every QA record of one image lands in the same split.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from thai_spatial.schemas import ImageRecord, QARecord

from .halo_rows import (
    ExportError,
    image_part,
    index_images,
    require_completion_message,
    require_finite_reward,
    require_prompt_with_images,
    resolve_data_root,
    resolve_image_path,
    text_part,
)
from .halo_sft import json_line

#: The conversation column Halo's offline-GRPO reader hard-codes (a ClassVar, not a YAML key).
OFFLINE_GRPO_CONVERSATION_FIELD = "prompt"

#: The image column the recipes name with ``images_field``; a raw ``images`` spelling is read as if named.
OFFLINE_GRPO_IMAGES_FIELD = "images"

#: Every key an exported group row carries.
OFFLINE_GRPO_ROW_KEYS = frozenset(
    {OFFLINE_GRPO_CONVERSATION_FIELD, "completions", "rewards", OFFLINE_GRPO_IMAGES_FIELD, "qa_id", "answer"}
) | {"answer_symbolic"}

#: The splits this export assigns and the recipes expect (train is mandatory for Halo).
SPLIT_NAMES = ("train", "val", "test")

SplitName = Literal["train", "val", "test"]


@dataclass
class OfflineExport:
    """The split rows plus the counts the CLI reports."""

    rows_by_split: dict[str, list[dict[str, Any]]] = field(
        default_factory=lambda: {split: [] for split in SPLIT_NAMES}
    )
    group_size: int = 0
    dropped_degenerate: int = 0
    groups_without_completions: int = 0

    @property
    def total_rows(self) -> int:
        return sum(len(rows) for rows in self.rows_by_split.values())


def split_for_group(group_key: str, *, seed: int, val_ratio: float, test_ratio: float) -> SplitName:
    """The deterministic split for one near-duplicate group.

    A SHA-256 of ``<seed>:<group_key>`` maps to [0, 1); the first ``test_ratio`` is test, the next
    ``val_ratio`` val, and the rest train. Hashing the group (not the QA row) is what keeps a group
    whole in one split under any input order and any seed.
    """
    _check_ratios(val_ratio, test_ratio)
    digest = hashlib.sha256(f"{seed}:{group_key}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
    if bucket < test_ratio:
        return "test"
    if bucket < test_ratio + val_ratio:
        return "val"
    return "train"


def build_offline_grpo_rows(
    images: list[ImageRecord],
    qa: list[QARecord],
    completions: Iterable[Mapping[str, Any]],
    rewards: Iterable[Mapping[str, Any]],
    *,
    data_root: str | Path | None = None,
    seed: int = 0,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    min_group_size: int = 2,
    max_group_size: int = 16,
    group_size: int | None = None,
    drop_degenerate: bool = False,
    check_image_paths: bool = True,
    system_prompt: str | None = None,
) -> OfflineExport:
    """Join sampled completions with their reward rows into validated, group-split GRPO groups.

    Raises `ExportError` on a reward missing for a completion (or the reverse), a non-finite reward, a
    repeated ``(qa_id, sample_index)``, a group whose completion count differs from the others (or
    falls outside ``[min_group_size, max_group_size]``), a QA record naming an absent image, and an
    assignment that leaves the train split empty. ``drop_degenerate`` drops groups whose rewards are
    all exactly equal and counts them. ``system_prompt`` prepends the evaluation/rollout instruction as
    one system turn, so an offline-GRPO row trains under the same prompt an evaluation sends; without it
    the row keeps Halo's single-user-turn shape and the trained policy loses the instruction-conditioned
    answer contract.
    """
    if val_ratio < 0.0 or test_ratio < 0.0:
        raise ExportError(f"val_ratio and test_ratio must be non-negative, got {val_ratio} and {test_ratio}")
    _check_ratios(val_ratio, test_ratio)
    if not 1 <= min_group_size <= max_group_size:
        raise ExportError(f"need 1 <= min_group_size <= max_group_size, got {min_group_size}..{max_group_size}")
    if system_prompt is not None and (not isinstance(system_prompt, str) or not system_prompt.strip()):
        raise ExportError("system_prompt must be a non-empty string when provided")
    root = resolve_data_root(data_root)
    image_index = index_images(images)
    qa_index = _index_qa(qa)
    completion_groups = _completion_rows(completions)
    reward_groups = _reward_rows(rewards)
    if not completion_groups:
        raise ExportError("the completion input is empty; generate rollouts before exporting offline-GRPO rows")

    group_ids = sorted(completion_groups)
    unknown = [group_id for group_id in group_ids if group_id not in qa_index]
    if unknown:
        raise ExportError(f"completions name {len(unknown)} QA id(s) absent from the QA input, first {unknown[0]}")
    extra_rewards = sorted(set(reward_groups) - set(completion_groups))
    if extra_rewards:
        raise ExportError(f"rewards name QA id(s) with no completion, first {extra_rewards[0]}")
    export = OfflineExport(
        groups_without_completions=max(len(qa_index) - len(group_ids), 0),
    )
    group_size = group_size if group_size is not None else _uniform_group_size(completion_groups, group_ids)
    if not min_group_size <= group_size <= max_group_size:
        raise ExportError(
            f"each group holds {group_size} completions, outside the configured [{min_group_size}, {max_group_size}]"
        )
    for group_id in group_ids:
        indices = sorted(completion_groups[group_id])
        if len(indices) != group_size:
            raise ExportError(
                f"QA group {group_id} holds {len(indices)} completions while the rest hold {group_size}; "
                "every group must hold the same number for one offline-GRPO export"
            )
        missing = [index for index in indices if index not in reward_groups.get(group_id, {})]
        if missing:
            raise ExportError(f"QA group {group_id} has no reward for completion sample_index {missing[0]}")
        unexpected = sorted(set(reward_groups[group_id]) - set(indices))
        if unexpected:
            raise ExportError(f"QA group {group_id} has a reward for absent completion sample_index {unexpected[0]}")
    export.group_size = group_size

    for group_id in group_ids:
        record = qa_index[group_id]
        image = image_index.get(record.image_id)
        if image is None:
            raise ExportError(f"QA record {group_id} names image {record.image_id}, absent from the image input")
        indices = sorted(completion_groups[group_id])
        group_rewards = [reward_groups[group_id][index] for index in indices]
        if drop_degenerate and len(set(group_rewards)) == 1:
            export.dropped_degenerate += 1
            continue
        path = resolve_image_path(image, root, check_exists=check_image_paths)
        prompt: list[dict[str, Any]] = []
        if system_prompt is not None:
            prompt.append({"role": "system", "content": system_prompt})
        prompt.append({"role": "user", "content": [image_part(), text_part(record.question_th)]})
        row = {
            OFFLINE_GRPO_CONVERSATION_FIELD: prompt,
            "completions": [
                [{"role": "assistant", "content": [text_part(completion_groups[group_id][index])]}]
                for index in indices
            ],
            "rewards": group_rewards,
            "images": [str(path)],
            "qa_id": group_id,
            "answer": record.answer_th,
            "answer_symbolic": record.answer_symbolic.to_dict(),
        }
        validate_offline_grpo_row(row, check_image_paths=check_image_paths)
        split = split_for_group(_group_key(image), seed=seed, val_ratio=val_ratio, test_ratio=test_ratio)
        export.rows_by_split[split].append(row)
    if not export.rows_by_split["train"]:
        counts = {split: len(rows) for split, rows in export.rows_by_split.items()}
        raise ExportError(
            "the group-hash split left the train split empty; lower val_ratio/test_ratio or change the seed. "
            f"counts: {counts}"
        )
    return export


def validate_offline_grpo_row(row: Any, *, check_image_paths: bool = True) -> None:
    """Raise `ExportError` unless ``row`` is the offline-GRPO image-row shape Halo renders.

    Checks the hard-coded columns, one absolute image, the prompt's bare image placeholder followed by
    the question text, one text-only assistant turn per completion, one finite reward per completion,
    and the provenance columns kept for the export manifest. A length mismatch is Halo's own
    ``ValueError`` at tokenization; this check moves it before the export writes the file.
    """
    if not isinstance(row, dict):
        raise ExportError(f"an offline-GRPO row must be a mapping, got {type(row).__name__}")
    missing = sorted(OFFLINE_GRPO_ROW_KEYS - set(row))
    unknown = sorted(set(row) - OFFLINE_GRPO_ROW_KEYS)
    if missing or unknown:
        raise ExportError(f"offline-GRPO row keys are wrong: missing {missing}, unknown {unknown}")
    if not isinstance(row["qa_id"], str) or not row["qa_id"]:
        raise ExportError("offline-GRPO row qa_id must be a non-empty string")
    if not isinstance(row["answer"], str) or not row["answer"].strip():
        raise ExportError(f"QA group {row['qa_id']}: answer must be a non-empty string")
    if not isinstance(row["answer_symbolic"], dict):
        raise ExportError(f"QA group {row['qa_id']}: answer_symbolic must be a mapping")
    images = row["images"]
    if not isinstance(images, list) or len(images) != 1:
        raise ExportError(f"QA group {row['qa_id']}: images must be a one-element list, got {images!r}")
    path = images[0]
    if not isinstance(path, str) or not path:
        raise ExportError(f"QA group {row['qa_id']}: image path must be a non-empty string")
    resolved = Path(path)
    if not resolved.is_absolute():
        raise ExportError(f"QA group {row['qa_id']}: image path {path!r} must be absolute for Halo to read it")
    if check_image_paths and not resolved.is_file():
        raise ExportError(f"QA group {row['qa_id']}: image file {path!r} does not exist")
    prompt = row[OFFLINE_GRPO_CONVERSATION_FIELD]
    _require_group_prompt(prompt, f"QA group {row['qa_id']}")
    completions = row["completions"]
    rewards = row["rewards"]
    if not isinstance(completions, list) or not completions:
        raise ExportError(f"QA group {row['qa_id']}: completions must be a non-empty list")
    if not isinstance(rewards, list) or len(rewards) != len(completions):
        raise ExportError(
            f"QA group {row['qa_id']}: {len(rewards)} rewards for {len(completions)} completions; Halo requires "
            "one reward per completion"
        )
    for position, completion in enumerate(completions):
        require_completion_message(completion, f"QA group {row['qa_id']}.completions[{position}]")
    for position, reward in enumerate(rewards):
        require_finite_reward(reward, f"QA group {row['qa_id']}.rewards[{position}]")


def _require_group_prompt(prompt: Any, where: str) -> None:
    """One user turn, optionally preceded by the one system instruction the run was served with.

    Halo renders a leading system turn through the same chat template the evaluation server uses; the
    single user turn after it keeps the prompt+completion shape an offline-GRPO group requires.
    """
    if not isinstance(prompt, list) or not prompt:
        raise ExportError(f"{where}: prompt must be a non-empty message list")
    has_system = isinstance(prompt[0], Mapping) and prompt[0].get("role") == "system"
    body = prompt[1:] if has_system else prompt
    if len(body) != 1 or not isinstance(body[0], Mapping) or body[0].get("role") != "user":
        raise ExportError(f"{where}: prompt must be one user turn, optionally after one system turn")
    require_prompt_with_images(body, 1, where, single_user_turn=True)
    if has_system:
        content = prompt[0].get("content")
        if not isinstance(content, str) or not content.strip():
            raise ExportError(f"{where}.prompt[0]: a system turn must carry a non-empty string")


def write_halo_offline_grpo_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> int:
    """Write validated offline-GRPO rows as UTF-8 JSONL in the given order; returns the row count."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            validate_offline_grpo_row(row)
            handle.write(json_line(row))
    return len(rows)


def _check_ratios(val_ratio: float, test_ratio: float) -> None:
    if not (0.0 <= val_ratio < 1.0 and 0.0 <= test_ratio < 1.0):
        raise ExportError(f"val_ratio and test_ratio must lie in [0, 1), got {val_ratio} and {test_ratio}")
    if val_ratio + test_ratio >= 1.0:
        raise ExportError(
            f"val_ratio={val_ratio} + test_ratio={test_ratio} leaves no train fraction; the sum must stay below 1"
        )


def _group_key(image: ImageRecord) -> str:
    """The near-duplicate group that must never straddle splits; an ungrouped image is its own group."""
    return image.near_duplicate_group or image.image_id


def _index_qa(qa: Iterable[QARecord]) -> dict[str, QARecord]:
    index: dict[str, QARecord] = {}
    for record in qa:
        if record.qa_id in index:
            raise ExportError(f"QA record {record.qa_id} appears more than once in the QA input")
        index[record.qa_id] = record
    return index


def _completion_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[int, str]]:
    grouped: dict[str, dict[int, str]] = {}
    for position, row in enumerate(rows):
        qa_id, sample_index = _row_identity(row, position, "completion")
        completion = row.get("completion")
        if not isinstance(completion, str) or not completion.strip():
            raise ExportError(f"completion row {position}: completion must be a non-empty string")
        _store(grouped, qa_id, sample_index, completion, "completion")
    return grouped


def _reward_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[int, float]]:
    grouped: dict[str, dict[int, float]] = {}
    for position, row in enumerate(rows):
        qa_id, sample_index = _row_identity(row, position, "reward")
        reward = require_finite_reward(row.get("reward"), f"reward row {position}")
        _store(grouped, qa_id, sample_index, reward, "reward")
    return grouped


def _row_identity(row: Mapping[str, Any], position: int, kind: str) -> tuple[str, int]:
    if not isinstance(row, Mapping):
        raise ExportError(f"{kind} row {position} is not a mapping")
    qa_id = row.get("qa_id")
    sample_index = row.get("sample_index")
    if not isinstance(qa_id, str) or not qa_id:
        raise ExportError(f"{kind} row {position} has no non-empty qa_id")
    if isinstance(sample_index, bool) or not isinstance(sample_index, int) or sample_index < 0:
        raise ExportError(f"{kind} row {position} has no non-negative integer sample_index")
    return qa_id, sample_index


def _store(grouped: dict[str, dict[int, Any]], qa_id: str, sample_index: int, value: Any, kind: str) -> None:
    samples = grouped.setdefault(qa_id, {})
    if sample_index in samples:
        raise ExportError(f"{kind} input repeats ({qa_id}, sample_index {sample_index})")
    samples[sample_index] = value


def _uniform_group_size(groups: dict[str, dict[int, Any]], group_ids: list[str]) -> int:
    sizes = {group_id: len(groups[group_id]) for group_id in group_ids}
    first = next(iter(sizes.values()))
    if any(size != first for size in sizes.values()):
        detail = ", ".join(f"{group_id}={size}" for group_id, size in list(sizes.items())[:5])
        raise ExportError(
            f"completion groups differ in size ({detail}); one export needs the same number of completions per group"
        )
    return first
