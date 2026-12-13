"""Scoring math for one evaluation run: accuracy and its slices, Thai behaviour, baselines.

Every function here is pure: it consumes JSON-safe per-row results produced by
`thai_spatial.evaluation.predictions` (offline predictions) or
`thai_spatial.evaluation.runner` (live server) and returns a JSON-safe aggregate.
No model, file or network access lives in this module, so the same arithmetic
scores a predictions file and a live run, and the numbers are reproducible from
`per_row.jsonl` alone.

A per-row result carries at least `qa_id`, `image_id`, `domain`, `difficulty`,
`task_type`, `predicted_text`, `gold_symbolic`, `correct`, `compliant` and
`thai_consistent`; `program`, `answer_type`, `parseable`, `language`,
`normalized_prediction`, `gold_key` and `gold_answer_text` are optional and make
the slices sharper when the scorer provides them. `correct_lenient` (plus
`parseable_lenient`/`predicted_text_lenient`/`compliant_lenient`) adds the lenient
evaluation column; the strict `correct`/`compliant` stay the training-decodable
signal and the compliance metric, and `accuracy` remains an alias of
`accuracy_strict`.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

#: Row keys every scored row must carry, with their expected types.
REQUIRED_ROW_KEYS: tuple[str, ...] = (
    "qa_id",
    "image_id",
    "domain",
    "difficulty",
    "task_type",
    "predicted_text",
    "gold_symbolic",
    "correct",
    "compliant",
    "thai_consistent",
)

DEFAULT_BOOTSTRAP_SAMPLES = 2000
DEFAULT_BOOTSTRAP_SEED = 0
DEFAULT_CI_ALPHA = 0.05

#: Accuracy columns an aggregate can carry: the strict final-answer policy and the
#: lenient evaluation recovery. `accuracy` stays an alias of the strict accuracy.
ACCURACY_MODES: tuple[str, ...] = ("strict", "lenient")

_THAI_SCRIPT_RE = re.compile(r"[\u0e00-\u0e7f]")
_LATIN_SCRIPT_RE = re.compile(r"[A-Za-z]")

#: Coarse relation family of a task type when the program names no relation.
_TASK_TYPE_GROUPS: dict[str, str] = {
    "relative_position": "direction",
    "depth_order": "depth",
    "containment": "containment",
    "spatial_counting": "counting",
    "comparison": "size",
}

#: Program tokens that name a relation family, longest first so `in_front_of`
#: wins over any shorter token it contains.
_PROGRAM_HINTS: tuple[tuple[str, str], ...] = (
    ("horizontally_aligned", "alignment"),
    ("vertically_aligned", "alignment"),
    ("in_front_of_person", "direction"),
    ("on_persons_right", "direction"),
    ("on_persons_left", "direction"),
    ("behind_person", "direction"),
    ("in_front_of", "direction"),
    ("same_depth_layer", "depth"),
    ("occluded_by", "depth"),
    ("compare_area", "size"),
    ("depth_order", "depth"),
    ("left_of", "direction"),
    ("right_of", "direction"),
    ("behind", "direction"),
    ("inside", "containment"),
    ("contains", "containment"),
    ("occludes", "depth"),
    ("above", "direction"),
    ("below", "direction"),
    ("larger_than", "size"),
    ("smaller_than", "size"),
    ("far_from", "proximity"),
    ("touching", "proximity"),
    ("depth", "depth"),
    ("closer", "size"),
    ("near", "proximity"),
    ("count", "counting"),
    ("exists", "existence"),
)
_PROGRAM_HINT_RE = re.compile(r"\b(?:" + "|".join(re.escape(token) for token, _ in _PROGRAM_HINTS) + r")\b")
_PROGRAM_GROUP: dict[str, str] = dict(_PROGRAM_HINTS)


def _require_mapping(row: Mapping[str, Any], index: int) -> None:
    if not isinstance(row, Mapping):
        raise ValueError(f"evaluation row {index} is not a mapping, got {type(row).__name__}")


def validate_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    """Raise `ValueError` on a missing key, a wrong primitive type or a duplicate `qa_id`."""
    seen: set[str] = set()
    for index, row in enumerate(rows):
        _require_mapping(row, index)
        missing = [key for key in REQUIRED_ROW_KEYS if key not in row]
        if missing:
            raise ValueError(f"evaluation row {index} is missing required key(s) {missing}")
        for key in ("qa_id", "image_id", "domain", "difficulty", "task_type"):
            if not isinstance(row[key], str) or not row[key]:
                raise ValueError(f"evaluation row {index} has an empty or non-string {key}")
        if not isinstance(row["predicted_text"], str):
            raise ValueError(f"evaluation row {index} has a non-string predicted_text")
        for key in ("correct", "compliant", "thai_consistent"):
            if not isinstance(row[key], bool):
                raise ValueError(f"evaluation row {index} has a non-boolean {key}")
        if row.get("correct_lenient") is not None and not isinstance(row["correct_lenient"], bool):
            raise ValueError(f"evaluation row {index} has a non-boolean correct_lenient")
        if "predicted_text_lenient" in row and not isinstance(row["predicted_text_lenient"], str):
            raise ValueError(f"evaluation row {index} has a non-string predicted_text_lenient")
        if row["qa_id"] in seen:
            raise ValueError(f"duplicate evaluation row for qa_id {row['qa_id']}")
        seen.add(row["qa_id"])


def relation_family(task_type: str, program: str | None = None) -> str:
    """Return the coarse relation family a row exercises.

    The family is `<task_type>:<group>` where the group comes from the first known
    relation/operator token in the program, else from the task type's default
    group. A task type with no group and no program hint is its own family.
    """
    group = _program_relation_group(program) or _TASK_TYPE_GROUPS.get(task_type)
    return task_type if group is None else f"{task_type}:{group}"


def _program_relation_group(program: str | None) -> str | None:
    if not program:
        return None
    match = _PROGRAM_HINT_RE.search(program)
    return None if match is None else _PROGRAM_GROUP[match.group(0)]


def classify_language(text: str) -> str:
    """Classify a predicted answer surface as thai, mixed, latin, neutral or empty."""
    if not text.strip():
        return "empty"
    has_thai = _THAI_SCRIPT_RE.search(text) is not None
    has_latin = _LATIN_SCRIPT_RE.search(text) is not None
    if has_thai and has_latin:
        return "mixed"
    if has_thai:
        return "thai"
    if has_latin:
        return "latin"
    return "neutral"


def canonical_gold_key(row: Mapping[str, Any]) -> str:
    """Return the canonical string a gold answer is counted by for the answer prior."""
    key = row.get("gold_key")
    if isinstance(key, str) and key:
        return key
    return json.dumps(row["gold_symbolic"], ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _row_answer_type(row: Mapping[str, Any]) -> str:
    declared = row.get("answer_type")
    if isinstance(declared, str) and declared:
        return declared
    gold = row["gold_symbolic"]
    if isinstance(gold, Mapping) and isinstance(gold.get("type"), str):
        return gold["type"]
    return "unknown"


def _row_is_parseable(row: Mapping[str, Any]) -> bool:
    declared = row.get("parseable")
    if isinstance(declared, bool):
        return declared
    return bool(row["predicted_text"].strip())


def _row_language(row: Mapping[str, Any]) -> str:
    declared = row.get("language")
    if isinstance(declared, str) and declared:
        return declared
    return classify_language(row["predicted_text"])


def _lenient_flags(rows: Sequence[Mapping[str, Any]]) -> list[bool] | None:
    """Return the lenient correctness flags, or `None` when the rows were scored strictly only."""
    flags: list[bool] = []
    for row in rows:
        value = row.get("correct_lenient")
        if value is None:
            return None
        if not isinstance(value, bool):
            raise ValueError(f"evaluation row {row['qa_id']} has a non-boolean correct_lenient")
        flags.append(value)
    return flags


def _summarize(rows: Sequence[Mapping[str, Any]], accuracy_modes: Sequence[str]) -> dict[str, Any]:
    count = len(rows)
    compliant = sum(1 for row in rows if row["compliant"])
    thai = sum(1 for row in rows if row["thai_consistent"])
    summary: dict[str, Any] = {
        "num_rows": count,
        "num_compliant": compliant,
        "compliance_rate": compliant / count,
        "final_answer_compliance_rate": compliant / count,
        "num_thai_consistent": thai,
        "thai_language_consistency_rate": thai / count,
    }
    if "strict" in accuracy_modes:
        correct = sum(1 for row in rows if row["correct"])
        joint = sum(1 for row in rows if row["correct"] and row["compliant"])
        summary.update(
            {
                "num_correct": correct,
                "accuracy": correct / count,
                "accuracy_strict": correct / count,
                "num_joint": joint,
                "joint_accuracy_and_compliance": joint / count,
                "unparseable_answers": sum(1 for row in rows if not _row_is_parseable(row)),
            }
        )
    else:
        summary.update(
            {
                "num_correct": None,
                "accuracy": None,
                "accuracy_strict": None,
                "num_joint": None,
                "joint_accuracy_and_compliance": None,
                "unparseable_answers": None,
            }
        )
    lenient = _lenient_flags(rows) if "lenient" in accuracy_modes else None
    if lenient is None:
        summary.update(
            {
                "num_correct_lenient": None,
                "accuracy_lenient": None,
                "num_joint_lenient": None,
                "joint_accuracy_lenient_and_compliance": None,
                "unparseable_answers_lenient": None,
            }
        )
    else:
        correct_lenient = sum(1 for flag in lenient if flag)
        joint_lenient = sum(1 for row, flag in zip(rows, lenient, strict=True) if flag and row["compliant"])
        summary.update(
            {
                "num_correct_lenient": correct_lenient,
                "accuracy_lenient": correct_lenient / count,
                "num_joint_lenient": joint_lenient,
                "joint_accuracy_lenient_and_compliance": joint_lenient / count,
                "unparseable_answers_lenient": sum(1 for row in rows if row.get("parseable_lenient") is False),
            }
        )
    return summary


def _grouped(
    rows: Sequence[Mapping[str, Any]],
    key_of: Callable[[Mapping[str, Any]], str],
    accuracy_modes: Sequence[str],
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(key_of(row), []).append(row)
    return {key: _summarize(groups[key], accuracy_modes) for key in sorted(groups)}


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Return the linearly interpolated `q` quantile of already-sorted values."""
    if not 0.0 <= q <= 1.0:
        raise ValueError(f"quantile {q} is outside [0, 1]")
    if not sorted_values:
        raise ValueError("cannot take a percentile of no values")
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * weight


def bootstrap_accuracy_ci(
    labels: Sequence[bool],
    *,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    alpha: float = DEFAULT_CI_ALPHA,
) -> tuple[float, float]:
    """Return the percentile bootstrap 95% CI of the mean of `labels`.

    Resampling uses `random.Random(seed)` over the row order, so the same rows in
    the same order give the same interval on every machine.
    """
    if not labels:
        raise ValueError("cannot bootstrap an empty accuracy")
    if samples < 1:
        raise ValueError(f"bootstrap samples must be positive, got {samples}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"bootstrap alpha must be in (0, 1), got {alpha}")
    count = len(labels)
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(samples):
        drawn = sum(1 for _ in range(count) if labels[rng.randrange(count)])
        means.append(drawn / count)
    means.sort()
    return percentile(means, alpha / 2.0), percentile(means, 1.0 - alpha / 2.0)


def _aligned_text_only_accuracy(
    rows: Sequence[Mapping[str, Any]],
    text_only_rows: Sequence[Mapping[str, Any]],
    accuracy_modes: Sequence[str],
) -> dict[str, Any]:
    validate_rows(text_only_rows)
    text_only_by_id = {row["qa_id"]: row for row in text_only_rows}
    shared = [(row, text_only_by_id[row["qa_id"]]) for row in rows if row["qa_id"] in text_only_by_id]
    if not shared:
        raise ValueError("text-only predictions share no qa_id with the image predictions")
    result: dict[str, Any] = {
        "text_only_accuracy": None,
        "text_only_shortcut_delta": None,
        "text_only_accuracy_lenient": None,
        "text_only_shortcut_delta_lenient": None,
        "text_only_num_rows": len(shared),
    }
    if "strict" in accuracy_modes:
        image_accuracy = sum(1 for row, _ in shared if row["correct"]) / len(shared)
        text_accuracy = sum(1 for _, text_row in shared if text_row["correct"]) / len(shared)
        result.update(
            {
                "image_accuracy": image_accuracy,
                "text_only_accuracy": text_accuracy,
                "text_only_shortcut_delta": image_accuracy - text_accuracy,
            }
        )
    lenient_flags = _lenient_flags([row for row, _ in shared])
    text_only_lenient_flags = _lenient_flags([text_row for _, text_row in shared])
    if "lenient" in accuracy_modes and lenient_flags is not None and text_only_lenient_flags is not None:
        image_accuracy_lenient = sum(1 for flag in lenient_flags if flag) / len(shared)
        text_accuracy_lenient = sum(1 for flag in text_only_lenient_flags if flag) / len(shared)
        result.update(
            {
                "image_accuracy_lenient": image_accuracy_lenient,
                "text_only_accuracy_lenient": text_accuracy_lenient,
                "text_only_shortcut_delta_lenient": image_accuracy_lenient - text_accuracy_lenient,
            }
        )
    return result


def answer_prior_baseline(
    train_rows: Sequence[Mapping[str, Any]], eval_rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Return the most frequent train-split gold answer and always-predict-it accuracy.

    `accuracy` counts eval rows whose canonical gold answer equals that train
    majority answer; it is therefore the accuracy of a constant predictor that
    ignores the image and the question.
    """
    if not eval_rows:
        raise ValueError("the answer prior needs at least one evaluation row")
    if not train_rows:
        return {"train_rows": 0, "answer": None, "answer_key": None, "accuracy": None, "eval_rows": len(eval_rows)}
    counts = Counter(canonical_gold_key(row) for row in train_rows)
    answer_key, _ = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0]
    answer = next(
        (
            str(row["gold_answer_text"])
            for row in train_rows
            if canonical_gold_key(row) == answer_key and row.get("gold_answer_text")
        ),
        answer_key,
    )
    hits = sum(1 for row in eval_rows if canonical_gold_key(row) == answer_key)
    return {
        "train_rows": len(train_rows),
        "answer": answer,
        "answer_key": answer_key,
        "accuracy": hits / len(eval_rows),
        "eval_rows": len(eval_rows),
    }


def aggregate_results(
    rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    ci_alpha: float = DEFAULT_CI_ALPHA,
    text_only_rows: Sequence[Mapping[str, Any]] | None = None,
    train_rows: Sequence[Mapping[str, Any]] | None = None,
    accuracy_modes: Sequence[str] = ACCURACY_MODES,
) -> dict[str, Any]:
    """Return the complete JSON-safe aggregate for one scored split.

    `accuracy_modes` selects the reported accuracy columns: `strict` (the fixed
    delimited-answer policy), `lenient` (evaluation recovery for natural answers),
    or both. `compliance_rate` always comes from the strict policy.
    `text_only_rows` are the same questions answered without the image, so the
    shortcut delta is computed over the shared `qa_id` set; `train_rows` supply
    the majority-answer prior (at minimum `gold_symbolic` per row).
    """
    modes = tuple(accuracy_modes)
    unknown = sorted(set(modes) - set(ACCURACY_MODES))
    if unknown:
        raise ValueError(f"unknown accuracy mode(s) {unknown}; expected a subset of {ACCURACY_MODES}")
    if not modes:
        raise ValueError("at least one accuracy mode must be requested")
    ordered = sorted(rows, key=lambda row: str(row["qa_id"]))
    validate_rows(ordered)
    if not ordered:
        raise ValueError("no evaluation rows to score")

    overall = _summarize(ordered, modes)
    overall["accuracy_ci95"] = (
        list(
            bootstrap_accuracy_ci(
                [bool(row["correct"]) for row in ordered], seed=seed, samples=bootstrap_samples, alpha=ci_alpha
            )
        )
        if "strict" in modes
        else None
    )
    lenient_labels = _lenient_flags(ordered) if "lenient" in modes else None
    overall["accuracy_ci95_lenient"] = (
        list(bootstrap_accuracy_ci(lenient_labels, seed=seed, samples=bootstrap_samples, alpha=ci_alpha))
        if lenient_labels is not None
        else None
    )
    overall["num_images"] = len({row["image_id"] for row in ordered})
    overall["bootstrap"] = {"samples": bootstrap_samples, "seed": seed, "alpha": ci_alpha}

    baselines: dict[str, Any] = {
        "text_only_accuracy": None,
        "text_only_shortcut_delta": None,
        "text_only_accuracy_lenient": None,
        "text_only_shortcut_delta_lenient": None,
        "text_only_num_rows": 0,
        "answer_prior": answer_prior_baseline(list(train_rows or ()), ordered),
    }
    if text_only_rows is not None:
        baselines.update(_aligned_text_only_accuracy(ordered, list(text_only_rows), modes))

    return {
        "accuracy_modes": list(modes),
        "overall": overall,
        "by_domain": _grouped(ordered, lambda row: str(row["domain"]), modes),
        "by_difficulty": _grouped(ordered, lambda row: str(row["difficulty"]), modes),
        "by_task_type": _grouped(ordered, lambda row: str(row["task_type"]), modes),
        "by_relation_family": _grouped(
            ordered, lambda row: relation_family(row["task_type"], row.get("program")), modes
        ),
        "by_language": _grouped(ordered, _row_language, modes),
        "by_answer_type": _grouped(ordered, _row_answer_type, modes),
        "baselines": baselines,
    }
