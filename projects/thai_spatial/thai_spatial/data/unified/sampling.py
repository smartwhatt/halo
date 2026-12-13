"""Training-time prompt sampling across the unified dataset's two source partitions.

The published dataset holds no fixed source mix: a training run selects prompts through
this module, which allocates a per-source quota, stratifies inside each source, and ranks
candidates by a seeded weighted hash, so a rerun with the same config and rows reproduces
the same selection. Evaluation manifests live in `evaluation.py`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from . import contract

#: Default training-time source mix.
DEFAULT_SOURCE_RATIOS: dict[str, float] = {
    contract.SOURCE_RENDERED: 0.75,
    contract.SOURCE_REAL: 0.25,
}

#: Curriculum stages a run can switch between; none of these is baked into the dataset.
CURRICULA: dict[str, dict[str, float]] = {
    "warmup": {contract.SOURCE_RENDERED: 0.90, contract.SOURCE_REAL: 0.10},
    "main": {contract.SOURCE_RENDERED: 0.75, contract.SOURCE_REAL: 0.25},
    "adapt": {contract.SOURCE_RENDERED: 0.60, contract.SOURCE_REAL: 0.40},
}

#: Reliability multipliers. Rendered answers come from the 3D scene; a real row's
#: heuristic tag is evidence, not proof, so it never reaches the rendered weight.
RENDERED_RELIABILITY = 1.0
REAL_TAGGED_RELIABILITY = 0.9
REAL_UNTAGGED_RELIABILITY = 0.7

#: The quality tag marking a real row that passed the heuristic confidence gate.
HEURISTIC_CONFIDENCE_TAG = "heuristic_high_confidence"

#: Tolerance on ``sum(source_ratios)``.
_RATIO_SUM_TOLERANCE = 1e-6

#: Fields every input row must carry; the unified contract guarantees them.
_REQUIRED_FIELDS: tuple[str, ...] = (
    "question_id",
    "image_id",
    "source",
    "scene_group_id",
    "split",
    "task_type",
    "answer_type",
    "reference_frame",
    "structural_difficulty",
    "question_th",
)


def validate_ratios(ratios: Mapping[str, float]) -> None:
    """Raise `ValueError` unless the ratios name both sources, stay positive and sum to 1 (±1e-6)."""
    if not isinstance(ratios, Mapping):
        raise ValueError(f"source ratios must be a mapping, got {type(ratios).__name__}")
    keys = set(ratios)
    expected = set(contract.SOURCES)
    if keys != expected:
        raise ValueError(f"source ratios must have exactly the keys {sorted(expected)}, got {sorted(keys, key=str)}")
    total = 0.0
    for source in contract.SOURCES:
        value = ratios[source]
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"source ratio {source!r} must be a real number, got {type(value).__name__}")
        number = float(value)
        if not math.isfinite(number) or number <= 0.0:
            raise ValueError(f"source ratio {source!r} must be positive and finite, got {value!r}")
        total += number
    if abs(total - 1.0) > _RATIO_SUM_TOLERANCE:
        raise ValueError(f"source ratios must sum to 1 within {_RATIO_SUM_TOLERANCE:g}, got {total!r}")


@dataclass(frozen=True)
class SamplingConfig:
    """One training-time sampling request; the ratios are validated on construction."""

    source_ratios: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_SOURCE_RATIOS))
    seed: int = 0
    per_scene_cap: int = 1
    reliability_weighted: bool = True
    empirical_difficulty_priority: bool = True
    split: str = "train"

    def __post_init__(self) -> None:
        validate_ratios(self.source_ratios)
        object.__setattr__(self, "source_ratios", dict(self.source_ratios))
        if isinstance(self.per_scene_cap, bool) or not isinstance(self.per_scene_cap, int) or self.per_scene_cap < 1:
            raise ValueError(f"per_scene_cap must be a positive integer, got {self.per_scene_cap!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(f"seed must be an integer, got {self.seed!r}")
        if self.split not in contract.SPLITS:
            raise ValueError(f"split must be one of {contract.SPLITS}, got {self.split!r}")


@dataclass(frozen=True)
class SamplingResult:
    """The selected rows, sorted by question id, and the realized report."""

    rows: list[dict[str, Any]]
    report: dict[str, object]


def _rank_unit(seed: int, question_id: str) -> float:
    """A deterministic uniform in (0, 1) keyed by the seed and the question id."""
    digest = hashlib.sha256(f"{seed}:{question_id}".encode()).digest()
    return (int.from_bytes(digest, "big") + 1) / (2**256 + 1)


def _weighted_rank(seed: int, question_id: str, weight: float) -> float:
    """Efraimidis-Spirakis key: a heavier row's key is stochastically closer to 1, so sorts first."""
    return _rank_unit(seed, question_id) ** (1.0 / weight)


def _apportion(ideal: Mapping[Any, float], total: int) -> dict[Any, int]:
    """Largest-remainder apportionment of ``total`` integer slots to fractional ``ideal`` quotas."""
    quotas = {key: math.floor(value) for key, value in ideal.items()}
    remainder = total - sum(quotas.values())
    if remainder > 0 and quotas:
        order = sorted(ideal, key=lambda key: (-(ideal[key] - math.floor(ideal[key])), key))
        for index in range(remainder):
            quotas[order[index % len(order)]] += 1
    return quotas


def _json_list(row: Mapping[str, Any], column: str) -> list[str]:
    """Decode one JSON-list contract column, accepting an already-decoded list."""
    value = row.get(column)
    if value is None:
        return []
    if isinstance(value, str):
        if not value.strip():
            return []
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"question {row.get('question_id')!r}: {column} is not valid JSON: {exc}") from exc
    elif isinstance(value, list | tuple):
        decoded = list(value)
    else:
        raise ValueError(f"question {row.get('question_id')!r}: {column} must be a JSON list")
    if not isinstance(decoded, list):
        raise ValueError(f"question {row.get('question_id')!r}: {column} must decode to a list")
    return [str(item) for item in decoded]


def _reliability_weight(row: Mapping[str, Any]) -> float:
    """The source-reliability multiplier of one QA row."""
    source = row.get("source")
    if source == contract.SOURCE_RENDERED:
        return RENDERED_RELIABILITY
    if source == contract.SOURCE_REAL:
        if HEURISTIC_CONFIDENCE_TAG in _json_list(row, "quality_tags_json"):
            return REAL_TAGGED_RELIABILITY
        return REAL_UNTAGGED_RELIABILITY
    raise ValueError(f"question {row.get('question_id')!r} has unknown source {source!r}")


def _empirical_factor(row: Mapping[str, Any]) -> float:
    """The empirical-difficulty multiplier: mid difficulty (not saturated) ranks higher."""
    value = row.get("empirical_difficulty")
    if value is None:
        return 1.0
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"question {row.get('question_id')!r}: empirical_difficulty must be a number or null")
    difficulty = float(value)
    if not math.isfinite(difficulty) or not 0.0 <= difficulty <= 1.0:
        raise ValueError(
            f"question {row.get('question_id')!r}: empirical_difficulty must lie in [0, 1], got {value!r}"
        )
    return 1.0 + (0.5 - abs(difficulty - 0.5)) * 2.0


def sampling_weights(row: dict[str, Any], config: SamplingConfig) -> float:
    """The sampling weight of one QA row: its source reliability times its empirical-difficulty factor.

    Raises `ValueError` for an unknown source or a malformed ``empirical_difficulty``.
    """
    weight = 1.0
    if config.reliability_weighted:
        weight *= _reliability_weight(row)
    if config.empirical_difficulty_priority:
        weight *= _empirical_factor(row)
    if not math.isfinite(weight) or weight <= 0.0:
        raise ValueError(f"question {row.get('question_id')!r} has a non-positive sampling weight")
    return weight


def _materialize_qa_rows(qa_rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the input as a list after checking the fields both sampling and its report read."""
    rows = list(qa_rows)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"a QA row must be a mapping, got {type(row).__name__}")
        missing = [name for name in _REQUIRED_FIELDS if name not in row]
        if missing:
            raise ValueError(f"QA row {row.get('question_id')!r} is missing required fields {missing}")
        for name in _REQUIRED_FIELDS:
            value = row[name]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"QA row {row['question_id']!r}: {name} must be a non-empty string")
        if row["source"] not in contract.SOURCES:
            raise ValueError(f"QA row {row['question_id']!r}: unknown source {row['source']!r}")
    return rows


def _preference_key(row: dict[str, Any], config: SamplingConfig) -> tuple[float, str]:
    """How a duplicate question ranks: higher weight first, then the smaller question id."""
    return (-sampling_weights(row, config), row["question_id"])


def _dedupe_rows(rows: list[dict[str, Any]], config: SamplingConfig) -> tuple[list[dict[str, Any]], int]:
    """Drop repeated input rows and duplicate questions, keeping one deterministic representative."""
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        question_id = row["question_id"]
        existing = by_id.get(question_id)
        if existing is None:
            by_id[question_id] = row
            continue
        if (existing["image_id"], existing["question_th"]) != (row["image_id"], row["question_th"]):
            raise ValueError(f"question_id {question_id!r} appears with conflicting image or question text")
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for row in by_id.values():
        key = (row["image_id"], row["question_th"])
        current = best.get(key)
        if current is None or _preference_key(row, config) < _preference_key(current, config):
            best[key] = row
    return list(best.values()), len(rows) - len(best)


def _counts_per_source(rows: list[dict[str, Any]], field: str) -> dict[str, dict[str, int]]:
    """Per-source counts of one categorical contract field, with sorted value keys."""
    counts: dict[str, Counter[str]] = {source: Counter() for source in contract.SOURCES}
    for row in rows:
        counts[row["source"]][str(row[field])] += 1
    return {source: dict(sorted(counts[source].items())) for source in contract.SOURCES}


def _question_ids_sha256(rows: list[dict[str, Any]]) -> str:
    """sha256 over the newline-joined selected question ids, sorted."""
    return hashlib.sha256("\n".join(sorted(row["question_id"] for row in rows)).encode("utf-8")).hexdigest()


def _select_from_source(
    rows: list[dict[str, Any]], quota: int, config: SamplingConfig, source: str
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Select up to ``quota`` rows from one source; returns rows, cell warnings and source warnings."""
    if quota <= 0:
        return [], [], []
    if not rows:
        return [], [], [f"{source}: no rows in split {config.split!r} but {quota} prompt(s) were requested"]
    weights = {row["question_id"]: sampling_weights(row, config) for row in rows}
    ranked = sorted(
        rows,
        key=lambda row: (
            -_weighted_rank(config.seed, row["question_id"], weights[row["question_id"]]),
            row["question_id"],
        ),
    )
    strata: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in ranked:
        strata[(row["task_type"], row["answer_type"], row["structural_difficulty"])].append(row)
    targets = _apportion({key: quota * len(members) / len(rows) for key, members in strata.items()}, quota)
    chosen: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    scene_reuse: Counter[str] = Counter()
    cell_warnings: list[str] = []
    for key in sorted(strata):
        if len(chosen) >= quota:
            break
        target = targets[key]
        taken = 0
        for row in strata[key]:
            if taken >= target or len(chosen) >= quota:
                break
            scene = row["scene_group_id"]
            if scene_reuse[scene] >= config.per_scene_cap:
                continue
            chosen.append(row)
            selected_ids.add(row["question_id"])
            scene_reuse[scene] += 1
            taken += 1
        if taken < target:
            cell_warnings.append(
                f"{source} cell {key[0]}/{key[1]}/{key[2]}: selected {taken} of {target} stratified prompt(s)"
            )
    if len(chosen) < quota:
        for row in ranked:
            if len(chosen) >= quota:
                break
            if row["question_id"] in selected_ids:
                continue
            scene = row["scene_group_id"]
            if scene_reuse[scene] < config.per_scene_cap:
                chosen.append(row)
                selected_ids.add(row["question_id"])
                scene_reuse[scene] += 1
    warnings: list[str] = []
    if len(chosen) < quota:
        warnings.append(f"{source}: selected {len(chosen)} of {quota} requested prompt(s)")
    return chosen, cell_warnings, warnings


def curriculum_ratios(name: str) -> Mapping[str, float]:
    """The fixed source mix of one curriculum stage; raises `ValueError` for an unknown name."""
    try:
        ratios = CURRICULA[name]
    except KeyError:
        raise ValueError(f"unknown curriculum {name!r}; expected one of {sorted(CURRICULA)}") from None
    validate_ratios(ratios)
    return dict(ratios)


def realized_report(rows: list[dict[str, Any]]) -> dict[str, object]:
    """The realized distributions, scene reuse and quality-tag counts of a selected row list.

    ``shift_counts`` is the reference-frame mix per source, the camera-space vs image-plane
    shift the merged model has to absorb; a row may carry more than one quality tag.
    """
    rows = _materialize_qa_rows(rows)
    counts = Counter(row["source"] for row in rows)
    total = len(rows)
    quality_tags: dict[str, Counter[str]] = {source: Counter() for source in contract.SOURCES}
    untagged = {source: 0 for source in contract.SOURCES}
    for row in rows:
        tags = _json_list(row, "quality_tags_json")
        if not tags:
            untagged[row["source"]] += 1
        for tag in tags:
            quality_tags[row["source"]][tag] += 1
    scenes = Counter(row["scene_group_id"] for row in rows)
    return {
        "selected": total,
        "rows_by_source": {source: counts.get(source, 0) for source in contract.SOURCES},
        "ratios_by_source": {source: (counts.get(source, 0) / total if total else 0.0) for source in contract.SOURCES},
        "task_type_counts": _counts_per_source(rows, "task_type"),
        "answer_type_counts": _counts_per_source(rows, "answer_type"),
        "structural_difficulty_counts": _counts_per_source(rows, "structural_difficulty"),
        "shift_counts": _counts_per_source(rows, "reference_frame"),
        "scene_reuse_max": max(scenes.values(), default=0),
        "scene_groups_by_source": {
            source: len({row["scene_group_id"] for row in rows if row["source"] == source})
            for source in contract.SOURCES
        },
        "quality_tag_counts": {
            source: {**dict(sorted(quality_tags[source].items())), "untagged": untagged[source]}
            for source in contract.SOURCES
        },
        "question_id_sha256": _question_ids_sha256(rows),
    }


def sample_prompts(qa_rows: Iterable[dict[str, Any]], n: int, config: SamplingConfig) -> SamplingResult:
    """Select ``n`` prompts under ``config``; deterministic for the same rows and config.

    Rows off the configured split are dropped, duplicate questions are collapsed, and a
    source that cannot fill its quota returns what it has with a warning instead of raising.
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise ValueError(f"n must be an integer, got {type(n).__name__}")
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    rows = _materialize_qa_rows(qa_rows)
    on_split = [row for row in rows if row["split"] == config.split]
    eligible, dropped_duplicates = _dedupe_rows(on_split, config)
    by_source: dict[str, list[dict[str, Any]]] = {source: [] for source in contract.SOURCES}
    for row in eligible:
        by_source[row["source"]].append(row)
    quotas = _apportion({source: config.source_ratios[source] * n for source in contract.SOURCES}, n)
    selected: list[dict[str, Any]] = []
    cell_warnings: list[str] = []
    warnings: list[str] = []
    for source in contract.SOURCES:
        chosen, source_cell_warnings, source_warnings = _select_from_source(
            by_source[source], quotas[source], config, source
        )
        selected.extend(chosen)
        cell_warnings.extend(source_cell_warnings)
        warnings.extend(source_warnings)
    selected.sort(key=lambda row: row["question_id"])
    report: dict[str, object] = {
        "requested": n,
        "source_quotas": dict(quotas),
        "target_ratios": dict(config.source_ratios),
    }
    report.update(realized_report(selected))
    report["dropped_off_split"] = len(rows) - len(on_split)
    report["dropped_duplicates"] = dropped_duplicates
    report["unsaturated_cell_warnings"] = sorted(cell_warnings)
    report["warnings"] = sorted(warnings)
    return SamplingResult(rows=selected, report=report)
