"""Fixed stratified evaluation manifests over the unified Thai spatial-reasoning dataset.

Model selection compares runs on one frozen validation set, and the final number comes
from a sealed test set: both are built here as immutable, JSON-serializable manifests and
never sampled per run. Scene-group diversity keeps one scene from dominating a slice, and
`verify_manifest` re-checks a manifest against the corpus in a CI-style step.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from . import contract

#: Manifest schema version; bump when a manifest field changes meaning.
EVAL_MANIFEST_SCHEMA_VERSION = "unified-eval/1.0.0"

#: Name the manifest records so a loader can reject a manifest built for another purpose.
EVAL_CREATED_FOR = "combined_eval_v1"

#: Bounds on the per-source selection size; 250-500 per source is the intended range.
MIN_PER_SOURCE = 1
MAX_PER_SOURCE = 1000
DEFAULT_PER_SOURCE = 400
DEFAULT_MIN_PER_SKILL = 10
DEFAULT_CONTROL_FRACTION = 0.1

#: Fields every corpus row must carry; the unified contract guarantees them.
_REQUIRED_FIELDS: tuple[str, ...] = (
    "question_id",
    "image_id",
    "source",
    "scene_group_id",
    "split",
    "task_type",
    "answer_type",
    "structural_difficulty",
    "spatial_skills_json",
)

_TEXT_FIELDS: tuple[str, ...] = (
    "question_id",
    "image_id",
    "source",
    "scene_group_id",
    "split",
    "task_type",
    "answer_type",
    "structural_difficulty",
)


@dataclass(frozen=True)
class EvalSelection:
    """A frozen evaluation selection: rows sorted by source and question id, plus its manifest."""

    rows: list[dict[str, Any]]
    manifest: dict[str, object]


def _skills(row: Mapping[str, Any]) -> list[str]:
    """Decode one row's spatial-skill list; raises `ValueError` when the column is malformed or empty."""
    value = row.get("spatial_skills_json")
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"question {row.get('question_id')!r}: spatial_skills_json is not valid JSON: {exc}"
            ) from exc
    elif isinstance(value, list | tuple):
        decoded = list(value)
    elif value is None:
        decoded = []
    else:
        raise ValueError(f"question {row.get('question_id')!r}: spatial_skills_json must be a JSON list")
    if not isinstance(decoded, list):
        raise ValueError(f"question {row.get('question_id')!r}: spatial_skills_json must decode to a list")
    skills = [str(item) for item in decoded]
    if not skills:
        raise ValueError(f"question {row.get('question_id')!r}: spatial_skills_json is empty")
    return skills


def _materialize_rows(qa_rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the input as a list after checking the fields the manifest and verifier read."""
    rows = list(qa_rows)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"a QA row must be a mapping, got {type(row).__name__}")
        missing = [name for name in _REQUIRED_FIELDS if name not in row]
        if missing:
            raise ValueError(f"QA row {row.get('question_id')!r} is missing required fields {missing}")
        for name in _TEXT_FIELDS:
            value = row[name]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"QA row {row['question_id']!r}: {name} must be a non-empty string")
        if row["source"] not in contract.SOURCES:
            raise ValueError(f"QA row {row['question_id']!r}: unknown source {row['source']!r}")
        _skills(row)
    return rows


def _rank_key(seed: int, question_id: str) -> tuple[str, str]:
    """A deterministic shuffle key: the seeded digest, then the question id as a tie-break."""
    return hashlib.sha256(f"{seed}:{question_id}".encode()).hexdigest(), question_id


def _apportion(ideal: Mapping[Any, float], total: int) -> dict[Any, int]:
    """Largest-remainder apportionment of ``total`` integer slots to fractional ``ideal`` quotas."""
    quotas = {key: math.floor(value) for key, value in ideal.items()}
    remainder = total - sum(quotas.values())
    if remainder > 0 and quotas:
        order = sorted(ideal, key=lambda key: (-(ideal[key] - math.floor(ideal[key])), key))
        for index in range(remainder):
            quotas[order[index % len(order)]] += 1
    return quotas


def _selection_sha256(rows: list[dict[str, Any]]) -> str:
    """sha256 over the newline-joined ``<source>::<question_id>`` pairs, sorted."""
    payload = "\n".join(sorted(f"{row['source']}::{row['question_id']}" for row in rows))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _scene_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Image/scene diversity counters for one source's selected rows."""
    scenes = Counter(row["scene_group_id"] for row in rows)
    images = Counter(row["image_id"] for row in rows)
    return {
        "questions": len(rows),
        "images": len(images),
        "scene_groups": len(scenes),
        "max_questions_per_scene_group": max(scenes.values(), default=0),
        "max_questions_per_image": max(images.values(), default=0),
    }


def _distributions(rows: list[dict[str, Any]], field: str) -> dict[str, dict[str, int]]:
    """Per-source counts of one categorical contract field, with sorted value keys."""
    counts: dict[str, Counter[str]] = {source: Counter() for source in contract.SOURCES}
    for row in rows:
        counts[row["source"]][str(row[field])] += 1
    return {source: dict(sorted(counts[source].items())) for source in contract.SOURCES}


def _skill_distributions(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    """Per-source count of rows exercising each spatial skill; a row counts once per skill."""
    counts: dict[str, Counter[str]] = {source: Counter() for source in contract.SOURCES}
    for row in rows:
        counts[row["source"]].update(set(_skills(row)))
    return {source: dict(sorted(counts[source].items())) for source in contract.SOURCES}


def _skill_reserve(pool_skill_counts: Mapping[str, int], pool_size: int, per_source: int, min_per_skill: int) -> int:
    """How many selection slots to hold back for the skill minimum before the stratified fill.

    The proportional fill would under-cover a skill whose expected share is small, so the
    reserve lets the skill top-up take those rows without starving stratification.
    """
    if min_per_skill <= 0:
        return 0
    deficit = 0.0
    for count in pool_skill_counts.values():
        deficit += max(0.0, min_per_skill - per_source * count / pool_size)
    return min(per_source // 2, math.ceil(deficit))


def _source_pool(rows: list[dict[str, Any]], source: str, split: str) -> list[dict[str, Any]]:
    """The deduplicated rows of one source and split; a repeated id with other content raises `ValueError`."""
    pool: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["source"] != source or row["split"] != split:
            continue
        existing = pool.get(row["question_id"])
        if existing is not None and existing != row:
            raise ValueError(f"question_id {row['question_id']!r} appears more than once with different content")
        pool[row["question_id"]] = row
    return list(pool.values())


def _select_source(
    pool: list[dict[str, Any]], per_source: int, seed: int, min_per_skill: int, source: str
) -> tuple[list[dict[str, Any]], int, list[str]]:
    """Select up to ``per_source`` rows from one source; returns rows, relaxation level and warnings."""
    if not pool:
        return [], 0, [f"{source}: no rows available in the requested split"]
    ranked = sorted(pool, key=lambda row: _rank_key(seed, row["question_id"]))
    skills_by_id = {row["question_id"]: set(_skills(row)) for row in pool}
    pool_skill_counts = Counter(skill for skills in skills_by_id.values() for skill in skills)
    reserve = _skill_reserve(pool_skill_counts, len(pool), per_source, min_per_skill)
    strata: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in ranked:
        strata[(row["task_type"], row["answer_type"], row["structural_difficulty"])].append(row)
    targets = _apportion(
        {key: (per_source - reserve) * len(members) / len(pool) for key, members in strata.items()},
        per_source - reserve,
    )

    chosen: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    scene_totals: Counter[str] = Counter()
    image_totals: Counter[str] = Counter()
    skill_counts: Counter[str] = Counter()

    def take(row: dict[str, Any]) -> None:
        question_id = row["question_id"]
        chosen.append(row)
        selected_ids.add(question_id)
        scene_totals[row["scene_group_id"]] += 1
        image_totals[row["image_id"]] += 1
        skill_counts.update(skills_by_id[question_id])

    def untake(row: dict[str, Any]) -> None:
        question_id = row["question_id"]
        chosen.remove(row)
        selected_ids.discard(question_id)
        scene_totals[row["scene_group_id"]] -= 1
        image_totals[row["image_id"]] -= 1
        skill_counts.subtract(skills_by_id[question_id])

    def can_take(row: dict[str, Any], level: int) -> bool:
        if row["question_id"] in selected_ids:
            return False
        if level >= 2:
            return True
        if image_totals[row["image_id"]]:
            return False
        return level >= 1 or not scene_totals[row["scene_group_id"]]

    def deficient_skills() -> set[str]:
        return {skill for skill in pool_skill_counts if skill_counts[skill] < min_per_skill}

    def top_up_skills(level: int) -> None:
        missing = deficient_skills()
        for row in ranked:
            if len(chosen) >= per_source or not missing:
                return
            if not skills_by_id[row["question_id"]] & missing:
                continue
            if can_take(row, level):
                take(row)
                missing = deficient_skills()

    def fill(level: int) -> None:
        for row in ranked:
            if len(chosen) >= per_source:
                return
            if can_take(row, level):
                take(row)

    def removable(row: dict[str, Any]) -> bool:
        """A row may be swapped out only when removing it cannot create a new deficiency."""
        return all(skill_counts[skill] > min_per_skill for skill in skills_by_id[row["question_id"]])

    def swap_for_skill(missing: set[str], level: int) -> bool:
        # One replacement frees exactly one row, so at the strict level the candidate must share
        # both its image and scene group with that row; above strict only the image must match.
        image_owner: dict[str, dict[str, Any]] | None = None
        if level < 2:
            image_owner = {}
            for member in chosen:
                image_owner.setdefault(member["image_id"], member)
        for row in ranked:
            if row["question_id"] in selected_ids or not skills_by_id[row["question_id"]] & missing:
                continue
            victim = None
            if image_owner is None:
                victim = next((member for member in chosen if removable(member)), None)
            else:
                owner = image_owner.get(row["image_id"])
                if owner is None:
                    # Both the candidate's image and (at strict level) its scene are free, so any
                    # removable row vacates only unused constraints.
                    victim = next((member for member in chosen if removable(member)), None)
                elif not removable(owner) or (level == 0 and owner["scene_group_id"] != row["scene_group_id"]):
                    continue
                else:
                    victim = owner
            if victim is None:
                return False
            untake(victim)
            take(row)
            return True
        return False

    def enforce_skill_minimum(level: int) -> None:
        for _attempt in range(2 * (len(pool) + per_source)):
            missing = deficient_skills()
            if not missing:
                return
            if len(chosen) < per_source:
                before = len(chosen)
                top_up_skills(level)
                if len(chosen) == before:
                    return
            elif not swap_for_skill(missing, level):
                return

    for key in sorted(strata):
        if len(chosen) >= per_source:
            break
        target = targets[key]
        taken = 0
        for row in strata[key]:
            if taken >= target or len(chosen) >= per_source:
                break
            if can_take(row, 0):
                take(row)
                taken += 1
    top_up_skills(0)
    fill(0)
    enforce_skill_minimum(0)
    for level in (1, 2):
        if len(chosen) >= per_source and not deficient_skills():
            break
        top_up_skills(level)
        fill(level)
        enforce_skill_minimum(level)

    scene_max = max(Counter(row["scene_group_id"] for row in chosen).values(), default=0)
    image_max = max(Counter(row["image_id"] for row in chosen).values(), default=0)
    relaxation_level = 2 if image_max > 1 else 1 if scene_max > 1 else 0
    warnings: list[str] = []
    if len(chosen) < per_source:
        warnings.append(f"{source}: selected {len(chosen)} of {per_source} requested evaluation questions")
    if relaxation_level > 0:
        distinct_scenes = len({row["scene_group_id"] for row in chosen if row["source"] == source})
        distinct_images = len({row["image_id"] for row in chosen if row["source"] == source})
        axis = "image" if relaxation_level == 2 else "scene-group"
        warnings.append(
            f"{source}: relaxed {axis} uniqueness to fill {len(chosen)} questions "
            f"from {distinct_scenes} scene groups and {distinct_images} images"
        )
    final_skills = Counter(skill for row in chosen for skill in skills_by_id[row["question_id"]])
    for skill in sorted(pool_skill_counts):
        if final_skills[skill] < min_per_skill:
            warnings.append(f"{source}: skill {skill!r} has {final_skills[skill]} questions, below {min_per_skill}")
    return chosen, relaxation_level, warnings


def _control_ids(rows: list[dict[str, Any]], seed: int, fraction: float) -> list[str]:
    """The deterministic control subset: the lowest seeded control hashes, returned sorted."""
    count = min(len(rows), math.floor(fraction * len(rows) + 0.5)) if fraction > 0 else 0
    ranked = sorted(rows, key=lambda row: hashlib.sha256(f"control:{seed}:{row['question_id']}".encode()).hexdigest())
    return sorted(row["question_id"] for row in ranked[:count])


def build_eval_manifest(
    qa_rows: Iterable[dict[str, Any]],
    *,
    per_source: int = DEFAULT_PER_SOURCE,
    seed: int = 0,
    split: str = "val",
    min_per_skill: int = DEFAULT_MIN_PER_SKILL,
    control_fraction: float = DEFAULT_CONTROL_FRACTION,
    test_seal: bool = False,
) -> EvalSelection:
    """Build the fixed evaluation selection and its manifest for the requested split.

    ``test_seal=True`` selects from the test split and marks the manifest sealed for the
    final evaluation after model selection; raises `ValueError` for out-of-range inputs.
    """
    if (
        isinstance(per_source, bool)
        or not isinstance(per_source, int)
        or not MIN_PER_SOURCE <= per_source <= MAX_PER_SOURCE
    ):
        raise ValueError(f"per_source must be an integer in [{MIN_PER_SOURCE}, {MAX_PER_SOURCE}], got {per_source!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if isinstance(min_per_skill, bool) or not isinstance(min_per_skill, int) or min_per_skill < 0:
        raise ValueError(f"min_per_skill must be a non-negative integer, got {min_per_skill!r}")
    if isinstance(control_fraction, bool) or not isinstance(control_fraction, int | float):
        raise ValueError(f"control_fraction must be a number, got {type(control_fraction).__name__}")
    fraction = float(control_fraction)
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError(f"control_fraction must lie in [0, 1], got {control_fraction!r}")
    if split not in contract.SPLITS:
        raise ValueError(f"split must be one of {contract.SPLITS}, got {split!r}")
    effective_split = "test" if test_seal else split
    rows = _materialize_rows(qa_rows)

    selected_by_source: dict[str, list[dict[str, Any]]] = {}
    scene_counts: dict[str, dict[str, object]] = {}
    warnings: list[str] = []
    for source in contract.SOURCES:
        pool = _source_pool(rows, source, effective_split)
        chosen, relaxation_level, source_warnings = _select_source(pool, per_source, seed, min_per_skill, source)
        selected_by_source[source] = chosen
        counts = _scene_counts(chosen)
        counts["relaxed"] = relaxation_level > 0
        counts["relaxation_level"] = relaxation_level
        scene_counts[source] = counts
        warnings.extend(source_warnings)

    selected = [row for source in contract.SOURCES for row in selected_by_source[source]]
    selected.sort(key=lambda row: (row["source"], row["question_id"]))
    control_ids = _control_ids(selected, seed, fraction)
    manifest: dict[str, object] = {
        "schema_version": EVAL_MANIFEST_SCHEMA_VERSION,
        "unified_schema_version": contract.UNIFIED_SCHEMA_VERSION,
        "created_for": EVAL_CREATED_FOR,
        "seed": seed,
        "split": effective_split,
        "sealed": bool(test_seal),
        "purpose": "final_evaluation_after_model_selection" if test_seal else "model_selection_diagnostics",
        "per_source": per_source,
        "min_per_skill": min_per_skill,
        "targets": {source: per_source for source in contract.SOURCES},
        "realized": {source: len(selected_by_source[source]) for source in contract.SOURCES},
        "total": len(selected),
        "distributions": {
            "task_type": _distributions(selected, "task_type"),
            "answer_type": _distributions(selected, "answer_type"),
            "structural_band": _distributions(selected, "structural_difficulty"),
            "spatial_skill": _skill_distributions(selected),
        },
        "scene_counts": scene_counts,
        "control": {"fraction": fraction, "count": len(control_ids), "question_ids": control_ids},
        "selection_sha256": _selection_sha256(selected),
        "warnings": sorted(warnings),
    }
    return EvalSelection(rows=selected, manifest=manifest)


def verify_manifest(selection: EvalSelection, qa_rows: Iterable[dict[str, Any]]) -> None:
    """Raise `ValueError` when the manifest disagrees with its rows or the corpus; otherwise return.

    The corpus check is the CI-style guard: every selected question must exist in the given
    split, the selection hash must match, and scene/image diversity must hold at the level
    the manifest records.
    """
    manifest = selection.manifest
    if not isinstance(manifest, dict):
        raise ValueError("an evaluation manifest must be a mapping")
    if manifest.get("schema_version") != EVAL_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"manifest schema version {manifest.get('schema_version')!r} is not {EVAL_MANIFEST_SCHEMA_VERSION!r}"
        )
    if manifest.get("created_for") != EVAL_CREATED_FOR:
        raise ValueError(f"manifest created_for {manifest.get('created_for')!r} is not {EVAL_CREATED_FOR!r}")
    rows = selection.rows
    if not isinstance(rows, list):
        raise ValueError(f"selection rows must be a list, got {type(rows).__name__}")
    _materialize_rows(rows)
    split = manifest.get("split")
    if split not in contract.SPLITS:
        raise ValueError(f"manifest split {split!r} is not one of {contract.SPLITS}")
    if manifest.get("sealed") and split != "test":
        raise ValueError("a sealed manifest must select from the test split")
    keys = [(row["source"], row["question_id"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("the selection repeats a question id")
    for row in rows:
        if row["split"] != split:
            raise ValueError(f"question {row['question_id']!r} is from split {row['split']!r}, not {split!r}")

    corpus: dict[tuple[str, str], dict[str, Any]] = {}
    for row in qa_rows:
        if not isinstance(row, dict) or "source" not in row or "question_id" not in row:
            raise ValueError("qa_rows must hold unified QA mappings with source and question_id")
        key = (row["source"], row["question_id"])
        existing = corpus.get(key)
        if existing is not None and existing != row:
            raise ValueError(f"question {row['question_id']!r} appears more than once in qa_rows")
        corpus[key] = row
    for row in rows:
        corpus_row = corpus.get((row["source"], row["question_id"]))
        if corpus_row is None:
            raise ValueError(f"selected question {row['question_id']!r} is absent from qa_rows")
        if corpus_row.get("split") != split:
            raise ValueError(f"selected question {row['question_id']!r} is not from the manifest split {split!r}")
        if corpus_row != row:
            raise ValueError(f"selected question {row['question_id']!r} differs from its qa_rows record")

    realized = Counter(row["source"] for row in rows)
    expected = {source: realized.get(source, 0) for source in contract.SOURCES}
    if manifest.get("realized") != expected:
        raise ValueError(f"manifest realized counts {manifest.get('realized')!r} do not match rows {expected!r}")
    if manifest.get("total") != len(rows):
        raise ValueError(f"manifest total {manifest.get('total')!r} does not match {len(rows)} selected rows")
    per_source = manifest.get("per_source")
    if manifest.get("targets") != {source: per_source for source in contract.SOURCES}:
        raise ValueError(f"manifest targets {manifest.get('targets')!r} do not match per_source {per_source!r}")
    if manifest.get("selection_sha256") != _selection_sha256(rows):
        raise ValueError("manifest selection_sha256 does not match the selected rows")

    recorded_scene_counts = manifest.get("scene_counts")
    if not isinstance(recorded_scene_counts, Mapping):
        raise ValueError("manifest scene_counts must be a mapping")
    for source in contract.SOURCES:
        source_rows = [row for row in rows if row["source"] == source]
        recorded = recorded_scene_counts.get(source)
        if not isinstance(recorded, Mapping):
            raise ValueError(f"manifest scene_counts is missing source {source!r}")
        actual = _scene_counts(source_rows)
        for field, value in actual.items():
            if recorded.get(field) != value:
                raise ValueError(
                    f"scene_counts[{source!r}][{field!r}] is {recorded.get(field)!r}, rows give {value!r}"
                )
        level = recorded.get("relaxation_level")
        if level not in (0, 1, 2) or recorded.get("relaxed") is not (level > 0):
            raise ValueError(f"scene_counts[{source!r}] has an inconsistent relaxation record")
        if level == 0 and (actual["max_questions_per_scene_group"] > 1 or actual["max_questions_per_image"] > 1):
            raise ValueError(f"{source}: a scene group or image is repeated although the manifest is strict")
        if level == 1 and actual["max_questions_per_image"] > 1:
            raise ValueError(f"{source}: an image is repeated although scene-group relaxation keeps images unique")

    scene_sources: dict[str, str] = {}
    for row in rows:
        other = scene_sources.setdefault(row["scene_group_id"], row["source"])
        if other != row["source"]:
            raise ValueError(
                f"scene group {row['scene_group_id']!r} appears under sources {other!r} and {row['source']!r}"
            )

    control = manifest.get("control")
    if not isinstance(control, Mapping):
        raise ValueError("manifest control must be a mapping")
    control_ids = control.get("question_ids")
    if not isinstance(control_ids, list) or any(not isinstance(item, str) for item in control_ids):
        raise ValueError("manifest control.question_ids must be a list of question ids")
    if len(set(control_ids)) != len(control_ids):
        raise ValueError("manifest control ids repeat")
    if control.get("count") != len(control_ids):
        raise ValueError("manifest control.count does not match its question ids")
    control_fraction = control.get("fraction")
    if (
        isinstance(control_fraction, bool)
        or not isinstance(control_fraction, int | float)
        or not 0.0 <= float(control_fraction) <= 1.0
    ):
        raise ValueError(f"manifest control.fraction {control_fraction!r} is outside [0, 1]")
    selected_ids = {row["question_id"] for row in rows}
    stray = [question_id for question_id in control_ids if question_id not in selected_ids]
    if stray:
        raise ValueError(f"manifest control ids are not in the selection: {stray[:3]}")
