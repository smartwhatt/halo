"""Validator precision/recall, category rates and cost from decisions plus human labels.

Joins per-candidate validator decisions (status, rejection codes, cost) with the human
labels exported by the validator QC interface (correct/incorrect, ambiguity, Thai quality,
actual difficulty); candidates without a correctness label stay pending and never enter a
rate, so an under-labeled run reports `insufficient_labels` instead of fabricating numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from thai_spatial.vlm.funnel import STAGE_ORDER, Stage, classify_code

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCHEMA_VERSION = "validator-metrics/1.0"
DEFAULT_VALIDATOR = "default"
DEFAULT_MIN_LABELED = 20
DEFAULT_THAI_QUALITY_THRESHOLD = 2
EMBEDDED_EXAMPLE_LIMIT = 25
PENDING_EXAMPLE_LIMIT = 25
MAX_WARNING_SAMPLES = 5

REPORT_JSON_NAME = "validator_metrics.json"
REPORT_MARKDOWN_NAME = "validator_metrics.md"
FALSE_REJECTIONS_NAME = "false_rejections.jsonl"
FALSE_ACCEPTANCES_NAME = "false_acceptances.jsonl"

CORRECT = "correct"
INCORRECT = "incorrect"
UNSURE = "unsure"

CATEGORY_AMBIGUITY = "ambiguity"
CATEGORY_GROUNDING = "grounding_reference"
CATEGORY_THAI = "thai_quality"
CATEGORY_DIFFICULTY = "difficulty"
CATEGORY_ORDER: tuple[str, ...] = (CATEGORY_AMBIGUITY, CATEGORY_GROUNDING, CATEGORY_THAI, CATEGORY_DIFFICULTY)

STATUS_OK = "ok"
STATUS_SPARSE = "sparse_labels"
STATUS_INSUFFICIENT = "insufficient_labels"

_ACCEPTED_STATUSES = frozenset(
    {
        "selected",
        "accept",
        "accepted",
        "pass",
        "passed",
        "keep",
        "kept",
        "valid",
        "yes",
        "true",
        "1",
        "reclassify",
        "reclassified",
        "soft_repair",
        "soft_score",
        "repair",
        "soft",
        "soft_quality",
    }
)
_REJECTED_STATUSES = frozenset(
    {
        "rejected",
        "reject",
        "drop",
        "dropped",
        "fail",
        "failed",
        "invalid",
        "no",
        "false",
        "0",
        "image_rejected",
        "image_reject",
        "discarded",
        "not_selected",
        "hard_reject",
        "hard",
    }
)
_DEFERRED_STATUSES = frozenset(
    {"information", "deferred", "defer", "unverified", "needs_evidence", "information_only"}
)
_VERDICT_VALUES: Mapping[str, str] = {
    "correct": CORRECT,
    "accept": CORRECT,
    "accepted": CORRECT,
    "pass": CORRECT,
    "passed": CORRECT,
    "true": CORRECT,
    "yes": CORRECT,
    "y": CORRECT,
    "1": CORRECT,
    "ถูก": CORRECT,
    "incorrect": INCORRECT,
    "reject": INCORRECT,
    "rejected": INCORRECT,
    "fail": INCORRECT,
    "failed": INCORRECT,
    "false": INCORRECT,
    "no": INCORRECT,
    "n": INCORRECT,
    "0": INCORRECT,
    "ผิด": INCORRECT,
    "unsure": UNSURE,
    "unknown": UNSURE,
    "not_sure": UNSURE,
    "maybe": UNSURE,
    "ambiguous": UNSURE,
    "ไม่แน่ใจ": UNSURE,
}
_BOOL_VALUES: Mapping[str, bool] = {
    "true": True,
    "yes": True,
    "y": True,
    "1": True,
    "ใช่": True,
    "false": False,
    "no": False,
    "n": False,
    "0": False,
    "ไม่ใช่": False,
}
_DIFFICULTY_VALUES: Mapping[str, str] = {
    "easy": "easy",
    "ง่าย": "easy",
    "medium": "medium",
    "moderate": "medium",
    "ปานกลาง": "medium",
    "hard": "hard",
    "difficult": "hard",
    "ยาก": "hard",
}

_CANDIDATE_ID_FIELDS = ("candidate_id", "candidate_key", "candidate")
_PAIR_ID_FIELDS = ("pair_id", "pair")
_QA_ID_FIELDS = ("qa_id", "qa_key", "qa")
_IMAGE_ID_FIELDS = ("image_id", "image")
_VALIDATOR_FIELDS = ("validator", "validator_id", "config", "config_label", "run", "run_label")
_STATUS_FIELDS = ("automated_status", "status", "decision", "action", "validator_status", "automated_decision")
_ACCEPTED_FIELDS = ("accepted", "is_accepted", "valid", "kept")
_REJECTED_FLAG_FIELDS = ("rejected",)
_DEFERRED_FLAG_FIELDS = ("deferred", "needs_evidence", "information_only", "unverified")
_CODE_FIELDS = (
    "automated_stage_codes",
    "automated_rejection_reasons",
    "automated_codes",
    "rejection_codes",
    "rejection_reasons",
    "reason_codes",
    "stage_codes",
    "stages",
    "codes",
)
_GROUPED_CODE_FIELDS = ("hard_codes", "soft_codes", "info_codes")
_COST_FIELDS = ("cost_usd", "cost", "generation_cost_usd", "total_cost_usd", "automated_cost_usd")
_DIFFICULTY_FIELDS = ("difficulty_band", "predicted_difficulty", "difficulty", "automated_difficulty_band", "band")
_QUESTION_FIELDS = ("question_th", "question", "new_question", "prompt")
_TASK_FIELDS = ("task_type", "skill", "spatial_skill")

_LABEL_VERDICT_FIELDS = ("verdict", "correctness", "correct", "human_verdict", "human_label", "label")
_LABEL_AMBIGUOUS_FIELDS = ("ambiguous", "is_ambiguous", "ambiguity")
_LABEL_THAI_QUALITY_FIELDS = (
    "thai_quality",
    "thai_quality_rating",
    "thai_rating",
    "thai_wording_quality",
    "thai_quality_score",
)
_LABEL_ACTUAL_DIFFICULTY_FIELDS = (
    "actual_difficulty",
    "human_difficulty",
    "true_difficulty",
    "actual_difficulty_band",
    "human_difficulty_band",
)
_LABEL_GROUNDING_FIELDS = ("grounding_ok", "grounded", "grounding_correct", "grounding")
_LABEL_REFERENCE_FIELDS = ("reference_ok", "references_ok", "reference_grounding_ok", "reference_correct")
_LABEL_PREFERENCE_FIELDS = ("preference",)
_LABEL_QUALITY_RATING_FIELDS = ("rating", "new_rating", "rating_new", "quality_rating", "overall_quality")
_LABEL_NOTES_FIELDS = ("notes", "note", "comment")
_LABEL_UPDATED_FIELDS = ("updated_at", "labeled_at", "timestamp")

#: Funnel stage -> the reporting category it belongs to; other stages are not reported.
_STAGE_CATEGORIES: Mapping[Stage, str] = {
    Stage.AMBIGUITY: CATEGORY_AMBIGUITY,
    Stage.ENTITY_REFERENCE: CATEGORY_GROUNDING,
    Stage.THAI_LINGUISTIC: CATEGORY_THAI,
    Stage.DIFFICULTY: CATEGORY_DIFFICULTY,
}
#: Keyword fallback for critic/solver codes whose funnel stage does not name the topic.
_CATEGORY_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("ambig", CATEGORY_AMBIGUITY),
    ("reference", CATEGORY_GROUNDING),
    ("grounding", CATEGORY_GROUNDING),
    ("entity", CATEGORY_GROUNDING),
    ("thai", CATEGORY_THAI),
    ("difficulty", CATEGORY_DIFFICULTY),
)

DEFINITIONS: Mapping[str, str] = {
    "tp": "candidate accepted by the validator and labeled correct",
    "fp": "candidate accepted by the validator and labeled incorrect",
    "fn": "candidate rejected by the validator and labeled correct (a false rejection)",
    "tn": "candidate rejected by the validator and labeled incorrect",
    "precision": "tp / (tp + fp): correctly accepted / all accepted",
    "recall": "tp / (tp + fn): correctly accepted / all truly correct",
    "false_reject_rate": "fn / (tp + fn): truly correct rejected / all truly correct",
    "false_accept_rate": "fp / (tp + fp): incorrect accepted / all accepted",
    "cost_per_valid_question": "total decision cost / tp (accepted and human-correct), null when no tp",
    "deferred": "decision with an information/unverified action: excluded from the confusion matrix and rates",
    "category_rates.validator": "rejections whose codes belong to the category, split by the human verdict",
    "category_rates.human": "human-labeled category issue (ambiguity, low Thai quality, bad grounding, "
    "difficulty mismatch) split by the validator's decision",
}


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _display_path(path: Path) -> str:
    """A path relative to the project root when possible, absolute otherwise."""
    try:
        return str(path.resolve().relative_to(_PROJECT_ROOT))
    except ValueError:
        return str(path)


def _text(value: object) -> str:
    """A scalar field as stripped text; an empty string for a missing or structured value."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, bool) or value is None:
        return ""
    if isinstance(value, int | float):
        return str(value)
    return ""


def _first(row: Mapping[str, Any], names: Sequence[str]) -> object | None:
    """The first present non-empty value among aliased field names."""
    for name in names:
        if name not in row:
            continue
        value = row[name]
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        return value
    return None


def _warning(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


@dataclass
class _InvalidValues:
    """Non-empty label/decision values that could not be parsed, sampled for the report."""

    count: int = 0
    samples: list[dict[str, str]] = field(default_factory=list)

    def add(self, source: str, field: str, value: object) -> None:
        self.count += 1
        if len(self.samples) < MAX_WARNING_SAMPLES * 4:
            self.samples.append({"source": source, "field": field, "value": _text(value)})

    def warning(self) -> dict[str, str] | None:
        if not self.count:
            return None
        examples = ", ".join(f"{sample['field']}={sample['value']!r}" for sample in self.samples[:MAX_WARNING_SAMPLES])
        return _warning(
            "invalid_values",
            f"{self.count} non-empty value(s) could not be parsed and were left empty: {examples}",
        )


@dataclass(frozen=True, kw_only=True)
class Decision:
    """One candidate's automated validator decision."""

    candidate_id: str
    validator: str
    accepted: bool
    status: str
    deferred: bool = False
    codes: tuple[str, ...] = ()
    image_id: str = ""
    pair_id: str | None = None
    qa_id: str | None = None
    difficulty: str | None = None
    task_type: str | None = None
    question: str = ""
    cost_usd: float | None = None


@dataclass(frozen=True, kw_only=True)
class HumanLabel:
    """The human judgments recorded for one candidate; every field is optional."""

    candidate_id: str | None = None
    pair_id: str | None = None
    qa_id: str | None = None
    verdict: str | None = None
    ambiguous: bool | None = None
    thai_quality: int | None = None
    actual_difficulty: str | None = None
    grounding_ok: bool | None = None
    reference_ok: bool | None = None
    preference: str | None = None
    quality_rating: int | None = None
    notes: str = ""
    updated_at: str = ""
    source: str = ""


@dataclass(frozen=True, kw_only=True)
class Joined:
    """One decision with the human label matched to it, if any."""

    decision: Decision
    label: HumanLabel | None


@dataclass(kw_only=True)
class DecisionInput:
    """Every decision read from the inputs, plus the warnings parsing them raised."""

    decisions: list[Decision]
    warnings: list[dict[str, str]]
    sources: list[str]


@dataclass(kw_only=True)
class LabelInput:
    """Every human label that carries a judgment, its field coverage and parse warnings."""

    labels: list[HumanLabel]
    rows: int
    empty_rows: int
    duplicates: int
    coverage: dict[str, Any]
    warnings: list[dict[str, str]]
    sources: list[str]


@dataclass(kw_only=True)
class JoinResult:
    """The decision/label join with the bookkeeping needed to explain its coverage."""

    joined: list[Joined]
    unmatched_label_keys: list[str]
    join_methods: dict[str, int]
    conflicting_joins: int
    shared_labels: int
    labels_used: int


def _ratio(numerator: int | float, denominator: int | float) -> float | None:
    """A rate, or None when the denominator is zero (the metric is undefined, not zero)."""
    if not denominator:
        return None
    return round(float(numerator) / float(denominator), 6)


def _parse_bool(value: object, *, where: str, field_name: str, invalid: _InvalidValues) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = _text(value).casefold()
    if not text:
        return None
    parsed = _BOOL_VALUES.get(text)
    if parsed is None:
        invalid.add(where, field_name, value)
    return parsed


def _parse_quality(value: object, *, where: str, field_name: str, invalid: _InvalidValues) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        invalid.add(where, field_name, value)
        return None
    if isinstance(value, int):
        parsed = value
    else:
        if isinstance(value, float) and not value.is_integer():
            invalid.add(where, field_name, value)
            return None
        text = _text(value)
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            invalid.add(where, field_name, value)
            return None
        if not number.is_integer():
            invalid.add(where, field_name, value)
            return None
        parsed = int(number)
    if parsed not in range(1, 6):
        invalid.add(where, field_name, value)
        return None
    return parsed


def _parse_band(value: object, *, where: str, field_name: str, invalid: _InvalidValues) -> str | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        value = value.get("band")
        if value is None:
            return None
    text = _text(value).casefold()
    if not text:
        return None
    parsed = _DIFFICULTY_VALUES.get(text)
    if parsed is None:
        invalid.add(where, field_name, value)
    return parsed


def _parse_verdict(value: object, *, where: str, invalid: _InvalidValues) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return CORRECT if value else INCORRECT
    text = _text(value).casefold().replace(" ", "_")
    if not text:
        return None
    parsed = _VERDICT_VALUES.get(text)
    if parsed is None:
        invalid.add(where, "verdict", value)
    return parsed


def _parse_status(status: str, *, where: str) -> tuple[bool, bool]:
    """Map an automated status/action to (accepted, deferred); an unknown status raises."""
    text = status.strip().casefold().replace(" ", "_").replace("-", "_")
    if text in _ACCEPTED_STATUSES:
        return True, False
    if text in _REJECTED_STATUSES:
        return False, False
    if text in _DEFERRED_STATUSES:
        return False, True
    raise ValueError(
        f"{where}: unknown validator status {status!r}; expected selected/rejected "
        "or an action such as accept/hard_reject/soft_repair/information"
    )


def _parse_codes(value: object) -> tuple[str, ...]:
    """Rejection codes from a JSON list, a string list, or structured reasons with a `code`."""
    if value is None:
        return ()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list):
                return _parse_codes(parsed)
        return tuple(dict.fromkeys(part.strip() for part in re.split(r"[;,|\n]", text) if part.strip()))
    if isinstance(value, Mapping):
        code = value.get("code")
        return (code.strip(),) if isinstance(code, str) and code.strip() else ()
    if isinstance(value, Sequence) and not isinstance(value, bytes | bytearray):
        codes: list[str] = []
        for entry in value:
            if isinstance(entry, Mapping):
                code = entry.get("code")
                if isinstance(code, str) and code.strip():
                    codes.append(code.strip())
            elif isinstance(entry, str) and entry.strip():
                codes.append(entry.strip())
        return tuple(dict.fromkeys(codes))
    return ()


def _parse_cost(
    value: object,
    *,
    where: str,
    assume_missing_cost_zero: bool,
) -> float | None:
    if value is None:
        return 0.0 if assume_missing_cost_zero else None
    if isinstance(value, bool):
        raise ValueError(f"{where}: cost {value!r} is not a number")
    if isinstance(value, int | float):
        cost = float(value)
    else:
        text = _text(value)
        if not text:
            return 0.0 if assume_missing_cost_zero else None
        try:
            cost = float(text)
        except ValueError as error:
            raise ValueError(f"{where}: cost {value!r} is not a number") from error
    if cost < 0:
        raise ValueError(f"{where}: cost {cost!r} must be non-negative")
    return cost


def _read_csv_records(path: Path) -> list[Mapping[str, Any]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path}: CSV has no header row")
        return [dict(row) for row in reader]


def _read_jsonl_records(path: Path, text: str) -> list[Mapping[str, Any]]:
    records: list[Mapping[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON ({error.msg})") from error
        if not isinstance(record, Mapping):
            raise ValueError(f"{path}:{line_number}: record must be a JSON object")
        records.append(record)
    return records


def _unwrap_records(path: Path, payload: Any) -> list[Mapping[str, Any]]:
    """The record list of a JSON array, a bundle object with an items/records list, or one object."""
    if isinstance(payload, Mapping):
        for key in ("items", "records", "decisions", "labels", "rows"):
            nested = payload.get(key)
            if isinstance(nested, list):
                payload = nested
                break
        else:
            payload = [payload]
    if not isinstance(payload, list):
        raise ValueError(f"{path}: expected a JSON array, an object with an items list, or JSON lines")
    records: list[Mapping[str, Any]] = []
    for position, record in enumerate(payload, start=1):
        if not isinstance(record, Mapping):
            raise ValueError(f"{path}: record {position} must be a JSON object")
        records.append(record)
    return records


def _read_records(path: Path) -> list[Mapping[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist")
    if path.suffix.casefold() == ".csv":
        return _read_csv_records(path)
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError(f"{path} is empty")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return _read_jsonl_records(path, text)
    return _unwrap_records(path, payload)


def _load_input_records(paths: Sequence[Path]) -> list[tuple[Path, int, Mapping[str, Any]]]:
    records: list[tuple[Path, int, Mapping[str, Any]]] = []
    for path in paths:
        for position, record in enumerate(_read_records(path), start=1):
            records.append((path, position, record))
    return records


def _is_comparison_item(record: Mapping[str, Any]) -> bool:
    return isinstance(record.get("variants"), list) or "variant_a" in record or "variant_b" in record


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _qa_difficulty(qa: Mapping[str, Any]) -> object:
    difficulty = qa.get("difficulty")
    return difficulty.get("band") if isinstance(difficulty, Mapping) else None


def _decision_from_comparison_item(
    item: Mapping[str, Any],
    *,
    where: str,
    default_validator: str,
    assume_missing_cost_zero: bool,
    invalid: _InvalidValues,
) -> list[Decision]:
    """One decision per variant that carries an automated status (the QC old/new convention)."""
    pair_id = _text(item.get("pair_id")) or None
    image_id = _text(item.get("image_id"))
    entries: list[tuple[str, Mapping[str, Any]]] = []
    variants = item.get("variants")
    if isinstance(variants, list):
        for position, variant in enumerate(variants):
            if isinstance(variant, Mapping):
                name = _text(variant.get("variant")) or _text(variant.get("label")) or str(position)
                entries.append((name, variant))
    else:
        for key in ("variant_a", "variant_b"):
            variant = item.get(key)
            if isinstance(variant, Mapping):
                entries.append((_text(variant.get("variant")) or _text(variant.get("label")) or key, variant))
    decided = [(name, variant) for name, variant in entries if _text(variant.get("status"))]
    if not decided:
        raise ValueError(f"{where}: comparison record {pair_id or '?'} carries no variant status")
    decisions: list[Decision] = []
    for name, variant in decided:
        variant_where = f"{where}[{name}]"
        metadata = _mapping(variant.get("metadata"))
        qa = _mapping(variant.get("qa"))
        status = _text(variant.get("status"))
        accepted, deferred = _parse_status(status, where=variant_where)
        base_id = pair_id or _text(_first(item, _CANDIDATE_ID_FIELDS)) or _text(qa.get("qa_id")) or image_id
        if not base_id:
            raise ValueError(f"{where}: comparison record has no pair_id, candidate_id or image_id")
        cost = _parse_cost(
            _first(metadata, _COST_FIELDS),
            where=variant_where,
            assume_missing_cost_zero=assume_missing_cost_zero,
        )
        decisions.append(
            Decision(
                candidate_id=base_id if len(decided) == 1 else f"{base_id}::{name}",
                validator=_text(_first(metadata, _VALIDATOR_FIELDS)) or default_validator,
                accepted=accepted,
                status=status,
                deferred=deferred,
                codes=_parse_codes(_first(metadata, _CODE_FIELDS)),
                image_id=image_id or _text(qa.get("image_id")),
                pair_id=pair_id,
                qa_id=_text(qa.get("qa_id")) or None,
                difficulty=_parse_band(
                    _first(metadata, _DIFFICULTY_FIELDS) or _qa_difficulty(qa),
                    where=variant_where,
                    field_name="difficulty",
                    invalid=invalid,
                ),
                task_type=_text(_first(metadata, _TASK_FIELDS)) or _text(_first(qa, _TASK_FIELDS)) or None,
                question=_text(_first(qa, _QUESTION_FIELDS)),
                cost_usd=cost,
            )
        )
    return decisions


def _decision_codes(row: Mapping[str, Any]) -> tuple[str, ...]:
    """Rejection codes from one flat row: a code list, else the validation policy's code groups."""
    codes = _parse_codes(_first(row, _CODE_FIELDS))
    if codes:
        return codes
    grouped: list[str] = []
    for field_name in _GROUPED_CODE_FIELDS:
        grouped.extend(_parse_codes(row.get(field_name)))
    return tuple(dict.fromkeys(grouped))


def _decision_from_row(
    record: Mapping[str, Any],
    *,
    where: str,
    default_validator: str,
    assume_missing_cost_zero: bool,
    invalid: _InvalidValues,
) -> Decision:
    """One decision from a flat decision/candidate row (candidate id, status, codes, cost)."""
    nested = record.get("decision")
    row = (
        {**nested, **{key: value for key, value in record.items() if key != "decision"}}
        if isinstance(nested, Mapping)
        else record
    )
    status_value = _first(row, _STATUS_FIELDS)
    accepted_value = _first(row, _ACCEPTED_FIELDS)
    rejected_value = _first(row, _REJECTED_FLAG_FIELDS)
    deferred_value = _first(row, _DEFERRED_FLAG_FIELDS)
    codes = _decision_codes(row)
    if isinstance(status_value, bool):
        accepted = status_value
        deferred = False
        status = "selected" if accepted else "rejected"
    elif status_value is not None:
        status = _text(status_value)
        accepted, deferred = _parse_status(status, where=where)
    elif deferred_value is not None and _parse_bool(
        deferred_value, where=where, field_name="deferred", invalid=invalid
    ):
        accepted, deferred = False, True
        status = "deferred"
    elif rejected_value is not None:
        rejected_flag = _parse_bool(rejected_value, where=where, field_name="rejected", invalid=invalid)
        if rejected_flag is None:
            raise ValueError(f"{where}: rejected value {rejected_value!r} is not a boolean")
        accepted, deferred = not rejected_flag, False
        status = "selected" if accepted else "rejected"
    elif accepted_value is not None:
        parsed = _parse_bool(accepted_value, where=where, field_name="accepted", invalid=invalid)
        if parsed is None:
            raise ValueError(f"{where}: accepted value {accepted_value!r} is not a boolean")
        accepted = parsed
        deferred = False
        status = "selected" if accepted else "rejected"
    elif codes:
        accepted, deferred = False, False
        status = "rejected"
    else:
        raise ValueError(
            f"{where}: no validator status; the row needs status/accepted/rejection_codes "
            "(or pass --decisions with the candidate artifacts)"
        )
    candidate_id = _text(_first(row, _CANDIDATE_ID_FIELDS))
    pair_id = _text(_first(row, _PAIR_ID_FIELDS)) or None
    qa_id = _text(_first(row, _QA_ID_FIELDS)) or None
    image_id = _text(_first(row, _IMAGE_ID_FIELDS))
    candidate_id = candidate_id or pair_id or qa_id or ""
    if not candidate_id:
        if not image_id:
            raise ValueError(f"{where}: no candidate_id/pair_id/qa_id/image_id to identify the decision")
        candidate_index = _first(row, ("candidate_index", "index"))
        candidate_id = f"{image_id}::{_text(candidate_index)}" if candidate_index is not None else image_id
    cost = _parse_cost(
        _first(row, _COST_FIELDS),
        where=where,
        assume_missing_cost_zero=assume_missing_cost_zero,
    )
    return Decision(
        candidate_id=candidate_id,
        validator=_text(_first(row, _VALIDATOR_FIELDS)) or default_validator,
        accepted=accepted,
        status=status,
        deferred=deferred,
        codes=codes,
        image_id=image_id,
        pair_id=pair_id,
        qa_id=qa_id,
        difficulty=_parse_band(
            _first(row, _DIFFICULTY_FIELDS),
            where=where,
            field_name="difficulty",
            invalid=invalid,
        ),
        task_type=_text(_first(row, _TASK_FIELDS)) or None,
        question=_text(_first(row, _QUESTION_FIELDS)),
        cost_usd=cost,
    )


def _decisions_from_record(
    record: Mapping[str, Any],
    *,
    where: str,
    default_validator: str,
    assume_missing_cost_zero: bool,
    invalid: _InvalidValues,
) -> list[Decision]:
    if _is_comparison_item(record):
        return _decision_from_comparison_item(
            record,
            where=where,
            default_validator=default_validator,
            assume_missing_cost_zero=assume_missing_cost_zero,
            invalid=invalid,
        )
    return [
        _decision_from_row(
            record,
            where=where,
            default_validator=default_validator,
            assume_missing_cost_zero=assume_missing_cost_zero,
            invalid=invalid,
        )
    ]


def _infer_missing_validators(decisions: Sequence[Decision], default_validator: str) -> tuple[list[Decision], int]:
    """Name decisions whose pair id starts with an already-seen validator (bundle pair-id convention)."""
    known = {decision.validator for decision in decisions if decision.validator != default_validator}
    if not known:
        return list(decisions), 0
    resolved: list[Decision] = []
    inferred = 0
    for decision in decisions:
        if decision.validator != default_validator or not decision.pair_id or "::" not in decision.pair_id:
            resolved.append(decision)
            continue
        prefix = decision.pair_id.split("::", 1)[0]
        if prefix in known:
            resolved.append(replace(decision, validator=prefix))
            inferred += 1
        else:
            resolved.append(decision)
    return resolved, inferred


def _finish_decisions(
    decisions: list[Decision],
    *,
    invalid: _InvalidValues,
    default_validator: str,
    sources: list[str],
) -> DecisionInput:
    if not decisions:
        raise ValueError(f"no validator decisions found in {', '.join(sources)}")
    resolved, inferred = _infer_missing_validators(decisions, default_validator)
    warnings: list[dict[str, str]] = []
    if inferred:
        warnings.append(
            _warning(
                "inferred_validator",
                f"{inferred} decision(s) carried no config label; their pair id prefix named a known "
                "validator, so they are grouped under it.",
            )
        )
    duplicates = [
        candidate_id for candidate_id, count in Counter(d.candidate_id for d in resolved).items() if count > 1
    ]
    if duplicates:
        warnings.append(
            _warning(
                "duplicate_decisions",
                f"{len(duplicates)} candidate id(s) occur on more than one decision "
                f"(e.g. {duplicates[:MAX_WARNING_SAMPLES]}); a label may join several decisions.",
            )
        )
    invalid_warning = invalid.warning()
    if invalid_warning is not None:
        warnings.append(invalid_warning)
    return DecisionInput(decisions=resolved, warnings=warnings, sources=sources)


def load_decisions(
    paths: Sequence[Path],
    *,
    default_validator: str = DEFAULT_VALIDATOR,
    assume_missing_cost_zero: bool = False,
) -> DecisionInput:
    """Read validator decisions from JSON, JSONL or CSV files, keeping every parsed warning."""
    records = _load_input_records(paths)
    invalid = _InvalidValues()
    decisions: list[Decision] = []
    for path, position, record in records:
        decisions.extend(
            _decisions_from_record(
                record,
                where=f"{_display_path(path)}:{position}",
                default_validator=default_validator,
                assume_missing_cost_zero=assume_missing_cost_zero,
                invalid=invalid,
            )
        )
    return _finish_decisions(
        decisions,
        invalid=invalid,
        default_validator=default_validator,
        sources=[_display_path(Path(path)) for path in paths],
    )


def load_combined_decisions(
    paths: Sequence[Path],
    *,
    default_validator: str = DEFAULT_VALIDATOR,
    assume_missing_cost_zero: bool = False,
) -> DecisionInput:
    """Derive decisions from one QC export CSV that also carries the automated decision columns."""
    records = _load_input_records(paths)
    invalid = _InvalidValues()
    decisions: list[Decision] = []
    for path, position, record in records:
        where = f"{_display_path(path)}:{position}"
        if _is_comparison_item(record):
            raise ValueError(f"{where}: combined label export must have one row per candidate; pass --decisions")
        try:
            decisions.append(
                _decision_from_row(
                    record,
                    where=where,
                    default_validator=default_validator,
                    assume_missing_cost_zero=assume_missing_cost_zero,
                    invalid=invalid,
                )
            )
        except ValueError as error:
            raise ValueError(
                f"{where}: cannot derive a decision from this label row ({error}); "
                "pass --decisions with the candidate artifacts"
            ) from error
    return _finish_decisions(
        decisions,
        invalid=invalid,
        default_validator=default_validator,
        sources=[_display_path(Path(path)) for path in paths],
    )


def _label_from_row(row: Mapping[str, Any], *, where: str, invalid: _InvalidValues) -> HumanLabel | None:
    """One human label, or None when the row carries no judgment yet."""
    candidate_id = _text(_first(row, _CANDIDATE_ID_FIELDS)) or None
    pair_id = _text(_first(row, _PAIR_ID_FIELDS)) or None
    qa_id = _text(_first(row, _QA_ID_FIELDS)) or None
    if not (candidate_id or pair_id or qa_id):
        raise ValueError(f"{where}: label row needs candidate_id, pair_id or qa_id")
    label = HumanLabel(
        candidate_id=candidate_id,
        pair_id=pair_id,
        qa_id=qa_id,
        verdict=_parse_verdict(_first(row, _LABEL_VERDICT_FIELDS), where=where, invalid=invalid),
        ambiguous=_parse_bool(
            _first(row, _LABEL_AMBIGUOUS_FIELDS),
            where=where,
            field_name="ambiguous",
            invalid=invalid,
        ),
        thai_quality=_parse_quality(
            _first(row, _LABEL_THAI_QUALITY_FIELDS),
            where=where,
            field_name="thai_quality",
            invalid=invalid,
        ),
        actual_difficulty=_parse_band(
            _first(row, _LABEL_ACTUAL_DIFFICULTY_FIELDS),
            where=where,
            field_name="actual_difficulty",
            invalid=invalid,
        ),
        grounding_ok=_parse_bool(
            _first(row, _LABEL_GROUNDING_FIELDS),
            where=where,
            field_name="grounding_ok",
            invalid=invalid,
        ),
        reference_ok=_parse_bool(
            _first(row, _LABEL_REFERENCE_FIELDS),
            where=where,
            field_name="reference_ok",
            invalid=invalid,
        ),
        preference=_text(_first(row, _LABEL_PREFERENCE_FIELDS)) or None,
        quality_rating=_parse_quality(
            _first(row, _LABEL_QUALITY_RATING_FIELDS),
            where=where,
            field_name="quality_rating",
            invalid=invalid,
        ),
        notes=_text(_first(row, _LABEL_NOTES_FIELDS)),
        updated_at=_text(_first(row, _LABEL_UPDATED_FIELDS)),
        source=where,
    )
    return label if _has_judgment(label) else None


def _has_judgment(label: HumanLabel) -> bool:
    values = (
        label.verdict,
        label.ambiguous,
        label.thai_quality,
        label.actual_difficulty,
        label.grounding_ok,
        label.reference_ok,
        label.preference,
        label.quality_rating,
    )
    return any(value is not None for value in values) or bool(label.notes)


def _label_keys(label: HumanLabel) -> tuple[str, ...]:
    return tuple(key for key in (label.candidate_id, label.pair_id, label.qa_id) if key)


def _dedupe_labels(labels: Sequence[HumanLabel]) -> tuple[list[HumanLabel], int]:
    """Last row per key wins (the QC logs are append-only); returns the effective labels."""
    index: dict[str, HumanLabel] = {}
    collisions = 0
    for label in labels:
        for key in _label_keys(label):
            if key in index:
                collisions += 1
            index[key] = label
    effective: list[HumanLabel] = []
    seen: set[int] = set()
    for label in index.values():
        if id(label) in seen:
            continue
        seen.add(id(label))
        effective.append(label)
    return effective, collisions


def _label_coverage(
    labels: Sequence[HumanLabel], rows: int, empty_rows: int, invalid: _InvalidValues
) -> dict[str, Any]:
    def count(predicate: Callable[[HumanLabel], bool]) -> int:
        return sum(1 for label in labels if predicate(label))

    return {
        "rows": rows,
        "rows_with_judgment": len(labels),
        "rows_without_judgment": empty_rows,
        "correctness": count(lambda label: label.verdict is not None),
        "correctness_usable": count(lambda label: label.verdict in (CORRECT, INCORRECT)),
        "unsure": count(lambda label: label.verdict == UNSURE),
        "ambiguous": count(lambda label: label.ambiguous is not None),
        "thai_quality": count(lambda label: label.thai_quality is not None),
        "actual_difficulty": count(lambda label: label.actual_difficulty is not None),
        "grounding_ok": count(lambda label: label.grounding_ok is not None),
        "reference_ok": count(lambda label: label.reference_ok is not None),
        "preference": count(lambda label: label.preference is not None),
        "quality_rating": count(lambda label: label.quality_rating is not None),
        "invalid_values": invalid.count,
    }


def load_labels(paths: Sequence[Path]) -> LabelInput:
    """Read the validator QC label records, keeping only rows that carry a human judgment."""
    records = _load_input_records(paths)
    if not records:
        raise ValueError(f"no label rows found in {', '.join(_display_path(Path(path)) for path in paths)}")
    invalid = _InvalidValues()
    parsed: list[HumanLabel] = []
    empty_rows = 0
    for path, position, record in records:
        label = _label_from_row(record, where=f"{_display_path(path)}:{position}", invalid=invalid)
        if label is None:
            empty_rows += 1
            continue
        parsed.append(label)
    labels, collisions = _dedupe_labels(parsed)
    warnings: list[dict[str, str]] = []
    if collisions:
        warnings.append(
            _warning(
                "duplicate_labels",
                f"{collisions} label key(s) occur on more than one row; the last row per key wins.",
            )
        )
    if not labels:
        warnings.append(
            _warning(
                "no_human_labels",
                f"{len(records)} label row(s) carry no human judgment yet; every decision is pending.",
            )
        )
    invalid_warning = invalid.warning()
    if invalid_warning is not None:
        warnings.append(invalid_warning)
    return LabelInput(
        labels=labels,
        rows=len(records),
        empty_rows=empty_rows,
        duplicates=collisions,
        coverage=_label_coverage(labels, len(records), empty_rows, invalid),
        warnings=warnings,
        sources=[_display_path(Path(path)) for path in paths],
    )


def join_decisions_with_labels(decisions: Sequence[Decision], labels: Sequence[HumanLabel]) -> JoinResult:
    """Match each decision to a label by candidate id, pair id, then qa id (last label row wins)."""
    index: dict[str, HumanLabel] = {}
    for label in labels:
        for key in _label_keys(label):
            index[key] = label
    priority = {"candidate_id": 0, "pair_id": 1, "qa_id": 2}
    joined: list[Joined] = []
    methods: Counter[str] = Counter()
    used: set[int] = set()
    use_count: Counter[int] = Counter()
    conflicting = 0
    for decision in decisions:
        matches: list[tuple[str, HumanLabel]] = []
        for field_name, key in (
            ("candidate_id", decision.candidate_id),
            ("pair_id", decision.pair_id),
            ("qa_id", decision.qa_id),
        ):
            if key and key in index:
                matches.append((field_name, index[key]))
        label: HumanLabel | None = None
        if matches:
            matches.sort(key=lambda match: priority[match[0]])
            method, label = matches[0]
            methods[method] += 1
            used.add(id(label))
            use_count[id(label)] += 1
            if len({id(match[1]) for match in matches}) > 1:
                conflicting += 1
        joined.append(Joined(decision=decision, label=label))
    unmatched = sorted({key for key, label in index.items() if id(label) not in used})
    shared = sum(1 for count in use_count.values() if count > 1)
    return JoinResult(
        joined=joined,
        unmatched_label_keys=unmatched,
        join_methods=dict(sorted(methods.items())),
        conflicting_joins=conflicting,
        shared_labels=shared,
        labels_used=len(used),
    )


def category_for_code(code: str) -> str | None:
    """The reported category one rejection code supports, or None for other funnel stages."""
    stage = classify_code(code)
    if stage in _STAGE_CATEGORIES:
        return _STAGE_CATEGORIES[stage]
    lowered = code.casefold()
    for keyword, category in _CATEGORY_KEYWORDS:
        if keyword in lowered:
            return category
    return None


def _confusion(joined: Sequence[Joined]) -> dict[str, int]:
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "unsure": 0, "pending": 0, "deferred": 0}
    for item in joined:
        if item.decision.deferred:
            counts["deferred"] += 1
            continue
        verdict = item.label.verdict if item.label is not None else None
        if verdict == CORRECT:
            counts["tp" if item.decision.accepted else "fn"] += 1
        elif verdict == INCORRECT:
            counts["fp" if item.decision.accepted else "tn"] += 1
        elif verdict == UNSURE:
            counts["unsure"] += 1
        else:
            counts["pending"] += 1
    counts["n_labeled"] = counts["tp"] + counts["fp"] + counts["fn"] + counts["tn"]
    return counts


def _rates(confusion: Mapping[str, int]) -> dict[str, float | None] | None:
    if not confusion["n_labeled"]:
        return None
    accepted = confusion["tp"] + confusion["fp"]
    truly_correct = confusion["tp"] + confusion["fn"]
    return {
        "precision": _ratio(confusion["tp"], accepted),
        "recall": _ratio(confusion["tp"], truly_correct),
        "false_reject_rate": _ratio(confusion["fn"], truly_correct),
        "false_accept_rate": _ratio(confusion["fp"], accepted),
    }


def _cost_metrics(decisions: Sequence[Decision], confusion: Mapping[str, int]) -> dict[str, Any]:
    costs = [decision.cost_usd for decision in decisions if decision.cost_usd is not None]
    missing = len(decisions) - len(costs)
    total = round(sum(costs), 6) if costs else None
    accepted = sum(1 for decision in decisions if decision.accepted and not decision.deferred)
    return {
        "total_usd": total,
        "decisions_with_cost": len(costs),
        "decisions_missing_cost": missing,
        "cost_coverage": _ratio(len(costs), len(decisions)),
        "accepted": accepted,
        "deferred": sum(1 for decision in decisions if decision.deferred),
        "accepted_valid": confusion["tp"],
        "cost_per_valid_question": _ratio(total, confusion["tp"]) if total is not None else None,
        "cost_per_accepted_question": _ratio(total, accepted) if total is not None else None,
    }


def _human_issue_rates(
    joined: Sequence[Joined],
    *,
    available: Callable[[Joined], bool],
    issue: Callable[[Joined], bool],
) -> dict[str, Any]:
    labeled = [item for item in joined if not item.decision.deferred and item.label is not None and available(item)]
    issues = [item for item in labeled if issue(item)]
    accepted = sum(1 for item in issues if item.decision.accepted)
    return {
        "labeled": len(labeled),
        "issue_count": len(issues),
        "accepted_with_issue": accepted,
        "rejected_with_issue": len(issues) - accepted,
        "issue_false_accept_rate": _ratio(accepted, len(issues)),
        "issue_detection_rate": _ratio(len(issues) - accepted, len(issues)),
        "available": bool(labeled),
    }


def _difficulty_human_side(joined: Sequence[Joined]) -> dict[str, Any]:
    labeled = [
        item
        for item in joined
        if not item.decision.deferred and item.label is not None and item.label.actual_difficulty is not None
    ]
    confusion: dict[str, dict[str, int]] = {}
    compared = matches = mismatches = accepted_mismatches = 0
    for item in labeled:
        predicted = item.decision.difficulty
        actual = item.label.actual_difficulty if item.label is not None else None
        if not predicted or not actual:
            continue
        compared += 1
        confusion.setdefault(predicted, {})
        confusion[predicted][actual] = confusion[predicted].get(actual, 0) + 1
        if predicted == actual:
            matches += 1
            continue
        mismatches += 1
        if item.decision.accepted:
            accepted_mismatches += 1
    return {
        "labeled": len(labeled),
        "compared": compared,
        "prediction_missing": len(labeled) - compared,
        "issue_count": mismatches,
        "accepted_with_issue": accepted_mismatches,
        "rejected_with_issue": mismatches - accepted_mismatches,
        "issue_false_accept_rate": _ratio(accepted_mismatches, mismatches),
        "issue_detection_rate": _ratio(mismatches - accepted_mismatches, mismatches),
        "band_agreement_rate": _ratio(matches, compared),
        "band_confusion": {predicted: dict(sorted(row.items())) for predicted, row in sorted(confusion.items())},
        "available": bool(labeled),
    }


def _human_category_side(category: str, joined: Sequence[Joined], thai_quality_threshold: int) -> dict[str, Any]:
    if category == CATEGORY_DIFFICULTY:
        return _difficulty_human_side(joined)
    if category == CATEGORY_AMBIGUITY:
        return _human_issue_rates(
            joined,
            available=lambda item: item.label is not None and item.label.ambiguous is not None,
            issue=lambda item: bool(item.label is not None and item.label.ambiguous),
        )
    if category == CATEGORY_THAI:
        return _human_issue_rates(
            joined,
            available=lambda item: item.label is not None and item.label.thai_quality is not None,
            issue=lambda item: bool(
                item.label is not None
                and item.label.thai_quality is not None
                and item.label.thai_quality <= thai_quality_threshold
            ),
        )
    return _human_issue_rates(
        joined,
        available=lambda item: (
            item.label is not None and (item.label.grounding_ok is not None or item.label.reference_ok is not None)
        ),
        issue=lambda item: bool(
            item.label is not None and (item.label.grounding_ok is False or item.label.reference_ok is False)
        ),
    )


def _validator_category_side(category: str, joined: Sequence[Joined]) -> dict[str, Any]:
    rejected = [
        item
        for item in joined
        if not item.decision.accepted
        and not item.decision.deferred
        and any(category_for_code(code) == category for code in item.decision.codes)
    ]
    correct = sum(1 for item in rejected if item.label is not None and item.label.verdict == CORRECT)
    incorrect = sum(1 for item in rejected if item.label is not None and item.label.verdict == INCORRECT)
    return {
        "rejections": len(rejected),
        "human_correct": correct,
        "human_incorrect": incorrect,
        "pending": len(rejected) - correct - incorrect,
        "rejection_precision": _ratio(incorrect, correct + incorrect),
        "rejection_false_alarm_rate": _ratio(correct, correct + incorrect),
    }


def _category_rates(joined: Sequence[Joined], *, thai_quality_threshold: int) -> dict[str, dict[str, Any]]:
    rates: dict[str, dict[str, Any]] = {}
    for category in CATEGORY_ORDER:
        validator_side = _validator_category_side(category, joined)
        human_side = _human_category_side(category, joined, thai_quality_threshold)
        rates[category] = {
            "validator": validator_side,
            "human": human_side,
            "available": bool(validator_side["rejections"] or human_side["available"]),
        }
    return rates


def _rejection_stage_counts(joined: Sequence[Joined]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for item in joined:
        if item.decision.accepted or item.decision.deferred:
            continue
        for code in item.decision.codes:
            stage = classify_code(code)
            counts[stage.value if stage is not None else "unclassified"] += 1
    order = [stage.value for stage in STAGE_ORDER] + ["unclassified"]
    return {name: counts[name] for name in order if counts[name]}


def _pending_examples(joined: Sequence[Joined]) -> dict[str, Any]:
    pending = [item for item in joined if item.label is None or item.label.verdict is None]
    return {
        "count": len(pending),
        "candidates": [
            {"candidate_id": item.decision.candidate_id, "validator": item.decision.validator}
            for item in pending[:PENDING_EXAMPLE_LIMIT]
        ],
    }


def _metrics_group(
    name: str,
    joined: Sequence[Joined],
    *,
    min_labeled: int,
    thai_quality_threshold: int,
) -> dict[str, Any]:
    confusion = _confusion(joined)
    labeled = confusion["n_labeled"]
    if labeled == 0:
        status = STATUS_INSUFFICIENT
    elif labeled < min_labeled:
        status = STATUS_SPARSE
    else:
        status = STATUS_OK
    decisions = [item.decision for item in joined]
    deferred = sum(1 for decision in decisions if decision.deferred)
    accepted = sum(1 for decision in decisions if decision.accepted and not decision.deferred)
    deferred_labeled = sum(
        1 for item in joined if item.decision.deferred and item.label is not None and item.label.verdict is not None
    )
    group: dict[str, Any] = {
        "name": name,
        "status": status,
        "decisions": len(joined),
        "accepted": accepted,
        "rejected": len(joined) - accepted - deferred,
        "deferred": deferred,
        "label_coverage": {
            "matched": sum(1 for item in joined if item.label is not None),
            "unmatched": sum(1 for item in joined if item.label is None),
            "correctness_labeled": labeled + confusion["unsure"],
            "correctness_usable": labeled,
            "correctness_unsure": confusion["unsure"],
            "correctness_pending": len(joined) - labeled - confusion["unsure"] - deferred_labeled,
            "deferred": deferred,
        },
        "confusion": confusion,
        "rates": _rates(confusion),
        "category_rates": _category_rates(joined, thai_quality_threshold=thai_quality_threshold),
        "rejection_stage_counts": _rejection_stage_counts(joined),
        "cost": _cost_metrics(decisions, confusion),
    }
    if name == "overall":
        group["pending_examples"] = _pending_examples(joined)
    return group


def summarize(
    joined: Sequence[Joined],
    *,
    min_labeled: int = DEFAULT_MIN_LABELED,
    thai_quality_threshold: int = DEFAULT_THAI_QUALITY_THRESHOLD,
) -> dict[str, dict[str, Any]]:
    """Overall and per-validator metrics groups over one joined decision/label sequence."""
    overall = _metrics_group(
        "overall",
        joined,
        min_labeled=min_labeled,
        thai_quality_threshold=thai_quality_threshold,
    )
    grouped: dict[str, list[Joined]] = defaultdict(list)
    for item in joined:
        grouped[item.decision.validator].append(item)
    per_validator = {
        name: _metrics_group(
            name,
            grouped[name],
            min_labeled=min_labeled,
            thai_quality_threshold=thai_quality_threshold,
        )
        for name in sorted(grouped)
    }
    return {"overall": overall, "per_validator": per_validator}


def _example(item: Joined) -> dict[str, Any]:
    label = item.label
    return {
        "candidate_id": item.decision.candidate_id,
        "validator": item.decision.validator,
        "image_id": item.decision.image_id,
        "status": item.decision.status,
        "deferred": item.decision.deferred,
        "codes": list(item.decision.codes),
        "difficulty": item.decision.difficulty,
        "cost_usd": item.decision.cost_usd,
        "question": item.decision.question,
        "human": {
            "verdict": label.verdict if label is not None else None,
            "ambiguous": label.ambiguous if label is not None else None,
            "thai_quality": label.thai_quality if label is not None else None,
            "actual_difficulty": label.actual_difficulty if label is not None else None,
            "notes": label.notes if label is not None else "",
        },
    }


def _false_examples(joined: Sequence[Joined]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    false_rejections = [
        _example(item)
        for item in joined
        if not item.decision.accepted
        and not item.decision.deferred
        and item.label is not None
        and item.label.verdict == CORRECT
    ]
    false_acceptances = [
        _example(item)
        for item in joined
        if item.decision.accepted and item.label is not None and item.label.verdict == INCORRECT
    ]

    def key(row: Mapping[str, Any]) -> tuple[str, str]:
        return str(row["validator"]), str(row["candidate_id"])

    return sorted(false_rejections, key=key), sorted(false_acceptances, key=key)


def _join_warnings(join: JoinResult) -> list[dict[str, str]]:
    warnings: list[dict[str, str]] = []
    if join.unmatched_label_keys:
        warnings.append(
            _warning(
                "unmatched_labels",
                f"{len(join.unmatched_label_keys)} label key(s) match no decision "
                f"(e.g. {join.unmatched_label_keys[:MAX_WARNING_SAMPLES]}).",
            )
        )
    if join.conflicting_joins:
        warnings.append(
            _warning(
                "conflicting_label_joins",
                f"{join.conflicting_joins} decision(s) matched different labels through different ids; "
                "the candidate id match wins.",
            )
        )
    if join.shared_labels:
        warnings.append(
            _warning(
                "shared_labels",
                f"{join.shared_labels} label(s) joined more than one decision; check duplicate decisions.",
            )
        )
    return warnings


def _metrics_warnings(
    summary: Mapping[str, Mapping[str, Any]],
    label_coverage: Mapping[str, Any],
    min_labeled: int,
) -> list[dict[str, str]]:
    warnings: list[dict[str, str]] = []
    overall = summary["overall"]
    if overall["status"] == STATUS_INSUFFICIENT:
        warnings.append(
            _warning(
                "insufficient_labels",
                f"no candidate carries a correct/incorrect label ({label_coverage['rows']} label row(s): "
                f"{label_coverage['preference']} preference, {label_coverage['quality_rating']} rating, "
                f"{label_coverage['rows_without_judgment']} without judgment); precision/recall are null. "
                "Label the candidates in the validator QC interface and pass its export CSV.",
            )
        )
    elif overall["status"] == STATUS_SPARSE:
        warnings.append(
            _warning(
                "small_sample",
                f"only {overall['label_coverage']['correctness_usable']} correctness label(s), below "
                f"--min-labeled {min_labeled}; the rates are reported but unstable.",
            )
        )
    without_labels = [
        name for name, group in summary["per_validator"].items() if group["status"] == STATUS_INSUFFICIENT
    ]
    if without_labels:
        warnings.append(
            _warning(
                "validator_without_labels",
                f"{len(without_labels)} validator(s) have no correctness labels: {without_labels}; "
                "their metrics are null.",
            )
        )
    sparse = [name for name, group in summary["per_validator"].items() if group["status"] == STATUS_SPARSE]
    if sparse:
        warnings.append(
            _warning(
                "validator_small_sample",
                f"{len(sparse)} validator(s) have fewer than {min_labeled} correctness labels: {sparse}.",
            )
        )
    cost = overall["cost"]
    if cost["decisions_missing_cost"]:
        code = "missing_cost" if not cost["decisions_with_cost"] else "partial_cost"
        warnings.append(
            _warning(
                code,
                f"cost is missing for {cost['decisions_missing_cost']} of {overall['decisions']} decision(s) "
                f"(coverage {cost['cost_coverage']:.1%}); cost per valid question uses the known spend only.",
            )
        )
    return warnings


def build_report(
    decision_input: DecisionInput,
    label_input: LabelInput,
    *,
    min_labeled: int = DEFAULT_MIN_LABELED,
    thai_quality_threshold: int = DEFAULT_THAI_QUALITY_THRESHOLD,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Join the two inputs and build the report payload plus the full false-accept/reject lists."""
    join = join_decisions_with_labels(decision_input.decisions, label_input.labels)
    summary = summarize(
        join.joined,
        min_labeled=min_labeled,
        thai_quality_threshold=thai_quality_threshold,
    )
    overall = summary["overall"]
    false_rejections, false_acceptances = _false_examples(join.joined)
    warnings = [
        *decision_input.warnings,
        *label_input.warnings,
        *_join_warnings(join),
        *_metrics_warnings(summary, label_input.coverage, min_labeled),
    ]
    cost = overall["cost"]
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _now(),
        "status": overall["status"],
        "sources": {"decisions": decision_input.sources, "labels": label_input.sources},
        "summary": {
            "validators": sorted(summary["per_validator"]),
            "decisions": overall["decisions"],
            "accepted": overall["accepted"],
            "rejected": overall["rejected"],
            "correctness_labeled": overall["label_coverage"]["correctness_labeled"],
            "correctness_usable": overall["label_coverage"]["correctness_usable"],
            "correctness_unsure": overall["label_coverage"]["correctness_unsure"],
            "correctness_pending": overall["label_coverage"]["correctness_pending"],
            "deferred": overall["deferred"],
            "label_rows": label_input.rows,
            "labels_with_judgment": len(label_input.labels),
            "matched_labels": join.labels_used,
            "unmatched_labels": len(join.unmatched_label_keys),
            "total_cost_usd": cost["total_usd"],
            "cost_per_valid_question": cost["cost_per_valid_question"],
            "cost_per_accepted_question": cost["cost_per_accepted_question"],
        },
        "warnings": warnings,
        "label_coverage": label_input.coverage,
        "join": {
            "methods": join.join_methods,
            "conflicting_joins": join.conflicting_joins,
            "shared_labels": join.shared_labels,
            "unmatched_label_keys": join.unmatched_label_keys[:PENDING_EXAMPLE_LIMIT],
        },
        "overall": overall,
        "per_validator": summary["per_validator"],
        "examples": {
            "embedded_limit": EMBEDDED_EXAMPLE_LIMIT,
            "false_rejection_total": len(false_rejections),
            "false_acceptance_total": len(false_acceptances),
            "false_rejections": false_rejections[:EMBEDDED_EXAMPLE_LIMIT],
            "false_acceptances": false_acceptances[:EMBEDDED_EXAMPLE_LIMIT],
        },
        "definitions": dict(DEFINITIONS),
    }
    return payload, false_rejections, false_acceptances


def _format_rate(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _format_cost(value: float | None) -> str:
    return "—" if value is None else f"${value:.6f}"


def _summary_table(payload: Mapping[str, Any]) -> list[str]:
    summary = payload["summary"]
    cost = f"{_format_cost(summary['total_cost_usd'])} total"
    return [
        "| metric | value |",
        "|---|---|",
        f"| status | `{payload['status']}` |",
        f"| validators | {', '.join(f'`{name}`' for name in summary['validators']) or '—'} |",
        f"| decisions | {summary['decisions']} ({summary['accepted']} accepted, {summary['rejected']} rejected, "
        f"{summary['deferred']} deferred) |",
        f"| correctness labels | {summary['correctness_usable']} usable, "
        f"{summary['correctness_unsure']} unsure, {summary['correctness_pending']} pending |",
        f"| label rows | {summary['label_rows']} ({summary['labels_with_judgment']} with judgment, "
        f"{summary['matched_labels']} matched) |",
        f"| cost | {cost} |",
        f"| cost per valid question | {_format_cost(summary['cost_per_valid_question'])} |",
        f"| cost per accepted question | {_format_cost(summary['cost_per_accepted_question'])} |",
    ]


def _coverage_table(label_coverage: Mapping[str, Any]) -> list[str]:
    lines = ["| human field | rows |", "|---|---|"]
    for field_name in (
        "rows",
        "rows_with_judgment",
        "correctness",
        "correctness_usable",
        "unsure",
        "ambiguous",
        "thai_quality",
        "actual_difficulty",
        "grounding_ok",
        "reference_ok",
        "preference",
        "quality_rating",
        "invalid_values",
    ):
        lines.append(f"| {field_name} | {label_coverage.get(field_name, 0)} |")
    return lines


def _overall_metrics_lines(overall: Mapping[str, Any]) -> list[str]:
    rates = overall["rates"]
    if rates is None:
        return [
            "No precision/recall/confusion metrics are reported: no candidate carries a usable",
            "correct/incorrect label. The counts below are real; the rates are deliberately null.",
            "",
            f"- accepted: {overall['accepted']} · rejected: {overall['rejected']}",
            f"- unsure: {overall['confusion']['unsure']} · pending: {overall['confusion']['pending']} "
            f"· deferred: {overall['deferred']}",
        ]
    confusion = overall["confusion"]
    return [
        "| metric | value |",
        "|---|---|",
        f"| precision | {_format_rate(rates['precision'])} |",
        f"| recall | {_format_rate(rates['recall'])} |",
        f"| false-reject rate | {_format_rate(rates['false_reject_rate'])} |",
        f"| false-accept rate | {_format_rate(rates['false_accept_rate'])} |",
        "",
        "| decision | human correct | human incorrect |",
        "|---|---|---|",
        f"| accepted | {confusion['tp']} (tp) | {confusion['fp']} (fp) |",
        f"| rejected | {confusion['fn']} (fn) | {confusion['tn']} (tn) |",
        "",
        f"Deferred (information/unverified) decisions excluded from these rates: {overall['deferred']}.",
    ]


def _validator_table(payload: Mapping[str, Any]) -> list[str]:
    lines = [
        "| validator | decisions | labeled | tp | fp | fn | tn | precision | recall "
        "| false reject | false accept | cost/valid |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    groups = [payload["overall"], *payload["per_validator"].values()]
    for group in groups:
        confusion = group["confusion"]
        rates = group["rates"] or {}
        lines.append(
            "| {name} | {decisions} | {labeled} | {tp} | {fp} | {fn} | {tn} | {precision} | {recall} "
            "| {false_reject} | {false_accept} | {cost} |".format(
                name=f"`{group['name']}`",
                decisions=group["decisions"],
                labeled=confusion["n_labeled"],
                tp=confusion["tp"],
                fp=confusion["fp"],
                fn=confusion["fn"],
                tn=confusion["tn"],
                precision=_format_rate(rates.get("precision")),
                recall=_format_rate(rates.get("recall")),
                false_reject=_format_rate(rates.get("false_reject_rate")),
                false_accept=_format_rate(rates.get("false_accept_rate")),
                cost=_format_cost(group["cost"]["cost_per_valid_question"]),
            )
        )
    return lines


def _category_table(overall: Mapping[str, Any]) -> list[str]:
    lines = [
        "| category | validator rejections | human-incorrect | human-correct | rejection precision "
        "| human labels | human issues | issue false-accept | issue detection |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for category in CATEGORY_ORDER:
        rates = overall["category_rates"][category]
        validator_side = rates["validator"]
        human_side = rates["human"]
        lines.append(
            "| {category} | {rejections} | {incorrect} | {correct} | {precision} | {labeled} | {issues} "
            "| {false_accept} | {detection} |".format(
                category=category,
                rejections=validator_side["rejections"],
                incorrect=validator_side["human_incorrect"],
                correct=validator_side["human_correct"],
                precision=_format_rate(validator_side["rejection_precision"]),
                labeled=human_side["labeled"],
                issues=human_side["issue_count"],
                false_accept=_format_rate(human_side["issue_false_accept_rate"]),
                detection=_format_rate(human_side["issue_detection_rate"]),
            )
        )
    return lines


def _difficulty_lines(overall: Mapping[str, Any]) -> list[str]:
    side = overall["category_rates"][CATEGORY_DIFFICULTY]["human"]
    if not side["band_confusion"]:
        return ["No predicted-versus-actual difficulty pairs yet."]
    lines = [
        f"Band agreement: {_format_rate(side['band_agreement_rate'])} over {side['compared']} compared label(s) "
        f"({side['prediction_missing']} labeled candidate(s) carry no predicted band).",
        "",
        "| predicted \\ actual | easy | medium | hard |",
        "|---|---|---|---|",
    ]
    for predicted in ("easy", "medium", "hard"):
        row = side["band_confusion"].get(predicted, {})
        lines.append(f"| {predicted} | {row.get('easy', 0)} | {row.get('medium', 0)} | {row.get('hard', 0)} |")
    return lines


def _example_table(rows: Sequence[Mapping[str, Any]], *, correct_rejected: bool) -> list[str]:
    if not rows:
        return ["None labeled yet."]
    lines = [
        "| candidate | validator | image | codes | human | question |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        codes = "<br>".join(f"`{code}`" for code in row["codes"]) or "—"
        human = row["human"]
        human_parts = [str(human["verdict"])]
        if human["ambiguous"] is not None:
            human_parts.append(f"ambiguous={human['ambiguous']}")
        if human["thai_quality"] is not None:
            human_parts.append(f"thai_quality={human['thai_quality']}")
        if human["notes"]:
            human_parts.append(str(human["notes"]).replace("|", "/"))
        question = str(row["question"]).replace("|", "/")
        expected = "rejected but human-correct" if correct_rejected else "accepted but human-incorrect"
        lines.append(
            f"| `{row['candidate_id']}` | {row['validator']} | {row['image_id']} | {codes} "
            f"| {expected}: {' · '.join(human_parts)} | {question[:160]} |"
        )
    return lines


def _stage_table(payload: Mapping[str, Any]) -> list[str]:
    validators = payload["summary"]["validators"]
    stages: list[str] = []
    for group in [payload["overall"], *payload["per_validator"].values()]:
        for stage in group["rejection_stage_counts"]:
            if stage not in stages:
                stages.append(stage)
    if not stages:
        return ["No rejection codes recorded."]
    lines = ["| stage | overall | " + " | ".join(f"`{name}`" for name in validators) + " |"]
    lines.append("|---|---|" + "---|" * len(validators))
    overall_counts = payload["overall"]["rejection_stage_counts"]
    for stage in stages:
        cells = [str(payload["per_validator"][name]["rejection_stage_counts"].get(stage, 0)) for name in validators]
        lines.append(f"| `{stage}` | {overall_counts.get(stage, 0)} | " + " | ".join(cells) + " |")
    return lines


def render_markdown(payload: Mapping[str, Any]) -> str:
    """The human-readable report: status banner, tables, examples and the usage contract."""
    summary = payload["summary"]
    overall = payload["overall"]
    lines: list[str] = [
        "# Validator precision/recall and cost",
        "",
        f"Generated {payload['generated_at']} from {summary['decisions']} decision(s) "
        f"and {summary['label_rows']} label row(s).",
        "",
    ]
    if payload["status"] == STATUS_INSUFFICIENT:
        lines += [
            "> **INSUFFICIENT HUMAN LABELS.** No candidate carries a correct/incorrect label, so "
            "precision, recall, false-reject/false-accept rates and cost per valid question are "
            "**not computed** (reported as null/—). Nothing here is estimated from preference or "
            "rating labels.",
            "",
        ]
    elif payload["status"] == STATUS_SPARSE:
        lines += [
            f"> **SPARSE LABELS.** Fewer than {summary['correctness_usable']} candidates carry a "
            "correct/incorrect label; the rates are computed but should not be read as stable.",
            "",
        ]
    lines += ["## Summary", "", *_summary_table(payload), "", "## Label coverage", ""]
    lines += _coverage_table(payload["label_coverage"])
    lines += ["", "## Warnings", ""]
    warnings = payload["warnings"]
    lines += [f"- `{warning['code']}`: {warning['message']}" for warning in warnings] if warnings else ["None."]
    lines += ["", "## Overall metrics", "", *_overall_metrics_lines(overall), ""]
    lines += ["## Per-validator metrics", ""]
    if overall["rates"] is None:
        lines += [
            "No validator has a correctness label yet, so the zero counts below are observed labeled "
            "counts (nothing labeled), not measured rates.",
            "",
        ]
    lines += [*_validator_table(payload), ""]
    lines += ["## Category rates", "", *_category_table(overall), ""]
    lines += ["## Difficulty bands", "", *_difficulty_lines(overall), ""]
    lines += [
        "## False rejections (rejected but human-correct)",
        "",
        *_example_table(payload["examples"]["false_rejections"], correct_rejected=True),
        "",
        "## False acceptances (accepted but human-incorrect)",
        "",
        *_example_table(payload["examples"]["false_acceptances"], correct_rejected=False),
        "",
        "## Pending human review",
        "",
        f"{overall['pending_examples']['count']} candidate(s) without a correctness label. First "
        f"{len(overall['pending_examples']['candidates'])}:",
        "",
    ]
    for pending in overall["pending_examples"]["candidates"]:
        lines.append(f"- `{pending['candidate_id']}` ({pending['validator']})")
    lines += [
        "",
        "## Rejection stages",
        "",
        "Counts are rejection-code occurrences, not candidates: one candidate can raise several codes.",
        "",
        *_stage_table(payload),
        "",
        "## How to use after the QC labels exist",
        "",
    ]
    lines += [
        "Expected label CSV columns (aliases accepted; blank means not yet labeled):",
        "",
        "- `candidate_id` (or `pair_id`/`qa_id`) — joins to the decision input.",
        "- `verdict` — `correct` | `incorrect` | `unsure`; this is the only correctness source.",
        "- `ambiguous` 0/1, `thai_quality` 1-5, `actual_difficulty` easy|medium|hard.",
        "- `grounding_ok` / `reference_ok` 0/1 (optional), `notes`, `updated_at` (UTC ISO).",
        "",
        "Commands:",
        "",
        "```bash",
        "# decisions from candidate artifacts/QC bundle + labels from the validator QC export",
        "python -m scripts.validator_metrics --decisions data_store/qc_variants2/records.json \\",
        "    --labels /path/to/validator_qc_export.csv --out data_store/validator_metrics",
        "",
        "# one export CSV already carrying automated_status/automated_stage_codes and the labels",
        "python -m scripts.validator_metrics --labels /path/to/validator_qc_export.csv \\",
        "    --out data_store/validator_metrics",
        "```",
        "",
        "Recovery: an `insufficient_labels` report means the next step is human labeling, not a "
        "metric fix; rerun the same command once the QC interface has exported the labels. "
        "`sparse_labels` reports real numbers with a small-sample warning.",
        "",
        "## Definitions",
        "",
    ]
    lines += [f"- `{name}`: {text}" for name, text in payload["definitions"].items()]
    lines += ["", "## Sources", ""]
    lines += [f"- decisions: `{source}`" for source in payload["sources"]["decisions"]]
    lines += [f"- labels: `{source}`" for source in payload["sources"]["labels"]]
    lines.append("")
    return "\n".join(lines)


def write_report(
    payload: Mapping[str, Any],
    false_rejections: Sequence[Mapping[str, Any]],
    false_acceptances: Sequence[Mapping[str, Any]],
    out_dir: Path,
) -> dict[str, Path]:
    """Write the report JSON/Markdown and the full example JSONL lists under `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": out_dir / REPORT_JSON_NAME,
        "markdown": out_dir / REPORT_MARKDOWN_NAME,
        "false_rejections": out_dir / FALSE_REJECTIONS_NAME,
        "false_acceptances": out_dir / FALSE_ACCEPTANCES_NAME,
    }
    paths["json"].write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    paths["markdown"].write_text(render_markdown(payload), encoding="utf-8")
    for key, rows in (("false_rejections", false_rejections), ("false_acceptances", false_acceptances)):
        paths[key].write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--decisions",
        type=Path,
        nargs="+",
        default=None,
        help="validator decisions/records JSON, JSONL or CSV (candidate artifacts, QC bundle or decision rows); "
        "omit when the --labels rows carry automated_status",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        nargs="+",
        required=True,
        help="human labels JSONL/CSV from the validator QC interface",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help=f"directory for {REPORT_JSON_NAME}, {REPORT_MARKDOWN_NAME} and the example JSONL lists",
    )
    parser.add_argument("--default-validator", default=DEFAULT_VALIDATOR, help="validator name for rows without one")
    parser.add_argument(
        "--min-labeled",
        type=int,
        default=DEFAULT_MIN_LABELED,
        help="below this many correctness labels the report warns about a small sample",
    )
    parser.add_argument(
        "--thai-quality-threshold",
        type=int,
        default=DEFAULT_THAI_QUALITY_THRESHOLD,
        help="a Thai quality rating at or below this threshold counts as a quality issue",
    )
    parser.add_argument(
        "--assume-missing-cost-zero",
        action="store_true",
        help="treat a missing cost as 0 (a decision that never reached generation) instead of a coverage gap",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0 <= args.thai_quality_threshold <= 5:
        parser.error("--thai-quality-threshold must be 0-5")
    if args.min_labeled < 0:
        parser.error("--min-labeled must be non-negative")
    try:
        label_input = load_labels(args.labels)
        if args.decisions:
            decision_input = load_decisions(
                args.decisions,
                default_validator=args.default_validator,
                assume_missing_cost_zero=args.assume_missing_cost_zero,
            )
        else:
            decision_input = load_combined_decisions(
                args.labels,
                default_validator=args.default_validator,
                assume_missing_cost_zero=args.assume_missing_cost_zero,
            )
        payload, false_rejections, false_acceptances = build_report(
            decision_input,
            label_input,
            min_labeled=args.min_labeled,
            thai_quality_threshold=args.thai_quality_threshold,
        )
        paths = write_report(payload, false_rejections, false_acceptances, args.out)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    overall = payload["overall"]
    rates = overall["rates"]
    print(
        f"{payload['status']}: {overall['decisions']} decision(s), "
        f"{overall['accepted']} accepted, {overall['label_coverage']['correctness_usable']} correctness label(s), "
        f"{overall['label_coverage']['correctness_pending']} pending, {overall['deferred']} deferred"
    )
    if rates is None:
        print("precision/recall not computed: no correct/incorrect labels (see the report warnings)")
    else:
        precision = "n/a" if rates["precision"] is None else f"{rates['precision']:.3f}"
        recall = "n/a" if rates["recall"] is None else f"{rates['recall']:.3f}"
        false_reject = "n/a" if rates["false_reject_rate"] is None else f"{rates['false_reject_rate']:.1%}"
        false_accept = "n/a" if rates["false_accept_rate"] is None else f"{rates['false_accept_rate']:.1%}"
        print(f"precision {precision} recall {recall} false-reject {false_reject} false-accept {false_accept}")
    print(f"cost per valid question: {_format_cost(overall['cost']['cost_per_valid_question'])}")
    for path in paths.values():
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
