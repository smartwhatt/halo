"""Deterministic repair of yes/no-flavored questions whose gold answer is not boolean.

Version 1.0.0 of the unified dataset phrases real direction, label and ordered questions as yes/no
confirmations — sometimes with the marker before a trailing instruction or particle — so a literal answer
scores zero. This module audits every question, rewrites exactly the inconsistent ones with the Thai
template their answer type requires, records the change in six correction columns, and quarantines what it
cannot rebuild, including a boolean gold paired with an open question. Every other row and column is kept.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa

from ...rewards.answer_matching import asserted_direction, is_yes_no_question
from .contract import QA_COLUMNS, SOURCE_RENDERED, SOURCES

#: Contract version of the corrected dataset revision.
SCHEMA_VERSION = "unified/1.1.0"

#: The audit trail appended to every corrected QA row.
CORRECTION_COLUMNS: tuple[str, ...] = (
    "question_th_original",
    "question_correction_method",
    "question_correction_reason",
    "question_contract",
    "question_semantics_consistent",
    "well_posed_original",
)

#: The deterministic template that produced a repaired question.
CORRECTION_METHODS: tuple[str, ...] = (
    "program_direction_seeking_template",
    "program_between_template",
    "program_ordering_template",
)

#: The question contract each answer type requires; an unlisted type keeps the "other" contract.
_CONTRACT_BY_ANSWER_TYPE: dict[str, str] = {
    "boolean": "yes_no",
    "direction": "direction_seeking",
    "label": "label",
    "ordered": "ordering",
}

#: The axis a yes/no question's asserted relation implies, used when the answer records no axis.
_AXIS_BY_ASSERTED_DIRECTION: dict[str, str] = {
    "left": "x",
    "right": "x",
    "above": "y",
    "below": "y",
    "front": "depth",
    "behind": "depth",
}

#: Templates that turn a yes/no direction question into an open direction-seeking one.
_DIRECTION_TEMPLATES: dict[str, str] = {
    "x": "เมื่อเทียบกับ {reference} แล้ว {subject} อยู่ทางด้านซ้ายหรือทางขวา?",
    "y": "เมื่อเทียบกับ {reference} แล้ว {subject} อยู่ด้านบนหรือด้านล่าง?",
    "depth": "เมื่อเทียบกับ {reference} แล้ว {subject} อยู่ด้านหน้าหรือด้านหลัง?",
}

#: Templates that turn a yes/no "between" question into an open middle-object one.
_LABEL_TEMPLATES: dict[str, str] = {
    "x": "ตามแนวนอนจากซ้ายไปขวา ระหว่าง {anchor_a} และ {anchor_b} สิ่งใดอยู่ตรงกลาง?",
    "y": "ตามแนวดิ่งจากบนลงล่าง ระหว่าง {anchor_a} และ {anchor_b} สิ่งใดอยู่ตรงกลาง?",
}

#: Templates that turn a yes/no ordering question into an open ordering one.
_ORDERED_TEMPLATES: dict[str, str] = {
    "x": "จงเรียงลำดับ {items} จากซ้ายไปขวา",
    "y": "จงเรียงลำดับ {items} จากบนลงล่าง",
    "depth": "จงเรียงลำดับ {items} จากใกล้กล้องไปไกลกล้อง",
}

#: The axes a recorded answer can name without losing the relation it encodes.
_USABLE_AXES = ("x", "y", "depth")
_LABEL_AXES = ("x", "y")

#: Thai yes/no markers a real question can leave before a trailing instruction or particle
#: ("...หรือไม่ จงตอบตามภาพ", "...หรือไม่ อย่างไร?", "...หรือไม่ ครับ?"); "ใช่ไหม" repeats the "ไหม" match.
_YES_NO_MARKERS = ("หรือไม่", "หรือเปล่า", "ใช่ไหม", "ไหม")

#: The full corrected row's columns: the unified QA contract plus the audit trail.
_CORRECTED_COLUMNS = frozenset((*QA_COLUMNS, *CORRECTION_COLUMNS))


class _UnrepairableQuestion(ValueError):
    """A row whose question cannot be rebuilt deterministically from its recorded answer."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class RowAudit:
    """One row's question semantics: what it asserts, what it should ask, and whether they agree."""

    is_yes_no: bool
    asserted_direction: str | None
    answer_type: str
    contract: str
    consistent: bool
    reason: str


@dataclass(frozen=True)
class Correction:
    """The deterministic replacement question for one inconsistent row, and why it was chosen."""

    question_th: str
    method: str
    reason: str
    original_question_th: str


@dataclass(frozen=True)
class Quarantine:
    """One row the corrections could not rebuild safely, and what blocked it."""

    question_id: str
    source: str
    reason: str
    detail: str


def _row_text(row: Mapping[str, Any], column: str) -> str:
    """A non-empty string column of a unified row; a missing or blank value raises `ValueError`."""
    value = row.get(column)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"unified QA row: {column} must be a non-empty string, got {value!r}")
    return value


def _question_id(row: Mapping[str, Any]) -> str:
    """The row's question id, for actionable quarantine details."""
    return _row_text(row, "question_id")


def _answer_object(row: Mapping[str, Any]) -> dict[str, Any]:
    """Decode the row's canonical symbolic answer; a malformed value is unrepairable."""
    raw = row.get("answer_symbolic")
    if not isinstance(raw, str):
        raise _UnrepairableQuestion(
            "invalid_answer_symbolic",
            f"{_question_id(row)}: answer_symbolic is a {type(raw).__name__}, not a JSON string",
        )
    try:
        answer = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise _UnrepairableQuestion(
            "invalid_answer_symbolic", f"{_question_id(row)}: answer_symbolic is not valid JSON: {exc}"
        ) from exc
    if not isinstance(answer, dict):
        raise _UnrepairableQuestion(
            "invalid_answer_symbolic", f"{_question_id(row)}: answer_symbolic is a JSON {type(answer).__name__}"
        )
    return answer


def _program_object(row: Mapping[str, Any]) -> dict[str, Any]:
    """Decode the functional program a real row keeps in `source_metadata_json`; absent means empty.

    The real partition stores the re-executed program under "program"; "program_json" is the frozen
    source field's name and is accepted for a row that keeps the source spelling.
    """
    raw = row.get("source_metadata_json")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if not isinstance(raw, str):
        raise ValueError(f"{_question_id(row)}: source_metadata_json is a {type(raw).__name__}, not a JSON string")
    try:
        metadata = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{_question_id(row)}: source_metadata_json is not valid JSON: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"{_question_id(row)}: source_metadata_json is not a JSON object")
    program = metadata.get("program")
    if program is None:
        program = metadata.get("program_json")
    if program is None:
        return {}
    if not isinstance(program, dict):
        raise ValueError(f"{_question_id(row)}: source_metadata_json program is not a JSON object")
    return program


def _entity_label(entity: Any) -> str | None:
    """The Thai surface a recorded answer entity carries, or None when it is absent or blank."""
    if not isinstance(entity, dict):
        return None
    label = entity.get("label_th")
    if not isinstance(label, str) or not label.strip():
        return None
    return label


def _usable_axis(value: Any) -> str | None:
    """A recorded axis this module has a template for, or None for an absent or unknown one."""
    return value if value in _USABLE_AXES else None


def _direction_axis(
    row: Mapping[str, Any], answer: Mapping[str, Any], program: Mapping[str, Any], asserted: str | None
) -> str:
    """Resolve the direction template axis; a row that records none and asserts none is unrepairable."""
    axis = _usable_axis(answer.get("axis")) or _usable_axis(program.get("axis"))
    if axis is None and answer.get("frame") == "scene_depth":
        axis = "depth"
    if axis is None and asserted is not None:
        axis = _AXIS_BY_ASSERTED_DIRECTION.get(asserted)
    if axis is None:
        raise _UnrepairableQuestion(
            "missing_axis",
            f"{_question_id(row)}: direction answer records no usable axis and the question asserts none",
        )
    return axis


def _label_axis(program: Mapping[str, Any]) -> str:
    """The between program's axis; a missing axis defaults to the horizontal one."""
    axis = program.get("axis")
    if axis is None:
        return "x"
    if axis in _LABEL_AXES:
        return axis
    raise _UnrepairableQuestion("unsupported_axis", f"between program axis {axis!r} has no middle-object template")


def _direction_correction(row: Mapping[str, Any], answer: Mapping[str, Any], audit: RowAudit) -> Correction:
    """Rebuild a direction question from the gold entities and the axis the answer records."""
    subject = _entity_label(answer.get("subject"))
    reference = _entity_label(answer.get("reference"))
    if subject is None or reference is None:
        raise _UnrepairableQuestion(
            "missing_program_entities",
            f"{_question_id(row)}: direction answer lacks a subject or reference label_th",
        )
    axis = _direction_axis(row, answer, _program_object(row), audit.asserted_direction)
    template = _DIRECTION_TEMPLATES[axis]
    return Correction(
        question_th=template.format(reference=reference, subject=subject),
        method="program_direction_seeking_template",
        reason=audit.reason,
        original_question_th=_row_text(row, "question_th"),
    )


def _label_correction(row: Mapping[str, Any], answer: Mapping[str, Any], audit: RowAudit) -> Correction:
    """Rebuild a between question from its two anchors and the program's axis."""
    anchors = answer.get("anchors")
    labels = [_entity_label(anchor) for anchor in anchors] if isinstance(anchors, list) else []
    if len(labels) != 2 or any(label is None for label in labels):
        raise _UnrepairableQuestion(
            "missing_anchors", f"{_question_id(row)}: label answer does not carry two anchor label_th strings"
        )
    axis = _label_axis(_program_object(row))
    template = _LABEL_TEMPLATES[axis]
    return Correction(
        question_th=template.format(anchor_a=labels[0], anchor_b=labels[1]),
        method="program_between_template",
        reason=audit.reason,
        original_question_th=_row_text(row, "question_th"),
    )


def _ordered_correction(row: Mapping[str, Any], answer: Mapping[str, Any], audit: RowAudit) -> Correction:
    """Rebuild an ordering question from the recorded items and axis."""
    items = answer.get("items")
    labels = [_entity_label(item) for item in items] if isinstance(items, list) else []
    if len(labels) < 2 or any(label is None for label in labels):
        raise _UnrepairableQuestion(
            "missing_ordering_items", f"{_question_id(row)}: ordered answer does not carry at least two labelled items"
        )
    axis = answer.get("axis")
    if axis not in _ORDERED_TEMPLATES:
        raise _UnrepairableQuestion(
            "missing_ordering_items", f"{_question_id(row)}: ordered answer records no usable axis, got {axis!r}"
        )
    template = _ORDERED_TEMPLATES[axis]
    return Correction(
        question_th=template.format(items=", ".join(label for label in labels if label is not None)),
        method="program_ordering_template",
        reason=audit.reason,
        original_question_th=_row_text(row, "question_th"),
    )


def _correction(row: Mapping[str, Any], audit: RowAudit) -> Correction:
    """The deterministic replacement question for an inconsistent row, or `_UnrepairableQuestion`."""
    if row.get("source") == SOURCE_RENDERED:
        raise _UnrepairableQuestion(
            "unexpected_rendered_inconsistency",
            f"{_question_id(row)}: rendered question is yes/no-phrased with a {audit.answer_type} answer",
        )
    if audit.answer_type == "boolean":
        raise _UnrepairableQuestion(
            "boolean_answer_from_open_question",
            f"{_question_id(row)}: boolean answer is paired with the open question {_row_text(row, 'question_th')!r}",
        )
    answer = _answer_object(row)
    if audit.answer_type == "direction":
        return _direction_correction(row, answer, audit)
    if audit.answer_type == "label":
        return _label_correction(row, answer, audit)
    if audit.answer_type == "ordered":
        return _ordered_correction(row, answer, audit)
    raise _UnrepairableQuestion(
        "unsupported_answer_type_expectation",
        f"{_question_id(row)}: answer type {audit.answer_type!r} has no deterministic question template",
    )


def _already_corrected(row: Mapping[str, Any]) -> bool:
    """Whether a row already carries the audit trail of a previous correction pass."""
    original = row.get("question_th_original")
    return (
        row.get("well_posed_original") is False
        and isinstance(original, str)
        and bool(original.strip())
        and row.get("question_correction_method") in CORRECTION_METHODS
        and bool(row.get("question_correction_reason"))
    )


def _consistent_row(row: dict[str, Any], audit: RowAudit) -> dict[str, Any]:
    """A consistent row with the audit trail set for an untouched question, or kept from its repair."""
    corrected = dict(row)
    if _already_corrected(row):
        corrected["question_contract"] = row.get("question_contract") or audit.contract
        corrected["question_semantics_consistent"] = True
        return corrected
    corrected["question_th_original"] = None
    corrected["question_correction_method"] = ""
    corrected["question_correction_reason"] = ""
    corrected["question_contract"] = audit.contract
    corrected["question_semantics_consistent"] = True
    corrected["well_posed_original"] = True
    return corrected


def _repaired_row(row: dict[str, Any], correction: Correction, audit: RowAudit) -> dict[str, Any]:
    """An inconsistent row with the repaired question and the full correction audit trail."""
    corrected = dict(row)
    corrected["question_th"] = correction.question_th
    corrected["question_th_original"] = correction.original_question_th
    corrected["question_correction_method"] = correction.method
    corrected["question_correction_reason"] = correction.reason
    corrected["question_contract"] = audit.contract
    corrected["question_semantics_consistent"] = True
    corrected["well_posed_original"] = False
    return corrected


def _quarantine_entry(row: Mapping[str, Any], blocked: _UnrepairableQuestion) -> Quarantine:
    """The quarantine record for one unrepairable row."""
    return Quarantine(
        question_id=_question_id(row),
        source=_row_text(row, "source"),
        reason=blocked.reason,
        detail=blocked.detail,
    )


def _zero_counts() -> dict[str, int]:
    """A fresh per-source or per-split row counter with every outcome present."""
    return {"rows_in": 0, "corrected": 0, "untouched": 0, "quarantined": 0}


def _has_yes_no_marker(question_th: str) -> bool:
    """Whether a question carries a Thai yes/no marker anywhere, even before a trailing aside."""
    return any(marker in question_th for marker in _YES_NO_MARKERS)


def _audit_verdict(answer_type: str, *, yes_no: bool, end_anchored: bool) -> tuple[bool, str]:
    """Whether the question phrasing matches the answer type, and the machine reason when it does not."""
    if answer_type == "boolean":
        return yes_no, "" if yes_no else "boolean_answer_from_open_question"
    if not yes_no:
        return True, ""
    prefix = "yes_no_phrasing" if end_anchored else "yes_no_marker"
    return False, f"{prefix}_with_{answer_type}_answer"


def audit_question(row: dict[str, Any]) -> RowAudit:
    """Audit one unified QA row's question against the answer shape its gold requires."""
    question_th = row.get("question_th")
    if not isinstance(question_th, str) or not question_th.strip():
        raise ValueError(f"{row.get('question_id')!r}: question_th must be a non-empty string")
    answer_type = row.get("answer_type")
    if not isinstance(answer_type, str) or not answer_type:
        raise ValueError(f"{row.get('question_id')!r}: answer_type must be a non-empty string")
    end_anchored = is_yes_no_question(question_th)
    yes_no = end_anchored or _has_yes_no_marker(question_th)
    asserted = asserted_direction(question_th)
    consistent, reason = _audit_verdict(answer_type, yes_no=yes_no, end_anchored=end_anchored)
    return RowAudit(
        is_yes_no=yes_no,
        asserted_direction=None if asserted is None else str(asserted.value),
        answer_type=answer_type,
        contract=_CONTRACT_BY_ANSWER_TYPE.get(answer_type, "other"),
        consistent=consistent,
        reason=reason,
    )


def repair_question(row: dict[str, Any]) -> Correction | None:
    """The replacement question for one inconsistent row, or None when the row is already consistent.

    Raises the private `_UnrepairableQuestion` (a `ValueError`) for a row whose recorded answer cannot
    carry the deterministic template; `correct_rows` turns that into a quarantine entry.
    """
    audit = audit_question(row)
    if audit.consistent:
        return None
    return _correction(row, audit)


def correct_rows(rows: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[Quarantine], dict[str, Any]]:
    """Audit and repair every row, returning the corrected rows, the quarantine and the summary."""
    corrected: list[dict[str, Any]] = []
    quarantine: list[Quarantine] = []
    rows_in = 0
    untouched = 0
    corrected_by_answer_type: Counter[str] = Counter()
    corrected_by_source: Counter[str] = Counter()
    quarantined_by_reason: Counter[str] = Counter()
    answer_types_seen: set[str] = set()
    sources_seen: set[str] = set()
    by_source: dict[str, dict[str, int]] = {}
    by_split: dict[str, dict[str, int]] = {}
    for row in rows:
        rows_in += 1
        question_id = _question_id(row)
        source = _row_text(row, "source")
        if source not in SOURCES:
            raise ValueError(f"question {question_id}: source {source!r} is not one of {SOURCES}")
        split = _row_text(row, "split")
        sources_seen.add(source)
        source_counts = by_source.setdefault(source, _zero_counts())
        split_counts = by_split.setdefault(split, _zero_counts())
        source_counts["rows_in"] += 1
        split_counts["rows_in"] += 1
        audit = audit_question(row)
        answer_types_seen.add(audit.answer_type)
        if audit.consistent:
            untouched_row = _consistent_row(row, audit)
            validate_corrected_row(untouched_row)
            corrected.append(untouched_row)
            untouched += 1
            source_counts["untouched"] += 1
            split_counts["untouched"] += 1
            continue
        try:
            correction = _correction(row, audit)
        except _UnrepairableQuestion as blocked:
            quarantine.append(_quarantine_entry(row, blocked))
            quarantined_by_reason[blocked.reason] += 1
            source_counts["quarantined"] += 1
            split_counts["quarantined"] += 1
            continue
        repaired = _repaired_row(row, correction, audit)
        validate_corrected_row(repaired)
        corrected.append(repaired)
        corrected_by_answer_type[audit.answer_type] += 1
        corrected_by_source[source] += 1
        source_counts["corrected"] += 1
        split_counts["corrected"] += 1
    corrected_counts: dict[str, Any] = {"total": sum(corrected_by_answer_type.values())}
    for answer_type in sorted(answer_types_seen):
        corrected_counts[answer_type] = corrected_by_answer_type[answer_type]
    for source in sorted(sources_seen):
        corrected_counts[source] = corrected_by_source[source]
    quarantined_counts: dict[str, Any] = {"total": len(quarantine)}
    for reason in sorted(quarantined_by_reason):
        quarantined_counts[reason] = quarantined_by_reason[reason]
    summary = {
        "rows_in": rows_in,
        "rows_out": len(corrected),
        "corrected": corrected_counts,
        "quarantined": quarantined_counts,
        "untouched": untouched,
        "by_source": {source: dict(sorted(counts.items())) for source, counts in sorted(by_source.items())},
        "by_split": {split: dict(sorted(counts.items())) for split, counts in sorted(by_split.items())},
    }
    return corrected, quarantine, summary


def corrected_table_schema(base_schema: pa.Schema) -> pa.Schema:
    """The QA table schema plus the six correction audit columns, in `CORRECTION_COLUMNS` order."""
    clashes = [column for column in CORRECTION_COLUMNS if column in set(base_schema.names)]
    if clashes:
        raise ValueError(f"base schema already carries correction column(s) {clashes}")
    fields = [
        pa.field("question_th_original", pa.string()),
        pa.field("question_correction_method", pa.string(), nullable=False),
        pa.field("question_correction_reason", pa.string(), nullable=False),
        pa.field("question_contract", pa.string(), nullable=False),
        pa.field("question_semantics_consistent", pa.bool_(), nullable=False),
        pa.field("well_posed_original", pa.bool_(), nullable=False),
    ]
    return pa.schema([*base_schema, *fields])


def _answer_label_texts(answer: Mapping[str, Any]) -> list[str]:
    """Every Thai surface a symbolic answer records, nested entities included."""
    labels: list[str] = []
    nodes: list[Any] = [answer]
    while nodes:
        node = nodes.pop()
        if isinstance(node, Mapping):
            for key, value in node.items():
                if key == "label_th" and isinstance(value, str) and value.strip():
                    labels.append(value)
                else:
                    nodes.append(value)
        elif isinstance(node, list):
            nodes.extend(node)
    return labels


def _question_without_answer_entities(row: Mapping[str, Any]) -> str:
    """The question with the answer's entity names removed, so a name carrying "ไหม" is not a marker."""
    question_th = row["question_th"]
    raw = row.get("answer_symbolic")
    if not isinstance(raw, str):
        return question_th
    try:
        answer = json.loads(raw)
    except json.JSONDecodeError:
        return question_th
    if not isinstance(answer, dict):
        return question_th
    text = question_th
    for label in _answer_label_texts(answer):
        text = text.replace(label, " ")
    return text


def validate_corrected_row(row: dict[str, Any]) -> None:
    """Raise `ValueError` unless one row carries the six correction columns in a valid state."""
    if not isinstance(row, Mapping):
        raise ValueError(f"a corrected QA row must be a mapping, got {type(row).__name__}")
    missing = [column for column in QA_COLUMNS if column not in row]
    missing += [column for column in CORRECTION_COLUMNS if column not in row]
    extra = [column for column in row if column not in _CORRECTED_COLUMNS]
    if missing or extra:
        raise ValueError(f"corrected QA row columns are wrong: missing {missing}, unexpected {extra}")
    question_id = row["question_id"]
    if not isinstance(question_id, str) or not question_id.strip():
        raise ValueError("corrected QA row: question_id must be a non-empty string")
    question_th = row["question_th"]
    if not isinstance(question_th, str) or not question_th.strip():
        raise ValueError(f"question {question_id}: question_th must be a non-empty string")
    original = row["question_th_original"]
    if original is not None and not isinstance(original, str):
        raise ValueError(f"question {question_id}: question_th_original must be a string or None")
    for column in ("question_correction_method", "question_correction_reason", "question_contract"):
        if not isinstance(row[column], str):
            raise ValueError(f"question {question_id}: {column} must be a string")
    for column in ("question_semantics_consistent", "well_posed_original"):
        if not isinstance(row[column], bool):
            raise ValueError(f"question {question_id}: {column} must be a boolean")
    if row["question_semantics_consistent"] is not True:
        raise ValueError(f"question {question_id}: a corrected row must be semantically consistent")
    answer_type = row["answer_type"]
    if not isinstance(answer_type, str) or not answer_type:
        raise ValueError(f"question {question_id}: answer_type must be a non-empty string")
    expected_contract = _CONTRACT_BY_ANSWER_TYPE.get(answer_type, "other")
    if row["question_contract"] != expected_contract:
        raise ValueError(
            f"question {question_id}: question_contract {row['question_contract']!r} is not the "
            f"{expected_contract!r} contract a {answer_type!r} answer requires"
        )
    phrasing = _question_without_answer_entities(row)
    if answer_type != "boolean":
        if is_yes_no_question(phrasing) or _has_yes_no_marker(phrasing):
            raise ValueError(f"question {question_id}: a {answer_type} question is still phrased as yes/no")
    elif not (is_yes_no_question(phrasing) or _has_yes_no_marker(phrasing)):
        raise ValueError(f"question {question_id}: a boolean answer needs a yes/no question")
    if row["well_posed_original"]:
        if original is not None:
            raise ValueError(f"question {question_id}: an untouched row must not carry question_th_original")
        if row["question_correction_method"] or row["question_correction_reason"]:
            raise ValueError(f"question {question_id}: an untouched row must not carry a correction method or reason")
        return
    if not isinstance(original, str) or not original.strip():
        raise ValueError(f"question {question_id}: a corrected row must preserve question_th_original")
    if row["question_correction_method"] not in CORRECTION_METHODS:
        raise ValueError(f"question {question_id}: unknown correction method {row['question_correction_method']!r}")
    if not row["question_correction_reason"]:
        raise ValueError(f"question {question_id}: a corrected row must record its correction reason")


def write_correction_manifest(
    summary: Mapping[str, Any],
    quarantine: Iterable[Quarantine],
    output: Path,
    *,
    dataset_version: str,
    source_revisions: dict,
) -> None:
    """Write the deterministic JSON manifest of one correction pass over the published QA tables."""
    if not isinstance(dataset_version, str) or not dataset_version.strip():
        raise ValueError("manifest: dataset_version must be a non-empty string")
    if not isinstance(source_revisions, Mapping):
        raise ValueError("manifest: source_revisions must be a mapping of source names to pinned revisions")
    records = sorted(quarantine, key=lambda item: (item.question_id, item.reason, item.detail))
    payload = {
        "manifest_version": 1,
        "schema_version": SCHEMA_VERSION,
        "dataset_version": dataset_version,
        "source_revisions": dict(source_revisions),
        "correction_columns": list(CORRECTION_COLUMNS),
        "summary": dict(summary),
        "quarantined": [asdict(item) for item in records],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    output.write_text(text, encoding="utf-8")
