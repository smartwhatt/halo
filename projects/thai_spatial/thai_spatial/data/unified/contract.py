"""Canonical schema of the unified Thai spatial-reasoning dataset.

The unified dataset joins two completed image/QA workstreams — the frozen real-image
partition and the rendered 3D-scene partition — into one lossless, source-tagged
contract. Images are stored once, QA rows carry a stable namespaced id and a typed
symbolic answer, and every source-specific field is preserved verbatim in the
``source_metadata_json`` column rather than normalized away.

What the contract keeps apart, because merging the two pipelines otherwise conflates
them: the reference frame of a relation (viewer image plane vs. camera-space depth
vs. object-centric), apparent image size vs. physical size, 2D ordering vs. 3D depth
ordering, ordered lists vs. unordered answer sets, structural vs. empirical
difficulty, and deterministic-geometry ground truth vs. heuristic VLM-derived
annotation. Frames, answer shapes and ground-truth methods are therefore explicit
columns, not conventions.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import pyarrow as pa

#: Contract version written into every published manifest.
UNIFIED_SCHEMA_VERSION = "unified/1.0.0"

#: The two source partitions.
SOURCE_REAL = "real"
SOURCE_RENDERED = "rendered"
SOURCES = (SOURCE_REAL, SOURCE_RENDERED)

#: Canonical split names; ``source_split`` keeps the source's own spelling.
SPLITS = ("train", "val", "test")

#: Answer shapes. ``ordered`` is a sequence comparison; ``set`` compares unordered items.
ANSWER_TYPES = ("boolean", "count", "direction", "label", "ordered", "set")

#: Reference frames, kept apart because "left" differs between them.
REFERENCE_FRAMES = ("image_plane", "scene_depth", "object", "mixed", "none")

#: Spatial capabilities a question can exercise.
TASK_TYPES = (
    "relative_position",
    "depth_order",
    "ordering",
    "containment",
    "spatial_counting",
    "comparison",
    "multi_hop",
    "logical_composition",
    "perspective",
    "existence",
)

#: Structural difficulty bands (complexity of the question, never empirical success).
STRUCTURAL_BANDS = ("elementary", "intermediate", "compositional")

#: How the gold answer was constructed.
GROUND_TRUTH_METHODS = ("deterministic_scene_geometry", "automated_vlm_verification_tier_b")

#: Reliability tag; ``exact`` means geometry-derived, not human-verified.
CONFIDENCE_TIERS = ("exact", "high", "medium", "low")

#: Domains, matching the project-wide ``Domain`` enum so records can be recovered.
DOMAINS = ("thai_real", "general_real", "rendered")

_SPLIT_RE = re.compile(r"^[a-z0-9_]+$")

IMAGE_COLUMNS: tuple[str, ...] = (
    "image_id",
    "source",
    "source_image_id",
    "domain",
    "scene_group_id",
    "split",
    "source_split",
    "sha256",
    "width",
    "height",
    "image_format",
    "dhash",
    "license_id",
    "license_name",
    "license_url",
    "license_decision",
    "attribution_text",
    "author",
    "credit",
    "source_page_url",
    "image",
    "provenance_json",
    "source_metadata_json",
)

QA_COLUMNS: tuple[str, ...] = (
    "question_id",
    "image_id",
    "source",
    "domain",
    "scene_group_id",
    "split",
    "source_split",
    "task_type",
    "answer_type",
    "reference_frame",
    "question_th",
    "answer_th",
    "instruction_th",
    "answer_symbolic",
    "answer_entities_json",
    "reasoning_trace_th",
    "reasoning_program",
    "reasoning_program_text",
    "reasoning_operations_json",
    "spatial_skills_json",
    "structural_difficulty",
    "structural_constraints",
    "structural_score",
    "empirical_difficulty",
    "ground_truth_method",
    "confidence_tier",
    "quality_tags_json",
    "provenance_json",
    "source_metadata_json",
)

SCENE_COLUMNS: tuple[str, ...] = (
    "scene_id",
    "image_id",
    "source",
    "scene_group_id",
    "camera_json",
    "environment_json",
    "objects_json",
    "geometry_calibrated",
    "scene_json",
    "provenance_json",
)

EXCLUSION_COLUMNS: tuple[str, ...] = (
    "source",
    "source_record_id",
    "record_kind",
    "reason",
    "detail_json",
    "provenance_json",
)

#: The encoded image value is a Hugging Face ``Image`` struct: raw bytes plus an optional path.
IMAGE_VALUE_TYPE = pa.struct([("bytes", pa.binary()), ("path", pa.string())])


def image_table_schema() -> pa.Schema:
    """The Arrow schema of the unified image table."""
    return pa.schema(
        [
            pa.field("image_id", pa.string(), nullable=False),
            pa.field("source", pa.string(), nullable=False),
            pa.field("source_image_id", pa.string(), nullable=False),
            pa.field("domain", pa.string(), nullable=False),
            pa.field("scene_group_id", pa.string(), nullable=False),
            pa.field("split", pa.string()),
            pa.field("source_split", pa.string()),
            pa.field("sha256", pa.string(), nullable=False),
            pa.field("width", pa.int32(), nullable=False),
            pa.field("height", pa.int32(), nullable=False),
            pa.field("image_format", pa.string(), nullable=False),
            pa.field("dhash", pa.string()),
            pa.field("license_id", pa.string()),
            pa.field("license_name", pa.string()),
            pa.field("license_url", pa.string()),
            pa.field("license_decision", pa.string()),
            pa.field("attribution_text", pa.string()),
            pa.field("author", pa.string()),
            pa.field("credit", pa.string()),
            pa.field("source_page_url", pa.string()),
            pa.field("image", IMAGE_VALUE_TYPE, nullable=False),
            pa.field("provenance_json", pa.string(), nullable=False),
            pa.field("source_metadata_json", pa.string(), nullable=False),
        ]
    )


def qa_table_schema() -> pa.Schema:
    """The Arrow schema of the unified QA table."""
    return pa.schema(
        [
            pa.field("question_id", pa.string(), nullable=False),
            pa.field("image_id", pa.string(), nullable=False),
            pa.field("source", pa.string(), nullable=False),
            pa.field("domain", pa.string(), nullable=False),
            pa.field("scene_group_id", pa.string(), nullable=False),
            pa.field("split", pa.string(), nullable=False),
            pa.field("source_split", pa.string()),
            pa.field("task_type", pa.string(), nullable=False),
            pa.field("answer_type", pa.string(), nullable=False),
            pa.field("reference_frame", pa.string(), nullable=False),
            pa.field("question_th", pa.string(), nullable=False),
            pa.field("answer_th", pa.string(), nullable=False),
            pa.field("instruction_th", pa.string()),
            pa.field("answer_symbolic", pa.string(), nullable=False),
            pa.field("answer_entities_json", pa.string()),
            pa.field("reasoning_trace_th", pa.string()),
            pa.field("reasoning_program", pa.string()),
            pa.field("reasoning_program_text", pa.string()),
            pa.field("reasoning_operations_json", pa.string(), nullable=False),
            pa.field("spatial_skills_json", pa.string(), nullable=False),
            pa.field("structural_difficulty", pa.string(), nullable=False),
            pa.field("structural_constraints", pa.int32()),
            pa.field("structural_score", pa.float64()),
            pa.field("empirical_difficulty", pa.float64()),
            pa.field("ground_truth_method", pa.string(), nullable=False),
            pa.field("confidence_tier", pa.string(), nullable=False),
            pa.field("quality_tags_json", pa.string(), nullable=False),
            pa.field("provenance_json", pa.string(), nullable=False),
            pa.field("source_metadata_json", pa.string(), nullable=False),
        ]
    )


def scene_table_schema() -> pa.Schema:
    """The Arrow schema of the unified scene table (rendered scenes only)."""
    return pa.schema(
        [
            pa.field("scene_id", pa.string(), nullable=False),
            pa.field("image_id", pa.string(), nullable=False),
            pa.field("source", pa.string(), nullable=False),
            pa.field("scene_group_id", pa.string(), nullable=False),
            pa.field("camera_json", pa.string(), nullable=False),
            pa.field("environment_json", pa.string(), nullable=False),
            pa.field("objects_json", pa.string(), nullable=False),
            pa.field("geometry_calibrated", pa.bool_(), nullable=False),
            pa.field("scene_json", pa.string(), nullable=False),
            pa.field("provenance_json", pa.string(), nullable=False),
        ]
    )


def exclusion_table_schema() -> pa.Schema:
    """The Arrow schema of the quarantine/exclusion report table."""
    return pa.schema(
        [
            pa.field("source", pa.string(), nullable=False),
            pa.field("source_record_id", pa.string(), nullable=False),
            pa.field("record_kind", pa.string(), nullable=False),
            pa.field("reason", pa.string(), nullable=False),
            pa.field("detail_json", pa.string(), nullable=False),
            pa.field("provenance_json", pa.string(), nullable=False),
        ]
    )


class ContractError(ValueError):
    """A record does not satisfy the unified contract."""


def stable_id(prefix: str, *parts: str) -> str:
    """A stable content-addressed identifier: ``<prefix>_<sha256[:16]>`` of the joined parts."""
    digest = hashlib.sha256("::".join(parts).encode("utf-8")).hexdigest()
    return f"{prefix}_{digest[:16]}"


def namespaced_image_id(source: str, source_image_id: str) -> str:
    """The unified image id: the source namespace plus the source's own stable id."""
    _require_source(source)
    if not source_image_id:
        raise ContractError("source_image_id is empty")
    return f"{source}:{source_image_id}"


def namespaced_question_id(source: str, source_question_id: str) -> str:
    """The unified question id: the source namespace plus the source's own stable id."""
    _require_source(source)
    if not source_question_id:
        raise ContractError("source_question_id is empty")
    return f"{source}:{source_question_id}"


def namespaced_scene_group_id(source: str, source_group_id: str) -> str:
    """The unified scene-group id; the namespace keeps real and rendered groups distinct."""
    _require_source(source)
    return f"{source}:{source_group_id}"


def entity(symbolic: str, label_th: str) -> dict[str, Any]:
    """One named object participating in an answer, by language-independent id and Thai surface."""
    if not symbolic or not label_th:
        raise ContractError("an answer entity needs both a symbolic id and a Thai label")
    return {"symbolic": symbolic, "label_th": label_th}


def direction_answer(
    value: str,
    *,
    frame: str,
    axis: str | None = None,
    subject: dict[str, Any] | None = None,
    reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A relative-position answer; ``frame`` says whose left/right/front the value means."""
    _require_frame(frame, {"image_plane", "scene_depth", "object"})
    if value not in ("left", "right", "above", "below", "front", "behind", "inside", "outside"):
        raise ContractError(f"unknown direction {value!r}")
    answer: dict[str, Any] = {"kind": "direction", "value": value, "frame": frame}
    if axis is not None:
        answer["axis"] = axis
    if subject is not None:
        answer["subject"] = subject
    if reference is not None:
        answer["reference"] = reference
    return answer


def ordered_answer(
    items: list[dict[str, Any]],
    *,
    frame: str,
    axis: str,
    direction: str | None = None,
) -> dict[str, Any]:
    """A sequence answer: item order is the answer, so ``ordered`` never compares as a set."""
    _require_frame(frame, {"image_plane", "scene_depth", "object"})
    if len(items) < 2:
        raise ContractError("an ordered answer needs at least two items")
    answer: dict[str, Any] = {"kind": "ordered", "frame": frame, "axis": axis, "items": list(items)}
    if direction is not None:
        answer["direction"] = direction
    return answer


def set_answer(items: list[dict[str, Any]], *, frame: str = "mixed") -> dict[str, Any]:
    """An unordered answer: the parts are independent and order carries no meaning."""
    _require_frame(frame, set(REFERENCE_FRAMES))
    if len(items) < 2:
        raise ContractError("a set answer needs at least two items")
    return {"kind": "set", "frame": frame, "items": list(items)}


def label_answer(value: str, label_th: str) -> dict[str, Any]:
    """A single-object answer (for example the middle object of a row)."""
    if not value or not label_th:
        raise ContractError("a label answer needs a symbolic value and a Thai label")
    return {"kind": "label", "value": value, "label_th": label_th}


def boolean_answer(value: bool) -> dict[str, Any]:
    """A yes/no answer."""
    return {"kind": "boolean", "value": bool(value)}


def count_answer(value: int) -> dict[str, Any]:
    """An integer count answer."""
    if value < 0:
        raise ContractError("a count answer is non-negative")
    return {"kind": "count", "value": int(value)}


def answer_json(answer: dict[str, Any]) -> str:
    """Serialize a canonical symbolic answer for storage."""
    return json.dumps(answer, ensure_ascii=False, sort_keys=True)


def entities_json(entities: dict[str, Any] | None) -> str | None:
    """Serialize the answer's entity list (question-local subject/reference resolution)."""
    if not entities:
        return None
    return json.dumps(entities, ensure_ascii=False, sort_keys=True)


def validate_symbolic_answer(answer_type: str, answer: dict[str, Any]) -> None:
    """Raise `ContractError` unless ``answer`` is the canonical shape its ``answer_type`` defines."""
    if answer_type not in ANSWER_TYPES:
        raise ContractError(f"unknown answer type {answer_type!r}")
    if not isinstance(answer, dict) or not answer.get("kind"):
        raise ContractError("a symbolic answer must be a mapping with a kind")
    if answer_type == "boolean":
        if answer.get("kind") != "boolean" or not isinstance(answer.get("value"), bool):
            raise ContractError("a boolean answer is {kind: boolean, value: bool}")
    elif answer_type == "count":
        if answer.get("kind") != "count" or not isinstance(answer.get("value"), int):
            raise ContractError("a count answer is {kind: count, value: int}")
    elif answer_type == "direction":
        if answer.get("kind") != "direction":
            raise ContractError("a direction answer is {kind: direction, value: <direction>, frame: <frame>}")
        _require_frame(answer.get("frame"), {"image_plane", "scene_depth", "object"})
        if answer.get("value") not in ("left", "right", "above", "below", "front", "behind", "inside", "outside"):
            raise ContractError(f"unknown direction value {answer.get('value')!r}")
        for key in ("subject", "reference"):
            if key in answer:
                _validate_entity(answer[key])
    elif answer_type == "label":
        if answer.get("kind") != "label" or not answer.get("value") or not answer.get("label_th"):
            raise ContractError("a label answer is {kind: label, value: <symbolic>, label_th: <Thai>}")
    elif answer_type == "ordered":
        if answer.get("kind") != "ordered":
            raise ContractError("an ordered answer is {kind: ordered, frame, axis, items: [...]}")
        _require_frame(answer.get("frame"), {"image_plane", "scene_depth", "object"})
        items = answer.get("items")
        if not isinstance(items, list) or len(items) < 2:
            raise ContractError("an ordered answer needs at least two items")
        seen: set[str] = set()
        for item in items:
            _validate_entity(item)
            if item["symbolic"] in seen:
                raise ContractError("an ordered answer must not repeat an item")
            seen.add(item["symbolic"])
    elif answer_type == "set":
        if answer.get("kind") != "set":
            raise ContractError("a set answer is {kind: set, frame, items: [...]}")
        _require_frame(answer.get("frame"), set(REFERENCE_FRAMES))
        items = answer.get("items")
        if not isinstance(items, list) or len(items) < 2:
            raise ContractError("a set answer needs at least two items")
        seen_set: set[str] = set()
        for item in items:
            _validate_entity(item)
            if item["symbolic"] in seen_set:
                raise ContractError("a set answer must not repeat an item")
            seen_set.add(item["symbolic"])


def validate_image_row(row: dict[str, Any]) -> None:
    """Raise `ContractError` unless one unified image row is complete and well-formed."""
    _require_columns(row, IMAGE_COLUMNS, "image")
    _require_source(row["source"])
    if not str(row["image_id"]).startswith(f"{row['source']}:"):
        raise ContractError(f"image_id {row['image_id']!r} lacks the {row['source']} namespace")
    if row["domain"] not in DOMAINS:
        raise ContractError(f"unknown domain {row['domain']!r}")
    if row["split"] is not None and row["split"] not in SPLITS:
        raise ContractError(f"unknown split {row['split']!r}")
    if not re.fullmatch(r"[0-9a-f]{64}", str(row["sha256"])):
        raise ContractError(f"image {row['image_id']}: sha256 is not 64 lowercase hex characters")
    if not row["image"] or not row["image"].get("bytes"):
        raise ContractError(f"image {row['image_id']}: the encoded image value is empty")
    if row["width"] <= 0 or row["height"] <= 0:
        raise ContractError(f"image {row['image_id']}: non-positive dimensions")
    _require_json(row["provenance_json"], "provenance_json")
    _require_json(row["source_metadata_json"], "source_metadata_json")


def validate_qa_row(row: dict[str, Any]) -> None:
    """Raise `ContractError` unless one unified QA row is complete and well-formed."""
    _require_columns(row, QA_COLUMNS, "qa")
    _require_source(row["source"])
    if not str(row["question_id"]).startswith(f"{row['source']}:"):
        raise ContractError(f"question_id {row['question_id']!r} lacks the {row['source']} namespace")
    if not str(row["image_id"]).startswith(f"{row['source']}:"):
        raise ContractError(f"question {row['question_id']}: image_id {row['image_id']!r} has the wrong namespace")
    if row["split"] not in SPLITS:
        raise ContractError(f"question {row['question_id']}: unknown split {row['split']!r}")
    if row["task_type"] not in TASK_TYPES:
        raise ContractError(f"question {row['question_id']}: unknown task_type {row['task_type']!r}")
    if row["reference_frame"] not in REFERENCE_FRAMES:
        raise ContractError(f"question {row['question_id']}: unknown reference_frame {row['reference_frame']!r}")
    if row["structural_difficulty"] not in STRUCTURAL_BANDS:
        raise ContractError(f"question {row['question_id']}: unknown structural band {row['structural_difficulty']!r}")
    if row["ground_truth_method"] not in GROUND_TRUTH_METHODS:
        raise ContractError(f"question {row['question_id']}: unknown ground_truth_method")
    if row["confidence_tier"] not in CONFIDENCE_TIERS:
        raise ContractError(f"question {row['question_id']}: unknown confidence_tier")
    for column in ("question_th", "answer_th"):
        if not isinstance(row[column], str) or not row[column].strip():
            raise ContractError(f"question {row['question_id']}: {column} is empty")
    answer = _require_json(row["answer_symbolic"], "answer_symbolic")
    validate_symbolic_answer(row["answer_type"], answer)
    operations = _require_json(row["reasoning_operations_json"], "reasoning_operations_json")
    if not isinstance(operations, list) or not operations:
        raise ContractError(f"question {row['question_id']}: reasoning_operations_json must be a non-empty list")
    skills = _require_json(row["spatial_skills_json"], "spatial_skills_json")
    if not isinstance(skills, list) or not skills:
        raise ContractError(f"question {row['question_id']}: spatial_skills_json must be a non-empty list")
    tags = _require_json(row["quality_tags_json"], "quality_tags_json")
    if not isinstance(tags, list):
        raise ContractError(f"question {row['question_id']}: quality_tags_json must be a list")
    _require_json(row["provenance_json"], "provenance_json")
    _require_json(row["source_metadata_json"], "source_metadata_json")
    if row["answer_entities_json"] is not None:
        _require_json(row["answer_entities_json"], "answer_entities_json")
    if row["empirical_difficulty"] is not None and not 0.0 <= float(row["empirical_difficulty"]) <= 1.0:
        raise ContractError(f"question {row['question_id']}: empirical_difficulty is outside [0, 1]")


def validate_scene_row(row: dict[str, Any]) -> None:
    """Raise `ContractError` unless one unified scene row is complete and well-formed."""
    _require_columns(row, SCENE_COLUMNS, "scene")
    if row["source"] != SOURCE_RENDERED:
        raise ContractError("only rendered scenes enter the unified scene table")
    if not str(row["image_id"]).startswith(f"{SOURCE_RENDERED}:"):
        raise ContractError("scene image_id lacks the rendered namespace")
    for column in ("camera_json", "environment_json", "objects_json", "scene_json", "provenance_json"):
        _require_json(row[column], column)


def split_check_message(groups_by_split: dict[str, set[str]]) -> list[str]:
    """Return one message per scene group that appears in more than one split."""
    seen: dict[str, str] = {}
    problems: list[str] = []
    for split, groups in groups_by_split.items():
        for group in sorted(groups):
            other = seen.setdefault(group, split)
            if other != split:
                problems.append(f"scene group {group} appears in {other} and {split}")
    return problems


def _require_source(source: Any) -> None:
    if source not in SOURCES:
        raise ContractError(f"unknown source {source!r}; expected one of {SOURCES}")


def _require_frame(frame: Any, allowed: set[str]) -> None:
    if frame not in allowed:
        raise ContractError(f"unknown reference frame {frame!r}; expected one of {sorted(allowed)}")


def _validate_entity(item: Any) -> None:
    if not isinstance(item, dict) or not item.get("symbolic") or not item.get("label_th"):
        raise ContractError("an answer item is {symbolic: <id>, label_th: <Thai surface>}")


def _require_columns(row: dict[str, Any], columns: tuple[str, ...], kind: str) -> None:
    missing = [column for column in columns if column not in row]
    extra = [column for column in row if column not in columns]
    if missing or extra:
        raise ContractError(f"{kind} row columns are wrong: missing {missing}, unexpected {extra}")


def _require_json(value: Any, column: str) -> Any:
    if not isinstance(value, str):
        raise ContractError(f"{column} must be a JSON string")
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ContractError(f"{column} is not valid JSON: {exc}") from exc
