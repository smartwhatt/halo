"""Source adapter for the frozen real-image partition of the unified dataset.

Maps each image and QA row of the private ``SmartWhatt/thai-spatial-real-frozen`` snapshot
into the canonical contract, keeping the source metadata lossless; re-executes every
functional program against the grounding boxes as a consistency check; and exposes the
source audit records separately so the build publishes them as quarantined rows. The frozen
partition carries no Thai reasoning trace, so none is invented.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image, ImageOps, UnidentifiedImageError

from . import contract

#: The pinned source dataset and revision this adapter maps.
SOURCE_REPO = "SmartWhatt/thai-spatial-real-frozen"
SOURCE_REVISION = "0262f5c14eed9ffda4d4656513187aa7a73d41f9"

#: Symbolic answer type each functional program kind produces, and its canonical mapping.
_PROGRAM_KIND_BY_SYMBOLIC_TYPE = {
    "direction": "relation",
    "label": "between",
    "boolean": "size",
    "ordered": "ordering",
}
_SYMBOLIC_TYPE_BY_PROGRAM_KIND = {kind: symbolic for symbolic, kind in _PROGRAM_KIND_BY_SYMBOLIC_TYPE.items()}
_ANSWER_TYPE_BY_SYMBOLIC_TYPE = {
    "direction": "direction",
    "label": "label",
    "boolean": "boolean",
    "ordered": "ordered",
}
_TASK_TYPE_BY_PROGRAM_KIND = {
    "relation": "relative_position",
    "between": "logical_composition",
    "size": "comparison",
    "ordering": "ordering",
}

#: Spatial skills a re-executed program exercises, keyed by (program kind, axis).
_SPATIAL_SKILLS = {
    ("relation", "x"): ["direction_left_right"],
    ("relation", "y"): ["direction_above_below"],
    ("between", "x"): ["between_horizontal"],
    ("between", "y"): ["between_vertical"],
    ("size", None): ["apparent_size_comparison"],
    ("ordering", "x"): ["ordering_horizontal"],
    ("ordering", "y"): ["ordering_vertical"],
}

#: Direction words the frozen relation programs can derive and compare.
_DIRECTIONS = ("left", "right", "above", "below")

#: Subset-membership booleans repeated into ``quality_tags_json`` when they are set.
_SUBSET_FLAGS = ("heuristic_high_confidence", "tier_b_ablation", "elementary_balanced", "compositional")

#: The agreement buckets and the quarantine codes they publish.
_AGREED = "agreed"
_DISAGREEMENT = "disagreement"
_NOT_EXECUTABLE = "not_executable"
_SYMBOLIC_INVALID = "symbolic_invalid"
_PROBLEM_CODE = {
    _DISAGREEMENT: "program_disagreement",
    _NOT_EXECUTABLE: "program_not_executable",
    _SYMBOLIC_INVALID: "symbolic_invalid",
}

#: Count keys of :func:`summarize_program_agreement`; every row lands in exactly one bucket.
_AGREEMENT_COUNT_KEYS = ("total", "executed", _AGREED, _DISAGREEMENT, _NOT_EXECUTABLE, _SYMBOLIC_INVALID)

#: Source columns the adapter reads; a source missing any of them cannot be mapped.
_IMAGE_SOURCE_COLUMNS = (
    "image_id",
    "sha256",
    "width",
    "height",
    "source",
    "domain",
    "source_key",
    "source_url",
    "file_url",
    "license_id",
    "license_name",
    "license_url",
    "license_decision",
    "attribution_text",
    "author",
    "credit",
    "source_page_url",
    "geo_json",
    "provenance_json",
    "thai_label",
    "thai_evidence_json",
    "near_duplicate_group",
    "categories_json",
    "image",
)
_QA_SOURCE_COLUMNS = (
    "qa_id",
    "image_id",
    "split",
    "question_th",
    "answer_th",
    "symbolic_type",
    "symbolic_value_json",
    "symbolic_label_th",
    "symbolic_legacy",
    "symbolic_surfaces_json",
    "program_json",
    "program_text",
    "objects_json",
    "verification_json",
    "structural_difficulty_json",
    "reasoning_operations_json",
    "grounding_confidence_mean",
    "grounding_confidence_min",
    "heuristic_confidence",
    "heuristic_confidence_tier",
    "contract_status",
    *_SUBSET_FLAGS,
)
_AUDIT_SOURCE_COLUMNS = ("qa_id", "contract_status", "contract_reason")


class _SourceError(ValueError):
    """A source record cannot be mapped into the unified contract."""


class _ProgramError(_SourceError):
    """A functional program cannot be re-executed against its grounded objects."""


class _SymbolicError(_SourceError):
    """A stored symbolic answer is not the shape its answer type promises."""


@dataclass(frozen=True)
class RealProblem:
    """One integrity or consistency problem found in a source record."""

    code: str
    detail: str


@dataclass(frozen=True)
class RealImage:
    """One raw image-table row and the integrity problems found while streaming it."""

    row: dict[str, Any]
    problems: list[RealProblem]


@dataclass(frozen=True)
class _Derivation:
    """One program re-execution: the parsed program, its grounded objects and the answer."""

    program: dict[str, Any]
    objects: dict[str, dict[str, Any]]
    kind: str
    answer: Any


def _owner(row: dict[str, Any]) -> str:
    """The record identifier that makes an error message actionable."""
    return str(row.get("image_id") or row.get("qa_id") or "<unknown record>")


def _require_text(row: dict[str, Any], field: str) -> str:
    """Read a required non-empty string column."""
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise _SourceError(f"{_owner(row)}: {field} is missing or empty")
    return value


def _optional_text(row: dict[str, Any], field: str) -> str | None:
    """Read an optional string column, treating an empty value as absent."""
    value = row.get(field)
    if value is None:
        return None
    if not isinstance(value, str):
        raise _SourceError(f"{_owner(row)}: {field} is {type(value).__name__}, expected a string or null")
    return value or None


def _number(row: dict[str, Any], field: str) -> float:
    """Read a required finite number column as a float."""
    value = row.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise _SourceError(f"{_owner(row)}: {field} is {value!r}, expected a finite number")
    return float(value)


def _boolean(row: dict[str, Any], field: str) -> bool:
    """Read a required boolean column."""
    value = row.get(field)
    if not isinstance(value, bool):
        raise _SourceError(f"{_owner(row)}: {field} is {value!r}, expected a boolean")
    return value


def _parse_json_field(row: dict[str, Any], field: str, *, required: bool) -> Any:
    """Decode one JSON-string source column; ``_SourceError`` when it is malformed."""
    value = row.get(field)
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise _SourceError(f"{_owner(row)}: {field} is empty")
        return None
    if not isinstance(value, str):
        raise _SourceError(f"{_owner(row)}: {field} is {type(value).__name__}, expected a JSON string")
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise _SourceError(f"{_owner(row)}: {field} is not valid JSON: {exc}") from exc


def _mapping(value: Any, *, owner: str, field: str) -> dict[str, Any]:
    """Require a decoded JSON value to be an object."""
    if not isinstance(value, dict):
        raise _SourceError(f"{owner}: {field} is not a JSON object")
    return value


def _encode_json(value: Any) -> str:
    """Serialize a canonical JSON cell: sorted keys and no ASCII escaping."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _require_columns(names: list[str], required: tuple[str, ...], path: Path) -> None:
    """Raise when a pinned source table no longer carries the columns the adapter reads."""
    missing = [column for column in required if column not in names]
    if missing:
        raise ValueError(f"{path}: source table is missing column(s) {missing}")


def _image_payload(image: dict[str, Any]) -> bytes:
    """The raw encoded image bytes of one source image row."""
    value = image.get("image")
    payload = value.get("bytes") if isinstance(value, dict) else None
    if not isinstance(payload, bytes) or not payload:
        raise _SourceError(f"{_owner(image)}: encoded image bytes are missing")
    return payload


def _probe_image(payload: bytes, *, owner: str) -> tuple[int, int]:
    """Read an encoded image's stored dimensions without decoding every pixel."""
    try:
        with Image.open(io.BytesIO(payload)) as image:
            size = image.size
            image.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise _SourceError(f"{owner}: encoded image does not decode: {exc}") from exc
    return size


def _decode_image(payload: bytes, *, owner: str) -> tuple[int, int, str]:
    """Fully decode encoded image bytes; return (width, height, lowercase format)."""
    try:
        image = Image.open(io.BytesIO(payload))
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise _SourceError(f"{owner}: encoded image does not open: {exc}") from exc
    with image:
        try:
            image.load()
        except (OSError, SyntaxError, ValueError) as exc:
            raise _SourceError(f"{owner}: encoded image pixels do not decode: {exc}") from exc
        return image.width, image.height, (image.format or "").lower()


def _image_problems(row: dict[str, Any]) -> list[RealProblem]:
    """Check one streamed image row's payload hash and stored dimensions."""
    image_id = str(row.get("image_id") or "<unknown image>")
    try:
        payload = _image_payload(row)
    except _SourceError as exc:
        return [RealProblem("image_missing", str(exc))]
    problems: list[RealProblem] = []
    digest = hashlib.sha256(payload).hexdigest()
    recorded = str(row.get("sha256") or "").strip().lower()
    # The recorded digest may be a truncated prefix; when it is, the decoded bytes must
    # extend it, and the source image id must embed the same decoded prefix.
    matches = digest.startswith(recorded) if 0 < len(recorded) < 64 else recorded == digest
    if not recorded:
        problems.append(
            RealProblem("sha256_mismatch", f"{image_id}: no recorded sha256; decoded bytes hash to {digest}")
        )
    elif not matches:
        problems.append(RealProblem("sha256_mismatch", f"{image_id}: recorded {recorded} != decoded {digest}"))
    elif image_id.startswith("img_") and image_id[4:] != digest[:16]:
        problems.append(
            RealProblem("sha256_mismatch", f"{image_id}: image id does not embed decoded sha256 prefix {digest[:16]}")
        )
    try:
        width, height = _probe_image(payload, owner=image_id)
    except _SourceError as exc:
        problems.append(RealProblem("decode_error", str(exc)))
    else:
        recorded_size = (row.get("width"), row.get("height"))
        if (width, height) != recorded_size:
            problems.append(
                RealProblem(
                    "dimensions_mismatch",
                    f"{image_id}: decoded {width}x{height} != recorded {recorded_size[0]}x{recorded_size[1]}",
                )
            )
    return problems


def _resolve_domain(image: dict[str, Any]) -> str:
    """The canonical real-image domain.

    The source domain is kept when it is a real domain (the frozen partition always carries
    one); otherwise a row whose ``thai_label`` is ``"thai"`` counts as Thai real imagery and
    every other row counts as general real imagery. A rendered domain never reaches here.
    """
    domain = image.get("domain")
    if domain in contract.DOMAINS and domain != "rendered":
        return domain
    return "thai_real" if image.get("thai_label") == "thai" else "general_real"


def _resolve_split(split: str | None, source_split: str | None) -> str | None:
    """Require the canonical split value both image split columns must share."""
    for name, value in (("split", split), ("source_split", source_split)):
        if value is not None and value not in contract.SPLITS:
            raise _SourceError(f"real image {name} {value!r} is not one of {contract.SPLITS}")
    if split != source_split:
        raise _SourceError(
            f"real image split {split!r} and source_split {source_split!r} must be the same canonical value"
        )
    return split


def _resolve_scene_group(image: dict[str, Any], source_image_id: str) -> str:
    """The source scene group: the near-duplicate group, else the image's own id."""
    group = image.get("near_duplicate_group")
    if isinstance(group, str) and group:
        return group
    return source_image_id


def _qa_split(qa: dict[str, Any]) -> str:
    """The canonical split a QA row carries; the source spelling is already canonical."""
    split = qa.get("split")
    if split not in contract.SPLITS:
        raise _SourceError(f"{_owner(qa)}: split {split!r} is not one of {contract.SPLITS}")
    return split


def _center(bbox: list[float]) -> tuple[float, float]:
    """The bbox center in normalized image coordinates (origin top-left, y down)."""
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _area(bbox: list[float]) -> float:
    """The bbox area in normalized image-plane units: apparent, not physical, size."""
    return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])


def _bbox(objects: dict[str, dict[str, Any]], object_id: str, *, role: str) -> list[float]:
    """The validated normalized bbox of one grounded object."""
    value = objects.get(object_id)
    if value is None:
        raise _ProgramError(f"{role} {object_id!r} is not in objects_json")
    bbox = value.get("bbox")
    malformed = (
        not isinstance(bbox, (list, tuple))
        or len(bbox) != 4
        or any(
            isinstance(coordinate, bool) or not isinstance(coordinate, (int, float)) or not math.isfinite(coordinate)
            for coordinate in bbox
        )
        or bbox[0] >= bbox[2]
        or bbox[1] >= bbox[3]
    )
    if malformed:
        raise _ProgramError(f"object {object_id!r} has a malformed bbox {bbox!r}")
    return [float(coordinate) for coordinate in bbox]


def _parse_program(qa: dict[str, Any]) -> dict[str, Any]:
    """Parse ``program_json`` into an object; ``_ProgramError`` when it is not one."""
    try:
        program = _parse_json_field(qa, "program_json", required=True)
    except _SourceError as exc:
        raise _ProgramError(str(exc)) from exc
    if not isinstance(program, dict):
        raise _ProgramError(f"{_owner(qa)}: program_json is not a JSON object")
    return program


def _object_list(qa: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse and shape-check ``objects_json``; ``_ProgramError`` when it is malformed."""
    try:
        objects = _parse_json_field(qa, "objects_json", required=True)
    except _SourceError as exc:
        raise _ProgramError(str(exc)) from exc
    if not isinstance(objects, list):
        raise _ProgramError(f"{_owner(qa)}: objects_json is not a JSON list")
    seen: set[str] = set()
    for item in objects:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("id"), str)
            or not item["id"]
            or not isinstance(item.get("label_th"), str)
            or not item["label_th"]
        ):
            raise _ProgramError(f"{_owner(qa)}: objects_json has a malformed object {item!r}")
        if item["id"] in seen:
            raise _ProgramError(f"{_owner(qa)}: objects_json repeats id {item['id']!r}")
        seen.add(item["id"])
    return objects


def _objects_by_id(objects: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index a parsed object list by its language-independent id, keeping source order."""
    return {str(item["id"]): item for item in objects}


def _program_axis(program: dict[str, Any]) -> str:
    """The ``x`` or ``y`` image axis a program compares or orders along."""
    axis = program.get("axis")
    if axis not in ("x", "y"):
        raise _ProgramError(f"program {program.get('kind')!r} has axis {axis!r}, expected 'x' or 'y'")
    return axis


def _program_id(program: dict[str, Any], role: str) -> str:
    """One object id a program binds to a named role."""
    value = program.get(role)
    if not isinstance(value, str) or not value:
        raise _ProgramError(f"program {program.get('kind')!r} has no {role!r} object id")
    return value


def _derive(qa: dict[str, Any]) -> _Derivation:
    """Re-execute a functional program against the grounding boxes.

    Raises ``_ProgramError`` when the program kind is unknown, an object id is missing, a
    bbox is malformed or the geometry admits no strict answer (for example a tie).
    """
    program = _parse_program(qa)
    objects = _objects_by_id(_object_list(qa))
    kind = program.get("kind")
    if kind == "relation":
        axis = _program_axis(program)
        subject_center = _center(_bbox(objects, _program_id(program, "subject"), role="subject"))
        reference_center = _center(_bbox(objects, _program_id(program, "reference"), role="reference"))
        position = 0 if axis == "x" else 1
        if subject_center[position] == reference_center[position]:
            raise _ProgramError(f"{_owner(qa)}: subject and reference share their {axis} center, no strict relation")
        if axis == "x":
            answer = "right" if subject_center[0] > reference_center[0] else "left"
        else:
            answer = "below" if subject_center[1] > reference_center[1] else "above"
        return _Derivation(program=program, objects=objects, kind=kind, answer=answer)
    if kind == "between":
        axis = _program_axis(program)
        position = 0 if axis == "x" else 1
        subject = _program_id(program, "subject")
        subject_center = _center(_bbox(objects, subject, role="subject"))[position]
        anchor_centers = sorted(
            (
                _center(_bbox(objects, _program_id(program, "anchor_a"), role="anchor_a"))[position],
                _center(_bbox(objects, _program_id(program, "anchor_b"), role="anchor_b"))[position],
            )
        )
        answer = subject if anchor_centers[0] < subject_center < anchor_centers[1] else None
        return _Derivation(program=program, objects=objects, kind=kind, answer=answer)
    if kind == "size":
        subject = _area(_bbox(objects, _program_id(program, "subject"), role="subject"))
        reference = _area(_bbox(objects, _program_id(program, "reference"), role="reference"))
        return _Derivation(program=program, objects=objects, kind=kind, answer=subject > reference)
    if kind == "ordering":
        axis = _program_axis(program)
        position = 0 if axis == "x" else 1
        ids = program.get("objects")
        if (
            not isinstance(ids, list)
            or len(ids) < 2
            or any(not isinstance(item, str) or not item for item in ids)
            or len(set(ids)) != len(ids)
        ):
            raise _ProgramError(f"{_owner(qa)}: ordering program objects is not a list of distinct object ids")
        ordered = sorted(ids, key=lambda object_id: _center(_bbox(objects, object_id, role="object"))[position])
        return _Derivation(program=program, objects=objects, kind=kind, answer=ordered)
    known = ", ".join(_SYMBOLIC_TYPE_BY_PROGRAM_KIND)
    raise _ProgramError(f"{_owner(qa)}: program kind {kind!r} is not one of {known}")


def _stored_value(kind: str, qa: dict[str, Any]) -> Any:
    """Decode and shape-check a QA row's stored symbolic answer for its program kind."""
    expected_type = _SYMBOLIC_TYPE_BY_PROGRAM_KIND[kind]
    if qa.get("symbolic_type") != expected_type:
        raise _SymbolicError(
            f"{_owner(qa)}: symbolic_type {qa.get('symbolic_type')!r} does not match program kind {kind!r}"
        )
    try:
        value = _parse_json_field(qa, "symbolic_value_json", required=True)
    except _SourceError as exc:
        raise _SymbolicError(str(exc)) from exc
    if kind == "relation":
        if value not in _DIRECTIONS:
            raise _SymbolicError(f"{_owner(qa)}: direction answer {value!r} is not one of {_DIRECTIONS}")
    elif kind == "between":
        if not isinstance(value, str) or not value:
            raise _SymbolicError(f"{_owner(qa)}: label answer {value!r} is not a symbolic object id")
        if not isinstance(qa.get("symbolic_label_th"), str) or not qa["symbolic_label_th"]:
            raise _SymbolicError(f"{_owner(qa)}: label answer has no symbolic_label_th")
    elif kind == "size":
        if not isinstance(value, bool):
            raise _SymbolicError(f"{_owner(qa)}: boolean answer {value!r} is not a JSON boolean")
    else:
        if (
            not isinstance(value, list)
            or len(value) < 2
            or any(not isinstance(item, str) or not item for item in value)
        ):
            raise _SymbolicError(f"{_owner(qa)}: ordered answer {value!r} is not a list of at least two object ids")
        if len(set(value)) != len(value):
            raise _SymbolicError(f"{_owner(qa)}: ordered answer repeats an object id")
    return value


def _disagreement(derivation: _Derivation, stored: Any, qa: dict[str, Any]) -> str | None:
    """Describe a stored answer that contradicts the re-execution, or return None on agreement."""
    kind = derivation.kind
    axis = derivation.program.get("axis")
    if kind == "relation":
        if stored != derivation.answer:
            return f"{_owner(qa)}: stored direction {stored!r} != re-derived {derivation.answer!r} on axis {axis!r}"
        return None
    if kind == "size":
        if stored != derivation.answer:
            return f"{_owner(qa)}: stored boolean {stored!r} != re-derived {derivation.answer!r} from bbox areas"
        return None
    if kind == "between":
        if stored not in derivation.objects:
            raise _SymbolicError(f"{_owner(qa)}: label answer id {stored!r} is not in objects_json")
        if derivation.answer is None:
            return f"{_owner(qa)}: subject {stored!r} is not strictly between the anchors on axis {axis!r}"
        if stored != derivation.answer:
            return f"{_owner(qa)}: stored label {stored!r} != re-derived subject {derivation.answer!r}"
        label = derivation.objects[stored]["label_th"]
        if qa.get("symbolic_label_th") != label:
            return f"{_owner(qa)}: stored Thai label {qa.get('symbolic_label_th')!r} != objects_json label {label!r}"
        return None
    if stored != derivation.answer:
        return f"{_owner(qa)}: stored order {stored!r} != re-derived order {derivation.answer!r} on axis {axis!r}"
    names = derivation.program.get("answer")
    if not isinstance(names, list) or any(not isinstance(name, str) for name in names) or len(names) != len(stored):
        raise _SymbolicError(f"{_owner(qa)}: ordering program answer is not a Thai-name list matching the order")
    for object_id, name in zip(stored, names, strict=True):
        if object_id not in derivation.objects:
            raise _SymbolicError(f"{_owner(qa)}: ordered id {object_id!r} is not in objects_json")
        label = derivation.objects[object_id]["label_th"]
        if label != name:
            return f"{_owner(qa)}: program Thai name {name!r} != objects_json label {label!r} for {object_id!r}"
    return None


def _evaluate(qa: dict[str, Any]) -> tuple[str, str]:
    """Classify one QA row into an agreement bucket and a human-readable detail."""
    try:
        derivation = _derive(qa)
    except _ProgramError as exc:
        return _NOT_EXECUTABLE, str(exc)
    try:
        stored = _stored_value(derivation.kind, qa)
        detail = _disagreement(derivation, stored, qa)
    except _SymbolicError as exc:
        return _SYMBOLIC_INVALID, str(exc)
    if detail is None:
        return _AGREED, ""
    return _DISAGREEMENT, detail


def _entity_or_none(objects: dict[str, dict[str, Any]], object_id: Any) -> dict[str, Any] | None:
    """The contract entity for an object id, or None when the program does not bind one."""
    if not isinstance(object_id, str):
        return None
    value = objects.get(object_id)
    if value is None:
        return None
    return contract.entity(object_id, str(value["label_th"]))


def _canonical_answer(
    derivation: _Derivation,
    stored: Any,
    qa: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Build the typed symbolic answer and its entity list for one program kind."""
    kind = derivation.kind
    objects = derivation.objects
    if kind == "relation":
        subject = _entity_or_none(objects, derivation.program.get("subject"))
        reference = _entity_or_none(objects, derivation.program.get("reference"))
        answer = contract.direction_answer(
            stored,
            frame="image_plane",
            axis=_program_axis(derivation.program),
            subject=subject,
            reference=reference,
        )
        entities: dict[str, Any] = {}
        if subject is not None:
            entities["subject"] = subject
        if reference is not None:
            entities["reference"] = reference
        return answer, entities or None
    if kind == "between":
        subject = _entity_or_none(objects, derivation.program.get("subject"))
        anchors = [
            anchor
            for anchor in (
                _entity_or_none(objects, derivation.program.get("anchor_a")),
                _entity_or_none(objects, derivation.program.get("anchor_b")),
            )
            if anchor is not None
        ]
        answer = contract.label_answer(stored, _require_text(qa, "symbolic_label_th"))
        if subject is not None:
            answer["subject"] = subject
        if anchors:
            answer["anchors"] = anchors
        entities = {}
        if subject is not None:
            entities["subject"] = subject
        if anchors:
            entities["anchors"] = anchors
        return answer, entities or None
    if kind == "size":
        subject = _entity_or_none(objects, derivation.program.get("subject"))
        reference = _entity_or_none(objects, derivation.program.get("reference"))
        answer = contract.boolean_answer(stored)
        entities = {}
        if subject is not None:
            answer["subject"] = subject
            entities["subject"] = subject
        if reference is not None:
            answer["reference"] = reference
            entities["reference"] = reference
        return answer, entities or None
    items: list[dict[str, Any]] = []
    for object_id in stored:
        value = objects.get(object_id)
        if value is None:
            raise _SourceError(f"{_owner(qa)}: ordered answer id {object_id!r} is not in objects_json")
        items.append(contract.entity(object_id, str(value["label_th"])))
    answer = contract.ordered_answer(items, frame="image_plane", axis=_program_axis(derivation.program))
    return answer, {"items": items}


def _image_binding(image_row: dict[str, Any], source_image_id: str) -> tuple[str, str, str]:
    """The namespaced image id, domain and scene group a QA row inherits from its image."""
    missing = [column for column in ("image_id", "domain", "scene_group_id") if column not in image_row]
    if missing:
        raise _SourceError(f"image_row is not a canonical unified image row: missing {missing}")
    expected = contract.namespaced_image_id(contract.SOURCE_REAL, source_image_id)
    image_id = str(image_row["image_id"])
    if image_id != expected:
        raise _SourceError(f"QA row for {source_image_id!r} is bound to image row {image_id!r}, expected {expected!r}")
    return image_id, str(image_row["domain"]), str(image_row["scene_group_id"])


def _spatial_skills(kind: str, axis: str | None) -> list[str]:
    """The spatial-skills tags a re-executed program exercises."""
    skills = _SPATIAL_SKILLS.get((kind, axis))
    if skills is None:
        raise _SourceError(f"program kind {kind!r} on axis {axis!r} has no spatial-skill mapping")
    return skills


def dhash_hex(image_bytes: bytes, *, size: int = 8) -> str:
    """Difference hash of encoded image bytes as lowercase hex: ``size * size`` gradient bits.

    The image is EXIF-orientation corrected and reduced to a ``(size + 1) x size`` grayscale
    grid; each bit is set when a pixel is brighter than its right neighbour. The default 8
    reproduces the project's 16-hex-character 64-bit difference hash.
    """
    if size < 1:
        raise ValueError(f"dhash size must be positive, got {size}")
    try:
        with Image.open(io.BytesIO(image_bytes)) as probe:
            probe.load()
            oriented = ImageOps.exif_transpose(probe)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise _SourceError(f"encoded image does not decode for dhash: {exc}") from exc
    pixels = list(oriented.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS).tobytes())
    bits = 0
    for row_index in range(size):
        offset = row_index * (size + 1)
        for column in range(size):
            bits = (bits << 1) | (1 if pixels[offset + column] > pixels[offset + column + 1] else 0)
    return f"{bits:0{math.ceil(size * size / 4)}x}"


def read_qa_table(path: str | Path) -> list[dict[str, Any]]:
    """Load the frozen real QA table: one raw row per training-eligible question."""
    table = pq.read_table(path)
    _require_columns(list(table.column_names), _QA_SOURCE_COLUMNS, Path(path))
    return table.to_pylist()


def read_audit_table(path: str | Path) -> list[dict[str, Any]]:
    """Load the source's audit-only excluded questions; they are never merged into QA."""
    table = pq.read_table(path)
    _require_columns(list(table.column_names), _AUDIT_SOURCE_COLUMNS, Path(path))
    return table.to_pylist()


def read_image_shard(path: str | Path) -> Iterator[RealImage]:
    """Stream one raw image-table shard, flagging rows whose bytes, hash or dimensions disagree.

    Batches of 32 encoded images are materialized at a time, so peak memory stays bounded
    regardless of shard size.
    """
    shard = pq.ParquetFile(path)
    _require_columns(list(shard.schema_arrow.names), _IMAGE_SOURCE_COLUMNS, Path(path))
    for batch in shard.iter_batches(batch_size=32):
        for row in batch.to_pylist():
            yield RealImage(row=row, problems=_image_problems(row))


def build_image_row(image: dict[str, Any], *, split: str | None, source_split: str | None) -> dict[str, Any]:
    """Map one raw source image row into a canonical unified image row.

    ``split`` and ``source_split`` carry the same canonical split value; ``None`` leaves both
    null for images with no training-eligible question. ``width``/``height`` are the stored
    pixel dimensions (EXIF orientation is not baked in, matching the source row), while
    ``dhash`` is computed on the orientation-corrected image. The recorded ``sha256`` is
    copied verbatim; :func:`read_image_shard` is the check that it matches the decoded bytes.
    """
    source_image_id = _require_text(image, "image_id")
    canonical_split = _resolve_split(split, source_split)
    payload = _image_payload(image)
    width, height, image_format = _decode_image(payload, owner=source_image_id)
    geo = _parse_json_field(image, "geo_json", required=False)
    provenance = _parse_json_field(image, "provenance_json", required=False)
    provenance = _mapping(provenance, owner=source_image_id, field="provenance_json") if provenance is not None else {}
    return {
        "image_id": contract.namespaced_image_id(contract.SOURCE_REAL, source_image_id),
        "source": contract.SOURCE_REAL,
        "source_image_id": source_image_id,
        "domain": _resolve_domain(image),
        "scene_group_id": contract.namespaced_scene_group_id(
            contract.SOURCE_REAL, _resolve_scene_group(image, source_image_id)
        ),
        "split": canonical_split,
        "source_split": canonical_split,
        "sha256": _require_text(image, "sha256"),
        "width": width,
        "height": height,
        "image_format": image_format,
        "dhash": dhash_hex(payload),
        "license_id": _optional_text(image, "license_id"),
        "license_name": _optional_text(image, "license_name"),
        "license_url": _optional_text(image, "license_url"),
        "license_decision": _optional_text(image, "license_decision"),
        "attribution_text": _optional_text(image, "attribution_text"),
        "author": _optional_text(image, "author"),
        "credit": _optional_text(image, "credit"),
        "source_page_url": _optional_text(image, "source_page_url"),
        "image": {"bytes": payload, "path": ""},
        "provenance_json": _encode_json(
            {
                "source_repo": SOURCE_REPO,
                "source_revision": SOURCE_REVISION,
                "source_image_id": source_image_id,
                "source": image.get("source"),
                "retrieved_at": provenance.get("retrieved_at"),
            }
        ),
        "source_metadata_json": _encode_json(
            {
                "source": image.get("source"),
                "source_key": image.get("source_key"),
                "source_url": image.get("source_url"),
                "file_url": image.get("file_url"),
                "geo": geo,
                "provenance": provenance or None,
                "thai_label": image.get("thai_label"),
                "thai_evidence": _parse_json_field(image, "thai_evidence_json", required=False),
                "categories": _parse_json_field(image, "categories_json", required=False),
                "near_duplicate_group": image.get("near_duplicate_group"),
                "license_decision": image.get("license_decision"),
            }
        ),
    }


def build_qa_row(qa: dict[str, Any], *, image_row: dict[str, Any]) -> dict[str, Any]:
    """Map one raw source QA row into a canonical unified QA row.

    ``image_row`` is the canonical image row built by :func:`build_image_row`; the question
    inherits its namespaced image id, domain and scene group. The functional program is
    re-executed so the symbolic answer, entities and skills describe the same geometry the
    program check used.
    """
    source_question_id = _require_text(qa, "qa_id")
    source_image_id = _require_text(qa, "image_id")
    image_id, domain, scene_group_id = _image_binding(image_row, source_image_id)
    derivation = _derive(qa)
    kind = derivation.kind
    stored = _stored_value(kind, qa)
    symbolic_type = str(qa["symbolic_type"])
    axis = derivation.program.get("axis") if kind != "size" else None
    split = _qa_split(qa)
    answer, answer_entities = _canonical_answer(derivation, stored, qa)
    verification = _mapping(
        _parse_json_field(qa, "verification_json", required=True),
        owner=_owner(qa),
        field="verification_json",
    )
    difficulty = _mapping(
        _parse_json_field(qa, "structural_difficulty_json", required=True),
        owner=_owner(qa),
        field="structural_difficulty_json",
    )
    band = difficulty.get("band")
    if not isinstance(band, str) or not band:
        raise _SourceError(f"{_owner(qa)}: structural_difficulty_json has no band")
    score = difficulty.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise _SourceError(f"{_owner(qa)}: structural_difficulty_json has no numeric score")
    constraints = difficulty.get("spatial_constraint_count")
    if isinstance(constraints, bool) or not isinstance(constraints, int):
        raise _SourceError(f"{_owner(qa)}: structural_difficulty_json has no integer spatial_constraint_count")
    operations = _parse_json_field(qa, "reasoning_operations_json", required=True)
    if not isinstance(operations, list) or not operations:
        raise _SourceError(f"{_owner(qa)}: reasoning_operations_json is not a non-empty list")
    surfaces = _parse_json_field(qa, "symbolic_surfaces_json", required=False)
    subsets = {flag: _boolean(qa, flag) for flag in _SUBSET_FLAGS}
    tags = [flag for flag in _SUBSET_FLAGS if subsets[flag]]
    tags.append("not_human_verified")
    return {
        "question_id": contract.namespaced_question_id(contract.SOURCE_REAL, source_question_id),
        "image_id": image_id,
        "source": contract.SOURCE_REAL,
        "domain": domain,
        "scene_group_id": scene_group_id,
        "split": split,
        "source_split": split,
        "task_type": _TASK_TYPE_BY_PROGRAM_KIND[kind],
        "answer_type": _ANSWER_TYPE_BY_SYMBOLIC_TYPE[symbolic_type],
        "reference_frame": "image_plane",
        "question_th": _require_text(qa, "question_th"),
        "answer_th": _require_text(qa, "answer_th"),
        "instruction_th": None,
        "answer_symbolic": contract.answer_json(answer),
        "answer_entities_json": contract.entities_json(answer_entities),
        "reasoning_trace_th": None,
        "reasoning_program": _encode_json(derivation.program),
        "reasoning_program_text": _optional_text(qa, "program_text"),
        "reasoning_operations_json": _encode_json(operations),
        "spatial_skills_json": _encode_json(_spatial_skills(kind, axis)),
        "structural_difficulty": band,
        "structural_constraints": constraints,
        "structural_score": float(score),
        "empirical_difficulty": None,
        "ground_truth_method": "automated_vlm_verification_tier_b",
        "confidence_tier": _require_text(qa, "heuristic_confidence_tier"),
        "quality_tags_json": _encode_json(tags),
        "provenance_json": _encode_json(
            {
                "source_repo": SOURCE_REPO,
                "source_revision": SOURCE_REVISION,
                "source_qa_id": source_question_id,
                "source_image_id": source_image_id,
                "verification": verification,
                "heuristic_confidence": _number(qa, "heuristic_confidence"),
            }
        ),
        "source_metadata_json": _encode_json(
            {
                "symbolic_type": symbolic_type,
                "symbolic_value": stored,
                "symbolic_label_th": qa.get("symbolic_label_th"),
                "symbolic_surfaces": surfaces,
                "symbolic_legacy": _parse_json_field(qa, "symbolic_legacy", required=False),
                "objects": list(derivation.objects.values()),
                "program": derivation.program,
                "verification": verification,
                "grounding_confidence_mean": _number(qa, "grounding_confidence_mean"),
                "grounding_confidence_min": _number(qa, "grounding_confidence_min"),
                "subsets": subsets,
                "contract_status": qa.get("contract_status"),
            }
        ),
    }


def execute_program(qa: dict[str, Any]) -> dict[str, Any] | None:
    """Re-derive a QA row's answer from its grounding boxes; ``None`` when it cannot run.

    Returns ``{"kind": <program kind>, "answer": <derived answer>}`` plus ``axis`` for the
    kinds that compare along an image axis. A ``between`` program that executes but whose
    subject is not strictly between the anchors returns ``answer: None``.
    """
    try:
        derivation = _derive(qa)
    except _ProgramError:
        return None
    result: dict[str, Any] = {"kind": derivation.kind, "answer": derivation.answer}
    if derivation.kind != "size":
        result["axis"] = derivation.program["axis"]
    return result


def program_agreement(qa: dict[str, Any]) -> RealProblem | None:
    """The first problem found comparing a QA row's program with its stored answer, else None."""
    bucket, detail = _evaluate(qa)
    if bucket == _AGREED:
        return None
    return RealProblem(code=_PROBLEM_CODE[bucket], detail=detail)


def summarize_program_agreement(qa_rows: list[dict[str, Any]]) -> dict[str, int]:
    """Count how the re-executed programs compare with their stored symbolic answers.

    Keys are ``total``, ``executed``, ``agreed``, ``disagreement``, ``not_executable`` and
    ``symbolic_invalid``; every row lands in exactly one of the last four buckets, so
    ``executed == agreed + disagreement``.
    """
    counts = dict.fromkeys(_AGREEMENT_COUNT_KEYS, 0)
    for qa in qa_rows:
        bucket, _ = _evaluate(qa)
        counts["total"] += 1
        counts[bucket] += 1
        if bucket in (_AGREED, _DISAGREEMENT):
            counts["executed"] += 1
    return counts
