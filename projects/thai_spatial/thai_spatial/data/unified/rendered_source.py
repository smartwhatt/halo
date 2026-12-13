"""Rendered-partition source adapter for the unified Thai spatial-reasoning dataset.

Reads the published ``Gal1leo2425/Thai-Spatial-3D`` Parquet shards as `RenderedRecord`s, re-derives every
answer from the scene's stored pixel/depth geometry into `RenderedProblem`s, and maps accepted records to
the unified image, QA and scene rows. A data problem is reported on the record, never raised; a missing
column, unreadable shard or malformed split hint is a caller error and raises. The published scenes carry
no ``n_objects`` field, so the row's count is checked against the length of ``scene["objects"]`` (and against
``scene["n_objects"]`` when a future revision adds it).
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image, UnidentifiedImageError

from thai_spatial.data.unified.contract import (
    SOURCE_RENDERED,
    UNIFIED_SCHEMA_VERSION,
    ContractError,
    answer_json,
    direction_answer,
    entities_json,
    entity,
    namespaced_image_id,
    namespaced_question_id,
    namespaced_scene_group_id,
    ordered_answer,
    set_answer,
)

SOURCE_REPO = "Gal1leo2425/Thai-Spatial-3D"
SOURCE_REVISION = "c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4"
SOURCE_SPLIT_BY_FILENAME = {"train": "train", "validation": "val", "test": "test"}
LEVELS = ("easy", "medium", "hard")

_SOURCE_METADATA_DATASET = "Thai-Spatial-3D"
_SOURCE_PAGE_URL = f"https://huggingface.co/datasets/{SOURCE_REPO}"
_IMAGE_FORMAT = "png"
_CANVAS_SIZE = 512
_BATCH_SIZE = 32
_SEPARATION_MIN_PX = 16.0
_SEPARATION_MIN_DEPTH = 0.35
#: The dataset is float-derived; a 0.35-unit gap can serialise one ulp below the card's threshold.
_SEPARATION_EPSILON = 1e-9
_THAI_CODEPOINTS = re.compile(r"[\u0e00-\u0e7f]")
_ID_PATTERN = re.compile(r"^sp3d_(?P<level>easy|medium|hard)_(?P<index>\d+)$")

#: Answer shapes per question type in the unified contract.
_ANSWER_TYPES = {
    "pair_lr": "direction",
    "pair_fb": "direction",
    "two_hop": "direction",
    "order_all": "ordered",
    "order_subset": "ordered",
    "both_axes": "set",
}
_TASK_TYPES = {
    "pair_lr": "relative_position",
    "pair_fb": "relative_position",
    "two_hop": "multi_hop",
    "order_all": "ordering",
    "order_subset": "ordering",
    "both_axes": "logical_composition",
}
_STRUCTURAL_BAND_SCORE = {
    "pair_lr": ("elementary", 0.25),
    "pair_fb": ("elementary", 0.25),
    "two_hop": ("intermediate", 0.5),
    "order_all": ("compositional", 0.75),
    "order_subset": ("intermediate", 0.5),
    "both_axes": ("intermediate", 0.5),
}
#: Binary constraints a question must satisfy; ordering questions use ``len(chain) - 1`` instead.
#: pair_fb is two: the depth order plus the card's lower-in-image corroboration of front/behind.
_STRUCTURAL_CONSTRAINTS = {"pair_lr": 1, "pair_fb": 2, "two_hop": 2, "both_axes": 2}

_RELATION_TYPES = ("pair_lr", "pair_fb", "two_hop")
_ORDERING_TYPES = ("order_all", "order_subset")
_QUESTION_TYPES = tuple(_ANSWER_TYPES)

_RELATIONS = ("left", "right", "front", "behind")
_LEFT_RIGHT = ("left", "right")
_FRONT_BEHIND = ("front", "behind")
_ORDERS = ("left_to_right", "right_to_left", "near_to_far", "far_to_near")
_HORIZONTAL_ORDERS = ("left_to_right", "right_to_left")
_ASCENDING_ORDERS = ("left_to_right", "near_to_far")

_RELATION_FRAME = {
    "left": "image_plane",
    "right": "image_plane",
    "front": "scene_depth",
    "behind": "scene_depth",
}
_RELATION_AXIS = {"left": "x", "right": "x", "front": "depth", "behind": "depth"}
_ORDER_FRAME_AXIS = {
    "left_to_right": ("image_plane", "x"),
    "right_to_left": ("image_plane", "x"),
    "near_to_far": ("scene_depth", "depth"),
    "far_to_near": ("scene_depth", "depth"),
}
_RELATION_PHRASE = {
    "left": "อยู่ทางซ้ายของ",
    "right": "อยู่ทางขวาของ",
    "front": "อยู่ด้านหน้าของ",
    "behind": "อยู่ด้านหลังของ",
}
#: The published templates use the long "closest to furthest camera" suffix for depth orderings.
_ORDER_PHRASE = {
    "left_to_right": ("เรียงจากซ้ายไปขวา",),
    "right_to_left": ("เรียงจากขวาไปซ้าย",),
    "near_to_far": ("เรียงจากใกล้ไปไกล", "เรียงจากใกล้กล้องที่สุดไปไกลกล้องที่สุด"),
    "far_to_near": ("เรียงจากไกลไปใกล้", "เรียงจากไกลกล้องที่สุดไปใกล้กล้องที่สุด"),
}
_THAI_DIRECTION_LABEL = {"left": "ซ้าย", "right": "ขวา", "front": "หน้า", "behind": "หลัง"}
_LICENCE = {
    "license_id": "cc0-1.0",
    "license_name": "Creative Commons Zero v1.0 Universal",
    "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
    "license_decision": "allow",
    "attribution_text": ("Rendered with Blender/Cycles from CC0 assets by Poly Haven; generated scene geometry."),
    "author": None,
    "credit": SOURCE_REPO,
    "source_page_url": _SOURCE_PAGE_URL,
}


@dataclass(frozen=True)
class RenderedProblem:
    """One reason a rendered row must be quarantined, with a stable machine code."""

    code: str
    detail: str


@dataclass(frozen=True)
class RenderedRecord:
    """One rendered image with its parsed scene, questions and any validation problems."""

    source_image_id: str
    split: str
    source_split: str
    image_bytes: bytes
    image_format: str
    width: int
    height: int
    level: str
    n_objects: int
    instruction: str
    scene: dict
    questions: list[dict]
    problems: list[RenderedProblem]


# --- Split resolution ------------------------------------------------------------------------------------


def _resolve_split_hint(split_hint: str) -> str:
    """Normalise a caller split override to the source spelling (``train``/``validation``/``test``)."""
    hint = split_hint.strip().lower()
    if hint in SOURCE_SPLIT_BY_FILENAME:
        return hint
    for source_split, canonical in SOURCE_SPLIT_BY_FILENAME.items():
        if canonical == hint:
            return source_split
    raise ValueError(
        f"unknown split hint {split_hint!r}; expected a source split {tuple(SOURCE_SPLIT_BY_FILENAME)} "
        f"or a canonical split {tuple(SOURCE_SPLIT_BY_FILENAME.values())}"
    )


def _split_from_filename(path: str | Path) -> str | None:
    """The source split named by a shard's file name, or None when the name carries no split."""
    for token in re.split(r"[^a-z0-9]+", Path(path).stem.lower()):
        for source_split in SOURCE_SPLIT_BY_FILENAME:
            if token == source_split or re.fullmatch(rf"{source_split}\d+", token):
                return source_split
    return None


def _split_by_index(index: int) -> str:
    """The source split the published scene-index convention assigns: test at 0, validation at 1, else train."""
    if index % 20 == 0:
        return "test"
    if index % 20 == 1:
        return "validation"
    return "train"


def _record_split(
    index: int | None, filename_split: str | None, problems: list[RenderedProblem], row_id: str
) -> tuple[str, str]:
    """The record's canonical and source splits, flagged when the file name disagrees with the index rule."""
    rule_split = _split_by_index(index) if index is not None else None
    if filename_split is not None:
        source_split = filename_split
        if rule_split is not None and rule_split != source_split:
            problems.append(
                RenderedProblem(
                    "split_rule_mismatch",
                    f"{row_id}: scene index {index} is {rule_split} by the index%20 rule "
                    f"but the file is {source_split}",
                )
            )
    else:
        source_split = rule_split or "train"
    return SOURCE_SPLIT_BY_FILENAME[source_split], source_split


def _index_from_id(row_id: str, level: str, problems: list[RenderedProblem]) -> int | None:
    """The scene index encoded in ``sp3d_<level>_<index>``, flagged when the id is malformed or off-level."""
    match = _ID_PATTERN.match(row_id)
    if match is None:
        problems.append(
            RenderedProblem("id_format_mismatch", f"{row_id!r}: the id is not sp3d_<easy|medium|hard>_<index>")
        )
        return None
    if match.group("level") != level:
        problems.append(
            RenderedProblem(
                "id_level_mismatch", f"{row_id}: the id says {match.group('level')!r} but the row says {level!r}"
            )
        )
    return int(match.group("index"))


# --- Scene and image validation --------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _has_thai(text: str) -> bool:
    return bool(text.strip()) and _THAI_CODEPOINTS.search(text) is not None


def _read_scene(
    raw_scene: Any, row_id: str, level: str, n_objects: int, problems: list[RenderedProblem]
) -> tuple[dict, bool]:
    """Parse the scene JSON and collect its metadata problems; return it with a geometry-usable flag."""
    if not isinstance(raw_scene, str):
        problems.append(RenderedProblem("scene_json_invalid", f"{row_id}: scene column is not a JSON string"))
        return {}, False
    try:
        scene = json.loads(raw_scene)
    except json.JSONDecodeError as exc:
        problems.append(RenderedProblem("scene_json_invalid", f"{row_id}: scene is not valid JSON: {exc}"))
        return {}, False
    if not isinstance(scene, dict):
        problems.append(RenderedProblem("scene_json_invalid", f"{row_id}: scene JSON is not an object"))
        return {}, False
    if scene.get("id") != row_id:
        problems.append(RenderedProblem("scene_id_mismatch", f"{row_id}: scene id is {scene.get('id')!r}"))
    if scene.get("level") != level:
        problems.append(RenderedProblem("scene_level_mismatch", f"{row_id}: scene level is {scene.get('level')!r}"))
    if scene.get("width") != _CANVAS_SIZE or scene.get("height") != _CANVAS_SIZE:
        problems.append(
            RenderedProblem(
                "scene_canvas_mismatch",
                f"{row_id}: scene canvas is {scene.get('width')}x{scene.get('height')}, expected "
                f"{_CANVAS_SIZE}x{_CANVAS_SIZE}",
            )
        )
    objects = scene.get("objects")
    if not isinstance(objects, list) or not objects:
        problems.append(RenderedProblem("scene_objects_missing", f"{row_id}: scene has no objects"))
        return scene, False
    if "n_objects" in scene and scene["n_objects"] != n_objects:
        problems.append(
            RenderedProblem(
                "scene_object_count_mismatch",
                f"{row_id}: scene n_objects is {scene['n_objects']!r} but the row says {n_objects}",
            )
        )
    if len(objects) != n_objects:
        problems.append(
            RenderedProblem(
                "scene_object_count_mismatch",
                f"{row_id}: scene has {len(objects)} objects but the row says {n_objects}",
            )
        )
    names: list[str] = []
    geometry_usable = True
    for position, scene_object in enumerate(objects):
        if not isinstance(scene_object, dict):
            problems.append(RenderedProblem("object_name_invalid", f"{row_id}: object {position} is not an object"))
            names.append("")
            geometry_usable = False
            continue
        name = scene_object.get("ref_th")
        if not isinstance(name, str) or not name.strip():
            problems.append(
                RenderedProblem("object_name_invalid", f"{row_id}: object {position} has no non-empty ref_th")
            )
            names.append("")
            geometry_usable = False
        else:
            names.append(name)
        pixel = scene_object.get("pixel")
        if not (isinstance(pixel, list) and len(pixel) >= 2 and _is_number(pixel[0]) and _is_number(pixel[1])):
            problems.append(
                RenderedProblem("scene_geometry_invalid", f"{row_id}: object {position} has no numeric pixel point")
            )
            geometry_usable = False
        if not _is_number(scene_object.get("depth")):
            problems.append(
                RenderedProblem("scene_geometry_invalid", f"{row_id}: object {position} has no numeric depth")
            )
            geometry_usable = False
    distinct_names = [name for name in names if name]
    if len(distinct_names) != len(set(distinct_names)):
        problems.append(RenderedProblem("duplicate_object_name", f"{row_id}: scene object names are not unique"))
    return scene, geometry_usable


def _read_image(raw_image: Any, scene: dict, row_id: str, problems: list[RenderedProblem]) -> tuple[bytes, int, int]:
    """Store the encoded image and the decoded dimensions; collect a problem when it cannot be decoded."""
    image_bytes = b""
    if isinstance(raw_image, dict) and isinstance(raw_image.get("bytes"), bytes | bytearray):
        image_bytes = bytes(raw_image["bytes"])
    if not image_bytes:
        problems.append(RenderedProblem("image_missing", f"{row_id}: the image column carries no bytes"))
        return b"", 0, 0
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.load()
            width, height = image.size
            image_format = (image.format or "").lower()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        problems.append(RenderedProblem("image_decode_failed", f"{row_id}: the image does not decode: {exc}"))
        return image_bytes, 0, 0
    if image_format != _IMAGE_FORMAT:
        problems.append(
            RenderedProblem("image_format_mismatch", f"{row_id}: decoded image format is {image_format!r}")
        )
    scene_width, scene_height = scene.get("width"), scene.get("height")
    if _is_number(scene_width) and _is_number(scene_height) and (width, height) != (scene_width, scene_height):
        problems.append(
            RenderedProblem(
                "image_dimension_mismatch",
                f"{row_id}: decoded image is {width}x{height} but the scene is {scene_width}x{scene_height}",
            )
        )
    return image_bytes, width, height


def _separation_problems(scene: dict, row_id: str) -> list[RenderedProblem]:
    """The dataset card's source-contract spacing check, not an adapter requirement.

    Two objects in one scene must differ by at least 16 px in pixel x and 0.35 scene units in depth, so no
    relation is a near tie; a violating scene is reported and quarantined rather than trusted.
    """
    objects = scene.get("objects")
    if not isinstance(objects, list) or len(objects) < 2:
        return []
    problems: list[RenderedProblem] = []
    for first in range(len(objects)):
        for second in range(first + 1, len(objects)):
            left, right = objects[first], objects[second]
            if not isinstance(left, dict) or not isinstance(right, dict):
                continue
            left_pixel, right_pixel = left.get("pixel"), right.get("pixel")
            if (
                isinstance(left_pixel, list)
                and isinstance(right_pixel, list)
                and len(left_pixel) >= 2
                and len(right_pixel) >= 2
                and _is_number(left_pixel[0])
                and _is_number(right_pixel[0])
            ):
                gap_x = abs(float(left_pixel[0]) - float(right_pixel[0]))
                if gap_x < _SEPARATION_MIN_PX - _SEPARATION_EPSILON:
                    problems.append(
                        RenderedProblem(
                            "separation_violation",
                            f"{row_id}: objects {first} and {second} differ by only {gap_x:g} px in x",
                        )
                    )
            if _is_number(left.get("depth")) and _is_number(right.get("depth")):
                gap_depth = abs(float(left["depth"]) - float(right["depth"]))
                if gap_depth < _SEPARATION_MIN_DEPTH - _SEPARATION_EPSILON:
                    problems.append(
                        RenderedProblem(
                            "separation_violation",
                            f"{row_id}: objects {first} and {second} differ by only {gap_depth:g} "
                            "scene units in depth",
                        )
                    )
    return problems


# --- Question parsing and geometry -----------------------------------------------------------------------


def parse_answer_parts(raw: str) -> list[dict]:
    """Parse one ``answer_parts_*`` JSON string into part dicts, raising `ContractError` on a malformed part.

    Chain indices are not range-checked here because the scene is not in scope; `recompute_answer` checks them
    against the scene. A negative index is invalid under any scene and is rejected here.
    """
    if not isinstance(raw, str):
        raise ContractError("answer_parts must be a JSON string")
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ContractError(f"answer_parts is not valid JSON: {exc}") from exc
    if not isinstance(decoded, list) or not decoded:
        raise ContractError("answer_parts must be a non-empty JSON list")
    parts: list[dict] = []
    for position, raw_part in enumerate(decoded):
        if not isinstance(raw_part, dict):
            raise ContractError(f"answer part {position} is not a JSON object")
        objects = raw_part.get("objects")
        chain = raw_part.get("chain")
        relation = raw_part.get("relation")
        if not isinstance(objects, list) or not objects or not all(isinstance(o, str) and o for o in objects):
            raise ContractError(f"answer part {position} needs a non-empty 'objects' list of names")
        if (
            not isinstance(chain, list)
            or len(chain) != len(objects)
            or not all(isinstance(i, int) and not isinstance(i, bool) for i in chain)
        ):
            raise ContractError(f"answer part {position} needs a 'chain' of integers matching 'objects'")
        if any(index < 0 for index in chain):
            raise ContractError(f"answer part {position} has a negative chain index")
        if len(chain) < 2:
            raise ContractError(f"answer part {position} needs at least two objects")
        if relation not in (*_RELATIONS, *_ORDERS):
            raise ContractError(f"answer part {position} has unknown relation {relation!r}")
        part: dict[str, Any] = {"objects": list(objects), "chain": list(chain), "relation": relation}
        if relation in _RELATIONS:
            subject, reference = raw_part.get("subject"), raw_part.get("object")
            if (
                not isinstance(subject, int)
                or isinstance(subject, bool)
                or not isinstance(reference, int)
                or isinstance(reference, bool)
            ):
                raise ContractError(f"answer part {position} needs integer 'subject' and 'object' for a relation")
            if subject == reference:
                raise ContractError(f"answer part {position} relates object {subject} to itself")
            if sorted((subject, reference)) != sorted(chain):
                raise ContractError(
                    f"answer part {position}'s chain {chain} does not hold its subject/object "
                    f"pair ({subject}, {reference})"
                )
            part["subject"] = subject
            part["object"] = reference
        parts.append(part)
    return parts


def _scene_objects(scene: dict) -> list[dict]:
    objects = scene.get("objects")
    if not isinstance(objects, list):
        raise ContractError("scene has no objects list")
    return objects


def _pixel_x(scene: dict, index: int) -> float:
    """The image-plane x centre of one scene object."""
    pixel = _scene_objects(scene)[index].get("pixel")
    if not isinstance(pixel, list) or len(pixel) < 1 or not _is_number(pixel[0]):
        raise ContractError(f"scene object {index} has no numeric pixel x")
    return float(pixel[0])


def _depth(scene: dict, index: int) -> float:
    """The camera-space depth of one scene object (smaller is nearer)."""
    depth = _scene_objects(scene)[index].get("depth")
    if not _is_number(depth):
        raise ContractError(f"scene object {index} has no numeric depth")
    return float(depth)


def _axis_value(scene: dict, index: int, axis: str) -> float:
    return _pixel_x(scene, index) if axis == "x" else _depth(scene, index)


def _require_part_indices(scene: dict, part: dict) -> None:
    """Raise unless every chain index is in range, unique, and named correctly by the part."""
    objects = _scene_objects(scene)
    chain, names = part["chain"], part["objects"]
    seen: set[int] = set()
    for position, index in enumerate(chain):
        if index < 0 or index >= len(objects):
            raise ContractError(f"chain index {index} is outside the scene's {len(objects)} objects")
        if index in seen:
            raise ContractError(f"chain repeats scene object {index}")
        seen.add(index)
        name = objects[index].get("ref_th") if isinstance(objects[index], dict) else None
        if name != names[position]:
            raise ContractError(f"objects[{position}] is {names[position]!r} but scene object {index} is {name!r}")


def _display_chain(scene: dict, subject: int, reference: int, relation: str) -> list[int]:
    """The arrow order for a relation: image x or depth ascending, whichever axis the label uses."""
    axis = _RELATION_AXIS[relation]
    subject_value, reference_value = _axis_value(scene, subject, axis), _axis_value(scene, reference, axis)
    if subject_value == reference_value:
        raise ContractError(f"scene objects {subject} and {reference} tie on {axis}, so the relation has no answer")
    return [subject, reference] if subject_value < reference_value else [reference, subject]


def _derived_relation(scene: dict, part: dict) -> dict:
    """Re-derive one relation part from the scene geometry; raise `ContractError` on a malformed part."""
    relation = part["relation"]
    if relation not in _RELATIONS:
        raise ContractError(f"{relation!r} is an ordering label, not a relation")
    _require_part_indices(scene, part)
    subject, reference = part["subject"], part["object"]
    objects = _scene_objects(scene)
    if subject >= len(objects) or reference >= len(objects):
        raise ContractError(f"subject/reference {subject}/{reference} are outside the scene's {len(objects)} objects")
    if relation in _LEFT_RIGHT:
        left, right = _pixel_x(scene, subject), _pixel_x(scene, reference)
        if left == right:
            raise ContractError(f"scene objects {subject} and {reference} tie on pixel x")
        value = "left" if left < right else "right"
    else:
        near, far = _depth(scene, subject), _depth(scene, reference)
        if near == far:
            raise ContractError(f"scene objects {subject} and {reference} tie on depth")
        value = "front" if near < far else "behind"
    frame, axis = _RELATION_FRAME[relation], _RELATION_AXIS[relation]
    return {
        "value": value,
        "frame": frame,
        "axis": axis,
        "chain": _display_chain(scene, subject, reference, relation),
        "subject": subject,
        "reference": reference,
    }


def _derived_order(scene: dict, part: dict) -> list[int]:
    """Re-derive one ordering part's chain from the scene geometry; raise `ContractError` on a malformed part."""
    relation = part["relation"]
    _require_part_indices(scene, part)
    axis = _ORDER_FRAME_AXIS[relation][1]
    ordered = sorted(part["chain"], key=lambda index: _axis_value(scene, index, axis))
    if relation not in _ASCENDING_ORDERS:
        ordered.reverse()
    return ordered


def recompute_answer(scene: dict, question_type: str, parts: list[dict]) -> dict:
    """Re-derive a question's answer from the scene geometry, raising `ContractError` on a malformed part.

    ``direction`` carries the derived value, frame, axis and arrow-order chain plus the subject/reference
    indices; ``ordered`` carries the sorted chain and the ordering label; ``set`` (``both_axes``) carries one
    axis item per part over the shared subject/reference pair.
    """
    if question_type not in _QUESTION_TYPES:
        raise ContractError(f"unknown rendered question type {question_type!r}")
    if not isinstance(parts, list) or not parts:
        raise ContractError(f"{question_type} question has no answer parts")
    if question_type == "both_axes":
        if len(parts) != 2:
            raise ContractError("both_axes needs exactly two relation parts")
        if any(part["relation"] not in _RELATIONS for part in parts):
            raise ContractError("both_axes parts must be relations")
        derived = [_derived_relation(scene, part) for part in parts]
        pairs = {(item["subject"], item["reference"]) for item in derived}
        if len(pairs) != 1:
            raise ContractError("both_axes parts must share one subject/reference pair")
        frames = {item["frame"] for item in derived}
        if frames != {"image_plane", "scene_depth"}:
            raise ContractError("both_axes needs one left/right part and one front/behind part")
        subject, reference = derived[0]["subject"], derived[0]["reference"]
        items = [
            {"frame": item["frame"], "axis": item["axis"], "value": item["value"], "chain": item["chain"]}
            for item in derived
        ]
        return {
            "kind": "set",
            "frame": "mixed",
            "items": items,
            "chain": [subject, reference],
            "subject": subject,
            "reference": reference,
        }
    if question_type in _RELATION_TYPES:
        if len(parts) != 1:
            raise ContractError(f"{question_type} needs exactly one relation part")
        part = parts[0]
        if question_type == "pair_lr" and part["relation"] not in _LEFT_RIGHT:
            raise ContractError("pair_lr needs a left/right relation")
        if question_type == "pair_fb" and part["relation"] not in _FRONT_BEHIND:
            raise ContractError("pair_fb needs a front/behind relation")
        if part["relation"] not in _RELATIONS:
            raise ContractError(f"{question_type} needs a relation part, got {part['relation']!r}")
        derived = _derived_relation(scene, part)
        return {"kind": "direction", **derived}
    if len(parts) != 1:
        raise ContractError(f"{question_type} needs exactly one ordering part")
    part = parts[0]
    if part["relation"] not in _ORDER_FRAME_AXIS:
        raise ContractError(f"{question_type} needs an ordering relation, got {part['relation']!r}")
    frame, axis = _ORDER_FRAME_AXIS[part["relation"]]
    return {
        "kind": "ordered",
        "relation": part["relation"],
        "frame": frame,
        "axis": axis,
        "chain": _derived_order(scene, part),
    }


def _ordering_membership_problem(scene: dict, question: dict, row_id: str) -> RenderedProblem | None:
    """The ordering chain must hold exactly the objects the question names (all of them for ``order_all``)."""
    objects = _scene_objects(scene)
    names = [scene_object.get("ref_th") for scene_object in objects]
    if not all(isinstance(name, str) and name for name in names):
        return None
    if question["question_type"] == "order_all":
        expected = set(names)
    else:
        expected = {name for name in names if name in question["question_th"]}
    chain = question["answer_parts"][0]["chain"]
    got = [names[index] for index in chain]
    if len(set(got)) != len(got) or set(got) != expected:
        return RenderedProblem(
            "ordering_membership_mismatch",
            f"{row_id} {question['slot']}: chain holds {sorted(set(got))} but the question names {sorted(expected)}",
        )
    return None


def _answer_text_problem(scene: dict, question: dict, row_id: str) -> RenderedProblem | None:
    """The gold Thai answer must restate the parts: the arrow in chain order and the bracket's relation phrase."""
    objects = _scene_objects(scene)
    segments = question["answer_th"].split("; ")
    parts = question["answer_parts"]
    if len(segments) != len(parts):
        return RenderedProblem(
            "answer_text_mismatch",
            f"{row_id} {question['slot']}: the answer has {len(segments)} segments for {len(parts)} parts",
        )
    for segment, part in zip(segments, parts, strict=True):
        if not segment.endswith(")") or " (" not in segment:
            return RenderedProblem(
                "answer_text_mismatch",
                f"{row_id} {question['slot']}: answer segment {segment!r} is not '<arrow> (<relation>)'",
            )
        arrow, bracket = segment.rsplit(" (", 1)
        bracket = bracket[:-1]
        names = [objects[index].get("ref_th") for index in part["chain"]]
        if " -> ".join(str(name) for name in names) != arrow:
            return RenderedProblem(
                "answer_text_mismatch",
                f"{row_id} {question['slot']}: answer arrow {arrow!r} is not the part's chain order",
            )
        relation = part["relation"]
        if relation in _RELATION_PHRASE:
            subject_name = objects[part["subject"]].get("ref_th")
            reference_name = objects[part["object"]].get("ref_th")
            expected = f"{subject_name} {_RELATION_PHRASE[relation]} {reference_name}"
            if bracket != expected:
                return RenderedProblem(
                    "answer_text_mismatch",
                    f"{row_id} {question['slot']}: answer bracket {bracket!r} is not {expected!r}",
                )
        elif bracket not in _ORDER_PHRASE[relation]:
            return RenderedProblem(
                "answer_text_mismatch",
                f"{row_id} {question['slot']}: answer bracket {bracket!r} is not an ordering phrase for {relation}",
            )
    return None


def _validate_question(
    scene: dict,
    geometry_usable: bool,
    question: dict,
    row_id: str,
    problems: list[RenderedProblem],
) -> None:
    """Re-derive one slot's answer and collect every disagreement with the published question."""
    parts = question["answer_parts"]
    question_type = question["question_type"]
    slot = question["slot"]
    if not parts or question_type not in _QUESTION_TYPES or not geometry_usable:
        return
    try:
        derived = recompute_answer(scene, question_type, parts)
    except ContractError as exc:
        problems.append(RenderedProblem("answer_parts_invalid", f"{row_id} {slot}: {exc}"))
        return
    if question_type == "both_axes":
        for part, item in zip(parts, derived["items"], strict=True):
            if part["relation"] != item["value"]:
                problems.append(
                    RenderedProblem(
                        "relation_geometry_mismatch",
                        f"{row_id} {slot}: part says {part['relation']} but the geometry says {item['value']}",
                    )
                )
            if part["chain"] != item["chain"]:
                problems.append(
                    RenderedProblem(
                        "relation_geometry_mismatch",
                        f"{row_id} {slot}: part chain {part['chain']} is not the arrow order {item['chain']}",
                    )
                )
    elif question_type in _RELATION_TYPES:
        part = parts[0]
        if part["relation"] != derived["value"]:
            problems.append(
                RenderedProblem(
                    "relation_geometry_mismatch",
                    f"{row_id} {slot}: part says {part['relation']} but the geometry says {derived['value']}",
                )
            )
        if part["chain"] != derived["chain"]:
            problems.append(
                RenderedProblem(
                    "relation_geometry_mismatch",
                    f"{row_id} {slot}: part chain {part['chain']} is not the arrow order {derived['chain']}",
                )
            )
    else:
        if parts[0]["chain"] != derived["chain"]:
            problems.append(
                RenderedProblem(
                    "ordering_geometry_mismatch",
                    f"{row_id} {slot}: chain {parts[0]['chain']} is not the {parts[0]['relation']} order "
                    f"{derived['chain']}",
                )
            )
        membership = _ordering_membership_problem(scene, question, row_id)
        if membership is not None:
            problems.append(membership)
    text_problem = _answer_text_problem(scene, question, row_id)
    if text_problem is not None:
        problems.append(text_problem)


def _read_question(row: dict, slot: str, row_id: str, problems: list[RenderedProblem]) -> dict:
    """Parse one question slot; structural problems are collected and a missing parts list is left empty."""
    question_th = _text(row.get(f"question_{slot}"))
    answer_th = _text(row.get(f"answer_{slot}"))
    reasoning_th = _text(row.get(f"reasoning_{slot}"))
    question_type = row.get(f"type_{slot}")
    if not isinstance(question_type, str):
        question_type = ""
    for field, value in (
        ("question_th", question_th),
        ("answer_th", answer_th),
        ("reasoning_th", reasoning_th),
    ):
        if not _has_thai(value):
            problems.append(
                RenderedProblem(
                    "thai_text_missing",
                    f"{row_id} {slot}: {field} is empty or contains no Thai codepoint",
                )
            )
    if question_type not in _QUESTION_TYPES:
        problems.append(
            RenderedProblem("unknown_question_type", f"{row_id} {slot}: question type {question_type!r} is unknown")
        )
    try:
        parts = parse_answer_parts(row.get(f"answer_parts_{slot}"))
    except ContractError as exc:
        problems.append(RenderedProblem("answer_parts_invalid", f"{row_id} {slot}: {exc}"))
        parts = []
    return {
        "slot": slot,
        "question_th": question_th,
        "answer_th": answer_th,
        "reasoning_th": reasoning_th,
        "question_type": question_type,
        "answer_parts": parts,
    }


# --- Record reading --------------------------------------------------------------------------------------


def _read_row(row: dict, filename_split: str | None) -> RenderedRecord:
    """Validate one published row and return it with every data problem collected."""
    problems: list[RenderedProblem] = []
    row_id = _text(row.get("id"))
    level = _text(row.get("level"))
    if level not in LEVELS:
        problems.append(RenderedProblem("unknown_level", f"{row_id or '<empty>'}: level {level!r} is unknown"))
    n_objects = row.get("n_objects")
    if not isinstance(n_objects, int) or isinstance(n_objects, bool):
        problems.append(RenderedProblem("invalid_n_objects", f"{row_id}: n_objects is {n_objects!r}"))
        n_objects = 0
    instruction = _text(row.get("instruction"))
    scene, geometry_usable = _read_scene(row.get("scene"), row_id, level, n_objects, problems)
    image_bytes, width, height = _read_image(row.get("image"), scene, row_id, problems)
    problems.extend(_separation_problems(scene, row_id))
    index = _index_from_id(row_id, level, problems)
    split, source_split = _record_split(index, filename_split, problems, row_id)
    questions = [_read_question(row, slot, row_id, problems) for slot in ("easy", "hard")]
    for question in questions:
        _validate_question(scene, geometry_usable, question, row_id, problems)
    return RenderedRecord(
        source_image_id=row_id,
        split=split,
        source_split=source_split,
        image_bytes=image_bytes,
        image_format=_IMAGE_FORMAT,
        width=width,
        height=height,
        level=level,
        n_objects=n_objects,
        instruction=instruction,
        scene=scene,
        questions=questions,
        problems=problems,
    )


def read_rendered_shard(path: str | Path, *, split_hint: str | None = None) -> Iterator[RenderedRecord]:
    """Stream one published rendered Parquet shard as records with their validation problems.

    ``split_hint`` overrides the split named by the file; otherwise ``train``/``validation``/``test`` is read
    from the shard name and checked against the scene-index rule. Data problems never raise; the PyArrow
    shard is read in batches so the image column is never materialised for the whole file.
    """
    filename_split = _resolve_split_hint(split_hint) if split_hint is not None else _split_from_filename(path)
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=_BATCH_SIZE):
        for row in batch.to_pylist():
            yield _read_row(row, filename_split)


# --- Unified row mapping ---------------------------------------------------------------------------------


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _image_id(record: RenderedRecord) -> str:
    return namespaced_image_id(SOURCE_RENDERED, record.source_image_id)


def _scene_group_id(record: RenderedRecord) -> str:
    return namespaced_scene_group_id(SOURCE_RENDERED, record.source_image_id)


def _image_provenance(record: RenderedRecord) -> dict:
    return {
        "source_repo": SOURCE_REPO,
        "source_revision": SOURCE_REVISION,
        "source_dataset": _SOURCE_METADATA_DATASET,
        "source_image_id": record.source_image_id,
        "unified_schema_version": UNIFIED_SCHEMA_VERSION,
    }


def _answer_entities(scene: dict, question_type: str, derived: dict) -> dict:
    """The question-local object resolution: a relation pair, an ordered item list, or a both_axes pair."""
    objects = _scene_objects(scene)
    if question_type in _RELATION_TYPES or question_type == "both_axes":
        return {
            "subject": entity(f"obj:{derived['subject']}", objects[derived["subject"]]["ref_th"]),
            "reference": entity(f"obj:{derived['reference']}", objects[derived["reference"]]["ref_th"]),
        }
    return {"items": [entity(f"obj:{index}", objects[index]["ref_th"]) for index in derived["chain"]]}


def _symbolic_answer(scene: dict, question_type: str, parts: list[dict], derived: dict) -> dict:
    objects = _scene_objects(scene)
    if question_type == "both_axes":
        items = [
            entity(f"{item['frame']}:{item['value']}", _THAI_DIRECTION_LABEL[item["value"]])
            for item in derived["items"]
        ]
        return set_answer(items, frame="mixed")
    if question_type in _RELATION_TYPES:
        return direction_answer(
            derived["value"],
            frame=derived["frame"],
            axis=derived["axis"],
            subject=entity(f"obj:{derived['subject']}", objects[derived["subject"]]["ref_th"]),
            reference=entity(f"obj:{derived['reference']}", objects[derived["reference"]]["ref_th"]),
        )
    return ordered_answer(
        [entity(f"obj:{index}", objects[index]["ref_th"]) for index in derived["chain"]],
        frame=derived["frame"],
        axis=derived["axis"],
        direction=parts[0]["relation"],
    )


def _number(value: float) -> str:
    return f"{value:.10g}"


def _relation_comparison_text(scene: dict, derived: dict) -> str:
    if derived["axis"] == "x":
        subject_value, reference_value = _pixel_x(scene, derived["subject"]), _pixel_x(scene, derived["reference"])
        comparison = "<" if derived["value"] == "left" else ">"
        return f"image x {_number(subject_value)} {comparison} {_number(reference_value)} -> {derived['value']}"
    subject_value, reference_value = _depth(scene, derived["subject"]), _depth(scene, derived["reference"])
    comparison = "<" if derived["value"] == "front" else ">"
    return f"depth {_number(subject_value)} {comparison} {_number(reference_value)} -> {derived['value']}"


def _reasoning_program_text(scene: dict, question_type: str, parts: list[dict], derived: dict) -> str:
    if question_type in _RELATION_TYPES:
        comparison = _relation_comparison_text(scene, derived)
        return f"{question_type} chain={derived['chain']}: {comparison}"
    if question_type in _ORDERING_TYPES:
        direction = "ascending" if parts[0]["relation"] in _ASCENDING_ORDERS else "descending"
        axis = "image x" if derived["axis"] == "x" else "depth"
        return f"{question_type} chain={derived['chain']}: {axis} {direction} -> {parts[0]['relation']}"
    comparisons = []
    for item in derived["items"]:
        comparisons.append(_relation_comparison_text(scene, {**derived, **item}))
    return f"both_axes pair={derived['chain']}: " + "; ".join(comparisons)


def _reasoning_program(question_type: str, parts: list[dict], derived: dict, answer: dict) -> dict:
    program: dict[str, Any] = {
        "kind": question_type,
        "frame": derived["frame"],
        "axis": None,
        "chain": derived["chain"],
        "answer": answer,
    }
    if question_type == "both_axes":
        program["relations"] = [part["relation"] for part in parts]
        program["subject"] = derived["subject"]
        program["reference"] = derived["reference"]
        program["parts"] = derived["items"]
    elif question_type in _RELATION_TYPES:
        program["axis"] = derived["axis"]
        program["relation"] = parts[0]["relation"]
        program["subject"] = derived["subject"]
        program["reference"] = derived["reference"]
    else:
        program["axis"] = derived["axis"]
        program["relation"] = parts[0]["relation"]
    return program


def _reasoning_operations(question_type: str, relation: str) -> list[str]:
    if question_type == "pair_lr":
        return ["locate", "compare_x"]
    if question_type == "pair_fb":
        return ["locate", "compare_depth"]
    if question_type == "two_hop":
        compare = "compare_x" if relation in _LEFT_RIGHT else "compare_depth"
        return ["locate_by_description", compare]
    if question_type in _ORDERING_TYPES:
        order = "order_x" if relation in _HORIZONTAL_ORDERS else "order_depth"
        return ["locate", order]
    return ["locate", "compare_x", "compare_depth"]


def _spatial_skills(question_type: str, relation: str) -> list[str]:
    if question_type == "pair_lr":
        return ["direction_left_right"]
    if question_type == "pair_fb":
        return ["depth_front_behind"]
    if question_type == "two_hop":
        skill = "direction_left_right" if relation in _LEFT_RIGHT else "depth_front_behind"
        return ["reference_resolution", skill]
    ordering_skill = "ordering_horizontal" if relation in _HORIZONTAL_ORDERS else "ordering_depth"
    if question_type == "order_all":
        return ["global_ordering", ordering_skill]
    if question_type == "order_subset":
        return ["subset_ordering", ordering_skill]
    return ["two_axis_comparison", "direction_left_right", "depth_front_behind"]


def _structural_constraints(question_type: str, chain_length: int) -> int:
    fixed = _STRUCTURAL_CONSTRAINTS.get(question_type)
    return fixed if fixed is not None else chain_length - 1


def build_image_row(record: RenderedRecord) -> dict[str, Any]:
    """The unified image row for one rendered record: one encoded image, its hashes, licence and provenance."""
    image_id = _image_id(record)
    provenance = _image_provenance(record)
    return {
        "image_id": image_id,
        "source": SOURCE_RENDERED,
        "source_image_id": record.source_image_id,
        "domain": "rendered",
        "scene_group_id": _scene_group_id(record),
        "split": record.split,
        "source_split": record.source_split,
        "sha256": hashlib.sha256(record.image_bytes).hexdigest(),
        "width": record.width,
        "height": record.height,
        "image_format": record.image_format,
        "dhash": dhash_hex(record.image_bytes),
        **_LICENCE,
        "image": {"bytes": record.image_bytes, "path": ""},
        "provenance_json": _canonical_json(provenance),
        "source_metadata_json": _canonical_json(
            {"level": record.level, "n_objects": record.n_objects, "scene_index": record.scene.get("index")}
        ),
    }


def _build_qa_row(record: RenderedRecord, question: dict) -> dict[str, Any]:
    """The unified QA row for one rendered question slot; geometry decides the symbolic answer."""
    slot = question["slot"]
    question_type = question["question_type"]
    parts = question["answer_parts"]
    if question_type not in _QUESTION_TYPES:
        raise ContractError(f"rendered record {record.source_image_id}:{slot} has unknown type {question_type!r}")
    if not parts:
        raise ContractError(f"rendered record {record.source_image_id}:{slot} has no parseable answer parts")
    derived = recompute_answer(record.scene, question_type, parts)
    relation = parts[0]["relation"]
    answer = _symbolic_answer(record.scene, question_type, parts, derived)
    band, score = _STRUCTURAL_BAND_SCORE[question_type]
    provenance = {
        "source_repo": SOURCE_REPO,
        "source_revision": SOURCE_REVISION,
        "source_image_id": record.source_image_id,
        "source_question_id": f"{record.source_image_id}:{slot}",
        "source_dataset": _SOURCE_METADATA_DATASET,
    }
    source_metadata = {
        "level": record.level,
        "n_objects": record.n_objects,
        "question_type": question_type,
        "answer_parts": parts,
        "instruction": record.instruction,
    }
    return {
        "question_id": namespaced_question_id(SOURCE_RENDERED, f"{record.source_image_id}:{slot}"),
        "image_id": _image_id(record),
        "source": SOURCE_RENDERED,
        "domain": "rendered",
        "scene_group_id": _scene_group_id(record),
        "split": record.split,
        "source_split": record.source_split,
        "task_type": _TASK_TYPES[question_type],
        "answer_type": _ANSWER_TYPES[question_type],
        "reference_frame": derived["frame"],
        "question_th": question["question_th"],
        "answer_th": question["answer_th"],
        "instruction_th": record.instruction,
        "answer_symbolic": answer_json(answer),
        "answer_entities_json": entities_json(_answer_entities(record.scene, question_type, derived)),
        "reasoning_trace_th": question["reasoning_th"],
        "reasoning_program": _canonical_json(_reasoning_program(question_type, parts, derived, answer)),
        "reasoning_program_text": _reasoning_program_text(record.scene, question_type, parts, derived),
        "reasoning_operations_json": _canonical_json(_reasoning_operations(question_type, relation)),
        "spatial_skills_json": _canonical_json(_spatial_skills(question_type, relation)),
        "structural_difficulty": band,
        "structural_constraints": _structural_constraints(question_type, len(derived["chain"])),
        "structural_score": score,
        "empirical_difficulty": None,
        "ground_truth_method": "deterministic_scene_geometry",
        "confidence_tier": "exact",
        "quality_tags_json": _canonical_json(["deterministic_geometry", f"scene_level:{record.level}"]),
        "provenance_json": _canonical_json(provenance),
        "source_metadata_json": _canonical_json(source_metadata),
    }


def build_qa_rows(record: RenderedRecord) -> list[dict[str, Any]]:
    """The unified QA rows for a rendered record: one per question slot, easy then hard.

    A record that already carries problems is quarantined by the build, which may call this before reading
    the problems; a slot whose source data cannot be re-derived is then left out instead of crashing the
    build. A problem-free record that cannot build raises, because that is an adapter contract violation.
    """
    rows: list[dict[str, Any]] = []
    for question in record.questions:
        try:
            rows.append(_build_qa_row(record, question))
        except ContractError:
            if not record.problems:
                raise
    return rows


def build_scene_row(record: RenderedRecord) -> dict[str, Any]:
    """The unified scene row for one rendered record: the canonical full scene plus its sub-objects."""
    scene = record.scene
    return {
        "scene_id": namespaced_image_id(SOURCE_RENDERED, f"{record.source_image_id}:scene"),
        "image_id": _image_id(record),
        "source": SOURCE_RENDERED,
        "scene_group_id": _scene_group_id(record),
        "camera_json": _canonical_json(scene.get("camera")),
        "environment_json": _canonical_json(scene.get("environment")),
        "objects_json": _canonical_json(scene.get("objects")),
        "geometry_calibrated": True,
        "scene_json": _canonical_json(scene),
        "provenance_json": _canonical_json(_image_provenance(record)),
    }


def dhash_hex(image_bytes: bytes, *, size: int = 8) -> str:
    """Difference hash of an encoded image: ``size*size`` horizontal-gradient bits as hex.

    The bit layout matches ``thai_spatial.data.filtering.validation.dhash64`` for the default size, so a
    rendered image's hash is comparable with the real-image partition's.
    """
    with Image.open(io.BytesIO(image_bytes)) as image:
        resized = image.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
        pixels = list(resized.tobytes())
    bits = 0
    for row in range(size):
        offset = row * (size + 1)
        for column in range(size):
            bits = (bits << 1) | (1 if pixels[offset + column] > pixels[offset + column + 1] else 0)
    return f"{bits:0{size * size // 4}x}"
