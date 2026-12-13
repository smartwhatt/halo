"""Deterministic geometric cross-checks for VLM-generated questions.

Exact geometry (rendered scenes supplied by the teammate pipeline) is authoritative:
a checked-and-failed cross-check rejects the question regardless of VLM agreement.
Detector annotations on real photographs are advisory evidence only: a mismatch is
recorded but does not reject on its own.

A cross-check needs the question's `grounded_labels` and an available scene graph.
Only label, count and (bbox/depth-supported) ordered answers can be checked; boolean
and direction answers need relation endpoints the contract does not carry, so they
report unchecked rather than a false pass.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from ..schemas import AnswerType, ReferenceFrame, SceneGraph, SceneObject
from ..thai_labels import thai_label
from .contracts import VlmQuestion

#: Detector confidence a real-photo cross-check requires before trusting an object.
AUXILIARY_OBJECT_CONFIDENCE = 0.35
#: Relation confidence a real-photo cross-check requires before trusting a relation.
AUXILIARY_RELATION_CONFIDENCE = 0.40

Authority = Literal["exact", "auxiliary"]


@dataclass(kw_only=True)
class CrossCheckResult:
    """Outcome of one deterministic cross-check; `passed` is None when unchecked."""

    checked: bool
    passed: bool | None
    authority: Authority | None
    reason: str
    details: dict[str, object] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return self.checked and self.passed is False


def _object_surfaces(scene_object: SceneObject) -> set[str]:
    """Every surface a grounded label may legitimately use for one object."""
    candidates = {
        scene_object.label.strip().lower(),
        scene_object.label_th.strip().lower(),
        *(alias.strip().lower() for alias in scene_object.aliases),
    }
    mapped = thai_label(scene_object.label)
    if mapped:
        candidates.add(mapped.lower())
    return {candidate for candidate in candidates if candidate}


def _thai_surfaces(objects: list[SceneObject]) -> dict[str, str]:
    """Map every plausible surface of a scene object to its object id."""
    surfaces: dict[str, str] = {}
    for scene_object in objects:
        candidates = {
            scene_object.label.strip().lower(),
            scene_object.label_th.strip().lower(),
            *(alias.strip().lower() for alias in scene_object.aliases),
        }
        mapped = thai_label(scene_object.label)
        if mapped:
            candidates.add(mapped.lower())
        for surface in candidates:
            if surface:
                surfaces.setdefault(surface, scene_object.object_id)
    return surfaces


def _allowed_objects(scene_graph: SceneGraph, authority: Authority) -> list[SceneObject]:
    if authority == "exact":
        return list(scene_graph.objects)
    return [obj for obj in scene_graph.objects if obj.confidence >= AUXILIARY_OBJECT_CONFIDENCE]


def _match_grounded(grounded_labels: list[str], surfaces: Mapping[str, str]) -> tuple[list[str], list[str]]:
    """Return (matched object ids, unmatched grounded labels), deduplicated in order."""
    ids: list[str] = []
    unmatched: list[str] = []
    for label in grounded_labels:
        object_id = surfaces.get(label.strip().lower())
        if object_id is None:
            unmatched.append(label)
        elif object_id not in ids:
            ids.append(object_id)
    return ids, unmatched


def _ordered_by_geometry(
    scene_graph: SceneGraph, object_ids: list[str], objects: Mapping[str, SceneObject]
) -> list[str] | None:
    """Order matched objects left-to-right or near-to-far from explicit geometry."""
    positions: dict[str, float] = {}
    for object_id in object_ids:
        scene_object = objects[object_id]
        if scene_object.depth is not None and scene_object.depth.relative_depth is not None:
            positions[object_id] = float(scene_object.depth.relative_depth)
    if len(positions) == len(object_ids):
        return sorted(object_ids, key=lambda object_id: positions[object_id])
    bbox_positions = {
        object_id: (objects[object_id].bbox[0] + objects[object_id].bbox[2]) / 2.0 for object_id in object_ids
    }
    if len(bbox_positions) == len(object_ids):
        return sorted(object_ids, key=lambda object_id: bbox_positions[object_id])
    return None


def crosscheck_question(
    question: VlmQuestion,
    scene_graph: SceneGraph | None,
    *,
    authority: Authority,
) -> CrossCheckResult:
    """Cross-check one question against annotations; `authority` sets the trust level."""
    if scene_graph is None:
        return CrossCheckResult(checked=False, passed=None, authority=None, reason="no scene graph available")
    objects = {scene_object.object_id: scene_object for scene_object in _allowed_objects(scene_graph, authority)}
    surfaces = _thai_surfaces(list(objects.values()))
    matched_ids, unmatched = _match_grounded(question.grounded_labels, surfaces)
    if not question.grounded_labels:
        return CrossCheckResult(
            checked=False,
            passed=None,
            authority=authority,
            reason="question carries no grounded_labels, so annotations cannot verify it",
        )
    if unmatched:
        return CrossCheckResult(
            checked=True,
            passed=False,
            authority=authority,
            reason=f"grounded label(s) {unmatched} are not present in the annotations",
            details={"unmatched": unmatched},
        )
    answer = question.answer_symbolic
    if answer.type is AnswerType.LABEL:
        answer_surface = str(answer.value).strip().lower() if answer.value is not None else ""
        passed = answer_surface in surfaces and surfaces.get(answer_surface) in set(matched_ids)
        return CrossCheckResult(
            checked=True,
            passed=passed,
            authority=authority,
            reason="answer label is present in the annotations" if passed else "answer label not in annotations",
            details={"matched_objects": matched_ids},
        )
    if answer.type is AnswerType.COUNT:
        label_key = question.grounded_labels[0].strip().lower()
        count = sum(1 for scene_object in objects.values() if label_key in _object_surfaces(scene_object))
        if len(set(question.grounded_labels)) > 1:
            return CrossCheckResult(
                checked=False,
                passed=None,
                authority=authority,
                reason="count over multiple label types is not cross-checkable",
            )
        passed = isinstance(answer.value, int) and answer.value == count
        return CrossCheckResult(
            checked=True,
            passed=passed,
            authority=authority,
            reason=(
                f"annotations contain {count} object(s) for {question.grounded_labels[0]!r}; answer is {answer.value}"
            ),
            details={"annotation_count": count},
        )
    if answer.type is AnswerType.ORDERED and isinstance(answer.value, list):
        operation = " ".join(question.spatial_operations).lower()
        if not any(word in operation for word in ("left", "right", "order", "depth", "near", "far")):
            return CrossCheckResult(
                checked=False,
                passed=None,
                authority=authority,
                reason="ordered answer without a verifiable ordering operation",
            )
        ordered = _ordered_by_geometry(scene_graph, matched_ids, objects)
        if ordered is None or len(ordered) < 2:
            return CrossCheckResult(
                checked=False, passed=None, authority=authority, reason="ordering geometry is incomplete"
            )
        expected = []
        lookup = {scene_object.label_th.strip().lower(): scene_object.object_id for scene_object in objects.values()}
        lookup.update(
            {scene_object.label.strip().lower(): scene_object.object_id for scene_object in objects.values()}
        )
        for item in answer.value:
            object_id = lookup.get(str(item).strip().lower())
            if object_id is None:
                return CrossCheckResult(
                    checked=False, passed=None, authority=authority, reason=f"ordered item {item!r} is unmapped"
                )
            expected.append(object_id)
        passed = expected == ordered
        return CrossCheckResult(
            checked=True,
            passed=passed,
            authority=authority,
            reason="annotation geometry reproduces the answer order" if passed else "annotation order differs",
            details={"annotation_order": ordered},
        )
    if question.reference_frame is ReferenceFrame.IMAGE:
        return CrossCheckResult(
            checked=False,
            passed=None,
            authority=authority,
            reason=(
                f"{answer.type.value} answers have no relation endpoints in the contract, "
                "so annotations cannot verify them"
            ),
        )
    return CrossCheckResult(
        checked=False,
        passed=None,
        authority=authority,
        reason=f"{answer.type.value} answers are not cross-checkable from labels",
    )
