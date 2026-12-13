"""Spatial predicates over scene-graph objects.

Each predicate is a pure function of the two objects' geometry. It returns
`None` when the evidence needed is absent (relative depth, a person's facing
direction) and otherwise a `RelationEvidence` whose `holds` flag is tri-state
compatible: the program engine treats `None` as unknown, so a negation never
turns missing evidence into a false claim.

Left/right and above/below are defined on the image plane (viewer frame).
Front/behind and occlusion require annotated relative depth; metric distances
are never inferred from an uncalibrated real image.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

from ..schemas import RelationType, SceneObject

#: How a predicate's answer is framed: image plane, scene/camera depth, or another object.
RELATION_FRAMES: dict[RelationType, str] = {
    RelationType.LEFT_OF: "image",
    RelationType.RIGHT_OF: "image",
    RelationType.ABOVE: "image",
    RelationType.BELOW: "image",
    RelationType.HORIZONTALLY_ALIGNED: "image",
    RelationType.VERTICALLY_ALIGNED: "image",
    RelationType.IN_FRONT_OF: "scene",
    RelationType.BEHIND: "scene",
    RelationType.SAME_DEPTH_LAYER: "scene",
    RelationType.INSIDE: "image",
    RelationType.CONTAINS: "image",
    RelationType.NEAR: "image",
    RelationType.FAR_FROM: "image",
    RelationType.TOUCHING: "image",
    RelationType.OCCLUDES: "scene",
    RelationType.OCCLUDED_BY: "scene",
    RelationType.LARGER_THAN: "image",
    RelationType.SMALLER_THAN: "image",
    RelationType.ON_PERSONS_LEFT: "object",
    RelationType.ON_PERSONS_RIGHT: "object",
    RelationType.IN_FRONT_OF_PERSON: "object",
    RelationType.BEHIND_PERSON: "object",
}

#: Predicates whose truth is symmetric in the two endpoints.
SYMMETRIC_RELATIONS: frozenset[RelationType] = frozenset(
    {
        RelationType.HORIZONTALLY_ALIGNED,
        RelationType.VERTICALLY_ALIGNED,
        RelationType.SAME_DEPTH_LAYER,
        RelationType.NEAR,
        RelationType.FAR_FROM,
        RelationType.TOUCHING,
    }
)

_INVERSE: dict[RelationType, RelationType] = {
    RelationType.LEFT_OF: RelationType.RIGHT_OF,
    RelationType.RIGHT_OF: RelationType.LEFT_OF,
    RelationType.ABOVE: RelationType.BELOW,
    RelationType.BELOW: RelationType.ABOVE,
    RelationType.IN_FRONT_OF: RelationType.BEHIND,
    RelationType.BEHIND: RelationType.IN_FRONT_OF,
    RelationType.INSIDE: RelationType.CONTAINS,
    RelationType.CONTAINS: RelationType.INSIDE,
    RelationType.OCCLUDES: RelationType.OCCLUDED_BY,
    RelationType.OCCLUDED_BY: RelationType.OCCLUDES,
    RelationType.LARGER_THAN: RelationType.SMALLER_THAN,
    RelationType.SMALLER_THAN: RelationType.LARGER_THAN,
    RelationType.ON_PERSONS_LEFT: RelationType.ON_PERSONS_RIGHT,
    RelationType.ON_PERSONS_RIGHT: RelationType.ON_PERSONS_LEFT,
    RelationType.IN_FRONT_OF_PERSON: RelationType.BEHIND_PERSON,
    RelationType.BEHIND_PERSON: RelationType.IN_FRONT_OF_PERSON,
}


def inverse_relation(predicate: RelationType) -> RelationType:
    """Return the predicate with the two endpoints swapped."""
    if predicate in SYMMETRIC_RELATIONS:
        return predicate
    return _INVERSE[predicate]


@dataclass(frozen=True)
class RelationThresholds:
    """Tunable geometry thresholds. Defaults are deliberately conservative."""

    left_right_min_center_delta: float = 0.03
    above_below_min_center_delta: float = 0.03
    alignment_tolerance: float = 0.03
    near_max_center_distance: float = 0.35
    near_max_gap: float = 0.05
    far_min_center_distance: float = 0.60
    far_min_gap: float = 0.10
    touching_max_gap: float = 0.01
    containment_min_ratio: float = 0.90
    occlusion_min_overlap_ratio: float = 0.20
    size_min_area_ratio: float = 1.25
    depth_min_gap: float = 0.08
    perspective_min_orientation_confidence: float = 0.60

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> RelationThresholds:
        """Build thresholds from a config mapping, refusing an unknown key."""
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ValueError(f"unknown relation threshold(s): {unknown}")
        return cls(**mapping)


@dataclass(frozen=True)
class RelationEvidence:
    """The outcome of one predicate over one ordered object pair."""

    predicate: RelationType
    subject_id: str
    object_id: str
    holds: bool
    confidence: float
    frame: str
    reason: str


def bbox_center(bbox: list[float]) -> tuple[float, float]:
    """Return the normalized center of [x1, y1, x2, y2]."""
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def bbox_width(bbox: list[float]) -> float:
    return bbox[2] - bbox[0]


def bbox_height(bbox: list[float]) -> float:
    return bbox[3] - bbox[1]


def bbox_area(bbox: list[float]) -> float:
    """Return the normalized area of a bounding box."""
    return max(0.0, bbox_width(bbox)) * max(0.0, bbox_height(bbox))


def bbox_intersection_area(first: list[float], second: list[float]) -> float:
    """Normalized area shared by the two boxes."""
    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    return width * height


def bbox_gap(first: list[float], second: list[float]) -> float:
    """Euclidean gap between two boxes; 0.0 when they overlap."""
    horizontal = max(0.0, max(first[0], second[0]) - min(first[2], second[2]))
    vertical = max(0.0, max(first[1], second[1]) - min(first[3], second[3]))
    return math.hypot(horizontal, vertical)


def containment_ratio(inner: list[float], outer: list[float]) -> float:
    """Fraction of `inner`'s area that lies inside `outer`."""
    inner_area = bbox_area(inner)
    if inner_area <= 0.0:
        return 0.0
    return min(1.0, bbox_intersection_area(inner, outer) / inner_area)


def overlap_ratio(first: list[float], second: list[float]) -> float:
    """Intersection over the smaller box's area; 0.0 when either box is empty."""
    smaller = min(bbox_area(first), bbox_area(second))
    if smaller <= 0.0:
        return 0.0
    return min(1.0, bbox_intersection_area(first, second) / smaller)


def center_distance(first: list[float], second: list[float]) -> float:
    """Euclidean distance between box centers in normalized image coordinates."""
    (ax, ay), (bx, by) = bbox_center(first), bbox_center(second)
    return math.hypot(ax - bx, ay - by)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _pair_confidence(subject: SceneObject, other: SceneObject) -> float:
    return min(subject.confidence, other.confidence)


def _signed_confidence(base: float, signed_margin: float, saturation: float) -> float:
    """Confidence in a signed geometry margin: 0.5*base at zero, base at saturation.

    A near-zero margin is genuinely ambiguous, so its confidence stays low no
    matter which side of a threshold it fell on.
    """
    strength = _clamp(abs(signed_margin) / saturation) if saturation > 0.0 else 1.0
    return _clamp(base * (0.5 + 0.5 * strength))


def _attribute(scene_object: SceneObject, name: str) -> tuple[str | None, float]:
    """Return an attribute value and its confidence, or (None, 0.0)."""
    for attribute in scene_object.attributes:
        if attribute.name == name:
            return attribute.value, attribute.confidence
    return None, 0.0


def _depth_pair(subject: SceneObject, other: SceneObject) -> tuple[float, float, float] | None:
    """Return (subject_depth, other_depth, confidence) or None when either depth is missing."""
    if subject.depth is None or other.depth is None:
        return None
    return (
        subject.depth.relative_depth,
        other.depth.relative_depth,
        min(subject.depth.confidence, other.depth.confidence),
    )


def _result(
    predicate: RelationType,
    subject: SceneObject,
    other: SceneObject,
    holds: bool,
    confidence: float,
    reason: str,
) -> RelationEvidence:
    return RelationEvidence(
        predicate=predicate,
        subject_id=subject.object_id,
        object_id=other.object_id,
        holds=holds,
        confidence=_clamp(confidence),
        frame=RELATION_FRAMES[predicate],
        reason=reason,
    )


def _evaluate_image_axis(
    predicate: RelationType,
    subject: SceneObject,
    other: SceneObject,
    delta: float,
    tolerance: float,
) -> RelationEvidence:
    base = _pair_confidence(subject, other)
    return _result(
        predicate,
        subject,
        other,
        holds=delta >= tolerance,
        confidence=_signed_confidence(base, delta, tolerance * 4.0),
        reason=f"margin {delta:.3f} against threshold {tolerance:.3f}",
    )


def _evaluate_alignment(
    predicate: RelationType, subject: SceneObject, other: SceneObject, delta: float, tolerance: float
) -> RelationEvidence:
    base = _pair_confidence(subject, other)
    return _result(
        predicate,
        subject,
        other,
        holds=abs(delta) <= tolerance,
        confidence=_signed_confidence(base, tolerance - abs(delta), tolerance * 3.0),
        reason=f"axis offset {abs(delta):.3f} against tolerance {tolerance:.3f}",
    )


def _evaluate_left_of(subject: SceneObject, other: SceneObject, t: RelationThresholds) -> RelationEvidence:
    return _evaluate_image_axis(
        RelationType.LEFT_OF, subject, other, other.center[0] - subject.center[0], t.left_right_min_center_delta
    )


def _evaluate_right_of(subject: SceneObject, other: SceneObject, t: RelationThresholds) -> RelationEvidence:
    return _evaluate_image_axis(
        RelationType.RIGHT_OF, subject, other, subject.center[0] - other.center[0], t.left_right_min_center_delta
    )


def _evaluate_above(subject: SceneObject, other: SceneObject, t: RelationThresholds) -> RelationEvidence:
    return _evaluate_image_axis(
        RelationType.ABOVE, subject, other, other.center[1] - subject.center[1], t.above_below_min_center_delta
    )


def _evaluate_below(subject: SceneObject, other: SceneObject, t: RelationThresholds) -> RelationEvidence:
    return _evaluate_image_axis(
        RelationType.BELOW, subject, other, subject.center[1] - other.center[1], t.above_below_min_center_delta
    )


def _evaluate_horizontally_aligned(
    subject: SceneObject, other: SceneObject, t: RelationThresholds
) -> RelationEvidence:
    return _evaluate_alignment(
        RelationType.HORIZONTALLY_ALIGNED,
        subject,
        other,
        subject.center[1] - other.center[1],
        t.alignment_tolerance,
    )


def _evaluate_vertically_aligned(subject: SceneObject, other: SceneObject, t: RelationThresholds) -> RelationEvidence:
    return _evaluate_alignment(
        RelationType.VERTICALLY_ALIGNED,
        subject,
        other,
        subject.center[0] - other.center[0],
        t.alignment_tolerance,
    )


def _evaluate_depth_axis(
    predicate: RelationType,
    subject: SceneObject,
    other: SceneObject,
    thresholds: RelationThresholds,
    inverted: bool,
) -> RelationEvidence | None:
    pair = _depth_pair(subject, other)
    if pair is None:
        return None
    subject_depth, other_depth, depth_confidence = pair
    signed = (subject_depth - other_depth) if inverted else (other_depth - subject_depth)
    base = _pair_confidence(subject, other) * depth_confidence
    return _result(
        predicate,
        subject,
        other,
        holds=signed >= thresholds.depth_min_gap,
        confidence=_signed_confidence(base, signed, thresholds.depth_min_gap * 4.0),
        reason=f"relative depth margin {signed:.3f} against {thresholds.depth_min_gap:.3f}",
    )


def _evaluate_same_depth_layer(
    subject: SceneObject, other: SceneObject, t: RelationThresholds
) -> RelationEvidence | None:
    pair = _depth_pair(subject, other)
    if pair is None:
        return None
    subject_depth, other_depth, depth_confidence = pair
    same_layer = subject.depth.layer == other.depth.layer
    close = abs(subject_depth - other_depth) <= t.depth_min_gap
    base = _pair_confidence(subject, other) * depth_confidence
    return _result(
        RelationType.SAME_DEPTH_LAYER,
        subject,
        other,
        holds=same_layer and close,
        confidence=base if same_layer and close else base * 0.5,
        reason=f"layers {subject.depth.layer} and {other.depth.layer}",
    )


def _evaluate_containment(
    predicate: RelationType,
    subject: SceneObject,
    other: SceneObject,
    thresholds: RelationThresholds,
    reversed_boxes: bool,
) -> RelationEvidence:
    inner, outer = (other.bbox, subject.bbox) if reversed_boxes else (subject.bbox, other.bbox)
    ratio = containment_ratio(inner, outer)
    base = _pair_confidence(subject, other)
    return _result(
        predicate,
        subject,
        other,
        holds=ratio >= thresholds.containment_min_ratio,
        confidence=_signed_confidence(base, ratio - thresholds.containment_min_ratio, 1.0),
        reason=f"containment ratio {ratio:.3f}",
    )


def _evaluate_near(subject: SceneObject, other: SceneObject, t: RelationThresholds) -> RelationEvidence:
    distance_margin = t.near_max_center_distance - center_distance(subject.bbox, other.bbox)
    gap_margin = t.near_max_gap - bbox_gap(subject.bbox, other.bbox)
    margin = max(distance_margin, gap_margin)
    base = _pair_confidence(subject, other)
    return _result(
        RelationType.NEAR,
        subject,
        other,
        holds=margin >= 0.0,
        confidence=_signed_confidence(base, margin, t.near_max_center_distance),
        reason=f"near margin {margin:.3f}",
    )


def _evaluate_far_from(subject: SceneObject, other: SceneObject, t: RelationThresholds) -> RelationEvidence:
    distance_margin = center_distance(subject.bbox, other.bbox) - t.far_min_center_distance
    gap_margin = bbox_gap(subject.bbox, other.bbox) - t.far_min_gap
    margin = min(distance_margin, gap_margin)
    base = _pair_confidence(subject, other)
    return _result(
        RelationType.FAR_FROM,
        subject,
        other,
        holds=margin >= 0.0,
        confidence=_signed_confidence(base, margin, 1.0 - t.far_min_center_distance),
        reason=f"far margin {margin:.3f}",
    )


def _evaluate_touching(subject: SceneObject, other: SceneObject, t: RelationThresholds) -> RelationEvidence:
    gap = bbox_gap(subject.bbox, other.bbox)
    margin = t.touching_max_gap - gap
    base = _pair_confidence(subject, other)
    return _result(
        RelationType.TOUCHING,
        subject,
        other,
        holds=margin >= 0.0,
        confidence=_signed_confidence(base, margin, max(t.touching_max_gap, 0.01)),
        reason=f"box gap {gap:.3f}",
    )


def _evaluate_size(
    predicate: RelationType,
    subject: SceneObject,
    other: SceneObject,
    thresholds: RelationThresholds,
    inverted: bool,
) -> RelationEvidence:
    subject_area, other_area = bbox_area(subject.bbox), bbox_area(other.bbox)
    ratio = (other_area / subject_area) if inverted else (subject_area / other_area) if other_area > 0.0 else 0.0
    margin = ratio - thresholds.size_min_area_ratio
    base = _pair_confidence(subject, other)
    # Apparent size is only evidence of real size when the pair sits at a similar
    # depth; a depth difference shrinks the confidence instead of inventing 3D size.
    if (
        subject.depth is not None
        and other.depth is not None
        and abs(subject.depth.relative_depth - other.depth.relative_depth) > thresholds.depth_min_gap
    ):
        base *= 0.6
    return _result(
        predicate,
        subject,
        other,
        holds=margin >= 0.0,
        confidence=_signed_confidence(base, margin, thresholds.size_min_area_ratio),
        reason=f"apparent area ratio {ratio:.3f}",
    )


def _evaluate_occlusion(
    predicate: RelationType,
    subject: SceneObject,
    other: SceneObject,
    thresholds: RelationThresholds,
    inverted: bool,
) -> RelationEvidence | None:
    pair = _depth_pair(subject, other)
    if pair is None:
        return None
    _, _, depth_confidence = pair
    near_object, far_object = (other, subject) if inverted else (subject, other)
    overlap = overlap_ratio(far_object.bbox, near_object.bbox)
    depth_margin = far_object.depth.relative_depth - near_object.depth.relative_depth
    base = _pair_confidence(subject, other) * depth_confidence
    holds = overlap >= thresholds.occlusion_min_overlap_ratio and depth_margin >= thresholds.depth_min_gap
    confidence = base * min(
        _clamp(overlap / thresholds.occlusion_min_overlap_ratio),
        _clamp(depth_margin / (thresholds.depth_min_gap * 2.0)),
    )
    return _result(
        predicate,
        subject,
        other,
        holds=holds,
        confidence=confidence,
        reason=f"bbox overlap {overlap:.3f}, depth margin {depth_margin:.3f}",
    )


def _facing(scene_object: SceneObject) -> tuple[str, float] | None:
    """Return a person's facing direction ('toward_camera' or 'away_from_camera') and confidence."""
    value, confidence = _attribute(scene_object, "facing")
    if value in ("toward_camera", "away_from_camera"):
        return value, confidence
    return None


def _evaluate_persons_side(
    predicate: RelationType,
    subject: SceneObject,
    person: SceneObject,
    thresholds: RelationThresholds,
) -> RelationEvidence | None:
    facing = _facing(person)
    if facing is None or facing[1] < thresholds.perspective_min_orientation_confidence:
        return None
    direction, orientation_confidence = facing
    # Someone facing the camera has their left on the image's right.
    if direction == "toward_camera":
        margin = subject.center[0] - person.center[0]
    else:
        margin = person.center[0] - subject.center[0]
    if predicate is RelationType.ON_PERSONS_RIGHT:
        margin = -margin
    base = _pair_confidence(subject, person) * orientation_confidence
    return _result(
        predicate,
        subject,
        person,
        holds=margin >= thresholds.left_right_min_center_delta,
        confidence=_signed_confidence(
            base, margin - thresholds.left_right_min_center_delta, thresholds.left_right_min_center_delta * 4.0
        ),
        reason=f"person faces {direction}, horizontal margin {margin:.3f}",
    )


def _evaluate_person_depth(
    predicate: RelationType,
    subject: SceneObject,
    person: SceneObject,
    thresholds: RelationThresholds,
) -> RelationEvidence | None:
    facing = _facing(person)
    pair = _depth_pair(subject, person)
    if facing is None or facing[1] < thresholds.perspective_min_orientation_confidence or pair is None:
        return None
    direction, orientation_confidence = facing
    subject_depth, person_depth, depth_confidence = pair
    in_front_margin = person_depth - subject_depth if direction == "toward_camera" else subject_depth - person_depth
    margin = -in_front_margin if predicate is RelationType.BEHIND_PERSON else in_front_margin
    base = _pair_confidence(subject, person) * orientation_confidence * depth_confidence
    return _result(
        predicate,
        subject,
        person,
        holds=margin >= thresholds.depth_min_gap,
        confidence=_signed_confidence(base, margin - thresholds.depth_min_gap, thresholds.depth_min_gap * 4.0),
        reason=f"person faces {direction}, depth margin {margin:.3f}",
    )


_EVALUATORS: dict[RelationType, Any] = {
    RelationType.LEFT_OF: _evaluate_left_of,
    RelationType.RIGHT_OF: _evaluate_right_of,
    RelationType.ABOVE: _evaluate_above,
    RelationType.BELOW: _evaluate_below,
    RelationType.HORIZONTALLY_ALIGNED: _evaluate_horizontally_aligned,
    RelationType.VERTICALLY_ALIGNED: _evaluate_vertically_aligned,
    RelationType.IN_FRONT_OF: lambda s, o, t: _evaluate_depth_axis(RelationType.IN_FRONT_OF, s, o, t, inverted=False),
    RelationType.BEHIND: lambda s, o, t: _evaluate_depth_axis(RelationType.BEHIND, s, o, t, inverted=True),
    RelationType.SAME_DEPTH_LAYER: _evaluate_same_depth_layer,
    RelationType.INSIDE: lambda s, o, t: _evaluate_containment(RelationType.INSIDE, s, o, t, reversed_boxes=False),
    RelationType.CONTAINS: lambda s, o, t: _evaluate_containment(RelationType.CONTAINS, s, o, t, reversed_boxes=True),
    RelationType.NEAR: _evaluate_near,
    RelationType.FAR_FROM: _evaluate_far_from,
    RelationType.TOUCHING: _evaluate_touching,
    RelationType.OCCLUDES: lambda s, o, t: _evaluate_occlusion(RelationType.OCCLUDES, s, o, t, inverted=False),
    RelationType.OCCLUDED_BY: lambda s, o, t: _evaluate_occlusion(RelationType.OCCLUDED_BY, s, o, t, inverted=True),
    RelationType.LARGER_THAN: lambda s, o, t: _evaluate_size(RelationType.LARGER_THAN, s, o, t, inverted=False),
    RelationType.SMALLER_THAN: lambda s, o, t: _evaluate_size(RelationType.SMALLER_THAN, s, o, t, inverted=True),
    RelationType.ON_PERSONS_LEFT: lambda s, o, t: _evaluate_persons_side(RelationType.ON_PERSONS_LEFT, s, o, t),
    RelationType.ON_PERSONS_RIGHT: lambda s, o, t: _evaluate_persons_side(RelationType.ON_PERSONS_RIGHT, s, o, t),
    RelationType.IN_FRONT_OF_PERSON: lambda s, o, t: _evaluate_person_depth(RelationType.IN_FRONT_OF_PERSON, s, o, t),
    RelationType.BEHIND_PERSON: lambda s, o, t: _evaluate_person_depth(RelationType.BEHIND_PERSON, s, o, t),
}


def evaluate_relation(
    predicate: RelationType,
    subject: SceneObject,
    other: SceneObject,
    thresholds: RelationThresholds | None = None,
) -> RelationEvidence | None:
    """Evaluate `predicate` for the ordered pair.

    Returns None when the evidence the predicate needs is absent; otherwise a
    result whose `holds` is the predicate's truth and whose `confidence` says how
    far the pair sits from the threshold, scaled by the objects' own confidences.
    """
    return _EVALUATORS[predicate](subject, other, thresholds or RelationThresholds())
