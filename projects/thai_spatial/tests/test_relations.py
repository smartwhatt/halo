"""Relation-predicate tests: geometry semantics, tri-state evidence and the Thai lexicon."""

from __future__ import annotations

import pytest

from tests import support
from thai_spatial.schemas import Direction, RelationType
from thai_spatial.spatial.relations import (
    RELATION_FRAMES,
    SYMMETRIC_RELATIONS,
    RelationThresholds,
    bbox_gap,
    center_distance,
    containment_ratio,
    evaluate_relation,
    inverse_relation,
    overlap_ratio,
)
from thai_spatial.thai_lexicon import (
    BOOLEAN_ALIASES_TH,
    DIRECTION_ALIASES_TH,
    DIRECTION_CANONICAL_TH,
    RELATION_DIRECTION_ANSWER,
    RELATION_QUESTION_TH,
    classifier_for,
    render_count_th,
)


def test_geometry_helpers() -> None:
    first = [0.0, 0.0, 0.2, 0.2]
    second = [0.3, 0.0, 0.5, 0.2]
    assert bbox_gap(first, second) == pytest.approx(0.1)
    assert bbox_gap(first, [0.1, 0.1, 0.3, 0.3]) == 0.0
    assert center_distance(first, second) == pytest.approx(0.3)
    assert containment_ratio([0.1, 0.1, 0.2, 0.2], first) == pytest.approx(1.0)
    assert containment_ratio(first, [0.1, 0.1, 0.2, 0.2]) == pytest.approx(0.25)
    assert overlap_ratio(first, second) == 0.0


def test_left_right_above_below_are_viewer_frame() -> None:
    left = support.make_object("o1", bbox=[0.05, 0.4, 0.15, 0.6])
    right = support.make_object("o2", bbox=[0.75, 0.4, 0.85, 0.6])
    top = support.make_object("o3", bbox=[0.4, 0.05, 0.6, 0.15])
    bottom = support.make_object("o4", bbox=[0.4, 0.8, 0.6, 0.95])
    assert evaluate_relation(RelationType.LEFT_OF, left, right).holds
    assert not evaluate_relation(RelationType.LEFT_OF, right, left).holds
    assert evaluate_relation(RelationType.RIGHT_OF, right, left).holds
    assert evaluate_relation(RelationType.ABOVE, top, bottom).holds
    assert evaluate_relation(RelationType.BELOW, bottom, top).holds
    assert evaluate_relation(RelationType.LEFT_OF, left, right).frame == "image"


def test_centered_objects_are_not_left_of_each_other() -> None:
    first = support.make_object("o1", bbox=[0.40, 0.4, 0.50, 0.6])
    second = support.make_object("o2", bbox=[0.405, 0.4, 0.505, 0.6])
    evidence = evaluate_relation(RelationType.LEFT_OF, first, second)
    assert not evidence.holds
    assert evidence.confidence < 0.5, "a near-zero margin must not look confident"


def test_near_far_and_touching() -> None:
    first = support.make_object("o1", bbox=[0.10, 0.10, 0.20, 0.20])
    close = support.make_object("o2", bbox=[0.21, 0.10, 0.31, 0.20])
    far = support.make_object("o3", bbox=[0.85, 0.80, 0.95, 0.95])
    assert evaluate_relation(RelationType.NEAR, first, close).holds
    assert not evaluate_relation(RelationType.NEAR, first, far).holds
    assert evaluate_relation(RelationType.FAR_FROM, first, far).holds
    assert evaluate_relation(RelationType.TOUCHING, first, close).holds


def test_containment() -> None:
    table = support.make_object("o1", "table", [0.1, 0.5, 0.9, 0.9])
    cup = support.make_object("o2", "cup", [0.4, 0.55, 0.5, 0.65])
    assert evaluate_relation(RelationType.INSIDE, cup, table).holds
    assert evaluate_relation(RelationType.CONTAINS, table, cup).holds
    assert not evaluate_relation(RelationType.INSIDE, table, cup).holds


def test_depth_relations_are_unknown_without_depth() -> None:
    near = support.make_object("o1", bbox=[0.1, 0.1, 0.3, 0.3])
    far = support.make_object("o2", bbox=[0.2, 0.2, 0.4, 0.4])
    assert evaluate_relation(RelationType.IN_FRONT_OF, near, far) is None
    assert evaluate_relation(RelationType.BEHIND, far, near) is None
    assert evaluate_relation(RelationType.OCCLUDES, near, far) is None


def test_depth_relations_with_ordinal_depth() -> None:
    near = support.make_object("o1", bbox=[0.1, 0.1, 0.3, 0.3], depth=0.1, layer=0)
    far = support.make_object("o2", bbox=[0.2, 0.2, 0.4, 0.4], depth=0.8, layer=2)
    assert evaluate_relation(RelationType.IN_FRONT_OF, near, far).holds
    assert evaluate_relation(RelationType.BEHIND, far, near).holds
    assert not evaluate_relation(RelationType.IN_FRONT_OF, far, near).holds
    assert not evaluate_relation(RelationType.SAME_DEPTH_LAYER, near, far).holds


def test_perspective_mirrors_with_person_facing() -> None:
    facing_us = support.make_person("o1", bbox=[0.4, 0.2, 0.6, 0.8], facing="toward_camera")
    subject = support.make_object("o2", bbox=[0.7, 0.4, 0.8, 0.5])
    assert evaluate_relation(RelationType.ON_PERSONS_LEFT, subject, facing_us).holds
    assert not evaluate_relation(RelationType.ON_PERSONS_RIGHT, subject, facing_us).holds
    facing_away = support.make_person("o3", bbox=[0.4, 0.2, 0.6, 0.8], facing="away_from_camera")
    assert not evaluate_relation(RelationType.ON_PERSONS_LEFT, subject, facing_away).holds
    assert evaluate_relation(RelationType.ON_PERSONS_RIGHT, subject, facing_away).holds


def test_perspective_without_orientation_is_unknown() -> None:
    unknown = support.make_object("o1", "person", [0.4, 0.2, 0.6, 0.8])
    subject = support.make_object("o2", bbox=[0.7, 0.4, 0.8, 0.5])
    assert evaluate_relation(RelationType.ON_PERSONS_LEFT, subject, unknown) is None


def test_size_comparison_penalises_depth_mismatch() -> None:
    big = support.make_object("o1", bbox=[0.1, 0.1, 0.5, 0.5], depth=0.2, layer=0)
    small = support.make_object("o2", bbox=[0.6, 0.6, 0.7, 0.7], depth=0.9, layer=3)
    same_depth = support.make_object("o3", bbox=[0.6, 0.6, 0.7, 0.7], depth=0.2, layer=0)
    mixed = evaluate_relation(RelationType.LARGER_THAN, big, small)
    comparable = evaluate_relation(RelationType.LARGER_THAN, big, same_depth)
    assert mixed.holds and comparable.holds
    assert mixed.confidence < comparable.confidence


def test_thresholds_are_configurable() -> None:
    left = support.make_object("o1", bbox=[0.30, 0.4, 0.40, 0.6])
    right = support.make_object("o2", bbox=[0.45, 0.4, 0.55, 0.6])
    strict = RelationThresholds(left_right_min_center_delta=0.2)
    assert not evaluate_relation(RelationType.LEFT_OF, left, right, strict).holds
    assert evaluate_relation(RelationType.LEFT_OF, left, right).holds


def test_thresholds_refuse_unknown_keys() -> None:
    with pytest.raises(ValueError, match="unknown relation threshold"):
        RelationThresholds.from_mapping({"nope": 1})


def test_every_relation_has_a_frame_phrase_and_inverse() -> None:
    for relation in RelationType:
        assert relation in RELATION_FRAMES
        assert relation in RELATION_QUESTION_TH
        inverse = inverse_relation(relation)
        assert inverse in RelationType
        assert inverse_relation(inverse) == relation
        if relation in SYMMETRIC_RELATIONS:
            assert inverse == relation


def test_lexicon_covers_every_direction_and_boolean() -> None:
    for direction in Direction:
        assert direction in DIRECTION_CANONICAL_TH
        assert DIRECTION_CANONICAL_TH[direction] in DIRECTION_ALIASES_TH[direction]
        assert len(DIRECTION_ALIASES_TH[direction]) >= 3
    for aliases in BOOLEAN_ALIASES_TH.values():
        assert aliases
    for direction in RELATION_DIRECTION_ANSWER.values():
        assert direction in Direction
    assert classifier_for("person") == "คน"
    assert classifier_for("unlisted-thing") == "ชิ้น"
    assert render_count_th(3) == "สาม"
    assert render_count_th(21) == "21"
