"""Synthetic scene contract tests: the demo scenes must be valid, deterministic and spatial."""

from __future__ import annotations

from thai_spatial.schemas import RelationType
from thai_spatial.spatial.relations import evaluate_relation
from thai_spatial.synthetic import build_scene, build_scenes, synthetic_image_id


def test_synthetic_scene_is_valid_and_deterministic() -> None:
    first = build_scene(7)
    second = build_scene(7)
    assert first.to_dict() == second.to_dict()
    assert first.image_id == synthetic_image_id(7)
    first.validate()
    assert first.image_id.startswith("img_")
    assert {obj.object_id for obj in first.objects} >= {"o1", "o5", "o6", "o9"}
    assert [layer.layer for layer in first.depth_layers] == [0, 1, 2]
    assert all(obj.depth is not None for obj in first.objects)
    assert all(obj.reference is not None and obj.reference.unique for obj in first.objects)


def test_synthetic_scene_has_placeable_spatial_relations() -> None:
    scene = build_scene(3)
    table = scene.object_by_id("o1")
    cup = scene.object_by_id("o2")
    inside = evaluate_relation(RelationType.INSIDE, cup, table)
    assert inside is not None and inside.holds
    bottle = scene.object_by_id("o7")
    chair = scene.object_by_id("o6")
    front = evaluate_relation(RelationType.IN_FRONT_OF, bottle, chair)
    assert front is not None and front.holds
    person = scene.object_by_id("o5")
    assert any(attribute.name == "facing" for attribute in person.attributes)


def test_build_scenes_are_distinct_and_valid() -> None:
    scenes = build_scenes(3, seed=10)
    assert len({scene.image_id for scene in scenes}) == 3
    for scene in scenes:
        scene.validate()
        assert scene.flags == ["synthetic"]
