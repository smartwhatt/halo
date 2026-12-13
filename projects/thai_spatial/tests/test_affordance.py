"""Spatial Reasoning Affordance Score tests: components, thresholds and admission."""

from __future__ import annotations

from typing import Any

import pytest

from thai_spatial.config import load_config
from thai_spatial.paths import CONFIG_DIR
from thai_spatial.schemas import (
    AnnotationProvenance,
    BackendRun,
    DepthInfo,
    DepthLayer,
    DetectionRef,
    GeometryInfo,
    ObjectReference,
    ReferenceFrame,
    RelationType,
    SceneGraph,
    SceneObject,
    SpatialRelation,
)
from thai_spatial.spatial.affordance import (
    AffordanceConfig,
    AffordanceScore,
    AffordanceThresholds,
    AffordanceWeights,
    score_affordance,
)
from thai_spatial.spatial.relations import RELATION_FRAMES

TIMESTAMP = "2026-12-09T00:00:00Z"
COMPONENTS = (
    "object_diversity",
    "depth_diversity",
    "relation_diversity",
    "multi_hop_diversity",
    "reference_uniqueness",
    "visual_clarity",
)


def _object(
    object_id: str,
    label: str,
    bbox: list[float],
    *,
    confidence: float = 0.9,
    depth: float | None = None,
    layer: int = 0,
    unique_reference: bool = True,
) -> SceneObject:
    reference = ObjectReference(
        unique=unique_reference,
        score=confidence if unique_reference else confidence / 2.0,
        ambiguity_notes=[] if unique_reference else [f"another {label} shares its label"],
    )
    return SceneObject(
        object_id=object_id,
        label=label,
        label_th=label,
        bbox=bbox,
        detection=DetectionRef(backend="synthetic", score=confidence),
        confidence=confidence,
        depth=None if depth is None else DepthInfo(relative_depth=depth, layer=layer, confidence=0.9),
        reference=reference,
    )


def _relation(
    relation_id: str,
    subject_id: str,
    predicate: RelationType,
    object_id: str,
    confidence: float = 0.9,
) -> SpatialRelation:
    return SpatialRelation(
        relation_id=relation_id,
        subject_id=subject_id,
        predicate=predicate,
        object_id=object_id,
        frame=ReferenceFrame(RELATION_FRAMES[predicate]),
        confidence=confidence,
    )


def _graph(
    objects: list[SceneObject],
    relations: list[SpatialRelation] | None = None,
    depth_layers: list[DepthLayer] | None = None,
    *,
    image_size: tuple[int, int] = (1024, 768),
    flags: list[str] | None = None,
) -> SceneGraph:
    has_depth = any(scene_object.depth is not None for scene_object in objects)
    graph = SceneGraph(
        image_id="img_" + "a" * 16,
        image_size=list(image_size),
        objects=objects,
        relations=relations or [],
        depth_layers=depth_layers or [],
        geometry=GeometryInfo(source="estimated_relative" if has_depth else "none"),
        annotation=AnnotationProvenance(
            created_at=TIMESTAMP,
            pipeline_version="0.1.0",
            config_hash="deadbeefdeadbeef",
            backends=[BackendRun(task="sidecar", model="synthetic", revision="1")],
        ),
        confidence=0.9,
        flags=flags or [],
    )
    graph.validate()
    return graph


def _rich_graph() -> SceneGraph:
    specs = [
        ("cup", [0.05, 0.10, 0.18, 0.25], 0.20),
        ("plate", [0.25, 0.10, 0.38, 0.25], 0.22),
        ("table", [0.45, 0.10, 0.58, 0.25], 0.40),
        ("bottle", [0.65, 0.10, 0.78, 0.25], 0.42),
        ("chair", [0.05, 0.45, 0.18, 0.60], 0.70),
        ("person", [0.45, 0.45, 0.58, 0.60], 0.72),
    ]
    objects = [
        _object(f"o{index}", label, bbox, confidence=0.9, depth=depth, layer=(index - 1) // 2)
        for index, (label, bbox, depth) in enumerate(specs, start=1)
    ]
    relations = [
        _relation("r1", "o1", RelationType.LEFT_OF, "o2", 0.90),
        _relation("r2", "o2", RelationType.ABOVE, "o3", 0.88),
        _relation("r3", "o3", RelationType.NEAR, "o4", 0.86),
        _relation("r4", "o4", RelationType.IN_FRONT_OF, "o5", 0.84),
        _relation("r5", "o5", RelationType.CONTAINS, "o6", 0.82),
        _relation("r6", "o6", RelationType.INSIDE, "o4", 0.80),
    ]
    depth_layers = [
        DepthLayer(layer=0, object_ids=["o1", "o2"], depth_range=[0.20, 0.22]),
        DepthLayer(layer=1, object_ids=["o3", "o4"], depth_range=[0.40, 0.42]),
        DepthLayer(layer=2, object_ids=["o5", "o6"], depth_range=[0.70, 0.72]),
    ]
    return _graph(objects, relations, depth_layers)


def _sparse_graph() -> SceneGraph:
    objects = [
        _object("o1", "cup", [0.10, 0.10, 0.25, 0.30], confidence=0.4, unique_reference=False),
        _object("o2", "cup", [0.12, 0.10, 0.27, 0.30], confidence=0.4, unique_reference=False),
    ]
    return _graph(objects, image_size=(320, 240))


class TestComponents:
    def test_rich_scene_scores_every_component_and_admits(self) -> None:
        score = score_affordance(_rich_graph())
        assert isinstance(score, AffordanceScore)
        assert score.object_diversity == pytest.approx(1.0)
        assert score.depth_diversity == pytest.approx(1.0)
        assert score.relation_diversity == pytest.approx(0.9)  # 5 of 5 families, 6 of 8 relations
        assert score.multi_hop_diversity == pytest.approx(1.0)  # 7 two-hop pairs, saturating at 6
        assert score.reference_uniqueness == pytest.approx(1.0)
        assert score.visual_clarity == pytest.approx(0.9025)
        assert score.total == pytest.approx(0.965375)
        assert score.admit
        assert score.reasons == []

    def test_sparse_ambiguous_scene_scores_low_and_is_rejected(self) -> None:
        score = score_affordance(_sparse_graph())
        assert score.object_diversity == 0.0  # neither cup is a trusted detection
        assert score.depth_diversity == 0.0
        assert score.relation_diversity == 0.0
        assert score.multi_hop_diversity == 0.0
        assert score.reference_uniqueness == 0.0
        assert score.visual_clarity == pytest.approx(0.25 * (240 / 1024) + 0.20)
        assert score.total == pytest.approx(0.15 * (0.25 * (240 / 1024) + 0.20))
        assert not score.admit
        assert any("below the admit threshold" in reason for reason in score.reasons)
        assert any("0 trusted objects" in reason for reason in score.reasons)

    def test_rich_scene_outscores_sparse_scene(self) -> None:
        assert score_affordance(_rich_graph()).total > score_affordance(_sparse_graph()).total + 0.5

    def test_object_diversity_counts_distinct_trusted_labels(self) -> None:
        objects = [
            _object("o1", "cup", [0.1, 0.1, 0.2, 0.2]),
            _object("o2", "cup", [0.3, 0.1, 0.4, 0.2]),
            _object("o3", "plate", [0.5, 0.1, 0.6, 0.2]),
        ]
        assert score_affordance(_graph(objects)).object_diversity == pytest.approx(2 / 6)

    def test_depth_diversity_saturates_on_layers(self) -> None:
        objects = [
            _object("o1", "cup", [0.1, 0.1, 0.2, 0.2], depth=0.1, layer=0),
            _object("o2", "plate", [0.3, 0.1, 0.4, 0.2], depth=0.5, layer=1),
        ]
        layers = [
            DepthLayer(layer=0, object_ids=["o1"], depth_range=[0.1, 0.1]),
            DepthLayer(layer=1, object_ids=["o2"], depth_range=[0.5, 0.5]),
        ]
        assert score_affordance(_graph(objects, depth_layers=layers)).depth_diversity == pytest.approx(2 / 3)

    def test_relation_diversity_weighs_families_and_count(self) -> None:
        objects = [
            _object("o1", "cup", [0.1, 0.1, 0.2, 0.2]),
            _object("o2", "plate", [0.5, 0.1, 0.7, 0.3]),
        ]
        # left_of and right_of belong to the same family: one family, two relations.
        relations = [
            _relation("r1", "o1", RelationType.LEFT_OF, "o2"),
            _relation("r2", "o2", RelationType.RIGHT_OF, "o1"),
        ]
        expected = 0.60 * (1 / 5) + 0.40 * (2 / 8)
        assert score_affordance(_graph(objects, relations)).relation_diversity == pytest.approx(expected)

    def test_relations_below_the_reliability_floor_are_ignored(self) -> None:
        objects = [
            _object("o1", "cup", [0.1, 0.1, 0.2, 0.2]),
            _object("o2", "plate", [0.3, 0.1, 0.4, 0.2]),
        ]
        weak = [_relation("r1", "o1", RelationType.LEFT_OF, "o2", confidence=0.3)]
        score = score_affordance(_graph(objects, weak))
        assert score.relation_diversity == 0.0
        assert score.multi_hop_diversity == 0.0

    def test_reference_uniqueness_is_the_unique_fraction(self) -> None:
        objects = [
            _object("o1", "cup", [0.1, 0.1, 0.2, 0.2]),
            _object("o2", "plate", [0.3, 0.1, 0.4, 0.2]),
            _object("o3", "bottle", [0.5, 0.1, 0.6, 0.2], unique_reference=False),
        ]
        assert score_affordance(_graph(objects)).reference_uniqueness == pytest.approx(2 / 3)

    def test_multi_hop_counts_pairs_through_a_shared_object(self) -> None:
        objects = [
            _object("o1", "cup", [0.05, 0.1, 0.15, 0.2]),
            _object("o2", "plate", [0.25, 0.1, 0.35, 0.2]),
            _object("o3", "bottle", [0.45, 0.1, 0.55, 0.2]),
            _object("o4", "chair", [0.65, 0.1, 0.75, 0.2]),
        ]
        chain = [
            _relation("r1", "o1", RelationType.LEFT_OF, "o2"),
            _relation("r2", "o2", RelationType.LEFT_OF, "o3"),
        ]
        assert score_affordance(_graph(objects, chain)).multi_hop_diversity == pytest.approx(1 / 6)
        assert score_affordance(
            _graph(objects, chain), AffordanceConfig(target_multi_hop_pairs=1)
        ).multi_hop_diversity == pytest.approx(1.0)

    def test_visual_clarity_components(self) -> None:
        def objects_with(
            *, confidence: float = 1.0, bbox: list[float] | None = None, second_bbox: list[float] | None = None
        ) -> list[SceneObject]:
            return [
                _object("o1", "cup", bbox or [0.10, 0.10, 0.30, 0.30], confidence=confidence),
                _object("o2", "plate", second_bbox or [0.50, 0.10, 0.70, 0.30], confidence=confidence),
            ]

        resolution = score_affordance(_graph(objects_with(), image_size=(512, 512))).visual_clarity
        assert resolution == pytest.approx(0.25 * (512 / 1024) + 0.35 + 0.20 + 0.20)
        occluded = score_affordance(
            _graph(objects_with(second_bbox=[0.15, 0.15, 0.35, 0.35]), image_size=(1024, 1024))
        ).visual_clarity
        assert occluded == pytest.approx(0.25 + 0.35 + 0.20)
        small = score_affordance(
            _graph(
                objects_with(bbox=[0.10, 0.10, 0.15, 0.20], second_bbox=[0.50, 0.10, 0.55, 0.20]),
                image_size=(1024, 1024),
            )
        ).visual_clarity
        assert small == pytest.approx(0.25 + 0.35 + 0.20)


class TestAdmission:
    def test_thresholds_change_the_admission_verdict(self) -> None:
        rich = _rich_graph()
        strict = AffordanceConfig(
            thresholds=AffordanceThresholds(
                admit_total=0.99, component_floor=0.30, min_objects=2, min_relations=1, min_unique_references=1
            )
        )
        rejected = score_affordance(rich, strict)
        assert not rejected.admit
        assert any("below the admit threshold" in reason for reason in rejected.reasons)
        lenient = AffordanceConfig(
            thresholds=AffordanceThresholds(
                admit_total=0.01, component_floor=0.0, min_objects=0, min_relations=0, min_unique_references=0
            )
        )
        assert score_affordance(rich, lenient).admit

    def test_component_floor_rejects_naming_the_component(self) -> None:
        config = AffordanceConfig(
            thresholds=AffordanceThresholds(
                admit_total=0.01, component_floor=0.95, min_objects=0, min_relations=0, min_unique_references=0
            )
        )
        score = score_affordance(_rich_graph(), config)
        assert not score.admit
        assert any("visual_clarity" in reason for reason in score.reasons)
        assert not any("depth_diversity" in reason for reason in score.reasons)

    def test_missing_depth_is_not_a_component_failure(self) -> None:
        rich = _rich_graph()
        objects = [
            _object(scene_object.object_id, scene_object.label, scene_object.bbox, confidence=scene_object.confidence)
            for scene_object in rich.objects
        ]
        graph = _graph(objects, list(rich.relations))
        config = AffordanceConfig(
            thresholds=AffordanceThresholds(
                admit_total=0.10, component_floor=0.50, min_objects=0, min_relations=0, min_unique_references=0
            )
        )
        score = score_affordance(graph, config)
        assert score.depth_diversity == 0.0
        assert score.admit
        assert not any("depth_diversity" in reason for reason in score.reasons)

    def test_minimum_counts_reject(self) -> None:
        config = AffordanceConfig(
            thresholds=AffordanceThresholds(
                admit_total=0.01, component_floor=0.0, min_objects=10, min_relations=9, min_unique_references=9
            )
        )
        score = score_affordance(_rich_graph(), config)
        assert not score.admit
        assert any("trusted objects" in reason for reason in score.reasons)
        assert any("reliable relations" in reason for reason in score.reasons)
        assert any("unique references" in reason for reason in score.reasons)

    @pytest.mark.parametrize("graph_factory", [_rich_graph, _sparse_graph])
    def test_every_component_and_total_stay_inside_the_unit_interval(self, graph_factory: Any) -> None:
        score = score_affordance(graph_factory())
        for name in COMPONENTS:
            assert 0.0 <= getattr(score, name) <= 1.0
        assert 0.0 <= score.total <= 1.0
        assert bool(score.reasons) is not score.admit


class TestConfig:
    def test_nested_weights_and_thresholds_parse(self) -> None:
        config = AffordanceConfig.from_mapping(
            {
                "weights": {"object_diversity": 0.5, "depth_diversity": 0.1, "visual_clarity": 0.2},
                "thresholds": {"admit_total": 0.7, "component_floor": 0.2, "min_objects": 4},
                "target_labels": 8,
                "good_resolution_px": 2048,
            }
        )
        assert config.weights.object_diversity == 0.5
        assert config.weights.depth_diversity == 0.1
        assert config.thresholds.admit_total == 0.7
        assert config.target_labels == 8
        assert config.good_resolution_px == 2048

    def test_refuses_unknown_and_malformed_values(self) -> None:
        with pytest.raises(ValueError, match="unknown key"):
            AffordanceConfig.from_mapping({"nope": 1})
        with pytest.raises(ValueError, match="unknown key"):
            AffordanceConfig.from_mapping({"thresholds": {"nope": 1}})
        with pytest.raises(ValueError, match="outside"):
            AffordanceConfig.from_mapping({"weights": {"object_diversity": 2.0}})
        with pytest.raises(ValueError, match="positive"):
            AffordanceConfig.from_mapping({"target_labels": 0})
        with pytest.raises(ValueError, match="positive"):
            AffordanceConfig(
                weights=AffordanceWeights(
                    object_diversity=0.0,
                    depth_diversity=0.0,
                    relation_diversity=0.0,
                    multi_hop_diversity=0.0,
                    reference_uniqueness=0.0,
                    visual_clarity=0.0,
                )
            )
        with pytest.raises(ValueError, match="non-negative"):
            AffordanceThresholds(min_objects=-1)

    def test_committed_config_section_scores_the_rich_scene(self) -> None:
        resolved = load_config(CONFIG_DIR / "data" / "annotation.yaml")
        config = AffordanceConfig.from_mapping(resolved.data["affordance"])
        score = score_affordance(_rich_graph(), config)
        assert score.admit
        assert score.total >= config.thresholds.admit_total

    def test_accepts_none_and_mapping(self) -> None:
        graph = _rich_graph()
        assert score_affordance(graph).total == pytest.approx(score_affordance(graph, {}).total)
        mapping = {"thresholds": {"admit_total": 0.99}}
        assert not score_affordance(graph, mapping).admit
