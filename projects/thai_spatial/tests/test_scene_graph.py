"""Scene-graph builder tests: ordering, depth layers, relations, references and flags."""

from __future__ import annotations

from typing import Any

import pytest

from thai_spatial.config import content_hash, load_config
from thai_spatial.data.annotation.backends import (
    BackendAnnotation,
    DepthLayerHint,
    DetectedObject,
)
from thai_spatial.paths import CONFIG_DIR
from thai_spatial.schemas import (
    Attribute,
    Attribution,
    BackendRun,
    ContentInfo,
    Domain,
    GeometryInfo,
    ImageRecord,
    ImageSource,
    LicenseDecision,
    LicenseInfo,
    Provenance,
    ReferenceFrame,
    RelationType,
    SceneGraph,
    SpatialRelation,
    encode,
)
from thai_spatial.spatial.relations import RelationThresholds
from thai_spatial.spatial.scene_graph import (
    DepthSettings,
    FlagSettings,
    ObjectFloors,
    ProvenanceSettings,
    RelationSettings,
    SceneGraphBuilder,
    SceneGraphConfig,
    build_scene_graph,
    relation_family,
)

TIMESTAMP = "2026-12-09T00:00:00Z"


def _image(*, image_id: str = "img_" + "a" * 16, width: int = 1024, height: int = 768) -> ImageRecord:
    return ImageRecord(
        image_id=image_id,
        domain=Domain.THAI_REAL,
        source=ImageSource.WIKIMEDIA_COMMONS,
        source_key="commons:File:Example.jpg",
        source_url="https://commons.wikimedia.org/wiki/File:Example.jpg",
        file_url="https://upload.wikimedia.org/example.jpg",
        license=LicenseInfo(
            id="cc-by-4.0",
            name="Creative Commons Attribution 4.0",
            decision=LicenseDecision.ALLOW,
            decision_reason="allowlisted",
            verified=True,
            verification_method="source_api",
            verified_at=TIMESTAMP,
        ),
        attribution=Attribution(
            attribution_text="Example Author, CC BY 4.0",
            source_page_url="https://example.org/page",
        ),
        content=ContentInfo(
            sha256="a" * 64,
            width=width,
            height=height,
            format="JPEG",
            bytes=1234,
            storage_path="images/example.jpg",
        ),
        provenance=Provenance(
            retrieved_at=TIMESTAMP,
            pipeline_version="0.1.0",
            config_hash="deadbeefdeadbeef",
        ),
    )


def _runs() -> list[BackendRun]:
    return [BackendRun(task="detection", model="synthetic", revision="1")]


def _detection(
    label: str,
    bbox: list[float],
    *,
    score: float = 0.9,
    label_th: str | None = None,
    depth: float | None = None,
    depth_confidence: float | None = None,
    attributes: list[Attribute] | None = None,
    aliases: list[str] | None = None,
    metric_depth_m: float | None = None,
    position_3d: list[float] | None = None,
) -> DetectedObject:
    if depth is not None and depth_confidence is None:
        depth_confidence = 0.9
    return DetectedObject(
        label=label,
        label_th=label_th or label,
        bbox=bbox,
        score=score,
        aliases=aliases or [],
        attributes=attributes or [],
        relative_depth=depth,
        depth_confidence=depth_confidence,
        metric_depth_m=metric_depth_m,
        position_3d=position_3d,
    )


def _annotation(
    objects: list[DetectedObject],
    *,
    geometry: GeometryInfo | None = None,
    depth_layers: list[DepthLayerHint] | None = None,
) -> BackendAnnotation:
    source = geometry or GeometryInfo(source="none")
    return BackendAnnotation(objects=objects, backend_runs=_runs(), geometry=source, depth_layers=depth_layers or [])


def _depth_geometry() -> GeometryInfo:
    return GeometryInfo(source="estimated_relative")


def _relation(graph: SceneGraph, subject_id: str, predicate: RelationType, object_id: str) -> SpatialRelation | None:
    for relation in graph.relations:
        if relation.subject_id == subject_id and relation.predicate is predicate and relation.object_id == object_id:
            return relation
    return None


def _participation(graph: SceneGraph) -> dict[str, int]:
    counts: dict[str, int] = {scene_object.object_id: 0 for scene_object in graph.objects}
    for relation in graph.relations:
        counts[relation.subject_id] += 1
        counts[relation.object_id] += 1
    return counts


class TestSceneGraphConfig:
    def test_from_mapping_parses_nested_sections(self) -> None:
        config = SceneGraphConfig.from_mapping(
            {
                "objects": {"min_score": 0.5, "max_objects": 8},
                "relations": {
                    "min_confidence": 0.4,
                    "priority": ["near", "left_of"],
                    "thresholds": {"near_max_center_distance": 0.2},
                },
                "depth": {"layer_gap": 0.2},
                "reference": {"min_center_delta": 0.2},
                "flags": {"crowded_object_count": 4},
                "confidence": {"object": 0.5, "detection": 0.2, "depth": 0.2, "relation": 0.1},
                "provenance": {"created_at": "2026-12-09T00:00:00Z", "seed": 7},
            }
        )
        assert config.objects.min_score == 0.5
        assert config.objects.max_objects == 8
        assert config.relations.priority == (RelationType.NEAR, RelationType.LEFT_OF)
        assert config.relations.thresholds.near_max_center_distance == 0.2
        assert config.depth.layer_gap == 0.2
        assert config.reference.min_center_delta == 0.2
        assert config.flags.crowded_object_count == 4
        assert config.confidence.object == 0.5
        assert config.provenance.seed == 7

    @pytest.mark.parametrize(
        ("mapping", "message"),
        [
            ({"unknown": {}}, "unknown key"),
            ({"objects": {"min_score": 2.0}}, "outside"),
            ({"objects": {"max_objects": 0}}, "positive"),
            ({"relations": {"priority": ["sideways"]}}, "unknown relation"),
            ({"relations": {"priority": ["near", "near"]}}, "repeats"),
            ({"relations": {"min_confidence": 0.5, "tile": 1}}, "unknown key"),
            ({"depth": {"layer_gap": 0.0}}, "\\(0, 1\\]"),
            ({"reference": {"min_center_delta": 0.0}}, "\\(0, 1\\]"),
            ({"flags": {"crowded_object_count": 0}}, "positive"),
            ({"confidence": {"object": 0.0, "detection": 0.0, "depth": 0.0, "relation": 0.0}}, "positive"),
            ({"provenance": {"created_at": "2026-12-09T00:00:00+07:00"}}, "ending in Z"),
            ({"provenance": {"created_at": "yesterday"}}, "ISO-8601"),
        ],
    )
    def test_refuses_malformed_config(self, mapping: dict[str, Any], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            SceneGraphConfig.from_mapping(mapping)

    def test_committed_config_section_parses(self) -> None:
        annotation_config = load_config(CONFIG_DIR / "data" / "annotation.yaml")
        config = SceneGraphConfig.from_mapping(annotation_config.data["scene_graph"])
        assert len(config.relations.priority) == len(RelationType)
        assert config.objects.min_score > 0.0


class TestObjects:
    def test_orders_ids_and_filters_by_score_and_area(self) -> None:
        annotation = _annotation(
            [
                _detection("cup", [0.1, 0.1, 0.2, 0.2], score=0.9),
                _detection("plate", [-0.1, 0.1, 0.3, 0.4], score=0.7),
                _detection("bottle", [0.5, 0.5, 0.7, 0.8], score=0.8),
                _detection("person", [0.3, 0.3, 0.35, 0.35], score=0.95),
                _detection("chair", [0.2, 0.2, 0.4, 0.4], score=0.4),
            ]
        )
        config = SceneGraphConfig(objects=ObjectFloors(min_score=0.5, min_bbox_area=0.01))
        graph = build_scene_graph(annotation, _image(), config)
        assert [(scene_object.object_id, scene_object.label) for scene_object in graph.objects] == [
            ("o1", "cup"),
            ("o2", "bottle"),
            ("o3", "plate"),
        ]
        plate = graph.object_by_id("o3")
        assert plate.bbox == [0.0, 0.1, 0.3, 0.4]  # clipped into the image
        assert plate.detection.backend == "synthetic"
        assert plate.detection.model_revision == "1"
        assert graph.image_size == [1024, 768]

    def test_annotation_order_does_not_change_ids_or_relations(self) -> None:
        detections = [
            _detection("cup", [0.1, 0.1, 0.2, 0.2], score=0.9, depth=0.2),
            _detection("plate", [0.5, 0.1, 0.7, 0.3], score=0.8, depth=0.5),
            _detection("bottle", [0.1, 0.6, 0.2, 0.8], score=0.7, depth=0.8),
        ]
        annotation = _annotation(detections, geometry=_depth_geometry())
        forward = build_scene_graph(annotation, _image())
        backward = build_scene_graph(_annotation(list(reversed(detections)), geometry=_depth_geometry()), _image())
        assert [(o.object_id, o.label) for o in forward.objects] == [(o.object_id, o.label) for o in backward.objects]
        assert [(r.subject_id, r.predicate, r.object_id) for r in forward.relations] == [
            (r.subject_id, r.predicate, r.object_id) for r in backward.relations
        ]
        assert [(layer.layer, layer.object_ids) for layer in forward.depth_layers] == [
            (layer.layer, layer.object_ids) for layer in backward.depth_layers
        ]


class TestRelations:
    def test_derives_left_right_above_below_without_inverse_duplicates(self) -> None:
        annotation = _annotation(
            [
                _detection("cup", [0.1, 0.1, 0.2, 0.2], score=0.9),
                _detection("plate", [0.6, 0.1, 0.8, 0.3], score=0.8),
                _detection("bottle", [0.1, 0.6, 0.2, 0.8], score=0.7),
            ]
        )
        graph = build_scene_graph(annotation, _image())
        left = _relation(graph, "o1", RelationType.LEFT_OF, "o2")
        assert left is not None
        assert left.frame is ReferenceFrame.IMAGE
        assert left.evidence and left.confidence > 0.5
        assert _relation(graph, "o2", RelationType.RIGHT_OF, "o1") is None  # inverse duplicate
        assert _relation(graph, "o1", RelationType.ABOVE, "o3") is not None
        assert _relation(graph, "o2", RelationType.RIGHT_OF, "o3") is not None
        assert _relation(graph, "o3", RelationType.LEFT_OF, "o2") is None
        assert [relation.relation_id for relation in graph.relations] == [
            f"r{index}" for index in range(1, len(graph.relations) + 1)
        ]

    def test_containment_and_depth_relations_use_both_families_once(self) -> None:
        annotation = _annotation(
            [
                _detection("table", [0.05, 0.05, 0.95, 0.95], score=0.95, depth=0.6),
                _detection("cup", [0.4, 0.4, 0.5, 0.5], score=0.95, depth=0.1),
            ],
            geometry=_depth_geometry(),
        )
        graph = build_scene_graph(annotation, _image())
        contains = _relation(graph, "o1", RelationType.CONTAINS, "o2")
        assert contains is not None
        assert _relation(graph, "o2", RelationType.INSIDE, "o1") is None  # same fact, one row
        behind = _relation(graph, "o1", RelationType.BEHIND, "o2")
        assert behind is not None
        assert behind.frame is ReferenceFrame.SCENE
        assert _relation(graph, "o2", RelationType.IN_FRONT_OF, "o1") is None

    def test_person_centric_relations_try_the_person_as_other_endpoint(self) -> None:
        annotation = _annotation(
            [
                _detection(
                    "person",
                    [0.4, 0.2, 0.6, 0.8],
                    score=0.9,
                    attributes=[Attribute(name="facing", value="toward_camera", confidence=0.9)],
                ),
                _detection("cup", [0.1, 0.3, 0.2, 0.5], score=0.8),
            ]
        )
        graph = build_scene_graph(annotation, _image())
        relation = _relation(graph, "o2", RelationType.ON_PERSONS_RIGHT, "o1")
        assert relation is not None
        assert relation.confidence > 0.5

    def test_confidence_floor_drops_unreliable_relations(self) -> None:
        annotation = _annotation(
            [
                _detection("cup", [0.1, 0.1, 0.2, 0.2], score=0.4),
                _detection("plate", [0.22, 0.12, 0.3, 0.2], score=0.4),
            ]
        )
        strict = build_scene_graph(annotation, _image())
        assert strict.relations == []
        assert "low_confidence" in strict.flags
        lenient = build_scene_graph(
            annotation, _image(), SceneGraphConfig(relations=RelationSettings(min_confidence=0.2))
        )
        assert lenient.relations
        assert all(relation.confidence >= 0.2 for relation in lenient.relations)

    def test_symmetric_relation_is_recorded_once(self) -> None:
        annotation = _annotation(
            [
                _detection("cup", [0.1, 0.1, 0.2, 0.2], score=0.9),
                _detection("plate", [0.22, 0.12, 0.3, 0.2], score=0.8),
            ]
        )
        graph = build_scene_graph(annotation, _image())
        near = [relation for relation in graph.relations if relation.predicate is RelationType.NEAR]
        assert len(near) == 1
        assert near[0].subject_id == "o1"

    def test_priority_order_decides_which_predicate_survives_a_cap(self) -> None:
        annotation = _annotation(
            [
                _detection("cup", [0.1, 0.1, 0.2, 0.2], score=0.9),
                _detection("plate", [0.3, 0.1, 0.4, 0.2], score=0.8),
            ]
        )
        near_first = SceneGraphConfig(
            relations=RelationSettings(
                priority=(RelationType.NEAR, RelationType.LEFT_OF), max_per_object=1, max_total=1
            )
        )
        left_first = SceneGraphConfig(
            relations=RelationSettings(
                priority=(RelationType.LEFT_OF, RelationType.NEAR), max_per_object=1, max_total=1
            )
        )
        assert [relation.predicate for relation in build_scene_graph(annotation, _image(), near_first).relations] == [
            RelationType.NEAR
        ]
        assert [relation.predicate for relation in build_scene_graph(annotation, _image(), left_first).relations] == [
            RelationType.LEFT_OF
        ]

    def test_caps_bound_participation_and_total(self) -> None:
        detections = [
            _detection(label, [0.05 + index * 0.15, 0.1, 0.12 + index * 0.15, 0.2], score=0.95 - index * 0.05)
            for index, label in enumerate(["cup", "plate", "bottle", "chair", "table"])
        ]
        annotation = _annotation(detections)
        capped = build_scene_graph(
            annotation,
            _image(),
            SceneGraphConfig(relations=RelationSettings(max_per_object=2, max_total=100)),
        )
        assert capped.relations
        assert max(_participation(capped).values()) <= 2
        single = build_scene_graph(
            annotation,
            _image(),
            SceneGraphConfig(relations=RelationSettings(max_per_object=10, max_total=1)),
        )
        assert len(single.relations) == 1

    def test_relation_thresholds_are_configurable(self) -> None:
        annotation = _annotation(
            [
                _detection("cup", [0.1, 0.1, 0.2, 0.2], score=0.9),
                _detection("plate", [0.3, 0.1, 0.4, 0.2], score=0.8),
            ]
        )
        strict = SceneGraphConfig(
            relations=RelationSettings(
                priority=(RelationType.LEFT_OF,), thresholds=RelationThresholds(left_right_min_center_delta=0.5)
            )
        )
        loose = SceneGraphConfig(
            relations=RelationSettings(
                priority=(RelationType.LEFT_OF,), thresholds=RelationThresholds(left_right_min_center_delta=0.01)
            )
        )
        assert _relation(build_scene_graph(annotation, _image(), strict), "o1", RelationType.LEFT_OF, "o2") is None
        assert _relation(build_scene_graph(annotation, _image(), loose), "o1", RelationType.LEFT_OF, "o2") is not None

    def test_relation_family_groups_inverses(self) -> None:
        assert relation_family(RelationType.LEFT_OF) == relation_family(RelationType.RIGHT_OF)
        assert relation_family(RelationType.NEAR) == frozenset({RelationType.NEAR})


class TestDepth:
    def test_clusters_relative_depths_into_nearest_first_layers(self) -> None:
        depths = [(0.10, 0.05), (0.12, 0.35), (0.50, 0.65), (0.55, 0.95), (0.90, 0.5)]
        detections = [
            _detection(f"object{index}", [x, 0.1, x + 0.08, 0.2], score=0.9 - index * 0.05, depth=depth)
            for index, (depth, x) in enumerate(depths)
        ]
        graph = build_scene_graph(
            _annotation(detections, geometry=_depth_geometry()),
            _image(),
            SceneGraphConfig(depth=DepthSettings(layer_gap=0.12)),
        )
        assert [layer.layer for layer in graph.depth_layers] == [0, 1, 2]
        assert [len(layer.object_ids) for layer in graph.depth_layers] == [2, 2, 1]
        assert [layer.depth_range for layer in graph.depth_layers] == [
            [pytest.approx(0.10), pytest.approx(0.12)],
            [pytest.approx(0.50), pytest.approx(0.55)],
            [pytest.approx(0.90), pytest.approx(0.90)],
        ]
        assert graph.object_by_id("o1").depth is not None
        assert graph.object_by_id("o1").depth.layer == 0
        assert graph.object_by_id("o5").depth is not None
        assert graph.object_by_id("o5").depth.layer == 2

    def test_without_depth_layers_and_depth_flag(self) -> None:
        annotation = _annotation(
            [
                _detection("cup", [0.1, 0.1, 0.2, 0.2]),
                _detection("plate", [0.5, 0.5, 0.7, 0.7], score=0.8),
            ]
        )
        graph = build_scene_graph(annotation, _image())
        assert graph.depth_layers == []
        assert [scene_object.depth for scene_object in graph.objects] == [None, None]
        assert "no_depth" in graph.flags

    def test_exact_backend_layers_win_over_clustering(self) -> None:
        detections = [
            _detection("cup", [0.1, 0.1, 0.2, 0.2], depth=0.80),
            _detection("plate", [0.3, 0.1, 0.4, 0.2], depth=0.90),
            _detection("bottle", [0.5, 0.1, 0.6, 0.2], depth=0.20),
        ]
        hints = [
            DepthLayerHint(layer=0, detection_indices=[0, 1]),
            DepthLayerHint(layer=1, detection_indices=[2]),
        ]
        annotation = _annotation(detections, geometry=_depth_geometry(), depth_layers=hints)
        graph = build_scene_graph(annotation, _image())
        assert [layer.layer for layer in graph.depth_layers] == [0, 1]
        assert [layer.object_ids for layer in graph.depth_layers] == [["o1", "o2"], ["o3"]]
        assert graph.object_by_id("o1").depth is not None
        assert graph.object_by_id("o1").depth.layer == 0
        clustered = build_scene_graph(
            annotation, _image(), SceneGraphConfig(depth=DepthSettings(layer_gap=0.12, use_backend_layers=False))
        )
        assert [layer.object_ids for layer in clustered.depth_layers] == [["o3"], ["o1", "o2"]]


class TestGeometry:
    def test_exact_3d_keeps_metric_geometry_and_skips_the_flag(self) -> None:
        annotation = _annotation(
            [
                _detection(
                    "cup",
                    [0.1, 0.1, 0.2, 0.2],
                    depth=0.2,
                    metric_depth_m=1.4,
                    position_3d=[0.2, 0.1, 1.4],
                )
            ],
            geometry=GeometryInfo(source="exact_3d", metric_geometry_available=True, units="m"),
        )
        graph = build_scene_graph(annotation, _image())
        assert graph.geometry.source == "exact_3d"
        assert graph.geometry.metric_geometry_available is True
        assert "uncalibrated_geometry" not in graph.flags
        depth = graph.object_by_id("o1").depth
        assert depth is not None
        assert depth.metric_depth_m == 1.4
        assert depth.position_3d == [0.2, 0.1, 1.4]

    def test_uncalibrated_geometry_never_claims_metric_depth(self) -> None:
        annotation = _annotation([_detection("cup", [0.1, 0.1, 0.2, 0.2], depth=0.2)], geometry=_depth_geometry())
        graph = build_scene_graph(annotation, _image())
        depth = graph.object_by_id("o1").depth
        assert depth is not None
        assert depth.metric_depth_m is None
        assert depth.position_3d is None
        assert "uncalibrated_geometry" in graph.flags

    def test_metric_claims_without_exact_geometry_are_refused(self) -> None:
        annotation = _annotation(
            [_detection("cup", [0.1, 0.1, 0.2, 0.2], depth=0.2, metric_depth_m=1.4)],
            geometry=_depth_geometry(),
        )
        with pytest.raises(ValueError, match="metric geometry"):
            build_scene_graph(annotation, _image())


class TestReferences:
    def test_distinct_labels_are_unique(self) -> None:
        annotation = _annotation(
            [
                _detection("cup", [0.1, 0.1, 0.2, 0.2]),
                _detection("plate", [0.5, 0.1, 0.7, 0.3], score=0.8),
                _detection("bottle", [0.1, 0.6, 0.2, 0.8], score=0.7),
            ]
        )
        graph = build_scene_graph(annotation, _image())
        references = [scene_object.reference for scene_object in graph.objects]
        assert all(reference is not None and reference.unique for reference in references)
        assert all(not reference.ambiguity_notes for reference in references)

    def test_distant_instances_are_unique_by_position(self) -> None:
        annotation = _annotation(
            [
                _detection("cup", [0.05, 0.1, 0.2, 0.2], score=0.9),
                _detection("cup", [0.80, 0.1, 0.95, 0.2], score=0.8),
            ]
        )
        graph = build_scene_graph(annotation, _image())
        references = [scene_object.reference for scene_object in graph.objects]
        assert all(reference is not None and reference.unique for reference in references)

    def test_distinguishing_attribute_makes_a_shared_label_unique(self) -> None:
        annotation = _annotation(
            [
                _detection(
                    "cup",
                    [0.1, 0.1, 0.2, 0.2],
                    attributes=[Attribute(name="colour", value="red", confidence=0.9)],
                ),
                _detection(
                    "cup",
                    [0.15, 0.1, 0.25, 0.2],
                    score=0.8,
                    attributes=[Attribute(name="colour", value="blue", confidence=0.9)],
                ),
            ]
        )
        graph = build_scene_graph(annotation, _image())
        first = graph.object_by_id("o1")
        assert first.reference is not None
        assert first.reference.unique
        assert first.reference.score == pytest.approx(0.9)  # min(object confidence, attribute confidence)

    def test_clustered_identical_instances_are_ambiguous(self) -> None:
        annotation = _annotation(
            [
                _detection("cup", [0.10, 0.10, 0.20, 0.20], score=0.9),
                _detection("cup", [0.12, 0.10, 0.22, 0.20], score=0.8),
                _detection("cup", [0.14, 0.10, 0.24, 0.20], score=0.7),
            ]
        )
        graph = build_scene_graph(annotation, _image())
        for scene_object in graph.objects:
            reference = scene_object.reference
            assert reference is not None
            assert not reference.unique
            assert len(reference.ambiguity_notes) == 2
            assert "3 confident instances share label 'cup'" in reference.ambiguity_notes[0]
            assert reference.score < scene_object.confidence

    def test_low_confidence_instance_is_never_unique(self) -> None:
        annotation = _annotation([_detection("cup", [0.1, 0.1, 0.2, 0.2], score=0.4)])
        graph = build_scene_graph(annotation, _image())
        reference = graph.object_by_id("o1").reference
        assert reference is not None
        assert not reference.unique
        assert "confident floor" in reference.ambiguity_notes[0]


class TestFlagsAndConfidence:
    def test_graph_confidence_combines_its_components(self) -> None:
        annotation = _annotation(
            [
                _detection("cup", [0.1, 0.1, 0.2, 0.2], score=0.9, depth=0.2, depth_confidence=0.8),
                _detection("plate", [0.5, 0.1, 0.7, 0.3], score=0.8, depth=0.6, depth_confidence=0.9),
            ],
            geometry=_depth_geometry(),
        )
        graph = build_scene_graph(annotation, _image())
        relation_confidence = sum(relation.confidence for relation in graph.relations) / len(graph.relations)
        expected = 0.35 * 0.85 + 0.25 * 0.85 + 0.25 * ((0.8 + 0.9) / 2) + 0.15 * relation_confidence
        assert graph.confidence == pytest.approx(expected)
        without_depth = build_scene_graph(_annotation([_detection("cup", [0.1, 0.1, 0.2, 0.2], score=0.9)]), _image())
        assert graph.confidence > without_depth.confidence

    def test_crowded_and_empty_graphs_carry_flags(self) -> None:
        detections = [
            _detection(
                f"object{index}",
                [0.05 + index * 0.18, 0.1, 0.15 + index * 0.18, 0.3],
                score=0.9 - index * 0.05,
            )
            for index in range(4)
        ]
        crowded = build_scene_graph(
            _annotation(detections), _image(), SceneGraphConfig(flags=FlagSettings(crowded_object_count=4))
        )
        assert "crowded" in crowded.flags
        roomy = build_scene_graph(
            _annotation(detections), _image(), SceneGraphConfig(flags=FlagSettings(crowded_object_count=5))
        )
        assert "crowded" not in roomy.flags
        empty = build_scene_graph(_annotation([]), _image())
        assert empty.objects == []
        assert empty.relations == []
        assert empty.confidence == 0.0
        assert {"no_objects", "no_depth", "low_confidence", "uncalibrated_geometry"} <= set(empty.flags)

    def test_low_confidence_floor_is_configurable(self) -> None:
        annotation = _annotation(
            [_detection("cup", [0.1, 0.1, 0.2, 0.2], score=0.6, depth=0.2)], geometry=_depth_geometry()
        )
        strict = build_scene_graph(
            annotation, _image(), SceneGraphConfig(flags=FlagSettings(low_confidence_floor=0.95))
        )
        assert "low_confidence" in strict.flags
        lenient = build_scene_graph(
            annotation, _image(), SceneGraphConfig(flags=FlagSettings(low_confidence_floor=0.1))
        )
        assert "low_confidence" not in lenient.flags


class TestProvenanceAndRoundTrip:
    def test_provenance_is_deterministic_and_config_sensitive(self) -> None:
        annotation = _annotation([_detection("cup", [0.1, 0.1, 0.2, 0.2], depth=0.2)], geometry=_depth_geometry())
        config = SceneGraphConfig(provenance=ProvenanceSettings(created_at="2026-12-09T01:02:03Z", seed=11))
        first = build_scene_graph(annotation, _image(), config)
        second = build_scene_graph(annotation, _image(), config)
        assert first.annotation.created_at == "2026-12-09T01:02:03Z"
        assert first.annotation.seed == 11
        assert first.annotation.config_hash == second.annotation.config_hash
        assert first.annotation.config_hash == content_hash(encode(config))
        changed = build_scene_graph(annotation, _image(), SceneGraphConfig(objects=ObjectFloors(min_score=0.8)))
        assert changed.annotation.config_hash != first.annotation.config_hash
        assert first.annotation.backends == _runs()

    def test_graph_round_trips_through_the_schema(self) -> None:
        annotation = _annotation(
            [
                _detection("table", [0.05, 0.05, 0.95, 0.95], score=0.9, depth=0.6),
                _detection(
                    "cup",
                    [0.4, 0.4, 0.5, 0.5],
                    score=0.8,
                    depth=0.1,
                    attributes=[Attribute(name="colour", value="red", confidence=0.9)],
                    aliases=["mug"],
                ),
            ],
            geometry=GeometryInfo(source="exact_3d", metric_geometry_available=True, units="m"),
        )
        graph = build_scene_graph(annotation, _image())
        graph.validate()
        reloaded = SceneGraph.from_dict(graph.to_dict())
        assert reloaded == graph

    def test_build_accepts_none_and_mapping_configs(self) -> None:
        annotation = _annotation([_detection("cup", [0.1, 0.1, 0.2, 0.2])])
        default = build_scene_graph(annotation, _image())
        explicit = SceneGraphBuilder(SceneGraphConfig()).build(annotation, _image())
        from_mapping = build_scene_graph(annotation, _image(), {"objects": {"min_score": 0.5}})
        assert default.objects[0].object_id == explicit.objects[0].object_id
        assert from_mapping.annotation.config_hash != default.annotation.config_hash
        with pytest.raises(ValueError, match="unknown key"):
            build_scene_graph(annotation, _image(), {"nope": {}})
