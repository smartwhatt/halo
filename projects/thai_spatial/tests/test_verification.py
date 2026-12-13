"""Tests for the independent deterministic verifier and its stable rejection codes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest

from thai_spatial.config import load_config
from thai_spatial.data.generation.generate import GenerationSettings, _candidate_record
from thai_spatial.data.generation.render import DIRECTION_WORD_TH, FRAME_MARKER_TH
from thai_spatial.data.generation.sketches import enumerate_sketches
from thai_spatial.data.generation.verifier import (
    CHECK_NAMES,
    REJECTION_CODES,
    VerifierConfig,
    verify_record,
)
from thai_spatial.paths import PROJECT_ROOT
from thai_spatial.schemas import (
    AnnotationProvenance,
    AnswerType,
    Attribute,
    BackendRun,
    DepthInfo,
    DetectionRef,
    DifficultyBand,
    Domain,
    GeometryInfo,
    QARecord,
    RelationType,
    SceneGraph,
    SceneObject,
    VerificationInfo,
    VerificationStatus,
    VerifierKind,
)
from thai_spatial.spatial.programs import (
    DIRECTION_AXES,
    direction_for_relation,
    execute_program,
    parse_program,
    symbolic_answer,
)

TIMESTAMP = "2026-12-09T00:00:00Z"
CONFIG_PATH = PROJECT_ROOT / "configs" / "data" / "generation.yaml"

EXPECTED_CHECK_NAMES = (
    "program_parses",
    "program_canonical",
    "program_reexecutes",
    "answer_type_matches",
    "required_objects_present",
    "references_unique",
    "answer_parses",
    "question_grounded",
    "no_linguistic_shortcut",
    "no_metric_overclaim",
    "frame_explicit",
    "thai_naturalness",
    "reasoning_grounded",
    "difficulty_features_match",
    "difficulty_band_matches",
)


def _object(
    object_id: str,
    label: str,
    label_th: str,
    bbox: list[float],
    *,
    confidence: float = 0.92,
    depth: float | None = None,
    layer: int = 0,
    attributes: list[Attribute] | None = None,
) -> SceneObject:
    return SceneObject(
        object_id=object_id,
        label=label,
        label_th=label_th,
        bbox=bbox,
        detection=DetectionRef(backend="synthetic", score=confidence),
        confidence=confidence,
        depth=None if depth is None else DepthInfo(relative_depth=depth, layer=layer, confidence=confidence),
        attributes=attributes or [],
    )


def _scene(objects: list[SceneObject]) -> SceneGraph:
    return SceneGraph(
        image_id="img_" + "a" * 16,
        image_size=[1024, 768],
        objects=objects,
        relations=[],
        depth_layers=[],
        geometry=GeometryInfo(source="estimated_relative", metric_geometry_available=False),
        annotation=AnnotationProvenance(
            created_at=TIMESTAMP,
            pipeline_version="0.1.0",
            config_hash="deadbeefdeadbeef",
            backends=[BackendRun(task="sidecar", model="synthetic", revision="1")],
        ),
        confidence=0.9,
    )


def _rich_scene() -> SceneGraph:
    return _scene(
        [
            _object("o1", "box", "กล่อง", [0.05, 0.05, 0.45, 0.6], depth=0.85, layer=2),
            _object("o2", "ball", "ลูกบอล", [0.15, 0.2, 0.25, 0.3], depth=0.10, layer=0),
            _object("o3", "cup", "ถ้วย", [0.5, 0.5, 0.58, 0.6], depth=0.30, layer=1),
            _object("o6", "plate", "จาน", [0.5, 0.1, 0.72, 0.3], depth=0.50, layer=1),
            _object("o7", "chair", "เก้าอี้", [0.3, 0.7, 0.45, 0.95], depth=0.70, layer=2),
            _object(
                "o8",
                "person",
                "คน",
                [0.85, 0.2, 0.95, 0.85],
                depth=0.60,
                layer=2,
                attributes=[Attribute(name="facing", value="toward_camera", confidence=0.9)],
            ),
        ]
    )


def _settings() -> GenerationSettings:
    return GenerationSettings.from_resolved(load_config(CONFIG_PATH))


def _verified_records(scene: SceneGraph) -> list[QARecord]:
    """Every sketch that renders and verifies, with its verification attached."""
    settings = _settings()
    records: list[QARecord] = []
    for sketch in enumerate_sketches(scene, settings.sketch):
        candidate = _candidate_record(
            sketch,
            scene,
            settings=settings,
            created_at=TIMESTAMP,
            domain=Domain.RENDERED,
            split="train",
            seed=settings.seed,
            rejections=[],
        )
        if candidate is None:
            continue
        info = verify_record(
            candidate,
            scene,
            config=settings.verifier,
            difficulty_config=settings.difficulty,
            thresholds=settings.sketch.relation_thresholds,
            checked_at=TIMESTAMP,
        )
        if info.status is not VerificationStatus.VERIFIED:
            continue
        records.append(replace(candidate, verification=info))
    return records


def _record_of_type(records: list[QARecord], answer_type: AnswerType) -> QARecord:
    for record in records:
        if record.answer_symbolic.type is answer_type:
            return record
    raise AssertionError(f"no record with answer type {answer_type.value}")


def _verify(record: QARecord, scene: SceneGraph) -> VerificationInfo:
    settings = _settings()
    return verify_record(
        record,
        scene,
        config=settings.verifier,
        difficulty_config=settings.difficulty,
        thresholds=settings.sketch.relation_thresholds,
        checked_at=TIMESTAMP,
    )


def _failed_check_names(record: QARecord, scene: SceneGraph) -> set[str]:
    info = _verify(record, scene)
    return {check.name for check in info.checks if not check.passed}


def test_check_names_are_the_stable_code_roster() -> None:
    assert CHECK_NAMES == EXPECTED_CHECK_NAMES
    assert REJECTION_CODES == CHECK_NAMES


def test_every_generated_record_passes_every_check() -> None:
    scene = _rich_scene()
    records = _verified_records(scene)
    assert len(records) >= 6
    assert {record.answer_symbolic.type for record in records} >= {
        AnswerType.BOOLEAN,
        AnswerType.COUNT,
        AnswerType.DIRECTION,
        AnswerType.LABEL,
        AnswerType.ORDERED,
    }
    verifier_config = _settings().verifier
    assert isinstance(verifier_config, VerifierConfig)
    for record in records:
        info = _verify(record, scene)
        assert info.status is VerificationStatus.VERIFIED, info.notes
        assert info.verifier is VerifierKind.DETERMINISTIC
        assert tuple(check.name for check in info.checks) == CHECK_NAMES
        assert all(check.passed for check in info.checks)
        assert info.notes == []


def test_program_is_reparsed_and_must_stay_canonical() -> None:
    scene = _rich_scene()
    record = _record_of_type(_verified_records(scene), AnswerType.BOOLEAN)
    garbage = replace(record, program="(relation left_of (ref o1)")
    assert "program_parses" in _failed_check_names(garbage, scene)

    non_canonical = replace(record, program=record.program.replace("(ref", "(ref ", 1))
    failed = _failed_check_names(non_canonical, scene)
    assert "program_canonical" in failed
    assert "program_parses" not in failed


def test_reexecution_and_answer_type_are_enforced() -> None:
    scene = _rich_scene()
    records = _verified_records(scene)
    boolean = _record_of_type(records, AnswerType.BOOLEAN)
    flipped_value = not boolean.answer_symbolic.value
    flipped = replace(boolean, answer_symbolic=replace(boolean.answer_symbolic, value=flipped_value))
    assert "program_reexecutes" in _failed_check_names(flipped, scene)

    wrong_type = replace(
        boolean,
        answer_symbolic=replace(boolean.answer_symbolic, type=AnswerType.COUNT, value=1),
    )
    assert "answer_type_matches" in _failed_check_names(wrong_type, scene)


def test_required_objects_are_recomputed() -> None:
    scene = _rich_scene()
    record = _record_of_type(_verified_records(scene), AnswerType.LABEL)
    dropped = replace(record, required_objects=record.required_objects[:-1])
    assert "required_objects_present" in _failed_check_names(dropped, scene)


def test_duplicate_thai_labels_make_a_reference_ambiguous() -> None:
    scene = _rich_scene()
    records = _verified_records(scene)
    record = _record_of_type(records, AnswerType.BOOLEAN)
    first_id = record.required_objects[0]
    first_object = scene.object_by_id(first_id)
    duplicate = _object("o9", first_object.label, first_object.label_th, [0.9, 0.05, 0.95, 0.1])
    crowded_scene = _scene([*scene.objects, duplicate])
    assert "references_unique" in _failed_check_names(record, crowded_scene)


def test_answer_surface_must_parse_back_to_the_symbolic_answer() -> None:
    scene = _rich_scene()
    records = _verified_records(scene)
    boolean = _record_of_type(records, AnswerType.BOOLEAN)
    assert "answer_parses" in _failed_check_names(replace(boolean, answer_th="อาจจะ"), scene)

    ordered = _record_of_type(records, AnswerType.ORDERED)
    missing_surfaces = replace(ordered, symbolic_surfaces={})
    assert "answer_parses" in _failed_check_names(missing_surfaces, scene)
    unknown_surface = replace(ordered, symbolic_surfaces={"missing": ["ของ"]})
    assert "answer_parses" in _failed_check_names(unknown_surface, scene)
    swapped = replace(
        ordered,
        symbolic_surfaces={item: ["ผิด"] for item in ordered.symbolic_surfaces},
    )
    assert "answer_parses" in _failed_check_names(swapped, scene)


def test_question_grounding_and_frame_are_enforced() -> None:
    scene = _rich_scene()
    records = _verified_records(scene)
    boolean = _record_of_type(records, AnswerType.BOOLEAN)
    ungrounded = replace(boolean, question_th="คำถามนี้เกี่ยวกับอะไร?")
    assert "question_grounded" in _failed_check_names(ungrounded, scene)

    perspective = next(record for record in records if record.reference_frame.value == "object")
    frame_stripped = replace(
        perspective,
        question_th=perspective.question_th.replace(FRAME_MARKER_TH, ""),
    )
    assert "frame_explicit" in _failed_check_names(frame_stripped, scene)
    assert FRAME_MARKER_TH in perspective.question_th


def test_linguistic_shortcuts_are_rejected() -> None:
    scene = _rich_scene()
    records = _verified_records(scene)

    boolean = _record_of_type(records, AnswerType.BOOLEAN)
    assert "no_linguistic_shortcut" in _failed_check_names(
        replace(boolean, question_th=boolean.question_th + "ใช่?"), scene
    )

    counted = _record_of_type(records, AnswerType.COUNT)
    leaky_count = replace(counted, question_th=counted.question_th[:-1] + " 3?")
    assert "no_linguistic_shortcut" in _failed_check_names(leaky_count, scene)

    direction = _record_of_type(records, AnswerType.DIRECTION)
    predicate = direction.program.split()[1]
    partner = next(
        pair[0] if pair[1].value == predicate else pair[1]
        for pair in DIRECTION_AXES
        if predicate in (pair[0].value, pair[1].value)
    )
    partner_word = DIRECTION_WORD_TH[partner]
    leaky_direction = replace(direction, question_th=direction.question_th.replace(partner_word, ""))
    assert "no_linguistic_shortcut" in _failed_check_names(leaky_direction, scene)

    ordered = _record_of_type(records, AnswerType.ORDERED)
    answer_labels = [scene.object_by_id(item).label_th for item in ordered.answer_symbolic.value]
    leaky_order = replace(
        ordered,
        question_th=" และ".join(answer_labels) + " เรียงจากใกล้สุดไปไกลสุดเป็นลำดับใด?",
    )
    assert "no_linguistic_shortcut" in _failed_check_names(leaky_order, scene)


def test_metric_claims_need_calibrated_geometry() -> None:
    scene = _rich_scene()
    records = _verified_records(scene)
    record = _record_of_type(records, AnswerType.LABEL)
    overclaim = replace(record, reasoning_th=record.reasoning_th + " ห่าง 2 เมตร")
    assert "no_metric_overclaim" in _failed_check_names(overclaim, scene)

    calibrated = _scene(
        [
            _object("o1", "box", "กล่อง", [0.1, 0.2, 0.3, 0.5]),
            _object("o2", "cup", "ถ้วย", [0.6, 0.2, 0.8, 0.5]),
        ]
    )
    calibrated = replace(
        calibrated,
        geometry=GeometryInfo(source="exact_3d", metric_geometry_available=True, units="m"),
    )
    assert "no_metric_overclaim" not in _failed_check_names(overclaim, calibrated)


@pytest.mark.parametrize(
    "tamper",
    [
        lambda record: replace(record, question_th=record.question_th.rstrip("?")),
        lambda record: replace(record, question_th=record.question_th[:3] + "  " + record.question_th[3:]),
        lambda record: replace(record, question_th=record.question_th[:-1] + " hello?"),
        lambda record: replace(record, reasoning_th=record.reasoning_th + "?"),
        lambda record: replace(record, question_th="ก" * 400 + "?"),
    ],
)
def test_thai_naturalness_heuristics(tamper: Callable[[QARecord], QARecord]) -> None:
    scene = _rich_scene()
    record = _record_of_type(_verified_records(scene), AnswerType.BOOLEAN)
    assert "thai_naturalness" in _failed_check_names(tamper(record), scene)


def test_reasoning_must_be_grounded_and_end_with_the_answer() -> None:
    scene = _rich_scene()
    record = _record_of_type(_verified_records(scene), AnswerType.BOOLEAN)
    assert "reasoning_grounded" in _failed_check_names(replace(record, reasoning_th="ไม่ทราบ"), scene)
    assert "reasoning_grounded" in _failed_check_names(replace(record, reasoning_th=None), scene)


def test_difficulty_is_rescored_from_the_program_and_question() -> None:
    scene = _rich_scene()
    record = _record_of_type(_verified_records(scene), AnswerType.BOOLEAN)
    other_band = DifficultyBand.HARD if record.difficulty.band is not DifficultyBand.HARD else DifficultyBand.EASY
    misbanded = replace(record, difficulty=replace(record.difficulty, band=other_band))
    assert "difficulty_band_matches" in _failed_check_names(misbanded, scene)

    tampered_features = dict(record.difficulty.features)
    tampered_features["template_characters"] = tampered_features["template_characters"] + 1
    misfeatured = replace(record, difficulty=replace(record.difficulty, features=tampered_features))
    assert "difficulty_features_match" in _failed_check_names(misfeatured, scene)


def test_rejection_info_names_the_failed_check() -> None:
    scene = _rich_scene()
    record = _record_of_type(_verified_records(scene), AnswerType.BOOLEAN)
    broken = replace(record, program="not-a-program")
    info = _verify(broken, scene)
    assert info.status is VerificationStatus.REJECTED
    failed = [check for check in info.checks if not check.passed]
    assert failed
    assert any("program_parses" in note for note in info.notes)
    info.validate()


def test_generated_difficulty_uses_score_difficulty_bands() -> None:
    scene = _rich_scene()
    for record in _verified_records(scene):
        difficulty = record.difficulty
        assert difficulty.band in tuple(DifficultyBand)
        for axis in ("overall", "compositional", "perceptual", "linguistic"):
            assert 0.0 <= getattr(difficulty, axis) <= 1.0
        assert set(difficulty.features)


def test_answer_symbolic_fixture_matches_renderer() -> None:
    scene = _rich_scene()
    for record in _verified_records(scene):
        parsed = parse_program(record.program)
        result = execute_program(parsed, scene)
        expected = symbolic_answer(parsed, result)
        assert expected.to_dict() == record.answer_symbolic.to_dict()
        if record.answer_symbolic.type is AnswerType.DIRECTION:
            direction = direction_for_relation(RelationType(parsed["predicate"]))
            assert direction.value == record.answer_symbolic.value
