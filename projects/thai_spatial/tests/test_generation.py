"""End-to-end tests for deterministic sketch enumeration and Thai QA generation."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.generate_qa import build_parser, main
from thai_spatial.config import load_config
from thai_spatial.data.generation.generate import (
    GenerationSettings,
    build_stats,
    generate_scene,
)
from thai_spatial.data.generation.render import (
    DIRECTION_WORD_TH,
    FRAME_MARKER_TH,
    RenderedQuestion,
    render_answer_text,
    render_sketch,
    render_symbolic_surfaces,
)
from thai_spatial.data.generation.sketches import QuestionSketch, enumerate_sketches
from thai_spatial.data.generation.verifier import verify_record
from thai_spatial.paths import PROJECT_ROOT
from thai_spatial.schemas import (
    AnnotationProvenance,
    AnswerType,
    Attribute,
    BackendRun,
    DepthInfo,
    DetectionRef,
    DifficultyBand,
    GeometryInfo,
    QARecord,
    SceneGraph,
    SceneObject,
    SchemaError,
    TaskType,
    VerificationStatus,
    VerifierKind,
    read_jsonl,
    write_jsonl,
)
from thai_spatial.spatial.programs import (
    depth_order,
    direction_axis,
    execute_program,
    parse_program,
    program_children,
    program_hash,
    ref,
    select_label,
    serialize_program,
    symbolic_answer,
)
from thai_spatial.thai_lexicon import (
    THAI_DIGITS,
    THAI_NUMBER_WORDS,
    render_count_th,
)

TIMESTAMP = "2026-12-09T00:00:00Z"
CONFIG_PATH = PROJECT_ROOT / "configs" / "data" / "generation.yaml"
QA_ID_RE = re.compile(r"^qa_[0-9a-f]{16}$")
THAI_QUESTION_RE = re.compile(r"^[\u0e00-\u0e7f ?!.,]+$")
THAI_TEXT_RE = re.compile(r"^[\u0e00-\u0e7f ,]+$")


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


def _scene(objects: list[SceneObject], image_id: str = "img_" + "a" * 16) -> SceneGraph:
    return SceneGraph(
        image_id=image_id,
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


def _rich_scene(image_id: str = "img_" + "a" * 16) -> SceneGraph:
    return _scene(
        [
            _object("o1", "box", "กล่อง", [0.05, 0.05, 0.45, 0.6], depth=0.85, layer=2),
            _object("o2", "ball", "ลูกบอล", [0.15, 0.2, 0.25, 0.3], depth=0.10, layer=0),
            _object("o3", "cup", "ถ้วย", [0.5, 0.5, 0.58, 0.6], depth=0.30, layer=1),
            _object("o4", "cup", "ถ้วย", [0.6, 0.5, 0.68, 0.6], depth=0.30, layer=1),
            _object("o5", "cup", "ถ้วย", [0.7, 0.5, 0.78, 0.6], depth=0.30, layer=1),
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
        ],
        image_id=image_id,
    )


def _flat_scene(image_id: str = "img_" + "b" * 16) -> SceneGraph:
    return _scene(
        [
            _object("o1", "box", "กล่อง", [0.1, 0.2, 0.3, 0.5]),
            _object("o2", "cup", "ถ้วย", [0.65, 0.2, 0.85, 0.5]),
        ],
        image_id=image_id,
    )


def _settings(**changes: object) -> GenerationSettings:
    resolved = load_config(CONFIG_PATH)
    settings = GenerationSettings.from_resolved(resolved)
    return replace(settings, **changes) if changes else settings


def _render_every_task_type(scene: SceneGraph) -> dict[TaskType, tuple[QuestionSketch, RenderedQuestion]]:
    settings = _settings()
    rendered: dict[TaskType, tuple[QuestionSketch, RenderedQuestion]] = {}
    for sketch in enumerate_sketches(scene, settings.sketch):
        if sketch.task_type in rendered:
            continue
        result = execute_program(sketch.program, scene, thresholds=settings.sketch.relation_thresholds)
        rendered[sketch.task_type] = (sketch, render_sketch(sketch, result, scene, settings.render))
    return rendered


def test_sketch_enumeration_is_deterministic_capped_and_deduplicated() -> None:
    scene = _rich_scene()
    settings = _settings()
    first = enumerate_sketches(scene, settings.sketch)
    second = enumerate_sketches(scene, settings.sketch)
    assert [sketch.program_hash for sketch in first] == [sketch.program_hash for sketch in second]
    assert len(first) <= settings.sketch.max_per_scene
    assert len({sketch.program_hash for sketch in first}) == len(first)
    per_type: dict[TaskType, int] = {}
    for sketch in first:
        per_type[sketch.task_type] = per_type.get(sketch.task_type, 0) + 1
        assert per_type[sketch.task_type] <= settings.sketch.cap_for(sketch.task_type)
    assert len(per_type) >= 6
    assert TaskType.SPATIAL_COUNTING in per_type
    assert TaskType.PERSPECTIVE in per_type


def test_every_sketch_executes_and_names_its_objects() -> None:
    scene = _rich_scene()
    settings = _settings()
    for sketch in enumerate_sketches(scene, settings.sketch):
        result = execute_program(sketch.program, scene, thresholds=settings.sketch.relation_thresholds)
        assert result.steps
        assert sketch.required_objects
        for object_id in sketch.required_objects:
            scene.object_by_id(object_id)


def test_render_covers_every_task_type_with_grounded_thai() -> None:
    rendered = _render_every_task_type(_rich_scene())
    assert len(rendered) >= 7
    for task_type, (sketch, rendered_question) in rendered.items():
        question = rendered_question.question_th
        assert question.endswith("?"), task_type
        assert THAI_QUESTION_RE.fullmatch(question), (task_type, question)
        assert "  " not in question
        assert rendered_question.answer_aliases_th
        assert rendered_question.answer_th in rendered_question.answer_aliases_th
        for object_id in sketch.required_objects:
            label_th = _rich_scene().object_by_id(object_id).label_th
            assert label_th in rendered_question.reasoning_th, (task_type, label_th)
        assert rendered_question.reasoning_th.endswith(rendered_question.answer_th)
        assert "คำตอบคือ" in rendered_question.reasoning_th
        if task_type is TaskType.PERSPECTIVE:
            assert FRAME_MARKER_TH in question
        if sketch.program["op"] == "relation" and sketch.program.get("answer") == "direction":
            first, second = direction_axis(sketch.program["predicate"])
            assert DIRECTION_WORD_TH[first] in question
            assert DIRECTION_WORD_TH[second] in question


def test_counting_questions_never_leak_the_count() -> None:
    scene = _rich_scene()
    settings = _settings()
    rendered_any = False
    for sketch in enumerate_sketches(scene, settings.sketch):
        if sketch.task_type is not TaskType.SPATIAL_COUNTING:
            continue
        result = execute_program(sketch.program, scene, thresholds=settings.sketch.relation_thresholds)
        rendered = render_sketch(sketch, result, scene, settings.render)
        question = rendered.question_th
        rendered_any = True
        assert not any(character.isdigit() or character in THAI_DIGITS for character in question)
        stripped = question
        for object_id in sketch.required_objects:
            stripped = stripped.replace(scene.object_by_id(object_id).label_th, "")
        for word in THAI_NUMBER_WORDS.values():
            assert word not in stripped, (word, question)
        assert rendered.answer_th == render_count_th(int(result.value))
        assert THAI_TEXT_RE.fullmatch(rendered.answer_th)
    assert rendered_any


def test_list_answers_render_item_lists_and_keep_symbolic_ids() -> None:
    scene = _scene(
        [
            _object("o1", "fruit", "แอปเปิล", [0.1, 0.1, 0.2, 0.2], depth=0.2),
            _object("o2", "fruit", "กล้วย", [0.5, 0.1, 0.6, 0.2], depth=0.6),
        ]
    )
    as_set = select_label("fruit")
    set_result = execute_program(as_set, scene)
    set_answer = symbolic_answer(as_set, set_result)
    assert set_answer.type is AnswerType.SET
    assert set_answer.value == ["o1", "o2"]
    rendered_set = render_answer_text(as_set, set_answer, set_result, scene)
    assert rendered_set.answer_th == "กล้วย, แอปเปิล"
    assert render_symbolic_surfaces(set_answer, set_result) == {
        "o1": ["แอปเปิล"],
        "o2": ["กล้วย"],
    }

    ordered = depth_order([ref("o1"), ref("o2")])
    ordered_result = execute_program(ordered, scene)
    ordered_answer = symbolic_answer(ordered, ordered_result)
    assert ordered_answer.type is AnswerType.ORDERED
    assert ordered_answer.value == ["o1", "o2"]
    rendered_ordered = render_answer_text(ordered, ordered_answer, ordered_result, scene)
    assert rendered_ordered.answer_th == "แอปเปิล, กล้วย"
    assert render_symbolic_surfaces(ordered_answer, ordered_result) == {
        "o1": ["แอปเปิล"],
        "o2": ["กล้วย"],
    }


def test_generate_scene_returns_verified_records_covering_bands() -> None:
    scene = _rich_scene()
    settings = _settings()
    outcome = generate_scene(scene, settings=settings, created_at=TIMESTAMP)
    assert 1 <= len(outcome.records) <= 3
    assert {record.difficulty.band for record in outcome.records} == {
        DifficultyBand.EASY,
        DifficultyBand.MEDIUM,
        DifficultyBand.HARD,
    }
    for record in outcome.records:
        record.validate()
        assert record.verification.status is VerificationStatus.VERIFIED
        assert record.verification.verifier is VerifierKind.DETERMINISTIC
        assert record.split == "train"
        assert record.generation.method == "program_first"
        assert record.generation.generator_version == "0.1.0"
        assert record.generation.config_hash == settings.config_hash
        assert record.generation.seed == settings.seed
        assert QA_ID_RE.fullmatch(record.qa_id)
        program = parse_program(record.program)
        assert serialize_program(program) == record.program

        replayed = execute_program(program, scene, thresholds=settings.sketch.relation_thresholds)
        assert symbolic_answer(program, replayed).to_dict() == record.answer_symbolic.to_dict()
        assert record.symbolic_surfaces == {}
        assert required_objects_present(record, scene)


def required_objects_present(record: QARecord, scene: SceneGraph) -> bool:
    return all(
        any(scene_object.object_id == object_id for scene_object in scene.objects)
        for object_id in record.required_objects
    )


def test_generate_scene_round_trips_list_surfaces() -> None:
    scene = _rich_scene()
    settings = _settings(per_scene_max_questions=12)
    outcome = generate_scene(scene, settings=settings, created_at=TIMESTAMP)
    assert len(outcome.records) >= 4
    assert len({record.task_type for record in outcome.records}) >= 4
    assert any(record.answer_symbolic.type is AnswerType.ORDERED for record in outcome.records)
    for record in outcome.records:
        if record.answer_symbolic.type not in (AnswerType.SET, AnswerType.ORDERED):
            assert record.symbolic_surfaces == {}
            continue
        surfaces = record.symbolic_surfaces
        assert sorted(surfaces) == sorted(record.answer_symbolic.value)
        for item in record.answer_symbolic.value:
            scene_object = scene.object_by_id(item)
            assert scene_object.label_th in surfaces[item]
            assert surfaces[item]
        items = [item.strip() for item in record.answer_th.split(",")]
        resolved = [surfaces[item][0] for item in record.answer_symbolic.value]
        if record.answer_symbolic.type is AnswerType.ORDERED:
            assert items == resolved
        else:
            assert sorted(items) == sorted(resolved)


def test_same_seed_same_output_and_generation_is_reproducible() -> None:
    scene = _rich_scene()
    settings = _settings()
    first = generate_scene(scene, settings=settings, created_at=TIMESTAMP)
    second = generate_scene(scene, settings=settings, created_at=TIMESTAMP)
    assert [record.to_dict() for record in first.records] == [record.to_dict() for record in second.records]
    assert first.rejections == second.rejections
    assert first.sketches == second.sketches


def test_generation_never_fabricates_when_evidence_is_missing() -> None:
    low_confidence = _scene(
        [
            _object("o1", "box", "กล่อง", [0.1, 0.2, 0.3, 0.5], confidence=0.1),
            _object("o2", "cup", "ถ้วย", [0.6, 0.2, 0.8, 0.5], confidence=0.1),
        ]
    )
    settings = _settings()
    outcome = generate_scene(low_confidence, settings=settings, created_at=TIMESTAMP)
    assert outcome.records == []
    assert outcome.sketches == 0

    flat = _flat_scene()
    flat_outcome = generate_scene(flat, settings=settings, created_at=TIMESTAMP)
    assert all(record.task_type is not TaskType.DEPTH_ORDER for record in flat_outcome.records)


def test_ambiguous_thai_labels_are_never_used_as_singleton_references() -> None:
    scene = _scene(
        [
            _object("o1", "cup", "ถ้วย", [0.1, 0.1, 0.2, 0.2], depth=0.2),
            _object("o2", "cup", "ถ้วย", [0.5, 0.1, 0.6, 0.2], depth=0.6),
            _object("o3", "plate", "จาน", [0.3, 0.5, 0.6, 0.7], depth=0.9),
        ]
    )
    settings = _settings(per_scene_max_questions=8)
    outcome = generate_scene(scene, settings=settings, created_at=TIMESTAMP)
    ambiguous = {"o1", "o2"}
    for record in outcome.records:
        algorithm = parse_program(record.program)
        for node in _walk(algorithm):
            if node["op"] == "ref":
                assert node["object_id"] not in ambiguous, record.question_th


def _walk(program: dict) -> list[dict]:
    nodes = list(program_children(program))
    descendants = [descendant for child in nodes for descendant in _walk(child)]
    return [*descendants, program]


def test_stats_are_consistent_with_records_and_rejections() -> None:
    settings = _settings()
    outcomes = [
        generate_scene(_rich_scene(), settings=settings, created_at=TIMESTAMP),
        generate_scene(_flat_scene(), settings=settings, created_at=TIMESTAMP),
    ]
    stats = build_stats(outcomes, settings=settings, scenes_total=2, seed=settings.seed, split="train")
    records = sum(len(outcome.records) for outcome in outcomes)
    assert stats["records"] == records
    assert sum(stats["by_task_type"].values()) == records
    assert sum(stats["by_difficulty_band"].values()) == records
    assert stats["config_hash"] == settings.config_hash
    assert stats["generator_version"] == "0.1.0"
    assert sum(stats["rejections"].values()) == sum(len(outcome.rejections) for outcome in outcomes)


def test_cli_writes_qa_stats_snapshot_and_is_reproducible(tmp_path: Path) -> None:
    scenes = [_rich_scene(), _flat_scene()]
    scenes_path = tmp_path / "scenes.jsonl"
    write_jsonl(scenes_path, scenes)
    first_output = tmp_path / "first.jsonl"
    second_output = tmp_path / "second.jsonl"
    arguments = [
        "--scenes",
        str(scenes_path),
        "--config",
        str(CONFIG_PATH),
        "--seed",
        "7",
        "--created-at",
        TIMESTAMP,
    ]
    assert main([*arguments, "--output", str(first_output)]) == 0
    assert main([*arguments, "--output", str(second_output)]) == 0

    assert first_output.read_bytes() == second_output.read_bytes()
    records = list(read_jsonl(first_output, QARecord))
    assert records
    stats = json.loads((tmp_path / "first.stats.json").read_text(encoding="utf-8"))
    assert stats["records"] == len(records)
    assert stats["records_written"] == len(records)
    assert stats["scenes_processed"] == len(scenes)
    assert sum(stats["by_task_type"].values()) == len(records)
    assert (tmp_path / "config.resolved.yaml").is_file()
    assert (tmp_path / "config.sha256").is_file()


def test_cli_fails_loud_on_a_schema_error(tmp_path: Path) -> None:
    scenes_path = tmp_path / "broken.jsonl"
    scenes_path.write_text('{"image_id": "not-an-image-id"}\n', encoding="utf-8")
    with pytest.raises(SchemaError):
        main(
            [
                "--scenes",
                str(scenes_path),
                "--config",
                str(CONFIG_PATH),
                "--output",
                str(tmp_path / "out.jsonl"),
            ]
        )


def test_cli_help_is_available() -> None:
    with pytest.raises(SystemExit) as exit_info:
        build_parser().parse_args(["--help"])
    assert exit_info.value.code == 0


def test_rendered_answer_puts_canonical_surface_first() -> None:
    scene = _rich_scene()
    settings = _settings()
    sketch = next(
        sketch
        for sketch in enumerate_sketches(scene, settings.sketch)
        if sketch.task_type is TaskType.RELATIVE_POSITION
    )
    result = execute_program(sketch.program, scene, thresholds=settings.sketch.relation_thresholds)
    rendered = render_sketch(sketch, result, scene, settings.render)
    assert rendered.answer_aliases_th[0] == rendered.answer_th


def test_program_hash_is_record_identity_dedup() -> None:
    scene = _rich_scene()
    settings = _settings()
    sketches = enumerate_sketches(scene, settings.sketch)
    assert len({program_hash(sketch.program) for sketch in sketches}) == len(sketches)


def test_rich_and_flat_scenes_use_different_evidence() -> None:
    settings = _settings()
    rich = generate_scene(_rich_scene(), settings=settings, created_at=TIMESTAMP)
    flat = generate_scene(_flat_scene(), settings=settings, created_at=TIMESTAMP)
    assert {record.image_id for record in rich.records} == {"img_" + "a" * 16}
    assert {record.image_id for record in flat.records} == {"img_" + "b" * 16}


def test_verify_generated_record_again_is_verified() -> None:
    scene = _rich_scene()
    settings = _settings(per_scene_max_questions=8)
    outcome = generate_scene(scene, settings=settings, created_at=TIMESTAMP)
    assert outcome.records
    for record in outcome.records:
        record.validate()
        info = verify_record(
            record,
            scene,
            config=settings.verifier,
            difficulty_config=settings.difficulty,
            thresholds=settings.sketch.relation_thresholds,
            checked_at=TIMESTAMP,
        )
        assert info.status is VerificationStatus.VERIFIED, info.notes
