"""Tests for the functional program language: canonical form, execution and answers."""

from __future__ import annotations

import pytest

from thai_spatial.schemas import (
    AnnotationProvenance,
    AnswerType,
    Attribute,
    BackendRun,
    DepthInfo,
    DetectionRef,
    Direction,
    GeometryInfo,
    RelationType,
    SceneGraph,
    SceneObject,
    SymbolicAnswer,
)
from thai_spatial.spatial.programs import (
    AmbiguousDepthOrderError,
    AmbiguousSelectionError,
    AmbiguousSizeComparisonError,
    EmptySelectionError,
    InvalidProgramError,
    MissingEvidenceError,
    NoAnswerEvidenceError,
    ProgramError,
    ProgramParseError,
    UnknownObjectError,
    UnresolvableLabelError,
    answer_type,
    closer,
    compare_area,
    count,
    depth_order,
    direction_axis,
    direction_for_relation,
    execute_program,
    exists,
    logical_and,
    logical_or,
    negate,
    parse_evidence,
    parse_program,
    program_children,
    program_hash,
    ref,
    relation,
    required_object_ids,
    select_attr,
    select_label,
    serialize_program,
    symbolic_answer,
    validate_program,
)

TIMESTAMP = "2026-12-09T00:00:00Z"

#: Hash fixtures pin the canonical serialization; a serializer change must bump them.
LEFT_OF_O1_O2 = "(relation left_of (ref o1) (ref o2))"
LEFT_OF_HASH = "53e18336df2ba39b016295c8a83fc2eadabb697d5a99f177f816133edda29ca1"
DIRECTION_HASH = "05456ffbb111cda3769c7f3544caaf9f776b26f1523071c274f2666c5b2ea6b0"
THAI_LABEL_HASH = "2969b00b8f07e9023b5b37e5cd1453f9e51268efb764a2736a86b7355190aac9"
CHAIN_HASH = "9abeb26f88a18a2c3862ec102b7d2c1a990668f6c4799bd69106e57fbb90e42d"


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


def _rich_scene() -> SceneGraph:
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
        ]
    )


def _flat_scene() -> SceneGraph:
    """Two confident objects with no depth evidence and a decided left/right axis."""
    return _scene(
        [
            _object("o1", "box", "กล่อง", [0.1, 0.2, 0.3, 0.5], depth=None),
            _object("o2", "cup", "ถ้วย", [0.65, 0.2, 0.85, 0.5], depth=None),
        ]
    )


def _every_op_program() -> list[tuple[str, dict]]:
    return [
        ("ref", ref("o1")),
        ("select_label", select_label("ถ้วย")),
        ("select_label_spaces", select_label("coffee cup")),
        ("select_attr", select_attr("person", "facing", "toward_camera")),
        ("relation", relation(RelationType.LEFT_OF, ref("o1"), ref("o2"))),
        (
            "relation_direction",
            relation(RelationType.LEFT_OF, ref("o1"), ref("o2"), answer="direction"),
        ),
        ("count", count(select_label("cup"))),
        ("exists", exists(select_label("cup"))),
        ("depth_order", depth_order([ref("o1"), ref("o2"), ref("o3")])),
        ("closer", closer(ref("o1"), ref("o2"))),
        ("compare_area", compare_area(ref("o1"), ref("o2"))),
        ("and", logical_and([relation("left_of", ref("o1"), ref("o2")), exists(ref("o3"))])),
        ("or", logical_or([relation("left_of", ref("o1"), ref("o2")), exists(ref("o3"))])),
        ("not", negate(relation("left_of", ref("o1"), ref("o2")))),
    ]


@pytest.mark.parametrize(("name", "program"), _every_op_program())
def test_every_op_round_trips_exactly(name: str, program: dict) -> None:
    text = serialize_program(program)
    parsed = parse_program(text)
    assert parsed == program, name
    assert serialize_program(parsed) == text
    assert program_hash(parsed) == program_hash(program)


def test_canonical_program_text_and_hash_are_pinned() -> None:
    left_of = relation(RelationType.LEFT_OF, ref("o1"), ref("o2"))
    assert serialize_program(left_of) == LEFT_OF_O1_O2
    assert program_hash(left_of) == LEFT_OF_HASH

    as_direction = relation("left_of", ref("o1"), ref("o2"), answer="direction")
    assert serialize_program(as_direction) == "(relation left_of (ref o1) (ref o2) answer=direction)"
    assert program_hash(as_direction) == DIRECTION_HASH
    assert program_hash(as_direction) != LEFT_OF_HASH

    thai = select_label("ถ้วย")
    assert serialize_program(thai) == '(select_label "ถ้วย")'
    assert program_hash(thai) == THAI_LABEL_HASH

    chain = logical_and([relation("left_of", ref("o1"), ref("o2")), relation("above", ref("o2"), ref("o3"))])
    assert program_hash(chain) == CHAIN_HASH


def test_validate_program_canonicalizes_and_rejects_defaults() -> None:
    assert validate_program({"op": "relation", "predicate": "left_of", "subject": ref("o1"), "object": ref("o2")}) == (
        relation("left_of", ref("o1"), ref("o2"))
    )
    with pytest.raises(InvalidProgramError):
        validate_program(
            {"op": "relation", "predicate": "left_of", "subject": ref("o1"), "object": ref("o2"), "answer": "boolean"}
        )


@pytest.mark.parametrize(
    "text",
    [
        "",
        "(relation left_of (ref o1))",
        "(bogus (ref o1))",
        "(relation nope (ref o1) (ref o2))",
        "(relation left_of (ref o1) (ref o2)) trailing",
        "(not (count (ref o1)))",
        "(ref oX)",
        "(depth_order (ref o1))",
        "(select_label)",
        '(select_label "unterminated)',
        "(count (ref o1) (ref o2))",
    ],
)
def test_parse_rejects_malformed_programs(text: str) -> None:
    with pytest.raises(ProgramError):
        parse_program(text)


def test_parse_errors_are_typed() -> None:
    with pytest.raises(ProgramParseError):
        parse_program("(relation left_of (ref o1))")
    with pytest.raises(InvalidProgramError):
        parse_program("(relation nope (ref o1) (ref o2))")


def test_execute_every_operator() -> None:
    scene = _rich_scene()

    assert execute_program(ref("o1"), scene).value == ["o1"]
    assert execute_program(select_label("cup"), scene).value == ["o3", "o4", "o5"]
    assert execute_program(select_attr("person", "facing", "toward_camera"), scene).value == ["o8"]
    assert execute_program(relation("right_of", ref("o1"), ref("o2")), scene).value is True
    assert execute_program(relation("left_of", ref("o1"), ref("o2")), scene).value is False
    assert execute_program(count(select_label("cup")), scene).value == 3
    assert execute_program(exists(select_label("cup")), scene).value is True
    assert execute_program(depth_order([ref("o7"), ref("o2"), ref("o6")]), scene).value == ["o2", "o6", "o7"]
    assert execute_program(closer(ref("o2"), ref("o1")), scene).value == "ball"
    assert execute_program(compare_area(ref("o2"), ref("o1")), scene).value == "box"
    conjunction = logical_and([relation("right_of", ref("o1"), ref("o2")), exists(ref("o3"))])
    disjunction = logical_or([relation("left_of", ref("o1"), ref("o2")), exists(ref("o3"))])
    assert execute_program(conjunction, scene).value is True
    assert execute_program(disjunction, scene).value is True
    assert execute_program(negate(relation("left_of", ref("o1"), ref("o2"))), scene).value is True


def test_execution_records_an_ordered_trace_with_evidence() -> None:
    scene = _rich_scene()
    program = logical_and([relation("right_of", ref("o1"), ref("o2")), relation("above", ref("o6"), ref("o7"))])
    result = execute_program(program, scene)
    assert [step.op for step in result.steps] == [
        "ref",
        "ref",
        "relation",
        "ref",
        "ref",
        "relation",
        "and",
    ]
    assert result.steps[-1].op == "and"
    relation_step = result.steps[2]
    evidence = parse_evidence(relation_step.evidence)
    assert evidence["predicate"] == "right_of"
    assert evidence["holds"] == "true"
    assert evidence["frame"] == "image"
    assert float(evidence["confidence"]) > 0.6
    assert relation_step.object_ids == ("o1", "o2")


def test_relation_returns_unknown_when_depth_evidence_is_absent() -> None:
    scene = _flat_scene()
    result = execute_program(relation(RelationType.IN_FRONT_OF, ref("o1"), ref("o2")), scene)
    assert result.value is None
    evidence = parse_evidence(result.steps[-1].evidence)
    assert evidence["holds"] == "unknown"
    with pytest.raises(NoAnswerEvidenceError):
        symbolic_answer(relation(RelationType.IN_FRONT_OF, ref("o1"), ref("o2")), result)


def test_tristate_logic_never_turns_missing_evidence_into_a_claim() -> None:
    scene = _flat_scene()
    unknown = relation(RelationType.IN_FRONT_OF, ref("o1"), ref("o2"))
    true_relation = relation("left_of", ref("o1"), ref("o2"))
    false_relation = relation("left_of", ref("o2"), ref("o1"))

    def truth(program: dict) -> bool | None:
        return execute_program(program, scene).value

    assert truth(unknown) is None
    assert truth(negate(unknown)) is None
    assert truth(logical_and([true_relation, unknown])) is None
    assert truth(logical_and([false_relation, unknown])) is False
    assert truth(logical_or([true_relation, unknown])) is True
    assert truth(logical_or([false_relation, unknown])) is None
    assert truth(negate(true_relation)) is False
    assert truth(negate(false_relation)) is True


def test_singleton_operands_raise_typed_ambiguity_errors() -> None:
    scene = _rich_scene()
    with pytest.raises(AmbiguousSelectionError) as ambiguous:
        execute_program(relation("left_of", select_label("cup"), ref("o1")), scene)
    assert ambiguous.value.code == "ambiguous_selection"

    with pytest.raises(EmptySelectionError) as empty:
        execute_program(relation("left_of", select_label("dragon"), ref("o1")), scene)
    assert empty.value.code == "empty_selection"

    with pytest.raises(UnknownObjectError) as unknown:
        execute_program(ref("o99"), scene)
    assert unknown.value.code == "unknown_object"

    assert execute_program(count(select_label("cup")), scene).value == 3


def test_depth_and_size_errors_are_typed() -> None:
    flat = _flat_scene()
    with pytest.raises(MissingEvidenceError) as missing:
        execute_program(depth_order([ref("o1"), ref("o2")]), flat)
    assert missing.value.code == "missing_evidence"

    with pytest.raises(MissingEvidenceError):
        execute_program(closer(ref("o1"), ref("o2")), flat)

    close_depths = _scene(
        [
            _object("o1", "box", "กล่อง", [0.1, 0.2, 0.3, 0.5], depth=0.50),
            _object("o2", "cup", "ถ้วย", [0.6, 0.2, 0.8, 0.5], depth=0.51),
        ]
    )
    with pytest.raises(AmbiguousDepthOrderError) as ambiguous_depth:
        execute_program(depth_order([ref("o1"), ref("o2")]), close_depths)
    assert ambiguous_depth.value.code == "ambiguous_depth_order"

    same_size = _scene(
        [
            _object("o1", "box", "กล่อง", [0.1, 0.2, 0.3, 0.4]),
            _object("o2", "cup", "ถ้วย", [0.6, 0.2, 0.8, 0.4]),
        ]
    )
    with pytest.raises(AmbiguousSizeComparisonError) as ambiguous_size:
        execute_program(compare_area(ref("o1"), ref("o2")), same_size)
    assert ambiguous_size.value.code == "ambiguous_size_comparison"

    duplicate = depth_order([ref("o1"), ref("o1")])
    with pytest.raises(InvalidProgramError) as invalid:
        execute_program(duplicate, _rich_scene())
    assert invalid.value.code == "invalid_program"


def test_program_children_and_axis_helpers() -> None:
    node = logical_and([relation("left_of", ref("o1"), ref("o2")), relation("above", ref("o2"), ref("o3"))])
    children = program_children(node)
    assert [child["op"] for child in children] == ["relation", "relation"]
    assert program_children(ref("o1")) == ()

    assert direction_axis(RelationType.RIGHT_OF) == (RelationType.LEFT_OF, RelationType.RIGHT_OF)
    assert direction_axis(RelationType.BEHIND) == (RelationType.IN_FRONT_OF, RelationType.BEHIND)
    assert direction_axis(RelationType.ON_PERSONS_LEFT) == (
        RelationType.ON_PERSONS_LEFT,
        RelationType.ON_PERSONS_RIGHT,
    )
    assert direction_for_relation(RelationType.ABOVE) is Direction.ABOVE
    with pytest.raises(NoAnswerEvidenceError):
        direction_axis(RelationType.NEAR)


@pytest.mark.parametrize(
    ("program", "expected_type"),
    [
        (ref("o1"), AnswerType.SET),
        (select_label("cup"), AnswerType.SET),
        (select_attr("person", "facing", "toward_camera"), AnswerType.SET),
        (relation("left_of", ref("o1"), ref("o2")), AnswerType.BOOLEAN),
        (relation("left_of", ref("o1"), ref("o2"), answer="direction"), AnswerType.DIRECTION),
        (count(select_label("cup")), AnswerType.COUNT),
        (exists(select_label("cup")), AnswerType.BOOLEAN),
        (depth_order([ref("o1"), ref("o2")]), AnswerType.ORDERED),
        (closer(ref("o1"), ref("o2")), AnswerType.LABEL),
        (compare_area(ref("o1"), ref("o2")), AnswerType.LABEL),
        (logical_and([exists(ref("o1")), exists(ref("o2"))]), AnswerType.BOOLEAN),
        (logical_or([exists(ref("o1")), exists(ref("o2"))]), AnswerType.BOOLEAN),
        (negate(exists(ref("o1"))), AnswerType.BOOLEAN),
    ],
)
def test_answer_type(program: dict, expected_type: AnswerType) -> None:
    assert answer_type(program) is expected_type


def test_symbolic_answers_have_the_record_shape() -> None:
    scene = _rich_scene()

    def solve(program: dict) -> SymbolicAnswer:
        return symbolic_answer(program, execute_program(program, scene))

    boolean = solve(relation("right_of", ref("o1"), ref("o2")))
    assert boolean.type is AnswerType.BOOLEAN
    assert boolean.value is True

    direction = solve(relation("left_of", ref("o2"), ref("o1"), answer="direction"))
    assert direction.type is AnswerType.DIRECTION
    assert Direction(direction.value) is Direction.LEFT

    counted = solve(count(select_label("cup")))
    assert counted.type is AnswerType.COUNT
    assert counted.value == 3

    present = solve(exists(select_label("cup")))
    assert present.type is AnswerType.BOOLEAN
    assert present.value is True

    ordered = solve(depth_order([ref("o7"), ref("o2"), ref("o6")]))
    assert ordered.type is AnswerType.ORDERED
    assert ordered.value == ["o2", "o6", "o7"]

    as_set = solve(select_label("cup"))
    assert as_set.type is AnswerType.SET
    assert as_set.value == ["o3", "o4", "o5"]

    label = solve(compare_area(ref("o2"), ref("o1")))
    assert label.type is AnswerType.LABEL
    assert label.value == "box"
    assert label.label_th == "กล่อง"

    near = solve(closer(ref("o2"), ref("o1")))
    assert near.type is AnswerType.LABEL
    assert near.value == "ball"
    assert near.label_th == "ลูกบอล"

    for answer in (boolean, direction, counted, present, ordered, as_set, label, near):
        answer.validate()


def test_symbolic_answer_refuses_unknown_evidence() -> None:
    flat = _flat_scene()
    unknown = relation(RelationType.IN_FRONT_OF, ref("o1"), ref("o2"))
    with pytest.raises(NoAnswerEvidenceError):
        symbolic_answer(unknown, execute_program(unknown, flat))

    false_direction = relation("left_of", ref("o2"), ref("o1"), answer="direction")
    with pytest.raises(NoAnswerEvidenceError):
        symbolic_answer(false_direction, execute_program(false_direction, flat))


def test_required_object_ids_is_sorted_and_complete() -> None:
    scene = _rich_scene()
    program = logical_and([relation("right_of", ref("o1"), ref("o2")), relation("above", ref("o6"), ref("o7"))])
    result = execute_program(program, scene)
    assert required_object_ids(result) == ["o1", "o2", "o6", "o7"]


def test_serialize_refuses_an_invalid_program() -> None:
    with pytest.raises(ProgramError):
        serialize_program(logical_and([count(select_label("cup")), exists(ref("o1"))]))


def test_unresolvable_label_when_two_objects_share_the_answer_label() -> None:
    """Two distinct objects carry the same label, so a label answer cannot resolve."""
    scene = _scene(
        [
            _object("o1", "widget", "ของ", [0.1, 0.1, 0.3, 0.3]),
            _object("o2", "widget", "ของ", [0.6, 0.1, 0.65, 0.15]),
        ]
    )
    program = compare_area(ref("o1"), ref("o2"))
    result = execute_program(program, scene)
    with pytest.raises(UnresolvableLabelError):
        symbolic_answer(program, result)
