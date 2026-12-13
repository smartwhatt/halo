"""Entity registry: canonical IDs, Thai aliases, ambiguity rejection and reward round-trip.

The regressions come from the QC export: the selected depth-order cars question (three
orderable entities), the near/far comparison label that is not an entity choice, and the
soy-sauce/fish-sauce shelf pair, where the same green-label alias must resolve to a
different entity on each side instead of matching Thai strings.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from tests.support import make_qa_record
from thai_spatial.rewards.components import score_correctness
from thai_spatial.rewards.extraction import ExtractionConfig, extract_final_answer
from thai_spatial.rewards.normalization import answers_equal, parse_answer
from thai_spatial.schemas import (
    AnswerType,
    DifficultyBand,
    Direction,
    ReferenceFrame,
    SymbolicAnswer,
    TaskType,
)
from thai_spatial.vlm.contracts import OperationStep, SpatialPrimitive, VlmQuestion
from thai_spatial.vlm.entity_registry import (
    ENTITY_FINDING_CODES,
    EntityFinding,
    EntityRegistry,
    EntityRegistryError,
    build_registry,
    canonicalize_symbolic_answer,
    validate_entity_answer,
)

EXTRACTION = ExtractionConfig()


def make_question(
    answer_symbolic: SymbolicAnswer,
    *,
    answer_th: str = "คำตอบ",
    question_th: str = "คำถามเชิงพื้นที่",
    grounded_labels: list[str] | None = None,
    referenced_entities: list[dict[str, object]] | None = None,
    operation_steps: list[OperationStep] | None = None,
    task_type: TaskType = TaskType.RELATIVE_POSITION,
) -> VlmQuestion:
    return VlmQuestion(
        question_th=question_th,
        answer_th=answer_th,
        answer_symbolic=answer_symbolic,
        task_type=task_type,
        difficulty_band=DifficultyBand.EASY,
        reference_frame=ReferenceFrame.IMAGE,
        visual_evidence=["เห็นวัตถุในภาพ"],
        spatial_operations=["RELATE"],
        reasoning_th="เหตุผลเชิงพื้นที่",
        grounded_labels=grounded_labels or [],
        referenced_entities=referenced_entities or [],
        operation_steps=operation_steps or [],
    )


def step(
    number: int,
    primitive: SpatialPrimitive,
    target: str,
    *,
    depends_on: tuple[int, ...] = (),
) -> OperationStep:
    return OperationStep(step=number, primitive=primitive, target=target, depends_on=list(depends_on))


def entity(label_th: str, attributes: list[str] | None = None) -> dict[str, object]:
    entry: dict[str, object] = {"label_th": label_th}
    if attributes is not None:
        entry["attributes"] = attributes
    return entry


def label_answer(value: str, label_th: str | None = None) -> SymbolicAnswer:
    return SymbolicAnswer(type=AnswerType.LABEL, value=value, label_th=label_th or value)


def set_answer(items: list[str]) -> SymbolicAnswer:
    return SymbolicAnswer(type=AnswerType.SET, value=items)


def ordered_answer(items: list[str]) -> SymbolicAnswer:
    return SymbolicAnswer(type=AnswerType.ORDERED, value=items)


def codes(question: VlmQuestion, registry: EntityRegistry | None = None) -> list[str]:
    return [finding.code for finding in validate_entity_answer(question, registry=registry)]


def car_order_question(answer: SymbolicAnswer, *, answer_th: str | None = None) -> VlmQuestion:
    """The QC depth-order cars row: three entities, LOCATE names them, ORDER depends on it."""
    items = answer.value if isinstance(answer.value, list) else []
    natural = answer_th if answer_th is not None else ", ".join(str(item) for item in items)
    return make_question(
        answer,
        answer_th=natural,
        question_th="เรียงลำดับรถจากใกล้ผู้ชมที่สุดไปไกลที่สุด ระหว่างรถสีขาว รถสีเงิน และรถสีแดง",
        grounded_labels=["รถสีขาว", "รถสีเงิน", "รถสีแดง"],
        operation_steps=[
            step(1, SpatialPrimitive.LOCATE, "รถสีขาว รถสีเงิน รถสีแดง"),
            step(2, SpatialPrimitive.ORDER, "รถทั้งสามคัน", depends_on=(1,)),
        ],
        task_type=TaskType.DEPTH_ORDER,
    )


# ---------------------------------------------------------------------------
# LABEL answers
# ---------------------------------------------------------------------------


def test_label_answer_resolves_to_canonical_entity_id_and_roundtrips() -> None:
    question = make_question(
        label_answer("ขวดซีอิ๊วฉลากสีเขียว"),
        answer_th="ขวดซีอิ๊วฉลากสีเขียว",
        grounded_labels=["ขวดซีอิ๊วฉลากสีเขียว", "ขวดน้ำปลา"],
    )
    registry = build_registry(question)
    assert [entity.entity_id for entity in registry.entities] == ["e1", "e2"]
    assert registry.id_for_surface("ขวดซีอิ๊วฉลากสีเขียว") == "e1"
    assert registry.id_for_surface("ขวดน้ำปลา") == "e2"
    assert registry.id_for_surface("ขวดน้ำส้ม") is None
    assert codes(question, registry) == []

    canonical, surfaces = canonicalize_symbolic_answer(question)
    assert canonical.type is AnswerType.LABEL
    assert canonical.value == "e1"
    # The natural Thai label survives canonicalization; only the symbolic value becomes an ID.
    assert canonical.label_th == "ขวดซีอิ๊วฉลากสีเขียว"
    assert surfaces == {"e1": ["ขวดซีอิ๊วฉลากสีเขียว"]}

    parsed = parse_answer(question.answer_th, AnswerType.LABEL, symbolic_surfaces=surfaces)
    assert parsed is not None
    assert answers_equal(parsed, canonical, symbolic_surfaces=surfaces)


def test_attribute_qualified_alias_matches_by_entity_not_exact_string() -> None:
    """A spelling variant of the same bottle resolves; the identical scalar string alone would not."""
    question = make_question(
        label_answer("ขวดซีอิ๊ว", "ขวดซีอิ๊ว ฉลากสีเขียว"),
        answer_th="ขวดซีอิ๊ว ฉลากสีเขียว",
        referenced_entities=[
            entity("ขวดซีอิ๊ว", ["ฉลากสีเขียว"]),
            entity("ขวดซีอิ๊ว", ["ฉลากสีแดง"]),
            entity("ขวดน้ำปลา", ["ฉลากสีเขียว"]),
        ],
    )
    registry = build_registry(question)
    assert [entity.entity_id for entity in registry.entities] == ["e1", "e2", "e3"]
    assert registry.id_for_surface("ขวดซีอิ๊วฉลากสีเขียว") == "e1"
    assert registry.id_for_surface("ขวดซีอิ๊ว ที่มี ฉลากสีเขียว") == "e1"
    assert registry.id_for_surface("ขวดซีอิ๊วฉลากสีแดง") == "e2"
    assert registry.id_for_surface("ขวดน้ำปลาฉลากสีเขียว") == "e3"
    # The bare noun is shared by two entities, so it never resolves and is never exported.
    assert registry.id_for_surface("ขวดซีอิ๊ว") is None
    assert registry.ids_for_surface("ขวดซีอิ๊ว") == ("e1", "e2")
    assert "ขวดซีอิ๊ว" not in registry.surfaces_for_ids(["e1"])["e1"]

    canonical, surfaces = canonicalize_symbolic_answer(question)
    assert canonical.value == "e1"
    # The answer's own spaced form is exported even though no generated surface spells it.
    assert "ขวดซีอิ๊ว ฉลากสีเขียว" in surfaces["e1"]
    parsed = parse_answer(question.answer_th, AnswerType.LABEL, symbolic_surfaces=surfaces)
    assert parsed is not None and answers_equal(parsed, canonical, symbolic_surfaces=surfaces)

    # Without the registry the answer is a different string from the gold surface: this is
    # exactly the exact-Thai-matching failure the canonical ID and alias map remove.
    plain_gold = label_answer("ขวดซีอิ๊วฉลากสีเขียว")
    plain_parsed = parse_answer(question.answer_th, AnswerType.LABEL)
    assert plain_parsed is not None and not answers_equal(plain_parsed, plain_gold)


def test_label_answer_naming_two_entities_is_ambiguous() -> None:
    question = make_question(
        label_answer("ขวดซีอิ๊วฉลากสีเขียว", "ขวดซีอิ๊วฉลากสีแดง"),
        grounded_labels=["ขวดซีอิ๊วฉลากสีเขียว", "ขวดซีอิ๊วฉลากสีแดง"],
    )
    assert codes(question) == ["ambiguous"]
    with pytest.raises(EntityRegistryError, match="names several entities"):
        canonicalize_symbolic_answer(question)


def test_near_far_comparison_label_stays_outside_the_entity_vocabulary() -> None:
    """The QC comparison row answers ใกล้กว่า: it is a comparator, so it is not forced to an ID."""
    question = make_question(
        label_answer("ใกล้กว่า"),
        answer_th="ใกล้กว่า",
        question_th="เรือนไม้หลังใหญ่ด้านขวาอยู่ใกล้ผู้ชมภาพมากกว่าหรือไกลกว่าเรือนไม้กลุ่มเล็กฝั่งตรงข้าม",
        grounded_labels=["เรือนไม้หลังใหญ่ด้านขวา", "เรือนไม้กลุ่มเล็กฝั่งตรงข้าม"],
        task_type=TaskType.COMPARISON,
    )
    assert codes(question) == ["unresolved"]
    canonical, surfaces = canonicalize_symbolic_answer(question)
    assert canonical is question.answer_symbolic
    assert canonical.value == "ใกล้กว่า"
    assert surfaces == {}


# ---------------------------------------------------------------------------
# Duplicate and ambiguous labels
# ---------------------------------------------------------------------------


def test_duplicate_label_entities_require_attribute_qualification() -> None:
    question = make_question(
        label_answer("ขวดซีอิ๊ว"),
        referenced_entities=[
            entity("ขวดซีอิ๊ว", ["ฉลากสีเขียว"]),
            entity("ขวดซีอิ๊ว", ["ฉลากสีส้ม"]),
        ],
    )
    registry = build_registry(question)
    assert [entity.entity_id for entity in registry.entities] == ["e1", "e2"]
    assert dict(registry.ambiguous_surfaces) == {"ขวดซีอิ๊ว": ("e1", "e2")}
    assert registry.id_for_surface("ขวดซีอิ๊วฉลากสีเขียว") == "e1"
    assert registry.id_for_surface("ขวดซีอิ๊วฉลากสีส้ม") == "e2"

    assert codes(question, registry) == ["ambiguous"]
    with pytest.raises(EntityRegistryError, match="several entities"):
        canonicalize_symbolic_answer(question, registry=registry)

    qualified = replace(
        question,
        answer_th="ขวดซีอิ๊วฉลากสีส้ม",
        answer_symbolic=label_answer("ขวดซีอิ๊วฉลากสีส้ม"),
    )
    assert codes(qualified, registry) == []
    canonical, surfaces = canonicalize_symbolic_answer(qualified, registry=registry)
    assert canonical.value == "e2"
    assert registry.surfaces_for_ids(["e2"])["e2"] == [
        "ขวดซีอิ๊วฉลากสีส้ม",
        "ขวดซีอิ๊วที่มีฉลากสีส้ม",
        "ขวดซีอิ๊ว ที่มี ฉลากสีส้ม",
        "ขวดซีอิ๊วที่ฉลากสีส้ม",
    ]
    assert surfaces["e2"] == registry.surfaces_for_ids(["e2"])["e2"]


def test_identical_duplicate_entities_are_never_guessed() -> None:
    question = make_question(
        set_answer(["ขวดน้ำปลา"]),
        referenced_entities=[entity("ขวดน้ำปลา"), entity("ขวดน้ำปลา")],
    )
    registry = build_registry(question)
    assert dict(registry.ambiguous_surfaces) == {"ขวดน้ำปลา": ("e1", "e2")}
    assert registry.surfaces_for_ids(["e1"])["e1"] == []
    assert registry.surfaces_for_ids(["e2"])["e2"] == []
    assert codes(question, registry) == ["ambiguous"]
    with pytest.raises(EntityRegistryError, match="several entities"):
        canonicalize_symbolic_answer(question, registry=registry)


# ---------------------------------------------------------------------------
# SET answers
# ---------------------------------------------------------------------------


def test_set_answer_is_order_insensitive_and_roundtrips() -> None:
    question = make_question(
        set_answer(["ขวดน้ำปลา", "ขวดซีอิ๊ว"]),
        answer_th="ขวดซีอิ๊ว, ขวดน้ำปลา",
        grounded_labels=["ขวดน้ำปลา", "ขวดซีอิ๊ว"],
        task_type=TaskType.LOGICAL_COMPOSITION,
    )
    assert codes(question) == []
    canonical, surfaces = canonicalize_symbolic_answer(question)
    assert canonical.type is AnswerType.SET
    assert canonical.value == ["e1", "e2"]
    assert surfaces == {"e1": ["ขวดน้ำปลา"], "e2": ["ขวดซีอิ๊ว"]}

    parsed = parse_answer(question.answer_th, AnswerType.SET, symbolic_surfaces=surfaces)
    assert parsed is not None
    assert answers_equal(parsed, canonical, symbolic_surfaces=surfaces)
    assert parsed.value == ["e2", "e1"]


def test_set_answer_with_unresolved_or_duplicate_entities_is_reported() -> None:
    unresolved = make_question(
        set_answer(["ขวดน้ำปลา", "ขวดน้ำส้ม"]),
        grounded_labels=["ขวดน้ำปลา"],
        task_type=TaskType.LOGICAL_COMPOSITION,
    )
    assert codes(unresolved) == ["unresolved"]
    with pytest.raises(EntityRegistryError, match="names no registered entity"):
        canonicalize_symbolic_answer(unresolved)

    duplicate = make_question(
        set_answer(["ขวดน้ำปลา", "ขวดน้ำปลา"]),
        grounded_labels=["ขวดน้ำปลา", "ขวดซีอิ๊ว"],
        task_type=TaskType.LOGICAL_COMPOSITION,
    )
    assert codes(duplicate) == ["duplicate", "wrong_count"]
    with pytest.raises(EntityRegistryError, match="more than once"):
        canonicalize_symbolic_answer(duplicate)


# ---------------------------------------------------------------------------
# ORDERED answers
# ---------------------------------------------------------------------------


def test_ordered_answer_keeps_answer_order_and_roundtrips() -> None:
    # The answer order differs from the registry order: canonical IDs must not sort it.
    question = car_order_question(ordered_answer(["รถสีแดง", "รถสีขาว", "รถสีเงิน"]))
    registry = build_registry(question)
    assert [entity.entity_id for entity in registry.entities] == ["e1", "e2", "e3"]
    assert registry.resolve_expected_order_ids() == ("e1", "e2", "e3")
    assert codes(question, registry) == []

    canonical, surfaces = canonicalize_symbolic_answer(question)
    assert canonical.type is AnswerType.ORDERED
    assert canonical.value == ["e3", "e1", "e2"]
    assert surfaces == {"e3": ["รถสีแดง"], "e1": ["รถสีขาว"], "e2": ["รถสีเงิน"]}
    assert question.answer_symbolic.value == ["รถสีแดง", "รถสีขาว", "รถสีเงิน"]

    parsed = parse_answer(question.answer_th, AnswerType.ORDERED, symbolic_surfaces=surfaces)
    assert parsed is not None and answers_equal(parsed, canonical, symbolic_surfaces=surfaces)

    registry_order = parse_answer("รถสีขาว, รถสีเงิน, รถสีแดง", AnswerType.ORDERED, symbolic_surfaces=surfaces)
    assert registry_order is not None
    assert not answers_equal(registry_order, canonical, symbolic_surfaces=surfaces)


def test_ordered_answer_without_steps_falls_back_to_declared_entities() -> None:
    question = make_question(
        ordered_answer(["รถสีขาว", "รถสีเงิน"]),
        answer_th="รถสีขาว, รถสีเงิน",
        grounded_labels=["รถสีขาว", "รถสีเงิน"],
        task_type=TaskType.DEPTH_ORDER,
    )
    registry = build_registry(question)
    assert registry.resolve_expected_order_ids() == ("e1", "e2")
    assert codes(question, registry) == []


def test_ordered_coverage_reports_missing_and_extra_entities() -> None:
    missing = car_order_question(ordered_answer(["รถสีขาว", "รถสีเงิน"]))
    assert codes(missing) == ["ordered_missing", "wrong_count"]

    extra = make_question(
        ordered_answer(["รถสีขาว", "รถสีเงิน", "รถสีแดง", "รถสีฟ้า"]),
        answer_th="รถสีขาว, รถสีเงิน, รถสีแดง, รถสีฟ้า",
        grounded_labels=["รถสีขาว", "รถสีเงิน", "รถสีแดง", "รถสีฟ้า"],
        operation_steps=[
            step(1, SpatialPrimitive.LOCATE, "รถสีขาว รถสีเงิน รถสีแดง"),
            step(2, SpatialPrimitive.ORDER, "รถทั้งสามคัน", depends_on=(1,)),
        ],
        task_type=TaskType.DEPTH_ORDER,
    )
    assert codes(extra) == ["ordered_extra", "wrong_count"]


def test_empty_entity_answer_is_missing() -> None:
    question = make_question(set_answer([]), grounded_labels=["ขวดน้ำปลา"])
    assert codes(question) == ["missing"]
    with pytest.raises(EntityRegistryError, match="must list"):
        canonicalize_symbolic_answer(question)


# ---------------------------------------------------------------------------
# Surfaces from operation-step targets
# ---------------------------------------------------------------------------


def test_operation_step_targets_contribute_aliases_to_named_entities() -> None:
    question = make_question(
        label_answer("ขวดน้ำปลาบนชั้นล่าง"),
        answer_th="ขวดน้ำปลาบนชั้นล่าง",
        grounded_labels=["ขวดน้ำปลา", "ขวดซีอิ๊ว"],
        referenced_entities=[entity("ขวดน้ำปลา"), entity("ขวดซีอิ๊ว")],
        operation_steps=[
            step(1, SpatialPrimitive.RELATE, "ขวดน้ำปลาบนชั้นล่างกับขวดซีอิ๊วฉลากเขียว"),
        ],
    )
    registry = build_registry(question)
    assert registry.id_for_surface("ขวดน้ำปลาบนชั้นล่าง") == "e1"
    assert registry.id_for_surface("ขวดซีอิ๊วฉลากเขียว") == "e2"
    assert registry.entities[0].sources == ("grounded_labels", "operation_steps", "referenced_entities")
    canonical, surfaces = canonicalize_symbolic_answer(question, registry=registry)
    assert canonical.value == "e1"
    assert surfaces["e1"] == ["ขวดน้ำปลา", "ขวดน้ำปลาบนชั้นล่าง"]


def test_step_target_that_names_no_declared_entity_adds_no_entity() -> None:
    question = make_question(
        label_answer("ขวดน้ำปลา"),
        grounded_labels=["ขวดน้ำปลา"],
        operation_steps=[step(1, SpatialPrimitive.LOCATE, "ชั้นวางกลาง")],
    )
    registry = build_registry(question)
    assert [entity.entity_id for entity in registry.entities] == ["e1"]
    assert registry.id_for_surface("ชั้นวางกลาง") is None


# ---------------------------------------------------------------------------
# Registry construction
# ---------------------------------------------------------------------------


def test_ids_are_deterministic_with_referenced_entities_first() -> None:
    question = make_question(
        label_answer("ถุงข้าวสาร"),
        grounded_labels=["ขวดน้ำปลา"],
        referenced_entities=[entity("ถุงข้าวสาร"), entity("ตะกร้า", ["ไม้สาน"])],
    )
    first = build_registry(question)
    second = build_registry(question)
    assert first == second
    assert [entity.entity_id for entity in first.entities] == ["e1", "e2", "e3"]
    assert [entity.label_th for entity in first.entities] == ["ถุงข้าวสาร", "ตะกร้า", "ขวดน้ำปลา"]
    assert first.declared_entity_ids() == ("e1", "e2", "e3")


def test_surfaces_for_ids_rejects_unknown_ids() -> None:
    registry = build_registry(make_question(label_answer("ขวดน้ำปลา"), grounded_labels=["ขวดน้ำปลา"]))
    assert registry.surfaces_for_ids(["e1"]) == {"e1": ["ขวดน้ำปลา"]}
    with pytest.raises(EntityRegistryError, match="unknown entity id"):
        registry.surfaces_for_ids(["e9"])


def test_malformed_foreign_label_raises_instead_of_becoming_an_alias() -> None:
    question = make_question(
        label_answer("ขวดซีอิ๊ว"),
        referenced_entities=[entity("soy sauce")],
    )
    with pytest.raises(EntityRegistryError, match=r"referenced_entities\[1\]\.label_th"):
        build_registry(question)


def test_entity_findings_carry_stable_codes() -> None:
    finding = EntityFinding(code="unresolved", detail="no entity", item="ขวดน้ำส้ม")
    assert finding.to_dict() == {"code": "unresolved", "detail": "no entity", "item": "ขวดน้ำส้ม"}
    assert finding.code in ENTITY_FINDING_CODES
    with pytest.raises(ValueError, match="unknown entity finding code"):
        EntityFinding(code="invented", detail="x")


# ---------------------------------------------------------------------------
# Reward round-trip: the canonical answer is what the RL verifier must accept
# ---------------------------------------------------------------------------


def _reward_qa(question: VlmQuestion, canonical: SymbolicAnswer, surfaces: dict[str, list[str]]):
    qa = replace(
        make_qa_record(),
        answer_th=question.answer_th,
        answer_symbolic=canonical,
        symbolic_surfaces=surfaces,
    )
    qa.validate()
    return qa


def test_reward_accepts_alias_of_the_gold_entity_and_rejects_the_sibling() -> None:
    """The QC soy-sauce/fish-sauce pair: both bottles carry a green label, ids keep them apart."""
    question = make_question(
        label_answer("ขวดซีอิ๊ว", "ขวดซีอิ๊วฉลากสีเขียว"),
        answer_th="ขวดซีอิ๊วฉลากสีเขียว",
        referenced_entities=[
            entity("ขวดซีอิ๊ว", ["ฉลากสีเขียว"]),
            entity("ขวดน้ำปลา", ["ฉลากสีเขียว", "ตราแม่ครัว"]),
        ],
    )
    canonical, surfaces = canonicalize_symbolic_answer(question)
    assert canonical.value == "e1"
    qa = _reward_qa(question, canonical, surfaces)

    soy = extract_final_answer("<answer>ขวดซีอิ๊ว ที่มี ฉลากสีเขียว</answer>", EXTRACTION)
    fish = extract_final_answer("<answer>ขวดน้ำปลาฉลากสีเขียว</answer>", EXTRACTION)
    assert score_correctness(qa, soy) == 1.0
    assert score_correctness(qa, fish) == 0.0


def test_reward_roundtrip_for_set_and_ordered_answers() -> None:
    set_question = make_question(
        set_answer(["ขวดน้ำปลา", "ขวดซีอิ๊ว"]),
        answer_th="ขวดน้ำปลา, ขวดซีอิ๊ว",
        grounded_labels=["ขวดน้ำปลา", "ขวดซีอิ๊ว"],
        task_type=TaskType.LOGICAL_COMPOSITION,
    )
    canonical, surfaces = canonicalize_symbolic_answer(set_question)
    qa = _reward_qa(set_question, canonical, surfaces)
    reordered = extract_final_answer("<answer>ขวดซีอิ๊ว, ขวดน้ำปลา</answer>", EXTRACTION)
    assert score_correctness(qa, reordered) == 1.0

    ordered_question = car_order_question(ordered_answer(["รถสีขาว", "รถสีเงิน", "รถสีแดง"]))
    ordered_canonical, ordered_surfaces = canonicalize_symbolic_answer(ordered_question)
    ordered_qa = _reward_qa(ordered_question, ordered_canonical, ordered_surfaces)
    correct = extract_final_answer("<answer>รถสีขาว, รถสีเงิน, รถสีแดง</answer>", EXTRACTION)
    swapped = extract_final_answer("<answer>รถสีเงิน, รถสีขาว, รถสีแดง</answer>", EXTRACTION)
    assert score_correctness(ordered_qa, correct) == 1.0
    assert score_correctness(ordered_qa, swapped) == 0.0


# ---------------------------------------------------------------------------
# Answer types without an entity vocabulary
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        SymbolicAnswer(type=AnswerType.BOOLEAN, value=True),
        SymbolicAnswer(type=AnswerType.COUNT, value=2),
        SymbolicAnswer(type=AnswerType.DIRECTION, value=Direction.LEFT),
    ],
)
def test_non_entity_answers_are_returned_unchanged(answer: SymbolicAnswer) -> None:
    question = make_question(answer, grounded_labels=["ขวดน้ำปลา"])
    canonical, surfaces = canonicalize_symbolic_answer(question)
    assert canonical == answer
    assert surfaces == {}
    assert validate_entity_answer(question) == []


def test_qc_sentence_label_th_falls_back_to_the_entity_surface() -> None:
    """QC comparison row: the value names the entity while label_th is a claim sentence."""
    question = make_question(
        label_answer("ล้อหน้าซ้าย", "ล้อหน้าซ้ายปรากฏใหญ่กว่า"),
        answer_th="ล้อหน้าซ้ายปรากฏในภาพใหญ่กว่า",
        question_th="ล้อหน้าซ้ายของรถกับล้อหลังซ้าย ล้อใดปรากฏในภาพใหญ่กว่า",
        grounded_labels=["ล้อหน้าซ้าย", "ล้อหลังซ้าย"],
        task_type=TaskType.COMPARISON,
    )
    registry = build_registry(question)
    assert registry.id_for_surface("ล้อหน้าซ้ายปรากฏใหญ่กว่า") is None
    assert codes(question, registry) == []

    canonical, surfaces = canonicalize_symbolic_answer(question, registry=registry)
    assert canonical.value == "e1"
    assert canonical.label_th == "ล้อหน้าซ้าย"
    assert question.answer_th == "ล้อหน้าซ้ายปรากฏในภาพใหญ่กว่า"
    parsed = parse_answer("ล้อหน้าซ้าย", AnswerType.LABEL, symbolic_surfaces=surfaces)
    assert parsed is not None and answers_equal(parsed, canonical, symbolic_surfaces=surfaces)
