"""Normalization contract: Thai surface variants, numerals, containers and equality."""

from __future__ import annotations

from typing import Any

import pytest

from thai_spatial.rewards.normalization import (
    DIRECTION_MISSPELLINGS_TH,
    DIRECTION_SYNONYMS_TH,
    answers_equal,
    clean_surface,
    parse_answer,
)
from thai_spatial.schemas import AnswerType, Direction, SymbolicAnswer
from thai_spatial.thai_lexicon import (
    BOOLEAN_ALIASES_TH,
    DIRECTION_ALIASES_TH,
    DIRECTION_CANONICAL_TH,
    THAI_NUMBER_WORDS,
    render_count_th,
)

ALL_ANSWER_TYPES = (
    AnswerType.BOOLEAN,
    AnswerType.COUNT,
    AnswerType.DIRECTION,
    AnswerType.LABEL,
    AnswerType.SET,
    AnswerType.ORDERED,
)

DIRECTION_ALIAS_CASES = [
    pytest.param(alias, direction, id=f"{direction.value}-{alias}")
    for direction, aliases in DIRECTION_ALIASES_TH.items()
    for alias in aliases
]
DIRECTION_EXTRA_CASES = [
    pytest.param(alias, direction, id=f"extra-{direction.value}-{alias}")
    for table in (DIRECTION_SYNONYMS_TH, DIRECTION_MISSPELLINGS_TH)
    for direction, aliases in table.items()
    for alias in aliases
]
BOOLEAN_ALIAS_CASES = [
    pytest.param(alias, value, id=f"bool-{value}-{alias}")
    for value, aliases in BOOLEAN_ALIASES_TH.items()
    for alias in aliases
]


def parsed_direction(text: str) -> Direction | None:
    answer = parse_answer(text, AnswerType.DIRECTION)
    return None if answer is None else Direction(answer.value)


def parsed_count(text: str) -> int | None:
    answer = parse_answer(text, AnswerType.COUNT)
    return None if answer is None else answer.value  # type: ignore[return-value]


def parsed_boolean(text: str) -> bool | None:
    answer = parse_answer(text, AnswerType.BOOLEAN)
    return None if answer is None else answer.value  # type: ignore[return-value]


def parsed_value(text: str, answer_type: AnswerType) -> Any:
    answer = parse_answer(text, answer_type)
    return None if answer is None else answer.value


def make_answer(answer_type: AnswerType, value: object, label_th: str | None = None) -> SymbolicAnswer:
    return SymbolicAnswer(type=answer_type, value=value, label_th=label_th)  # type: ignore[arg-type]


@pytest.mark.parametrize(("text", "expected"), DIRECTION_ALIAS_CASES)
def test_direction_aliases_from_lexicon(text: str, expected: Direction) -> None:
    assert parsed_direction(text) is expected


@pytest.mark.parametrize(("text", "expected"), DIRECTION_EXTRA_CASES)
def test_direction_synonyms_and_misspellings(text: str, expected: Direction) -> None:
    assert parsed_direction(text) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("  ทางซ้าย  ", Direction.LEFT),
        ("ทางซ้ายครับ", Direction.LEFT),
        ("ทางซ้ายค่ะ", Direction.LEFT),
        ("ทางซ้าย!!!", Direction.LEFT),
        ("«ทางซ้าย»", Direction.LEFT),
        ("(ทางซ้าย)", Direction.LEFT),
        ("**ทางซ้าย**", Direction.LEFT),
        ("ทาง\u200bซ้าย", Direction.LEFT),
        ("อยู่ทางซ้าย", Direction.LEFT),
        ("ไปทางซ้าย", Direction.LEFT),
        ("คำตอบคือ ทางซ้าย", Direction.LEFT),
        ("ตอบว่า: ทางซ้าย", Direction.LEFT),
        ("ดังนั้น ทางซ้าย", Direction.LEFT),
        ("อยู่ด้านขวาครับ", Direction.RIGHT),
        ("คำตอบสุดท้าย: ด้านบน", Direction.ABOVE),
    ],
)
def test_direction_surface_variants(text: str, expected: Direction) -> None:
    assert parsed_direction(text) is expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "\u200b",
        "ทางซ้ายขวา",
        "left",
        "ใช่",
        "3",
        "ไม่ใช่",
        "ถ้วยอยู่ทางซ้ายของจาน",
        "ทางซ้ายของจาน",
        "ไม่ใช่ทางซ้าย",
        "ใช่หรือไม่",
    ],
)
def test_direction_rejects_non_directions(text: str) -> None:
    assert parsed_direction(text) is None


@pytest.mark.parametrize(("text", "expected"), BOOLEAN_ALIAS_CASES)
def test_boolean_aliases_from_lexicon(text: str, expected: bool) -> None:
    assert parsed_boolean(text) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ใช่แล้ว", True),
        ("ใช่เลย", True),
        ("ถูกต้องแล้ว", True),
        ("จริงๆ", True),
        ("แน่นอน", True),
        ("ไม่ใช่แล้ว", False),
        ("ไม่ใช่เลย", False),
        ("ไม่ถูก", False),
        ("ไม่เลย", False),
        ("ไม่", False),
        ("true", True),
        ("TRUE", True),
        ("False", False),
        ("FALSE", False),
        ("yes", True),
        ("NO", False),
        ("  ใช่  ", True),
        ("**ไม่ใช่**", False),
        ("คำตอบคือ ใช่", True),
        ("ตอบว่า ไม่ใช่", False),
        ("ใช่ นะคะ", True),
        ("ไม่ใช่ค่ะ", False),
    ],
)
def test_boolean_extra_surfaces(text: str, expected: bool) -> None:
    assert parsed_boolean(text) is expected


@pytest.mark.parametrize("text", ["ไม่ใช่", "ไม่ใช่ครับ", "ไม่จริง", "ไม่ถูกต้อง", "ไม่"])
def test_boolean_negation_is_never_affirmative(text: str) -> None:
    assert parsed_boolean(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "ไม่ใช่ทางซ้าย",
        "ใช่ไหม",
        "ใช่หรือไม่",
        "ใช่ ไม่ใช่",
        "ไม่ใช่ ไม่ใช่",
        "ไม่ใช่ก็ได้",
        "",
        "   ",
        "ทางซ้าย",
        "3",
    ],
)
def test_boolean_rejects_ambiguous_strings(text: str) -> None:
    assert parsed_boolean(text) is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0", 0),
        ("7", 7),
        ("999", 999),
        ("007", 7),
        (" 2 ", 2),
        ("๑", 1),
        ("๑๒", 12),
        ("๒๕", 25),
        ("๓", 3),
        ("3 ชิ้น", 3),
        ("3ชิ้น", 3),
        ("สามใบ", 3),
        ("๑๒ ผล", 12),
        ("2คน", 2),
        ("ศูนย์", 0),
        ("หนึ่ง", 1),
        ("นึง", 1),
        ("สิบ", 10),
        ("สิบเอ็ด", 11),
        ("ยี่สิบ", 20),
        ("ยี่สิบเอ็ด", 21),
        ("สามสิบห้า", 35),
        ("เก้าสิบเก้า", 99),
        ("3", 3),
        ("จำนวน 3", 3),
        ("มี 4 ชิ้น", 4),
        ("ทั้งหมด 5", 5),
    ],
)
def test_numerals(text: str, expected: int) -> None:
    assert parsed_count(text) == expected


@pytest.mark.parametrize(("value", "word"), sorted(THAI_NUMBER_WORDS.items()))
def test_number_words_match_lexicon(value: int, word: str) -> None:
    assert parsed_count(word) == value


@pytest.mark.parametrize("value", range(21))
def test_render_count_round_trips(value: int) -> None:
    assert parsed_count(render_count_th(value)) == value


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("21", 21),
        ("30", 30),
        ("35", 35),
        ("42", 42),
        ("50", 50),
        ("67", 67),
        ("78", 78),
        ("89", 89),
        ("99", 99),
        ("ยี่สิบเอ็ด", 21),
        ("สามสิบ", 30),
        ("สี่สิบสอง", 42),
        ("ห้าสิบหก", 56),
        ("หกสิบเจ็ด", 67),
        ("เจ็ดสิบแปด", 78),
        ("แปดสิบเก้า", 89),
        ("เก้าสิบเก้า", 99),
    ],
)
def test_composed_thai_number_words(text: str, expected: int) -> None:
    assert parsed_count(text) == expected


@pytest.mark.parametrize(
    "text",
    ["", "   ", "-1", "3.5", "1000", "1,234", "1,2", "หนึ่งร้อย", "มาก", "abc", "ไม่ใช่", "๓.๕", "สิบสิบ"],
)
def test_numerals_reject_non_counts(text: str) -> None:
    assert parsed_count(text) is None


def test_label_alias_matching() -> None:
    aliases = ["ถ้วย", "cup", "แก้ว"]
    cases = [
        ("ถ้วย", "ถ้วย"),
        ("cup", "cup"),
        ("CUP", "cup"),
        ("แก้ว", "แก้ว"),
        ("  ถ้วย  ", "ถ้วย"),
    ]
    for text, expected_surface in cases:
        answer = parse_answer(text, AnswerType.LABEL, aliases=aliases)
        assert answer is not None
        assert answer.value == expected_surface
        assert answer.label_th == "ถ้วย"


def test_label_alias_membership_is_required() -> None:
    aliases = ["ถ้วย", "cup"]
    assert parse_answer("จาน", AnswerType.LABEL, aliases=aliases) is None
    assert parse_answer("ถ้วยจาน", AnswerType.LABEL, aliases=aliases) is None
    assert parse_answer("", AnswerType.LABEL, aliases=aliases) is None


def test_label_without_aliases_keeps_clean_surface() -> None:
    answer = parse_answer("  คำตอบคือ ถ้วย  ", AnswerType.LABEL)
    assert answer is not None
    assert answer.value == "ถ้วย"
    assert answer.label_th == "ถ้วย"


def test_label_equality_uses_value_and_label_th() -> None:
    gold = make_answer(AnswerType.LABEL, "cup", "ถ้วย")
    assert answers_equal(parse_answer("ถ้วย", AnswerType.LABEL), gold)
    assert answers_equal(make_answer(AnswerType.LABEL, "Cup", "Cup"), gold)
    assert not answers_equal(make_answer(AnswerType.LABEL, "plate", "จาน"), gold)
    assert not answers_equal(None, gold)


def test_label_alias_canonical_equality() -> None:
    aliases = ["ถ้วย", "cup", "แก้ว"]
    predicted = parse_answer("แก้ว", AnswerType.LABEL, aliases=aliases)
    gold = make_answer(AnswerType.LABEL, "ถ้วย", "ถ้วย")
    assert answers_equal(predicted, gold)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ถ้วย, จาน", ["ถ้วย", "จาน"]),
        ("ถ้วย และ จาน", ["ถ้วย", "จาน"]),
        ("ถ้วยและจาน", ["ถ้วย", "จาน"]),
        ("ถ้วยกับจาน", ["ถ้วย", "จาน"]),
        ("ถ้วย; จาน", ["ถ้วย", "จาน"]),
        ("ถ้วย, จาน,", ["ถ้วย", "จาน"]),
        ("ถ้วย, , จาน", ["ถ้วย", "จาน"]),
        ("1. ถ้วย\n2. จาน", ["ถ้วย", "จาน"]),
        ("ถ้วย\nจาน", ["ถ้วย", "จาน"]),
        ("ถ้วย, จาน, ถ้วย", ["ถ้วย", "จาน"]),
    ],
)
def test_set_parsing(text: str, expected: list[str]) -> None:
    assert parsed_value(text, AnswerType.SET) == expected


@pytest.mark.parametrize("text", ["", "   ", "และ", ", ,", "และ และ"])
def test_set_requires_at_least_one_item(text: str) -> None:
    assert parse_answer(text, AnswerType.SET) is None


def test_set_equality_is_order_insensitive_and_deduplicated() -> None:
    gold = make_answer(AnswerType.SET, ["ถ้วย", "จาน"])
    assert answers_equal(parse_answer("ถ้วย, จาน", AnswerType.SET), gold)
    assert answers_equal(parse_answer("จาน, ถ้วย", AnswerType.SET), gold)
    assert answers_equal(parse_answer("ถ้วย, จาน, ถ้วย", AnswerType.SET), gold)
    assert not answers_equal(parse_answer("ถ้วย", AnswerType.SET), gold)
    assert not answers_equal(parse_answer("ถ้วย, จาน, แก้ว", AnswerType.SET), gold)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ถ้วย, จาน", ["ถ้วย", "จาน"]),
        ("ถ้วย และ จาน", ["ถ้วย", "จาน"]),
        ("ถ้วย → จาน", ["ถ้วย", "จาน"]),
        ("ถ้วย\nจาน", ["ถ้วย", "จาน"]),
    ],
)
def test_ordered_parsing(text: str, expected: list[str]) -> None:
    assert parsed_value(text, AnswerType.ORDERED) == expected


def test_ordered_equality_requires_same_order() -> None:
    gold = make_answer(AnswerType.ORDERED, ["ถ้วย", "จาน", "แก้ว"])
    assert answers_equal(parse_answer("ถ้วย, จาน, แก้ว", AnswerType.ORDERED), gold)
    assert not answers_equal(parse_answer("จาน, ถ้วย, แก้ว", AnswerType.ORDERED), gold)
    assert not answers_equal(parse_answer("ถ้วย, จาน", AnswerType.ORDERED), gold)


@pytest.mark.parametrize("answer_type", ALL_ANSWER_TYPES)
@pytest.mark.parametrize("text", ["", "   ", "\u200b\u200b"])
def test_empty_text_is_none_for_every_type(text: str, answer_type: AnswerType) -> None:
    assert parse_answer(text, answer_type) is None


def test_answers_equal_requires_matching_type_and_value() -> None:
    assert not answers_equal(None, make_answer(AnswerType.BOOLEAN, True))
    assert not answers_equal(make_answer(AnswerType.COUNT, 1), make_answer(AnswerType.BOOLEAN, True))
    assert not answers_equal(make_answer(AnswerType.BOOLEAN, True), make_answer(AnswerType.BOOLEAN, False))
    assert answers_equal(make_answer(AnswerType.BOOLEAN, True), make_answer(AnswerType.BOOLEAN, True))
    assert answers_equal(make_answer(AnswerType.COUNT, 0), make_answer(AnswerType.COUNT, 0))
    assert not answers_equal(make_answer(AnswerType.COUNT, 0), make_answer(AnswerType.BOOLEAN, False))
    assert answers_equal(
        make_answer(AnswerType.DIRECTION, Direction.LEFT),
        make_answer(AnswerType.DIRECTION, Direction.LEFT),
    )
    assert not answers_equal(
        make_answer(AnswerType.DIRECTION, Direction.LEFT),
        make_answer(AnswerType.DIRECTION, Direction.RIGHT),
    )


@pytest.mark.parametrize("direction", list(Direction))
def test_direction_canonical_round_trip(direction: Direction) -> None:
    text = DIRECTION_CANONICAL_TH[direction]
    answer = parse_answer(text, AnswerType.DIRECTION)
    assert answer is not None
    assert answers_equal(answer, make_answer(AnswerType.DIRECTION, direction))


def test_direction_and_boolean_never_leak_across_types() -> None:
    direction_texts = [alias for aliases in DIRECTION_ALIASES_TH.values() for alias in aliases]
    boolean_texts = [alias for aliases in BOOLEAN_ALIASES_TH.values() for alias in aliases]
    count_texts = ["0", "3", "๑๒", "ยี่สิบเอ็ด"]
    for text in direction_texts:
        assert parse_answer(text, AnswerType.BOOLEAN) is None
        assert parse_answer(text, AnswerType.COUNT) is None
        assert parsed_direction(text) is not None
    for text in boolean_texts:
        assert parse_answer(text, AnswerType.DIRECTION) is None
        assert parse_answer(text, AnswerType.COUNT) is None
    for text in count_texts:
        assert parse_answer(text, AnswerType.DIRECTION) is None
        assert parse_answer(text, AnswerType.BOOLEAN) is None


def test_zero_width_and_fullwidth_normalization() -> None:
    assert parsed_direction("ทาง\u200bซ้าย\ufeff") is Direction.LEFT
    assert parsed_boolean("\u200bไม่ใช่\u200b") is False
    assert parsed_count("\uff13") == 3
    assert parsed_count("๓") == 3
    assert clean_surface("  《 ใช่ 》  ") == "ใช่"


def test_parse_answer_rejects_unknown_type() -> None:
    assert parse_answer("ใช่", "boolean") == make_answer(AnswerType.BOOLEAN, True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_answer("ใช่", "not-a-type")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_answer(123, AnswerType.BOOLEAN)  # type: ignore[arg-type]


SYMBOLIC_SURFACES = {"o2": ["ถ้วย"], "o1": ["โต๊ะ"]}
ORDERED_GOLD = make_answer(AnswerType.ORDERED, ["o2", "o1"])
SET_GOLD = make_answer(AnswerType.SET, ["o1", "o2"])


def test_ordered_symbolic_surfaces_map_thai_items_to_object_ids() -> None:
    answer = parse_answer("ถ้วย แล้ว โต๊ะ", AnswerType.ORDERED, symbolic_surfaces=SYMBOLIC_SURFACES)
    assert answer is not None
    assert answer.value == ["o2", "o1"]
    assert answers_equal(answer, ORDERED_GOLD, symbolic_surfaces=SYMBOLIC_SURFACES) is True
    reversed_answer = parse_answer("โต๊ะ แล้ว ถ้วย", AnswerType.ORDERED, symbolic_surfaces=SYMBOLIC_SURFACES)
    assert answers_equal(reversed_answer, ORDERED_GOLD, symbolic_surfaces=SYMBOLIC_SURFACES) is False


def test_answers_equal_maps_surfaces_parsed_without_a_mapping() -> None:
    parsed = parse_answer("ถ้วย, โต๊ะ", AnswerType.SET)
    assert parsed is not None
    assert parsed.value == ["ถ้วย", "โต๊ะ"]
    assert answers_equal(parsed, SET_GOLD) is False
    assert answers_equal(parsed, SET_GOLD, symbolic_surfaces=SYMBOLIC_SURFACES) is True


def test_set_symbolic_surfaces_ignore_order_and_duplicates() -> None:
    for text in ("ถ้วย, โต๊ะ", "โต๊ะ, ถ้วย", "ถ้วย, โต๊ะ, ถ้วย"):
        answer = parse_answer(text, AnswerType.SET, symbolic_surfaces=SYMBOLIC_SURFACES)
        assert answers_equal(answer, SET_GOLD, symbolic_surfaces=SYMBOLIC_SURFACES) is True


def test_set_symbolic_surfaces_reject_unmapped_words() -> None:
    answer = parse_answer("ถ้วย, จาน", AnswerType.SET, symbolic_surfaces=SYMBOLIC_SURFACES)
    assert answer is not None
    assert answer.value == ["o2", "จาน"]
    assert answers_equal(answer, SET_GOLD, symbolic_surfaces=SYMBOLIC_SURFACES) is False


def test_ambiguous_symbolic_surface_never_maps() -> None:
    ambiguous = {"o1": ["ถ้วย"], "o2": ["ถ้วย"]}
    gold = make_answer(AnswerType.SET, ["o1", "o2"])
    answer = parse_answer("ถ้วย, ถ้วย", AnswerType.SET, symbolic_surfaces=ambiguous)
    assert answer is not None
    assert answer.value == ["ถ้วย"]
    assert answers_equal(answer, gold, symbolic_surfaces=ambiguous) is False


def test_label_symbolic_surfaces_accept_mapped_surfaces() -> None:
    gold = make_answer(AnswerType.LABEL, "o1", "ถ้วย")
    surfaces = {"o1": ["ถ้วย", "cup"]}
    answer = parse_answer("CUP", AnswerType.LABEL, symbolic_surfaces=surfaces)
    assert answer is not None
    assert answer.value == "o1"
    assert answer.label_th == "ถ้วย"
    assert answers_equal(answer, gold, symbolic_surfaces=surfaces) is True
    thai = parse_answer("ถ้วย", AnswerType.LABEL, symbolic_surfaces=surfaces)
    assert answers_equal(thai, gold, symbolic_surfaces=surfaces) is True
    assert parse_answer("จาน", AnswerType.LABEL, symbolic_surfaces=surfaces) is None
    without_mapping = parse_answer("CUP", AnswerType.LABEL)
    assert answers_equal(without_mapping, gold) is False
