"""Rendered reward contract: final-answer extraction, Thai parsing and comparison.

Every case is a deterministic map from one written answer to one verdict, so a
comparison rule that silently widens or narrows fails here.
"""

from __future__ import annotations

import pytest

from thai_spatial.rewards.rendered import (
    RenderedVerdict,
    extract_final_answer,
    parse_rendered_answer,
    rendered_verdict,
)

CAKE = "เค้ก"
DONUT = "โดนัทสีส้ม"
BALL = "ทรงกลมสีฟ้า"
BREAD = "ขนมปัง"
TABLE = "โต๊ะ"

#: Golden rendered-dataset direction form: subject -> reference plus the Thai relation in brackets.
DIRECTION_GOLDEN = f"{CAKE} -> {DONUT} ({CAKE} อยู่ด้านหน้าของ {DONUT})"
#: Golden rendered-dataset ordered form: object chain plus the ordering direction in brackets.
ORDERED_GOLDEN = f"{BALL} -> {DONUT} -> {CAKE} (เรียงจากขวาไปซ้าย)"
#: Golden rendered-dataset two-part set form: one relation per part, mixed frames.
SET_GOLDEN = f"{BALL} อยู่ทางซ้ายของ {DONUT}; {CAKE} อยู่ด้านหน้าของ {DONUT}"

DIRECTION_FORMS: dict[str, tuple[str, ...]] = {
    "left": ("ทางซ้าย", "ซ้าย", "ซ้ายมือ", "ฝั่งซ้าย", "ซาย", "left"),
    "right": ("ทางขวา", "ขวา", "ขวามือ", "ฝั่งขวา", "ขว่า", "right"),
    "front": ("ด้านหน้า", "หน้า", "ด้านหน้าสุด", "ด่านหน้า", "front"),
    "behind": ("ด้านหลัง", "หลัง", "ด้านหลังสุด", "ด้านหลง", "behind"),
    "above": ("ด้านบน", "บน", "เหนือ", "ด่านบน", "above", "higher"),
    "below": ("ด้านล่าง", "ล่าง", "ใต้", "ด่านล่าง", "below", "under"),
}

DIRECTION_FRAME: dict[str, str] = {
    "left": "image_plane",
    "right": "image_plane",
    "above": "image_plane",
    "below": "image_plane",
    "front": "scene_depth",
    "behind": "scene_depth",
}

SET_LABELS: dict[str, str] = {
    "image_plane:left": "ซ้าย",
    "image_plane:right": "ขวา",
    "image_plane:above": "ด้านบน",
    "image_plane:below": "ด้านล่าง",
    "scene_depth:front": "ด้านหน้า",
    "scene_depth:behind": "ด้านหลัง",
}


def direction_gold(
    value: str,
    frame: str,
    *,
    subject: str | None = None,
    reference: str | None = None,
) -> tuple[dict[str, object], dict[str, object] | None]:
    gold: dict[str, object] = {"kind": "direction", "value": value, "frame": frame}
    entities: dict[str, object] | None = None
    if subject is not None or reference is not None:
        entities = {}
        if subject is not None:
            entities["subject"] = {"symbolic": "o1", "label_th": subject}
        if reference is not None:
            entities["reference"] = {"symbolic": "o2", "label_th": reference}
    return gold, entities


def ordered_gold(
    labels: list[str],
    *,
    direction: str | None = None,
    frame: str = "image_plane",
    axis: str = "horizontal",
) -> tuple[dict[str, object], dict[str, object]]:
    items = [{"symbolic": f"o{index}", "label_th": label} for index, label in enumerate(labels, start=1)]
    gold: dict[str, object] = {"kind": "ordered", "frame": frame, "axis": axis, "items": items}
    if direction is not None:
        gold["direction"] = direction
    return gold, {"items": items}


def set_gold(symbols: list[str]) -> dict[str, object]:
    items = [{"symbolic": symbol, "label_th": SET_LABELS[symbol]} for symbol in symbols]
    return {"kind": "set", "frame": "mixed", "items": items}


def wrapped(form: str) -> str:
    return f"<answer>{form}</answer>"


def verdict(
    completion: str,
    *,
    answer_type: str,
    gold: dict[str, object],
    entities: dict[str, object] | None = None,
    task_type: str = "relative_position",
) -> RenderedVerdict:
    return rendered_verdict(
        completion,
        answer_type=answer_type,
        gold=gold,
        entities=entities,
        task_type=task_type,
    )


@pytest.fixture(scope="module")
def ordered_fixture() -> tuple[dict[str, object], dict[str, object]]:
    return ordered_gold([BALL, DONUT, CAKE], direction="right_to_left")


# --- extraction -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        ("<answer>ขวา</answer>", "ขวา"),
        ("<answer>ขวา</answer> แล้วก็ <answer>ซ้าย</answer>", "ซ้าย"),
        ("<ANSWER>left</ANSWER>", "left"),
        ("<คำตอบ>ซ้าย</คำตอบ>", "ซ้าย"),
        ("<answer>\n  ซ้าย  \n</answer>", "ซ้าย"),
        ("<|im_start|>assistant\n<answer>ซ้าย</answer><|im_end|>", "ซ้าย"),
        ("<answer>ทางซ้ายของ</answer>", "ทางซ้ายของ"),
        ("< answer >ซ้าย</ answer >", "ซ้าย"),
        ("<answer>ซ้าย</คำตอบ>", "ซ้าย"),
        (f"{wrapped('ด้านหน้า')}<reasoning>{wrapped('ด้านหลัง')}</reasoning>", "ด้านหน้า"),
    ],
)
def test_extract_takes_the_last_complete_answer_block(completion: str, expected: str) -> None:
    assert extract_final_answer(completion) == expected


@pytest.mark.parametrize(
    "completion",
    [
        "",
        "   ",
        "ผมวิเคราะห์ภาพแล้ว ทรงกลมสีฟ้าอยู่ทางซ้ายของโดนัทสีส้ม",
        "ไม่ทราบ",
        "<|im_start|>assistant<|im_end|>",
    ],
)
def test_extract_returns_none_when_nothing_is_delimited(completion: str) -> None:
    assert extract_final_answer(completion) is None


def test_extract_ignores_an_answer_inside_a_reasoning_block() -> None:
    only_inside = f"<reasoning>{wrapped('ด้านหน้า')}</reasoning>"
    assert extract_final_answer(only_inside) is None
    final_outside = f"<reasoning>{wrapped('ด้านหลัง')}</reasoning>{wrapped('ด้านหน้า')}"
    assert extract_final_answer(final_outside) == "ด้านหน้า"


def test_extract_rejects_malformed_blocks() -> None:
    malformed = (
        "<answer>ซ้าย",
        "</answer>ซ้าย",
        "<answer>a<answer>b</answer></answer>",
        "<answer></answer>",
        "<answer>ซ้าย</answer><answer></answer>",
    )
    for completion in malformed:
        assert extract_final_answer(completion) is None
        assert extract_final_answer(completion, allow_unwrapped=True) is None


def test_extract_unwrapped_fallback_only_when_requested() -> None:
    completion = "ผมวิเคราะห์ภาพแล้ว\nทางซ้าย"
    assert extract_final_answer(completion) is None
    assert extract_final_answer(completion, allow_unwrapped=True) == "ทางซ้าย"


def test_extract_unwrapped_fallback_runs_after_reasoning_regions_are_stripped() -> None:
    completion = "<reasoning>ทรงกลมสีฟ้าอยู่ทางซ้ายของโดนัทสีส้ม</reasoning>\nทางซ้าย"
    assert extract_final_answer(completion, allow_unwrapped=True) == "ทางซ้าย"


def test_extract_rejects_a_non_string_completion() -> None:
    with pytest.raises(TypeError):
        extract_final_answer(None)  # type: ignore[arg-type]


# --- direction ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "form"), [(value, form) for value, forms in DIRECTION_FORMS.items() for form in forms]
)
def test_direction_gold_accepts_each_surface_form(value: str, form: str) -> None:
    gold, entities = direction_gold(value, DIRECTION_FRAME[value])
    assert verdict(wrapped(form), answer_type="direction", gold=gold, entities=entities).correct is True


@pytest.mark.parametrize(
    ("value", "form"), [(value, form) for value, forms in DIRECTION_FORMS.items() for form in forms]
)
def test_parse_rendered_answer_normalizes_each_surface_form(value: str, form: str) -> None:
    gold, entities = direction_gold(value, DIRECTION_FRAME[value])
    parsed = parse_rendered_answer(wrapped(form), answer_type="direction", gold=gold, entities=entities)
    assert parsed is not None
    assert parsed["kind"] == "direction"
    assert parsed["value"] == value
    assert parsed["frame"] == DIRECTION_FRAME[value]


def test_parse_rendered_answer_reads_the_bare_word_without_delimiters() -> None:
    gold, entities = direction_gold("left", "image_plane")
    parsed = parse_rendered_answer("ซ้าย", answer_type="direction", gold=gold, entities=entities)
    assert parsed == {"kind": "direction", "value": "left", "frame": "image_plane", "subject": None, "reference": None}


@pytest.mark.parametrize(
    ("value", "frame", "subject", "reference", "sentence"),
    [
        ("front", "scene_depth", CAKE, DONUT, f"{CAKE} อยู่ด้านหน้าของ {DONUT}"),
        ("behind", "scene_depth", CAKE, DONUT, f"{CAKE} อยู่ด้านหลังของ {DONUT}"),
        ("left", "image_plane", BALL, DONUT, f"{BALL} อยู่ทางซ้ายของ {DONUT}"),
        ("right", "image_plane", BALL, DONUT, f"{BALL} อยู่ทางขวาของ {DONUT}"),
    ],
)
def test_direction_relation_sentence_with_matching_entities_is_correct(
    value: str, frame: str, subject: str, reference: str, sentence: str
) -> None:
    gold, entities = direction_gold(value, frame, subject=subject, reference=reference)
    result = verdict(wrapped(sentence), answer_type="direction", gold=gold, entities=entities)
    assert result.correct is True
    assert result.reason == "direction_match"
    assert result.entity_match is True


def test_direction_golden_arrow_bracket_form_is_correct() -> None:
    gold, entities = direction_gold("front", "scene_depth", subject=CAKE, reference=DONUT)
    result = verdict(wrapped(DIRECTION_GOLDEN), answer_type="direction", gold=gold, entities=entities)
    assert result.correct is True
    assert result.reason == "direction_match"
    assert result.parsed is not None
    assert result.parsed["subject"] == CAKE
    assert result.parsed["reference"] == DONUT


def test_direction_embedded_in_a_longer_delimited_sentence_is_correct() -> None:
    gold, entities = direction_gold("left", "image_plane", subject=BALL, reference=DONUT)
    completion = wrapped(f"จากภาพนี้จะเห็นว่า {BALL} อยู่ทางซ้ายของ {DONUT} อย่างชัดเจน")
    result = verdict(completion, answer_type="direction", gold=gold, entities=entities)
    assert result.correct is True
    assert result.entity_match is True


@pytest.mark.parametrize(
    "sentence",
    [
        f"{DONUT} อยู่ด้านหน้าของ {CAKE}",
        f"{DONUT} อยู่ด้านหน้าของ {DONUT}",
    ],
)
def test_direction_swapped_roles_or_missing_role_is_incorrect(sentence: str) -> None:
    gold, entities = direction_gold("front", "scene_depth", subject=CAKE, reference=DONUT)
    result = verdict(wrapped(sentence), answer_type="direction", gold=gold, entities=entities)
    assert result.correct is False
    assert result.reason == "entity_mismatch"
    assert result.entity_match is False


def test_direction_entity_particles_are_stripped_before_comparison() -> None:
    gold, entities = direction_gold("front", "scene_depth", subject=CAKE, reference=DONUT)
    sentence = f"ตัว{CAKE} อยู่ด้านหน้าของ {DONUT}นี้"
    result = verdict(wrapped(sentence), answer_type="direction", gold=gold, entities=entities)
    assert result.correct is True
    assert result.entity_match is True


def test_direction_wrong_entity_name_is_incorrect() -> None:
    gold, entities = direction_gold("front", "scene_depth", subject=CAKE, reference=DONUT)
    sentence = f"{BREAD} อยู่ด้านหน้าของ {DONUT}"
    result = verdict(wrapped(sentence), answer_type="direction", gold=gold, entities=entities)
    assert result.correct is False
    assert result.reason == "entity_mismatch"


@pytest.mark.parametrize("value", ["left", "right", "front", "behind", "above", "below"])
def test_direction_only_answer_is_accepted_for_relative_position(value: str) -> None:
    gold, entities = direction_gold(value, DIRECTION_FRAME[value], subject=CAKE, reference=DONUT)
    result = verdict(wrapped(DIRECTION_FORMS[value][0]), answer_type="direction", gold=gold, entities=entities)
    assert result.correct is True
    assert result.entity_match is None


def test_multi_hop_requires_the_gold_subject_to_be_named() -> None:
    gold, entities = direction_gold("front", "scene_depth", subject=CAKE, reference=DONUT)
    direction_only = verdict(
        wrapped("ด้านหน้า"), answer_type="direction", gold=gold, entities=entities, task_type="multi_hop"
    )
    assert direction_only.correct is False
    assert direction_only.reason == "missing_entity"
    named = verdict(
        wrapped(f"{CAKE} อยู่ด้านหน้า"), answer_type="direction", gold=gold, entities=entities, task_type="multi_hop"
    )
    assert named.correct is True
    assert named.entity_match is True


def test_multi_hop_wrong_subject_name_is_an_entity_mismatch() -> None:
    gold, entities = direction_gold("front", "scene_depth", subject=CAKE, reference=DONUT)
    result = verdict(
        wrapped(f"{DONUT} อยู่ด้านหน้า"), answer_type="direction", gold=gold, entities=entities, task_type="multi_hop"
    )
    assert result.correct is False
    assert result.reason == "entity_mismatch"


def test_direction_frame_is_enforced() -> None:
    scene_gold, scene_entities = direction_gold("front", "scene_depth")
    left_in_depth = verdict(wrapped("ทางซ้าย"), answer_type="direction", gold=scene_gold, entities=scene_entities)
    assert left_in_depth.correct is False
    assert left_in_depth.reason == "frame_mismatch"
    plane_gold, plane_entities = direction_gold("above", "image_plane")
    front_on_plane = verdict(wrapped("ด้านหน้า"), answer_type="direction", gold=plane_gold, entities=plane_entities)
    assert front_on_plane.correct is False
    assert front_on_plane.reason == "frame_mismatch"


@pytest.mark.parametrize("form", ["เบื้องบน", "สูงกว่า", "ด้านบนสุด", "above", "higher"])
def test_image_plane_above_accepts_vertical_phrasings(form: str) -> None:
    gold, entities = direction_gold("above", "image_plane")
    assert verdict(wrapped(form), answer_type="direction", gold=gold, entities=entities).correct is True


@pytest.mark.parametrize("form", ["ต่ำกว่า", "ใต้", "ด้านล่างสุด", "below", "lower"])
def test_image_plane_below_accepts_vertical_phrasings(form: str) -> None:
    gold, entities = direction_gold("below", "image_plane")
    assert verdict(wrapped(form), answer_type="direction", gold=gold, entities=entities).correct is True


def test_direction_value_mismatch_inside_the_frame_is_incorrect() -> None:
    gold, entities = direction_gold("left", "image_plane")
    result = verdict(wrapped("ทางขวา"), answer_type="direction", gold=gold, entities=entities)
    assert result.correct is False
    assert result.reason == "direction_mismatch"


@pytest.mark.parametrize(
    "form",
    [
        "ซ้ายหรือขวา",
        "ไม่ทราบ",
        "ไม่แน่ใจ",
        "ไม่ใช่ทางซ้าย แต่เป็นทางขวา",
        "ทางซ้าย ทางขวา",
        "ไม่สามารถระบุได้",
        "ไม่มีวัตถุ",
        "left or right",
    ],
)
def test_ambiguous_direction_answers_are_rejected(form: str) -> None:
    gold, entities = direction_gold("left", "image_plane")
    result = verdict(wrapped(form), answer_type="direction", gold=gold, entities=entities)
    assert result.correct is False
    assert result.reason == "ambiguous"


@pytest.mark.parametrize("form", ["สวยมาก", "???"])
def test_unparseable_direction_answers_are_rejected(form: str) -> None:
    gold, entities = direction_gold("left", "image_plane")
    result = verdict(wrapped(form), answer_type="direction", gold=gold, entities=entities)
    assert result.correct is False
    assert result.reason == "unparsed"


def test_parse_rendered_answer_rejects_ambiguous_text() -> None:
    gold, entities = direction_gold("left", "image_plane")
    assert parse_rendered_answer("ซ้ายหรือขวา", answer_type="direction", gold=gold, entities=entities) is None
    assert parse_rendered_answer("ไม่ทราบ", answer_type="direction", gold=gold, entities=entities) is None


# --- ordered --------------------------------------------------------------------


@pytest.mark.parametrize("separator", [" -> ", " → ", ", ", " กับ ", " แล้ว "])
def test_ordered_accepts_each_chain_separator(
    ordered_fixture: tuple[dict[str, object], dict[str, object]], separator: str
) -> None:
    gold, entities = ordered_fixture
    chain = separator.join([BALL, DONUT, CAKE])
    result = verdict(wrapped(chain), answer_type="ordered", gold=gold, entities=entities, task_type="ordering")
    assert result.correct is True
    assert result.reason == "ordered_match"
    assert result.entity_match is True


def test_ordered_golden_fixture_is_correct(
    ordered_fixture: tuple[dict[str, object], dict[str, object]],
) -> None:
    gold, entities = ordered_fixture
    result = verdict(
        wrapped(ORDERED_GOLDEN), answer_type="ordered", gold=gold, entities=entities, task_type="ordering"
    )
    assert result.correct is True
    assert result.parsed is not None
    assert result.parsed["items"] == [BALL, DONUT, CAKE]
    assert result.parsed["direction"] == "right_to_left"


def test_ordered_permutation_reports_wrong_order(ordered_fixture: tuple[dict[str, object], dict[str, object]]) -> None:
    gold, entities = ordered_fixture
    chain = f"{BALL} -> {CAKE} -> {DONUT}"
    result = verdict(wrapped(chain), answer_type="ordered", gold=gold, entities=entities, task_type="ordering")
    assert result.correct is False
    assert result.reason == "wrong_order"
    assert result.entity_match is True


def test_ordered_missing_item_is_incorrect(ordered_fixture: tuple[dict[str, object], dict[str, object]]) -> None:
    gold, entities = ordered_fixture
    result = verdict(
        wrapped(f"{BALL} -> {DONUT}"), answer_type="ordered", gold=gold, entities=entities, task_type="ordering"
    )
    assert result.correct is False
    assert result.reason == "item_mismatch"


def test_ordered_extra_item_is_incorrect(ordered_fixture: tuple[dict[str, object], dict[str, object]]) -> None:
    gold, entities = ordered_fixture
    chain = f"{BALL} -> {DONUT} -> {CAKE} -> {TABLE}"
    result = verdict(wrapped(chain), answer_type="ordered", gold=gold, entities=entities, task_type="ordering")
    assert result.correct is False
    assert result.reason == "item_mismatch"
    assert result.entity_match is False


def test_ordered_repeated_item_is_incorrect(ordered_fixture: tuple[dict[str, object], dict[str, object]]) -> None:
    gold, entities = ordered_fixture
    chain = f"{BALL} -> {DONUT} -> {BALL}"
    result = verdict(wrapped(chain), answer_type="ordered", gold=gold, entities=entities, task_type="ordering")
    assert result.correct is False
    assert result.reason == "item_mismatch"


def test_ordered_direction_bracket_is_checked_when_gold_has_one() -> None:
    gold, entities = ordered_gold([BALL, DONUT, CAKE], direction="right_to_left")
    correct = verdict(
        wrapped(ORDERED_GOLDEN), answer_type="ordered", gold=gold, entities=entities, task_type="ordering"
    )
    assert correct.correct is True
    wrong = verdict(
        wrapped(f"{BALL} -> {DONUT} -> {CAKE} (เรียงจากซ้ายไปขวา)"),
        answer_type="ordered",
        gold=gold,
        entities=entities,
        task_type="ordering",
    )
    assert wrong.correct is False
    assert wrong.reason == "direction_label_mismatch"


def test_ordered_accepts_a_thai_gold_direction_label() -> None:
    gold, entities = ordered_gold([BALL, DONUT, CAKE], direction="จากขวาไปซ้าย")
    result = verdict(
        wrapped(ORDERED_GOLDEN), answer_type="ordered", gold=gold, entities=entities, task_type="ordering"
    )
    assert result.correct is True


def test_ordered_depth_axis_bracket_uses_near_and_far() -> None:
    labels = [CAKE, DONUT, BALL]
    gold, entities = ordered_gold(labels, direction="near_to_far", frame="scene_depth", axis="depth")
    correct = verdict(
        wrapped(f"{CAKE} -> {DONUT} -> {BALL} (เรียงจากใกล้สุดไปไกลสุด)"),
        answer_type="ordered",
        gold=gold,
        entities=entities,
        task_type="ordering",
    )
    assert correct.correct is True
    wrong = verdict(
        wrapped(f"{CAKE} -> {DONUT} -> {BALL} (เรียงจากไกลสุดไปใกล้สุด)"),
        answer_type="ordered",
        gold=gold,
        entities=entities,
        task_type="ordering",
    )
    assert wrong.correct is False
    assert wrong.reason == "direction_label_mismatch"


def test_ordered_accepts_no_bracket_when_gold_names_a_direction() -> None:
    gold, entities = ordered_gold([BALL, DONUT, CAKE], direction="right_to_left")
    chain = f"{BALL} -> {DONUT} -> {CAKE}"
    assert (
        verdict(wrapped(chain), answer_type="ordered", gold=gold, entities=entities, task_type="ordering").correct
        is True
    )


@pytest.mark.parametrize(
    "chain",
    [
        f"ตัว{BALL} -> {DONUT} -> {CAKE}",
        f"{BALL} -> {DONUT}นี้ -> {CAKE}",
    ],
)
def test_ordered_maps_names_by_normalized_thai_label(
    ordered_fixture: tuple[dict[str, object], dict[str, object]], chain: str
) -> None:
    gold, entities = ordered_fixture
    result = verdict(wrapped(chain), answer_type="ordered", gold=gold, entities=entities, task_type="ordering")
    assert result.correct is True


def test_ordered_maps_a_segment_that_contains_exactly_one_gold_label(
    ordered_fixture: tuple[dict[str, object], dict[str, object]],
) -> None:
    gold, entities = ordered_fixture
    chain = f"วัตถุ: {BALL} -> {DONUT} -> {CAKE}"
    result = verdict(wrapped(chain), answer_type="ordered", gold=gold, entities=entities, task_type="ordering")
    assert result.correct is True


def test_ordered_chain_embedded_in_a_longer_delimited_sentence(
    ordered_fixture: tuple[dict[str, object], dict[str, object]],
) -> None:
    gold, entities = ordered_fixture
    completion = wrapped(f"ลำดับจากซ้ายไปขวาคือ {BALL} -> {DONUT} -> {CAKE}")
    result = verdict(completion, answer_type="ordered", gold=gold, entities=entities, task_type="ordering")
    assert result.correct is True


@pytest.mark.parametrize(
    "chain",
    [
        "sphere -> donut -> cake",
        "sphère -> beignet -> gâteau",
    ],
)
def test_ordered_foreign_names_are_not_accepted(
    ordered_fixture: tuple[dict[str, object], dict[str, object]], chain: str
) -> None:
    gold, entities = ordered_fixture
    result = verdict(wrapped(chain), answer_type="ordered", gold=gold, entities=entities, task_type="ordering")
    assert result.correct is False
    assert result.reason == "item_mismatch"


def test_parse_rendered_answer_ordered_reads_chain_and_direction() -> None:
    gold, entities = ordered_gold([BALL, DONUT, CAKE], direction="right_to_left")
    parsed = parse_rendered_answer(wrapped(ORDERED_GOLDEN), answer_type="ordered", gold=gold, entities=entities)
    assert parsed == {"kind": "ordered", "items": [BALL, DONUT, CAKE], "direction": "right_to_left"}


# --- set ------------------------------------------------------------------------

MIXED_SYMBOLS = ["image_plane:left", "scene_depth:front"]


@pytest.mark.parametrize(
    "completion",
    [
        wrapped(SET_GOLDEN),
        wrapped(f"{CAKE} อยู่ด้านหน้าของ {DONUT}; {BALL} อยู่ทางซ้ายของ {DONUT}"),
        wrapped("ทางซ้าย; ด้านหน้า"),
        wrapped("ซ้าย, หน้า"),
        wrapped("ซ้าย\nหน้า"),
        wrapped("ซ้าย และ หน้า"),
    ],
)
def test_set_two_parts_in_either_order_are_correct(completion: str) -> None:
    gold = set_gold(MIXED_SYMBOLS)
    result = verdict(completion, answer_type="set", gold=gold, task_type="logical_composition")
    assert result.correct is True
    assert result.reason == "set_match"


@pytest.mark.parametrize(
    "completion",
    [
        wrapped("ทางซ้าย"),
        wrapped("ทรงกลมสีฟ้าอยู่ทางซ้ายของโดนัทสีส้ม"),
        wrapped("ทางขวา; ด้านหน้า"),
        wrapped("ทางขวา; ด้านหลัง"),
    ],
)
def test_set_missing_or_wrong_parts_are_incorrect(completion: str) -> None:
    gold = set_gold(MIXED_SYMBOLS)
    result = verdict(completion, answer_type="set", gold=gold, task_type="logical_composition")
    assert result.correct is False
    assert result.reason == "set_mismatch"


def test_set_contradicted_pair_against_a_different_gold_is_incorrect() -> None:
    gold = set_gold(["image_plane:right", "scene_depth:front"])
    result = verdict(wrapped("ทางซ้าย; ด้านหน้า"), answer_type="set", gold=gold, task_type="logical_composition")
    assert result.correct is False
    assert result.reason == "set_mismatch"


def test_set_with_a_conflicting_part_is_ambiguous() -> None:
    gold = set_gold(MIXED_SYMBOLS)
    result = verdict(wrapped("ซ้ายหรือขวา; ด้านหน้า"), answer_type="set", gold=gold, task_type="logical_composition")
    assert result.correct is False
    assert result.reason == "ambiguous"


def test_set_entity_names_are_optional_but_must_match_when_named() -> None:
    gold = set_gold(MIXED_SYMBOLS)
    entities = {
        "items": [
            {"symbolic": "o1", "label_th": BALL},
            {"symbolic": "o2", "label_th": DONUT},
            {"symbolic": "o3", "label_th": CAKE},
        ]
    }
    correct = verdict(
        wrapped(SET_GOLDEN), answer_type="set", gold=gold, entities=entities, task_type="logical_composition"
    )
    assert correct.correct is True
    assert correct.entity_match is True
    wrong = verdict(
        wrapped(f"{BREAD} อยู่ทางซ้ายของ {DONUT}; {CAKE} อยู่ด้านหน้าของ {DONUT}"),
        answer_type="set",
        gold=gold,
        entities=entities,
        task_type="logical_composition",
    )
    assert wrong.correct is False
    assert wrong.reason == "entity_mismatch"


def test_set_without_named_entities_has_no_entity_verdict() -> None:
    gold = set_gold(MIXED_SYMBOLS)
    result = verdict(wrapped("ทางซ้าย; ด้านหน้า"), answer_type="set", gold=gold, task_type="logical_composition")
    assert result.entity_match is None


def test_parse_rendered_answer_set_builds_frame_qualified_values() -> None:
    gold = set_gold(MIXED_SYMBOLS)
    parsed = parse_rendered_answer(wrapped("ด้านหน้า; ทางซ้าย"), answer_type="set", gold=gold, entities=None)
    assert parsed == {"kind": "set", "values": ["image_plane:left", "scene_depth:front"]}


# --- golden fixtures and adversarial cases --------------------------------------


ORDER_RELATION_PHRASES = {
    "left_to_right": "เรียงจากซ้ายไปขวา",
    "right_to_left": "เรียงจากขวาไปซ้าย",
    "near_to_far": "เรียงจากใกล้กล้องที่สุดไปไกลกล้องที่สุด",
    "far_to_near": "เรียงจากไกลกล้องที่สุดไปใกล้กล้องที่สุด",
}


@pytest.mark.parametrize(("relation", "phrase"), list(ORDER_RELATION_PHRASES.items()))
def test_ordered_accepts_every_published_relation_label(relation: str, phrase: str) -> None:
    gold, entities = ordered_gold([BALL, DONUT, CAKE], direction=relation)
    chain = f"{BALL} -> {DONUT} -> {CAKE} ({phrase})"
    result = verdict(wrapped(chain), answer_type="ordered", gold=gold, entities=entities, task_type="ordering")
    assert result.correct is True
    assert result.reason == "ordered_match"


def test_rendered_source_gold_shape_is_accepted_for_every_question_type() -> None:
    """Gold dicts shaped exactly like the rendered adapter's decoded symbolic/entities columns."""
    red, blue, green = "ลูกบาศก์สีแดง", "ทรงกลมสีน้ำเงิน", "กรวยสีเขียว"
    pair = {
        "subject": {"symbolic": "obj:0", "label_th": red},
        "reference": {"symbolic": "obj:1", "label_th": blue},
    }
    direction_gold_row = {
        "kind": "direction",
        "value": "left",
        "frame": "image_plane",
        "axis": "x",
        **pair,
    }
    assert (
        verdict(
            wrapped(f"{red} -> {blue} ({red} อยู่ทางซ้ายของ {blue})"),
            answer_type="direction",
            gold=direction_gold_row,
            entities=pair,
        ).correct
        is True
    )
    assert (
        verdict(
            wrapped(f"{red} -> {blue} ({red} อยู่ทางซ้ายของ {blue})"),
            answer_type="direction",
            gold=direction_gold_row,
            entities=pair,
            task_type="multi_hop",
        ).correct
        is True
    )
    ordering_items = [
        {"symbolic": "obj:0", "label_th": red},
        {"symbolic": "obj:2", "label_th": green},
        {"symbolic": "obj:1", "label_th": blue},
    ]
    ordered_gold_row = {
        "kind": "ordered",
        "frame": "image_plane",
        "axis": "x",
        "items": ordering_items,
        "direction": "left_to_right",
    }
    assert (
        verdict(
            wrapped(f"{red} -> {green} -> {blue} (เรียงจากซ้ายไปขวา)"),
            answer_type="ordered",
            gold=ordered_gold_row,
            entities={"items": ordering_items},
            task_type="ordering",
        ).correct
        is True
    )
    set_gold_row = {
        "kind": "set",
        "frame": "mixed",
        "items": [
            {"symbolic": "image_plane:left", "label_th": "ซ้าย"},
            {"symbolic": "scene_depth:front", "label_th": "หน้า"},
        ],
    }
    set_answer = f"{red} -> {blue} ({red} อยู่ทางซ้ายของ {blue}); {red} -> {blue} ({red} อยู่ด้านหน้าของ {blue})"
    set_result = verdict(
        wrapped(set_answer), answer_type="set", gold=set_gold_row, entities=pair, task_type="logical_composition"
    )
    assert set_result.correct is True
    assert set_result.entity_match is True


def test_golden_rendered_fixtures_parse_as_the_dataset_contract() -> None:
    direction_gold_value, direction_entities = direction_gold("front", "scene_depth", subject=CAKE, reference=DONUT)
    assert (
        verdict(
            wrapped(DIRECTION_GOLDEN),
            answer_type="direction",
            gold=direction_gold_value,
            entities=direction_entities,
        ).correct
        is True
    )
    ordered_gold_value, ordered_entities = ordered_gold([BALL, DONUT, CAKE], direction="right_to_left")
    assert (
        verdict(
            wrapped(ORDERED_GOLDEN),
            answer_type="ordered",
            gold=ordered_gold_value,
            entities=ordered_entities,
            task_type="ordering",
        ).correct
        is True
    )
    assert verdict(wrapped(SET_GOLDEN), answer_type="set", gold=set_gold(MIXED_SYMBOLS)).correct is True


def test_answer_only_in_the_reasoning_trace_scores_false() -> None:
    gold, entities = direction_gold("left", "image_plane", subject=BALL, reference=DONUT)
    trace = f"ผมวิเคราะห์ภาพแล้ว {BALL} อยู่ทางซ้ายของ {DONUT} อย่างชัดเจน"
    assert extract_final_answer(trace) is None
    result = verdict(trace, answer_type="direction", gold=gold, entities=entities)
    assert result.correct is False
    assert result.reason == "unparsed"


def test_answer_only_inside_a_reasoning_tag_scores_false() -> None:
    gold, entities = direction_gold("left", "image_plane", subject=BALL, reference=DONUT)
    completion = f"<reasoning>{BALL} อยู่ทางซ้ายของ {DONUT}</reasoning>"
    assert extract_final_answer(completion) is None
    assert verdict(completion, answer_type="direction", gold=gold, entities=entities).correct is False


def test_reasoning_trace_ending_with_the_wrong_answer_is_not_rewarded() -> None:
    gold, entities = direction_gold("left", "image_plane", subject=BALL, reference=DONUT)
    trace = f"ผมวิเคราะห์ภาพแล้ว {BALL} อยู่ทางขวาของ {DONUT}"
    assert extract_final_answer(trace) is None
    result = verdict(trace, answer_type="direction", gold=gold, entities=entities)
    assert result.correct is False


def test_last_delimited_answer_wins_even_when_an_earlier_block_conflicts() -> None:
    gold, entities = direction_gold("left", "image_plane")
    completion = f"{wrapped('ทางซ้าย')}{wrapped('ทางขวา')}"
    assert extract_final_answer(completion) == "ทางขวา"
    result = verdict(completion, answer_type="direction", gold=gold, entities=entities)
    assert result.correct is False
    assert result.reason == "direction_mismatch"


def test_empty_completion_never_scores() -> None:
    gold, entities = direction_gold("left", "image_plane")
    for completion in ("", "   ", "\n\t "):
        result = verdict(completion, answer_type="direction", gold=gold, entities=entities)
        assert result.correct is False
        assert result.reason == "unparsed"


def test_unwrapped_structured_answers_are_compared_without_delimiters() -> None:
    for completion in ("ซ้าย", "ทางซ้าย", DIRECTION_GOLDEN, ORDERED_GOLDEN, SET_GOLDEN):
        assert extract_final_answer(completion) is None
    bare_gold, bare_entities = direction_gold("left", "image_plane")
    assert (
        rendered_verdict(
            "ซ้าย", answer_type="direction", gold=bare_gold, entities=bare_entities, task_type="relative_position"
        ).correct
        is True
    )
    direction_gold_row, direction_entities = direction_gold("front", "scene_depth", subject=CAKE, reference=DONUT)
    assert (
        rendered_verdict(
            DIRECTION_GOLDEN,
            answer_type="direction",
            gold=direction_gold_row,
            entities=direction_entities,
            task_type="relative_position",
        ).correct
        is True
    )
    ordered_gold_row, ordered_entities = ordered_gold([BALL, DONUT, CAKE], direction="right_to_left")
    assert (
        rendered_verdict(
            ORDERED_GOLDEN,
            answer_type="ordered",
            gold=ordered_gold_row,
            entities=ordered_entities,
            task_type="ordering",
        ).correct
        is True
    )
    assert (
        rendered_verdict(
            SET_GOLDEN,
            answer_type="set",
            gold=set_gold(MIXED_SYMBOLS),
            entities=None,
            task_type="logical_composition",
        ).correct
        is True
    )


def test_prose_trace_without_delimiters_is_never_rewarded() -> None:
    gold, entities = direction_gold("left", "image_plane")
    for trace in (
        "ผมวิเคราะห์ภาพแล้ว ทรงกลมสีฟ้าอยู่ทางซ้ายของโดนัทสีส้ม",
        "ดังนั้นคำตอบคือทางซ้าย",
        "จากภาพ ทรงกลมสีฟ้าอยู่ทางซ้าย",
    ):
        assert (
            rendered_verdict(
                trace, answer_type="direction", gold=gold, entities=entities, task_type="relative_position"
            ).correct
            is False
        )


# --- contract validation --------------------------------------------------------


def test_verdict_validates_the_gold_contract_loudly() -> None:
    with pytest.raises(ValueError):
        rendered_verdict(
            "<answer>ซ้าย</answer>",
            answer_type="direction",
            gold={"kind": "direction"},
            entities=None,
            task_type="relative_position",
        )
    with pytest.raises(ValueError):
        rendered_verdict(
            "<answer>ซ้าย</answer>",
            answer_type="direction",
            gold={"kind": "direction", "value": "left", "frame": "scene_depth"},
            entities=None,
            task_type="relative_position",
        )
    with pytest.raises(ValueError):
        rendered_verdict(
            "<answer>a -> b</answer>",
            answer_type="ordered",
            gold={"kind": "ordered"},
            entities=None,
            task_type="ordering",
        )
    with pytest.raises(ValueError):
        rendered_verdict(
            "<answer>ซ้าย</answer>",
            answer_type="ordered",
            gold={"kind": "direction", "value": "left", "frame": "image_plane"},
            entities=None,
            task_type="ordering",
        )
    with pytest.raises(ValueError):
        rendered_verdict(
            "<answer>ซ้าย</answer>",
            answer_type="boolean",
            gold={"kind": "boolean", "value": True},
            entities=None,
            task_type="existence",
        )
    with pytest.raises(ValueError):
        rendered_verdict(
            "<answer>ซ้าย</answer>",
            answer_type="direction",
            gold={"kind": "direction", "value": "left"},
            entities=None,
            task_type=" ",
        )


def test_parse_rendered_answer_validates_argument_types() -> None:
    gold, entities = direction_gold("left", "image_plane")
    with pytest.raises(TypeError):
        parse_rendered_answer(None, answer_type="direction", gold=gold, entities=entities)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_rendered_answer("<answer>ซ้าย</answer>", answer_type="direction", gold=gold, entities=[])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_rendered_answer("<answer>ซ้าย</answer>", answer_type="direction", gold=[], entities=None)  # type: ignore[arg-type]
