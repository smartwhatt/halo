"""Answer-contract semantics: cue inference, QC regressions and reward round-trip.

The QC fixture pins the selected/rejected pairs whose Thai answer surfaces or
symbolic types did not honour the question: a test that fails on these records is
the regression the contract module exists for.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from thai_spatial.schemas import (
    AnswerType,
    DifficultyBand,
    ReferenceFrame,
    SymbolicAnswer,
    TaskType,
)
from thai_spatial.vlm.answer_contract import (
    ANSWER_CONTRACT_CODES,
    AnswerContractFinding,
    NormalizedAnswer,
    answer_contract_report,
    expected_answer_types,
    natural_answer_roundtrip,
    normalize_answer_contract,
    validate_answer_contract,
)
from thai_spatial.vlm.contracts import VlmQuestion

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "qc_answer_contract_cases.json"


def load_cases() -> list[dict]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["cases"]


CASES = load_cases()


def make_question(
    question_th: str,
    answer_th: str,
    answer_symbolic: SymbolicAnswer,
    *,
    visual_evidence: list[str] | None = None,
    grounded_labels: list[str] | None = None,
) -> VlmQuestion:
    return VlmQuestion(
        question_th=question_th,
        answer_th=answer_th,
        answer_symbolic=answer_symbolic,
        task_type=TaskType.RELATIVE_POSITION,
        difficulty_band=DifficultyBand.EASY,
        reference_frame=ReferenceFrame.IMAGE,
        visual_evidence=visual_evidence or ["ภาพ"],
        spatial_operations=["RELATE"],
        reasoning_th="เหตุผลสำหรับคำตอบ",
        grounded_labels=grounded_labels or [],
    )


def question_from_case(case: dict) -> VlmQuestion:
    return make_question(
        case["question_th"],
        case["answer_th"],
        SymbolicAnswer.from_dict(case["answer_symbolic"]),
    )


def finding_codes(question: VlmQuestion) -> list[str]:
    return [finding.code for finding in validate_answer_contract(question)]


def error_codes(question: VlmQuestion) -> list[str]:
    return [finding.code for finding in validate_answer_contract(question) if finding.severity == "error"]


def with_normalized(question: VlmQuestion, normalized: NormalizedAnswer) -> VlmQuestion:
    return dataclasses.replace(question, answer_th=normalized.answer_th, answer_symbolic=normalized.answer_symbolic)


def label_answer(value: str, label_th: str | None = None) -> SymbolicAnswer:
    return SymbolicAnswer(type=AnswerType.LABEL, value=value, label_th=label_th or value)


def direction_answer(value: str) -> SymbolicAnswer:
    return SymbolicAnswer(type=AnswerType.DIRECTION, value=value)


def boolean_answer(value: bool) -> SymbolicAnswer:
    return SymbolicAnswer(type=AnswerType.BOOLEAN, value=value)


def count_answer(value: int) -> SymbolicAnswer:
    return SymbolicAnswer(type=AnswerType.COUNT, value=value)


def ordered_answer(items: list[str]) -> SymbolicAnswer:
    return SymbolicAnswer(type=AnswerType.ORDERED, value=items)


# ---------------------------------------------------------------------------
# QC comparison export regressions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES, ids=[f"{case['pair_id']}:{case['category']}" for case in CASES])
def test_qc_answer_contract_case(case: dict) -> None:
    question = question_from_case(case)
    findings = validate_answer_contract(question)
    codes = {finding.code for finding in findings}
    assert set(case["codes"]) <= codes, f"{case['pair_id']} reports {sorted(codes)}"
    assert all(finding.code in ANSWER_CONTRACT_CODES for finding in findings)
    ok, detail = natural_answer_roundtrip(question)
    assert ok is case["roundtrip"], f"{case['pair_id']}: {detail}"
    assert detail
    normalized = normalize_answer_contract(question)
    if case["normalizable"]:
        assert normalized is not None, f"{case['pair_id']} should be canonicalizable"
        canonical = with_normalized(question, normalized)
        canonical_ok, canonical_detail = natural_answer_roundtrip(canonical)
        assert canonical_ok, f"{case['pair_id']}: {canonical_detail}"
        assert not error_codes(canonical), f"{case['pair_id']} stays invalid"
    else:
        assert normalized is None, f"{case['pair_id']} must not be papered over"
        assert error_codes(question)


def test_selected_qc_regressions_cover_at_least_eight_problematic_examples() -> None:
    problematic = [case for case in CASES if case["status"] == "selected" and (case["codes"] or not case["roundtrip"])]
    assert len(problematic) >= 8
    categories = {case["category"] for case in problematic}
    for required in (
        "boolean_answer_with_extra_reasoning",
        "boolean_question_comparative_surface",
        "compound_question",
        "label_answer_is_reasoning",
        "label_vs_direction_mismatch",
        "ordered_answer_for_single_entity_question",
        "ordered_answer_unseparated_items",
    ):
        assert required in categories


def test_clean_selected_controls_have_no_error_findings() -> None:
    controls = [case for case in CASES if case["category"] == "clean_selected_control"]
    assert len(controls) >= 8
    for case in controls:
        question = question_from_case(case)
        assert not error_codes(question), case["pair_id"]
        assert natural_answer_roundtrip(question)[0], case["pair_id"]


def test_answer_contract_code_roster_is_exactly_the_documented_set() -> None:
    documented = {
        "answer_adds_absent_constraint",
        "answer_th_contradicts_symbolic",
        "answer_th_needs_canonicalization",
        "answer_th_not_normalizable",
        "answer_type_mismatch",
        "answer_type_undetermined",
        "comparison_axis_without_direction_ontology",
        "compound_question",
        "count_answer_approximate_or_range",
        "label_answer_is_reasoning",
        "label_answer_names_comparator",
        "ordered_answer_for_single_entity_question",
        "ordered_answer_without_order_cue",
        "ordered_item_not_named_in_question",
    }
    assert set(ANSWER_CONTRACT_CODES) == documented


def test_every_reported_code_is_in_the_stable_roster() -> None:
    reported = set()
    for case in CASES:
        reported.update(finding_codes(question_from_case(case)))
    assert reported <= set(ANSWER_CONTRACT_CODES)
    assert len(ANSWER_CONTRACT_CODES) == len(set(ANSWER_CONTRACT_CODES))


# ---------------------------------------------------------------------------
# Cue inference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question_th", "expected"),
    [
        ("มีคนนั่งอยู่กี่คน", AnswerType.COUNT),
        ("ต้นไม้อยู่ด้านหลังรถสีแดงหรือไม่", AnswerType.BOOLEAN),
        ("ขวดอยู่ด้านซ้ายหรือด้านขวาของขวดทรงสูง", AnswerType.DIRECTION),
        ("ถ้วยอยู่สูงกว่าหรือต่ำกว่าจาน", AnswerType.DIRECTION),
        ("ถ้วยอยู่ด้านใดของโต๊ะ", AnswerType.DIRECTION),
        ("วัตถุใดอยู่ระหว่างรถสองคัน", AnswerType.LABEL),
        ("เรียงลำดับรถจากใกล้ผู้ชมที่สุดไปไกลที่สุด", AnswerType.ORDERED),
        ("รถคันใดอยู่ใกล้ผู้ชมมากกว่า", AnswerType.LABEL),
    ],
)
def test_expected_answer_types_reads_the_leading_cue(question_th: str, expected: AnswerType) -> None:
    candidates = expected_answer_types(question_th)
    assert candidates
    assert candidates[0] is expected


def test_expected_answer_types_allows_label_and_direction_for_open_location_question() -> None:
    candidates = expected_answer_types("ถ้วยอยู่ตรงไหนของโต๊ะ")
    assert AnswerType.LABEL in candidates
    assert AnswerType.DIRECTION in candidates


def test_expected_answer_types_is_empty_without_an_answer_cue() -> None:
    assert expected_answer_types("รถสีขาวอยู่ใกล้รถสีเงิน") == ()


def test_shelf_labels_are_not_read_as_direction_choice() -> None:
    candidates = expected_answer_types("ชั้นวางที่มีถุงข้าวสารวางอยู่ด้านขวาสุด เป็นชั้นบนสุดหรือชั้นล่างสุดของชั้นวางสินค้า?")
    assert AnswerType.DIRECTION not in candidates
    assert AnswerType.LABEL in candidates


# ---------------------------------------------------------------------------
# Rule checks not visible in the QC fixture
# ---------------------------------------------------------------------------


def test_compound_question_requests_two_answer_components() -> None:
    question = make_question("ถ้วยอยู่ที่ไหน และจานอยู่ที่ไหน", "บนโต๊ะ", label_answer("บนโต๊ะ"))
    assert "compound_question" in finding_codes(question)


def test_ordered_truth_for_single_entity_question_is_rejected() -> None:
    question = make_question(
        "ระหว่างรถสีขาวกับรถสีเงิน คันใดอยู่ใกล้ผู้ชมที่สุด",
        "รถสีขาว, รถสีเงิน",
        ordered_answer(["รถสีขาว", "รถสีเงิน"]),
    )
    assert "ordered_answer_for_single_entity_question" in finding_codes(question)
    assert "answer_type_mismatch" in finding_codes(question)


def test_ordered_truth_without_an_order_request_is_rejected() -> None:
    question = make_question("มีอะไรบ้างในภาพ", "รถสีขาว, รถสีเงิน", ordered_answer(["รถสีขาว", "รถสีเงิน"]))
    assert "ordered_answer_without_order_cue" in finding_codes(question)


def test_ordered_items_must_be_named_in_question_or_evidence() -> None:
    unnamed = make_question(
        "เรียงลำดับรถจากใกล้ผู้ชมที่สุดไปไกลผู้ชมที่สุด", "รถสีขาว, รถสีเงิน", ordered_answer(["รถสีขาว", "รถสีเงิน"])
    )
    assert "ordered_item_not_named_in_question" in finding_codes(unnamed)
    evidenced = make_question(
        "เรียงลำดับรถจากใกล้ผู้ชมที่สุดไปไกลผู้ชมที่สุด",
        "รถสีขาว, รถสีเงิน",
        ordered_answer(["รถสีขาว", "รถสีเงิน"]),
        visual_evidence=["รถสีขาว", "รถสีเงิน"],
    )
    assert "ordered_item_not_named_in_question" not in finding_codes(evidenced)


def test_approximate_count_answer_is_rejected() -> None:
    question = make_question("มีรถกี่คัน", "ประมาณ 2 คัน", count_answer(2))
    assert "count_answer_approximate_or_range" in finding_codes(question)
    assert normalize_answer_contract(question) is None


def test_count_answer_with_absent_filter_is_rejected() -> None:
    question = make_question("มีรถกี่คัน", "2 คันที่จอดอยู่ใต้หลังคา", count_answer(2))
    assert "answer_adds_absent_constraint" in finding_codes(question)


def test_label_answer_surface_must_be_an_entity_name() -> None:
    question = make_question(
        "วัตถุใดอยู่ระหว่างรถสองคัน",
        "ถ้วยและจานอยู่ตรงกลาง แต่สิ่งที่อยู่ระหว่างกันคือถ้วย",
        label_answer("ถ้วย", "ถ้วยและจานอยู่ตรงกลาง แต่สิ่งที่อยู่ระหว่างกันคือถ้วย"),
    )
    assert "label_answer_is_reasoning" in finding_codes(question)
    normalized = normalize_answer_contract(question)
    assert normalized is not None
    assert normalized.answer_th == "ถ้วย"
    assert natural_answer_roundtrip(with_normalized(question, normalized))[0]


def test_label_answer_may_not_add_a_region_absent_from_question() -> None:
    question = make_question("วัตถุใดอยู่ระหว่างรถสองคัน", "กล่องใต้หลังคา", label_answer("กล่องใต้หลังคา"))
    assert "answer_adds_absent_constraint" in finding_codes(question)


def test_label_answer_cannot_be_a_comparator() -> None:
    question = make_question("รถคันใดอยู่ใกล้ผู้ชมมากกว่า", "ใกล้กว่า", label_answer("ใกล้กว่า"))
    assert "label_answer_names_comparator" in finding_codes(question)


def test_answer_type_must_match_the_question_cue() -> None:
    question = make_question("มีรถกี่คัน", "ใช่", boolean_answer(True))
    assert "answer_type_mismatch" in finding_codes(question)


def test_undetermined_cue_is_a_warning_not_an_error() -> None:
    findings = validate_answer_contract(make_question("รถสีขาวอยู่ใกล้รถสีเงิน", "รถสีขาว", label_answer("รถสีขาว")))
    undetermined = [finding for finding in findings if finding.code == "answer_type_undetermined"]
    assert undetermined and undetermined[0].severity == "warning"


def test_answer_that_contradicts_the_ground_truth_is_reported() -> None:
    question = make_question("ถ้วยอยู่ด้านซ้ายหรือด้านขวาของจาน", "ด้านขวา", direction_answer("left"))
    assert "answer_th_contradicts_symbolic" in finding_codes(question)


def test_unreadable_answer_is_not_normalizable() -> None:
    question = make_question("ถ้วยอยู่ด้านซ้ายหรือด้านขวาของจาน", "ไม่ทราบ", direction_answer("left"))
    assert "answer_th_not_normalizable" in finding_codes(question)
    assert normalize_answer_contract(question) is None


# ---------------------------------------------------------------------------
# Reward round-trip
# ---------------------------------------------------------------------------


def test_roundtrip_uses_the_reward_normalizer_for_thai_surfaces() -> None:
    cases = [
        (
            make_question("ถ้วยอยู่สูงกว่าจานหรือไม่", "ใช่", boolean_answer(True)),
            True,
        ),
        (
            make_question("ถ้วยอยู่สูงกว่าจานหรือไม่", "ใช่ ต้นไม้อยู่ด้านหลังรถ", boolean_answer(True)),
            False,
        ),
        (make_question("มีรถกี่คัน", "๒ คัน", count_answer(2)), True),
        (make_question("มีรถกี่คัน", "สองคัน", count_answer(2)), True),
        (make_question("ถ้วยอยู่ด้านซ้ายหรือด้านขวาของจาน", "ทางซ้าย", direction_answer("left")), True),
        (make_question("วัตถุใดอยู่ระหว่างรถสองคัน", "ถ้วย", label_answer("ถ้วย")), True),
        (
            make_question(
                "เรียงลำดับรถจากใกล้ผู้ชมที่สุดไปไกลผู้ชมที่สุด: รถสีขาว รถสีเงิน",
                "รถสีขาว, รถสีเงิน",
                ordered_answer(["รถสีขาว", "รถสีเงิน"]),
            ),
            True,
        ),
    ]
    for question, expected in cases:
        ok, detail = natural_answer_roundtrip(question)
        assert ok is expected, f"{question.answer_th!r}: {detail}"


def test_roundtrip_detail_names_the_reward_normalizer() -> None:
    question = make_question("ถ้วยอยู่สูงกว่าจานหรือไม่", "ใช่ ต้นไม้อยู่ด้านหลังรถ", boolean_answer(True))
    ok, detail = natural_answer_roundtrip(question)
    assert not ok
    assert "thai_spatial.rewards.normalization" in detail
    assert "boolean" in detail


# ---------------------------------------------------------------------------
# Canonicalization
# ---------------------------------------------------------------------------


def test_normalize_boolean_answer_with_explanation() -> None:
    question = make_question("ต้นไม้อยู่ด้านหลังรถสีแดงหรือไม่", "ใช่ ต้นไม่อยู่ด้านหลังรถ", boolean_answer(True))
    normalized = normalize_answer_contract(question)
    assert normalized is not None
    assert normalized.answer_th == "ใช่"
    assert normalized.changed
    assert natural_answer_roundtrip(with_normalized(question, normalized))[0]


def test_normalize_boolean_from_comparative_surface() -> None:
    question = make_question("กระจกหน้าของรถสีแดงคันนี้อยู่สูงกว่าฝากระโปรงหน้าหรือไม่", "สูงกว่า", boolean_answer(True))
    normalized = normalize_answer_contract(question)
    assert normalized is not None
    assert normalized.answer_th == "ใช่"
    assert normalized.answer_symbolic.value is True
    assert natural_answer_roundtrip(with_normalized(question, normalized))[0]


def test_normalize_boolean_from_opposite_comparative_surface() -> None:
    question = make_question("ถ้วยอยู่สูงกว่าจานหรือไม่", "ต่ำกว่า", boolean_answer(False))
    normalized = normalize_answer_contract(question)
    assert normalized is not None
    assert normalized.answer_th == "ไม่ใช่"
    assert normalized.answer_symbolic.value is False


def test_normalize_label_comparative_to_direction() -> None:
    question = make_question(
        "กระถางต้นไม้ที่วางอยู่หน้าเรือนไม้หลังใหญ่ อยู่สูงกว่าหรือต่ำกว่าผิวน้ำ",
        "สูงกว่าผิวน้ำ",
        label_answer("สูงกว่า", "สูงกว่าผิวน้ำ"),
    )
    normalized = normalize_answer_contract(question)
    assert normalized is not None
    assert normalized.answer_symbolic.type is AnswerType.DIRECTION
    assert normalized.answer_symbolic.value == "above"
    assert natural_answer_roundtrip(with_normalized(question, normalized))[0]
    assert not error_codes(with_normalized(question, normalized))


def test_normalize_direction_surface_keeps_the_self_describing_phrase() -> None:
    question = make_question(
        "เรือนไม้ที่อยู่ใกล้ผู้ชมที่สุดในภาพอยู่ด้านซ้ายหรือด้านขวาของภาพ?",
        "อยู่ด้านขวาของภาพ",
        direction_answer("right"),
    )
    normalized = normalize_answer_contract(question)
    assert normalized is not None
    assert normalized.answer_th == "ด้านขวา"
    assert natural_answer_roundtrip(with_normalized(question, normalized))[0]


def test_normalize_ordered_surface_joins_items_for_the_reward_splitter() -> None:
    question = make_question(
        "เรียงลำดับรถจากใกล้ผู้ชมที่สุดไปไกลที่สุด ระหว่างรถสีขาว รถสีเงิน และรถสีแดง",
        "รถสีขาว รถสีเงิน รถสีแดง",
        ordered_answer(["รถสีขาว", "รถสีเงิน", "รถสีแดง"]),
    )
    normalized = normalize_answer_contract(question)
    assert normalized is not None
    assert normalized.answer_th == "รถสีขาว, รถสีเงิน, รถสีแดง"
    assert natural_answer_roundtrip(with_normalized(question, normalized))[0]


def test_normalize_returns_none_for_structural_violations() -> None:
    compound = make_question("ถ้วยอยู่ที่ไหน และจานอยู่ที่ไหน", "บนโต๊ะ", label_answer("บนโต๊ะ"))
    assert normalize_answer_contract(compound) is None
    single_entity = make_question("รถคันใดอยู่ลำดับที่สอง", "รถสีขาว, รถสีเงิน", ordered_answer(["รถสีขาว", "รถสีเงิน"]))
    assert normalize_answer_contract(single_entity) is None
    approximate = make_question("มีรถกี่คัน", "ประมาณ 2 คัน", count_answer(2))
    assert normalize_answer_contract(approximate) is None


def test_normalize_leaves_an_already_canonical_answer_unchanged() -> None:
    question = make_question("มีรถกี่คัน", "2 คัน", count_answer(2))
    normalized = normalize_answer_contract(question)
    assert normalized is not None
    assert not normalized.changed
    assert normalized.answer_th == "2 คัน"


def test_normalization_reports_its_changes() -> None:
    question = make_question(
        "วัตถุใดอยู่ระหว่างผู้หญิงสองคน", "ถ้วยและจานอยู่ตรงกลาง แต่คือถ้วย", label_answer("ถ้วย", "ถ้วยและจานอยู่ตรงกลาง แต่คือถ้วย")
    )
    normalized = normalize_answer_contract(question)
    assert normalized is not None
    assert normalized.changed
    assert "answer_th" in normalized.changes


# ---------------------------------------------------------------------------
# Pipeline report
# ---------------------------------------------------------------------------


def test_answer_contract_report_is_json_serializable_for_the_pipeline_slot() -> None:
    case = next(case for case in CASES if case["category"] == "boolean_answer_with_extra_reasoning")
    report = answer_contract_report(question_from_case(case))
    assert report["expected_answer_types"] == ["boolean"]
    assert report["clean"] is True
    assert report["roundtrip_ok"] is False
    assert report["normalized"] is not None
    assert report["normalized"]["answer_th"] == "ใช่"
    assert all({"code", "detail", "severity"} <= set(finding) for finding in report["findings"])
    assert json.dumps(report, ensure_ascii=False)


def test_answer_contract_report_flags_unfixable_record() -> None:
    case = next(case for case in CASES if case["category"] == "ordered_answer_for_single_entity_question")
    report = answer_contract_report(question_from_case(case))
    assert report["clean"] is False
    assert report["normalized"] is None
    codes = {finding["code"] for finding in report["findings"]}
    assert "ordered_answer_for_single_entity_question" in codes


def test_finding_to_dict_keeps_the_stable_triplet() -> None:
    finding = AnswerContractFinding(code="compound_question", detail="two requests", severity="error")
    assert finding.to_dict() == {"code": "compound_question", "detail": "two requests", "severity": "error"}
