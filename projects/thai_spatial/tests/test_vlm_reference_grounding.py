"""Entity-reference grounding: parsing, normalization, geometry evidence and the review policy.

Every comparison runs offline on plain JSON payloads, as the pipeline calls the module.
The QC regressions are the selected `revised_6::img_d47aaaa21570b159::0` pair (the
generator's soy-sauce bottle is the solver's fish-sauce bottle, yet both answer "left")
and its two-reference sibling, where compatible attributes must pair the references
before the label conflict is reported.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from thai_spatial.schemas import (
    AnswerType,
    DifficultyBand,
    Direction,
    ReferenceFrame,
    SymbolicAnswer,
    TaskType,
)
from thai_spatial.vlm.contracts import Agreement, SolverAnswer, VlmOutputError, VlmQuestion
from thai_spatial.vlm.reference_grounding import (
    ATTRIBUTE_MISMATCH,
    DEFAULT_MIN_BBOX_IOU,
    DEFAULT_POINT_TOLERANCE,
    EXTRA_REFERENCE,
    GENERATOR_REFERENCE_FRAGMENT,
    GEOMETRY_MISMATCH,
    GROUNDING_FINDING_CODES,
    INVALID_GEOMETRY,
    LABEL_CONFLICT,
    MATCHED,
    MISSING_REFERENCE,
    REFERENCE_GROUNDING_PROMPT_VERSION,
    SOLVER_REFERENCE_FRAGMENT,
    GroundingFinding,
    GroundingReport,
    GroundingStage,
    ReferencedEntity,
    bbox_iou,
    compare_reference_grounding,
    grounding_agreement,
    is_normalized_bbox,
    is_normalized_point,
    normalize_bbox,
    normalize_point,
    parse_referenced_entities,
    point_inside_bbox,
    reference_rejection_codes,
)
from thai_spatial.vlm.solver import compare_answers

PROMPT_PATH = Path(__file__).parents[1] / "prompts" / "vlm_reference_grounding.md"


def _entity(
    label_th: str,
    attributes: list[str] | None = None,
    *,
    bbox: list[float] | None = None,
    point: list[float] | None = None,
) -> dict[str, object]:
    entity: dict[str, object] = {"label_th": label_th}
    if attributes is not None:
        entity["attributes"] = attributes
    if bbox is not None:
        entity["bbox"] = bbox
    if point is not None:
        entity["point"] = point
    return entity


def _payload(*entities: dict[str, object]) -> dict[str, object]:
    return {"referenced_entities": list(entities)}


def _codes(report: GroundingReport) -> list[str]:
    return [finding.code for finding in report.findings]


def _findings(report: GroundingReport, code: str) -> list[GroundingFinding]:
    return [finding for finding in report.findings if finding.code == code]


def _left_question() -> VlmQuestion:
    return VlmQuestion(
        question_th="ขวดน้ำปลาอยู่ทางซ้ายหรือขวาของขวดซีอิ๊ว",
        answer_th="อยู่ทางซ้าย",
        answer_symbolic=SymbolicAnswer(type=AnswerType.DIRECTION, value=Direction.LEFT),
        task_type=TaskType.RELATIVE_POSITION,
        difficulty_band=DifficultyBand.EASY,
        reference_frame=ReferenceFrame.IMAGE,
        visual_evidence=["เห็นขวดทั้งสองบนชั้นวาง"],
        spatial_operations=["RELATE"],
        reasoning_th="ขวดน้ำปลาอยู่ทางซ้ายของขวดซีอิ๊วเมื่อมองจากภาพ",
        grounded_labels=["ขวดน้ำปลา", "ขวดซีอิ๊ว"],
    )


def _left_answer() -> SolverAnswer:
    return SolverAnswer(
        answer_th="อยู่ทางซ้าย",
        answer_symbolic=SymbolicAnswer(type=AnswerType.DIRECTION, value=Direction.LEFT),
        confidence=0.95,
        reasoning_th="ขวดน้ำปลาอยู่ทางซ้ายของขวดซีอิ๊ว",
    )


# ---------------------------------------------------------------------------
# Label resolution
# ---------------------------------------------------------------------------


def test_exact_label_match_is_one_matched_reference() -> None:
    report = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลา", ["ฉลากสีเขียว"])),
        _payload(_entity("ขวดน้ำปลา", ["ฉลากสีเขียว"])),
    )
    assert report.checked is True
    assert _codes(report) == [MATCHED]
    assert report.review_required is False
    assert len(report.matches) == 1
    assert report.disagreements == ()


def test_unmatched_labels_report_missing_and_extra_and_require_review() -> None:
    report = compare_reference_grounding(_payload(_entity("ซีอิ๊ว")), _payload(_entity("น้ำปลา")))
    assert _codes(report) == [MISSING_REFERENCE, EXTRA_REFERENCE]
    assert report.review_required is True
    assert grounding_agreement(report) is Agreement.DISAGREE
    missing = _findings(report, MISSING_REFERENCE)[0]
    assert "ซีอิ๊ว" in missing.detail
    extra = _findings(report, EXTRA_REFERENCE)[0]
    assert "น้ำปลา" in extra.detail


def test_conflicting_soy_and_fish_sauce_triggers_review_even_when_answers_agree() -> None:
    """The selected QC pair: both stages answer LEFT, but one resolved soy sauce and the other fish sauce."""
    question = _left_question()
    answer = _left_answer()
    agreement, reason = compare_answers(question, answer)
    assert agreement is Agreement.AGREE, reason

    report = compare_reference_grounding(
        _payload(_entity("ขวดซีอิ๊ว", ["ฉลากสีเขียว"])),
        _payload(_entity("ขวดน้ำปลา", ["ฉลากสีเขียว", "ตราแม่ครัว"])),
    )
    assert _codes(report) == [LABEL_CONFLICT]
    assert report.review_required is True
    assert grounding_agreement(report) is Agreement.DISAGREE
    conflict = _findings(report, LABEL_CONFLICT)[0]
    assert conflict.expected == "ขวดซีอิ๊ว"
    assert conflict.observed == "ขวดน้ำปลา"
    assert "ฉลากสีเขียว" in conflict.detail
    assert reference_rejection_codes(report) == ("reference:label_conflict",)


def test_two_references_pair_by_compatible_attributes_before_conflicting() -> None:
    """The second shelf reference confirms an identical label; the green-label bottle is the conflict."""
    report = compare_reference_grounding(
        _payload(
            _entity("ขวดซีอิ๊ว", ["ฉลากสีเขียว"]),
            _entity("ขวดน้ำปลา", ["ชั้นกลาง"]),
        ),
        _payload(
            _entity("ขวดน้ำปลา", ["ฉลากสีเขียว", "ตราแม่ครัว"]),
            _entity("ขวดน้ำปลา", ["ชั้นกลาง"]),
        ),
    )
    assert _codes(report) == [MATCHED, LABEL_CONFLICT]
    assert report.review_required is True
    matched = _findings(report, MATCHED)[0]
    assert matched.detail.startswith("both stages resolve 'ขวดน้ำปลา'")
    assert "attributes agree" in matched.detail


def test_duplicate_labels_match_one_to_one() -> None:
    report = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลา"), _entity("ขวดน้ำปลา")),
        _payload(_entity("ขวดน้ำปลา")),
    )
    assert _codes(report) == [MATCHED, MISSING_REFERENCE]
    assert report.review_required is True


def test_label_containment_is_not_a_match() -> None:
    report = compare_reference_grounding(_payload(_entity("ขวดน้ำปลา")), _payload(_entity("น้ำปลา")))
    assert MATCHED not in _codes(report)
    assert report.review_required is True


def test_reward_surface_normalization_matches_equivalent_labels() -> None:
    report = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลาครับ")),
        _payload(_entity("ขวด น้ำปลา")),
    )
    assert _codes(report) == [MATCHED]


def test_alias_maps_a_surface_to_its_canonical_label() -> None:
    report = compare_reference_grounding(
        _payload(_entity("ซีอิ๊ว")),
        _payload(_entity("ซีอิ๊วขาว")),
        aliases={"ซีอิ๊ว": ["ซีอิ๊วขาว"]},
    )
    assert _codes(report) == [MATCHED]


def test_alias_owned_by_two_labels_never_matches() -> None:
    """A shared alias surface is ambiguous evidence and must not create a false positive."""
    report = compare_reference_grounding(
        _payload(_entity("ซีอิ๊ว")),
        _payload(_entity("ซอสปรุงรส")),
        aliases={"ซีอิ๊ว": ["ซอสปรุงรส"], "น้ำปลา": ["ซอสปรุงรส"]},
    )
    assert MATCHED not in _codes(report)
    assert MISSING_REFERENCE in _codes(report)
    assert EXTRA_REFERENCE in _codes(report)


# ---------------------------------------------------------------------------
# Attributes
# ---------------------------------------------------------------------------


def test_contradicting_attributes_on_a_matched_label_report_attribute_mismatch() -> None:
    report = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลา", ["ฉลากสีเขียว"])),
        _payload(_entity("ขวดน้ำปลา", ["ฉลากสีส้ม"])),
    )
    assert _codes(report) == [MATCHED, ATTRIBUTE_MISMATCH]
    assert report.review_required is True
    finding = _findings(report, ATTRIBUTE_MISMATCH)[0]
    assert "ฉลากสีเขียว" in finding.detail
    assert "ฉลากสีส้ม" in finding.detail


def test_attribute_subset_is_compatible_and_does_not_trigger_review() -> None:
    report = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลา", ["ฉลากสีเขียว"])),
        _payload(_entity("ขวดน้ำปลา", ["ฉลากสีเขียว", "ตราแม่ครัว"])),
    )
    assert _codes(report) == [MATCHED]
    assert report.review_required is False


def test_colour_marker_is_normalized_for_attributes() -> None:
    report = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลา", ["ฉลากสีเขียว"])),
        _payload(_entity("ขวดน้ำปลา", ["ฉลากเขียว"])),
    )
    assert _codes(report) == [MATCHED]


def test_one_sided_attributes_are_not_comparable() -> None:
    report = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลา", ["ฉลากสีเขียว"])),
        _payload(_entity("ขวดน้ำปลา")),
    )
    assert _codes(report) == [MATCHED]
    assert report.review_required is False


# ---------------------------------------------------------------------------
# Geometry validation and agreement
# ---------------------------------------------------------------------------


def test_normalized_bbox_validation() -> None:
    for valid in ([0.0, 0.0, 1.0, 1.0], [0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]):
        assert is_normalized_bbox(valid)
        assert normalize_bbox(valid) == tuple(float(value) for value in valid)
    for invalid in (
        [0.3, 0.2, 0.1, 0.4],
        [-0.1, 0.0, 0.5, 0.5],
        [0.0, 0.0, 1.1, 1.0],
        [0.0, 0.0, 0.5],
        [0.0, 0.0, 0.5, 0.5, 0.5],
        [True, 0.0, 0.5, 0.5],
        [float("nan"), 0.0, 0.5, 0.5],
        "0.1,0.2,0.3,0.4",
    ):
        assert not is_normalized_bbox(invalid)
        assert normalize_bbox(invalid) is None


def test_normalized_point_validation() -> None:
    for valid in ([0.0, 0.0], [1.0, 1.0], [0.5, 0.5]):
        assert is_normalized_point(valid)
        assert normalize_point(valid) == tuple(float(value) for value in valid)
    for invalid in ([1.1, 0.5], [-0.1, 0.0], [0.5], [0.5, 0.5, 0.5], [float("inf"), 0.5], "0.5,0.5"):
        assert not is_normalized_point(invalid)
        assert normalize_point(invalid) is None


def test_bbox_iou_and_point_containment_helpers() -> None:
    assert bbox_iou([0.0, 0.0, 0.5, 0.5], [0.0, 0.0, 0.5, 0.5]) == pytest.approx(1.0)
    assert bbox_iou([0.0, 0.0, 0.2, 0.2], [0.8, 0.8, 1.0, 1.0]) == pytest.approx(0.0)
    assert bbox_iou([0.0, 0.0, 0.6, 0.6], [0.2, 0.2, 0.6, 0.6]) == pytest.approx(0.16 / 0.36)
    assert point_inside_bbox([0.5, 0.5], [0.4, 0.4, 0.6, 0.6]) is True
    assert point_inside_bbox([0.35, 0.5], [0.4, 0.4, 0.6, 0.6]) is False
    assert point_inside_bbox([0.35, 0.5], [0.4, 0.4, 0.6, 0.6], margin=0.1) is True
    with pytest.raises(ValueError, match="normalized"):
        bbox_iou([0.5, 0.5, 0.1, 0.1], [0.0, 0.0, 0.5, 0.5])
    with pytest.raises(ValueError, match="normalized"):
        point_inside_bbox([1.2, 0.5], [0.0, 0.0, 1.0, 1.0])


def test_bbox_agreement_for_a_matched_label() -> None:
    matched = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลา", bbox=[0.1, 0.1, 0.3, 0.3])),
        _payload(_entity("ขวดน้ำปลา", bbox=[0.1, 0.1, 0.3, 0.3])),
    )
    assert _codes(matched) == [MATCHED]
    assert "bbox IoU 1.00" in matched.matches[0].detail

    mismatched = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลา", bbox=[0.0, 0.0, 0.2, 0.2])),
        _payload(_entity("ขวดน้ำปลา", bbox=[0.8, 0.8, 1.0, 1.0])),
    )
    assert _codes(mismatched) == [MATCHED, GEOMETRY_MISMATCH]
    assert mismatched.review_required is True


def test_point_evidence_is_compared_by_containment() -> None:
    inside = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลา", bbox=[0.4, 0.4, 0.6, 0.6])),
        _payload(_entity("ขวดน้ำปลา", point=[0.5, 0.5])),
    )
    assert _codes(inside) == [MATCHED]
    assert "inside" in inside.matches[0].detail

    near_miss = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลา", bbox=[0.4, 0.4, 0.6, 0.6])),
        _payload(_entity("ขวดน้ำปลา", point=[0.65, 0.5])),
    )
    assert _codes(near_miss) == [MATCHED]

    outside = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลา", bbox=[0.4, 0.4, 0.6, 0.6])),
        _payload(_entity("ขวดน้ำปลา", point=[0.9, 0.9])),
    )
    assert _codes(outside) == [MATCHED, GEOMETRY_MISMATCH]


def test_point_distance_respects_the_tolerance() -> None:
    close = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลา", point=[0.5, 0.5])),
        _payload(_entity("ขวดน้ำปลา", point=[0.55, 0.5])),
    )
    assert _codes(close) == [MATCHED]

    far = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลา", point=[0.5, 0.5])),
        _payload(_entity("ขวดน้ำปลา", point=[0.9, 0.9])),
    )
    assert _codes(far) == [MATCHED, GEOMETRY_MISMATCH]


def test_invalid_geometry_is_reported_dropped_and_never_blocks_the_label() -> None:
    report = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลา", bbox=[0.6, 0.1, 0.4, 0.5])),
        _payload(_entity("ขวดน้ำปลา", point=[1.2, 0.5])),
    )
    assert _codes(report) == [INVALID_GEOMETRY, INVALID_GEOMETRY, MATCHED]
    assert report.review_required is True
    assert report.generator.entities[0].bbox is None
    assert report.solver.entities[0].point is None
    details = [finding.detail for finding in _findings(report, INVALID_GEOMETRY)]
    assert any("bbox" in detail and "ขวดน้ำปลา" in detail for detail in details)
    assert any("point" in detail and "0..1" in detail for detail in details)


def test_parser_reports_invalid_geometry_as_a_finding_not_an_error() -> None:
    declaration = parse_referenced_entities(
        _payload(_entity("ขวดน้ำปลา", bbox=[0.0, 0.0, 0.0, 0.5], point=[0.5, 1.5])),
        stage=GroundingStage.GENERATOR,
    )
    assert declaration.present is True
    assert len(declaration.entities) == 1
    assert declaration.entities[0].bbox is None
    assert declaration.entities[0].point is None
    assert [finding.code for finding in declaration.findings] == [INVALID_GEOMETRY, INVALID_GEOMETRY]


def test_geometry_thresholds_are_configurable_and_recorded() -> None:
    bounded = (
        _payload(_entity("ขวดน้ำปลา", bbox=[0.0, 0.0, 0.6, 0.6])),
        _payload(_entity("ขวดน้ำปลา", bbox=[0.2, 0.2, 0.6, 0.6])),
    )
    default = compare_reference_grounding(*bounded)
    assert _codes(default) == [MATCHED, GEOMETRY_MISMATCH]
    assert default.min_bbox_iou == DEFAULT_MIN_BBOX_IOU

    lenient = compare_reference_grounding(*bounded, min_bbox_iou=0.3)
    assert _codes(lenient) == [MATCHED]
    assert lenient.min_bbox_iou == 0.3

    points = (
        _payload(_entity("ขวดน้ำปลา", point=[0.5, 0.5])),
        _payload(_entity("ขวดน้ำปลา", point=[0.65, 0.5])),
    )
    assert _codes(compare_reference_grounding(*points)) == [MATCHED, GEOMETRY_MISMATCH]
    widened = compare_reference_grounding(*points, point_tolerance=0.2)
    assert _codes(widened) == [MATCHED]
    assert widened.point_tolerance == 0.2
    assert widened.to_dict()["point_tolerance"] == 0.2

    with pytest.raises(ValueError, match="min_bbox_iou"):
        compare_reference_grounding(*bounded, min_bbox_iou=0.0)
    with pytest.raises(ValueError, match="point_tolerance"):
        compare_reference_grounding(*bounded, point_tolerance=2.0)


# ---------------------------------------------------------------------------
# Declaration lifecycle and report shape
# ---------------------------------------------------------------------------


def test_missing_and_extra_references_are_reported_separately() -> None:
    report = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลา"), _entity("ขวดซีอิ๊ว")),
        _payload(_entity("ขวดน้ำปลา")),
    )
    assert _codes(report) == [MATCHED, MISSING_REFERENCE]
    assert report.review_required is True

    extras_only = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลา")),
        _payload(_entity("ขวดน้ำปลา"), _entity("ชั้นวาง")),
    )
    assert _codes(extras_only) == [MATCHED, EXTRA_REFERENCE]
    assert extras_only.review_required is False
    assert len(extras_only.disagreements) == 1


def test_absent_and_empty_declarations_are_unchecked_not_reviewed() -> None:
    report = compare_reference_grounding(_payload(_entity("ขวดน้ำปลา")), {"answer_th": "อยู่ทางซ้าย"})
    assert report.checked is False
    assert report.review_required is False
    assert report.unchecked_reason is not None and "solver" in report.unchecked_reason
    assert grounding_agreement(report) is Agreement.UNVERIFIED
    assert reference_rejection_codes(report) == ()

    empty = compare_reference_grounding(_payload(), _payload(_entity("ขวดน้ำปลา")))
    assert empty.checked is False
    assert empty.unchecked_reason is not None and "declared no referenced_entities" in empty.unchecked_reason


def test_malformed_entity_structure_raises_a_contract_error() -> None:
    with pytest.raises(VlmOutputError, match="label_th"):
        parse_referenced_entities({"referenced_entities": [{"attributes": []}]}, stage=GroundingStage.GENERATOR)
    with pytest.raises(VlmOutputError, match="must be a list"):
        parse_referenced_entities({"referenced_entities": "ขวดน้ำปลา"}, stage=GroundingStage.SOLVER)
    with pytest.raises(VlmOutputError, match="entries must be strings"):
        parse_referenced_entities(
            {"referenced_entities": [{"label_th": "ขวด", "attributes": [1]}]},
            stage=GroundingStage.GENERATOR,
        )


def test_parsed_declarations_compare_directly() -> None:
    generator = parse_referenced_entities(_payload(_entity("ขวดน้ำปลา", ["ฉลากสีเขียว"])), stage=GroundingStage.GENERATOR)
    solver = parse_referenced_entities(_payload(_entity("ขวดน้ำปลา", ["ฉลากสีเขียว"])), stage=GroundingStage.SOLVER)
    assert compare_reference_grounding(generator, solver).review_required is False
    with pytest.raises(ValueError, match="solver declaration"):
        compare_reference_grounding(_payload(_entity("ขวดน้ำปลา")), generator)


def test_entity_construction_cleans_the_label_and_attributes() -> None:
    entity = ReferencedEntity(label_th="ขวดน้ำปลาครับ", attributes=("ฉลากสีเขียว",))
    assert entity.label_th == "ขวดน้ำปลา"
    assert entity.attributes == ("ฉลากสีเขียว",)
    with pytest.raises(ValueError, match="label_th"):
        ReferencedEntity(label_th="...")


def test_report_serializes_to_json_evidence() -> None:
    report = compare_reference_grounding(
        _payload(_entity("ขวดน้ำปลา", ["ฉลากสีเขียว"], bbox=[0.1, 0.1, 0.3, 0.3])),
        _payload(_entity("ขวดซีอิ๊ว", ["ฉลากสีเขียว"], bbox=[0.1, 0.1, 0.3, 0.3])),
    )
    payload = json.loads(json.dumps(report.to_dict(), ensure_ascii=False))
    assert payload["checked"] is True
    assert payload["review_required"] is True
    assert payload["finding_counts"] == {LABEL_CONFLICT: 1}
    assert payload["generator_entities"][0]["bbox"] == [0.1, 0.1, 0.3, 0.3]
    assert payload["findings"][0]["code"] == LABEL_CONFLICT
    assert payload["min_bbox_iou"] == DEFAULT_MIN_BBOX_IOU
    assert payload["point_tolerance"] == DEFAULT_POINT_TOLERANCE


# ---------------------------------------------------------------------------
# Prompt assets
# ---------------------------------------------------------------------------


def test_prompt_markdown_mirrors_the_python_fragments_and_finding_codes() -> None:
    text = PROMPT_PATH.read_text(encoding="utf-8")
    assert REFERENCE_GROUNDING_PROMPT_VERSION in text
    assert GENERATOR_REFERENCE_FRAGMENT in text
    assert SOLVER_REFERENCE_FRAGMENT in text
    for code in GROUNDING_FINDING_CODES:
        assert f"`{code}`" in text
    assert '"referenced_entities"' in GENERATOR_REFERENCE_FRAGMENT
    assert '"referenced_entities"' in SOLVER_REFERENCE_FRAGMENT
    assert '"bbox"' in GENERATOR_REFERENCE_FRAGMENT
    assert '"point"' in SOLVER_REFERENCE_FRAGMENT
    assert "blind" in SOLVER_REFERENCE_FRAGMENT.lower()
