"""Tests for the skill catalog: sampling, support checks and requested-skill coverage.

The positive examples are copied from the 14-image QC comparison export and the
negative cases pin the structural rules: a plain LOCATE→COUNT is not conditional
counting, a LOCATE→RELATE is not multi-hop reference resolution, and a single FILTER is
not logical composition.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from thai_spatial.schemas import AnswerType, TaskType
from thai_spatial.vlm.contracts import SpatialPrimitive, VlmQuestion, question_from_payload
from thai_spatial.vlm.difficulty_policy import MEANINGFUL_PRIMITIVES
from thai_spatial.vlm.skills import (
    COMMON_REJECTION_CRITERIA,
    DEFAULT_SKILL_SAMPLING,
    SKILL_SPEC_VERSION,
    SKILL_SPECS,
    SkillCoverage,
    SkillExample,
    SkillExampleStep,
    SkillId,
    SkillSamplingConfig,
    SkillSpec,
    check_skill_support,
    example_question,
    get_skill_spec,
    sample_skill_requests,
    skill_specs,
    validate_skill_coverage,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _step(
    number: int, primitive: str, target: str, *, depends_on: tuple[int, ...] = (), detail: str = ""
) -> dict[str, object]:
    return {
        "step": number,
        "primitive": primitive,
        "target": target,
        "depends_on": list(depends_on),
        "detail": detail,
    }


def _question(
    *,
    steps: list[dict[str, object]],
    band: str = "medium",
    task: str = "relative_position",
    symbolic: dict[str, object] | None = None,
    grounded: tuple[str, ...] = ("ถ้วย", "จาน"),
    question: str = "ถ้วยอยู่ซ้ายของจานหรือไม่",
    answer: str = "ใช่",
) -> VlmQuestion:
    if symbolic is None:
        symbolic = {"type": "boolean", "value": True}
    return question_from_payload(
        {
            "question_th": question,
            "answer_th": answer,
            "answer_symbolic": symbolic,
            "task_type": task,
            "difficulty_band": band,
            "reference_frame": "image",
            "visual_evidence": ["หลักฐานในภาพ"],
            "reasoning_th": "เห็นตำแหน่งของวัตถุในภาพชัดเจน",
            "operation_steps": steps,
            "grounded_labels": list(grounded),
            "uncertainty_flags": [],
        }
    )


def _locate_count_question() -> VlmQuestion:
    # QC candidates_3::img_e79fc2fb76c62591::1: seats visible in the car, declared medium.
    return _question(
        task="spatial_counting",
        symbolic={"type": "count", "value": 2},
        question="เบาะนั่งในรถมีกี่ตัวที่มองเห็นได้ในภาพนี้",
        answer="สองตัว",
        steps=[
            _step(1, "LOCATE", "ห้องโดยสารของรถโอเพนท็อป"),
            _step(2, "COUNT", "เบาะนั่งภายในห้องโดยสาร", depends_on=(1,)),
        ],
    )


def _locate_relate_question() -> VlmQuestion:
    # QC candidates_9::img_9e7285ed775940fc::1: tree behind the red car.
    return _question(
        symbolic={"type": "direction", "value": "left"},
        question="ต้นไม้ที่อยู่หลังรถสีแดงมีลำต้นอยู่ด้านใดของภาพ ซ้ายหรือขวา",
        answer="ด้านซ้าย",
        steps=[
            _step(1, "LOCATE", "รถสีแดง"),
            _step(2, "RELATE", "ต้นไม้หลังรถกับรถสีแดง", depends_on=(1,)),
        ],
    )


def _filter_count_question() -> VlmQuestion:
    # QC candidates_3::img_72b5609f686516b2::0: people in the front row of the car.
    return _question(
        task="spatial_counting",
        symbolic={"type": "count", "value": 2},
        question="มีกี่คนที่นั่งอยู่ในแถวหน้าของรถ",
        answer="2 คน",
        steps=[
            _step(1, "FILTER", "บุคคลทั้งหมดในภาพ", detail="คัดเฉพาะคนที่นั่งอยู่ในแถวหน้าของรถ"),
            _step(2, "COUNT", "บุคคลที่ผ่านการคัดกรองจากขั้นที่ 1", depends_on=(1,)),
        ],
    )


def _logical_composition_question() -> VlmQuestion:
    # QC candidates_6::img_f92a7db26fbfbdcb::1, selected as hard.
    return _question(
        task="logical_composition",
        symbolic={"type": "count", "value": 1},
        grounded=("รถโดยสาร", "รถคันหน้า"),
        question="นับจำนวนรถโดยสารที่จอดอยู่ทางด้านซ้ายของรถคันหน้าและอยู่ไกลกว่ารถคันหน้า",
        answer="หนึ่งคัน",
        steps=[
            _step(1, "LOCATE", "รถโดยสารคันหน้า"),
            _step(2, "FILTER", "รถโดยสารทั้งหมด", depends_on=(1,), detail="คัดเฉพาะรถที่อยู่ทางซ้ายของรถคันหน้า"),
            _step(3, "INTERSECT", "รถที่ผ่านการคัดกรอง", depends_on=(2,), detail="รวมเงื่อนไขอยู่ไกลกว่า"),
            _step(4, "COUNT", "รถที่ตรงทั้งสองเงื่อนไข", depends_on=(3,)),
        ],
    )


def test_catalog_covers_every_skill_id() -> None:
    specs = skill_specs()
    assert [spec.skill_id for spec in specs] == list(SkillId)
    assert set(SKILL_SPECS) == set(SkillId)
    assert len({spec.skill_id for spec in specs}) == len(specs)
    for spec in specs:
        assert spec.name_en.strip() and spec.name_th.strip()
        assert spec.description_en.strip() and spec.description_th.strip()
        assert spec.valid_answer_types
        assert spec.positive_examples
        assert spec.rejection_criteria
        assert spec.required_primitives <= MEANINGFUL_PRIMITIVES
        assert spec.required_any_primitives <= MEANINGFUL_PRIMITIVES
        assert spec.min_meaningful_operations >= 1
        codes = [criterion.code for criterion in spec.rejection_criteria]
        assert len(codes) == len(set(codes))
    assert COMMON_REJECTION_CRITERIA


def test_positive_examples_satisfy_their_own_skill() -> None:
    for spec in skill_specs():
        for example in spec.positive_examples:
            question = example_question(example)
            question.validate()
            support = check_skill_support(question, spec.skill_id)
            assert support.supported, f"{spec.skill_id.value}: {support.failed_codes} ({support.detail})"


def test_skill_specific_failure_codes_are_declared_criteria() -> None:
    spec = get_skill_spec(SkillId.CONDITIONAL_COUNTING)
    deterministic = {criterion.code for criterion in spec.rejection_criteria if criterion.deterministic}
    common = {criterion.code for criterion in COMMON_REJECTION_CRITERIA}
    support = check_skill_support(_locate_count_question(), spec.skill_id)
    assert not support.supported
    assert "count_without_spatial_filter" in deterministic
    assert set(support.failed_codes) <= deterministic | common
    assert json.loads(json.dumps(support.to_record())) == support.to_record()


def test_get_skill_spec_fails_loudly_on_unknown_skill() -> None:
    with pytest.raises(ValueError, match="conditional_counting"):
        get_skill_spec("not_a_skill")
    assert get_skill_spec("depth_ordering").skill_id is SkillId.DEPTH_ORDERING


def test_sampling_is_deterministic_per_seed_and_image() -> None:
    for image_id in ("img_0001", "img_0002", "img_0003"):
        first = sample_skill_requests(image_id=image_id, seed=17)
        second = sample_skill_requests(image_id=image_id, seed=17)
        assert first == second
        assert all(isinstance(spec, SkillSpec) for spec in first)
        assert DEFAULT_SKILL_SAMPLING.min_skills_per_image <= len(first)
        assert len(first) <= DEFAULT_SKILL_SAMPLING.max_skills_per_image
        assert len({spec.skill_id for spec in first}) == len(first)


def test_sampling_changes_with_seed_and_image() -> None:
    by_seed = {
        seed: tuple(spec.skill_id for spec in sample_skill_requests(image_id="img_0001", seed=seed))
        for seed in range(8)
    }
    assert len(set(by_seed.values())) > 1
    by_image = {
        image_id: tuple(spec.skill_id for spec in sample_skill_requests(image_id=image_id, seed=17))
        for image_id in (f"img_{index:04d}" for index in range(20))
    }
    assert len(set(by_image.values())) > 1


def test_sampling_respects_configurable_weights_and_count() -> None:
    forced = SkillSamplingConfig(
        weights=(
            (SkillId.CONDITIONAL_COUNTING, 1.0),
            (SkillId.DEPTH_ORDERING, 0.0),
            (SkillId.RELATIVE_POSITION, 0.0),
        ),
        min_skills_per_image=1,
        max_skills_per_image=1,
    )
    for image_id in (f"img_{index:04d}" for index in range(10)):
        assert [spec.skill_id for spec in sample_skill_requests(image_id=image_id, seed=3, config=forced)] == [
            SkillId.CONDITIONAL_COUNTING
        ]

    pair = SkillSamplingConfig(min_skills_per_image=2, max_skills_per_image=2)
    for image_id in (f"img_{index:04d}" for index in range(10)):
        sampled = sample_skill_requests(image_id=image_id, seed=5, config=pair)
        assert len({spec.skill_id for spec in sampled}) == 2


def test_sampling_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="negative"):
        SkillSamplingConfig(weights=((SkillId.CONDITIONAL_COUNTING, -1.0),))
    with pytest.raises(ValueError, match="repeat"):
        SkillSamplingConfig(weights=((SkillId.CONDITIONAL_COUNTING, 1.0), (SkillId.CONDITIONAL_COUNTING, 1.0)))
    with pytest.raises(ValueError, match="max_skills_per_image"):
        SkillSamplingConfig(min_skills_per_image=3, max_skills_per_image=2)
    with pytest.raises(ValueError, match="unknown skill sampling config key"):
        SkillSamplingConfig.from_mapping({"weight": {}})
    parsed = SkillSamplingConfig.from_mapping(
        {
            "weights": {"conditional_counting": 2.0, "depth_ordering": 1.0},
            "min_skills_per_image": 1,
            "max_skills_per_image": 2,
        }
    )
    assert parsed.available_skills() == (SkillId.CONDITIONAL_COUNTING, SkillId.DEPTH_ORDERING)
    assert parsed.weight_of(SkillId.DEPTH_ORDERING) == pytest.approx(1.0)
    assert parsed.weight_of(SkillId.RELATIVE_POSITION) == pytest.approx(0.0)


def test_conditional_counting_requires_a_spatial_constraint() -> None:
    counting = get_skill_spec(SkillId.CONDITIONAL_COUNTING)
    assert check_skill_support(_filter_count_question(), counting.skill_id).supported

    support = check_skill_support(_locate_count_question(), counting.skill_id)
    assert not support.supported
    assert "count_without_spatial_filter" in support.failed_codes
    assert "trivial_aggregation" in support.failed_codes

    wrong_answer = _question(
        task="spatial_counting",
        symbolic={"type": "boolean", "value": True},
        steps=[
            _step(1, "FILTER", "คนทั้งหมดในภาพ", detail="คัดเฉพาะคนนั่งแถวหน้า"),
            _step(2, "COUNT", "คนแถวหน้า", depends_on=(1,)),
        ],
    )
    assert "answer_type_not_supported" in check_skill_support(wrong_answer, counting.skill_id).failed_codes


def test_multi_hop_reference_requires_chained_hops() -> None:
    multi_hop = get_skill_spec(SkillId.MULTI_HOP_REFERENCE)
    positive = example_question(multi_hop.positive_examples[0])
    assert check_skill_support(positive, multi_hop.skill_id).supported

    support = check_skill_support(_locate_relate_question(), multi_hop.skill_id)
    assert not support.supported
    assert {"insufficient_reference_hops", "insufficient_dependency_depth"} <= set(support.failed_codes)

    # A logical FILTER→INTERSECT→COUNT chain is deep but resolves no reference, so it is
    # not multi-hop reference resolution.
    logical = check_skill_support(_logical_composition_question(), multi_hop.skill_id)
    assert not logical.supported
    assert "missing_required_any_primitives" in logical.failed_codes


def test_logical_composition_requires_two_non_redundant_constraints() -> None:
    logical = get_skill_spec(SkillId.LOGICAL_COMPOSITION)
    assert check_skill_support(_logical_composition_question(), logical.skill_id).supported

    single_filter = check_skill_support(_filter_count_question(), logical.skill_id)
    assert not single_filter.supported
    assert {"missing_required_any_primitives", "single_constraint_relabeled"} <= set(single_filter.failed_codes)

    repeated_filter = _question(
        symbolic={"type": "count", "value": 2},
        steps=[
            _step(1, "LOCATE", "รถทุกคัน"),
            _step(2, "FILTER", "รถคันที่จอดอยู่", depends_on=(1,), detail="คัดเฉพาะรถที่อยู่ทางซ้าย"),
            _step(3, "FILTER", "รถคันที่จอดอยู่", depends_on=(2,), detail="คัดเฉพาะรถที่อยู่ทางซ้าย"),
            _step(4, "INTERSECT", "รถที่ผ่านการคัดกรอง", depends_on=(2, 3)),
            _step(5, "COUNT", "รถที่ผ่านการคัดกรอง", depends_on=(4,)),
        ],
    )
    redundant = check_skill_support(repeated_filter, logical.skill_id)
    assert "redundant_constraints" in redundant.failed_codes


def test_spatial_comparison_requires_two_grounded_references() -> None:
    comparison = get_skill_spec(SkillId.SPATIAL_COMPARISON)
    positive = example_question(comparison.positive_examples[0])
    assert check_skill_support(positive, comparison.skill_id).supported

    one_reference = _question(
        task="comparison",
        symbolic={"type": "direction", "value": "above"},
        grounded=("กระถางต้นไม้",),
        steps=[_step(1, "COMPARE", "กระถางต้นไม้กับผิวน้ำ")],
    )
    assert "missing_grounded_references" in check_skill_support(one_reference, comparison.skill_id).failed_codes

    wrong_answer = _question(
        task="comparison",
        symbolic={"type": "count", "value": 2},
        steps=[_step(1, "COMPARE", "กระถางต้นไม้กับผิวน้ำ")],
    )
    assert "answer_type_not_supported" in check_skill_support(wrong_answer, comparison.skill_id).failed_codes


def test_depth_ordering_requires_an_ordered_answer() -> None:
    ordering = get_skill_spec(SkillId.DEPTH_ORDERING)
    positive = example_question(ordering.positive_examples[0])
    assert check_skill_support(positive, ordering.skill_id).supported

    one_item = _question(
        task="depth_order",
        symbolic={"type": "ordered", "value": ["รถสีแดง"]},
        grounded=("รถสีแดง", "รถสีเงิน"),
        steps=[
            _step(1, "LOCATE", "รถสีแดงและรถสีเงิน"),
            _step(2, "ORDER", "รถทั้งสองคัน", depends_on=(1,)),
        ],
    )
    assert "ordered_answer_too_short" in check_skill_support(one_item, ordering.skill_id).failed_codes


def test_perspective_transform_requires_a_grounded_transform() -> None:
    perspective = get_skill_spec(SkillId.PERSPECTIVE_TRANSFORM)
    positive = example_question(perspective.positive_examples[0])
    assert check_skill_support(positive, perspective.skill_id).supported

    plain_relation = check_skill_support(_locate_relate_question(), perspective.skill_id)
    assert not plain_relation.supported
    assert "missing_required_primitives" in plain_relation.failed_codes
    assert "transform_without_dependency" not in plain_relation.failed_codes

    naked = _question(
        task="perspective",
        symbolic={"type": "direction", "value": "right"},
        steps=[_step(1, "TRANSFORM", "มุมมองจากด้านหลังชั้นวาง")],
    )
    naked_support = check_skill_support(naked, perspective.skill_id)
    assert not naked_support.supported
    assert naked_support.failed_codes == ("transform_without_dependency",)


def test_relative_position_rejects_perspective_and_wrong_answers() -> None:
    relative = get_skill_spec(SkillId.RELATIVE_POSITION)
    assert check_skill_support(_locate_relate_question(), relative.skill_id).supported

    perspective_question = _question(
        task="perspective",
        symbolic={"type": "direction", "value": "right"},
        steps=[
            _step(1, "LOCATE", "ขวดจุกสีแดงและขวดคอยาว"),
            _step(2, "TRANSFORM", "มุมมองจากด้านหลังชั้นวาง", depends_on=(1,)),
            _step(3, "RELATE", "ขวดทั้งสองในมุมมองใหม่", depends_on=(2,)),
        ],
    )
    assert (
        "perspective_not_relative_position"
        in check_skill_support(perspective_question, relative.skill_id).failed_codes
    )

    count_answer = _question(
        symbolic={"type": "count", "value": 2},
        steps=[_step(1, "RELATE", "ถ้วยกับจาน")],
    )
    assert "answer_type_not_supported" in check_skill_support(count_answer, relative.skill_id).failed_codes


def test_validate_skill_coverage_matches_one_to_one() -> None:
    counting = example_question(get_skill_spec(SkillId.CONDITIONAL_COUNTING).positive_examples[0])
    ordering = example_question(get_skill_spec(SkillId.DEPTH_ORDERING).positive_examples[0])
    requests = [SkillId.CONDITIONAL_COUNTING, SkillId.DEPTH_ORDERING]

    complete: SkillCoverage = validate_skill_coverage([counting, ordering], requests)
    assert complete.complete
    assert complete.unmatched == ()
    assert complete.matched == (
        (SkillId.CONDITIONAL_COUNTING, 0),
        (SkillId.DEPTH_ORDERING, 1),
    )

    partial = validate_skill_coverage([counting], requests)
    assert not partial.complete
    assert partial.unmatched == (SkillId.DEPTH_ORDERING,)
    assert partial.candidates[0].supported_skills == (SkillId.CONDITIONAL_COUNTING,)
    assert partial.candidates[0].failed_codes == ()

    unrelated = validate_skill_coverage([_locate_count_question()], [SkillId.DEPTH_ORDERING])
    assert not unrelated.complete
    failed = unrelated.candidates[0].failed_codes
    assert failed and all(code.startswith("depth_ordering:") for code in failed)
    assert "depth_ordering:missing_required_primitives" in failed

    with pytest.raises(ValueError, match="at least one skill"):
        validate_skill_coverage([counting], [])
    with pytest.raises(ValueError, match="must not be requested twice"):
        validate_skill_coverage([counting, ordering], [SkillId.DEPTH_ORDERING, SkillId.DEPTH_ORDERING])


def test_skill_prompt_fragment_is_in_sync() -> None:
    fragment_path = _PROJECT_ROOT / "prompts" / "vlm_skill_specs.md"
    text = fragment_path.read_text(encoding="utf-8")
    assert SKILL_SPEC_VERSION in text
    for spec in skill_specs():
        assert spec.skill_id.value in text
        deterministic_codes = {criterion.code for criterion in spec.rejection_criteria if criterion.deterministic}
        for code in deterministic_codes:
            assert code in text, f"{spec.skill_id.value} criterion {code} is missing from the prompt fragment"
    assert "LOCATE" in text and "task rejection" in text.lower()


def test_skill_spec_construction_validates_catalog_fields() -> None:
    spec = get_skill_spec(SkillId.DEPTH_ORDERING)
    with pytest.raises(ValueError, match="Thai name"):
        replace(spec, name_th="Depth ordering")
    with pytest.raises(ValueError, match="positive example"):
        replace(spec, positive_examples=())
    with pytest.raises(ValueError, match="rejection criteria"):
        replace(spec, rejection_criteria=())
    with pytest.raises(ValueError, match="valid answer type"):
        replace(spec, valid_answer_types=frozenset())
    with pytest.raises(ValueError, match="non-meaningful primitive"):
        replace(spec, required_primitives=frozenset({SpatialPrimitive.LOCATE}))

    with pytest.raises(ValueError, match="operation step"):
        replace(spec.positive_examples[0], steps=())
    example = spec.positive_examples[0]
    with pytest.raises(ValueError, match="Thai question"):
        replace(example, question_th="  ")


def test_skill_spec_helpers_are_reusable() -> None:
    """The example builder numbers the chain from the example's step order."""
    example = SkillExample(
        question_th="ถ้วยอยู่ซ้ายของจานหรือไม่",
        answer_th="ใช่",
        answer_type=AnswerType.BOOLEAN,
        answer_value=True,
        task_type=TaskType.RELATIVE_POSITION,
        steps=(
            SkillExampleStep(primitive=SpatialPrimitive.LOCATE, target="ถ้วยและจาน"),
            SkillExampleStep(
                primitive=SpatialPrimitive.RELATE,
                target="ถ้วยกับจาน",
                depends_on=(1,),
                detail="ประเมินตำแหน่งซ้ายขวา",
            ),
        ),
        grounded_labels=("ถ้วย", "จาน"),
    )
    question = example_question(example)
    assert isinstance(question, VlmQuestion)
    assert [step.step for step in question.operation_steps] == [1, 2]
    assert [step.primitive for step in question.operation_steps] == [
        SpatialPrimitive.LOCATE,
        SpatialPrimitive.RELATE,
    ]
    assert question.operation_steps[1].depends_on == [1]
    assert check_skill_support(question, SkillId.RELATIVE_POSITION).supported
