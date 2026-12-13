"""Regression tests for the three-axis difficulty policy.

The regression cases come from the 14-image QC comparison export
(`${HOME}/Downloads/qc_comparison_ratings (1).csv`); the pair ids in the
comments name the export row a case is copied from. They pin the two behaviours the
policy exists for: a LOCATE→COUNT or LOCATE→RELATE two-step question is easy because
identification is not a reasoning hop, while a FILTER→INTERSECT→COUNT chain is genuinely
hard and a repeated condition does not inflate it.
"""

from __future__ import annotations

import json

import pytest

from thai_spatial.vlm.contracts import question_from_payload
from thai_spatial.vlm.difficulty_policy import (
    BLOCKING_CODES,
    DifficultyPolicy,
    EmpiricalObservation,
    PerceptualSignals,
    ViolationCode,
    analyze_operations,
    assess_difficulty,
    difficulty_rejections,
    score_empirical_difficulty,
)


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
    band: str = "easy",
    task: str | None = None,
    symbolic: dict[str, object] | None = None,
    grounded: tuple[str, ...] = ("ถ้วย", "จาน"),
    flags: tuple[str, ...] = (),
    question: str = "ถ้วยอยู่ซ้ายของจานหรือไม่",
    answer: str = "ใช่",
    spatial_operations: tuple[str, ...] | None = None,
) -> object:
    if symbolic is None:
        symbolic = {"type": "boolean", "value": True}
    if task is None:
        task = "relative_position"
    payload: dict[str, object] = {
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
        "uncertainty_flags": list(flags),
    }
    if spatial_operations is not None:
        payload["spatial_operations"] = list(spatial_operations)
    return question_from_payload(payload)


def _locate_relate_medium() -> object:
    # QC candidates_9::img_9e7285ed775940fc::1, declared medium.
    return _question(
        band="medium",
        task="relative_position",
        symbolic={"type": "direction", "value": "left"},
        question="ต้นไม้ที่อยู่หลังรถสีแดงมีลำต้นอยู่ด้านใดของภาพ ซ้ายหรือขวา",
        answer="ด้านซ้าย",
        steps=[
            _step(1, "LOCATE", "รถสีแดง"),
            _step(2, "RELATE", "ต้นไม้หลังรถกับรถสีแดง", depends_on=(1,), detail="ประเมินตำแหน่งซ้ายขวา"),
        ],
    )


def _locate_count_medium() -> object:
    # QC candidates_3::img_e79fc2fb76c62591::1, declared medium: two seats visible.
    return _question(
        band="medium",
        task="spatial_counting",
        symbolic={"type": "count", "value": 2},
        question="เบาะนั่งในรถมีกี่ตัวที่มองเห็นได้ในภาพนี้",
        answer="สองตัว",
        steps=[
            _step(1, "LOCATE", "ห้องโดยสารของรถโอเพนท็อป"),
            _step(2, "COUNT", "เบาะนั่งภายในห้องโดยสาร", depends_on=(1,), detail="นับเบาะที่นั่ง"),
        ],
    )


def _filter_intersect_count_hard(*, band: str = "hard") -> object:
    # QC candidates_6::img_f92a7db26fbfbdcb::1, selected as hard.
    return _question(
        band=band,
        task="logical_composition",
        symbolic={"type": "count", "value": 1},
        grounded=("รถโดยสาร", "รถคันหน้า"),
        question="นับจำนวนรถโดยสารที่จอดอยู่ทางด้านซ้ายของรถคันหน้าและอยู่ไกลกว่ารถคันหน้า",
        answer="หนึ่งคัน",
        steps=[
            _step(1, "LOCATE", "รถโดยสารคันหน้า"),
            _step(2, "FILTER", "รถโดยสารทั้งหมด", depends_on=(1,), detail="คัดเฉพาะรถที่อยู่ทางซ้ายของรถคันหน้า"),
            _step(
                3,
                "INTERSECT",
                "รถที่ผ่านการคัดกรอง",
                depends_on=(2,),
                detail="รวมเงื่อนไขอยู่ไกลกว่ารถคันหน้าด้วยขนาดที่ปรากฏ",
            ),
            _step(4, "COUNT", "รถที่ตรงทั้งสองเงื่อนไข", depends_on=(3,), detail="นับจำนวนรถที่เหลือ"),
        ],
    )


def _depth_ordering_hard() -> object:
    # QC candidates_9::img_72b5609f686516b2::1, selected as hard.
    return _question(
        band="hard",
        task="depth_order",
        symbolic={"type": "ordered", "value": ["พวงมาลัย", "แผงหน้าปัด", "กระจกมองหลัง"]},
        grounded=("พวงมาลัย", "แผงหน้าปัด", "กระจกมองหลัง"),
        question="เรียงลำดับวัตถุจากใกล้กล้องที่สุดไปไกลกล้องที่สุด พวงมาลัย กระจกมองหลัง และแผงหน้าปัด",
        answer="พวงมาลัย แผงหน้าปัด กระจกมองหลัง",
        steps=[
            _step(1, "LOCATE", "พวงมาลัย แผงหน้าปัด กระจกมองหลัง"),
            _step(2, "COMPARE", "ระยะใกล้–ไกลของวัตถุทั้งสาม", depends_on=(1,)),
            _step(3, "ORDER", "วัตถุทั้งสามตามระยะใกล้ไปไกล", depends_on=(2,)),
        ],
    )


def _two_wheel_hard_chain() -> object:
    # QC candidates_9::img_e79fc2fb76c62591::1, selected but declared hard: two meaningful ops.
    return _question(
        band="hard",
        task="depth_order",
        symbolic={"type": "ordered", "value": ["ล้อหน้าซ้าย", "ล้อหลังซ้าย"]},
        grounded=("ล้อหน้าซ้าย", "ล้อหลังซ้าย"),
        question="ล้อหน้าซ้ายของรถกับล้อหลังซ้าย ล้อใดอยู่ใกล้ผู้ชมมากกว่า",
        answer="ล้อหน้าซ้ายใกล้กว่า",
        steps=[
            _step(1, "LOCATE", "ล้อหน้าซ้าย"),
            _step(2, "LOCATE", "ล้อหลังซ้าย"),
            _step(3, "COMPARE", "ล้อหน้าซ้ายกับล้อหลังซ้าย", depends_on=(1, 2)),
            _step(4, "RELATE", "ล้อหลังซ้ายเทียบกับล้อหน้าซ้าย", depends_on=(3,)),
        ],
    )


def _hard_counting_medium() -> object:
    # A medium conditional count: FILTER then COUNT, used as the empirical-axis fixture.
    return _question(
        band="medium",
        task="spatial_counting",
        symbolic={"type": "count", "value": 2},
        question="มีกี่คนที่นั่งอยู่ในแถวหน้าของรถ",
        answer="2 คน",
        steps=[
            _step(1, "FILTER", "บุคคลทั้งหมดในภาพ", detail="คัดเฉพาะคนที่นั่งอยู่ในแถวหน้าของรถ"),
            _step(2, "COUNT", "บุคคลที่ผ่านการคัดกรองจากขั้นที่ 1", depends_on=(1,)),
        ],
    )


def test_qc_locate_relate_declared_medium_is_inflated() -> None:
    question = _locate_relate_medium()
    assessment = assess_difficulty(question)
    assert assessment.supported_band.value == "easy"
    assert assessment.operations.meaningful_operations == 1
    assert assessment.operations.recognition_steps == (1,)
    assert ViolationCode.BAND_INFLATED in {violation.code for violation in assessment.violations}
    assert not assessment.accepted
    assert difficulty_rejections(question) == ["band_inflated"]


def test_qc_locate_count_never_counts_as_medium() -> None:
    question = _locate_count_medium()
    analysis = analyze_operations(question)
    assert analysis.meaningful_operations == 0
    assert analysis.trivial_steps == (2,)
    assessment = assess_difficulty(question)
    assert assessment.supported_band.value == "easy"
    assert not assessment.accepted
    codes = set(assessment.codes)
    assert {"band_inflated", "trivial_aggregation", "recognition_only_chain"} <= codes
    trivial = next(v for v in assessment.violations if v.code is ViolationCode.TRIVIAL_AGGREGATION)
    assert trivial.step == 2


def test_qc_filter_intersect_count_is_genuinely_hard() -> None:
    question = _filter_intersect_count_hard()
    assessment = assess_difficulty(question)
    analysis = assessment.operations
    assert assessment.supported_band.value == "hard"
    assert assessment.accepted
    assert not assessment.codes
    assert [primitive.value for primitive in analysis.meaningful_primitives] == ["FILTER", "INTERSECT", "COUNT"]
    assert analysis.constraint_operations == 2
    assert analysis.meaningful_depth == 3
    assert difficulty_rejections(question) == []


def test_qc_depth_ordering_chain_earns_hard_through_two_constraints() -> None:
    question = _depth_ordering_hard()
    assessment = assess_difficulty(question)
    assert assessment.supported_band.value == "hard"
    assert assessment.accepted
    # COMPARE and ORDER are two distinct constraint operations; the ordering is linked to
    # the comparison rather than a flat list of operations.
    assert [primitive.value for primitive in assessment.operations.meaningful_primitives] == [
        "COMPARE",
        "ORDER",
    ]
    assert assessment.operations.constraint_operations == 2
    assert assessment.operations.meaningful_depth == 2


def test_qc_two_wheel_chain_is_medium_not_hard() -> None:
    question = _two_wheel_hard_chain()
    assessment = assess_difficulty(question)
    assert assessment.supported_band.value == "medium"
    assert not assessment.accepted
    assert assessment.codes == ("band_inflated",)
    assert assessment.operations.meaningful_operations == 2
    assert assessment.operations.recognition_steps == (1, 2)


def test_repeated_filter_condition_does_not_inflate_hard() -> None:
    question = _question(
        band="hard",
        task="spatial_counting",
        symbolic={"type": "count", "value": 2},
        steps=[
            _step(1, "LOCATE", "รถทุกคัน"),
            _step(2, "FILTER", "รถคันที่จอดอยู่", depends_on=(1,), detail="คัดเฉพาะรถที่อยู่ทางซ้าย"),
            _step(3, "FILTER", "รถคันที่จอดอยู่", depends_on=(2,), detail="คัดเฉพาะรถที่อยู่ทางซ้าย"),
            _step(4, "COUNT", "รถที่ผ่านการคัดกรอง", depends_on=(3,)),
        ],
    )
    analysis = analyze_operations(question)
    assert analysis.redundant_steps == (3,)
    assert analysis.constraint_operations == 1
    assessment = assess_difficulty(question)
    assert assessment.supported_band.value == "medium"
    assert {"redundant_constraint", "band_inflated"} <= set(assessment.codes)
    assert not assessment.accepted


def test_broader_constraint_implied_by_stricter_one_is_redundant() -> None:
    question = _question(
        band="hard",
        task="spatial_counting",
        symbolic={"type": "count", "value": 2},
        steps=[
            _step(1, "LOCATE", "รถทุกคัน"),
            _step(
                2,
                "FILTER",
                "รถทุกคัน",
                depends_on=(1,),
                detail="คัดเฉพาะรถที่อยู่ซ้ายของรถคันหน้าและอยู่ไกลกว่า",
            ),
            _step(3, "FILTER", "รถทุกคัน", depends_on=(2,), detail="คัดเฉพาะรถที่อยู่ซ้ายของรถคันหน้า"),
            _step(4, "COUNT", "รถที่ผ่านการคัดกรอง", depends_on=(3,)),
        ],
    )
    analysis = analyze_operations(question)
    assert analysis.implied_steps == (3,)
    assessment = assess_difficulty(question)
    assert assessment.supported_band.value == "medium"
    assert {"constraint_implied_by_other", "band_inflated"} <= set(assessment.codes)


def test_unused_branch_does_not_count_towards_hard() -> None:
    question = _question(
        band="hard",
        steps=[
            _step(1, "LOCATE", "รถทุกคัน"),
            _step(2, "FILTER", "รถทุกคัน", depends_on=(1,), detail="คัดเฉพาะรถสีแดง"),
            _step(3, "COUNT", "รถสีแดง", depends_on=(2,)),
            _step(4, "RELATE", "รถกับต้นไม้", depends_on=(1,), detail="ประเมินหน้าหลัง"),
        ],
    )
    analysis = analyze_operations(question)
    assert analysis.unused_steps == (2, 3)
    assert analysis.meaningful_operations == 1
    assessment = assess_difficulty(question)
    assert assessment.supported_band.value == "easy"
    assert {"unused_operation", "band_inflated"} <= set(assessment.codes)


def test_locate_only_chain_is_never_reasoning() -> None:
    question = _question(
        band="medium",
        steps=[
            _step(1, "LOCATE", "ถ้วย"),
            _step(2, "LOCATE", "จาน"),
        ],
    )
    assessment = assess_difficulty(question)
    assert assessment.operations.meaningful_operations == 0
    assert assessment.supported_band.value == "easy"
    assert "recognition_only_chain" in assessment.codes
    assert difficulty_rejections(question) == ["band_inflated"]


def test_perspective_transform_requires_a_dependency_for_hard() -> None:
    naked = _question(
        band="hard",
        task="perspective",
        symbolic={"type": "direction", "value": "right"},
        steps=[_step(1, "TRANSFORM", "มุมมองจากด้านหลังชั้นวาง")],
    )
    assessment = assess_difficulty(naked)
    assert assessment.operations.transform_with_dependencies is False
    assert assessment.supported_band.value == "easy"
    assert {"transform_without_dependency", "band_inflated"} <= set(assessment.codes)

    grounded = _question(
        band="hard",
        task="perspective",
        symbolic={"type": "direction", "value": "right"},
        steps=[
            _step(1, "LOCATE", "ขวดจุกสีแดงและขวดคอยาว"),
            _step(2, "TRANSFORM", "มุมมองจากด้านหลังชั้นวาง", depends_on=(1,)),
            _step(3, "RELATE", "ขวดทั้งสองในมุมมองใหม่", depends_on=(2,)),
        ],
    )
    grounded_assessment = assess_difficulty(grounded)
    assert grounded_assessment.operations.transform_with_dependencies is True
    assert grounded_assessment.supported_band.value == "hard"
    assert grounded_assessment.accepted


def test_perceptual_difficulty_is_reported_but_cannot_raise_the_band() -> None:
    question = _question(
        band="hard",
        symbolic={"type": "direction", "value": "left"},
        question="ถ้วยอยู่ซ้ายหรือขวาของจาน",
        steps=[_step(1, "RELATE", "ถ้วยกับจาน", detail="ประเมินตำแหน่งซ้ายขวา")],
    )
    hard_visuals = PerceptualSignals(
        detection_confidence_mean=0.2,
        min_object_area=0.005,
        occlusion=True,
        depth_layers=4,
        distinct_objects=8,
        uncertainty_flags=3,
    )
    assessment = assess_difficulty(question, perceptual=hard_visuals)
    assert assessment.structural.band.value == "easy"
    assert assessment.perceptual.band.value == "hard"
    assert not assessment.accepted
    assert {"band_inflated", "perceptual_only_inflation"} <= set(assessment.codes)

    clear_visuals = PerceptualSignals(
        detection_confidence_mean=1.0,
        min_object_area=0.2,
        occlusion=False,
        depth_layers=1,
        distinct_objects=2,
        uncertainty_flags=0,
    )
    clear = assess_difficulty(question, perceptual=clear_visuals)
    assert clear.perceptual.band.value == "easy"
    assert clear.perceptual.score == pytest.approx(0.0)


def test_empirical_axis_tracks_observed_policy_success() -> None:
    question = _hard_counting_medium()
    prior = assess_difficulty(question)
    assert prior.supported_band.value == "medium"
    assert prior.empirical_policy.band.value == "medium"
    assert prior.empirical_policy.feature("attempts") == 0.0

    never_solved = assess_difficulty(question, empirical=EmpiricalObservation(attempts=20, successes=0))
    assert never_solved.empirical_policy.band.value == "hard"
    always_solved = assess_difficulty(question, empirical=EmpiricalObservation(attempts=20, successes=20))
    assert always_solved.empirical_policy.band.value == "easy"
    assert never_solved.empirical_policy.score > prior.empirical_policy.score > always_solved.empirical_policy.score
    # The observation calibrates its own axis only: the structural label is unchanged.
    assert never_solved.supported_band.value == "medium"
    assert always_solved.supported_band.value == "medium"
    assert always_solved.accepted


def test_score_empirical_difficulty_is_monotone_in_success() -> None:
    from thai_spatial.schemas import DifficultyBand

    low = score_empirical_difficulty(DifficultyBand.MEDIUM, observation=EmpiricalObservation(attempts=10, successes=1))
    high = score_empirical_difficulty(
        DifficultyBand.MEDIUM, observation=EmpiricalObservation(attempts=10, successes=9)
    )
    assert low.score > high.score
    assert low.band.value == "hard"
    assert high.band.value in {"easy", "medium"}


def test_policy_thresholds_are_configurable() -> None:
    question = _filter_intersect_count_hard()
    strict = DifficultyPolicy(
        version="difficulty-policy/test",
        hard_min_meaningful_operations=4,
        hard_min_constraint_operations=3,
    )
    assessment = assess_difficulty(question, policy=strict)
    assert assessment.policy_version == "difficulty-policy/test"
    assert assessment.supported_band.value == "medium"
    assert not assessment.accepted
    assert assessment.codes == ("band_inflated",)


def test_policy_rejects_invalid_thresholds_and_unknown_keys() -> None:
    with pytest.raises(ValueError, match="hard_min_constraint_operations"):
        DifficultyPolicy(hard_min_constraint_operations=1)
    with pytest.raises(ValueError, match="perceptual band cut-offs"):
        DifficultyPolicy(perceptual_easy_max=0.8, perceptual_medium_max=0.5)
    with pytest.raises(ValueError, match="unknown difficulty policy key"):
        DifficultyPolicy.from_mapping({"band_easy_max": 0.3})
    configured = DifficultyPolicy.from_mapping({"perceptual_easy_max": 0.4})
    assert configured.perceptual_easy_max == pytest.approx(0.4)
    with pytest.raises(ValueError, match="depth_layers"):
        PerceptualSignals(depth_layers=0)
    with pytest.raises(ValueError, match="within"):
        EmpiricalObservation(attempts=2, successes=3)


def test_declared_easy_for_a_genuine_hard_chain_is_understated() -> None:
    question = _filter_intersect_count_hard(band="easy")
    assessment = assess_difficulty(question)
    assert assessment.supported_band.value == "hard"
    assert assessment.codes == ("band_understated",)
    assert not assessment.accepted
    assert ViolationCode.BAND_UNDERSTATED in BLOCKING_CODES


def test_missing_operation_steps_is_blocking() -> None:
    question = _question(steps=[], spatial_operations=("RELATE",))
    assessment = assess_difficulty(question)
    assert assessment.supported_band.value == "easy"
    assert not assessment.accepted
    assert assessment.blocking_codes == ("missing_operation_steps",)
    assert difficulty_rejections(question) == ["missing_operation_steps"]


def test_assessment_record_is_json_serializable() -> None:
    assessment = assess_difficulty(_filter_intersect_count_hard())
    record = assessment.to_record()
    assert json.loads(json.dumps(record)) == record
    assert record["policy_version"] == "difficulty-policy/1.0"
    assert record["declared_band"] == "hard"
    assert record["supported_band"] == "hard"
    assert record["accepted"] is True
    axes = record["axes"]
    assert set(axes) == {"structural", "perceptual", "empirical_policy"}
    assert axes["structural"]["band"] == "hard"
    assert axes["structural"]["features"]["meaningful_operations"] > 0.0
    assert record["operations"]["meaningful_operations"] == 3
    assert record["violations"] == []
