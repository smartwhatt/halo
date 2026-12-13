"""Hard-vs-soft validation policy: real QC actions, reclassification and metrics.

The regression cases are copied verbatim from the 224-row QC comparison export
(`${HOME}/Downloads/qc_comparison_ratings (3).csv`); each fixture's comment
names the export pair id it comes from. They pin the behaviour change the policy exists
for: a band-inflated question is re-labelled and kept, while a wrong answer, ambiguity,
a leaked answer and a disagreement stay hard rejections, and Thai wording is only scored.
Every assertion reads the decision, so flipping one code's action fails a test.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from thai_spatial.schemas import AnswerType, DifficultyBand, SymbolicAnswer
from thai_spatial.vlm.affordance import AffordanceRejectionCode
from thai_spatial.vlm.answer_contract import ANSWER_CONTRACT_CODES
from thai_spatial.vlm.contracts import (
    Agreement,
    SolverAnswer,
    VlmQuestion,
    question_from_payload,
)
from thai_spatial.vlm.difficulty_policy import ViolationCode, assess_difficulty, difficulty_rejections
from thai_spatial.vlm.funnel import IMAGE_REJECTION_CODES
from thai_spatial.vlm.reference_grounding import GROUNDING_FINDING_CODES
from thai_spatial.vlm.repair import NON_RECOVERABLE_CODES, RECOVERABLE_CODES, REPAIR_REJECTION_CODES
from thai_spatial.vlm.skills import COMMON_REJECTION_CRITERIA, SKILL_SPECS
from thai_spatial.vlm.solver import compare_answers
from thai_spatial.vlm.validation_policy import (
    VALIDATION_POLICY_VERSION,
    Severity,
    ValidationAction,
    action_table,
    aggregate_candidates,
    classify_code,
    decide,
    validation_metrics,
)
from thai_spatial.vlm.verification_policy import (
    CRITIC_AMBIGUITY,
    CRITIC_MISSING,
    CRITIC_REJECTED,
    SECONDARY_SOLVER_AMBIGUITY,
    SECONDARY_SOLVER_DISAGREEMENT,
    SECONDARY_SOLVER_FAILED,
    SECONDARY_SOLVER_LOW_CONFIDENCE,
    SECONDARY_SOLVER_UNVERIFIED,
    SOLVER_AMBIGUITY,
    SOLVER_DISAGREEMENT,
    SOLVER_FAILED,
    SOLVER_LOW_CONFIDENCE,
    SOLVER_UNVERIFIED,
)

#: Real QC row `affordance_6::img_e79fc2fb76c62591::1`: a medium band whose two-step
#: LOCATE -> COMPARE chain supports only easy. No solver answer exists for it, so nothing
#: but the band label is wrong; the artifact records the matching `difficulty:band_inflated`
#: rejection and `difficulty_axes.supported_band == "easy"`.
BAND_INFLATED_ROW: dict[str, Any] = {
    "pair_id": "affordance_6::img_e79fc2fb76c62591::1",
    "image_id": "img_e79fc2fb76c62591",
    "question_th": "ล้อหน้าของรถคันนี้ปรากฏในภาพใหญ่กว่าล้อหลังหรือไม่",
    "answer_th": "ใช่",
    "answer_symbolic": {"type": "boolean", "value": True, "schema_version": "qa/1.0", "label_th": None},
    "task_type": "comparison",
    "difficulty_band": "medium",
    "generator_reasoning": "ล้อหน้าอยู่ใกล้ผู้ชมจึงปรากฏใหญ่กว่าล้อหลังที่อยู่ไกลกว่าในภาพ",
    "operation_steps": [
        {
            "step": 1,
            "primitive": "LOCATE",
            "target": "ล้อหน้าและล้อหลังของรถ",
            "depends_on": [],
            "detail": "ระบุตำแหน่งล้อทั้งสองในภาพ",
        },
        {
            "step": 2,
            "primitive": "COMPARE",
            "target": "ขนาดปรากฏของล้อหน้ากับล้อหลัง",
            "depends_on": [1],
            "detail": "เปรียบเทียบขนาดปรากฏในภาพ",
        },
    ],
    "rejection_codes": ["difficulty:band_inflated"],
    "difficulty_axes": {"declared_band": "medium", "supported_band": "easy"},
}

#: Real QC row `contract_6::img_7e22f1834aa06567::3`: a hard perspective question with a
#: repeated camera-perspective framing, the surface defect the Thai-wording codes name.
THAI_WORDING_ROW: dict[str, Any] = {
    "pair_id": "contract_6::img_7e22f1834aa06567::3",
    "image_id": "img_7e22f1834aa06567",
    "question_th": "เมื่อมองจากมุมมองของผู้หญิงที่หันหน้าเข้าหากำแพง กล่องโฟมสีขาวจะอยู่ด้านหลังเธอหรือไม่",
    "answer_th": "ใช่",
    "answer_symbolic": {"type": "boolean", "value": True, "schema_version": "qa/1.0", "label_th": None},
    "task_type": "perspective",
    "difficulty_band": "hard",
    "generator_reasoning": "ผู้หญิงหันหน้าเข้าหากำแพง กล่องโฟมอยู่ฝั่งตรงข้ามกำแพง เมื่อเปลี่ยนเป็นมุมมองของเธอ กล่องโฟมจึงอยู่ด้านหลัง",
    "operation_steps": [
        {
            "step": 1,
            "primitive": "LOCATE",
            "target": "ผู้หญิงและกล่องโฟมสีขาว",
            "depends_on": [],
            "detail": "ระบุตำแหน่งผู้หญิงและกล่องโฟมในภาพ",
        },
        {
            "step": 2,
            "primitive": "TRANSFORM",
            "target": "มุมมองของผู้หญิงที่หันเข้าหากำแพง",
            "depends_on": [1],
            "detail": "เปลี่ยนเฟรมอ้างอิงเป็นมุมมองของผู้หญิง",
        },
        {
            "step": 3,
            "primitive": "RELATE",
            "target": "กล่องโฟมกับผู้หญิงในมุมมองใหม่",
            "depends_on": [2],
            "detail": "ประเมินว่ากล่องโฟมอยู่ด้านหลังผู้หญิงหรือไม่",
        },
    ],
}

#: Real QC row `baseline_glm_6::img_354da2e7c7f68f89::2`: the generator answers left, the
#: blind solver answers right (confidence 0.8).
SOLVER_DISAGREEMENT_ROW: dict[str, Any] = {
    "pair_id": "baseline_glm_6::img_354da2e7c7f68f89::2",
    "image_id": "img_354da2e7c7f68f89",
    "question_th": "ขวดที่มีลายซ้อนเป็นร่องวงกลมอยู่ทางขวาหรือซ้ายของขวดแคปซูลทรงสูงที่มีน้ำมันเต็มคอ",
    "answer_th": "ทางซ้าย",
    "answer_symbolic": {"type": "direction", "value": "left", "schema_version": "qa/1.0", "label_th": None},
    "task_type": "relative_position",
    "difficulty_band": "easy",
    "generator_reasoning": "ขวดลายร่องวงกลมอยู่ก่อนขวดแคปซูลทรงสูงเมื่อเรียงจากซ้ายไปขวา จึงอยู่ทางซ้าย",
    "operation_steps": [
        {
            "step": 1,
            "primitive": "RELATE",
            "target": "ขวดลายร่องวงกลมกับขวดแคปซูลทรงสูง",
            "depends_on": [],
            "detail": "ประเมินตำแหน่งซ้าย-ขวาระหว่างขวดทั้งสอง",
        },
    ],
    "solver_answer": {
        "answer_th": "อยู่ทางขวา",
        "answer_symbolic": {"type": "direction", "value": "right", "schema_version": "qa/1.0", "label_th": None},
        "confidence": 0.8,
        "reasoning_th": "ขวดทรงสูงแคปซูลที่น้ำมันเต็มคอคือขวดฝาสวิงทางซ้าย ส่วนขวดที่มีร่องวงกลมซ้อนกันอยู่ทางขวาของภาพ",
        "ambiguity_flags": ["tall_bottle_identification"],
    },
}

#: Real QC row `baseline_glm_6::img_0f02e5cb5d807340::0`: the blind solver answers exactly
#: what the generator claims, so they agree, yet the solver flags
#: `reference_frame_car_vs_viewer`; ambiguity is a hard defect although the answers agree.
AMBIGUOUS_AGREEING_ROW: dict[str, Any] = {
    "pair_id": "baseline_glm_6::img_0f02e5cb5d807340::0",
    "image_id": "img_0f02e5cb5d807340",
    "question_th": "กระจกหน้าวิ่งของรถสีน้ำเงินคันนี้ อยู่ด้านซ้ายหรือด้านขวาของตราสัญลักษณ์วงกลมกลางกระจังหน้า",
    "answer_th": "อยู่ด้านซ้าย",
    "answer_symbolic": {"type": "direction", "value": "left", "schema_version": "qa/1.0", "label_th": None},
    "task_type": "relative_position",
    "difficulty_band": "easy",
    "generator_reasoning": "ในภาพ กระจกหน้าวิ่งอยู่ฝั่งซ้าย ส่วนตราวงกลมอยู่กลางกระจังหน้าทางขวาของกระจก จึงอยู่ด้านซ้ายของตรา",
    "operation_steps": [
        {
            "step": 1,
            "primitive": "RELATE",
            "target": "กระจกหน้าวิ่งกับตราสัญลักษณ์วงกลม",
            "depends_on": [],
            "detail": "ประเมินตำแหน่งซ้าย-ขวาของกระจกหน้าวิ่งเทียบกับตราวงกลม",
        },
    ],
    "solver_answer": {
        "answer_th": "กระจกหน้าวิ่งอยู่ด้านซ้ายของตราสัญลักษณ์วงกลมกลางกระจังหน้า",
        "answer_symbolic": {"type": "direction", "value": "left", "schema_version": "qa/1.0", "label_th": None},
        "confidence": 0.75,
        "reasoning_th": "รถหันหน้าไปทางขวาของภาพ ทำให้กระจกหน้าวิ่งปรากฏอยู่ฝั่งซ้ายของตราดาววงกลมกลางกระจังหน้าตามสายตาผู้ชม",
        "ambiguity_flags": ["reference_frame_car_vs_viewer"],
    },
}

#: Real QC row `baseline_glm_6::img_354da2e7c7f68f89::4`: the label answer `เม็ดฝ้าย` is
#: literally spelled out in the question that asks for it.
ANSWER_LEAKAGE_ROW: dict[str, Any] = {
    "pair_id": "baseline_glm_6::img_354da2e7c7f68f89::4",
    "image_id": "img_354da2e7c7f68f89",
    "question_th": "เม็ดฝ้ายกับขวดทรงกลมทรงสั้น อย่างใดอยู่ใกล้ขอบล่างของภาพมากกว่ากัน",
    "answer_th": "เม็ดฝ้าย",
    "answer_symbolic": {"type": "label", "value": "เม็ดฝ้าย", "schema_version": "qa/1.0", "label_th": "เม็ดฝ้าย"},
    "task_type": "comparison",
    "difficulty_band": "medium",
    "generator_reasoning": (
        "เม็ดฝ้ายวางอยู่หน้าสุดชิดขอบล่างของภาพ ส่วนขวดทรงกลมทรงสั้นอยู่สูงกว่าและถอยหลังกว่า จึงเป็นเม็ดฝ้ายที่ใกล้ขอบล่างมากกว่า"
    ),
    "operation_steps": [
        {
            "step": 1,
            "primitive": "LOCATE",
            "target": "เม็ดฝ้ายและขวดทรงกลมทรงสั้น",
            "depends_on": [],
            "detail": "ระบุตำแหน่งแนวตั้งของทั้งสองวัตถุ",
        },
        {
            "step": 2,
            "primitive": "COMPARE",
            "target": "ตำแหน่งแนวตั้งของทั้งสองวัตถุ",
            "depends_on": [1],
            "detail": "เปรียบเทียบว่าวัตถุใดอยู่ใกล้ขอบล่างของภาพมากกว่า",
        },
    ],
}

_COMPACT_RE = re.compile(r"[\s,.;:!?\"'()\[\]{}]+")


def _compact(text: str) -> str:
    """Comparison key for the leakage check: no spacing, punctuation or case."""
    return _COMPACT_RE.sub("", text.strip().lower())


def _question(row: dict[str, Any]) -> VlmQuestion:
    """Parse one real QC row into the contract the pipeline's stages consume."""
    steps = row["operation_steps"]
    payload = {
        "question_th": row["question_th"],
        "answer_th": row["answer_th"],
        "answer_symbolic": row["answer_symbolic"],
        "task_type": row["task_type"],
        "difficulty_band": row["difficulty_band"],
        "reference_frame": "image",
        "visual_evidence": [step["target"] for step in steps],
        "spatial_operations": [step["primitive"] for step in steps],
        "reasoning_th": row["generator_reasoning"],
        "operation_steps": steps,
    }
    return question_from_payload(payload)


def _solver(row: dict[str, Any]) -> SolverAnswer:
    """Parse one real QC row's blind-solver JSON into the solver contract."""
    payload = row["solver_answer"]
    return SolverAnswer(
        answer_th=payload["answer_th"],
        answer_symbolic=SymbolicAnswer.from_dict(payload["answer_symbolic"]),
        confidence=payload["confidence"],
        reasoning_th=payload["reasoning_th"],
        ambiguity_flags=list(payload.get("ambiguity_flags") or []),
    )


def test_band_inflated_medium_to_easy_is_relabelled_and_kept() -> None:
    """The real band-inflated row is kept: only its difficulty label is corrected."""
    question = _question(BAND_INFLATED_ROW)
    codes = [f"difficulty:{code}" for code in difficulty_rejections(question)]
    assert codes == ["difficulty:band_inflated"]
    assessment = assess_difficulty(question)
    assert assessment.supported_band is DifficultyBand.EASY
    assert assessment.blocking_codes == (ViolationCode.BAND_INFLATED.value,)

    decision = decide(codes, question)

    assert decision.action is ValidationAction.RECLASSIFY
    assert decision.severity is Severity.WARNING
    assert decision.rejected is False
    assert decision.kept is True
    assert decision.adjusted_difficulty is DifficultyBand.EASY
    assert decision.reclassified is True
    assert decision.reclassification is not None
    assert decision.reclassification.declared_band is DifficultyBand.MEDIUM
    assert decision.reclassification.supported_band is DifficultyBand.EASY
    assert decision.hard_codes == ()
    assert decision.soft_codes == ()
    assert decision.score == 1.0
    assert decision.repair_eligible is False
    assert "reclassified to easy" in decision.reasons[0]


def test_band_inflated_artifact_details_supply_the_supported_band() -> None:
    """A recorded artifact's difficulty_axes is enough to reclassify without the question."""
    decision = decide(
        BAND_INFLATED_ROW["rejection_codes"],
        details={"difficulty_axes": BAND_INFLATED_ROW["difficulty_axes"]},
    )

    assert decision.action is ValidationAction.RECLASSIFY
    assert decision.adjusted_difficulty is DifficultyBand.EASY
    assert decision.reclassification is not None
    assert decision.reclassification.declared_band is DifficultyBand.MEDIUM
    assert decision.rejected is False


def test_band_inflated_without_band_evidence_is_deferred_not_rejected() -> None:
    """A band code alone carries no supported band, so the candidate waits, never drops."""
    decision = decide(["difficulty:band_inflated"])

    assert decision.action is ValidationAction.INFORMATION
    assert decision.rejected is False
    assert decision.deferred is True
    assert decision.adjusted_difficulty is None
    assert decision.reclassified is False
    assert decision.info_codes == ("difficulty:band_inflated",)
    assert "deferred" in decision.reasons[0]
    assert "not rejected" in decision.reasons[0]


def test_band_understated_raises_the_band() -> None:
    decision = decide(["difficulty:band_understated"], details={"supported_band": "hard"})

    assert decision.action is ValidationAction.RECLASSIFY
    assert decision.adjusted_difficulty is DifficultyBand.HARD
    assert decision.reclassification is not None
    assert decision.reclassification.declared_band is None


def test_thai_wording_is_soft_and_repairable() -> None:
    """The real camera-perspective question is only reworded, never dropped."""
    question = _question(THAI_WORDING_ROW)
    decision = decide(["repeated_camera_perspective_disclaimer"], question)

    assert decision.action is ValidationAction.SOFT_REPAIR
    assert decision.severity is Severity.WARNING
    assert decision.rejected is False
    assert decision.kept is True
    assert decision.soft_codes == ("repeated_camera_perspective_disclaimer",)
    assert decision.score == pytest.approx(0.9)
    assert decision.repair_eligible is True
    assert "Thai surface" in decision.reasons[0]

    for code in ("unnatural_thai", "wrong_classifier", "critic_thai_quality"):
        assert classify_code(code).action is ValidationAction.SOFT_REPAIR
        assert decide([code]).rejected is False


def test_solver_disagreement_is_a_hard_reject() -> None:
    """The real row where the solver answers right and the generator left is dropped."""
    question = _question(SOLVER_DISAGREEMENT_ROW)
    solver = _solver(SOLVER_DISAGREEMENT_ROW)
    agreement, reason = compare_answers(question, solver)
    assert agreement is Agreement.DISAGREE, reason

    decision = decide(["solver_disagreement"], question)

    assert decision.action is ValidationAction.HARD_REJECT
    assert decision.severity is Severity.ERROR
    assert decision.rejected is True
    assert decision.kept is False
    assert decision.score == 0.0
    assert decision.repair_eligible is False
    assert decision.hard_codes == ("solver_disagreement",)


def test_ambiguity_is_hard_even_when_the_solvers_agree() -> None:
    """Agreement does not clear a candidate whose solver run is itself ambiguous."""
    question = _question(AMBIGUOUS_AGREEING_ROW)
    solver = _solver(AMBIGUOUS_AGREEING_ROW)
    agreement, reason = compare_answers(question, solver)
    assert agreement is Agreement.AGREE, reason
    assert solver.ambiguity_flags == ["reference_frame_car_vs_viewer"]

    decision = decide([SOLVER_AMBIGUITY], question)

    assert decision.action is ValidationAction.HARD_REJECT
    assert decision.rejected is True
    assert decision.hard_codes == (SOLVER_AMBIGUITY,)
    assert classify_code(CRITIC_AMBIGUITY).action is ValidationAction.HARD_REJECT
    assert classify_code(SECONDARY_SOLVER_AMBIGUITY).action is ValidationAction.HARD_REJECT


def test_answer_leakage_is_a_hard_reject() -> None:
    """The real label answer is spelled out in the question, so the row cannot be kept."""
    question = _question(ANSWER_LEAKAGE_ROW)
    assert question.answer_symbolic.type is AnswerType.LABEL
    assert _compact(question.answer_th) in _compact(question.question_th)

    decision = decide(["answer_leakage"], question)

    assert decision.action is ValidationAction.HARD_REJECT
    assert decision.rejected is True
    assert decision.hard_codes == ("answer_leakage",)


def test_hard_code_wins_over_soft_and_band_codes() -> None:
    """One hard defect rejects the candidate even beside a repairable code and a band fix."""
    question = _question(BAND_INFLATED_ROW)
    decision = decide(["difficulty:band_inflated", "unnatural_thai", "solver_disagreement"], question)

    assert decision.action is ValidationAction.HARD_REJECT
    assert decision.rejected is True
    assert decision.repair_eligible is False
    assert decision.reclassified is False
    assert decision.adjusted_difficulty is None
    assert set(decision.hard_codes) == {"solver_disagreement"}
    assert decision.soft_codes == ("unnatural_thai",)
    assert decision.score == 0.0


def test_unknown_code_fails_closed_to_hard_reject() -> None:
    classification = classify_code("brand_new_defect")

    assert classification.known is False
    assert classification.action is ValidationAction.HARD_REJECT
    assert classification.severity is Severity.ERROR
    assert "fail-closed" in classification.reason

    decision = decide(["brand_new_defect", "unnatural_thai"])
    assert decision.action is ValidationAction.HARD_REJECT
    assert decision.rejected is True
    assert decision.unknown_codes == ("brand_new_defect",)
    assert decision.hard_codes == ("brand_new_defect",)
    assert decision.soft_codes == ("unnatural_thai",)
    assert "fail-closed" in decision.reasons[0]


def test_no_rejection_codes_accepts_unchanged() -> None:
    decision = decide([])

    assert decision.action is ValidationAction.ACCEPT
    assert decision.severity is Severity.NONE
    assert decision.score == 1.0
    assert decision.adjusted_difficulty is None
    assert decision.hard_codes == decision.soft_codes == decision.info_codes == ()
    assert decision.rejected is False
    assert decision.kept is False
    assert decision.to_dict()["action"] == "accept"


def test_prefixed_codes_keep_their_family_action() -> None:
    assert classify_code("answer_contract:answer_type_mismatch").action is ValidationAction.HARD_REJECT
    assert classify_code("answer_contract:answer_th_needs_canonicalization").action is (ValidationAction.SOFT_REPAIR)
    assert classify_code("reference:missing_reference").action is ValidationAction.HARD_REJECT
    assert classify_code("skill:insufficient_dependency_depth").action is ValidationAction.HARD_REJECT
    assert classify_code("repair:no_change").action is ValidationAction.HARD_REJECT
    assert classify_code("affordance:band_unsupported:hard").action is ValidationAction.RECLASSIFY

    # A difficulty-stage diagnostic only explains a reduced band; the bare skill code is
    # a structural rejection. The prefix is what separates them.
    assert classify_code("difficulty:trivial_aggregation").action is ValidationAction.SOFT_REPAIR
    assert classify_code("trivial_aggregation").action is ValidationAction.HARD_REJECT


def test_affordance_band_over_claim_reclassifies_to_the_supported_top_band() -> None:
    """The real artifact shape: structural axes say hard, the image affords easy/medium."""
    decision = decide(
        ["affordance:band_unsupported:hard"],
        details={
            "declared_band": "hard",
            "difficulty_axes": {"declared_band": "hard", "supported_band": "hard"},
            "affordance": {"supported_difficulty_bands": ["easy", "medium"]},
        },
    )

    assert decision.action is ValidationAction.RECLASSIFY
    assert decision.adjusted_difficulty is DifficultyBand.MEDIUM
    assert decision.reclassification is not None
    assert decision.reclassification.declared_band is DifficultyBand.HARD


def test_information_codes_defer_without_rejecting() -> None:
    for code in (SOLVER_UNVERIFIED, CRITIC_MISSING, "exact_geometry_unverified", "not_selected"):
        decision = decide([code])
        assert decision.action is ValidationAction.INFORMATION, code
        assert decision.rejected is False, code
        assert decision.deferred is True, code
        assert decision.needs_evidence is True, code
        assert decision.info_codes == (code,), code
        assert decision.score == 1.0, code


def test_action_table_is_disjoint_and_matches_classification() -> None:
    rows = action_table()
    assert rows, "the mapping table must not be empty"
    seen: set[str] = set()
    for row in rows:
        for code in row["codes"]:
            assert code not in seen, f"{code} is listed by two action families"
            seen.add(code)
            classification = classify_code(code)
            assert classification.known is True
            assert classification.action.value == row["action"]
            assert classification.severity.value == row["severity"]
    assert len(seen) == sum(len(row["codes"]) for row in rows)


def _owner_code_catalog() -> set[str]:
    """Every rejection code the pipeline's own stages can emit, from their owners."""
    codes = set(ANSWER_CONTRACT_CODES)
    codes.update(violation.value for violation in ViolationCode)
    codes.update(REPAIR_REJECTION_CODES)
    codes.update(RECOVERABLE_CODES)
    codes.update(NON_RECOVERABLE_CODES)
    codes.update(criterion.code for criterion in COMMON_REJECTION_CRITERIA)
    for spec in SKILL_SPECS.values():
        codes.update(criterion.code for criterion in spec.rejection_criteria)
    codes.update(
        {
            CRITIC_AMBIGUITY,
            CRITIC_MISSING,
            CRITIC_REJECTED,
            SECONDARY_SOLVER_AMBIGUITY,
            SECONDARY_SOLVER_DISAGREEMENT,
            SECONDARY_SOLVER_FAILED,
            SECONDARY_SOLVER_LOW_CONFIDENCE,
            SECONDARY_SOLVER_UNVERIFIED,
            SOLVER_AMBIGUITY,
            SOLVER_DISAGREEMENT,
            SOLVER_FAILED,
            SOLVER_LOW_CONFIDENCE,
            SOLVER_UNVERIFIED,
        }
    )
    codes.update(GROUNDING_FINDING_CODES)
    codes.discard("matched")
    codes.update(code.value for code in AffordanceRejectionCode)
    codes.update(IMAGE_REJECTION_CODES)
    # Codes owned by the funnel's generation/QC-kit vocabulary rather than one stage module.
    codes.update(
        {
            "affordance_missing",
            "answer_leaked",
            "critic_cultural_grounding",
            "critic_failed",
            "critic_meaningfulness",
            "critic_spatial_difficulty",
            "critic_thai_quality",
            "crosscheck_failed",
            "difficulty_operation_mismatch",
            "missing_difficulty_tier",
            "not_selected",
            "overall_pass",
            "record_invalid",
            "skill_not_requested",
            "skill_not_supported_by_any_requested",
            "underrepresented_skill",
        }
    )
    return codes


def test_every_owner_rejection_code_is_classified() -> None:
    catalog = _owner_code_catalog()
    assert len(catalog) > 100, "the owner catalog should cover the whole code vocabulary"
    unknown = sorted(code for code in catalog if not classify_code(code).known)
    assert unknown == [], f"unmapped rejection code(s) fall back to a silent fail-closed reject: {unknown}"


def test_decide_input_contract_fails_loud() -> None:
    with pytest.raises(TypeError):
        decide("solver_disagreement")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        decide(["unnatural_thai"], details=["supported_band"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        decide(["difficulty:band_inflated"], details={"supported_band": "extreme"})
    with pytest.raises(TypeError):
        classify_code(3)  # type: ignore[arg-type]


def test_aggregate_candidates_separates_kept_rejected_and_deferred() -> None:
    records = [
        {
            "status": "rejected",
            "image_id": BAND_INFLATED_ROW["image_id"],
            "candidate_index": 1,
            "difficulty_band": "medium",
            "rejection_codes": BAND_INFLATED_ROW["rejection_codes"],
            "difficulty_axes": BAND_INFLATED_ROW["difficulty_axes"],
        },
        {
            "status": "rejected",
            "image_id": SOLVER_DISAGREEMENT_ROW["image_id"],
            "candidate_index": 2,
            "difficulty_band": "easy",
            "rejection_codes": ["solver_disagreement"],
        },
        {
            "status": "rejected",
            "image_id": THAI_WORDING_ROW["image_id"],
            "candidate_index": 3,
            "difficulty_band": "hard",
            "rejection_codes": ["repeated_camera_perspective_disclaimer"],
        },
        {"status": "selected", "image_id": "img_selected", "candidate_index": 0, "difficulty_band": "hard"},
        {"status": "rejected", "image_id": "img_quota", "candidate_index": 4, "difficulty_band": "easy"},
    ]

    aggregate = aggregate_candidates(records)

    assert aggregate["policy_version"] == VALIDATION_POLICY_VERSION
    assert aggregate["candidates"] == 5
    assert aggregate["accepted"] == 1
    assert aggregate["rejected"] == 1
    assert aggregate["deferred"] == 1
    assert aggregate["kept"] == 2
    assert aggregate["reclassified"] == 1
    assert aggregate["repairable"] == 1
    assert aggregate["actions"] == {
        "accept": 1,
        "hard_reject": 1,
        "reclassify": 1,
        "soft_repair": 1,
        "information": 1,
    }
    assert aggregate["hard_codes"] == {"solver_disagreement": 1}
    assert aggregate["soft_codes"] == {"repeated_camera_perspective_disclaimer": 1}
    assert aggregate["info_codes"] == {"not_selected": 1}
    assert aggregate["bands_before"] == {"easy": 2, "hard": 2, "medium": 1}
    assert aggregate["bands_after"] == {"easy": 3, "hard": 2}
    event = aggregate["reclassifications"][0]
    assert event["declared_band"] == "medium"
    assert event["supported_band"] == "easy"
    assert event["code"] == "difficulty:band_inflated"
    assert event["image_id"] == BAND_INFLATED_ROW["image_id"]
    assert aggregate["rows"][0]["decision"]["action"] == "reclassify"
    assert aggregate["rows"][1]["decision"]["action"] == "hard_reject"
    assert aggregate["rows"][3]["decision"]["action"] == "accept"


def test_aggregate_band_code_without_recorded_assessment_is_deferred() -> None:
    aggregate = aggregate_candidates(
        [
            {
                "status": "rejected",
                "difficulty_band": "medium",
                "rejection_codes": ["difficulty:band_inflated"],
            }
        ]
    )

    assert aggregate["rejected"] == 0
    assert aggregate["deferred"] == 1
    assert aggregate["reclassified"] == 0
    assert aggregate["bands_after"] == {"medium": 1}


def test_validation_metrics_scores_rejections_against_human_labels() -> None:
    decisions = [
        decide(["solver_disagreement"]),  # wrong answer, human rejects: true positive
        decide(["critic_ambiguity"]),  # ambiguous, human rejects: true positive
        decide(["answer_type_mismatch"]),  # human would keep: false reject
        decide(["unnatural_thai"]),  # human rejects, validator only scores: false accept
        decide(["unnatural_thai"]),  # human rejects: false accept
        decide(["unnatural_thai"]),  # human would keep: true negative
        decide(["difficulty:band_inflated"], details={"supported_band": "easy"}),  # kept: true negative
        decide(["solver_unverified"]),  # deferred, outside the matrix
    ]
    labels = [True, True, False, True, True, False, False, True]

    metrics = validation_metrics(decisions, labels)

    assert metrics.true_positive == 2
    assert metrics.false_positive == 1
    assert metrics.false_negative == 2
    assert metrics.true_negative == 2
    assert metrics.deferred == 1
    assert metrics.precision == pytest.approx(2 / 3)
    assert metrics.recall == pytest.approx(2 / 4)
    assert metrics.f1 == pytest.approx(4 / 7)
    assert metrics.false_reject_rate == pytest.approx(1 / 3)
    assert metrics.false_accept_rate == pytest.approx(2 / 4)
    assert metrics.to_dict() == {
        "true_positive": 2,
        "false_positive": 1,
        "false_negative": 2,
        "true_negative": 2,
        "deferred": 1,
        "precision": 0.6667,
        "recall": 0.5,
        "f1": 0.5714,
        "false_reject_rate": 0.3333,
        "false_accept_rate": 0.5,
    }


def test_validation_metrics_validates_its_inputs() -> None:
    with pytest.raises(ValueError):
        validation_metrics([decide([])], [])
    with pytest.raises(TypeError):
        validation_metrics([decide([])], ["keep"])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        validation_metrics([{"action": "accept"}], [False])  # type: ignore[list-item]

    empty = validation_metrics([], [])
    assert empty.precision is None
    assert empty.recall is None
    assert empty.f1 is None
    assert empty.false_reject_rate is None
    assert empty.false_accept_rate is None


def test_aggregate_critic_code_defers_to_its_detailed_codes() -> None:
    """`critic_rejected` alone fails closed; beside a detailed defect the detail decides."""
    alone = decide(["critic_rejected"])
    assert alone.action is ValidationAction.HARD_REJECT
    assert alone.hard_codes == ("critic_rejected",)

    repairable = decide(["critic_rejected", "critic_thai_quality"])
    assert repairable.action is ValidationAction.SOFT_REPAIR
    assert repairable.soft_codes == ("critic_thai_quality",)
    assert repairable.hard_codes == ()

    quota = decide(["not_selected", "critic_ambiguity"])
    assert quota.action is ValidationAction.HARD_REJECT
    assert quota.info_codes == ()


def test_action_table_rows_are_json_safe() -> None:
    for row in action_table():
        assert set(row) == {"action", "severity", "reason", "codes"}
        assert row["action"] in {action.value for action in ValidationAction}
        assert row["severity"] in {severity.value for severity in Severity}
        assert row["reason"].strip()
        assert row["codes"] == sorted(row["codes"])
        assert all(isinstance(code, str) and code for code in row["codes"])
