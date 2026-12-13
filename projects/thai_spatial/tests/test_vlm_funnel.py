"""Ordered validation-funnel accounting: stage mapping, precheck/solver split, recovery."""

from __future__ import annotations

import pytest

from thai_spatial.vlm.answer_contract import ANSWER_CONTRACT_CODES
from thai_spatial.vlm.difficulty_policy import ViolationCode
from thai_spatial.vlm.funnel import (
    IMAGE_REJECTION_CODES,
    PRECHECK_STAGES,
    RECOVERY_BAND,
    RECOVERY_GENERATION,
    RECOVERY_NONE,
    RECOVERY_REANNOTATE,
    RECOVERY_REBUILD,
    RECOVERY_RETAG,
    RECOVERY_RETRY,
    RECOVERY_SELECTION,
    RECOVERY_WORDING,
    STAGE_ORDER,
    CandidateObservation,
    Stage,
    build_funnel,
    classify_code,
    funnel_stats,
    recoverability,
    recovery_by_code,
    recovery_for_codes,
    stage_for_codes,
)
from thai_spatial.vlm.skills import COMMON_REJECTION_CRITERIA, SKILL_SPECS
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

_STAGE_VALUES = (
    "generation_schema",
    "answer_contract",
    "difficulty",
    "spatial_skill",
    "thai_linguistic",
    "solver_disagreement",
    "entity_reference",
    "ambiguity",
    "critic_rejection",
    "final_selection",
)


def _record(**overrides: object) -> dict[str, object]:
    """A minimal `vlm_candidates.jsonl`-shaped row with a selected default."""
    record: dict[str, object] = {"status": "selected", "rejection_codes": []}
    record.update(overrides)
    return record


def _solved(**overrides: object) -> dict[str, object]:
    """A record whose candidate reached and passed the solver and critic gates."""
    record = _record(
        solver_answer={"answer_th": "ใช่"},
        critic={"overall_pass": True},
        verification={"accepted": True},
        solver_tokens_in=100,
        solver_tokens_out=20,
        solver_cost_usd=0.01,
        critic_tokens_in=200,
        critic_tokens_out=40,
        critic_cost_usd=0.02,
    )
    record.update(overrides)
    return record


def _observations(records: list[dict[str, object]]) -> list[CandidateObservation]:
    return [CandidateObservation.from_candidate(record) for record in records]


def _row(funnel: dict[str, object], stage: Stage) -> dict[str, object]:
    for row in funnel["stages"]:
        if row["stage"] == stage.value:
            return row
    raise AssertionError(f"stage {stage.value} is missing from the funnel")


def test_stage_order_is_the_ten_ordered_stages() -> None:
    assert tuple(stage.value for stage in STAGE_ORDER) == _STAGE_VALUES
    assert len(set(STAGE_ORDER)) == 10


def test_precheck_stages_are_the_first_four() -> None:
    assert frozenset(STAGE_ORDER[:4]) == PRECHECK_STAGES


def test_every_answer_contract_code_is_stage_two() -> None:
    for code in ANSWER_CONTRACT_CODES:
        assert classify_code(f"answer_contract:{code}") is Stage.ANSWER_CONTRACT
        assert classify_code(code) is Stage.ANSWER_CONTRACT


def test_every_difficulty_violation_is_stage_three() -> None:
    for violation in ViolationCode:
        assert classify_code(f"difficulty:{violation.value}") is Stage.DIFFICULTY
    # A bare difficulty code exists only for the legacy pipeline; the shared
    # `missing_operation_steps` name belongs to the structural precheck instead.
    for violation in ViolationCode:
        assert classify_code(violation.value) in {Stage.DIFFICULTY, Stage.SPATIAL_SKILL}
    assert classify_code("missing_operation_steps") is Stage.SPATIAL_SKILL
    assert classify_code("band_inflated") is Stage.DIFFICULTY


def test_every_skill_criterion_is_stage_four() -> None:
    for criterion in COMMON_REJECTION_CRITERIA:
        assert classify_code(f"skill:{criterion.code}") is Stage.SPATIAL_SKILL
    for spec in SKILL_SPECS.values():
        for criterion in spec.rejection_criteria:
            assert classify_code(f"skill:{criterion.code}") is Stage.SPATIAL_SKILL


def test_structural_and_skill_codes_are_stage_four() -> None:
    for code in (
        "missing_operation_steps",
        "existence_question",
        "recognition_only",
        "unconstrained_counting",
        "answer_leakage",
        "tautological",
        "skill_not_requested",
        "skill_not_supported_by_any_requested",
    ):
        assert classify_code(code) is Stage.SPATIAL_SKILL


def test_solver_and_critic_codes_keep_their_stages() -> None:
    for code in (
        SOLVER_FAILED,
        SECONDARY_SOLVER_FAILED,
        SOLVER_DISAGREEMENT,
        SECONDARY_SOLVER_DISAGREEMENT,
        SOLVER_UNVERIFIED,
        SECONDARY_SOLVER_UNVERIFIED,
    ):
        assert classify_code(code) is Stage.SOLVER
    for code in (
        SOLVER_AMBIGUITY,
        SOLVER_LOW_CONFIDENCE,
        SECONDARY_SOLVER_AMBIGUITY,
        SECONDARY_SOLVER_LOW_CONFIDENCE,
        CRITIC_AMBIGUITY,
    ):
        assert classify_code(code) is Stage.AMBIGUITY
    for code in (CRITIC_REJECTED, CRITIC_MISSING, "critic_failed", "overall_pass"):
        assert classify_code(code) is Stage.CRITIC


def test_thai_linguistic_codes_are_stage_five() -> None:
    for code in ("unnatural_thai", "mixed_language", "critic_thai_quality", "critic:thai_quality"):
        assert classify_code(code) is Stage.THAI_LINGUISTIC


def test_entity_reference_codes_are_stage_seven() -> None:
    for code in (
        "object_frame_without_reference",
        "exact_geometry_mismatch",
        "exact_geometry_unverified",
        "crosscheck_failed",
        "reference:missing_reference",
        "reference:geometry_mismatch",
    ):
        assert classify_code(code) is Stage.ENTITY_REFERENCE


def test_generation_schema_and_image_codes_are_stage_one() -> None:
    for code in ("generation_failed", "record_invalid", *IMAGE_REJECTION_CODES):
        assert classify_code(code) is Stage.GENERATION
    assert classify_code("repair:invalid_payload") is Stage.GENERATION
    assert classify_code("schema_missing_field") is Stage.GENERATION


def test_affordance_and_legacy_codes_classify() -> None:
    assert classify_code("affordance:band_unsupported:hard") is Stage.DIFFICULTY
    assert classify_code("difficulty_operation_mismatch") is Stage.DIFFICULTY
    assert classify_code("affordance:skill_missing") is Stage.SPATIAL_SKILL
    assert classify_code("not_selected") is Stage.SELECTION


def test_unknown_code_is_unclassified_and_reported() -> None:
    assert classify_code("mystery_code") is None
    funnel = build_funnel(_observations([_record(status="rejected", rejection_codes=["mystery_code"])]))
    assert funnel["summary"]["unclassified_codes"] == {"mystery_code": 1}
    assert funnel["summary"]["unclassified_candidates"] == 1


def test_failure_stage_picks_the_earliest_stage() -> None:
    assert stage_for_codes(["critic_rejected", "solver_disagreement"]) is Stage.SOLVER
    assert stage_for_codes(["critic_ambiguity", "answer_contract:answer_type_mismatch"]) is Stage.ANSWER_CONTRACT
    assert stage_for_codes(["critic_ambiguity", "critic_rejected"]) is Stage.AMBIGUITY
    assert stage_for_codes(["reference:missing_reference", "critic_rejected"]) is Stage.ENTITY_REFERENCE
    assert stage_for_codes(["not_selected"]) is Stage.SELECTION
    assert stage_for_codes(["mystery_code"]) is None


def test_synthetic_every_code_family_lands_in_its_own_stage() -> None:
    records = [
        _record(status="rejected", rejection_codes=["answer_contract:answer_type_mismatch"]),
        _record(status="rejected", rejection_codes=["difficulty:band_inflated"]),
        _record(status="rejected", rejection_codes=["skill:missing_required_primitives"]),
        _record(status="rejected", rejection_codes=["unnatural_thai"]),
        _record(status="rejected", rejection_codes=["solver_disagreement"]),
        _record(status="rejected", rejection_codes=["object_frame_without_reference"]),
        _record(status="rejected", rejection_codes=["critic_ambiguity"]),
        _record(status="rejected", rejection_codes=["critic_rejected"]),
        _record(status="rejected", rejection_codes=[]),
        _record(status="selected"),
    ]
    funnel = build_funnel(_observations(records))
    rejected_by_stage = {row["stage"]: row["rejected"] for row in funnel["stages"]}
    assert rejected_by_stage == {
        "generation_schema": 0,
        "answer_contract": 1,
        "difficulty": 1,
        "spatial_skill": 1,
        "thai_linguistic": 1,
        "solver_disagreement": 1,
        "entity_reference": 1,
        "ambiguity": 1,
        "critic_rejection": 1,
        "final_selection": 1,
    }
    assert funnel["summary"]["selected"] == 1
    assert funnel["summary"]["unclassified_codes"] == {}


def test_precheck_and_solver_accounting_distinguishes_skips_from_calls() -> None:
    records = [
        _record(status="rejected", rejection_codes=["answer_contract:answer_type_mismatch"]),
        _record(status="rejected", rejection_codes=["difficulty:band_inflated"]),
        _record(status="rejected", rejection_codes=["skill:missing_required_primitives"]),
        _solved(status="rejected", rejection_codes=["solver_disagreement"]),
        _solved(status="rejected", rejection_codes=[]),
        _solved(status="selected"),
        _record(status="rejected", rejection_codes=["solver_failed"], verification={"accepted": False}),
    ]
    funnel = build_funnel(_observations(records))
    summary = funnel["summary"]
    assert summary["candidates"] == 7
    assert summary["selected"] == 1
    assert summary["skipped_before_solver"] == 3
    assert summary["reached_solver_gate"] == 4
    assert summary["solver_responses"] == 3
    assert summary["solver_failures"] == 1
    assert summary["solver_failure_codes"] == {"solver_failed": 1}
    assert summary["precheck_rejections"] == {
        "answer_contract": 1,
        "difficulty": 1,
        "spatial_skill": 1,
    }


def test_stage_table_is_monotone_and_counts_balance() -> None:
    records = (
        [_solved(status="selected")]
        + [
            _record(status="rejected", rejection_codes=[code])
            for code in (
                "answer_contract:answer_type_mismatch",
                "difficulty:band_inflated",
                "skill:missing_required_primitives",
                "solver_disagreement",
                "critic_ambiguity",
                "critic_rejected",
            )
        ]
        + [_solved(status="rejected", rejection_codes=[])]
    )
    funnel = build_funnel(_observations(records))
    attempted = funnel["stages"][0]["attempted"]
    assert attempted == len(records)
    for previous, row in zip(funnel["stages"], funnel["stages"][1:], strict=False):
        assert row["attempted"] == previous["survived"]
        assert row["survived"] == row["attempted"] - row["rejected"]
        assert row["recoverable"] + row["non_recoverable"] == row["rejected"]
        assert row["survival_rate"] == round(row["survived"] / row["attempted"], 4)
    assert funnel["stages"][-1]["survived"] == funnel["summary"]["selected"]
    assert sum(row["rejected"] for row in funnel["stages"]) == len(records) - 1


def test_recoverability_matrix_per_code() -> None:
    wording = [
        "answer_contract:answer_type_mismatch",
        "answer_contract:answer_th_not_normalizable",
        "difficulty:band_inflated",
        "difficulty:band_understated",
        "critic_ambiguity",
        "unnatural_thai",
        "critic_thai_quality",
        "difficulty_operation_mismatch",
    ]
    for code in wording:
        recovery = recoverability(code)
        assert recovery.recoverable is True, code
        assert recovery.action == RECOVERY_WORDING, code
        assert recovery.wording_repairable is True, code
    leaked = recoverability("answer_leakage")
    assert leaked.recoverable is False
    assert leaked.action == RECOVERY_NONE
    for code in (
        "answer_leakage",
        "existence_question",
        "recognition_only",
        "skill:missing_required_primitives",
        "solver_disagreement",
        "critic_rejected",
        "object_frame_without_reference",
        "exact_geometry_mismatch",
        "critic_meaningfulness",
        "overall_pass",
        "reference:missing_reference",
        "image_unsuitable",
        "image_affordance_rejected",
    ):
        recovery = recoverability(code)
        assert recovery.recoverable is False, code
        assert recovery.action == RECOVERY_NONE, code
        assert recovery.known is True, code
    assert recoverability("solver_failed").action == RECOVERY_RETRY
    assert recoverability("generation_failed").action == RECOVERY_GENERATION
    assert recoverability("record_invalid").action == RECOVERY_REBUILD
    assert recoverability("affordance:band_unsupported:hard").action == RECOVERY_BAND
    assert recoverability("exact_geometry_unverified").action == RECOVERY_REANNOTATE
    assert recoverability("not_selected").action == RECOVERY_SELECTION
    assert recoverability("skill_not_supported_by_any_requested").action == RECOVERY_RETAG
    unknown = recoverability("mystery_code")
    assert unknown.recoverable is False
    assert unknown.known is False


def test_candidate_recovery_requires_every_code_to_be_recoverable() -> None:
    mixed = recovery_for_codes(["answer_contract:answer_type_mismatch", "answer_leakage"])
    assert mixed["recoverable"] is False
    assert mixed["blocking_codes"] == ["answer_leakage"]
    recoverable = recovery_for_codes(["answer_contract:answer_type_mismatch", "solver_failed"])
    assert recoverable["recoverable"] is True
    assert recoverable["actions"] == sorted([RECOVERY_RETRY, RECOVERY_WORDING])
    assert recovery_for_codes([]) == {
        "recoverable": False,
        "actions": [],
        "wording_repairable": False,
        "blocking_codes": [],
        "unknown_codes": [],
    }


def test_stage_row_splits_recoverable_and_non_recoverable_rejections() -> None:
    records = [
        _record(status="rejected", rejection_codes=["answer_contract:answer_type_mismatch"]),
        _record(status="rejected", rejection_codes=["answer_contract:compound_question"]),
        _record(status="rejected", rejection_codes=["answer_leakage"]),
        _record(status="selected"),
    ]
    funnel = build_funnel(_observations(records))
    contract = _row(funnel, Stage.ANSWER_CONTRACT)
    assert contract["rejected"] == 2
    assert contract["recoverable"] == 1
    assert contract["non_recoverable"] == 1
    skill = _row(funnel, Stage.SPATIAL_SKILL)
    assert skill["rejected"] == 1
    assert skill["recoverable"] == 0
    assert skill["non_recoverable"] == 1
    assert skill["recovery_actions"] == {}


def test_stage_rows_report_buried_codes_as_well_as_deciding_ones() -> None:
    records = [
        _record(
            status="rejected",
            rejection_codes=["solver_disagreement", "critic_ambiguity"],
        ),
        _record(status="selected"),
    ]
    funnel = build_funnel(_observations(records))
    solver = _row(funnel, Stage.SOLVER)
    assert solver["rejected"] == 1
    assert solver["codes_raised"] == {"solver_disagreement": 1}
    ambiguity = _row(funnel, Stage.AMBIGUITY)
    assert ambiguity["rejected"] == 0
    assert ambiguity["codes_raised"] == {"critic_ambiguity": 1}
    assert ambiguity["candidates_with_codes"] == 1


def test_candidate_usage_is_attributed_to_the_deciding_stage() -> None:
    records = [
        _solved(status="rejected", rejection_codes=["solver_disagreement"]),
        _record(status="selected"),
    ]
    funnel = build_funnel(_observations(records))
    solver = _row(funnel, Stage.SOLVER)
    usage = solver["rejected_usage"]
    assert usage is not None
    assert usage["tokens_in"] == 300
    assert usage["tokens_out"] == 60
    assert usage["cost_usd"] == 0.03
    assert usage["solver_tokens_in"] == 100
    assert usage["critic_tokens_in"] == 200
    gate = solver["gate_usage"]
    assert gate is not None
    assert gate["kind"] == "solver"
    assert gate["tokens_in"] == 100
    assert gate["cost_usd"] == 0.01
    critic_row = _row(funnel, Stage.CRITIC)
    critic_gate = critic_row["gate_usage"]
    assert critic_gate is not None
    assert critic_gate["tokens_in"] == 200


def test_legacy_combined_solver_accounting_is_split() -> None:
    legacy = {
        "status": "rejected",
        "rejection_codes": ["solver_disagreement"],
        "critic": {"overall_pass": True},
        "solver_answer": {"answer_th": "ใช่"},
        "solver_tokens_in": 300,
        "solver_tokens_out": 60,
        "solver_cost_usd": 0.03,
        "critic_tokens_in": 200,
        "critic_tokens_out": 40,
        "critic_cost_usd": 0.02,
    }
    observation = CandidateObservation.from_candidate(legacy)
    assert observation.solver_tokens_in == 100
    assert observation.solver_tokens_out == 20
    assert observation.solver_cost_usd == pytest.approx(0.01)
    assert observation.critic_tokens_in == 200
    assert observation.usage()["tokens_in"] == 300


def test_usage_unavailable_is_reported_as_null() -> None:
    funnel = build_funnel(_observations([_record(status="rejected", rejection_codes=["answer_leakage"])]))
    assert funnel["summary"]["usage_available"] is False
    assert _row(funnel, Stage.SPATIAL_SKILL)["rejected_usage"] is None
    assert _row(funnel, Stage.SOLVER)["gate_usage"] is None


def test_generation_usage_rides_on_stage_one() -> None:
    generation = {
        "tokens_in": 500,
        "tokens_out": 100,
        "cost_usd": 0.004,
        "calls": 2,
        "images": 2,
    }
    funnel = build_funnel(
        _observations([_solved(status="selected")]),
        generation_usage=generation,
    )
    gate = _row(funnel, Stage.GENERATION)["gate_usage"]
    assert gate is not None
    assert gate["kind"] == "generation"
    assert gate["tokens_in"] == 500
    assert gate["calls"] == 2


def test_accepted_but_dropped_candidate_is_selection_stage() -> None:
    funnel = build_funnel(_observations([_solved(status="rejected", rejection_codes=[])]))
    selection = _row(funnel, Stage.SELECTION)
    assert selection["rejected"] == 1
    assert selection["recoverable"] == 1
    assert selection["recovery_actions"] == {RECOVERY_SELECTION: 1}


def test_image_rejected_record_is_not_a_candidate() -> None:
    funnel = build_funnel(
        _observations(
            [
                _record(status="image_rejected", rejection_codes=["image_unsuitable"]),
                _solved(status="selected"),
            ]
        )
    )
    assert funnel["summary"]["candidates"] == 2
    assert funnel["summary"]["selected"] == 1
    assert funnel["summary"]["skipped_before_solver"] == 0
    assert funnel["summary"]["unclassified_candidates"] == 1


def test_attempt_inference_from_codes_without_verification() -> None:
    failed = CandidateObservation.from_candidate(_record(status="rejected", rejection_codes=["solver_failed"]))
    assert failed.solver_attempted is True
    assert failed.solver_succeeded is False
    ambiguous = CandidateObservation.from_candidate(
        _record(status="rejected", rejection_codes=["solver_low_confidence"])
    )
    assert ambiguous.solver_attempted is True
    critic_only = CandidateObservation.from_candidate(_record(status="rejected", rejection_codes=["critic_rejected"]))
    assert critic_only.critic_attempted is True
    precheck = CandidateObservation.from_candidate(
        _record(status="rejected", rejection_codes=["difficulty:band_inflated"])
    )
    assert precheck.solver_attempted is False
    assert precheck.critic_attempted is False


def test_recovery_by_code_reports_deciding_counts() -> None:
    records = [
        _record(
            status="rejected",
            rejection_codes=["difficulty:band_inflated", "answer_contract:answer_type_mismatch"],
        ),
        _record(status="rejected", rejection_codes=["difficulty:band_inflated"]),
        _record(status="selected"),
    ]
    rows = {row["code"]: row for row in recovery_by_code(_observations(records))}
    difficulty = rows["difficulty:band_inflated"]
    assert difficulty["stage"] == Stage.DIFFICULTY.value
    assert difficulty["count"] == 2
    assert difficulty["deciding_count"] == 1
    assert difficulty["recoverable"] is True
    assert difficulty["action"] == RECOVERY_WORDING
    contract = rows["answer_contract:answer_type_mismatch"]
    assert contract["count"] == 1
    assert contract["deciding_count"] == 1
    assert rows["difficulty:band_inflated"]["known"] is True


def test_empty_inputs_return_a_full_zero_funnel() -> None:
    funnel = build_funnel([])
    assert [row["stage"] for row in funnel["stages"]] == list(_STAGE_VALUES)
    for row in funnel["stages"]:
        assert (row["attempted"], row["survived"], row["rejected"]) == (0, 0, 0)
        assert row["survival_rate"] is None
        assert row["recoverable"] == 0
        assert row["non_recoverable"] == 0
        assert row["rejected_usage"] is None
        assert row["gate_usage"] is None
    assert funnel["summary"]["candidates"] == 0
    assert funnel["summary"]["selected"] == 0
    assert funnel["summary"]["skipped_before_solver"] == 0
    assert funnel["summary"]["unclassified_codes"] == {}
    assert recovery_by_code([]) == []


def test_funnel_stats_accepts_raw_candidate_records() -> None:
    funnel = funnel_stats(
        [
            _solved(status="selected"),
            _record(status="rejected", rejection_codes=["difficulty:band_inflated"]),
        ],
        config="revised_6",
    )
    assert funnel["config"] == "revised_6"
    assert funnel["summary"]["candidates"] == 2
    assert funnel["summary"]["selected"] == 1
    assert funnel["summary"]["precheck_rejections"] == {"difficulty": 1}
