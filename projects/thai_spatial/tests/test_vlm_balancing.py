"""Dataset balancing: the six-per-image default, target gaps, retries and seeded selection.

Everything here is pure computation over `CandidateProfile` values, so the tests never
build a record or call a provider. The target maps are overridden per test so each case
isolates one dimension; the default maps are asserted separately against the project's
required answer types, task types, skills and difficulty bands.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Mapping

import pytest

from thai_spatial.schemas import AnswerType, DifficultyBand, ReferenceFrame, SymbolicAnswer, TaskType
from thai_spatial.vlm.balancing import (
    ANSWER_TYPE_DIMENSION,
    BALANCE_DIMENSIONS,
    DEFAULT_CANDIDATES_PER_IMAGE,
    DEFAULT_CANDIDATES_PER_TIER,
    DEFAULT_DIFFICULTY_TARGETS,
    DEFAULT_SELECTED_PER_IMAGE,
    DIFFICULTY_DIMENSION,
    MISSING_DIFFICULTY_TIER,
    SKILL_DIMENSION,
    UNDERREPRESENTED_SKILL,
    BalanceReport,
    BalanceTargets,
    BalanceTargetsError,
    CandidateProfile,
    RetryKind,
    balance_report,
    default_candidate_counts,
    retry_decisions,
    select_balanced,
)
from thai_spatial.vlm.contracts import OperationStep, SpatialPrimitive, VlmQuestion


def _question() -> VlmQuestion:
    return VlmQuestion(
        question_th="ถ้วยอยู่ซ้ายของจานหรือไม่",
        answer_th="ใช่",
        answer_symbolic=SymbolicAnswer(type=AnswerType.BOOLEAN, value=True),
        task_type=TaskType.RELATIVE_POSITION,
        difficulty_band=DifficultyBand.MEDIUM,
        reference_frame=ReferenceFrame.IMAGE,
        visual_evidence=["cup left of plate"],
        spatial_operations=["RELATE", "COMPARE"],
        reasoning_th="ถ้วยอยู่ทางซ้ายของจาน",
        operation_steps=[
            OperationStep(step=1, primitive=SpatialPrimitive.RELATE, target="ถ้วยกับจาน"),
            OperationStep(
                step=2,
                primitive=SpatialPrimitive.COMPARE,
                target="ถ้วยกับจาน",
                depends_on=[1],
            ),
        ],
    )


def _profile(
    candidate_id: str,
    *,
    image_id: str = "img_a",
    answer_type: str = AnswerType.BOOLEAN.value,
    task_type: str = TaskType.RELATIVE_POSITION.value,
    difficulty_band: str = DifficultyBand.EASY.value,
    skills: tuple[str, ...] = (SpatialPrimitive.RELATE.value,),
    score: float = 0.0,
) -> CandidateProfile:
    return CandidateProfile(
        candidate_id=candidate_id,
        image_id=image_id,
        answer_type=answer_type,
        task_type=task_type,
        difficulty_band=difficulty_band,
        skills=skills,
        score=score,
    )


def _targets(
    *,
    answer_types: Mapping[str, float] | None = None,
    task_types: Mapping[str, float] | None = None,
    skills: Mapping[str, float] | None = None,
    difficulty_bands: Mapping[str, float] | None = None,
) -> BalanceTargets:
    return BalanceTargets(
        answer_types=dict(answer_types) if answer_types is not None else {AnswerType.BOOLEAN.value: 1.0},
        task_types=(dict(task_types) if task_types is not None else {TaskType.RELATIVE_POSITION.value: 1.0}),
        skills=dict(skills) if skills is not None else {SpatialPrimitive.RELATE.value: 1.0},
        difficulty_bands=(
            dict(difficulty_bands) if difficulty_bands is not None else dict(DEFAULT_DIFFICULTY_TARGETS)
        ),
    )


def _of_kind(decisions: tuple, kind: RetryKind) -> list:
    return [decision for decision in decisions if decision.kind is kind]


# ---------------------------------------------------------------------------
# Six-per-image default and default targets
# ---------------------------------------------------------------------------


def test_six_candidates_per_image_default() -> None:
    assert DEFAULT_CANDIDATES_PER_TIER == 2
    assert DEFAULT_CANDIDATES_PER_IMAGE == 6
    counts = default_candidate_counts()
    assert counts == {"easy": 2, "medium": 2, "hard": 2}
    assert set(counts) == {band.value for band in DifficultyBand}
    assert sum(counts.values()) == DEFAULT_CANDIDATES_PER_IMAGE
    assert len(DifficultyBand) == DEFAULT_SELECTED_PER_IMAGE


def test_default_targets_cover_every_required_dimension() -> None:
    targets = BalanceTargets()

    assert set(targets.distributions) == set(BALANCE_DIMENSIONS)
    assert set(targets.answer_types) == {"boolean", "direction", "count"}
    assert set(targets.task_types) == {task.value for task in TaskType if task is not TaskType.EXISTENCE}
    assert set(targets.skills) == {primitive.value for primitive in SpatialPrimitive}
    assert set(targets.difficulty_bands) == {band.value for band in DifficultyBand}
    for distribution in targets.distributions.values():
        assert sum(distribution.values()) == pytest.approx(1.0)
    assert list(DEFAULT_DIFFICULTY_TARGETS.values()) == pytest.approx([1 / 3, 1 / 3, 1 / 3])


def test_targets_must_be_probability_distributions() -> None:
    with pytest.raises(BalanceTargetsError, match="sum to"):
        BalanceTargets(answer_types={"boolean": 0.2})
    with pytest.raises(BalanceTargetsError, match="non-negative"):
        BalanceTargets(answer_types={"boolean": 1.5, "direction": -0.5})
    with pytest.raises(BalanceTargetsError, match="empty"):
        BalanceTargets(skills={})


def test_targets_serialize_per_dimension() -> None:
    payload = BalanceTargets().to_dict()

    assert set(payload) == set(BALANCE_DIMENSIONS)
    assert set(payload[ANSWER_TYPE_DIMENSION]) == {"boolean", "count", "direction"}
    assert list(payload[ANSWER_TYPE_DIMENSION].values()) == pytest.approx([1 / 3, 1 / 3, 1 / 3])


# ---------------------------------------------------------------------------
# Balance report: counts, shares, gaps, normalized entropy
# ---------------------------------------------------------------------------


def test_balance_report_counts_shares_gaps_and_entropy() -> None:
    targets = _targets(answer_types={"boolean": 0.5, "direction": 0.5})
    profiles = [
        _profile("a"),
        _profile("b"),
        _profile("c"),
        _profile("d", answer_type=AnswerType.DIRECTION.value),
    ]

    report = balance_report(profiles, targets=targets)

    assert isinstance(report, BalanceReport)
    assert report.candidates == 4
    assert report.images == 1
    answer = report.dimensions[ANSWER_TYPE_DIMENSION]
    assert answer.counts == {"boolean": 3, "direction": 1}
    assert answer.shares == {"boolean": pytest.approx(0.75), "direction": pytest.approx(0.25)}
    assert answer.targets == {"boolean": pytest.approx(0.5), "direction": pytest.approx(0.5)}
    assert answer.gaps == {"boolean": pytest.approx(-0.25), "direction": pytest.approx(0.25)}
    assert answer.mean_absolute_gap == pytest.approx(0.25)
    assert answer.normalized_entropy == pytest.approx(0.811278, rel=1e-5)
    assert answer.missing == ()


def test_normalized_entropy_is_zero_for_a_single_value() -> None:
    report = balance_report([_profile("a"), _profile("b")], targets=_targets())

    answer = report.dimensions[ANSWER_TYPE_DIMENSION]
    assert answer.counts == {"boolean": 2}
    assert answer.normalized_entropy == 0.0


def test_skill_dimension_counts_every_primitive_mention() -> None:
    targets = _targets(skills={SpatialPrimitive.RELATE.value: 0.5, SpatialPrimitive.COMPARE.value: 0.5})
    profiles = [
        _profile("a", skills=(SpatialPrimitive.RELATE.value, SpatialPrimitive.COMPARE.value)),
        _profile("b", skills=(SpatialPrimitive.RELATE.value,)),
    ]

    report = balance_report(profiles, targets=targets)

    skills = report.dimensions[SKILL_DIMENSION]
    assert skills.counts == {"COMPARE": 1, "RELATE": 2}
    assert skills.shares == {"COMPARE": pytest.approx(1 / 3), "RELATE": pytest.approx(2 / 3)}
    assert skills.gaps == {"COMPARE": pytest.approx(0.5 - 1 / 3), "RELATE": pytest.approx(0.5 - 2 / 3)}
    expected_entropy = -((1 / 3) * math.log(1 / 3) + (2 / 3) * math.log(2 / 3)) / math.log(2)
    assert skills.normalized_entropy == pytest.approx(expected_entropy, rel=1e-5)


def test_balance_report_serializes_counts_and_retries() -> None:
    targets = _targets(answer_types={"boolean": 0.5, "direction": 0.5})
    profiles = [_profile("a"), _profile("b", difficulty_band=DifficultyBand.HARD.value)]

    payload = balance_report(profiles, targets=targets).to_dict()

    assert payload["candidates"] == 2
    assert payload["images"] == 1
    assert payload["dimensions"][DIFFICULTY_DIMENSION]["counts"] == {"easy": 1, "hard": 1}
    assert payload["dimensions"][DIFFICULTY_DIMENSION]["missing"] == ["medium"]
    assert payload["dimensions"][ANSWER_TYPE_DIMENSION]["normalized_entropy"] == 0.0
    assert payload["retries"][0]["reason"] == MISSING_DIFFICULTY_TIER
    assert payload["retries"][0]["value"] == "medium"
    sets = payload["dimensions"][BALANCE_DIMENSIONS[0]]
    assert sets["targets"] == {"boolean": 0.5, "direction": 0.5}


# ---------------------------------------------------------------------------
# Targeted retry decisions
# ---------------------------------------------------------------------------


def test_retry_decision_for_a_missing_difficulty_tier() -> None:
    profiles = [
        _profile("a", image_id="img_a"),
        _profile("b", image_id="img_b"),
    ]

    decisions = retry_decisions(profiles, targets=_targets())

    assert [decision.kind for decision in decisions] == [
        RetryKind.DIFFICULTY_TIER,
        RetryKind.DIFFICULTY_TIER,
    ]
    assert [decision.value for decision in decisions] == ["medium", "hard"]
    first = decisions[0]
    assert first.reason == MISSING_DIFFICULTY_TIER
    assert first.gap == pytest.approx(DEFAULT_DIFFICULTY_TARGETS["medium"])
    assert first.observed == 0
    assert first.image_ids == ("img_a", "img_b")


def test_retry_decisions_target_an_image_that_generated_nothing() -> None:
    decisions = retry_decisions([], image_ids=["img_empty"])

    tiers = _of_kind(decisions, RetryKind.DIFFICULTY_TIER)
    assert [decision.value for decision in tiers] == ["easy", "medium", "hard"]
    assert all(decision.image_ids == ("img_empty",) for decision in decisions)


def test_zero_target_bands_are_not_retried_or_missing() -> None:
    targets = _targets(difficulty_bands={"easy": 0.5, "medium": 0.5, "hard": 0.0})
    profiles = [_profile("a", difficulty_band=DifficultyBand.EASY.value)]

    tiers = _of_kind(retry_decisions(profiles, targets=targets), RetryKind.DIFFICULTY_TIER)
    report = balance_report(profiles, targets=targets)

    assert [decision.value for decision in tiers] == ["medium"]
    assert report.dimensions[DIFFICULTY_DIMENSION].missing == ("medium",)


def test_retry_decision_for_an_underrepresented_skill() -> None:
    targets = _targets(skills={SpatialPrimitive.RELATE.value: 0.8, SpatialPrimitive.COMPARE.value: 0.2})
    profiles = [_profile("a", image_id="img_a"), _profile("b", image_id="img_b")]

    decisions = retry_decisions(profiles, targets=targets)

    skills = _of_kind(decisions, RetryKind.SKILL)
    assert [decision.value for decision in skills] == ["COMPARE"]
    assert skills[0].reason == UNDERREPRESENTED_SKILL
    assert skills[0].gap == pytest.approx(0.2)
    assert skills[0].observed == 0
    assert skills[0].image_ids == ("img_a", "img_b")


def test_skill_retry_needs_a_gap_at_least_as_large_as_the_threshold() -> None:
    targets = _targets(skills={SpatialPrimitive.RELATE.value: 0.8, SpatialPrimitive.COMPARE.value: 0.2})
    profiles = [_profile("a")]

    assert _of_kind(retry_decisions(profiles, targets=targets, min_gap=0.3), RetryKind.SKILL) == []
    assert [decision.value for decision in _of_kind(retry_decisions(profiles, targets=targets), RetryKind.SKILL)] == [
        "COMPARE"
    ]


def test_retry_limit_caps_the_decision_list() -> None:
    decisions = retry_decisions([_profile("a")], limit=2)

    assert len(decisions) == 2
    assert [decision.kind for decision in decisions] == [
        RetryKind.DIFFICULTY_TIER,
        RetryKind.DIFFICULTY_TIER,
    ]


def test_no_retries_when_the_pool_matches_the_targets() -> None:
    targets = _targets()
    profiles = [_profile(f"candidate_{band.value}", difficulty_band=band.value) for band in DifficultyBand]

    assert retry_decisions(profiles, targets=targets) == ()


def test_retry_decision_serializes_for_an_artifact() -> None:
    decision = retry_decisions([_profile("a")], limit=1)[0]
    payload = decision.to_dict()

    assert payload["kind"] == "difficulty_tier"
    assert payload["value"] == "medium"
    assert payload["reason"] == MISSING_DIFFICULTY_TIER
    assert payload["observed"] == 0
    assert payload["gap"] == pytest.approx(DEFAULT_DIFFICULTY_TARGETS["medium"])
    assert payload["image_ids"] == ["img_a"]


# ---------------------------------------------------------------------------
# Candidate profiles
# ---------------------------------------------------------------------------


def test_candidate_profile_from_question_reads_typed_annotations() -> None:
    profile = CandidateProfile.from_question(_question(), candidate_id="candidate_1", image_id="img_a", score=2.5)

    assert profile.answer_type == AnswerType.BOOLEAN.value
    assert profile.task_type == TaskType.RELATIVE_POSITION.value
    assert profile.difficulty_band == DifficultyBand.MEDIUM.value
    assert profile.skills == (SpatialPrimitive.COMPARE.value, SpatialPrimitive.RELATE.value)
    assert profile.score == pytest.approx(2.5)


def test_candidate_profile_rejects_unknown_dimensions_and_empty_ids() -> None:
    with pytest.raises(ValueError, match="answer_type"):
        _profile("a", answer_type="yes_or_no")
    with pytest.raises(ValueError, match="difficulty_band"):
        _profile("a", difficulty_band="trivial")
    with pytest.raises(ValueError, match="candidate_id"):
        _profile("  ")


# ---------------------------------------------------------------------------
# Balanced selection with deterministic seeded tie-breaks
# ---------------------------------------------------------------------------


def test_select_balanced_is_deterministic_and_input_order_independent() -> None:
    targets = _targets(answer_types={"boolean": 0.5, "direction": 0.5})
    pool = [
        _profile("a", image_id="img_a"),
        _profile("b", image_id="img_b", difficulty_band=DifficultyBand.MEDIUM.value),
        _profile("c", image_id="img_c", difficulty_band=DifficultyBand.HARD.value),
        _profile("d", image_id="img_a", answer_type=AnswerType.DIRECTION.value),
    ]

    baseline = select_balanced(pool, targets=targets, limit=3, per_image=1, seed=7)

    assert select_balanced(pool, targets=targets, limit=3, per_image=1, seed=7) == baseline
    for permutation in itertools.permutations(pool):
        assert select_balanced(list(permutation), targets=targets, limit=3, per_image=1, seed=7) == baseline
    assert len(baseline) == 3


def test_select_balanced_breaks_ties_with_the_seed() -> None:
    pool = [_profile("tie-a"), _profile("tie-b")]

    picks = {select_balanced(pool, limit=1, per_image=None, seed=seed)[0].candidate_id for seed in range(64)}

    assert picks == {"tie-a", "tie-b"}
    first = select_balanced(pool, limit=1, per_image=None, seed=11)
    assert select_balanced(pool, limit=1, per_image=None, seed=11) == first


def test_select_balanced_prefers_a_missing_difficulty_tier() -> None:
    targets = _targets()
    pool = [
        _profile("a", difficulty_band=DifficultyBand.EASY.value),
        _profile("b", difficulty_band=DifficultyBand.EASY.value),
        _profile("c", difficulty_band=DifficultyBand.EASY.value),
        _profile("d", difficulty_band=DifficultyBand.MEDIUM.value),
        _profile("e", difficulty_band=DifficultyBand.HARD.value),
    ]
    assert [profile.difficulty_band for profile in pool[:3]] == ["easy"] * 3

    selected = select_balanced(pool, targets=targets, limit=3, per_image=None)

    assert len(selected) == 3
    assert {profile.difficulty_band for profile in selected} == {band.value for band in DifficultyBand}


def test_select_balanced_prefers_the_underrepresented_answer_type() -> None:
    targets = _targets(answer_types={"boolean": 0.5, "direction": 0.5})
    pool = [
        _profile("a"),
        _profile("b"),
        _profile("c"),
        _profile("d", answer_type=AnswerType.DIRECTION.value),
        _profile("e", answer_type=AnswerType.DIRECTION.value),
    ]

    selected = select_balanced(pool, targets=targets, limit=2, per_image=None)

    assert {profile.answer_type for profile in selected} == {
        AnswerType.BOOLEAN.value,
        AnswerType.DIRECTION.value,
    }


def test_select_balanced_respects_the_per_image_cap() -> None:
    pool = [_profile(f"a{index}", image_id="img_a") for index in range(3)] + [
        _profile(f"b{index}", image_id="img_b") for index in range(3)
    ]

    one_each = select_balanced(pool, limit=4, per_image=1, seed=0)
    assert len(one_each) == 2
    assert {profile.image_id for profile in one_each} == {"img_a", "img_b"}

    two_each = select_balanced(pool, limit=4, per_image=2, seed=0)
    assert len(two_each) == 4
    assert Counter(profile.image_id for profile in two_each) == {"img_a": 2, "img_b": 2}


def test_select_balanced_limit_zero_is_empty() -> None:
    assert select_balanced([_profile("a")], limit=0) == ()


def test_select_balanced_rejects_duplicate_candidates() -> None:
    duplicate = _profile("same", image_id="img_a")

    with pytest.raises(ValueError, match="unique"):
        select_balanced([duplicate, duplicate], limit=1)
