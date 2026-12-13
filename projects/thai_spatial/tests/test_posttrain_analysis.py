"""Tests for the post-training analysis tooling: difficulty calibration and experiment comparison.

Every fixture is synthetic and local: rollout completions, reward rows, QA records,
evaluation output directories, a checkpoints manifest and a Modal run registry are built
under `tmp_path`, so the tests never need a GPU, a server or the network. They pin the
behaviour that matters for the experiment: saturated and all-wrong groups are excluded
from the pool, mixed groups are kept, entropy follows the normalised answers, truncation
is detected from the sampling signals, the selector is deterministic and stratified, a
behaviour-policy stamp mismatch is refused, comparison deltas and cost totals are exact,
and the reports are byte-identical across runs.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from scripts import calibrate_difficulty, summarize_experiments
from scripts.generate_rollouts import SamplingConfig, policy_stamp
from tests.support import make_qa_record
from thai_spatial.evaluation.calibration import (
    UNPARSEABLE_ANSWER,
    aggregate,
    build_pool_manifest,
    calibrate,
    exclusion_document,
    question_rows,
    read_rewards,
    read_rollouts,
    select_pool,
    verify_behaviour_policy,
)
from thai_spatial.evaluation.comparison import (
    build_summary,
    load_checkpoints_manifest,
    read_registry,
    read_training_curve,
    render_markdown,
    write_summary_files,
)
from thai_spatial.evaluation.predictions import CompletionScorer
from thai_spatial.rewards.components import RewardConfig
from thai_spatial.rewards.extraction import ExtractionConfig
from thai_spatial.rewards.language import LanguageConfig
from thai_spatial.schemas import (
    AnswerType,
    DifficultyBand,
    Domain,
    SymbolicAnswer,
    TaskType,
    write_jsonl,
)

# ---------------------------------------------------------------------------
# Synthetic fixture builders
# ---------------------------------------------------------------------------


def make_scorer() -> CompletionScorer:
    """The evaluation scorer as `scripts.evaluate` builds it: strict policy, lenient recovery."""
    strict = ExtractionConfig()
    language = LanguageConfig(min_chars=0)
    return CompletionScorer(
        strict_extraction=strict,
        lenient_extraction=ExtractionConfig(require_single=False, fallbacks_compliant=True),
        language=language,
        reward=RewardConfig(extraction=strict, language=language),
        score_lenient=True,
    )


def make_qa(
    index: int,
    *,
    answer_type: AnswerType = AnswerType.DIRECTION,
    answer_value: Any = "left",
    band: DifficultyBand = DifficultyBand.EASY,
    domain: Domain = Domain.THAI_REAL,
    task_type: TaskType = TaskType.RELATIVE_POSITION,
):
    """A valid QA record with a stable synthetic id and the requested slice attributes."""
    base = make_qa_record()
    return replace(
        base,
        qa_id=f"qa_{index:016x}",
        answer_symbolic=SymbolicAnswer(type=answer_type, value=answer_value),
        difficulty=replace(base.difficulty, band=band),
        domain=domain,
        task_type=task_type,
    )


def answer_surfaces(qa, *, correct: bool) -> str:
    """The Thai final answer a completion carries: the gold surface, else a wrong one."""
    if qa.answer_symbolic.type is AnswerType.BOOLEAN:
        return "ใช่" if correct else "ไม่ใช่"
    if qa.answer_symbolic.type is AnswerType.COUNT:
        return str(qa.answer_symbolic.value) if correct else str(int(qa.answer_symbolic.value) + 1)
    if qa.answer_symbolic.type is AnswerType.DIRECTION:
        return "ซ้าย" if correct else "ขวา"
    raise ValueError(f"the test fixtures do not build {qa.answer_symbolic.type!r} answers")


def make_completion(qa, *, correct: bool) -> str:
    answer = answer_surfaces(qa, correct=correct)
    return f"การวิเคราะห์ภาพนี้อย่างละเอียด วัตถุอยู่ในตำแหน่งที่ต้องการ<answer>{answer}</answer>"


def make_rollout(
    qa,
    sample_index: int,
    *,
    correct: bool,
    policy: Mapping[str, Any] | None = None,
    **extra: Any,
):
    row: dict[str, Any] = {
        "qa_id": qa.qa_id,
        "sample_index": sample_index,
        "completion": make_completion(qa, correct=correct),
    }
    if policy is not None:
        # `policy` is the row key scripts.generate_rollouts.py writes.
        row["policy"] = policy
    row.update(extra)
    return row


def make_reward(qa, sample_index: int, *, correct: bool) -> dict[str, Any]:
    return {
        "qa_id": qa.qa_id,
        "sample_index": sample_index,
        "reward": 0.9 if correct else 0.1,
        "correct": correct,
        "compliant": True,
        "components": {"correctness": 1.0 if correct else 0.0},
    }


def write_jsonl_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def group_fixture(
    tmp_path: Path,
    qas: Sequence[Any],
    successes: Sequence[int],
    *,
    num_samples: int = 8,
    policy: Mapping[str, Any] | None = None,
) -> tuple[Path, Path, Path]:
    """Write the QA, completions and rewards files of one synthetic calibration run."""
    rollouts: list[dict[str, Any]] = []
    rewards: list[dict[str, Any]] = []
    for qa, num_correct in zip(qas, successes, strict=True):
        for sample_index in range(num_samples):
            correct = sample_index < num_correct
            rollouts.append(make_rollout(qa, sample_index, correct=correct, policy=policy))
            rewards.append(make_reward(qa, sample_index, correct=correct))
    qa_path = tmp_path / "qa.jsonl"
    write_jsonl(qa_path, qas)
    return (
        qa_path,
        write_jsonl_rows(tmp_path / "completions.jsonl", rollouts),
        write_jsonl_rows(tmp_path / "rewards.jsonl", rewards),
    )


def calibrate_fixture(
    tmp_path: Path,
    qas: Sequence[Any],
    successes: Sequence[int],
    *,
    num_samples: int = 8,
    policy: Mapping[str, Any] | None = None,
):
    _, completions_path, rewards_path = group_fixture(
        tmp_path, qas, successes, num_samples=num_samples, policy=policy
    )
    qa_by_id = {qa.qa_id: qa for qa in qas}
    return calibrate(
        qa_by_id=qa_by_id,
        rollouts=read_rollouts(completions_path),
        rewards=read_rewards(rewards_path),
        scorer=make_scorer(),
    )


# ---------------------------------------------------------------------------
# Calibration: readers and behaviour-policy stamps
# ---------------------------------------------------------------------------


def test_read_rollouts_accepts_plain_and_stamped_rows(tmp_path: Path) -> None:
    qa = make_qa(1)
    plain = write_jsonl_rows(tmp_path / "plain.jsonl", [make_rollout(qa, 0, correct=True)])
    stamped = write_jsonl_rows(
        tmp_path / "stamped.jsonl",
        [make_rollout(qa, 0, correct=True, policy={"model": "qwen", "prompt_sha256": "abc"})],
    )
    legacy = read_rollouts(plain)
    assert legacy[0].stamp is None
    assert legacy[0].completion.startswith("การวิเคราะห์")
    modern = read_rollouts(stamped)
    assert modern[0].stamp == {"model": "qwen", "prompt_sha256": "abc"}
    # An older generator spelling is still read, and so is a row key the CLI names explicitly.
    for field in ("stamp", "behaviour_policy", "behavior_policy"):
        others = write_jsonl_rows(
            tmp_path / f"{field}.jsonl",
            [{"qa_id": qa.qa_id, "sample_index": 0, "completion": "x", field: {"policy": "p"}}],
        )
        assert read_rollouts(others)[0].stamp == {"policy": "p"}
    custom = write_jsonl_rows(
        tmp_path / "custom.jsonl",
        [{"qa_id": qa.qa_id, "sample_index": 0, "completion": "x", "generation": {"policy": "p"}}],
    )
    assert read_rollouts(custom)[0].stamp is None
    assert read_rollouts(custom, stamp_field="generation")[0].stamp == {"policy": "p"}


def test_read_rollouts_refuses_malformed_rows(tmp_path: Path) -> None:
    qa = make_qa(1)
    path = write_jsonl_rows(
        tmp_path / "dup.jsonl",
        [make_rollout(qa, 0, correct=True), make_rollout(qa, 0, correct=False)],
    )
    with pytest.raises(ValueError, match="repeats"):
        read_rollouts(path)
    bad_index = write_jsonl_rows(tmp_path / "bad.jsonl", [{"qa_id": qa.qa_id, "sample_index": -1, "completion": "x"}])
    with pytest.raises(ValueError, match="sample_index"):
        read_rollouts(bad_index)
    not_obj = tmp_path / "list.jsonl"
    not_obj.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        read_rollouts(not_obj)


def test_behaviour_policy_stamp_mismatch_is_refused(tmp_path: Path) -> None:
    qa = make_qa(1)
    path = write_jsonl_rows(
        tmp_path / "stamped.jsonl",
        [make_rollout(qa, 0, correct=True, policy={"model": "qwen", "seed": 0})],
    )
    rollouts = read_rollouts(path)
    assert verify_behaviour_policy(rollouts, {"model": "qwen"}) == {"model": "qwen", "seed": 0}
    with pytest.raises(ValueError, match="behaviour-policy stamp"):
        verify_behaviour_policy(rollouts, {"model": "llama"})
    with pytest.raises(ValueError, match="behaviour-policy stamp"):
        verify_behaviour_policy(rollouts, {"model": "qwen", "seed": 1})


def test_behaviour_policy_stamp_required_only_when_requested(tmp_path: Path) -> None:
    qa = make_qa(1)
    path = write_jsonl_rows(tmp_path / "plain.jsonl", [make_rollout(qa, 0, correct=True)])
    assert verify_behaviour_policy(read_rollouts(path)) is None
    with pytest.raises(ValueError, match="no behaviour-policy stamp"):
        verify_behaviour_policy(read_rollouts(path), {"model": "qwen"})


def test_mixed_behaviour_policy_is_refused(tmp_path: Path) -> None:
    qa = make_qa(1)
    path = write_jsonl_rows(
        tmp_path / "mixed.jsonl",
        [
            make_rollout(qa, 0, correct=True, policy={"model": "qwen"}),
            make_rollout(qa, 1, correct=False, policy={"model": "llama"}),
        ],
    )
    with pytest.raises(ValueError, match="mix"):
        verify_behaviour_policy(read_rollouts(path))


def test_reader_accepts_the_rollout_generators_policy_stamp(tmp_path: Path) -> None:
    """The stamp the rollout generator actually writes is the stamp the reader and verifier accept."""
    stamp = policy_stamp(SamplingConfig(model="qwen3.5-4b-vl", num_samples=8, seed=0), "ตอบภาษาไทย", "prompt-v1")
    qa = make_qa(1)
    path = write_jsonl_rows(
        tmp_path / "completions.jsonl",
        [
            {
                "qa_id": qa.qa_id,
                "sample_index": 0,
                "completion": make_completion(qa, correct=True),
                "policy": stamp,
            }
        ],
    )
    rollouts = read_rollouts(path)
    assert rollouts[0].stamp == stamp
    assert verify_behaviour_policy(rollouts, stamp) == stamp
    with pytest.raises(ValueError, match="does not match"):
        verify_behaviour_policy(rollouts, {**stamp, "seed": 1})
    with pytest.raises(ValueError, match="does not match"):
        verify_behaviour_policy(rollouts, {**stamp, "prompt_version": "prompt-v2"})


def test_calibrate_cli_accepts_the_rollout_run_manifest(tmp_path: Path) -> None:
    stamp = policy_stamp(SamplingConfig(model="qwen3.5-4b-vl", num_samples=2), "ตอบภาษาไทย", "prompt-v1")
    qa_path, completions_path, rewards_path = group_fixture(tmp_path, [make_qa(1)], [1], num_samples=2, policy=stamp)
    manifest_path = tmp_path / "rollout_manifest.json"
    manifest_path.write_text(
        json.dumps({"schema": "rollout_run/1", "policy": stamp, "sampling": {"seed": 0}}) + "\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "calibration"
    status = calibrate_difficulty.main(
        [
            "--qa", str(qa_path),
            "--completions", str(completions_path),
            "--rewards", str(rewards_path),
            "--output-dir", str(output_dir),
            "--pool-rows", "1",
            "--expect-stamp", str(manifest_path),
        ]
    )
    assert status == 0
    pool_manifest = json.loads((output_dir / "pool_manifest.json").read_text(encoding="utf-8"))
    assert pool_manifest["behaviour_policy_stamp"] == stamp


# ---------------------------------------------------------------------------
# Calibration: per-group maths
# ---------------------------------------------------------------------------


def test_entropy_follows_normalised_answers(tmp_path: Path) -> None:
    qa = make_qa(1)
    rollouts = []
    rewards = []
    # Four completions say "left", two say "right", two are unparseable: answers 4/2/2.
    for sample_index, surface in enumerate(["ซ้าย", "ซ้าย", "ซ้าย", "ซ้าย", "ขวา", "ขวา", "???", "???"]):
        correct = surface == "ซ้าย"
        completion = f"การวิเคราะห์ภาพนี้ยากมาก<answer>{surface}</answer>"
        rollouts.append({"qa_id": qa.qa_id, "sample_index": sample_index, "completion": completion})
        rewards.append(make_reward(qa, sample_index, correct=correct))
    calibration = calibrate(
        qa_by_id={qa.qa_id: qa},
        rollouts=read_rollouts(write_jsonl_rows(tmp_path / "completions.jsonl", rollouts)),
        rewards=read_rewards(write_jsonl_rows(tmp_path / "rewards.jsonl", rewards)),
        scorer=make_scorer(),
    )
    question = calibration.questions[0]
    expected = -(4 / 8) * math.log2(4 / 8) - 2 * (2 / 8) * math.log2(2 / 8)
    assert question.unique_answers == 3
    assert question.answer_entropy_bits == pytest.approx(expected)
    assert question.answer_entropy_normalized == pytest.approx(expected / math.log2(8))
    assert question.answer_disagreement == pytest.approx(0.5)
    assert UNPARSEABLE_ANSWER in {sample.answer_key for sample in calibration.samples}
    assert question.success_rate == pytest.approx(0.5)


def test_mixed_and_zero_variance_flags(tmp_path: Path) -> None:
    mixed = make_qa(1)
    saturated = make_qa(2)
    success = make_qa(3)
    failed = make_qa(4)
    calibration = calibrate_fixture(tmp_path, [mixed, saturated, success, failed], [4, 8, 8, 0])
    by_id = {question.qa_id: question for question in calibration.questions}
    assert by_id[mixed.qa_id].mixed_reward is True
    assert by_id[mixed.qa_id].zero_variance is False
    assert by_id[mixed.qa_id].all_correct is False
    assert by_id[saturated.qa_id].all_correct is True
    assert by_id[saturated.qa_id].mixed_reward is False
    assert by_id[saturated.qa_id].zero_variance is True
    assert by_id[failed.qa_id].all_wrong is True
    assert by_id[success.qa_id].mixed_reward is False


def test_truncation_detection(tmp_path: Path) -> None:
    qa = make_qa(1)
    no_answer_but_long = "การวิเคราะห์ภาพนี้ยาวมาก " * 400
    rollouts = [
        # Hits the length cap without closing a complete answer block -> truncated.
        {"qa_id": qa.qa_id, "sample_index": 0, "completion": no_answer_but_long, "finish_reason": "length"},
        # Stopped on its own without an answer, and short -> not truncated.
        {"qa_id": qa.qa_id, "sample_index": 1, "completion": "สั้น", "finish_reason": "stop"},
        # Hit the cap but had already closed its answer -> not truncated.
        {"qa_id": qa.qa_id, "sample_index": 2, "completion": make_completion(qa, correct=True) + "เพิ่ม",
         "finish_reason": "length"},
        # No metadata and well below the cap -> not truncated.
        {"qa_id": qa.qa_id, "sample_index": 3, "completion": make_completion(qa, correct=False)},
        # A recorded token count at the cap without an answer -> truncated.
        {"qa_id": qa.qa_id, "sample_index": 4, "completion": "reasoning only", "completion_tokens": 1024},
    ]
    rewards = [make_reward(qa, row["sample_index"], correct=False) for row in rollouts]
    calibration = calibrate(
        qa_by_id={qa.qa_id: qa},
        rollouts=read_rollouts(write_jsonl_rows(tmp_path / "completions.jsonl", rollouts)),
        rewards=read_rewards(write_jsonl_rows(tmp_path / "rewards.jsonl", rewards)),
        scorer=make_scorer(),
    )
    truncated = {sample.sample_index: sample.truncated for sample in calibration.samples}
    assert truncated == {0: True, 1: False, 2: False, 3: False, 4: True}
    assert calibration.questions[0].truncation_rate == pytest.approx(2 / 5)


def test_token_lengths_use_recorded_values_else_estimate(tmp_path: Path) -> None:
    qa = make_qa(1)
    rollouts = [
        {"qa_id": qa.qa_id, "sample_index": 0, "completion": "x" * 40, "completion_tokens": 7},
        {"qa_id": qa.qa_id, "sample_index": 1, "completion": "x" * 40},
    ]
    rewards = [make_reward(qa, 0, correct=True), make_reward(qa, 1, correct=False)]
    calibration = calibrate(
        qa_by_id={qa.qa_id: qa},
        rollouts=read_rollouts(write_jsonl_rows(tmp_path / "completions.jsonl", rollouts)),
        rewards=read_rewards(write_jsonl_rows(tmp_path / "rewards.jsonl", rewards)),
        scorer=make_scorer(),
        chars_per_token=4.0,
    )
    tokens = {sample.sample_index: sample.tokens for sample in calibration.samples}
    assert tokens == {0: 7, 1: 10}
    question = calibration.questions[0]
    assert question.tokens_max == 10


def test_thai_final_answer_rate_uses_the_reward_language_rule(tmp_path: Path) -> None:
    """A Thai or letterless final answer counts; a Latin-only one does not, as in the reward."""
    qa = make_qa(1, answer_type=AnswerType.COUNT, answer_value=3)
    surfaces = ["3", "three", "3", "three"]
    rollouts = []
    rewards = []
    for sample_index, surface in enumerate(surfaces):
        completion = f"การวิเคราะห์ภาพนี้มีวัตถุอยู่หลายชิ้น<answer>{surface}</answer>"
        rollouts.append({"qa_id": qa.qa_id, "sample_index": sample_index, "completion": completion})
        rewards.append(
            {"qa_id": qa.qa_id, "sample_index": sample_index, "reward": 0.3, "correct": sample_index % 2 == 0}
        )
    calibration = calibrate(
        qa_by_id={qa.qa_id: qa},
        rollouts=read_rollouts(write_jsonl_rows(tmp_path / "completions.jsonl", rollouts)),
        rewards=read_rewards(write_jsonl_rows(tmp_path / "rewards.jsonl", rewards)),
        scorer=make_scorer(),
    )
    assert calibration.questions[0].thai_final_answer_rate == pytest.approx(0.5)
    assert [sample.thai_final_answer for sample in calibration.samples] == [True, False, True, False]


def test_reward_component_means_are_aggregated(tmp_path: Path) -> None:
    qa = make_qa(1)
    rollouts = write_jsonl_rows(
        tmp_path / "completions.jsonl",
        [make_rollout(qa, index, correct=True) for index in range(2)],
    )
    rewards = write_jsonl_rows(
        tmp_path / "rewards.jsonl",
        [
            {
                "qa_id": qa.qa_id,
                "sample_index": index,
                "reward": 0.8,
                "correct": True,
                "components": {"correctness": 1.0, "final_answer_language": 1.0 - index},
            }
            for index in range(2)
        ],
    )
    calibration = calibrate(
        qa_by_id={qa.qa_id: qa},
        rollouts=read_rollouts(rollouts),
        rewards=read_rewards(rewards),
        scorer=make_scorer(),
    )
    aggregates = aggregate(calibration)
    assert aggregates["overall"]["reward_components"]["final_answer_language"]["mean"] == pytest.approx(0.5)
    assert aggregates["overall"]["reward_components"]["correctness"]["mean"] == pytest.approx(1.0)


def test_correctness_falls_back_to_reward_threshold(tmp_path: Path) -> None:
    qa = make_qa(1)
    rollouts = write_jsonl_rows(
        tmp_path / "completions.jsonl",
        [make_rollout(qa, 0, correct=True), make_rollout(qa, 1, correct=False)],
    )
    rewards = write_jsonl_rows(
        tmp_path / "rewards.jsonl",
        [
            {"qa_id": qa.qa_id, "sample_index": 0, "reward": 0.9},
            {"qa_id": qa.qa_id, "sample_index": 1, "reward": 0.1},
        ],
    )
    calibration = calibrate(
        qa_by_id={qa.qa_id: qa},
        rollouts=read_rollouts(rollouts),
        rewards=read_rewards(rewards),
        scorer=make_scorer(),
        reward_threshold=0.5,
    )
    assert [sample.correct for sample in calibration.samples] == [True, False]
    assert calibration.correctness_sources == {"threshold": 2}
    assert calibration.questions[0].success_rate == pytest.approx(0.5)


def test_correctness_prefers_the_flag_and_component(tmp_path: Path) -> None:
    qa = make_qa(1)
    rollouts = write_jsonl_rows(
        tmp_path / "completions.jsonl",
        [make_rollout(qa, index, correct=True) for index in range(3)],
    )
    rewards = write_jsonl_rows(
        tmp_path / "rewards.jsonl",
        [
            {"qa_id": qa.qa_id, "sample_index": 0, "reward": 0.2, "correct": True},
            {"qa_id": qa.qa_id, "sample_index": 1, "reward": 0.2, "components": {"correctness": 1.0}},
            {"qa_id": qa.qa_id, "sample_index": 2, "reward": 0.2, "components": {"correctness": 0.0}},
        ],
    )
    calibration = calibrate(
        qa_by_id={qa.qa_id: qa},
        rollouts=read_rollouts(rollouts),
        rewards=read_rewards(rewards),
        scorer=make_scorer(),
        reward_threshold=0.9,
    )
    assert [sample.correct for sample in calibration.samples] == [True, True, False]
    assert dict(calibration.correctness_sources) == {"component": 2, "flag": 1}


def test_calibration_join_mismatch_raises(tmp_path: Path) -> None:
    qa = make_qa(1)
    rollouts = read_rollouts(
        write_jsonl_rows(
            tmp_path / "completions.jsonl",
            [make_rollout(qa, 0, correct=True), make_rollout(qa, 1, correct=False)],
        )
    )
    one_reward = read_rewards(
        write_jsonl_rows(tmp_path / "rewards.jsonl", [make_reward(qa, 0, correct=True)])
    )
    with pytest.raises(ValueError, match="rewards are missing"):
        calibrate(qa_by_id={qa.qa_id: qa}, rollouts=rollouts, rewards=one_reward, scorer=make_scorer())
    extra_rewards = read_rewards(
        write_jsonl_rows(
            tmp_path / "rewards_extra.jsonl",
            [make_reward(qa, 0, correct=True), make_reward(qa, 1, correct=False), make_reward(qa, 2, correct=False)],
        )
    )
    with pytest.raises(ValueError, match="no rollout"):
        calibrate(qa_by_id={qa.qa_id: qa}, rollouts=rollouts, rewards=extra_rewards, scorer=make_scorer())
    with pytest.raises(ValueError, match="absent from the QA file"):
        calibrate(
            qa_by_id={},
            rollouts=rollouts,
            rewards=read_rewards(
                write_jsonl_rows(
                    tmp_path / "rewards_both.jsonl",
                    [make_reward(qa, 0, correct=True), make_reward(qa, 1, correct=False)],
                )
            ),
            scorer=make_scorer(),
        )


def test_aggregates_cover_overall_and_every_slice(tmp_path: Path) -> None:
    qas = [
        make_qa(1, band=DifficultyBand.EASY),
        make_qa(2, band=DifficultyBand.MEDIUM, domain=Domain.GENERAL_REAL),
        make_qa(3, answer_type=AnswerType.BOOLEAN, answer_value=True, band=DifficultyBand.HARD),
        make_qa(4, answer_type=AnswerType.COUNT, answer_value=3, band=DifficultyBand.MEDIUM),
    ]
    calibration = calibrate_fixture(tmp_path, qas, [0, 4, 8, 2])
    aggregates = aggregate(calibration)
    overall = aggregates["overall"]
    assert overall["num_questions"] == 4
    assert overall["num_samples"] == 32
    assert overall["num_correct"] == 14
    assert overall["sample_success_rate"] == pytest.approx(14 / 32)
    assert overall["mixed_group_rate"] == pytest.approx(0.5)
    assert overall["saturated_group_rate"] == pytest.approx(0.25)
    assert overall["all_wrong_group_rate"] == pytest.approx(0.25)
    assert set(aggregates["by_answer_type"]) == {"boolean", "count", "direction"}
    assert set(aggregates["by_difficulty"]) == {"easy", "hard", "medium"}
    assert set(aggregates["by_domain"]) == {"general_real", "thai_real"}
    assert aggregates["by_difficulty"]["easy"]["num_questions"] == 1
    assert aggregates["by_answer_type"]["direction"]["num_questions"] == 2
    assert set(question_rows(calibration)[0]) >= {"qa_id", "success_rate", "answer_entropy_bits", "truncation_rate"}


# ---------------------------------------------------------------------------
# Calibration: deterministic stratified pool selector
# ---------------------------------------------------------------------------


def test_selector_excludes_saturated_and_all_wrong_groups(tmp_path: Path) -> None:
    all_wrong = make_qa(1)
    mixed = make_qa(2)
    saturated = make_qa(3)
    calibration = calibrate_fixture(tmp_path, [all_wrong, mixed, saturated], [0, 4, 8])
    selection = select_pool(calibration, rows=1, success_window=(0.2, 0.8), seed=7)
    assert [question.qa_id for question in selection.questions] == [mixed.qa_id]
    assert [question.qa_id for question in selection.all_wrong] == [all_wrong.qa_id]
    assert [question.qa_id for question in selection.saturated] == [saturated.qa_id]
    assert selection.num_eligible == 1


def test_selector_refuses_a_pool_larger_than_the_candidates(tmp_path: Path) -> None:
    calibration = calibrate_fixture(tmp_path, [make_qa(1)], [4])
    with pytest.raises(ValueError, match="cannot select"):
        select_pool(calibration, rows=2, success_window=(0.2, 0.8), seed=0)


def test_selection_is_deterministic_and_stratified(tmp_path: Path) -> None:
    qas = [make_qa(index, band=DifficultyBand.MEDIUM) for index in range(12)]
    calibration = calibrate_fixture(tmp_path, qas, [4] * 12)
    first = select_pool(calibration, rows=4, success_window=(0.2, 0.8), seed=3)
    second = select_pool(calibration, rows=4, success_window=(0.2, 0.8), seed=3)
    reordered = replace(calibration, questions=tuple(reversed(calibration.questions)))
    third = select_pool(reordered, rows=4, success_window=(0.2, 0.8), seed=3)
    first_ids = [question.qa_id for question in first.questions]
    assert first_ids == [question.qa_id for question in second.questions]
    assert first_ids == [question.qa_id for question in third.questions]
    assert first.allocation == {"direction/medium/thai_real": 4}
    different = select_pool(calibration, rows=4, success_window=(0.2, 0.8), seed=4)
    assert [question.qa_id for question in different.questions] != first_ids


def test_selection_spreads_over_strata(tmp_path: Path) -> None:
    qas = [
        make_qa(1, band=DifficultyBand.EASY),
        make_qa(2, band=DifficultyBand.MEDIUM, domain=Domain.GENERAL_REAL),
        make_qa(3, answer_type=AnswerType.BOOLEAN, answer_value=True, band=DifficultyBand.HARD),
        make_qa(4, answer_type=AnswerType.COUNT, answer_value=3, band=DifficultyBand.EASY),
    ]
    calibration = calibrate_fixture(tmp_path, qas, [4, 2, 6, 5])
    selection = select_pool(calibration, rows=4, success_window=(0.2, 0.8), seed=0)
    assert len(selection.questions) == 4
    assert sum(selection.allocation.values()) == 4
    assert all(count >= 1 for count in selection.allocation.values())
    assert "direction/easy/thai_real" in selection.allocation


def test_pool_manifest_and_exclusions_are_auditable(tmp_path: Path) -> None:
    all_wrong = make_qa(1)
    mixed = make_qa(2)
    saturated = make_qa(3)
    qas = [all_wrong, mixed, saturated]
    calibration = calibrate_fixture(tmp_path, qas, [0, 4, 8], policy={"model": "qwen", "seed": 0})
    selection = select_pool(calibration, rows=1, success_window=(0.2, 0.8), seed=11)
    stamp = {"model": "qwen", "seed": 0}
    sources = {"qa": {"path": "qa.jsonl", "bytes": 1, "sha256": "a" * 64}}
    manifest = build_pool_manifest(
        selection,
        seed=11,
        requested_rows=1,
        success_window=(0.2, 0.8),
        behaviour_policy_stamp=stamp,
        sources=sources,
    )
    assert manifest["schema_version"] == "rl_pool_manifest/1.0"
    assert manifest["seed"] == 11
    assert manifest["qa_ids"] == [mixed.qa_id]
    assert manifest["behaviour_policy_stamp"] == stamp
    assert manifest["sources"]["qa"]["sha256"] == "a" * 64
    assert manifest["excluded"] == {"all_wrong": 1, "saturated": 1, "outside_window": 0}
    exclusions = exclusion_document(selection, behaviour_policy_stamp=stamp, sources=sources)
    assert [entry["qa_id"] for entry in exclusions["all_wrong"]] == [all_wrong.qa_id]
    assert exclusions["all_wrong"][0]["flag"] == "label_review"
    assert [entry["qa_id"] for entry in exclusions["saturated"]] == [saturated.qa_id]


# ---------------------------------------------------------------------------
# Calibration CLI
# ---------------------------------------------------------------------------


def test_calibrate_cli_writes_deterministic_artifacts(tmp_path: Path) -> None:
    qas = [
        make_qa(1, band=DifficultyBand.EASY),
        make_qa(2, band=DifficultyBand.MEDIUM, domain=Domain.GENERAL_REAL),
        make_qa(3, answer_type=AnswerType.BOOLEAN, answer_value=True, band=DifficultyBand.HARD),
    ]
    qa_path, completions_path, rewards_path = group_fixture(tmp_path, qas, [0, 4, 6])
    base_argv = [
        "--qa", str(qa_path),
        "--completions", str(completions_path),
        "--rewards", str(rewards_path),
        "--pool-rows", "2",
    ]
    assert calibrate_difficulty.main([*base_argv, "--output-dir", str(tmp_path / "out-one")]) == 0
    assert calibrate_difficulty.main([*base_argv, "--output-dir", str(tmp_path / "out-two")]) == 0
    out_one = tmp_path / "out-one"
    out_two = tmp_path / "out-two"
    for name in ("calibration.json", "per_question.csv", "aggregates.csv", "pool_manifest.json", "exclusions.json"):
        assert (out_one / name).read_bytes() == (out_two / name).read_bytes()
    document = json.loads((out_one / "calibration.json").read_text(encoding="utf-8"))
    assert document["schema_version"] == "difficulty_calibration/1.0"
    assert document["num_questions"] == 3
    assert document["num_samples"] == 24
    assert set(document["sources"]) == {"qa", "completions", "rewards", "eval_config"}
    assert set(document["overall"]) >= {"sample_success_rate", "mean_answer_entropy_bits", "truncation_rate"}
    assert set(document["by_answer_type"]) == {"boolean", "direction"}
    assert document["behaviour_policy_stamp"] is None
    csv_header = (out_one / "per_question.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "in_pool" in csv_header
    assert "exclusion" in csv_header
    aggregate_header = (out_one / "aggregates.csv").read_text(encoding="utf-8").splitlines()[0]
    assert aggregate_header.startswith("scope,value,")
    manifest = json.loads((out_one / "pool_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "rl_pool_manifest/1.0"
    assert 1 <= len(manifest["qa_ids"]) <= 2
    assert manifest["behaviour_policy_stamp"] is None
    assert manifest["sources"]["qa"]["bytes"] == qa_path.stat().st_size
    assert len(manifest["sources"]["qa"]["sha256"]) == 64
    exclusions = json.loads((out_one / "exclusions.json").read_text(encoding="utf-8"))
    assert [entry["qa_id"] for entry in exclusions["all_wrong"]] == [qas[0].qa_id]


def test_calibrate_cli_reports_a_missing_input_file(tmp_path: Path, capsys) -> None:
    status = calibrate_difficulty.main(
        [
            "--qa", str(tmp_path / "missing-qa.jsonl"),
            "--completions", str(tmp_path / "missing-completions.jsonl"),
            "--rewards", str(tmp_path / "missing-rewards.jsonl"),
            "--output-dir", str(tmp_path / "out"),
            "--pool-rows", "1",
        ]
    )
    assert status == 2
    assert "error:" in capsys.readouterr().err


def test_calibrate_cli_refuses_a_stamp_mismatch(tmp_path: Path, capsys) -> None:
    qa = make_qa(1)
    qa_path, completions_path, rewards_path = group_fixture(tmp_path, [qa], [4], policy={"model": "qwen"})
    status = calibrate_difficulty.main(
        [
            "--qa", str(qa_path),
            "--completions", str(completions_path),
            "--rewards", str(rewards_path),
            "--output-dir", str(tmp_path / "out"),
            "--pool-rows", "1",
            "--expect-stamp", '{"model": "llama"}',
        ]
    )
    assert status == 2
    assert "behaviour-policy stamp" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Comparison: input readers and manifest validation
# ---------------------------------------------------------------------------


def make_metrics(
    accuracy_strict: float,
    *,
    accuracy_lenient: float | None = None,
    compliance: float = 0.9,
    thai: float = 0.8,
    by_answer_type: Mapping[str, float] | None = None,
    by_difficulty: Mapping[str, float] | None = None,
    by_domain: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    if accuracy_lenient is None:
        accuracy_lenient = accuracy_strict - 0.05

    def groups(values: Mapping[str, float] | None, default: str) -> dict[str, Any]:
        chosen = values if values is not None else {default: accuracy_strict}
        return {name: {"accuracy_strict": value} for name, value in chosen.items()}

    return {
        "accuracy_modes": ["strict", "lenient"],
        "overall": {
            "accuracy_strict": accuracy_strict,
            "accuracy_lenient": accuracy_lenient,
            "compliance_rate": compliance,
            "thai_language_consistency_rate": thai,
            "joint_accuracy_and_compliance": accuracy_strict * compliance,
            "num_rows": 100,
        },
        "by_answer_type": groups(by_answer_type, "direction"),
        "by_difficulty": groups(by_difficulty, "easy"),
        "by_domain": groups(by_domain, "thai_real"),
    }


def write_eval_run(
    base: Path,
    name: str,
    *,
    accuracy_strict: float = 0.4,
    metrics: Mapping[str, Any] | None = None,
    seed: int = 0,
    model: str | None = None,
    eval_data_version: str | None = None,
    write_metrics: bool = True,
    write_run_record: bool = True,
    completion_lengths: Sequence[int] | None = None,
) -> Path:
    directory = base / "eval" / name
    directory.mkdir(parents=True, exist_ok=True)
    if write_metrics:
        document = metrics if metrics is not None else make_metrics(accuracy_strict)
        (directory / "metrics.json").write_text(json.dumps(document) + "\n", encoding="utf-8")
    if write_run_record:
        (directory / "run_record.json").write_text(
            json.dumps(
                {
                    "model": {"id": model or f"model-{name}"},
                    "seed": seed,
                    "eval_data_version": eval_data_version or "eval-v1",
                }
            )
            + "\n",
            encoding="utf-8",
        )
    if completion_lengths is not None:
        with (directory / "predictions.jsonl").open("w", encoding="utf-8") as handle:
            for index, length in enumerate(completion_lengths):
                handle.write(
                    json.dumps({"qa_id": f"qa_{index:016x}", "sample_index": 0, "completion": "x" * length})
                    + "\n"
                )
    return directory


def make_registry_entry(
    experiment_id: str,
    stage: str,
    *,
    hours: float,
    gpu_count: int = 1,
    gpu_type: str = "H100",
    cost: float = 1.0,
    peak: float | None = 40000.0,
    run_dir: Path | None = None,
    start: str = "2026-12-10T00:00:00Z",
) -> dict[str, Any]:
    started_at = datetime.fromisoformat(start.replace("Z", "+00:00"))
    finished_at = started_at + timedelta(hours=hours)
    started = started_at.isoformat().replace("+00:00", "Z")
    finished = finished_at.isoformat().replace("+00:00", "Z")
    return {
        "stage": stage,
        "experiment_id": experiment_id,
        "code_dir": "/code",
        "gpu_type": gpu_type,
        "gpu_count": gpu_count,
        "started_at": started,
        "finished_at": finished,
        "peak_gpu_memory_mib": peak,
        "estimated_cost_usd": cost,
        "run_dir": str(run_dir) if run_dir is not None else f"/runs/{experiment_id}/{stage}",
    }


def write_registry(path: Path, entries: Sequence[Mapping[str, Any]]) -> Path:
    return write_jsonl_rows(path, entries)


def write_manifest(directory: Path, name: str = "checkpoints.yaml", **document: Any) -> Path:
    path = directory / name
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return path


def write_trainer_state(run_dir: Path, checkpoint: str, log_history: Sequence[Mapping[str, Any]]) -> Path:
    state = run_dir / "trainer_state" / checkpoint / "trainer_state.json"
    state.parent.mkdir(parents=True, exist_ok=True)
    payload = {"global_step": int(checkpoint.split("-")[-1]), "log_history": list(log_history)}
    state.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return state


def test_load_checkpoints_manifest_resolves_relative_paths(tmp_path: Path) -> None:
    path = tmp_path / "checks.yaml"
    path.write_text(
        "schema_version: checkpoints/1.0\n"
        "base: base\n"
        "checkpoints:\n"
        "  - name: base\n"
        "    eval_dir: eval/base\n"
        "  - name: sft\n"
        "    eval_dirs: [eval/sft0, eval/sft1]\n"
        "    experiment_id: exp-sft\n"
        "    trainer_state: state/checkpoint-500\n",
        encoding="utf-8",
    )
    manifest = load_checkpoints_manifest(path)
    assert manifest.base == "base"
    assert [spec.name for spec in manifest.checkpoints] == ["base", "sft"]
    assert manifest.checkpoints[0].eval_dirs == (tmp_path / "eval" / "base",)
    assert manifest.checkpoints[1].experiment_id == "exp-sft"
    assert manifest.checkpoints[1].trainer_states == (tmp_path / "state" / "checkpoint-500",)


def test_load_checkpoints_manifest_refuses_bad_documents(tmp_path: Path) -> None:
    unknown = write_manifest(
        tmp_path,
        "unknown.yaml",
        schema_version="checkpoints/1.0",
        base="base",
        checkpoints=[{"name": "base", "eval_dir": "eval/base"}],
        nope=1,
    )
    with pytest.raises(ValueError, match="unknown key"):
        load_checkpoints_manifest(unknown)
    both = write_manifest(
        tmp_path,
        "both.yaml",
        base="base",
        checkpoints=[{"name": "base", "eval_dir": "eval/a", "eval_dirs": ["eval/b"]}],
    )
    with pytest.raises(ValueError, match="exactly one of eval_dir"):
        load_checkpoints_manifest(both)
    duplicate = write_manifest(
        tmp_path,
        "duplicate.yaml",
        base="base",
        checkpoints=[
            {"name": "base", "eval_dir": "eval/a"},
            {"name": "base", "eval_dir": "eval/b"},
        ],
    )
    with pytest.raises(ValueError, match="repeats checkpoint name"):
        load_checkpoints_manifest(duplicate)
    wrong_version = write_manifest(
        tmp_path,
        "version.yaml",
        schema_version="checkpoints/9.9",
        base="base",
        checkpoints=[{"name": "base", "eval_dir": "eval/base"}],
    )
    with pytest.raises(ValueError, match="schema_version"):
        load_checkpoints_manifest(wrong_version)


def test_read_registry_parses_and_validates(tmp_path: Path) -> None:
    path = write_registry(
        tmp_path / "registry.jsonl",
        [
            make_registry_entry("exp-a", "train", hours=4, gpu_count=2, cost=20.0, peak=72000.0),
            make_registry_entry(
                "exp-a", "serve", hours=1, gpu_count=1, cost=5.0, peak=None, start="2026-12-11T00:00:00Z"
            ),
        ],
    )
    entries = read_registry(path)
    assert [entry.stage for entry in entries] == ["train", "serve"]
    assert entries[0].gpu_hours == pytest.approx(8.0)
    assert entries[0].duration_seconds == pytest.approx(4 * 3600)
    assert entries[1].peak_gpu_memory_mib is None
    bad = write_jsonl_rows(
        tmp_path / "bad.jsonl",
        [{"stage": "train", "experiment_id": "exp-a"}],
    )
    with pytest.raises(ValueError, match="missing registry key"):
        read_registry(bad)
    bad_time = write_jsonl_rows(
        tmp_path / "bad_time.jsonl",
        [make_registry_entry("exp-a", "train", hours=1) | {"started_at": "yesterday"}],
    )
    with pytest.raises(ValueError, match="ISO-8601"):
        read_registry(bad_time)


# ---------------------------------------------------------------------------
# Comparison: tables, deltas, missing artifacts, cost and learning curves
# ---------------------------------------------------------------------------


def build_comparison_fixture(tmp_path: Path, *, missing_metrics_for: str | None = None):
    base_dir = tmp_path / "eval"
    base_dir.mkdir(parents=True, exist_ok=True)
    write_eval_run(
        tmp_path,
        "base-seed0",
        accuracy_strict=0.4,
        metrics=make_metrics(
            0.4, by_answer_type={"direction": 0.4, "label": 0.3}, by_difficulty={"easy": 0.5, "hard": 0.2}
        ),
        seed=0,
        model="base-model",
        completion_lengths=[10, 20, 30, 40],
    )
    write_eval_run(
        tmp_path,
        "sft-seed0",
        accuracy_strict=0.55,
        metrics=make_metrics(0.55, by_answer_type={"direction": 0.55, "label": 0.5}, by_difficulty={"easy": 0.6,
                                                                                                    "hard": 0.35}),
        seed=0,
        model="sft-model",
        completion_lengths=[20, 30, 40, 50],
    )
    write_eval_run(
        tmp_path,
        "sft-seed1",
        accuracy_strict=0.57,
        metrics=make_metrics(0.57, by_answer_type={"direction": 0.57, "label": 0.52}, by_difficulty={"easy": 0.62,
                                                                                                     "hard": 0.37}),
        seed=1,
        model="sft-model",
    )
    if missing_metrics_for is not None:
        (tmp_path / "eval" / missing_metrics_for / "metrics.json").unlink()
    run_dir = tmp_path / "runs" / "exp-sft" / "train-1"
    write_trainer_state(
        run_dir,
        "checkpoint-500",
        [{"step": 100, "loss": 1.2, "learning_rate": 5e-5}, {"step": 500, "loss": 0.8, "learning_rate": 1e-5}],
    )
    registry_path = write_registry(
        tmp_path / "registry.jsonl",
        [
            make_registry_entry("exp-base", "serve", hours=1, gpu_count=1, cost=5.0, peak=40000.0),
            make_registry_entry("exp-sft", "train", hours=4, gpu_count=2, cost=40.0, peak=72000.0, run_dir=run_dir),
        ],
    )
    manifest_path = write_manifest(
        tmp_path,
        base="base",
        checkpoints=[
            {"name": "base", "eval_dir": "eval/base-seed0", "experiment_id": "exp-base"},
            {"name": "sft", "eval_dirs": ["eval/sft-seed0", "eval/sft-seed1"], "experiment_id": "exp-sft"},
        ],
    )
    return manifest_path, registry_path


def test_checkpoint_table_joins_checkpoints_and_computes_deltas(tmp_path: Path) -> None:
    manifest_path, registry_path = build_comparison_fixture(tmp_path)
    summary = build_summary(load_checkpoints_manifest(manifest_path), registry_entries=read_registry(registry_path))
    names = [checkpoint["name"] for checkpoint in summary["checkpoints"]]
    assert names == ["base", "sft"]
    base, trained = summary["checkpoints"]
    assert base["is_base"] is True and base["deltas"] is None
    assert trained["is_base"] is False
    # Mean over the two seeds, and the delta against the base checkpoint.
    assert trained["metrics"]["accuracy_strict"] == pytest.approx(0.56)
    assert trained["metrics"]["accuracy_lenient"] == pytest.approx(0.51)
    assert trained["deltas"]["accuracy_strict"] == pytest.approx(0.16)
    assert trained["deltas"]["accuracy_lenient"] == pytest.approx(0.16)
    assert trained["seeds"] == [0, 1]
    assert trained["model"] == "sft-model"
    assert base["model"] == "base-model"
    assert trained["slices"]["answer_type"]["deltas"] == pytest.approx({"direction": 0.16, "label": 0.21})
    assert trained["slices"]["difficulty"]["deltas"]["hard"] == pytest.approx(0.16)
    # Completion length comes from each eval directory's predictions.jsonl.
    assert base["completion_chars"]["p50"] == pytest.approx(25.0)
    assert base["completion_chars"]["p90"] == pytest.approx(37.0)
    assert trained["completion_chars"]["p50"] == pytest.approx(35.0)
    assert base["compute"]["gpu_hours"] == pytest.approx(1.0)
    assert trained["compute"]["peak_gpu_memory_mib"] == pytest.approx(72000.0)


def test_missing_metrics_are_reported_not_fatal(tmp_path: Path) -> None:
    manifest_path, registry_path = build_comparison_fixture(tmp_path, missing_metrics_for="sft-seed1")
    summary = build_summary(load_checkpoints_manifest(manifest_path), registry_entries=read_registry(registry_path))
    trained = summary["checkpoints"][1]
    assert trained["num_runs"] == 2
    assert "metrics.json" in trained["missing"]
    # The seed with metrics still contributes; the missing one is named in a warning.
    assert trained["metrics"]["accuracy_strict"] == pytest.approx(0.55)
    assert any("missing metrics.json" in warning for warning in summary["warnings"])
    markdown = render_markdown(summary)
    assert "| checkpoint |" in markdown
    (tmp_path / "out").mkdir()
    write_summary_files(summary, tmp_path / "out")
    assert (tmp_path / "out" / "summary.json").is_file()
    assert (tmp_path / "out" / "experiments.md").is_file()


def test_malformed_metrics_raise(tmp_path: Path) -> None:
    manifest_path, _ = build_comparison_fixture(tmp_path)
    (tmp_path / "eval" / "base-seed0" / "metrics.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        build_summary(load_checkpoints_manifest(manifest_path))


def test_cost_aggregation_and_efficiency(tmp_path: Path) -> None:
    manifest_path, registry_path = build_comparison_fixture(tmp_path)
    summary = build_summary(load_checkpoints_manifest(manifest_path), registry_entries=read_registry(registry_path))
    totals = summary["compute"]["totals"]
    assert totals["gpu_hours"] == pytest.approx(9.0)  # 4h x 2 GPUs + 1h x 1 GPU
    assert totals["estimated_cost_usd"] == pytest.approx(45.0)
    assert totals["peak_gpu_memory_mib"] == pytest.approx(72000.0)
    assert totals["stages"] == {"serve": {"runs": 1, "gpu_hours": 1.0, "estimated_cost_usd": 5.0,
                                         "peak_gpu_memory_mib": 40000.0},
                                "train": {"runs": 1, "gpu_hours": 8.0, "estimated_cost_usd": 40.0,
                                          "peak_gpu_memory_mib": 72000.0}}
    efficiency = summary["checkpoints"][1]["efficiency"]
    assert efficiency["accuracy_gain_strict_per_gpu_hour"] == pytest.approx(0.16 / 8.0)
    assert efficiency["accuracy_gain_strict_per_usd"] == pytest.approx(0.16 / 40.0)


def test_unmatched_registry_runs_are_ignored_and_warned(tmp_path: Path) -> None:
    manifest_path, registry_path = build_comparison_fixture(tmp_path)
    extra_run_dir = tmp_path / "runs" / "exp-other" / "train-1"
    write_trainer_state(extra_run_dir, "checkpoint-100", [{"step": 100, "loss": 1.0}])
    extra = make_registry_entry("exp-other", "train", hours=1, cost=2.0, run_dir=extra_run_dir)
    extra_path = write_registry(tmp_path / "extra.jsonl", [extra])
    summary = build_summary(
        load_checkpoints_manifest(manifest_path),
        registry_entries=[*read_registry(registry_path), *read_registry(extra_path)],
    )
    assert summary["compute"]["unmatched_runs"] == 1
    assert summary["compute"]["totals"]["estimated_cost_usd"] == pytest.approx(45.0)
    assert any("no named checkpoint experiment" in warning for warning in summary["warnings"])
    # An experiment no checkpoint names contributes neither compute nor a learning curve.
    assert "exp-other" not in summary["compute"]["by_experiment"]
    assert "exp-other" not in summary["learning_curves"]


def test_learning_curves_come_from_trainer_state(tmp_path: Path) -> None:
    manifest_path, registry_path = build_comparison_fixture(tmp_path)
    run_dir = tmp_path / "runs" / "exp-sft" / "train-1"
    write_trainer_state(
        run_dir,
        "checkpoint-1000",
        [{"step": 1000, "loss": 0.5, "eval_loss": 0.6, "learning_rate": 1e-5}],
    )
    summary = build_summary(load_checkpoints_manifest(manifest_path), registry_entries=read_registry(registry_path))
    curves = summary["learning_curves"]["exp-sft"]
    assert [curve["checkpoint"] for curve in curves] == ["checkpoint-500", "checkpoint-1000"]
    assert curves[0]["step"] == 500
    assert curves[0]["loss"] == pytest.approx(0.8)
    assert curves[0]["points"] == [
        {"step": 100.0, "loss": 1.2, "learning_rate": 5e-05},
        {"step": 500.0, "loss": 0.8, "learning_rate": 1e-05},
    ]
    assert curves[1]["eval_loss"] == pytest.approx(0.6)
    assert "### exp-sft" in render_markdown(summary)


def test_explicit_trainer_state_in_the_manifest(tmp_path: Path) -> None:
    write_eval_run(tmp_path, "base", accuracy_strict=0.4)
    write_eval_run(tmp_path, "sft", accuracy_strict=0.5)
    state = tmp_path / "states" / "checkpoint-1000" / "trainer_state.json"
    state.parent.mkdir(parents=True)
    state.write_text(
        json.dumps({"global_step": 1000, "log_history": [{"step": 1000, "loss": 0.5, "eval_loss": 0.6}]}) + "\n",
        encoding="utf-8",
    )
    manifest_path = write_manifest(
        tmp_path,
        base="base",
        checkpoints=[
            {"name": "base", "eval_dir": "eval/base", "experiment_id": "exp-local"},
            {
                "name": "sft",
                "eval_dir": "eval/sft",
                "experiment_id": "exp-local",
                "trainer_state": "states/checkpoint-1000",
            },
        ],
    )
    summary = build_summary(load_checkpoints_manifest(manifest_path))
    assert [curve["checkpoint"] for curve in summary["learning_curves"]["exp-local"]] == ["checkpoint-1000"]
    assert summary["learning_curves"]["exp-local"][0]["loss"] == pytest.approx(0.5)
    assert any("run registry does not hold" in warning for warning in summary["warnings"])


def test_duplicate_eval_directory_is_refused(tmp_path: Path) -> None:
    write_eval_run(tmp_path, "base", accuracy_strict=0.4)
    manifest_path = write_manifest(
        tmp_path,
        base="base",
        checkpoints=[
            {"name": "base", "eval_dir": "eval/base", "experiment_id": "exp-base"},
            {"name": "sft", "eval_dir": "eval/base", "experiment_id": "exp-sft"},
        ],
    )
    with pytest.raises(ValueError, match="more than once"):
        load_checkpoints_manifest(manifest_path)


def test_read_training_curve_merges_entries_at_the_same_step(tmp_path: Path) -> None:
    state = tmp_path / "checkpoint-250" / "trainer_state.json"
    state.parent.mkdir(parents=True)
    state.write_text(
        json.dumps(
            {
                "global_step": 250,
                "log_history": [
                    {"step": 100, "loss": 2.0},
                    {"step": 250, "loss": 1.0, "learning_rate": 1e-5},
                    {"step": 250, "eval_loss": 1.5, "eval_accuracy": 0.5},
                ],
            }
        )
    )
    curve = read_training_curve(state)
    assert curve.checkpoint == "checkpoint-250"
    assert curve.step == 250
    assert curve.global_step == 250
    assert curve.loss == pytest.approx(1.0)
    assert curve.eval_loss == pytest.approx(1.5)
    assert curve.points == (
        {"step": 100.0, "loss": 2.0},
        {"step": 250.0, "loss": 1.0, "learning_rate": 1e-05, "eval_loss": 1.5},
    )


def test_eval_data_version_mismatch_is_warned(tmp_path: Path) -> None:
    write_eval_run(tmp_path, "base", accuracy_strict=0.4, eval_data_version="eval-v1")
    write_eval_run(tmp_path, "sft", accuracy_strict=0.5, eval_data_version="eval-v2")
    manifest_path = write_manifest(
        tmp_path,
        base="base",
        checkpoints=[
            {"name": "base", "eval_dir": "eval/base", "experiment_id": "exp-base"},
            {"name": "sft", "eval_dir": "eval/sft", "experiment_id": "exp-sft"},
        ],
    )
    summary = build_summary(load_checkpoints_manifest(manifest_path))
    assert summary["eval_data_versions"] == ["eval-v1", "eval-v2"]
    assert any("different eval data versions" in warning for warning in summary["warnings"])


def test_base_selection_is_validated(tmp_path: Path) -> None:
    write_eval_run(tmp_path, "one", accuracy_strict=0.4)
    write_manifest(
        tmp_path,
        checkpoints=[{"name": "one", "eval_dir": "eval/one"}],
        name="no-base.yaml",
    )
    with pytest.raises(ValueError, match="names the base checkpoint"):
        build_summary(load_checkpoints_manifest(tmp_path / "no-base.yaml"))
    write_manifest(
        tmp_path,
        base="missing",
        checkpoints=[{"name": "one", "eval_dir": "eval/one"}],
        name="bad-base.yaml",
    )
    with pytest.raises(ValueError, match="not one of the named checkpoints"):
        build_summary(load_checkpoints_manifest(tmp_path / "bad-base.yaml"))
    summary = build_summary(
        load_checkpoints_manifest(tmp_path / "no-base.yaml"),
        base_name="one",
        extra_eval_dirs=[write_eval_run(tmp_path, "two", accuracy_strict=0.45)],
    )
    assert summary["base"] == "one"
    assert [checkpoint["name"] for checkpoint in summary["checkpoints"]] == ["one", "two"]
    assert summary["checkpoints"][1]["deltas"]["accuracy_strict"] == pytest.approx(0.05)


def test_summary_output_is_deterministic(tmp_path: Path) -> None:
    manifest_path, registry_path = build_comparison_fixture(tmp_path)
    manifest = load_checkpoints_manifest(manifest_path)
    registry = read_registry(registry_path)
    first = build_summary(manifest, registry_entries=registry)
    second = build_summary(manifest, registry_entries=list(reversed(registry)))
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert render_markdown(first) == render_markdown(second)
    write_summary_files(first, tmp_path / "out-one")
    write_summary_files(second, tmp_path / "out-two")
    for name in ("summary.json", "experiments.md"):
        assert (tmp_path / "out-one" / name).read_bytes() == (tmp_path / "out-two" / name).read_bytes()


def test_markdown_reports_every_table(tmp_path: Path) -> None:
    manifest_path, registry_path = build_comparison_fixture(tmp_path)
    summary = build_summary(load_checkpoints_manifest(manifest_path), registry_entries=read_registry(registry_path))
    markdown = render_markdown(summary)
    assert "| checkpoint |" in markdown
    assert "### Accuracy delta vs base by answer_type" in markdown
    assert "### Accuracy delta vs base by difficulty" in markdown
    assert "### Accuracy delta vs base by domain" in markdown
    assert "## Learning curves" in markdown
    assert "## Compute" in markdown
    assert "accuracy gain strict / GPU-hour" in markdown
    assert "+0.1600" in markdown


def test_summarize_experiments_cli_writes_summary_and_report(tmp_path: Path, capsys) -> None:
    manifest_path, registry_path = build_comparison_fixture(tmp_path)
    output_dir = tmp_path / "report"
    status = summarize_experiments.main(
        ["--checkpoints", str(manifest_path), "--registry", str(registry_path), "--output-dir", str(output_dir)]
    )
    assert status == 0
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["schema_version"] == "experiment_summary/1.0"
    assert summary["base"] == "base"
    report = (output_dir / "experiments.md").read_text(encoding="utf-8")
    assert "# Experiment comparison" in report
    assert "compared 2 checkpoint(s)" in capsys.readouterr().out
