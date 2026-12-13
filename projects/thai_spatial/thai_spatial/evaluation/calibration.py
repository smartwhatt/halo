"""Empirical difficulty calibration of rollout groups and the frozen RL-pool selector.

One question's rollout group (its `num_samples` completions) is summarised into a policy
success rate, a mixed-reward flag, answer entropy over normalised answers, reward
statistics and the evaluation policy's format/language behaviour, so the same numbers
score every slice. A deterministic, seeded selector then freezes the non-saturated
questions into a stratified RL pool and lists the all-wrong groups for label review.
Everything is a pure function of the input files, the scorer and the seed: the same
inputs produce byte-identical calibration, pool and exclusion artifacts.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thai_spatial.data.export.frozen_selection import (
    allocate_proportional,
    count_strata,
    select_stratified,
    stratum_label,
)
from thai_spatial.evaluation.metrics import percentile
from thai_spatial.evaluation.predictions import Scorer
from thai_spatial.rewards.components import score_final_answer_language
from thai_spatial.rewards.extraction import ExtractionConfig, extract_final_answer
from thai_spatial.schemas import QARecord

#: A rollout is counted correct by the reward file's `correct` flag when it has one;
#: without any correctness signal at all this reward cut stands in for it.
DEFAULT_REWARD_THRESHOLD = 0.5

#: The success-rate window of a question that belongs in the RL pool, inclusive on both ends.
DEFAULT_SUCCESS_WINDOW = (0.2, 0.8)

#: Questions frozen into the main RL pool when the selector is not told otherwise.
DEFAULT_POOL_ROWS = 1000

#: The selector seed; `frozen_dataset.yaml` uses the same project-wide post-training seed.
DEFAULT_SEED = 42

#: The sampling cap the rollout generator uses, for the truncation test when a completion
#: row carries no `finish_reason`/`completion_tokens` metadata of its own.
DEFAULT_TOKEN_CAP = 1024

#: Characters per token used to estimate a length when the row carries no token count; a
#: documented approximation, because this module never loads a tokenizer.
DEFAULT_CHARS_PER_TOKEN = 4.0

#: Row keys a behaviour-policy stamp may live under when the CLI does not name one; the rollout
#: generator writes it under `policy`, the other spellings keep older files readable.
STAMP_FIELDS: tuple[str, ...] = ("policy", "stamp", "behaviour_policy", "behavior_policy")

#: The normalised answer bucket that holds every completion whose final answer did not parse.
UNPARSEABLE_ANSWER = "<unparseable>"

#: A reward breakdown row with no `correct` field falls back to its correctness component.
_CORRECTNESS_COMPONENT = "correctness"
_CORRECTNESS_COMPONENT_THRESHOLD = 0.5
#: Schema versions of the two artifacts this module describes.
POOL_MANIFEST_SCHEMA_VERSION = "rl_pool_manifest/1.0"
POOL_EXCLUSIONS_SCHEMA_VERSION = "rl_pool_exclusions/1.0"


@dataclass(frozen=True)
class Rollout:
    """One completion row: its identity, text, behaviour-policy stamp and sampling metadata."""

    qa_id: str
    sample_index: int
    completion: str
    stamp: Mapping[str, Any] | str | None
    finish_reason: str | None
    completion_tokens: int | None
    max_tokens: int | None
    source_line: int


@dataclass(frozen=True)
class RewardRow:
    """One scored completion: the reward, its optional correctness/compliance flags and components."""

    qa_id: str
    sample_index: int
    reward: float
    correct: bool | None
    compliant: bool | None
    components: Mapping[str, float]
    source_line: int


@dataclass(frozen=True)
class SampleCalibration:
    """One completion's contribution to its question group."""

    qa_id: str
    sample_index: int
    reward: float
    correct: bool
    compliant: bool
    thai_reasoning: bool
    thai_final_answer: bool
    parseable: bool
    answer_key: str
    characters: int
    tokens: int
    truncated: bool
    components: Mapping[str, float]


@dataclass(frozen=True)
class QuestionCalibration:
    """One question's empirical difficulty, measured over its whole rollout group."""

    qa_id: str
    answer_type: str
    difficulty: str
    domain: str
    task_type: str
    num_samples: int
    num_correct: int
    success_rate: float
    mixed_reward: bool
    zero_variance: bool
    all_correct: bool
    all_wrong: bool
    unique_answers: int
    answer_entropy_bits: float
    answer_entropy_normalized: float
    answer_disagreement: float
    reward_mean: float
    reward_std: float
    reward_p10: float
    reward_p50: float
    reward_p90: float
    reward_min: float
    reward_max: float
    compliance_rate: float
    thai_reasoning_rate: float
    thai_final_answer_rate: float
    parseable_rate: float
    chars_p50: float
    chars_p90: float
    chars_max: float
    tokens_p50: float
    tokens_p90: float
    tokens_max: float
    truncation_rate: float

    @property
    def stratum(self) -> str:
        """The answer-type x difficulty-band x domain stratum the selector draws from."""
        return stratum_label(self.answer_type, self.difficulty, self.domain)


@dataclass(frozen=True)
class Calibration:
    """Every question group and every scored sample of one calibration run."""

    questions: tuple[QuestionCalibration, ...]
    samples: tuple[SampleCalibration, ...]
    correctness_sources: Mapping[str, int]


@dataclass(frozen=True)
class PoolSelection:
    """The frozen non-saturated pool plus everything the selector left out and why."""

    questions: tuple[QuestionCalibration, ...]
    allocation: Mapping[str, int]
    num_eligible: int
    all_wrong: tuple[QuestionCalibration, ...]
    saturated: tuple[QuestionCalibration, ...]
    outside_window: tuple[QuestionCalibration, ...]


def _require_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_number(name: str, value: Any, *, minimum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value!r}")
    return number


def _validate_stamp(value: Any, where: str) -> Mapping[str, Any] | str:
    """A behaviour-policy stamp is a JSON object or a non-empty string; anything else is refused."""
    if isinstance(value, Mapping):
        return {str(key): item for key, item in value.items()}
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError(f"{where}: behaviour-policy stamp must be a JSON object or a non-empty string")


def _row_stamp(row: Mapping[str, Any], stamp_field: str | None, where: str) -> Mapping[str, Any] | str | None:
    """The row's behaviour-policy stamp from the named field, or from every recognised field."""
    if stamp_field is not None:
        if stamp_field not in row or row[stamp_field] is None:
            return None
        return _validate_stamp(row[stamp_field], f"{where} field {stamp_field!r}")
    found: list[Mapping[str, Any] | str] = []
    for field in STAMP_FIELDS:
        if field not in row or row[field] is None:
            continue
        stamp = _validate_stamp(row[field], f"{where} field {field!r}")
        if stamp not in found:
            found.append(stamp)
    if len(found) > 1:
        raise ValueError(f"{where} carries {len(found)} different behaviour-policy stamps; keep one")
    return found[0] if found else None


def read_rollouts(path: str | Path, *, stamp_field: str | None = None) -> list[Rollout]:
    """Read a rollout completions JSONL with its optional sampling metadata.

    A row is `{"qa_id", "sample_index", "completion"}` plus anything else the generator
    wrote; `stamp_field` names the key holding the behaviour-policy stamp, and without it
    the reader accepts `stamp`, `behaviour_policy` or `behavior_policy`. `finish_reason`,
    `completion_tokens` and `max_tokens` are honoured when present. A malformed row, a
    duplicate `(qa_id, sample_index)` or two disagreeing stamps raise `ValueError`.
    """
    rows: list[Rollout] = []
    seen: set[tuple[str, int]] = set()
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            where = f"{path}:{line_number}"
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{where} is not valid JSON: {exc}") from exc
            if not isinstance(data, Mapping):
                raise ValueError(f"{where} is not a JSON object")
            qa_id = data.get("qa_id")
            if not isinstance(qa_id, str) or not qa_id:
                raise ValueError(f"{where} has no string qa_id")
            sample_index = data.get("sample_index")
            if isinstance(sample_index, bool) or not isinstance(sample_index, int) or sample_index < 0:
                raise ValueError(f"{where} has no non-negative-integer sample_index")
            completion = data.get("completion")
            if not isinstance(completion, str):
                raise ValueError(f"{where} has no string completion")
            key = (qa_id, sample_index)
            if key in seen:
                raise ValueError(f"{where} repeats (qa_id, sample_index) {key}")
            seen.add(key)
            finish_reason = data.get("finish_reason")
            if finish_reason is not None and not isinstance(finish_reason, str):
                raise ValueError(f"{where} has a non-string finish_reason")
            completion_tokens = data.get("completion_tokens")
            if completion_tokens is not None and (
                isinstance(completion_tokens, bool)
                or not isinstance(completion_tokens, int)
                or completion_tokens < 0
            ):
                raise ValueError(f"{where} has a non-negative-integer completion_tokens")
            max_tokens = data.get("max_tokens")
            if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int)):
                raise ValueError(f"{where} has a non-integer max_tokens")
            if max_tokens is not None and max_tokens < 1:
                raise ValueError(f"{where} has a max_tokens below 1")
            rows.append(
                Rollout(
                    qa_id=qa_id,
                    sample_index=sample_index,
                    completion=completion,
                    stamp=_row_stamp(data, stamp_field, where),
                    finish_reason=finish_reason,
                    completion_tokens=completion_tokens,
                    max_tokens=max_tokens,
                    source_line=line_number,
                )
            )
    if not rows:
        raise ValueError(f"{path} holds no rollout rows")
    return rows


def read_rewards(path: str | Path) -> dict[tuple[str, int], RewardRow]:
    """Read a rewards JSONL into `(qa_id, sample_index)` order.

    `reward` is required and must be a finite number; `correct` and `compliant` are
    booleans when present; `components` is a mapping of finite numbers when present. A
    duplicate key raises, so the join against the rollout file can be exact.
    """
    rows: dict[tuple[str, int], RewardRow] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            where = f"{path}:{line_number}"
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{where} is not valid JSON: {exc}") from exc
            if not isinstance(data, Mapping):
                raise ValueError(f"{where} is not a JSON object")
            qa_id = data.get("qa_id")
            if not isinstance(qa_id, str) or not qa_id:
                raise ValueError(f"{where} has no string qa_id")
            sample_index = data.get("sample_index")
            if isinstance(sample_index, bool) or not isinstance(sample_index, int) or sample_index < 0:
                raise ValueError(f"{where} has no non-negative-integer sample_index")
            reward = _require_number(f"{where} reward", data.get("reward"))
            flags: dict[str, bool | None] = {}
            for name in ("correct", "compliant"):
                value = data.get(name)
                if value is not None and not isinstance(value, bool):
                    raise ValueError(f"{where} has a non-boolean {name}")
                flags[name] = value
            components_raw = data.get("components")
            if components_raw is None:
                components: dict[str, float] = {}
            elif not isinstance(components_raw, Mapping):
                raise ValueError(f"{where} has a non-mapping components field")
            else:
                components = {
                    str(name): _require_number(f"{where} component {name}", value)
                    for name, value in components_raw.items()
                }
            key = (qa_id, sample_index)
            if key in rows:
                raise ValueError(f"{where} repeats (qa_id, sample_index) {key}")
            rows[key] = RewardRow(
                qa_id=qa_id,
                sample_index=sample_index,
                reward=reward,
                correct=flags["correct"],
                compliant=flags["compliant"],
                components=components,
                source_line=line_number,
            )
    if not rows:
        raise ValueError(f"{path} holds no reward rows")
    return rows


def resolve_correct(row: RewardRow, threshold: float) -> tuple[bool, str]:
    """Return the rollout's correctness and the signal that supplied it.

    The reward file's `correct` flag wins; without it the `correctness` reward component
    is thresholded at 0.5; only a row with neither falls back to `reward >= threshold`,
    which is approximate because the language and format components also move the reward.
    """
    if row.correct is not None:
        return row.correct, "flag"
    component = row.components.get(_CORRECTNESS_COMPONENT)
    if component is not None:
        return component >= _CORRECTNESS_COMPONENT_THRESHOLD, "component"
    return row.reward >= threshold, "threshold"


def verify_behaviour_policy(
    rollouts: Sequence[Rollout],
    expected: Mapping[str, Any] | str | None = None,
) -> Mapping[str, Any] | str | None:
    """Return the one behaviour-policy stamp of a rollout file, refusing a mixture or a mismatch.

    Every row must carry the same stamp: rollouts from two policies cannot be calibrated
    as one behaviour. When `expected` is given, every row must carry a stamp and it must
    agree with `expected` on every key `expected` names; an object stamp is compared
    key by key, a string stamp by equality.
    """
    stamps = [rollout.stamp for rollout in rollouts]
    present = [stamp for stamp in stamps if stamp is not None]
    if not present:
        if expected is not None:
            raise ValueError(
                "the rollout rows carry no behaviour-policy stamp, so the requested stamp cannot be verified; "
                "regenerate the rollouts with the stamp or drop the expected stamp"
            )
        return None
    if len(present) != len(stamps):
        missing = sum(1 for stamp in stamps if stamp is None)
        raise ValueError(f"{missing} rollout row(s) carry no behaviour-policy stamp while the others do")
    first = present[0]
    differing = next((stamp for stamp in present[1:] if stamp != first), None)
    if differing is not None:
        raise ValueError(
            "the rollout rows mix behaviour-policy stamps; recalibrate from one policy's rollouts "
            f"(first {first!r}, another {differing!r})"
        )
    if expected is None:
        return first
    if isinstance(expected, Mapping) and isinstance(first, Mapping):
        mismatched = {
            key: {"expected": value, "observed": first.get(key)}
            for key, value in expected.items()
            if first.get(key) != value
        }
        if mismatched:
            raise ValueError(
                f"the rollout behaviour-policy stamp does not match the requested stamp: {mismatched}"
            )
        return first
    if first != expected:
        raise ValueError(
            f"the rollout behaviour-policy stamp {first!r} does not match the requested stamp {expected!r}"
        )
    return first


def _validate_calibration_parameters(reward_threshold: float, token_cap: int, chars_per_token: float) -> None:
    if isinstance(reward_threshold, bool) or not isinstance(reward_threshold, int | float):
        raise ValueError("reward threshold must be a number")
    if not 0.0 <= float(reward_threshold) <= 1.0:
        raise ValueError(f"reward threshold must lie in [0, 1], got {reward_threshold}")
    if isinstance(token_cap, bool) or not isinstance(token_cap, int) or token_cap < 1:
        raise ValueError(f"token cap must be a positive integer, got {token_cap!r}")
    if isinstance(chars_per_token, bool) or not isinstance(chars_per_token, int | float) or chars_per_token <= 0.0:
        raise ValueError(f"chars per token must be positive, got {chars_per_token!r}")


def _check_join(
    qa_by_id: Mapping[str, QARecord],
    rollouts: Sequence[Rollout],
    rewards: Mapping[tuple[str, int], RewardRow],
) -> None:
    """Raise unless every rollout has a QA record and exactly one reward row."""
    unknown = sorted({rollout.qa_id for rollout in rollouts} - set(qa_by_id))
    if unknown:
        raise ValueError(f"rollouts name {len(unknown)} qa_id(s) absent from the QA file: {unknown[:5]}")
    rollout_keys = {(rollout.qa_id, rollout.sample_index) for rollout in rollouts}
    reward_keys = set(rewards)
    missing = sorted(rollout_keys - reward_keys)
    if missing:
        raise ValueError(f"rewards are missing {len(missing)} rollout row(s), first {missing[:5]}")
    extra = sorted(reward_keys - rollout_keys)
    if extra:
        raise ValueError(f"rewards name {len(extra)} (qa_id, sample_index) pair(s) with no rollout, first {extra[:5]}")


def _tokens(rollout: Rollout, characters: int, chars_per_token: float) -> int:
    if rollout.completion_tokens is not None:
        return rollout.completion_tokens
    return max(0, math.ceil(characters / chars_per_token))


def _hits_token_cap(rollout: Rollout, characters: int, token_cap: int, chars_per_token: float) -> bool:
    """Whether the completion ran into the sampling cap, from the recorded signal that exists.

    A server-reported `finish_reason` is authoritative; a recorded token count is compared
    with the row's own `max_tokens` or the configured cap; with neither, the completion is
    assumed capped only when its estimated token length reaches the cap.
    """
    finish_reason = (rollout.finish_reason or "").strip().lower()
    if finish_reason:
        return finish_reason in {"length", "max_tokens"}
    if rollout.completion_tokens is not None:
        cap = rollout.max_tokens if rollout.max_tokens is not None else token_cap
        return rollout.completion_tokens >= cap
    cap = rollout.max_tokens if rollout.max_tokens is not None else token_cap
    return characters / chars_per_token >= cap


def _is_truncated(rollout: Rollout, extraction_complete: bool, token_cap: int, chars_per_token: float) -> bool:
    """A truncated completion hit the cap without ever closing a complete answer block."""
    characters = len(rollout.completion)
    if not _hits_token_cap(rollout, characters, token_cap, chars_per_token):
        return False
    return not extraction_complete


def _answer_key(parsed: Any) -> str:
    """The canonical normalised-answer bucket of one sample; unparsed answers share one bucket."""
    if parsed is None:
        return UNPARSEABLE_ANSWER
    return json.dumps(parsed, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _sample_calibration(
    rollout: Rollout,
    reward_row: RewardRow,
    eval_row: Mapping[str, Any],
    *,
    reward_threshold: float,
    token_cap: int,
    chars_per_token: float,
) -> tuple[SampleCalibration, str]:
    correct, source = resolve_correct(reward_row, reward_threshold)
    compliant = bool(eval_row["compliant"])
    extraction = extract_final_answer(rollout.completion, ExtractionConfig())
    characters = len(rollout.completion)
    return (
        SampleCalibration(
            qa_id=rollout.qa_id,
            sample_index=rollout.sample_index,
            reward=reward_row.reward,
            correct=correct,
            compliant=compliant,
            thai_reasoning=bool(eval_row["thai_consistent"]),
            # The reward layer's own final-answer-language component decides this rate, so a
            # calibration run and a reward run can never disagree about what "Thai answer" means.
            thai_final_answer=score_final_answer_language(extraction) >= 1.0,
            parseable=bool(eval_row["parseable"]),
            answer_key=_answer_key(eval_row.get("normalized_prediction")),
            characters=characters,
            tokens=_tokens(rollout, characters, chars_per_token),
            truncated=_is_truncated(rollout, extraction.text is not None, token_cap, chars_per_token),
            components=dict(reward_row.components),
        ),
        source,
    )


def _statistics(values: Sequence[float]) -> dict[str, float]:
    """Mean, population standard deviation and the 10/50/90 percentiles of a value list."""
    ordered = sorted(values)
    count = len(ordered)
    mean = sum(ordered) / count
    variance = sum((value - mean) ** 2 for value in ordered) / count
    return {
        "mean": mean,
        "std": math.sqrt(variance),
        "p10": percentile(ordered, 0.10),
        "p50": percentile(ordered, 0.50),
        "p90": percentile(ordered, 0.90),
        "min": ordered[0],
        "max": ordered[-1],
    }


def _lengths(values: Sequence[int]) -> dict[str, float]:
    ordered = sorted(float(value) for value in values)
    return {
        "p50": percentile(ordered, 0.50),
        "p90": percentile(ordered, 0.90),
        "max": ordered[-1],
    }


def _rate(flags: Sequence[bool]) -> float:
    return sum(1 for flag in flags if flag) / len(flags) if flags else 0.0


def _question_calibration(qa: QARecord, samples: Sequence[SampleCalibration]) -> QuestionCalibration:
    """Summarise one question's rollout group from its scored samples."""
    count = len(samples)
    if count == 0:
        raise ValueError(f"question {qa.qa_id} has no calibrated samples")
    answers = Counter(sample.answer_key for sample in samples)
    entropy = -sum((answers_count / count) * math.log2(answers_count / count) for answers_count in answers.values())
    rewards = sorted(sample.reward for sample in samples)
    correct = sum(1 for sample in samples if sample.correct)
    reward_stats = _statistics(rewards)
    character_stats = _lengths([sample.characters for sample in samples])
    token_stats = _lengths([sample.tokens for sample in samples])
    gold = qa.answer_symbolic
    return QuestionCalibration(
        qa_id=qa.qa_id,
        answer_type=gold.type.value if hasattr(gold.type, "value") else str(gold.type),
        difficulty=qa.difficulty.band.value,
        domain=qa.domain.value,
        task_type=qa.task_type.value,
        num_samples=count,
        num_correct=correct,
        success_rate=correct / count,
        mixed_reward=0 < correct < count,
        zero_variance=rewards[0] == rewards[-1],
        all_correct=correct == count,
        all_wrong=correct == 0,
        unique_answers=len(answers),
        answer_entropy_bits=entropy,
        answer_entropy_normalized=entropy / math.log2(count) if count > 1 else 0.0,
        answer_disagreement=1.0 - max(answers.values()) / count,
        reward_mean=reward_stats["mean"],
        reward_std=reward_stats["std"],
        reward_p10=reward_stats["p10"],
        reward_p50=reward_stats["p50"],
        reward_p90=reward_stats["p90"],
        reward_min=reward_stats["min"],
        reward_max=reward_stats["max"],
        compliance_rate=_rate([sample.compliant for sample in samples]),
        thai_reasoning_rate=_rate([sample.thai_reasoning for sample in samples]),
        thai_final_answer_rate=_rate([sample.thai_final_answer for sample in samples]),
        parseable_rate=_rate([sample.parseable for sample in samples]),
        chars_p50=character_stats["p50"],
        chars_p90=character_stats["p90"],
        chars_max=character_stats["max"],
        tokens_p50=token_stats["p50"],
        tokens_p90=token_stats["p90"],
        tokens_max=token_stats["max"],
        truncation_rate=_rate([sample.truncated for sample in samples]),
    )


def calibrate(
    *,
    qa_by_id: Mapping[str, QARecord],
    rollouts: Sequence[Rollout],
    rewards: Mapping[tuple[str, int], RewardRow],
    scorer: Scorer,
    reward_threshold: float = DEFAULT_REWARD_THRESHOLD,
    token_cap: int = DEFAULT_TOKEN_CAP,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> Calibration:
    """Score every rollout and summarise it per question, in ascending `qa_id` order.

    `scorer` is the evaluation scorer (`CompletionScorer`), so format compliance, Thai
    reasoning consistency and the normalised extracted answer come from the same code
    path an evaluation run uses; the reward file supplies the reward and the correctness
    signal. The two files must cover exactly the same `(qa_id, sample_index)` pairs.
    """
    _validate_calibration_parameters(reward_threshold, token_cap, chars_per_token)
    if not rollouts:
        raise ValueError("no rollout rows to calibrate")
    _check_join(qa_by_id, rollouts, rewards)
    samples: list[SampleCalibration] = []
    sources: Counter[str] = Counter()
    for rollout in sorted(rollouts, key=lambda item: (item.qa_id, item.sample_index)):
        reward_row = rewards[(rollout.qa_id, rollout.sample_index)]
        eval_row = scorer(qa_by_id[rollout.qa_id], rollout.completion)
        sample, source = _sample_calibration(
            rollout,
            reward_row,
            eval_row,
            reward_threshold=float(reward_threshold),
            token_cap=token_cap,
            chars_per_token=float(chars_per_token),
        )
        samples.append(sample)
        sources[source] += 1
    grouped: dict[str, list[SampleCalibration]] = {}
    for sample in samples:
        grouped.setdefault(sample.qa_id, []).append(sample)
    questions = tuple(
        _question_calibration(qa_by_id[qa_id], grouped[qa_id]) for qa_id in sorted(grouped)
    )
    return Calibration(questions=questions, samples=tuple(samples), correctness_sources=dict(sources))


def _scope_aggregate(
    questions: Sequence[QuestionCalibration],
    samples: Sequence[SampleCalibration],
) -> dict[str, Any]:
    """Pool the samples and average the group-level rates of one slice."""
    if not questions:
        return {
            "num_questions": 0,
            "num_samples": 0,
            "num_correct": 0,
            "sample_success_rate": None,
            "mean_success_rate": None,
            "mixed_group_rate": None,
            "saturated_group_rate": None,
            "all_wrong_group_rate": None,
            "zero_variance_group_rate": None,
            "mean_answer_entropy_bits": None,
            "mean_answer_entropy_normalized": None,
            "mean_answer_disagreement": None,
            "mean_unique_answers": None,
            "group_sizes": None,
            "reward": None,
            "reward_components": {},
            "compliance_rate": None,
            "thai_reasoning_rate": None,
            "thai_final_answer_rate": None,
            "parseable_rate": None,
            "truncation_rate": None,
            "completion_chars": None,
            "completion_tokens": None,
        }
    reward_stats = _statistics([sample.reward for sample in samples])
    component_names = sorted({name for sample in samples for name in sample.components})
    group_sizes = [question.num_samples for question in questions]
    return {
        "num_questions": len(questions),
        "num_samples": len(samples),
        "num_correct": sum(1 for sample in samples if sample.correct),
        "sample_success_rate": sum(1 for sample in samples if sample.correct) / len(samples),
        "mean_success_rate": sum(question.success_rate for question in questions) / len(questions),
        "mixed_group_rate": _rate([question.mixed_reward for question in questions]),
        "saturated_group_rate": _rate([question.all_correct for question in questions]),
        "all_wrong_group_rate": _rate([question.all_wrong for question in questions]),
        "zero_variance_group_rate": _rate([question.zero_variance for question in questions]),
        "mean_answer_entropy_bits": sum(question.answer_entropy_bits for question in questions) / len(questions),
        "mean_answer_entropy_normalized": (
            sum(question.answer_entropy_normalized for question in questions) / len(questions)
        ),
        "mean_answer_disagreement": sum(question.answer_disagreement for question in questions) / len(questions),
        "mean_unique_answers": sum(question.unique_answers for question in questions) / len(questions),
        "group_sizes": _lengths(group_sizes),
        "reward": reward_stats,
        "reward_components": {
            name: _statistics([sample.components[name] for sample in samples if name in sample.components])
            for name in component_names
        },
        "compliance_rate": _rate([sample.compliant for sample in samples]),
        "thai_reasoning_rate": _rate([sample.thai_reasoning for sample in samples]),
        "thai_final_answer_rate": _rate([sample.thai_final_answer for sample in samples]),
        "parseable_rate": _rate([sample.parseable for sample in samples]),
        "truncation_rate": _rate([sample.truncated for sample in samples]),
        "completion_chars": _lengths([sample.characters for sample in samples]),
        "completion_tokens": _lengths([sample.tokens for sample in samples]),
    }


def aggregate(calibration: Calibration) -> dict[str, Any]:
    """Return the overall and per-slice calibration aggregates.

    `overall` pools every sample; each `by_*` slice pools the samples of the questions
    carrying that `answer_type`, `difficulty`, `domain` or `task_type`. Group-level rates
    are averaged per question and sample-level rates are pooled over samples, so the two
    are distinguishable in the artifact.
    """
    attributes = {
        "by_answer_type": "answer_type",
        "by_difficulty": "difficulty",
        "by_domain": "domain",
        "by_task_type": "task_type",
    }
    by_qa_id = {question.qa_id: question for question in calibration.questions}
    result: dict[str, Any] = {"overall": _scope_aggregate(calibration.questions, calibration.samples)}
    for scope, attribute in attributes.items():
        groups: dict[str, list[QuestionCalibration]] = {}
        for question in calibration.questions:
            groups.setdefault(getattr(question, attribute), []).append(question)
        result[scope] = {
            name: _scope_aggregate(
                groups[name],
                [
                    sample
                    for sample in calibration.samples
                    if getattr(by_qa_id[sample.qa_id], attribute) == name
                ],
            )
            for name in sorted(groups)
        }
    return result


def _validate_success_window(success_window: Sequence[float]) -> tuple[float, float]:
    if len(success_window) != 2:
        raise ValueError("the success window must hold exactly two bounds")
    low = _require_number("success window minimum", success_window[0])
    high = _require_number("success window maximum", success_window[1])
    if not 0.0 <= low < high <= 1.0:
        raise ValueError(f"the success window must be an increasing pair inside [0, 1], got ({low}, {high})")
    return low, high


def select_pool(
    calibration: Calibration,
    *,
    rows: int = DEFAULT_POOL_ROWS,
    success_window: Sequence[float] = DEFAULT_SUCCESS_WINDOW,
    seed: int = DEFAULT_SEED,
) -> PoolSelection:
    """Freeze a deterministic, stratified RL pool of non-saturated questions.

    A question is eligible when its success rate lies in `success_window` and its group is
    neither all-correct nor all-wrong; all-correct groups are saturated and all-wrong
    groups are set aside for label review. `rows` are allocated across the answer-type x
    difficulty-band x domain strata in proportion to their eligible counts (every stratum
    gets at least one when the pool allows), and rows are drawn inside each stratum by the
    seeded stable rank of `thai_spatial.data.export.frozen_selection`, so the same seed and
    candidates return the same pool whatever order the input arrived in.
    """
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
        raise ValueError(f"the pool must hold at least one row, got {rows!r}")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"the selector seed must be a non-negative integer, got {seed!r}")
    low, high = _validate_success_window(success_window)
    eligible = [
        question
        for question in calibration.questions
        if low <= question.success_rate <= high and not question.all_correct and not question.all_wrong
    ]
    all_wrong = tuple(question for question in calibration.questions if question.all_wrong)
    saturated = tuple(question for question in calibration.questions if question.all_correct)
    eligible_ids = {question.qa_id for question in eligible}
    outside = tuple(
        question
        for question in calibration.questions
        if question.qa_id not in eligible_ids and not question.all_wrong and not question.all_correct
    )
    if len(eligible) < rows:
        raise ValueError(
            f"cannot select {rows} pool rows from {len(eligible)} eligible questions in the success-rate "
            f"window {low}-{high}; widen the window or lower the pool size"
        )
    allocation = allocate_proportional(count_strata(eligible, lambda question: question.stratum), rows)
    selected = select_stratified(
        eligible,
        stratum=lambda question: question.stratum,
        allocation=allocation,
        seed=seed,
        key=lambda question: question.qa_id,
    )
    return PoolSelection(
        questions=tuple(selected),
        allocation=dict(sorted(allocation.items())),
        num_eligible=len(eligible),
        all_wrong=all_wrong,
        saturated=saturated,
        outside_window=outside,
    )


def build_pool_manifest(
    selection: PoolSelection,
    *,
    seed: int,
    requested_rows: int,
    success_window: Sequence[float],
    behaviour_policy_stamp: Mapping[str, Any] | str | None,
    sources: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Return the JSON-safe freeze record of one selected RL pool.

    `sources` names each input file with its path, byte size and SHA-256, so the pool can
    be re-derived and audited; the behaviour-policy stamp records which model, prompt and
    decoding produced the rollouts the pool was calibrated on.
    """
    low, high = _validate_success_window(success_window)
    return {
        "schema_version": POOL_MANIFEST_SCHEMA_VERSION,
        "seed": seed,
        "requested_rows": requested_rows,
        "success_window": [low, high],
        "strata": ["answer_type", "difficulty", "domain"],
        "allocation": dict(selection.allocation),
        "num_eligible": selection.num_eligible,
        "num_selected": len(selection.questions),
        "qa_ids": [question.qa_id for question in selection.questions],
        "behaviour_policy_stamp": behaviour_policy_stamp,
        "sources": {name: dict(source) for name, source in sorted(sources.items())},
        "excluded": {
            "all_wrong": len(selection.all_wrong),
            "saturated": len(selection.saturated),
            "outside_window": len(selection.outside_window),
        },
    }


def _question_row(question: QuestionCalibration) -> dict[str, Any]:
    """The JSON-safe per-question record shared by the calibration artifact and the CSV."""
    return {
        "qa_id": question.qa_id,
        "answer_type": question.answer_type,
        "difficulty": question.difficulty,
        "domain": question.domain,
        "task_type": question.task_type,
        "num_samples": question.num_samples,
        "num_correct": question.num_correct,
        "success_rate": question.success_rate,
        "mixed_reward": question.mixed_reward,
        "zero_variance": question.zero_variance,
        "all_correct": question.all_correct,
        "all_wrong": question.all_wrong,
        "unique_answers": question.unique_answers,
        "answer_entropy_bits": question.answer_entropy_bits,
        "answer_entropy_normalized": question.answer_entropy_normalized,
        "answer_disagreement": question.answer_disagreement,
        "reward_mean": question.reward_mean,
        "reward_std": question.reward_std,
        "reward_p10": question.reward_p10,
        "reward_p50": question.reward_p50,
        "reward_p90": question.reward_p90,
        "reward_min": question.reward_min,
        "reward_max": question.reward_max,
        "compliance_rate": question.compliance_rate,
        "thai_reasoning_rate": question.thai_reasoning_rate,
        "thai_final_answer_rate": question.thai_final_answer_rate,
        "parseable_rate": question.parseable_rate,
        "chars_p50": question.chars_p50,
        "chars_p90": question.chars_p90,
        "chars_max": question.chars_max,
        "tokens_p50": question.tokens_p50,
        "tokens_p90": question.tokens_p90,
        "tokens_max": question.tokens_max,
        "truncation_rate": question.truncation_rate,
    }


def question_rows(calibration: Calibration) -> list[dict[str, Any]]:
    """Return one flat record per calibrated question, sorted by `qa_id`."""
    return [_question_row(question) for question in calibration.questions]


def exclusion_document(
    selection: PoolSelection,
    *,
    behaviour_policy_stamp: Mapping[str, Any] | str | None,
    sources: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Return the label-review list: every all-wrong group and the saturated groups beside it."""
    return {
        "schema_version": POOL_EXCLUSIONS_SCHEMA_VERSION,
        "behaviour_policy_stamp": behaviour_policy_stamp,
        "sources": {name: dict(source) for name, source in sorted(sources.items())},
        "all_wrong": [{**_question_row(question), "flag": "label_review"} for question in selection.all_wrong],
        "saturated": [_question_row(question) for question in selection.saturated],
    }

