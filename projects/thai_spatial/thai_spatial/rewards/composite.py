"""Composite verifiable reward: one completion, one QA record, one breakdown.

`score_completion` extracts the final answer, scores every enabled component and
returns the weighted total in [0, 1] together with the per-component scores and the
normalized weights. Weights are normalized by their positive sum, so a perfect
completion always scores exactly 1.0 and every weight stays independently tunable.
Correctness is paid only for a compliant delimited answer, and the final-answer
language component pays only for a compliant answer written in Thai (or with no
letter at all). The function never raises on a malformed completion and never pays
for an empty one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..schemas import QARecord
from .components import (
    ProcessRewardHook,
    RewardConfig,
    gated_language_bonus,
    score_answer_compliance,
    score_correctness,
    score_final_answer_language,
    score_process_reward,
    score_reasoning_language,
)
from .extraction import extract_final_answer

_EMPTY_COMPLETION_ISSUE = "empty_completion"


@dataclass(frozen=True)
class RewardBreakdown:
    """One completion's reward: total, per-component scores and weights, and diagnostics."""

    total: float
    components: dict[str, float]
    weights: dict[str, float]
    correct: bool
    compliant: bool
    language_score: float
    extracted: str | None
    issues: list[str]


def score_completion(
    completion: str,
    qa: QARecord,
    config: RewardConfig,
    *,
    alias_lookup: Mapping[str, Sequence[str]] | None = None,
    process_reward: ProcessRewardHook | None = None,
) -> RewardBreakdown:
    """Score one completion against one QA record; deterministic and total on bad text."""
    if not isinstance(completion, str):
        raise TypeError(f"completion must be a string, got {type(completion).__name__}")
    weights = config.normalized_weights()
    active_weights = {name: weight for name, weight in weights.items() if weight > 0.0}
    if not completion.strip():
        return RewardBreakdown(
            total=0.0,
            components={name: 0.0 for name in active_weights},
            weights=active_weights,
            correct=False,
            compliant=False,
            language_score=0.0,
            extracted=None,
            issues=[_EMPTY_COMPLETION_ISSUE],
        )
    extraction = extract_final_answer(completion, config.extraction)
    correct_score = score_correctness(
        qa, extraction, alias_lookup=alias_lookup, matching=config.answer_matching
    )
    compliance_score = score_answer_compliance(extraction)
    final_answer_language_score = score_final_answer_language(extraction)
    language_score = score_reasoning_language(qa, completion, extraction, config)
    process_score = score_process_reward(qa, completion, config, process_reward)
    correct = correct_score >= 1.0
    # Gated auxiliary components pay nothing on a wrong answer: an ungated auxiliary term creates a
    # positive reward for a wrong but well-formatted completion, which rank-based advantages turn into
    # a positive gradient on the wrong answer itself.
    auxiliary_gate = 0.0 if config.gate_auxiliary_on_correct and not correct else 1.0
    language_component = language_score * auxiliary_gate
    compliance_component = compliance_score * auxiliary_gate
    final_answer_component = final_answer_language_score * auxiliary_gate
    weighted_total = (
        correct_score * config.correctness_weight
        + language_component * config.language_weight
        + compliance_component * config.compliance_weight
        + final_answer_component * config.final_answer_language_weight
        + gated_language_bonus(correct, language_score, config)
        + process_score * config.process_reward_weight
    )
    components = {
        "correctness": correct_score,
        "reasoning_language": language_component,
        "answer_compliance": compliance_component,
        "final_answer_language": final_answer_component,
        "gated_language": language_score if correct else 0.0,
        "process_reward": process_score,
    }
    total = min(1.0, max(0.0, weighted_total / config.weight_total()))
    return RewardBreakdown(
        total=total,
        components={name: components[name] for name in active_weights},
        weights=active_weights,
        correct=correct,
        compliant=compliance_score >= 1.0,
        language_score=language_score,
        extracted=extraction.text,
        issues=list(extraction.issues),
    )
