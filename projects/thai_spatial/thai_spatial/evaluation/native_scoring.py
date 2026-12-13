"""Score one native-format Muse Glimmer completion: training reward, strict and lenient verdicts.

One completion yields the numbers a run reports: the gated training reward (the same
`score_completion` the project's recipe uses), the strict correctness the benchmark's answer
contract scores, and a lenient correctness that recovers a natural Thai answer for a model that has
not learned the delimited format. All are deterministic and share one extraction.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from thai_spatial.config import load_yaml
from thai_spatial.evaluation.leniency import recover_lenient_answer
from thai_spatial.evaluation.predictions import THAI_CONSISTENCY_MIN_SCORE
from thai_spatial.rewards.combined import (
    score_combined_completion,
    score_combined_correctness,
)
from thai_spatial.rewards.components import (
    RewardConfig,
    score_final_answer_language,
    score_reasoning_language,
)
from thai_spatial.rewards.extraction import ExtractionConfig, extract_final_answer
from thai_spatial.rewards.language import LanguageConfig
from thai_spatial.rewards.normalization import answers_equal
from thai_spatial.schemas import QARecord

#: The evaluation-only extraction: a repeated block and a fallback form are still recovered.
LENIENT_EXTRACTION = ExtractionConfig(require_single=False, fallbacks_compliant=True)

#: The language expectations of the evaluation metric: no minimum reasoning length.
EVAL_LANGUAGE_CONFIG = LanguageConfig(min_chars=0)


@dataclass(frozen=True)
class ScoredCompletion:
    """Every verdict one completion earns, computed from the same text."""

    reward: float
    correct: bool
    compliant: bool
    lenient_correct: bool
    language_score: float
    final_answer_language: float
    extracted: str | None
    lenient_extracted: str | None

    @property
    def thai_consistent(self) -> bool:
        """Whether the reasoning passes the evaluation's Thai-consistency threshold."""
        return self.language_score >= THAI_CONSISTENCY_MIN_SCORE


def load_reward_config(path: str | Path) -> RewardConfig:
    """The gated reward config from a project YAML file."""
    return RewardConfig.from_mapping(load_yaml(path))


def score_text(text: str, qa: QARecord, reward_config: RewardConfig) -> ScoredCompletion:
    """Score one marker-free completion against its QA record."""
    strict = extract_final_answer(text, reward_config.extraction)
    # The validated combined recipe dispatches correctness by source: a rendered row goes through
    # the rendered comparator (a bare direction is accepted for a direction question, an object
    # chain is required for ordering), a real row through the symbolic rule.
    strict_correct = score_combined_correctness(qa, strict) >= 1.0
    lenient = recover_lenient_answer(
        text,
        extract_final_answer(text, LENIENT_EXTRACTION),
        gold=qa.answer_symbolic,
        symbolic_surfaces=qa.symbolic_surfaces or None,
    )
    lenient_correct = strict_correct
    if not lenient_correct and lenient is not None:
        lenient_correct = answers_equal(
            lenient.answer,
            qa.answer_symbolic,
            symbolic_surfaces=qa.symbolic_surfaces or None,
        )
    eval_config = replace(reward_config, language=EVAL_LANGUAGE_CONFIG)
    return ScoredCompletion(
        reward=score_combined_completion(text, qa, reward_config).total,
        correct=strict_correct,
        compliant=strict.compliant,
        lenient_correct=lenient_correct,
        language_score=score_reasoning_language(qa, text, strict, eval_config),
        final_answer_language=score_final_answer_language(strict),
        extracted=strict.text,
        lenient_extracted=lenient.text if lenient is not None else None,
    )
