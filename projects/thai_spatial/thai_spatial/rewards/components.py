"""Independently configurable reward components and their weights.

Each component is a pure function of the QA record, the completion and the extraction
result: symbolic correctness, Thai reasoning-language consistency, final-answer
compliance, Thai final-answer script, a correctness-gated language bonus and an
optional process-reward hook (off by default). Correctness is gated on a compliant
delimited answer, so an answer that only appears in the reasoning never scores as
correct.
"""

from __future__ import annotations

import importlib
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal

from ..schemas import AnswerType, QARecord
from .answer_matching import match_answer
from .extraction import ExtractionConfig, ExtractionResult
from .language import LanguageConfig, answer_language_score, language_consistency
from .normalization import answers_equal, parse_answer

#: A process-reward hook receives the QA record and the raw completion, returns [0, 1].
ProcessRewardHook = Callable[[QARecord, str], float]

#: Component name to `RewardConfig` weight field, in reporting order.
COMPONENT_WEIGHT_FIELDS: tuple[tuple[str, str], ...] = (
    ("correctness", "correctness_weight"),
    ("reasoning_language", "language_weight"),
    ("answer_compliance", "compliance_weight"),
    ("final_answer_language", "final_answer_language_weight"),
    ("gated_language", "gated_language_weight"),
    ("process_reward", "process_reward_weight"),
)

_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")


@dataclass(frozen=True)
class RewardConfig:
    """Weights and nested settings for the composite reward; non-negative, not all zero."""

    correctness_weight: float = 1.0
    language_weight: float = 0.1
    compliance_weight: float = 0.1
    final_answer_language_weight: float = 0.1
    gated_language_weight: float = 0.0
    process_reward_weight: float = 0.0
    process_reward_hook: str | None = None
    language: LanguageConfig = field(default_factory=LanguageConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    #: How the extracted answer is matched to the gold: the legacy canonical surface policy, or the
    #: question-aware semantic policy (direction phrase, yes/no entailment, label prefix).
    answer_matching: Literal["strict", "semantic"] = "strict"
    #: Pay the language/compliance/final-answer components only when the answer is correct.
    gate_auxiliary_on_correct: bool = False

    def __post_init__(self) -> None:
        for _, weight_field in COMPONENT_WEIGHT_FIELDS:
            object.__setattr__(self, weight_field, _require_weight(weight_field, getattr(self, weight_field)))
        if self.answer_matching not in ("strict", "semantic"):
            raise ValueError(
                f"reward config answer_matching must be 'strict' or 'semantic', got {self.answer_matching!r}"
            )
        if not isinstance(self.gate_auxiliary_on_correct, bool):
            raise ValueError("reward config gate_auxiliary_on_correct must be a boolean")
        if not isinstance(self.language, LanguageConfig):
            raise ValueError("reward config language must be a LanguageConfig")
        if not isinstance(self.extraction, ExtractionConfig):
            raise ValueError("reward config extraction must be an ExtractionConfig")
        if self.process_reward_hook is not None:
            if not isinstance(self.process_reward_hook, str) or not self.process_reward_hook.strip():
                raise ValueError("process_reward_hook must be a dotted callable path or null")
            object.__setattr__(self, "process_reward_hook", self.process_reward_hook.strip())
        if self.weight_total() <= 0.0:
            raise ValueError("at least one reward weight must be positive")

    def weight_total(self) -> float:
        """Return the sum of the configured component weights (the normalizing constant)."""
        return float(sum(getattr(self, weight_field) for _, weight_field in COMPONENT_WEIGHT_FIELDS))

    def normalized_weights(self) -> dict[str, float]:
        """Return each component weight divided by `weight_total`; disabled components stay 0."""
        total = self.weight_total()
        return {name: getattr(self, weight_field) / total for name, weight_field in COMPONENT_WEIGHT_FIELDS}

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> RewardConfig:
        """Build from a config mapping; unknown keys and malformed weights raise `ValueError`."""
        if not isinstance(data, Mapping):
            raise ValueError(f"reward config must be a mapping, got {type(data).__name__}")
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"reward config declares unknown key(s) {unknown}")
        kwargs = dict(data)
        if "language" in kwargs:
            kwargs["language"] = LanguageConfig.from_mapping(kwargs["language"])
        if "extraction" in kwargs:
            kwargs["extraction"] = ExtractionConfig.from_mapping(kwargs["extraction"])
        return cls(**kwargs)


def score_correctness(
    qa: QARecord,
    extraction: ExtractionResult,
    *,
    alias_lookup: Mapping[str, Sequence[str]] | None = None,
    matching: str = "strict",
) -> float:
    """Return 1.0 when the extracted, compliant final answer symbolically matches the gold.

    A non-compliant extraction is never correct, and `alias_lookup` (entity key to
    extra accepted surfaces) only widens LABEL answers. `matching="semantic"` adds the
    question-aware semantic policy of `thai_spatial.rewards.answer_matching`; the
    default keeps the legacy canonical-surface policy.
    """
    if not extraction.compliant or extraction.text is None:
        return 0.0
    if matching == "semantic":
        match = match_answer(
            extraction.text,
            qa,
            alias_lookup=alias_lookup,
            symbolic_surfaces=qa.symbolic_surfaces,
            matching="semantic",
        )
        return 1.0 if match.correct else 0.0
    if matching != "strict":
        raise ValueError(f"answer matching must be 'strict' or 'semantic', got {matching!r}")
    gold = qa.answer_symbolic
    symbolic_surfaces = qa.symbolic_surfaces
    predicted = parse_answer(
        extraction.text,
        gold.type,
        aliases=_label_aliases(qa, alias_lookup),
        symbolic_surfaces=symbolic_surfaces,
    )
    return 1.0 if answers_equal(predicted, gold, symbolic_surfaces=symbolic_surfaces) else 0.0


def score_reasoning_language(
    qa: QARecord,
    completion: str,
    extraction: ExtractionResult,
    config: RewardConfig,
) -> float:
    """Return the Thai consistency of the reasoning text, with the final-answer region removed."""
    reasoning = _reasoning_text(completion, extraction, config.extraction)
    entity_latin = _latin_entities(qa)
    if not entity_latin:
        return language_consistency(reasoning, config.language)
    language_config = replace(
        config.language,
        allow_entity_latin=[*config.language.allow_entity_latin, *entity_latin],
    )
    return language_consistency(reasoning, language_config)


def score_answer_compliance(extraction: ExtractionResult) -> float:
    """Return 1.0 when the final answer was a single well-formed delimited block, else 0."""
    return 1.0 if extraction.compliant else 0.0


def score_final_answer_language(extraction: ExtractionResult) -> float:
    """Return 1.0 when the compliant final answer is Thai or script-neutral, else 0.0.

    A Latin-only answer loses the bonus even when its symbolic content is correct;
    an answer with no letter at all (a count, a number) keeps it. A non-compliant
    extraction scores 0, so the bonus never pays for an answer the reward cannot use.
    """
    if not extraction.compliant or extraction.text is None:
        return 0.0
    return answer_language_score(extraction.text)


def gated_language_bonus(correct: bool, language_score: float, config: RewardConfig) -> float:
    """Return the weighted language contribution, paid only when the answer is correct."""
    if not correct:
        return 0.0
    return config.gated_language_weight * min(1.0, max(0.0, language_score))


def score_process_reward(
    qa: QARecord,
    completion: str,
    config: RewardConfig,
    process_reward: ProcessRewardHook | None = None,
) -> float:
    """Return the optional process reward in [0, 1]; 0.0 when its weight is disabled.

    A positive weight with no callable and no resolvable `process_reward_hook` raises,
    as does a hook that returns a value outside [0, 1].
    """
    if config.process_reward_weight <= 0.0:
        return 0.0
    hook = process_reward
    if hook is None and config.process_reward_hook is not None:
        hook = resolve_process_reward(config.process_reward_hook)
    if hook is None:
        raise ValueError("process_reward_weight is positive but no process reward hook is configured")
    value = hook(qa, completion)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"process reward hook returned {type(value).__name__}, expected a number")
    score = float(value)
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"process reward hook returned {score}, expected a value in [0, 1]")
    return score


def resolve_process_reward(path: str) -> ProcessRewardHook:
    """Resolve a "package.module:function" (or dotted) callable path; a bad path raises."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError("process reward hook path must be a non-empty string")
    module_name, separator, attribute = path.strip().partition(":")
    if not separator:
        module_name, _, attribute = path.strip().rpartition(".")
    if not module_name or not attribute:
        raise ValueError(f"process reward hook path {path!r} is not 'module:function' or 'module.function'")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ValueError(f"process reward hook module {module_name!r} cannot be imported: {exc}") from exc
    hook = getattr(module, attribute, None)
    if not callable(hook):
        raise ValueError(f"process reward hook {path!r} does not name a callable")
    return hook


def _label_aliases(qa: QARecord, alias_lookup: Mapping[str, Sequence[str]] | None) -> list[str] | None:
    gold = qa.answer_symbolic
    try:
        gold_type = AnswerType(gold.type)
    except (TypeError, ValueError):
        return None
    if gold_type is not AnswerType.LABEL:
        return None
    aliases: list[str] = []
    for candidate in (gold.label_th, *qa.answer_aliases_th, gold.value, qa.answer_th):
        if isinstance(candidate, str) and candidate.strip():
            aliases.append(candidate)
    if alias_lookup:
        for key in (gold.value, gold.label_th):
            if isinstance(key, str):
                for alias in alias_lookup.get(key, ()):
                    if isinstance(alias, str) and alias.strip():
                        aliases.append(alias)
    return aliases or None


def _latin_entities(qa: QARecord) -> list[str]:
    candidates: list[object] = list(qa.required_objects)
    gold = qa.answer_symbolic
    try:
        gold_type = AnswerType(gold.type)
    except (TypeError, ValueError):
        gold_type = None
    if gold_type is AnswerType.LABEL:
        candidates.append(gold.value)
    entities: list[str] = []
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip() and _LATIN_LETTER_RE.search(candidate):
            entities.append(candidate.strip())
    return entities


def _reasoning_text(completion: str, extraction: ExtractionResult, extraction_config: ExtractionConfig) -> str:
    reasoning = completion
    if extraction.raw:
        position = reasoning.rfind(extraction.raw)
        if position != -1:
            reasoning = reasoning[:position] + "\n" + reasoning[position + len(extraction.raw) :]
    for delimiter in extraction_config.delimiters:
        reasoning = reasoning.replace(delimiter, " ")
    return reasoning.replace("\\boxed", " ")


def _require_weight(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    weight = float(value)
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value}")
    return weight
