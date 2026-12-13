"""Thai script scoring for the reasoning trace and for the final answer.

`language_consistency` scores the Thai share of a reasoning trace after configured
English entity names are removed; `answer_language_score` scores one short final
answer, which unlike the trace is Thai or script-neutral but never Latin-only.
Both count Thai and Latin letters only, so digits, punctuation and math symbols do
not dilute a score. The scores are deterministic: ratio thresholds, no model.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any

from .normalization import strip_reasoning_tokens

#: Thai block U+0E01-U+0E5B split into its letters (U+0E01-U+0E4E) and Thai digits.
_THAI_FIRST = 0x0E01
_THAI_LAST = 0x0E5B
_THAI_LETTER_LAST = 0x0E4E
_THAI_DIGIT_FIRST = 0x0E50
_THAI_DIGIT_LAST = 0x0E59

_FORMAT_TOKEN_RE = re.compile(r"\\boxed\b|</?answer>")


@dataclass(frozen=True)
class LanguageConfig:
    """Thresholds for the Thai-language consistency component."""

    min_thai_ratio: float = 0.6
    max_latin_ratio: float = 0.25
    min_chars: int = 20
    allow_entity_latin: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        _require_ratio("min_thai_ratio", self.min_thai_ratio, strictly_positive=True)
        _require_ratio("max_latin_ratio", self.max_latin_ratio, strictly_positive=False)
        if isinstance(self.min_chars, bool) or not isinstance(self.min_chars, int) or self.min_chars < 0:
            raise ValueError("min_chars must be a non-negative integer")
        if not isinstance(self.allow_entity_latin, list):
            raise ValueError("allow_entity_latin must be a list of strings")
        for entity in self.allow_entity_latin:
            if not isinstance(entity, str) or not entity.strip():
                raise ValueError("allow_entity_latin entries must be non-empty strings")
        object.__setattr__(self, "allow_entity_latin", [entity.strip() for entity in self.allow_entity_latin])

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> LanguageConfig:
        """Build from a config mapping; a key this class does not declare raises."""
        if not isinstance(data, Mapping):
            raise ValueError(f"language config must be a mapping, got {type(data).__name__}")
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"language config declares unknown key(s) {unknown}")
        return cls(**dict(data))


def thai_ratio(text: str) -> float:
    """Return the Thai share of all Thai+Latin letters in `text`; 0.0 when it has none."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    thai, latin, _ = _count_scripts(strip_reasoning_tokens(text))
    total = thai + latin
    return thai / total if total else 0.0


def language_consistency(text: str, config: LanguageConfig) -> float:
    """Score how consistently `text` reasons in Thai, in [0, 1].

    Below `min_thai_ratio` the Thai part degrades linearly to 0; above
    `max_latin_ratio` the Latin part degrades linearly to 0; the weaker part wins.
    Text shorter than `min_chars` and text without any counted letter both score 0.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    prepared = _prepare_reasoning(text, config.allow_entity_latin)
    if len(prepared.strip()) < config.min_chars:
        return 0.0
    thai, latin, _ = _count_scripts(prepared)
    total = thai + latin
    if total == 0:
        return 0.0
    thai_share = thai / total
    thai_score = 1.0 if thai_share >= config.min_thai_ratio else thai_share / config.min_thai_ratio
    latin_share = latin / total
    if latin_share <= config.max_latin_ratio:
        latin_score = 1.0
    else:
        latin_score = max(0.0, 1.0 - (latin_share - config.max_latin_ratio) / (1.0 - config.max_latin_ratio))
    return min(thai_score, latin_score)


def answer_language_score(text: str) -> float:
    """Score one short final answer's script: 1.0 Thai or letterless, 0.0 Latin-only.

    Any Thai letter earns full credit, so a legitimate English technical term or
    proper noun inside a Thai answer costs nothing. An answer with no letter at all
    (a count, a number, a math expression) is script-neutral and earns full credit
    too; an answer written entirely in Latin script earns nothing. Empty text earns
    nothing, so the reward never pays for an extraction it cannot use.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    prepared = strip_reasoning_tokens(text)
    if not prepared.strip():
        return 0.0
    thai, latin, _ = _count_scripts(prepared)
    if thai:
        return 1.0
    return 0.0 if latin else 1.0


def _prepare_reasoning(text: str, allow_entity_latin: list[str]) -> str:
    prepared = strip_reasoning_tokens(text)
    prepared = _FORMAT_TOKEN_RE.sub(" ", prepared)
    for entity in sorted((item for item in allow_entity_latin if item), key=len, reverse=True):
        prepared = re.sub(re.escape(entity), " ", prepared, flags=re.IGNORECASE)
    return prepared


def _count_scripts(text: str) -> tuple[int, int, int]:
    thai = 0
    latin = 0
    digits = 0
    for character in text:
        code = ord(character)
        if _THAI_FIRST <= code <= _THAI_LAST:
            if _THAI_DIGIT_FIRST <= code <= _THAI_DIGIT_LAST:
                digits += 1
            elif code <= _THAI_LETTER_LAST:
                thai += 1
        elif "0" <= character <= "9":
            digits += 1
        elif ("a" <= character <= "z") or ("A" <= character <= "Z"):
            latin += 1
    return thai, latin, digits


def _require_ratio(name: str, value: float, *, strictly_positive: bool) -> None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number")
    if strictly_positive:
        if not 0.0 < float(value) <= 1.0:
            raise ValueError(f"{name} must be in (0, 1], got {value}")
    elif not 0.0 <= float(value) < 1.0:
        raise ValueError(f"{name} must be in [0, 1), got {value}")
