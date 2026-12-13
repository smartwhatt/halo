"""Trace-token budget: a token estimator, a tail-preserving trim and a hard drop.

Curation must not depend on the tokenizer extra, so `estimate_tokens` counts
character classes with weights fitted to Qwen3.5's tokenizer on Thai reasoning text.
`resolve_budgeted_trace` keeps the conclusion (the trace's tail) and drops a trace
too far over budget to trim usefully; the final answer is appended and never cut.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

#: Tokens per character, fitted to Qwen/Qwen3.5-4B's tokenizer on 13,935 Thai/English
#: reasoning texts (median absolute error 6 tokens, p90 29). Coefficients are rounded
#: up so the estimate errs above the tokenizer rather than below.
_THAI_TOKENS_PER_CHAR = 0.26
_LATIN_TOKENS_PER_CHAR = 0.17
_DIGIT_TOKENS_PER_CHAR = 1.25
_SPACE_TOKENS_PER_CHAR = 0.33
_OTHER_TOKENS_PER_CHAR = 0.75
_TEXT_TOKENS_OVERHEAD = 2

_THAI_LETTER_RE = re.compile(r"[\u0e01-\u0e4e]")
_THAI_DIGIT_RE = re.compile(r"[\u0e50-\u0e59]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_ASCII_DIGIT_RE = re.compile(r"[0-9]")
_SPACE_RE = re.compile(r"\s")

#: Thai combining marks never start a trimmed segment (they belong to the preceding base).
_THAI_COMBINING = frozenset(
    [chr(code) for code in range(0x0E31, 0x0E3B)]
    + [chr(code) for code in range(0x0E47, 0x0E4F)]
)


@dataclass(frozen=True)
class TraceBudget:
    """The token-equivalent budget a reasoning trace must fit before it enters a row."""

    max_tokens: int = 1600
    hard_max_tokens: int = 3200
    min_kept_tokens: int = 200

    def __post_init__(self) -> None:
        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if not self.min_kept_tokens < self.max_tokens < self.hard_max_tokens:
            raise ValueError("budget must satisfy min_kept_tokens < max_tokens < hard_max_tokens")

    def to_dict(self) -> dict[str, int]:
        """The budget as JSON primitives, for the manifest."""
        return {
            "max_tokens": self.max_tokens,
            "hard_max_tokens": self.hard_max_tokens,
            "min_kept_tokens": self.min_kept_tokens,
        }


@dataclass(frozen=True)
class TraceBudgetResult:
    """One trace's outcome: the text to keep (`None` when dropped) and its token counts."""

    text: str | None
    tokens_before: int
    tokens_after: int | None
    trimmed: bool


def estimate_tokens(text: str) -> int:
    """Estimate `text`'s Qwen3.5 token count from its character classes; never below 1 for text."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    thai = len(_THAI_LETTER_RE.findall(text))
    thai_digits = len(_THAI_DIGIT_RE.findall(text))
    latin = len(_LATIN_LETTER_RE.findall(text))
    digits = thai_digits + len(_ASCII_DIGIT_RE.findall(text))
    spaces = len(_SPACE_RE.findall(text))
    other = max(len(text) - thai - thai_digits - latin - digits - spaces, 0)
    estimate = (
        thai * _THAI_TOKENS_PER_CHAR
        + latin * _LATIN_TOKENS_PER_CHAR
        + digits * _DIGIT_TOKENS_PER_CHAR
        + spaces * _SPACE_TOKENS_PER_CHAR
        + other * _OTHER_TOKENS_PER_CHAR
        + _TEXT_TOKENS_OVERHEAD
    )
    return max(1, math.ceil(estimate))


def resolve_budgeted_trace(trace: str, budget: TraceBudget) -> TraceBudgetResult:
    """Fit `trace` to `budget` by keeping its tail, or drop it when that leaves too little.

    A trace within budget is returned unchanged. A trace over the hard maximum is
    dropped, because trimming it would discard most of the source's reasoning. In
    between, whole trailing lines are kept first; a single over-long line is trimmed
    on a character boundary. A trim that keeps fewer than `min_kept_tokens` is a drop.
    """
    tokens_before = estimate_tokens(trace)
    if tokens_before <= budget.max_tokens:
        return TraceBudgetResult(text=trace, tokens_before=tokens_before, tokens_after=tokens_before, trimmed=False)
    if tokens_before > budget.hard_max_tokens:
        return TraceBudgetResult(text=None, tokens_before=tokens_before, tokens_after=None, trimmed=False)
    trimmed = _trim_tail(trace, budget)
    if trimmed is None:
        return TraceBudgetResult(text=None, tokens_before=tokens_before, tokens_after=None, trimmed=False)
    return TraceBudgetResult(
        text=trimmed, tokens_before=tokens_before, tokens_after=estimate_tokens(trimmed), trimmed=True
    )


def _trim_tail(trace: str, budget: TraceBudget) -> str | None:
    lines = trace.splitlines()
    for start in range(len(lines)):
        candidate = "\n".join(lines[start:]).strip()
        if not candidate:
            continue
        if estimate_tokens(candidate) <= budget.max_tokens:
            if estimate_tokens(candidate) < budget.min_kept_tokens:
                return None
            return candidate
    candidate = _trim_characters(trace, budget)
    if candidate is None or estimate_tokens(candidate) < budget.min_kept_tokens:
        return None
    return candidate


def _trim_characters(text: str, budget: TraceBudget) -> str | None:
    low, high = 0, len(text)
    while low < high:
        middle = (low + high) // 2
        if estimate_tokens(text[middle:]) <= budget.max_tokens:
            high = middle
        else:
            low = middle + 1
    start = low
    while start < len(text) and (text[start].isspace() or text[start] in _THAI_COMBINING):
        start += 1
    candidate = text[start:].strip()
    if not candidate or estimate_tokens(candidate) > budget.max_tokens:
        return None
    return candidate
