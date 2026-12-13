"""Final-answer extraction from one completion, with configurable delimiters.

The reward only trusts a clearly delimited final answer: the last complete, non-empty
block between the configured delimiters (default `<answer>`/`</answer>`) is the answer,
and a malformed block is never repaired by scanning the reasoning text. `\\boxed{...}`
and Thai line prefixes ("คำตอบ:", "คำตอบสุดท้าย:") stay available as diagnostic
fallbacks but are reported as non-compliant, so the reward never pays for them.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import Any

from .normalization import clean_surface, strip_reasoning_tokens

#: Optional format fallbacks; both are extracted but always reported non-compliant.
_BOXED_MARKER = "\\boxed{"

#: "คำตอบ:" / "คำตอบสุดท้าย:" at the start of a line, optionally bold and with "คือ".
_THAI_LINE_PREFIX_RE = re.compile(
    r"(?m)(?:^|\n)[ \t]*(?:\*\*|__)?[ \t]*(?:คำตอบ|คําตอบ)(?:สุดท้าย)?[ \t]*"
    r"(?:คือ)?[ \t]*(?:\*\*|__)?[ \t]*[:：][ \t]*(?:\*\*|__)?[ \t]*([^\n]*)"
)


@dataclass(frozen=True)
class ExtractionConfig:
    """Delimiter and strictness settings for one extraction policy."""

    delimiters: tuple[str, str] = ("<answer>", "</answer>")
    require_single: bool = True
    max_answer_chars: int = 120
    allow_fallbacks: bool = True
    #: Whether a fallback form (\boxed{}, "คำตอบ:") counts as compliant. Off for
    #: training reward (the SFT target is the delimited block); on for evaluation,
    #: where a base model answering naturally must not score zero for formatting.
    fallbacks_compliant: bool = False

    def __post_init__(self) -> None:
        start, end = self.delimiters
        if not isinstance(start, str) or not isinstance(end, str) or not start or not end:
            raise ValueError("delimiters must be two non-empty strings")
        if start == end or start in end or end in start:
            raise ValueError("delimiters must be distinct and must not contain one another")
        if not isinstance(self.require_single, bool):
            raise ValueError("require_single must be a boolean")
        if not isinstance(self.allow_fallbacks, bool):
            raise ValueError("allow_fallbacks must be a boolean")
        if not isinstance(self.fallbacks_compliant, bool):
            raise ValueError("fallbacks_compliant must be a boolean")
        if isinstance(self.max_answer_chars, bool) or not isinstance(self.max_answer_chars, int):
            raise ValueError("max_answer_chars must be an integer")
        if self.max_answer_chars < 1:
            raise ValueError("max_answer_chars must be positive")
        object.__setattr__(self, "delimiters", (start, end))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ExtractionConfig:
        """Build from a config mapping; a key this class does not declare raises."""
        if not isinstance(data, Mapping):
            raise ValueError(f"extraction config must be a mapping, got {type(data).__name__}")
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"extraction config declares unknown key(s) {unknown}")
        kwargs = dict(data)
        if "delimiters" in kwargs:
            delimiters = kwargs["delimiters"]
            if not isinstance(delimiters, Sequence) or isinstance(delimiters, str) or len(delimiters) != 2:
                raise ValueError("extraction.delimiters must be a two-element list or tuple")
            kwargs["delimiters"] = tuple(delimiters)
        return cls(**kwargs)


@dataclass(frozen=True)
class ExtractionResult:
    """The final-answer region of one completion and whether it was formatted correctly.

    `raw` is the matched region exactly as it appeared (empty when no delimiter region
    was found); language scoring removes it from the reasoning it measures.
    """

    text: str | None
    raw: str
    compliant: bool
    issues: list[str] = field(default_factory=list)


def extract_final_answer(completion: str, config: ExtractionConfig) -> ExtractionResult:
    """Extract the final answer from `completion` under `config`; never raises on bad text.

    The last complete, non-empty configured block wins. An unclosed, nested, empty or
    too-long block, and any duplicate block when `require_single` is true, set
    `compliant` false; only `require_single: false` keeps the last complete block as
    `text` for diagnostics. A delimited answer that exists but is malformed is never
    replaced by an answer found in the reasoning body.
    """
    if not isinstance(completion, str):
        raise TypeError(f"completion must be a string, got {type(completion).__name__}")
    text = strip_reasoning_tokens(completion)
    start, end = config.delimiters
    blocks, unclosed, nested = _scan_blocks(text, start, end)
    if nested:
        return ExtractionResult(text=None, raw="", compliant=False, issues=["nested_answer"])
    if unclosed is not None:
        return ExtractionResult(
            text=None,
            raw=text[unclosed + len(start) :],
            compliant=False,
            issues=["unclosed_answer"],
        )
    if not blocks:
        if end in text:
            return ExtractionResult(text=None, raw="", compliant=False, issues=["orphan_end_delimiter"])
        return _extract_fallback(text, config)
    return _resolve_blocks(text, blocks, start, end, config)


def _resolve_blocks(
    text: str,
    blocks: list[tuple[int, int]],
    start: str,
    end: str,
    config: ExtractionConfig,
) -> ExtractionResult:
    raw_contents = [text[open_index + len(start) : close_index] for open_index, close_index in blocks]
    cleaned = [clean_surface(raw_content) for raw_content in raw_contents]
    issues: list[str] = []
    if any(not content for content in cleaned):
        issues.append("empty_answer")
    non_empty = [(content, raw) for content, raw in zip(cleaned, raw_contents, strict=True) if content]
    answer: str | None = None
    raw = ""
    if non_empty:
        raw = non_empty[-1][1]
        if len(blocks) > 1:
            issues.append("multiple_answers")
            if not config.require_single:
                answer = non_empty[-1][0]
        else:
            answer = non_empty[0][0]
    if answer is not None and len(answer) > config.max_answer_chars:
        issues.append("answer_too_long")
        answer = None
    return ExtractionResult(text=answer, raw=raw, compliant=answer is not None and not issues, issues=issues)


def _extract_fallback(text: str, config: ExtractionConfig) -> ExtractionResult:
    if not config.allow_fallbacks:
        return ExtractionResult(text=None, raw="", compliant=False, issues=["no_answer"])
    candidates: list[tuple[int, str, str | None]] = []
    boxed = _find_boxed(text)
    if boxed is not None:
        candidates.append((boxed[0], "boxed", boxed[1]))
    thai_prefix = _find_thai_prefix(text)
    if thai_prefix is not None:
        candidates.append((thai_prefix[0], "thai_prefix", thai_prefix[1]))
    if not candidates:
        return ExtractionResult(text=None, raw="", compliant=False, issues=["no_answer"])
    _, kind, raw_content = max(candidates, key=lambda candidate: candidate[0])
    if kind == "boxed" and raw_content is None:
        return ExtractionResult(text=None, raw="", compliant=False, issues=["unclosed_boxed"])
    raw_text = raw_content if raw_content is not None else ""
    answer = clean_surface(raw_text)
    issues = [f"fallback_{kind}"]
    if not answer:
        issues.append("empty_answer")
        return ExtractionResult(text=None, raw="", compliant=False, issues=issues)
    if len(answer) > config.max_answer_chars:
        issues.append("answer_too_long")
        return ExtractionResult(text=None, raw=raw_text, compliant=False, issues=issues)
    return ExtractionResult(text=answer, raw=raw_text, compliant=config.fallbacks_compliant, issues=issues)


def _scan_blocks(text: str, start: str, end: str) -> tuple[list[tuple[int, int]], int | None, bool]:
    blocks: list[tuple[int, int]] = []
    unclosed: int | None = None
    nested = False
    position = 0
    while True:
        open_index = text.find(start, position)
        if open_index == -1:
            return blocks, unclosed, nested
        close_index = text.find(end, open_index + len(start))
        if close_index == -1:
            unclosed = open_index
            return blocks, unclosed, nested
        if text.find(start, open_index + len(start), close_index) != -1:
            nested = True
        blocks.append((open_index, close_index))
        position = close_index + len(end)


def _find_boxed(text: str) -> tuple[int, str | None] | None:
    position = text.rfind(_BOXED_MARKER)
    if position == -1:
        return None
    depth = 0
    for index in range(position + len(_BOXED_MARKER) - 1, len(text)):
        character = text[index]
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return position, text[position + len(_BOXED_MARKER) : index]
    return position, None


def _find_thai_prefix(text: str) -> tuple[int, str] | None:
    last: re.Match[str] | None = None
    for match in _THAI_LINE_PREFIX_RE.finditer(text):
        last = match
    if last is None:
        return None
    return last.start(1), last.group(1)
