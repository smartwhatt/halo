"""Rejection tests for one curated Thai reasoning or replay row.

Every test returns a `Rejection` or `None`; `find_reasoning_rejection` and
`find_replay_rejection` apply the tests in a fixed order so each rejected source
row is counted under exactly one reason. Nothing is repaired here: a source's own
trace and final answer either pass or the row is refused.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import StrEnum

from thai_spatial.data.curation.answers import is_final_answer
from thai_spatial.data.curation.language import (
    char_ngrams,
    comparison_text,
    extract_numbers,
    is_clause_cut,
    ngram_containment,
    normalize_surface,
)
from thai_spatial.rewards.extraction import ExtractionConfig
from thai_spatial.rewards.language import thai_ratio

#: An answer statement a trace states explicitly, e.g. "คำตอบสุดท้าย: 5".
_EXPLICIT_ANSWER_RE = re.compile(
    r"(?:คำตอบสุดท้าย|คำตอบ)\s*(?:คือ|:|：|ว่า)?\s*([^\n]{1,60})"
)

#: Assistant turns that refuse the request instead of answering it.
_REFUSAL_RE = re.compile(
    r"^(?:ขออภัย|ขอโทษ|ฉันไม่สามารถ|ผมไม่สามารถ|ดิฉันไม่สามารถ|ในฐานะ(?:\s*(?:AI|เอไอ|ผู้ช่วย|โมเดล))?)"
)

#: Chat or thinking control tokens that mark a serialization defect, not natural text.
_CONTROL_TOKEN_RE = re.compile(r"<\|[A-Za-z0-9_]+\|>")

#: A serialized transcript's role labels leaking into the assistant content.
_ROLE_LEAK_RE = re.compile(r"(?:^|\n)\s*(?:ผู้ใช้|ผู้ช่วย|user|assistant)\s*[\":：]")

_THAI_LETTER_RE = re.compile(r"[\u0e01-\u0e4e]")
_DIGIT_RE = re.compile(r"[0-9\u0e50-\u0e59]")

#: A Thai question or task cue. A prompt with none of these is a fragment, not a question.
_QUESTION_CUE_RE = re.compile(
    r"(?:หรือไม่|หรือเปล่า|ไหม|เท่า(?:ไร|ใด|ไหร่)|กี่|อะไร|ใคร|ที่ไหน|อย่างไร|ทำไม|เพราะเหตุใด|ข้อใด|แบบใด|"
    r"จง|คำนวณ|เลือก|พิจารณา|อธิบาย|เขียน|สร้าง|ระบุ|หาค่า|หาคำตอบ|จงหา|เป็นจริง|สอดคล้อง|ถูกต้องหรือ|ใช่หรือ|\?)"
)

#: English AutoIF-style constraint wrappers; a reasoning prompt carrying these is an instruction task.
_ENGLISH_INSTRUCTION_RE = re.compile(
    r"(?i)\b(?:ensure|provide|answer|respond|write|include|requirement|constraint|question|task|must|should|"
    r"following|sentences?|paragraph|words?|response|format|conclude)\b"
)

#: A Thai boolean or multiple-choice answer: short by nature and grounded in the reasoning.
_GROUNDED_ANSWER_RE = re.compile(
    r"^(?:ใช่|ไม่ใช่|ไม่|ได้|ไม่ได้|จริง|เท็จ|ถูก|ผิด|ถูกต้อง|ไม่ถูกต้อง|สามารถ|ไม่สามารถ|บอกไม่ได้|"
    r"ไม่สามารถบอกได้|[A-Ea-e]|[ivxIVX]{1,4})$"
)

#: Evidence that a trace computes rather than chats.
_COMPUTATION_CUE_RE = re.compile(r"(?:=|×|÷|\\frac|ขั้นตอน|คำนวณ|ดังนั้น|เท่ากับ)")


class Rejection(StrEnum):
    """Why one source row was left out of the mixture; the manifest counts these."""

    MISSING_FIELD = "missing_field"
    SOURCE_MALFORMED = "source_malformed"
    UPSTREAM_NOT_ALLOWED = "upstream_not_allowed"
    QUESTION_TOO_LONG = "question_too_long"
    QUESTION_TOO_SHORT = "question_too_short"
    QUESTION_NOT_THAI = "question_not_thai"
    QUESTION_NOT_A_QUESTION = "question_not_a_question"
    QUESTION_HAS_INSTRUCTIONS = "question_has_instructions"
    TRACE_NOT_THAI = "trace_not_thai"
    TRACE_TOO_SHORT = "trace_too_short"
    TRACE_TRUNCATED = "trace_truncated"
    TRACE_REPETITIVE = "trace_repetitive"
    TRACE_NOT_REASONING = "trace_not_reasoning"
    QUESTION_RESTATED = "question_restated"
    NO_FINAL_ANSWER = "no_final_answer"
    ANSWER_TOO_LONG = "answer_too_long"
    ANSWER_NOT_FINAL = "answer_not_final"
    ANSWER_NOT_THAI = "answer_not_thai"
    ANSWER_TOO_SHORT = "answer_too_short"
    ANSWER_TRUNCATED = "answer_truncated"
    ANSWER_RESTATES_QUESTION = "answer_restates_question"
    ANSWER_NOT_GROUNDED = "answer_not_grounded"
    REFUSAL = "refusal"
    DELIMITER_IN_SOURCE = "delimiter_in_source"
    ANSWER_NOT_IN_TRACE = "answer_not_in_trace"
    ANSWER_CONTRADICTS_TRACE = "answer_contradicts_trace"
    TRACE_OVER_BUDGET = "trace_over_budget"
    DUPLICATE_EXACT = "duplicate_exact"
    DUPLICATE_NORMALIZED = "duplicate_normalized"
    DUPLICATE_NEAR = "duplicate_near"
    BENCHMARK_EXACT = "benchmark_exact"
    BENCHMARK_NORMALIZED = "benchmark_normalized"
    BENCHMARK_NEAR = "benchmark_near"
    BENCHMARK_PROVENANCE = "benchmark_provenance"


@dataclass(frozen=True)
class FilterConfig:
    """Thresholds every rejection test reads; one run records them in its manifest."""

    min_question_thai_ratio: float = 0.5
    min_trace_thai_ratio: float = 0.6
    min_trace_chars: int = 120
    min_question_chars: int = 30
    max_question_chars: int = 2000
    max_question_containment: float = 0.5
    repetition_window_chars: int = 120
    max_repetition_occurrences: int = 1
    min_replay_assistant_chars: int = 40
    max_replay_assistant_chars: int = 4000

    def __post_init__(self) -> None:
        for name in ("min_question_thai_ratio", "min_trace_thai_ratio", "max_question_containment"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float) or not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be a number in [0, 1]")
        for name in (
            "min_trace_chars",
            "min_question_chars",
            "max_question_chars",
            "repetition_window_chars",
            "max_repetition_occurrences",
            "min_replay_assistant_chars",
            "max_replay_assistant_chars",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.min_replay_assistant_chars >= self.max_replay_assistant_chars:
            raise ValueError("min_replay_assistant_chars must be below max_replay_assistant_chars")


def is_truncated_draft(text: str) -> bool:
    """Whether `text` visibly stops mid-clause: a cut delimiter, unfinished bold/math or a conjunction."""
    stripped = text.rstrip()
    if not stripped:
        return True
    if stripped[-1] in ":：,，(（[;；":
        return True
    if stripped.endswith(("...", "…", "\\")):
        return True
    if is_clause_cut(stripped):
        return True
    return bool(stripped.count("**") % 2 or stripped.count("$$") % 2)


def is_repetitive(text: str, config: FilterConfig) -> bool:
    """Whether a substantial line or a `repetition_window_chars` window repeats beyond the limit.

    A 120-character window repeating is already a degenerate loop: normal Thai
    reasoning restates a word, not a whole passage.
    """
    lines = [normalize_surface(line) for line in text.splitlines() if len(line.strip()) >= 40]
    if any(count >= 3 for count in _counts(lines)):
        return True
    windows = char_ngrams(text, config.repetition_window_chars)
    return bool(windows) and max(windows.values()) > config.max_repetition_occurrences


def is_question_restated(trace: str, question: str, config: FilterConfig) -> bool:
    """Whether most of the trace's character n-grams are copied from the question."""
    return ngram_containment(trace, question) > config.max_question_containment


def find_missing_rejection(question: str | None, text: str | None) -> Rejection | None:
    """`MISSING_FIELD` when the question or the required text is absent."""
    if question is None or not question.strip():
        return Rejection.MISSING_FIELD
    if text is None or not text.strip():
        return Rejection.MISSING_FIELD
    return None


def find_question_rejection(question: str, config: FilterConfig) -> Rejection | None:
    """Length, Thai share and question form checks for a user prompt the mixture cannot carry."""
    if len(question) > config.max_question_chars:
        return Rejection.QUESTION_TOO_LONG
    if len(question.strip()) < config.min_question_chars:
        return Rejection.QUESTION_TOO_SHORT
    if thai_ratio(question) < config.min_question_thai_ratio:
        return Rejection.QUESTION_NOT_THAI
    if not _QUESTION_CUE_RE.search(question):
        return Rejection.QUESTION_NOT_A_QUESTION
    return None


def find_instruction_question_rejection(question: str) -> Rejection | None:
    """`QUESTION_HAS_INSTRUCTIONS` when the prompt is an English-constrained instruction task."""
    if _ENGLISH_INSTRUCTION_RE.search(question):
        return Rejection.QUESTION_HAS_INSTRUCTIONS
    return None


def find_grounded_answer_rejection(answer: str) -> Rejection | None:
    """`ANSWER_NOT_GROUNDED` unless a chat answer states a number, a boolean or a choice label."""
    text = answer.strip().rstrip(".。!")
    if _DIGIT_RE.search(text):
        return None
    if _GROUNDED_ANSWER_RE.fullmatch(text):
        return None
    return Rejection.ANSWER_NOT_GROUNDED


def find_trace_rejection(trace: str, config: FilterConfig) -> Rejection | None:
    """`TRACE_TOO_SHORT`, `TRACE_NOT_THAI`, `TRACE_TRUNCATED` or `TRACE_REPETITIVE`."""
    if len(trace) < config.min_trace_chars:
        return Rejection.TRACE_TOO_SHORT
    if thai_ratio(trace) < config.min_trace_thai_ratio:
        return Rejection.TRACE_NOT_THAI
    if is_truncated_draft(trace):
        return Rejection.TRACE_TRUNCATED
    if is_repetitive(trace, config):
        return Rejection.TRACE_REPETITIVE
    return None


def find_answer_rejection(
    question: str, answer: str | None, config: FilterConfig, extraction: ExtractionConfig
) -> Rejection | None:
    """`NO_FINAL_ANSWER`, `ANSWER_TOO_LONG`, `ANSWER_NOT_FINAL`, `ANSWER_RESTATES_QUESTION` or a delimiter."""
    if answer is None or not answer.strip():
        return Rejection.NO_FINAL_ANSWER
    if len(answer) > extraction.max_answer_chars:
        return Rejection.ANSWER_TOO_LONG
    if not is_final_answer(answer, extraction.max_answer_chars):
        return Rejection.ANSWER_NOT_FINAL
    for delimiter in extraction.delimiters:
        if delimiter in answer:
            return Rejection.DELIMITER_IN_SOURCE
    answer_text = comparison_text(answer)
    if answer_text and answer_text == comparison_text(question):
        return Rejection.ANSWER_RESTATES_QUESTION
    if len(answer) > 40 and answer_text and answer_text in comparison_text(question):
        return Rejection.ANSWER_RESTATES_QUESTION
    return None


def find_consistency_rejection(trace: str, answer: str) -> Rejection | None:
    """`ANSWER_NOT_IN_TRACE` or `ANSWER_CONTRADICTS_TRACE` against the trace's own numbers.

    A numeric answer must be stated (or be a rounding of a stated value) in the trace;
    a trace that states an explicit final answer with different numbers contradicts it.
    A non-numeric answer cannot be checked for omission deterministically, so only an
    explicit contradiction rejects it.
    """
    answer_numbers = extract_numbers(answer)
    trace_numbers = extract_numbers(trace)
    derived = {
        value
        for value in answer_numbers
        if value in trace_numbers or any(_is_rounded(value, stated) for stated in trace_numbers)
    }
    if answer_numbers and not derived:
        return Rejection.ANSWER_NOT_IN_TRACE
    contradiction = _explicit_trace_answer_numbers(trace)
    if contradiction and answer_numbers and not (contradiction & derived):
        return Rejection.ANSWER_CONTRADICTS_TRACE
    return None


def find_reasoning_rejection(
    question: str | None,
    trace: str | None,
    answer: str | None,
    config: FilterConfig,
    extraction: ExtractionConfig,
    *,
    grounded_answer: bool = False,
) -> Rejection | None:
    """The first reason a reasoning row is refused, or `None` when it passes every test.

    `grounded_answer` applies the stricter rule for a source whose answer was split off
    a chat turn's last line: such an answer must state a number, a boolean or a choice
    label, and its trace must contain a computation cue, so plain chat cannot pass as
    reasoning and a constraint phrase cannot pass as a final answer.
    """
    if question is None or not question.strip():
        return Rejection.MISSING_FIELD
    if answer is None or not answer.strip():
        return Rejection.NO_FINAL_ANSWER
    if trace is None or not trace.strip():
        return Rejection.TRACE_TOO_SHORT
    for rejection in (
        find_question_rejection(question, config),
        find_instruction_question_rejection(question),
        find_trace_rejection(trace, config),
        find_answer_rejection(question, answer, config, extraction),
    ):
        if rejection is not None:
            return rejection
    if grounded_answer:
        for rejection in (find_grounded_answer_rejection(answer), _find_reasoning_cue_rejection(trace)):
            if rejection is not None:
                return rejection
    for rejection in (find_consistency_rejection(trace, answer),):
        if rejection is not None:
            return rejection
    if is_question_restated(trace, question, config):
        return Rejection.QUESTION_RESTATED
    return None


def _find_reasoning_cue_rejection(trace: str) -> Rejection | None:
    if _COMPUTATION_CUE_RE.search(trace):
        return None
    return Rejection.TRACE_NOT_REASONING


def find_replay_rejection(
    question: str | None,
    assistant: str | None,
    config: FilterConfig,
    extraction: ExtractionConfig,
) -> Rejection | None:
    """The first reason an instruction-replay row is refused, or `None` when it passes."""
    missing = find_missing_rejection(question, assistant)
    if missing is not None:
        return missing
    assert question is not None and assistant is not None
    question_rejection = find_question_rejection(question, config)
    if question_rejection is not None:
        return question_rejection
    if _CONTROL_TOKEN_RE.search(assistant) or _ROLE_LEAK_RE.search(assistant):
        return Rejection.SOURCE_MALFORMED
    for delimiter in extraction.delimiters:
        if delimiter in assistant:
            return Rejection.DELIMITER_IN_SOURCE
    if len(assistant) < config.min_replay_assistant_chars:
        return Rejection.ANSWER_TOO_SHORT
    if len(assistant) > config.max_replay_assistant_chars:
        return Rejection.ANSWER_TOO_LONG
    if thai_ratio(assistant) < config.min_trace_thai_ratio:
        return Rejection.ANSWER_NOT_THAI
    if _REFUSAL_RE.match(assistant.strip()):
        return Rejection.REFUSAL
    if len(_THAI_LETTER_RE.findall(assistant)) < 2:
        return Rejection.ANSWER_NOT_THAI
    stripped = assistant.rstrip()
    if stripped.endswith((":", "：", "...", "…")) or stripped.count("**") % 2:
        return Rejection.ANSWER_TRUNCATED
    return None


def _counts(values: list[str]) -> list[int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return list(counts.values())


def _is_rounded(answer_value: str, trace_value: str) -> bool:
    try:
        answer = float(answer_value)
        stated = float(trace_value)
    except ValueError:
        return False
    return any(abs(answer - rounded) < 1e-9 for rounded in (round(stated), math.floor(stated), math.ceil(stated)))


def _explicit_trace_answer_numbers(trace: str) -> set[str]:
    matches = list(_EXPLICIT_ANSWER_RE.finditer(trace))
    if not matches:
        return set()
    return extract_numbers(matches[-1].group(1))
