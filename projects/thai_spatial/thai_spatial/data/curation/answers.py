"""Final-answer extraction, row rendering and the reward parser's format contract.

A reasoning row ends with exactly one delimited answer block, rendered with the
same delimiters `configs/rl/rewards.yaml` gives the reward parser, so a trained
model can be scored by that parser unchanged. Extraction takes the source's own
final answer (a `\\boxed{}` value, a marked line, or a chat answer's last line).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from thai_spatial.data.curation.language import is_clause_cut
from thai_spatial.rewards.extraction import ExtractionConfig, extract_final_answer
from thai_spatial.rewards.normalization import clean_surface

#: Answer styles a source declares: a separate solution text with markers, or a chat answer's last line.
ANSWER_STYLE_MARKERS = "markers"
ANSWER_STYLE_FINAL_LINE = "final_line"

_BOXED_MARKER = "\\boxed{"

#: A final-answer section heading at the start of a line, e.g. `## คำตอบสุดท้าย` or `**คำตอบ: ไม่**`.
_SECTION_MARKERS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?m)^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*|__)?[ \t]*(?:คำตอบสุดท้าย|คำตอบ|ผลลัพธ์)(?:ที่ถูกต้อง|ที่ถูก)?"
        r"[ \t]*(?:\*\*|__)?[ \t]*(?:คือ|ว่า)?[ \t]*[:：]?[ \t]*(?:\*\*|__)?[ \t]*"
    ),
    re.compile(
        r"(?mi)^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*|__)?[ \t]*(?:final answer|answer)"
        r"[ \t]*(?:\*\*|__)?[ \t]*[:：][ \t]*(?:\*\*|__)?[ \t]*"
    ),
)

#: A tail-line answer is accepted only when it states a number.
_TAIL_ANSWER_MAX_CHARS = 25

#: A final answer that states no number is kept short; a longer numberless sentence is explanation.
_NO_DIGIT_ANSWER_MAX_CHARS = 60

#: Endings that mark a cut-off fragment, never a complete final answer.
_INCOMPLETE_ENDINGS = frozenset("→←↑↓—–-/+=:：,，;；(（[{<…")

#: Leading answer labels and conclusion words stripped before the answer is rendered.
_ANSWER_PREFIXES: tuple[str, ...] = (
    "คำตอบสุดท้ายคือ",
    "คำตอบสุดท้าย",
    "คำตอบคือ",
    "คำตอบว่า",
    "ผลลัพธ์สุดท้ายคือ",
    "ผลลัพธ์สุดท้าย",
    "ผลลัพธ์คือ",
    "ผลลัพธ์",
    "คำตอบ",
    "ตอบว่า",
    "ตอบ",
    "เพราะฉะนั้น",
    "ดังนั้นจะได้ว่า",
    "ดังนั้น",
    "สรุปว่า",
    "สรุปได้ว่า",
    "สรุป",
    "จะได้ว่า",
    "เท่ากับ",
    "คือว่า",
    "คือ",
)

#: Phrases that make a candidate a translation artifact, a refusal or an explanation, not an answer.
_NON_FINAL_PHRASES: tuple[re.Pattern[str], ...] = (
    re.compile(r"การแปล(?:ภาษา|ผิด|ไม่|นั้น)"),
    re.compile(r"แปลผิด"),
    re.compile(r"ขอโทษ"),
    re.compile(r"ขออภัย"),
    re.compile(r"(?:ผม|ฉัน|ดิฉัน)ไม่สามารถ"),
    re.compile(r"ในฐานะ(?:เป็น)?\s*(?:AI|เอไอ|ผู้ช่วย|โมเดล)"),
    re.compile(r"หากคุณต้องการ"),
    re.compile(r"โปรดแจ้ง"),
    re.compile(r"ไม่มีข้อมูลเพียงพอ"),
)

#: A bare multiple-choice label, e.g. `C`, `(b)`, `iv)`.
_CHOICE_ANSWER_RE = re.compile(r"^[(\[]?(?:[A-Ea-e]|[ivxIVX]{1,4})[)\].]?$")

_THAI_LETTER_RE = re.compile(r"[\u0e01-\u0e4e]")
_BRACKET_PAIRS = {"(": ")", "[": "]", "{": "}"}
#: A multiple-choice label a solution prefixes the option text with, e.g. `d)`.
_CHOICE_LABEL_RE = re.compile(r"^[A-Ea-e][).]\s+|^\([A-Ea-e]\)\s+")
_CLOSING_BRACKETS = frozenset(_BRACKET_PAIRS.values())
_DIGIT_RE = re.compile(r"[0-9\u0e50-\u0e59]")
_LATEX_TEXT_RE = re.compile(r"\\text\{([^{}]*)\}")

#: The reward parser issue a rendered row must never have, mapped to this module's wording.
_FORMAT_ISSUES = {
    "unclosed_answer": "unclosed_answer_block",
    "nested_answer": "nested_answer_blocks",
    "multiple_answers": "multiple_answer_blocks",
    "empty_answer": "empty_answer_block",
    "no_answer": "answer_block_missing",
    "orphan_end_delimiter": "orphan_end_delimiter",
    "answer_too_long": "answer_too_long",
}


@dataclass(frozen=True)
class FinalAnswer:
    """One source's final answer and the rule that extracted it (for the manifest)."""

    text: str
    method: str


def _balanced_boxed(text: str, position: int) -> str | None:
    """The balanced content of the `\\boxed{}` opening at `position`, or `None` when it never closes."""
    index = position + len(_BOXED_MARKER)
    depth = 1
    content: list[str] = []
    while index < len(text) and depth > 0:
        character = text[index]
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
        if depth > 0:
            content.append(character)
        index += 1
    return "".join(content).strip() if depth == 0 else None


def _strip_answer_prefixes(text: str) -> str:
    """Drop at most three stacked answer labels/conclusion words from the start of `text`."""
    for _ in range(3):
        before = text
        for prefix in sorted(_ANSWER_PREFIXES, key=len, reverse=True):
            if text.startswith(prefix) and len(text) > len(prefix):
                remainder = text[len(prefix) :].lstrip(" \t:：=-–—*")
                if remainder:
                    text = remainder
                    break
        if text == before:
            break
    return text


def _iter_answer_candidates(text: str) -> list[tuple[str, str]]:
    """Raw candidate answer strings in extraction priority order, with the method that found each."""
    candidates: list[tuple[str, str]] = []
    boxed = find_boxed_answer(text)
    if boxed is not None:
        candidates.append((boxed, "boxed"))
    for pattern in _SECTION_MARKERS:
        matches = list(pattern.finditer(text))
        for match in reversed(matches[-3:]):
            tail = text[match.end() :]
            lines = [line.strip() for line in tail.splitlines() if line.strip()]
            if not lines:
                continue
            candidates.append((lines[0], "section_first"))
            if len(lines) > 1:
                candidates.append((lines[-1], "section_last"))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and _DIGIT_RE.search(lines[-1]) and len(lines[-1]) <= _TAIL_ANSWER_MAX_CHARS * 4:
        candidates.append((lines[-1], "tail_last"))
    return candidates


def find_boxed_answer(text: str) -> str | None:
    """The content of the last balanced `\\boxed{...}` in `text`, or `None`."""
    position = text.rfind(_BOXED_MARKER)
    while position != -1:
        content = _balanced_boxed(text, position)
        if content is not None:
            return content
        position = text.rfind(_BOXED_MARKER, 0, position)
    return None


def _trailing_closers(raw: str) -> str:
    """The run of closing brackets that ends `raw`, in reading order."""
    closers: list[str] = []
    for character in reversed(raw.rstrip()):
        if character not in _CLOSING_BRACKETS:
            break
        closers.append(character)
    return "".join(reversed(closers))


def _bracket_depth(text: str) -> int:
    """Positive when `text` leaves brackets open, negative when it carries extra closing brackets."""
    depth = 0
    for character in text:
        if character in _BRACKET_PAIRS:
            depth += 1
        elif character in _CLOSING_BRACKETS:
            depth -= 1
    return depth


def _repair_brackets(source: str, cleaned: str) -> str:
    """Reattach opening/closing brackets `clean_surface` trimmed when the source text is balanced."""
    if _bracket_depth(cleaned) == 0 or _bracket_depth(source) != 0:
        return cleaned
    repaired = cleaned
    for character in reversed([char for char in source.lstrip() if char in _BRACKET_PAIRS]):
        if _bracket_depth(repaired) >= 0:
            break
        repaired = f"{character}{repaired}"
    if _bracket_depth(repaired) > 0:
        repaired = f"{repaired}{_trailing_closers(source)}"
    return repaired if _bracket_depth(repaired) == 0 else cleaned


def clean_answer(raw: str) -> str:
    """One answer surface: no markdown decoration, no answer label, no LaTeX `\\text{}` wrapper."""
    text = raw.strip()
    text = _CHOICE_LABEL_RE.sub("", text)
    text = _LATEX_TEXT_RE.sub(r"\1", text)
    text = text.replace("\\$", "$").replace("\\,", " ").replace("\\ ", " ").replace("\\!", "")
    text = re.sub(r"^\\\(|\\\)$", "", text).strip()
    text = re.sub(r"^[\s>*#`_~\-–—]+", "", text)
    text = text.replace("**", "").replace("__", "")
    text = re.sub(r"[\s*#`_]+$", "", text)
    text = re.sub(r"^[\s*#`_]+", "", text)
    text = re.sub(r'^["“”\'‘’«»]+|["“”\'‘’«»]+$', "", text.strip())
    text = re.sub(r"^\s*(?:[=:：]\s*)+", "", text)
    text = _strip_answer_prefixes(text)
    return _repair_brackets(text, clean_surface(text))


def _is_question_candidate(raw: str) -> bool:
    """A raw candidate line that asks a question is never the source's final answer."""
    return raw.rstrip().endswith(("?", "？"))


def is_final_answer(answer: str, max_chars: int) -> bool:
    """Whether `answer` reads as a concise Thai final answer rather than a clause or an artifact."""
    if not isinstance(answer, str):
        return False
    text = answer.strip()
    if not text or len(text) > max_chars:
        return False
    if "\n" in text or "|" in text or "**" in text or "\\boxed" in text:
        return False
    if text[-1] in ":：,，;；" or text.endswith(("...", "…")):
        return False
    if text.rstrip()[-1] in _INCOMPLETE_ENDINGS:
        return False
    if text.endswith("?"):
        return False
    if is_clause_cut(text):
        return False
    if _bracket_depth(text) != 0:
        return False
    if any(pattern.search(text) for pattern in _NON_FINAL_PHRASES):
        return False
    if _DIGIT_RE.search(text):
        return True
    if len(text) > _NO_DIGIT_ANSWER_MAX_CHARS:
        return False
    if len(_THAI_LETTER_RE.findall(text)) >= 2:
        return True
    return bool(_CHOICE_ANSWER_RE.fullmatch(text))


def find_final_answer(text: str, max_chars: int) -> FinalAnswer | None:
    """The last usable final answer in a solution text under the source's marker rules, or `None`.

    Candidates are tried most specific first: a balanced `\\boxed{}` value, then the
    first and last line after each answer marker (last marker occurrence first), then
    the text's last non-empty line. The first candidate `is_final_answer` accepts wins;
    nothing is rewritten.
    """
    for candidate, method in _iter_answer_candidates(text):
        if _is_question_candidate(candidate):
            continue
        answer = clean_answer(candidate)
        if is_final_answer(answer, max_chars):
            return FinalAnswer(text=answer, method=method)
    return None


def split_final_line(assistant: str, max_chars: int) -> tuple[str, FinalAnswer] | None:
    """Split a chat answer at its last line: `(trace, answer)` when that line is a final answer."""
    if not isinstance(assistant, str):
        return None
    lines = assistant.splitlines(keepends=True)
    end = len(lines)
    while end > 0 and not lines[end - 1].strip():
        end -= 1
    if end < 2:
        return None
    trace = "".join(lines[: end - 1]).strip()
    raw_answer = lines[end - 1].strip()
    if raw_answer.endswith(("?", "؟")):
        return None
    answer = clean_answer(raw_answer)
    if not trace or not is_final_answer(answer, max_chars):
        return None
    return trace, FinalAnswer(text=answer, method="final_line")


def find_delimiter_issue(trace: str, answer: str, extraction: ExtractionConfig) -> str | None:
    """`"delimiter_in_source"` when a trace or answer already carries a configured answer delimiter."""
    for delimiter in extraction.delimiters:
        if delimiter in trace or delimiter in answer:
            return "delimiter_in_source"
    return None


def render_assistant_content(trace: str, answer: str, extraction: ExtractionConfig) -> str:
    """The assistant turn: the source's trace, then exactly one delimited answer block."""
    start, close = extraction.delimiters
    trace = trace.strip()
    answer = answer.strip()
    if not answer:
        raise ValueError("render_assistant_content needs a non-empty answer")
    blocks = [trace] if trace else []
    blocks.append(f"{start}{answer}{close}")
    return "\n\n".join(blocks)


def find_format_issue(content: str, extraction: ExtractionConfig) -> str | None:
    """The first reason the reward parser would not accept `content` as one well-formed answer block."""
    result = extract_final_answer(content, extraction)
    if result.compliant:
        return None
    if not result.issues:
        return "answer_block_missing"
    return _FORMAT_ISSUES.get(result.issues[0], result.issues[0])
