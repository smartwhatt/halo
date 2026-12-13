"""Question-aware semantic matching for the final answer block.

The strict policy accepts only a canonical surface form of the gold answer type. This module adds a
deterministic, bounded semantic layer over the *extracted* answer text (never over the reasoning body):
a single direction word inside a short Thai phrase, a boolean answer that answers a yes/no-phrased
question whose asserted relation is known, and a label introduced by a Thai prefix. An answer with two
different directions or with a negation is ambivalent and matches nothing. A strict match always wins
over a semantic one, and the strict policy is unchanged when ``matching="strict"``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..schemas import AnswerType, Direction, QARecord, SymbolicAnswer
from ..thai_lexicon import DIRECTION_ALIASES_TH
from .normalization import DIRECTION_MISSPELLINGS_TH, DIRECTION_SYNONYMS_TH, answers_equal, clean_surface, parse_answer

#: A Thai yes/no question ends with one of these markers.
YES_NO_QUESTION_RE = re.compile(r"(?:หรือไม่|ไหม|หรือเปล่า|ใช่หรือไม่)\s*[?？]?\s*$")

#: Thai particles/verbs a direction word can hang off in an answer phrase ("อยู่ด้านขวา", "ทางซ้าย").
_DIRECTION_PREFIXES: tuple[str, ...] = (
    "อยู่ทาง",
    "อยู่ด้าน",
    "อยู่ข้าง",
    "อยู่ซีก",
    "อยู่ฝั่ง",
    "อยู่",
    "ทาง",
    "ด้าน",
    "ข้าง",
    "ซีก",
    "ฝั่ง",
    "ที่",
    "คือ",
    "เป็น",
)

#: "ใน" is a direction word and a common locative particle ("ในภาพ"), so it needs a stricter prefix.
_INSIDE_PREFIXES: tuple[str, ...] = ("อยู่ด้าน", "อยู่ข้าง", "อยู่ภายใน", "ด้าน", "ข้าง", "ภายใน", "ทาง")

#: Label introductions that carry no answer content of their own.
_LABEL_PREFIXES: tuple[str, ...] = (
    "วัตถุที่พบคือ",
    "วัตถุที่พบ",
    "วัตถุคือ",
    "คำตอบสุดท้ายคือ",
    "คำตอบสุดท้าย",
    "คำตอบคือ",
    "คำตอบ",
    "คือ",
    "เป็น",
)

#: A direction phrase is a *short* answer, not a reasoning dump that happens to name a side.
_MAX_PHRASE_CHARS = 160


@dataclass(frozen=True)
class AnswerMatch:
    """One semantic match attempt: the symbolic answer it found, whether it equals the gold, and why."""

    answer: SymbolicAnswer | None
    correct: bool
    basis: str


def direction_phrase(text: str) -> Direction | None:
    """Return the single direction a short Thai phrase asserts, or `None` when absent or ambivalent."""
    cleaned = clean_surface(text)
    if not cleaned or len(cleaned) > _MAX_PHRASE_CHARS:
        return None
    if "หรือ" in cleaned:  # "ด้านซ้ายหรือขวา" is an alternative, not a claim
        return None
    hits: list[tuple[int, Direction, str]] = []
    for direction, surfaces in _direction_surfaces().items():
        for surface in surfaces:
            for match in re.finditer(re.escape(surface), cleaned):
                start = match.start()
                if not _has_direction_prefix(cleaned, start, surface, direction):
                    continue
                hits.append((start, direction, surface))
    if not hits:
        return None
    # A longer surface at the same position ("ด้านขวา" inside "ทางด้านขวา") is the real claim.
    chosen: dict[int, tuple[Direction, str]] = {}
    for start, direction, surface in hits:
        previous = chosen.get(start)
        if previous is None or len(surface) > len(previous[1]):
            chosen[start] = (direction, surface)
    directions = {direction for direction, _ in chosen.values()}
    if len(directions) != 1:
        return None
    start = min(chosen)
    window = cleaned[max(0, start - 10) : start]
    if "ไม่" in window or "ใช่" in window:
        return None
    return directions.pop()


def asserted_direction(question_th: str) -> Direction | None:
    """Return the direction a yes/no question asserts, or `None` when it is not a yes/no question.

    "A อยู่ทางด้านขวาของ B หรือไม่?" asserts RIGHT; "A อยู่ด้านบนของ B ไหม?" asserts ABOVE. A question
    offering two alternatives ("ด้านซ้ายหรือขวา") asserts no single direction.
    """
    if not isinstance(question_th, str):
        return None
    stripped = YES_NO_QUESTION_RE.sub("", question_th).strip()
    if stripped == question_th.strip():  # no yes/no marker: not a confirmation question
        return None
    if "หรือ" in stripped:
        return None
    return direction_phrase(stripped)


def is_yes_no_question(question_th: str) -> bool:
    """Return whether a Thai yes/no question marker closes the question."""
    return isinstance(question_th, str) and YES_NO_QUESTION_RE.search(question_th) is not None


def match_answer(
    text: str | None,
    qa: QARecord,
    *,
    alias_lookup: Mapping[str, Sequence[str]] | Sequence[str] | None = None,
    symbolic_surfaces: Mapping[str, Sequence[str]] | None = None,
    matching: str = "strict",
) -> AnswerMatch:
    """Match one extracted final answer to the QA record's gold under the requested policy.

    ``matching="strict"`` is exactly the legacy policy. ``matching="semantic"`` first tries the strict
    policy, then a direction phrase, a yes/no entailment on a yes/no-phrased question, and a
    label-prefix form. The text must be the *extracted* answer block; this function never scans a
    reasoning body.
    """
    if matching not in ("strict", "semantic"):
        raise ValueError(f"answer matching must be 'strict' or 'semantic', got {matching!r}")
    if not isinstance(text, str) or not text.strip():
        return AnswerMatch(answer=None, correct=False, basis="no_answer")
    gold = qa.answer_symbolic
    aliases = _label_aliases(qa, alias_lookup)
    strict = parse_answer(
        text,
        gold.type,
        aliases=aliases,
        symbolic_surfaces=symbolic_surfaces,
    )
    if strict is not None:
        return AnswerMatch(
            answer=strict,
            correct=answers_equal(strict, gold, symbolic_surfaces=symbolic_surfaces),
            basis="strict",
        )
    if matching == "strict":
        return AnswerMatch(answer=None, correct=False, basis="strict_rejected")
    semantic = _semantic_answer(text, qa, aliases=aliases, symbolic_surfaces=symbolic_surfaces)
    if semantic is None:
        return AnswerMatch(answer=None, correct=False, basis="semantic_rejected")
    answer, basis = semantic
    return AnswerMatch(
        answer=answer,
        correct=answers_equal(answer, gold, symbolic_surfaces=symbolic_surfaces),
        basis=basis,
    )


def _semantic_answer(
    text: str,
    qa: QARecord,
    *,
    aliases: Sequence[str] | None,
    symbolic_surfaces: Mapping[str, Sequence[str]] | None,
) -> tuple[SymbolicAnswer, str] | None:
    gold = qa.answer_symbolic
    gold_type = _answer_type(gold)
    if gold_type is AnswerType.DIRECTION:
        direction = direction_phrase(text)
        if direction is not None:
            return SymbolicAnswer(type=AnswerType.DIRECTION, value=direction), "direction_phrase"
        boolean = parse_answer(text, AnswerType.BOOLEAN)
        asserted = asserted_direction(qa.question_th)
        if boolean is not None and asserted is not None and bool(boolean.value):
            asserted_gold = _direction_value(gold)
            # "ใช่" to "is A to the right of B?" asserts exactly that relation; "ไม่ใช่" only denies it,
            # it names no other direction, so it never matches a direction gold.
            if asserted_gold is not None and asserted is asserted_gold:
                return SymbolicAnswer(type=AnswerType.DIRECTION, value=asserted_gold), "yes_no_entailment"
        return None
    if gold_type is AnswerType.BOOLEAN:
        boolean = parse_answer(text, AnswerType.BOOLEAN)
        if boolean is not None:
            return boolean, "boolean_alias"
        return None
    if gold_type is AnswerType.LABEL:
        stripped = _strip_label_prefix(text)
        if stripped is not None and stripped != clean_surface(text):
            parsed = parse_answer(stripped, AnswerType.LABEL, aliases=aliases, symbolic_surfaces=symbolic_surfaces)
            if parsed is not None:
                return parsed, "label_prefix"
        return None
    return None


def _direction_surfaces() -> dict[Direction, tuple[str, ...]]:
    surfaces: dict[Direction, list[str]] = {
        direction: list(aliases) for direction, aliases in DIRECTION_ALIASES_TH.items()
    }
    for source in (DIRECTION_SYNONYMS_TH, DIRECTION_MISSPELLINGS_TH):
        for direction, aliases in source.items():
            surfaces[direction].extend(aliases)
    return {direction: tuple(sorted(set(aliases), key=len, reverse=True)) for direction, aliases in surfaces.items()}


def _has_direction_prefix(cleaned: str, start: int, surface: str, direction: Direction) -> bool:
    inside_short = direction is Direction.INSIDE and len(surface) <= 3
    prefixes = _INSIDE_PREFIXES if inside_short else _DIRECTION_PREFIXES
    if start == 0:
        # A bare "ใน" is the locative particle ("ในภาพ"), not the INSIDE relation; the strict parser
        # still accepts the exact one-word surface.
        return not inside_short
    prefix = cleaned[:start]
    return any(prefix.endswith(candidate) for candidate in prefixes)


def _strip_label_prefix(text: str) -> str | None:
    cleaned = clean_surface(text)
    for prefix in _LABEL_PREFIXES:
        if cleaned.startswith(prefix):
            remainder = cleaned[len(prefix) :].lstrip(" :：")
            if remainder:
                return remainder
    return None


def _answer_type(symbolic: SymbolicAnswer) -> AnswerType | None:
    try:
        return AnswerType(symbolic.type)
    except (TypeError, ValueError):
        return None


def _direction_value(symbolic: SymbolicAnswer) -> Direction | None:
    try:
        return Direction(symbolic.value)
    except (TypeError, ValueError):
        return None


def _label_aliases(
    qa: QARecord, alias_lookup: Mapping[str, Sequence[str]] | Sequence[str] | None
) -> list[str] | None:
    """Accepted surfaces for a LABEL gold: an extra-surface mapping (rewards) or a plain list (evaluation)."""
    gold = qa.answer_symbolic
    if _answer_type(gold) is not AnswerType.LABEL:
        return None
    aliases: list[str] = []
    for candidate in (gold.label_th, *qa.answer_aliases_th, gold.value, qa.answer_th):
        if isinstance(candidate, str) and candidate.strip():
            aliases.append(candidate)
    if isinstance(alias_lookup, Mapping):
        for key in (gold.value, gold.label_th):
            if isinstance(key, str):
                for alias in alias_lookup.get(key, ()):
                    if isinstance(alias, str) and alias.strip():
                        aliases.append(alias)
    elif alias_lookup:
        aliases.extend(alias for alias in alias_lookup if isinstance(alias, str) and alias.strip())
    return aliases or None
