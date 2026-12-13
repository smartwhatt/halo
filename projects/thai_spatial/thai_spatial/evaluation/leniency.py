"""Best-effort answer recovery for evaluation credit only.

The training reward stays strict: its target is one well-formed
`<answer>...</answer>` block, and the strict policy always produces the
`compliance_rate` a run reports. A base model that has not learned that format
answers naturally in Thai ("ถ้วยอยู่ทางซ้ายของจาน"), so a strict-only eval would
show it zero accuracy for formatting rather than for spatial reasoning. This
module recovers a symbolic answer from an undelimited completion without touching
`thai_spatial.rewards`: exact sentence parses first, then a longest-accepted-
surface match over the gold answer's vocabulary. Everything is deterministic and
stdlib-only; no model judge is involved.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from thai_spatial.rewards.extraction import ExtractionResult
from thai_spatial.rewards.normalization import parse_answer
from thai_spatial.schemas import AnswerType, SymbolicAnswer
from thai_spatial.thai_lexicon import (
    BOOLEAN_ALIASES_TH,
    DIRECTION_ALIASES_TH,
    THAI_DIGITS,
    THAI_NUMBER_WORDS,
)

_SENTENCE_SPLIT_RE = re.compile(r"[.!?;\n]+")
_THAI_DIGIT_RANGE = "0-9๐-๙"


@dataclass(frozen=True)
class LenientAnswer:
    """The surface a lenient recovery matched and the symbolic answer it parsed to."""

    text: str
    answer: SymbolicAnswer


def recover_lenient_answer(
    completion: str,
    extraction: ExtractionResult,
    *,
    gold: SymbolicAnswer,
    aliases: Sequence[str] | None = None,
    symbolic_surfaces: Mapping[str, Sequence[str]] | None = None,
) -> LenientAnswer | None:
    """Return the best lenient answer for `completion`, or `None` when nothing matches.

    The delimited-or-fallback extraction is tried first; then each sentence of the
    extracted answer and of the completion; then a contained-accepted-surface match
    for direction, boolean, count and label answers (SET/ORDERED keep the strict
    surface-translation path because an item order cannot be recovered safely).
    """
    for source in (extraction.text, completion):
        if not source:
            continue
        for candidate in (source, *_sentences(source)):
            parsed = _parse(candidate, gold, aliases, symbolic_surfaces)
            if parsed is not None:
                return LenientAnswer(text=candidate, answer=parsed)
    matched = _find_contained_surface(completion, _surface_candidates(gold, aliases, symbolic_surfaces))
    if matched is not None:
        return LenientAnswer(text=matched[0], answer=matched[1])
    return None


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text) if part.strip()]


def _parse(
    text: str,
    gold: SymbolicAnswer,
    aliases: Sequence[str] | None,
    symbolic_surfaces: Mapping[str, Sequence[str]] | None,
) -> SymbolicAnswer | None:
    return parse_answer(
        text,
        gold.type,
        aliases=None if aliases is None else list(aliases),
        symbolic_surfaces=symbolic_surfaces,
    )


def _surface_candidates(
    gold: SymbolicAnswer,
    aliases: Sequence[str] | None,
    symbolic_surfaces: Mapping[str, Sequence[str]] | None,
) -> tuple[tuple[str, SymbolicAnswer], ...]:
    """Return `(accepted surface, parsed answer)` pairs for a contained-surface match."""
    pairs: list[tuple[str, SymbolicAnswer]] = []
    if gold.type is AnswerType.DIRECTION:
        for direction, surfaces in DIRECTION_ALIASES_TH.items():
            pairs.extend((surface, SymbolicAnswer(type=AnswerType.DIRECTION, value=direction)) for surface in surfaces)
    elif gold.type is AnswerType.BOOLEAN:
        for value, surfaces in BOOLEAN_ALIASES_TH.items():
            pairs.extend((surface, SymbolicAnswer(type=AnswerType.BOOLEAN, value=value)) for surface in surfaces)
    elif gold.type is AnswerType.COUNT and isinstance(gold.value, int):
        pairs.extend((surface, gold) for surface in _count_surfaces(gold.value))
        pairs.extend((surface, gold) for surface in aliases or () if isinstance(surface, str) and surface.strip())
    elif gold.type is AnswerType.LABEL:
        surfaces = [gold.value, gold.label_th, *(aliases or ())]
        surfaces.extend((symbolic_surfaces or {}).get(str(gold.value), ()))
        pairs.extend((surface, gold) for surface in surfaces if isinstance(surface, str) and surface.strip())
    deduped: dict[str, SymbolicAnswer] = {}
    for surface, answer in pairs:
        deduped.setdefault(surface, answer)
    return tuple(deduped.items())


def _count_surfaces(value: int) -> tuple[str, ...]:
    thai_digits = "".join(THAI_DIGITS[int(digit)] for digit in str(value))
    word = THAI_NUMBER_WORDS.get(value)
    surfaces = [str(value), thai_digits]
    if word is not None:
        surfaces.append(word)
    return tuple(surfaces)


def _find_contained_surface(
    text: str, candidates: Sequence[tuple[str, SymbolicAnswer]]
) -> tuple[str, SymbolicAnswer] | None:
    """Return the longest accepted surface contained in `text`, then the leftmost."""
    lowered = text.lower()
    best_key: tuple[int, int, str] | None = None
    best: tuple[str, SymbolicAnswer] | None = None
    for surface, answer in candidates:
        needle = surface.lower()
        position = _surface_position(lowered, needle)
        if position < 0:
            continue
        key = (-len(surface), position, surface)
        if best_key is None or key < best_key:
            best_key = key
            best = (surface, answer)
    return best


def _surface_position(text: str, surface: str) -> int:
    if surface.isdigit():
        pattern = re.compile(rf"(?<![{_THAI_DIGIT_RANGE}]){re.escape(surface)}(?![{_THAI_DIGIT_RANGE}])")
        match = pattern.search(text)
        return -1 if match is None else match.start()
    return text.find(surface)
