"""Rendered-partition reward: normalize and compare the richer rendered gold answers.

A rendered gold answer may name an explicit reference frame, question-local
subject/reference entities, an ordered object chain, or an unordered two-part answer.
The module extracts the designated final answer, parses it for the requested answer
type, and compares it with the decoded unified answer contract, reusing
`normalization.parse_answer` for the shared Thai direction vocabulary.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass

from ..schemas import AnswerType, Direction
from ..thai_lexicon import DIRECTION_ALIASES_TH
from .normalization import (
    DIRECTION_MISSPELLINGS_TH,
    DIRECTION_SYNONYMS_TH,
    clean_surface,
    parse_answer,
    strip_reasoning_tokens,
)

#: The rendered answer types this module normalizes; the real-image types stay with `parse_answer`.
_RENDERED_ANSWER_TYPES = frozenset({AnswerType.DIRECTION, AnswerType.ORDERED, AnswerType.SET})

#: A task type whose answer must resolve the question-local entities, not just the relation.
_MULTI_HOP = "multi_hop"

#: A final answer handed over without its `<answer>` delimiter only qualifies as a
#: designated answer when it is structured (a bare direction, an arrow form, a chain,
#: or a two-part set) and short; a prose trace ending in the right direction must not pay.
_MAX_UNWRAPPED_ANSWER_CHARS = 240

#: Direction value -> the reference frame whose vocabulary defines that value.
_DIRECTION_FRAME: dict[Direction, str] = {
    Direction.LEFT: "image_plane",
    Direction.RIGHT: "image_plane",
    Direction.ABOVE: "image_plane",
    Direction.BELOW: "image_plane",
    Direction.FRONT: "scene_depth",
    Direction.BEHIND: "scene_depth",
    Direction.INSIDE: "object",
    Direction.OUTSIDE: "object",
}

#: The direction values each rendered reference frame accepts.
_FRAME_VALUES: dict[str, frozenset[str]] = {
    "image_plane": frozenset(
        {Direction.LEFT.value, Direction.RIGHT.value, Direction.ABOVE.value, Direction.BELOW.value}
    ),
    "scene_depth": frozenset({Direction.FRONT.value, Direction.BEHIND.value}),
    "object": frozenset({Direction.INSIDE.value, Direction.OUTSIDE.value}),
}

#: Accepted English direction surfaces on top of the Thai lexicon.
_ENGLISH_DIRECTION_SURFACES: dict[str, Direction] = {
    "left": Direction.LEFT,
    "the left": Direction.LEFT,
    "left side": Direction.LEFT,
    "on the left": Direction.LEFT,
    "to the left": Direction.LEFT,
    "on the left side": Direction.LEFT,
    "to the left side": Direction.LEFT,
    "right": Direction.RIGHT,
    "the right": Direction.RIGHT,
    "right side": Direction.RIGHT,
    "on the right": Direction.RIGHT,
    "to the right": Direction.RIGHT,
    "on the right side": Direction.RIGHT,
    "to the right side": Direction.RIGHT,
    "above": Direction.ABOVE,
    "top": Direction.ABOVE,
    "on top": Direction.ABOVE,
    "upper": Direction.ABOVE,
    "higher": Direction.ABOVE,
    "below": Direction.BELOW,
    "bottom": Direction.BELOW,
    "lower": Direction.BELOW,
    "under": Direction.BELOW,
    "beneath": Direction.BELOW,
    "front": Direction.FRONT,
    "in front": Direction.FRONT,
    "in front of": Direction.FRONT,
    "ahead": Direction.FRONT,
    "behind": Direction.BEHIND,
    "in back": Direction.BEHIND,
    "in back of": Direction.BEHIND,
    "inside": Direction.INSIDE,
    "outside": Direction.OUTSIDE,
}

#: Near/far terms an ordered answer's `(เรียง…)` bracket can name besides a direction axis.
_ORDER_AXIS_EXTRA_TERMS: dict[str, str] = {
    "ใกล้": "near",
    "ใกล้สุด": "near",
    "ใกล้ที่สุด": "near",
    "near": "near",
    "nearest": "near",
    "closest": "near",
    "ไกล": "far",
    "ไกลสุด": "far",
    "ไกลที่สุด": "far",
    "far": "far",
    "farthest": "far",
    "furthest": "far",
}

#: Bare direction surfaces too ambiguous to scan inside a longer sentence; they stay
#: accepted as a whole answer through `parse_answer` and directly after "อยู่".
_BARE_AMBIGUOUS_SURFACES = frozenset({"ใน", "นอก", "หน้า", "หลัง", "บน", "ล่าง"})

#: Filler words an answer prefix or a relation subject can carry.
_LEADING_FILLERS = tuple(
    sorted(
        {
            "คำตอบสุดท้ายคือ",
            "คำตอบสุดท้าย",
            "คำตอบคือ",
            "คำตอบ",
            "ตอบว่า",
            "ตอบ",
            "จากภาพนี้",
            "จากภาพ",
            "ในภาพนี้",
            "ในภาพ",
            "ในรูปนี้",
            "ในรูป",
            "จะเห็นว่า",
            "เห็นได้ว่า",
            "ผมคิดว่า",
            "คิดว่า",
            "สรุปได้ว่า",
            "สรุปว่า",
            "สรุป",
            "ดังนั้น",
            "เพราะฉะนั้น",
            "น่าจะ",
            "อาจจะ",
            "แน่นอนว่า",
        },
        key=len,
        reverse=True,
    )
)

#: Answer-framing suffixes that are not part of an entity or direction phrase.
_TRAILING_FILLERS = tuple(
    sorted(
        {
            "ในภาพนี้",
            "ในภาพ",
            "ในรูปนี้",
            "ในรูป",
            "บนภาพ",
            "ในฉากนี้",
            "ในฉาก",
            "อย่างชัดเจนมาก",
            "อย่างชัดเจน",
            "ชัดเจน",
            "อย่างแน่นอน",
            "แน่นอน",
            "ที่สุด",
            "มาก",
            "ด้วย",
            "เลย",
            "ครับผม",
            "ครับ",
            "ค่ะ",
            "คะ",
            "นะคะ",
            "นะ",
            "จ้ะ",
            "จ๊ะ",
            "จ้า",
            "เนอะ",
            "น่ะ",
            "ฮะ",
        },
        key=len,
        reverse=True,
    )
)

#: Object classifiers and deictics stripped from an entity name before comparison.
_ENTITY_LEADING = tuple(sorted({"ตัว", "คัน", "ลูก", "อัน", "ชิ้น", "ที่", "ของ"}, key=len, reverse=True))
_ENTITY_TRAILING = tuple(sorted({"นี้", "นั้น", "นี่", "นั่น", "ตัว", "คัน", "ลูก", "อัน", "ชิ้น", "ที่"}, key=len, reverse=True))

#: Ordered-answer list prefixes stripped before the chain is split.
_CHAIN_PREFIXES = tuple(
    sorted(
        {
            "คำตอบสุดท้ายคือ",
            "คำตอบสุดท้าย",
            "คำตอบคือ",
            "คำตอบ",
            "ตอบว่า",
            "ตอบ",
            "ลำดับคือ",
            "ลำดับ",
            "รายการ",
            "เรียงคือ",
            "ดังนั้น",
            "สรุปว่า",
            "สรุป",
        },
        key=len,
        reverse=True,
    )
)

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)
_SARA_AM_RE = re.compile("\u0e4d\u0e32")
_SPACE_RE = re.compile(r"\s+")
_LETTER_RE = re.compile(r"[A-Za-z\u0e00-\u0e7f]")
_LIST_MARKER_RE = re.compile(r"^(?:\d+[.)]|[-*•])\s*")
_TRAILING_PAREN_RE = re.compile(r"\(\s*(?P<inner>[^()]*)\)\s*$")
_ORDERING_HINT_RE = re.compile(r"เรียง|ลำดับ|จาก\s*\S+\s*ไป")
_ARROW_PATTERN = r"(?:->|→|⟶|=>|⇒)"
_ARROW_RE = re.compile(_ARROW_PATTERN)
_ARROW_SPLIT_RE = re.compile(rf"\s*{_ARROW_PATTERN}\s*")
_ARROW_BRACKET_RE = re.compile(
    rf"(?P<left>[^\n()]+?)\s*{_ARROW_PATTERN}\s*(?P<right>[^\n()]+?)\s*\(\s*(?P<inner>[^()]*)\)"
)
_ARROW_BRACKET_FULL_RE = re.compile(
    rf"^\s*(?P<left>[^()]+?)\s*{_ARROW_PATTERN}\s*(?P<right>[^()]+?)\s*\(\s*(?P<inner>[^()]*)\)\s*$"
)
_LIST_SPLIT_RE = re.compile(r"\s*(?:[,;，；、]|และก็|และ|กับ|แล้วก็|แล้ว|หลังจากนั้น)\s*|\n+")
_SET_SPLIT_RE = re.compile(r"\s*(?:[;；，]|,|และก็|และ)\s*|\n+")
_REFERENCE_RE = re.compile(r"^\s*(?:ของ|จาก|กับ)\s*(?P<reference>.+?)\s*$")
_RELATION_VERB_RE = re.compile(r"(?:ตั้ง)?อยู่(?:ที่|ตรง|บริเวณ)?\s*")
_AMBIGUITY_RE = re.compile(
    r"ไม่|หรือ|เดา|คาดว่า|น่าจะ|อาจจะ|\b(?:not|no|maybe|uncertain|either|neither|or)\b",
    re.IGNORECASE,
)

_ANSWER_TAG = r"(?:answer|คำตอบ)"
_ANSWER_OPEN_RE = re.compile(rf"<\s*{_ANSWER_TAG}\s*>", re.IGNORECASE)
_ANSWER_CLOSE_RE = re.compile(rf"</\s*{_ANSWER_TAG}\s*>", re.IGNORECASE)
_REASONING_BLOCK_RE = re.compile(
    r"<\s*(?P<tag>think|thinking|reasoning|analysis|scratchpad|reflection)\b[^<>]*>"
    r".*?"
    r"<\s*/\s*(?P=tag)\s*>",
    re.IGNORECASE | re.DOTALL,
)
_REASONING_OPEN_RE = re.compile(
    r"<\s*(?:think|thinking|reasoning|analysis|scratchpad|reflection)\b[^<>]*>", re.IGNORECASE
)
_REASONING_MARKER_RE = re.compile(
    r"<\|im_start\|>|<\s*(?:think|thinking|reasoning|analysis|scratchpad|reflection)\b|```",
    re.IGNORECASE,
)
#: Prose markers that make an undelimited text a reasoning trace, not a designated answer.
_UNWRAPPED_PROSE_RE = re.compile(r"ดังนั้น|เพราะ|วิเคราะห์|พิจารณา|จากภาพ|จะเห็น|เห็นได้|สรุป|ตอบได้ว่า|ผม|ฉัน|ดิฉัน|เรา")


def _build_direction_table() -> dict[str, Direction]:
    table: dict[str, Direction] = {}
    for group in (DIRECTION_ALIASES_TH, DIRECTION_SYNONYMS_TH, DIRECTION_MISSPELLINGS_TH):
        for direction, aliases in group.items():
            for alias in aliases:
                key = clean_surface(alias)
                existing = table.get(key) if key else None
                if existing is not None and existing is not direction:
                    raise RuntimeError(f"direction surface {alias!r} maps to both {existing} and {direction}")
                if key:
                    table[key] = direction
    for alias, direction in _ENGLISH_DIRECTION_SURFACES.items():
        table[alias.casefold()] = direction
    return table


def _build_relation_full_regex(surfaces: tuple[str, ...]) -> re.Pattern[str]:
    alternation = "|".join(re.escape(surface) for surface in sorted(surfaces, key=len, reverse=True))
    return re.compile(
        r"^\s*(?P<subject>\S(?:.*?\S)?)\s*(?:ตั้ง)?อยู่(?:ที่|ตรง|บริเวณ)?\s*"
        rf"(?P<predicate>{alternation})"
        r"(?:\s*(?:ของ|จาก|กับ)\s*(?P<reference>\S(?:.*?\S)?))?\s*$"
    )


def _build_english_scan_patterns(surfaces: dict[str, Direction]) -> tuple[tuple[re.Pattern[str], Direction], ...]:
    patterns = []
    for surface, direction in surfaces.items():
        pattern = re.compile(rf"(?<![A-Za-z]){re.escape(surface)}(?![A-Za-z])", re.IGNORECASE)
        patterns.append((pattern, direction))
    return tuple(patterns)


_SURFACE_TABLE = _build_direction_table()
_ENGLISH_LOOKUP = {surface.casefold(): direction for surface, direction in _ENGLISH_DIRECTION_SURFACES.items()}
_SURFACE_BY_LENGTH = tuple(sorted(_SURFACE_TABLE, key=len, reverse=True))
_RELATION_FULL_RE = _build_relation_full_regex(_SURFACE_BY_LENGTH)
_SCAN_SURFACES = tuple(
    surface for surface in _SURFACE_BY_LENGTH if not surface.isascii() and surface not in _BARE_AMBIGUOUS_SURFACES
)
_ENGLISH_SCAN_PATTERNS = _build_english_scan_patterns(_ENGLISH_DIRECTION_SURFACES)
_ORDER_AXIS_TERMS: dict[str, str] = {
    **{surface: direction.value for surface, direction in _SURFACE_TABLE.items()},
    **_ORDER_AXIS_EXTRA_TERMS,
}
_ORDER_AXIS_BY_LENGTH = tuple(sorted(_ORDER_AXIS_TERMS, key=len, reverse=True))


@dataclass(frozen=True)
class RenderedVerdict:
    """One rendered answer's correctness, its machine reason, and the parsed comparison input."""

    correct: bool
    reason: str
    parsed: dict[str, object] | None
    entity_match: bool | None


@dataclass(frozen=True)
class _DirectionReading:
    direction: Direction
    subject: str | None = None
    reference: str | None = None


@dataclass(frozen=True)
class _OrderedReading:
    items: tuple[str, ...]
    direction: str | None = None


@dataclass(frozen=True)
class _SetReading:
    values: tuple[str, ...]
    named_entities: tuple[str, ...] = ()


def _normalize_text(text: str) -> str:
    cleaned = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    cleaned = _SARA_AM_RE.sub("\u0e33", cleaned)
    cleaned = strip_reasoning_tokens(cleaned).replace("\u00a0", " ")
    return _SPACE_RE.sub(" ", cleaned).strip()


def _normalize_lines(text: str) -> str:
    """Normalize each line but keep the newline separators a chain or set answer splits on."""
    lines = (_normalize_text(line) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def _strip_tail_fillers(text: str) -> str:
    cleaned = text
    changed = True
    while changed:
        changed = False
        cleaned = cleaned.rstrip(" \t.,;:!?…")
        for filler in _TRAILING_FILLERS:
            if cleaned.endswith(filler) and len(cleaned) > len(filler):
                cleaned = cleaned[: -len(filler)].rstrip(" \t.,;:!?…")
                changed = True
                break
    return cleaned


def _strip_leading_fillers(text: str) -> str:
    cleaned = text
    changed = True
    while changed:
        changed = False
        for filler in _LEADING_FILLERS:
            if cleaned.startswith(filler) and len(cleaned) > len(filler):
                cleaned = cleaned[len(filler) :].lstrip(" \t,;:")
                changed = True
                break
    return cleaned


def _strip_entity_particles(text: str) -> str:
    cleaned = text
    changed = True
    while changed:
        changed = False
        for particle in _ENTITY_LEADING:
            if cleaned.startswith(particle) and len(cleaned) > len(particle):
                cleaned = cleaned[len(particle) :].lstrip(" \t")
                changed = True
                break
        for particle in _ENTITY_TRAILING:
            if cleaned.endswith(particle) and len(cleaned) > len(particle):
                cleaned = cleaned[: -len(particle)].rstrip(" \t")
                changed = True
                break
    return cleaned


def _clean_role_text(text: str) -> str | None:
    cleaned = _SPACE_RE.sub(" ", text).strip().strip(" \t,;:()[]'\"")
    cleaned = _strip_leading_fillers(cleaned)
    cleaned = _strip_tail_fillers(cleaned)
    cleaned = _strip_entity_particles(cleaned)
    return cleaned or None


def _entity_key(text: str) -> str:
    cleaned = clean_surface(text)
    cleaned = _strip_tail_fillers(cleaned)
    cleaned = _strip_entity_particles(cleaned)
    return cleaned.casefold()


def _contains_as_whole(text: str, label: str) -> bool:
    start = text.find(label)
    while start != -1:
        end = start + len(label)
        before = text[start - 1] if start else ""
        after = text[end] if end < len(text) else ""
        if not _LETTER_RE.match(before) and not _LETTER_RE.match(after):
            return True
        start = text.find(label, start + 1)
    return False


def _entity_matches(predicted: str, gold_label: str) -> bool:
    predicted_key = _entity_key(predicted)
    gold_key = _entity_key(gold_label)
    if not predicted_key or not gold_key:
        return False
    if predicted_key == gold_key:
        return True
    return _contains_as_whole(predicted_key, gold_key)


def _scan_answer_blocks(text: str) -> list[tuple[int, int]] | None:
    blocks: list[tuple[int, int]] = []
    position = 0
    while True:
        opening = _ANSWER_OPEN_RE.search(text, position)
        if opening is None:
            return None if _ANSWER_CLOSE_RE.search(text, position) else blocks
        if _ANSWER_CLOSE_RE.search(text, position, opening.start()):
            return None
        closing = _ANSWER_CLOSE_RE.search(text, opening.end())
        if closing is None:
            return None
        if _ANSWER_OPEN_RE.search(text, opening.end(), closing.start()):
            return None
        blocks.append((opening.end(), closing.start()))
        position = closing.end()


def extract_final_answer(text: str, *, allow_unwrapped: bool = False) -> str | None:
    """Return the last complete `<answer>` block's content; never rescue a malformed block.

    Blocks inside a think/reasoning region are removed before scanning, so a reasoning
    answer never counts when a final one exists and never counts on its own. With
    `allow_unwrapped`, the last non-empty line of the remaining text is the fallback.
    """
    if not isinstance(text, str):
        raise TypeError(f"completion must be a string, got {type(text).__name__}")
    outside_reasoning = _REASONING_BLOCK_RE.sub("\n", text)
    if _REASONING_OPEN_RE.search(outside_reasoning):
        return None
    body = strip_reasoning_tokens(outside_reasoning)
    blocks = _scan_answer_blocks(body)
    if blocks is None:
        return None
    if blocks:
        content = body[blocks[-1][0] : blocks[-1][1]].strip()
        return content or None
    if not allow_unwrapped:
        return None
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    return lines[-1] if lines else None


def _match_surface_start(text: str) -> tuple[int, Direction] | None:
    stripped = text.lstrip()
    if not stripped:
        return None
    offset = len(text) - len(stripped)
    folded = stripped.casefold()
    for surface in _SURFACE_BY_LENGTH:
        if surface.isascii():
            if not folded.startswith(surface):
                continue
            end = len(surface)
            if end < len(folded) and folded[end].isalpha():
                continue
            return offset + end, _SURFACE_TABLE[surface]
        if stripped.startswith(surface):
            return offset + len(surface), _SURFACE_TABLE[surface]
    return None


def _reference_after(text: str) -> str | None:
    match = _REFERENCE_RE.match(text)
    if match is None:
        return None
    reference = _clean_role_text(match.group("reference"))
    if reference is None:
        return None
    return _clean_role_text(_strip_tail_fillers(reference))


def _relation_mentions(normalized: str) -> list[_DirectionReading]:
    readings: list[_DirectionReading] = []
    for verb in _RELATION_VERB_RE.finditer(normalized):
        match = _match_surface_start(normalized[verb.end() :])
        if match is None:
            continue
        end = verb.end() + match[0]
        subject = _clean_role_text(normalized[: verb.start()])
        reference = _reference_after(normalized[end:])
        readings.append(_DirectionReading(match[1], subject, reference))
    return readings


def _scan_mentions(normalized: str) -> list[_DirectionReading]:
    readings: list[_DirectionReading] = []
    for surface in _SCAN_SURFACES:
        direction = _SURFACE_TABLE[surface]
        start = 0
        while (index := normalized.find(surface, start)) != -1:
            readings.append(_DirectionReading(direction))
            start = index + len(surface)
    for pattern, direction in _ENGLISH_SCAN_PATTERNS:
        for _ in pattern.finditer(normalized):
            readings.append(_DirectionReading(direction))
    return readings


def _bare_direction(text: str) -> Direction | None:
    parsed = parse_answer(text, AnswerType.DIRECTION, symbolic_surfaces=None)
    if parsed is not None:
        return Direction(str(parsed.value))
    cleaned = clean_surface(text).casefold()
    return _ENGLISH_LOOKUP.get(cleaned) if cleaned else None


def _parse_direction_body(normalized: str) -> tuple[_DirectionReading | None, str]:
    # A relation sentence names its entities, but an entity label can itself contain a
    # direction word; once a relation is found, only relation readings decide ambiguity.
    relation_readings = _relation_mentions(normalized)
    readings = relation_readings or _scan_mentions(normalized)
    directions = {reading.direction for reading in readings}
    if len(directions) > 1:
        return None, "ambiguous"
    if relation_readings:
        reading = next((item for item in relation_readings if item.subject or item.reference), relation_readings[0])
        return reading, "ok"
    if readings:
        return readings[0], "ok"
    direction = _bare_direction(normalized)
    if direction is None:
        return None, "unparsed"
    return _DirectionReading(direction), "ok"


def _parse_direction_complete(normalized: str) -> tuple[_DirectionReading | None, str]:
    if _AMBIGUITY_RE.search(normalized):
        return None, "ambiguous"
    cleaned = _strip_tail_fillers(normalized)
    direction = _bare_direction(cleaned)
    if direction is not None:
        return _DirectionReading(direction), "ok"
    match = _RELATION_FULL_RE.fullmatch(cleaned)
    if match is not None:
        predicate = match.group("predicate")
        resolved = _SURFACE_TABLE.get(predicate) or _SURFACE_TABLE.get(predicate.casefold())
        if resolved is None:
            return None, "unparsed"
        subject = _clean_role_text(match.group("subject"))
        reference = _clean_role_text(match.group("reference")) if match.group("reference") else None
        return _DirectionReading(resolved, subject, reference), "ok"
    arrow = _ARROW_BRACKET_FULL_RE.fullmatch(cleaned)
    if arrow is not None and not _ORDERING_HINT_RE.search(arrow.group("inner")):
        inner, _ = _parse_direction_body(_normalize_text(arrow.group("inner")))
        if inner is None:
            return None, "unparsed"
        subject = inner.subject or _clean_role_text(arrow.group("left"))
        reference = inner.reference or _clean_role_text(arrow.group("right"))
        return _DirectionReading(inner.direction, subject, reference), "ok"
    return None, "unparsed"


def _parse_direction_core(text: str, *, strict: bool = False) -> tuple[_DirectionReading | None, str]:
    normalized = _normalize_text(text)
    if not normalized:
        return None, "unparsed"
    if strict:
        return _parse_direction_complete(normalized)
    if _AMBIGUITY_RE.search(normalized):
        return None, "ambiguous"
    arrow = _ARROW_BRACKET_RE.search(normalized)
    if arrow is not None:
        if _ORDERING_HINT_RE.search(arrow.group("inner")):
            return None, "unparsed"
        inner, _ = _parse_direction_body(_normalize_text(arrow.group("inner")))
        if inner is None:
            return None, "unparsed"
        subject = inner.subject or _clean_role_text(arrow.group("left"))
        reference = inner.reference or _clean_role_text(arrow.group("right"))
        outside = normalized[: arrow.start()] + "\n" + normalized[arrow.end() :]
        outside_readings = [*_relation_mentions(outside), *_scan_mentions(outside)]
        if any(reading.direction is not inner.direction for reading in outside_readings):
            return None, "ambiguous"
        return _DirectionReading(inner.direction, subject, reference), "ok"
    return _parse_direction_body(normalized)


def _axis_tokens(text: str) -> list[str]:
    normalized = _normalize_text(text).casefold()
    tokens: list[str] = []
    index = 0
    while index < len(normalized):
        matched = None
        for term in _ORDER_AXIS_BY_LENGTH:
            if not normalized.startswith(term, index):
                continue
            end = index + len(term)
            if term.isascii() and end < len(normalized) and normalized[end].isalpha():
                continue
            matched = term
            break
        if matched is None:
            index += 1
            continue
        tokens.append(_ORDER_AXIS_TERMS[matched])
        index += len(matched)
    return tokens


def _canonical_order_direction(text: str) -> str | None:
    tokens = _axis_tokens(text)
    return "_to_".join(tokens) if tokens else None


def _strip_order_bracket(normalized: str) -> tuple[str, str | None, bool]:
    match = _TRAILING_PAREN_RE.search(normalized)
    if match is None:
        return normalized, None, False
    inner = match.group("inner").strip()
    if not _ORDERING_HINT_RE.search(inner):
        return normalized, None, False
    direction = _canonical_order_direction(inner)
    if direction is None:
        return normalized, None, True
    return normalized[: match.start()].strip(), direction, False


def _strip_chain_prefix(text: str) -> str:
    cleaned = text
    changed = True
    while changed:
        changed = False
        for prefix in _CHAIN_PREFIXES:
            if cleaned.startswith(prefix) and len(cleaned) > len(prefix):
                cleaned = cleaned[len(prefix) :].lstrip(" \t,;:")
                changed = True
                break
    return cleaned


def _clean_item(text: str) -> str:
    item = _LIST_MARKER_RE.sub("", text.strip())
    item = clean_surface(item)
    if not item:
        return ""
    return _strip_entity_particles(item)


def _split_chain(text: str) -> list[str]:
    if _ARROW_RE.search(text):
        return [part.strip() for part in _ARROW_SPLIT_RE.split(text) if part.strip()]
    return [part.strip() for part in _LIST_SPLIT_RE.split(text) if part.strip()]


def _parse_ordered_core(text: str) -> tuple[_OrderedReading | None, str]:
    normalized = _normalize_lines(text)
    if not normalized:
        return None, "unparsed"
    if _AMBIGUITY_RE.search(normalized):
        return None, "ambiguous"
    rest, direction, bracket_problem = _strip_order_bracket(normalized)
    if bracket_problem:
        return None, "ambiguous"
    parts = _split_chain(_strip_chain_prefix(rest))
    items = tuple(item for item in (_clean_item(part) for part in parts) if item)
    if len(items) < 2:
        return None, "unparsed"
    return _OrderedReading(items, direction), "ok"


def _parse_set_core(text: str, *, strict: bool = False) -> tuple[_SetReading | None, str]:
    normalized = _normalize_lines(text)
    if not normalized:
        return None, "unparsed"
    if _AMBIGUITY_RE.search(normalized):
        return None, "ambiguous"
    parts = [part.strip() for part in _SET_SPLIT_RE.split(normalized) if part.strip()]
    values: list[str] = []
    named: list[str] = []
    for part in parts:
        reading, reason = _parse_direction_complete(part) if strict else _parse_direction_core(part)
        if reading is None:
            if reason == "ambiguous":
                return None, "ambiguous"
            if strict:
                return None, "unparsed"
            continue
        values.append(f"{_DIRECTION_FRAME[reading.direction]}:{reading.direction.value}")
        named.extend(role for role in (reading.subject, reading.reference) if role)
    if not values:
        return None, "unparsed"
    return _SetReading(tuple(sorted(set(values))), tuple(named)), "ok"


def _parse_rendered_core(
    text: str, answer_type: AnswerType, *, strict: bool = False
) -> tuple[_DirectionReading | _OrderedReading | _SetReading | None, str]:
    if answer_type is AnswerType.DIRECTION:
        return _parse_direction_core(text, strict=strict)
    if answer_type is AnswerType.ORDERED:
        return _parse_ordered_core(text)
    return _parse_set_core(text, strict=strict)


def _public_reading(reading: _DirectionReading | _OrderedReading | _SetReading) -> dict[str, object]:
    if isinstance(reading, _DirectionReading):
        return {
            "kind": "direction",
            "value": reading.direction.value,
            "frame": _DIRECTION_FRAME[reading.direction],
            "subject": reading.subject,
            "reference": reading.reference,
        }
    if isinstance(reading, _OrderedReading):
        return {"kind": "ordered", "items": list(reading.items), "direction": reading.direction}
    return {"kind": "set", "values": list(reading.values)}


def _coerce_rendered_type(answer_type: object) -> AnswerType:
    if isinstance(answer_type, AnswerType):
        coerced = answer_type
    elif isinstance(answer_type, str):
        try:
            coerced = AnswerType(answer_type)
        except ValueError as exc:
            raise ValueError(f"unknown answer_type {answer_type!r}") from exc
    else:
        raise TypeError(f"answer_type must be an AnswerType or its value, got {type(answer_type).__name__}")
    if coerced not in _RENDERED_ANSWER_TYPES:
        raise ValueError(f"rendered answers support direction/ordered/set, got {coerced.value!r}")
    return coerced


def _require_gold_mapping(gold: object) -> None:
    if not isinstance(gold, Mapping):
        raise TypeError(f"gold answer must be a mapping, got {type(gold).__name__}")


def _require_gold_kind(gold: Mapping[str, object], answer_type: AnswerType) -> None:
    kind = gold.get("kind")
    if kind is not None and kind != answer_type.value:
        raise ValueError(f"gold answer kind {kind!r} does not match answer_type {answer_type.value!r}")


def _require_entities(entities: object) -> None:
    if entities is not None and not isinstance(entities, Mapping):
        raise TypeError(f"entities must be a mapping or None, got {type(entities).__name__}")


def _parse_unwrapped(
    text: str, answer_type: AnswerType
) -> tuple[_DirectionReading | _OrderedReading | _SetReading | None, str]:
    if _REASONING_MARKER_RE.search(text) or _UNWRAPPED_PROSE_RE.search(text):
        return None, "unparsed"
    normalized = _normalize_text(text)
    if not normalized or len(normalized) > _MAX_UNWRAPPED_ANSWER_CHARS:
        return None, "unparsed"
    if answer_type is AnswerType.DIRECTION:
        if _ARROW_RE.search(normalized):
            return _parse_direction_core(normalized)
        return _parse_direction_complete(normalized)
    if answer_type is AnswerType.ORDERED:
        if not (_ARROW_RE.search(normalized) or _LIST_SPLIT_RE.search(normalized)):
            return None, "unparsed"
        return _parse_ordered_core(normalized)
    return _parse_set_core(normalized, strict=True)


def parse_rendered_answer(
    answer_text: str,
    *,
    answer_type: str,
    gold: dict[str, object],
    entities: dict[str, object] | None,
) -> dict[str, object] | None:
    """Parse the rendered answer for `answer_type`; `None` when it is unparseable or ambiguous.

    A delimited final answer is extracted first, so the same call accepts a completion or
    the already-extracted answer. `gold`/`entities` are the decoded unified contract; only
    their shape is checked here, entity resolution happens in `rendered_verdict`.
    """
    if not isinstance(answer_text, str):
        raise TypeError(f"answer text must be a string, got {type(answer_text).__name__}")
    coerced_type = _coerce_rendered_type(answer_type)
    _require_gold_mapping(gold)
    _require_gold_kind(gold, coerced_type)
    _require_entities(entities)
    designated = extract_final_answer(answer_text)
    reading, _ = _parse_rendered_core(designated if designated is not None else answer_text, coerced_type)
    return None if reading is None else _public_reading(reading)


def _entity_label_th(value: object) -> str:
    if isinstance(value, str):
        label = value
    elif isinstance(value, Mapping):
        label = value.get("label_th")
        if not isinstance(label, str):
            raise ValueError("gold answer entity needs a Thai label_th string")
    else:
        raise TypeError(f"gold answer entity must be a mapping or string, got {type(value).__name__}")
    if not label.strip():
        raise ValueError("gold answer entity needs a non-empty label_th")
    return label


def _direction_gold_entities(gold: Mapping[str, object], entities: object) -> dict[str, str | None]:
    source = entities if isinstance(entities, Mapping) else {}
    labels: dict[str, str | None] = {}
    for role in ("subject", "reference"):
        value = source.get(role) if role in source else None
        if value is None:
            value = gold.get(role)
        labels[role] = _entity_label_th(value) if value is not None else None
    return labels


def _ordered_gold_items(gold: Mapping[str, object], entities: object) -> list[str]:
    items = gold.get("items")
    if items is None and isinstance(entities, Mapping):
        items = entities.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("gold ordered answer needs an items list")
    labels = [_entity_label_th(item) for item in items]
    if len(labels) < 2:
        raise ValueError("gold ordered answer needs at least two items")
    return labels


def _gold_set_symbols(gold: Mapping[str, object]) -> list[str]:
    items = gold.get("items")
    if not isinstance(items, list) or not items:
        raise ValueError("gold set answer needs an items list")
    symbols: list[str] = []
    for item in items:
        symbol = item
        if isinstance(item, Mapping):
            symbol = item.get("symbolic")
            if not isinstance(symbol, str) or not symbol:
                symbol = item.get("value")
        if not isinstance(symbol, str) or not symbol:
            raise ValueError("gold set item needs a non-empty symbolic string")
        symbols.append(symbol)
    if len(set(symbols)) != len(symbols):
        raise ValueError("gold set answer repeats a symbolic value")
    return symbols


def _set_gold_entity_labels(entities: object) -> tuple[str, ...]:
    if not isinstance(entities, Mapping):
        return ()
    labels: list[str] = []
    for role in ("subject", "reference"):
        value = entities.get(role)
        if value is not None:
            labels.append(_entity_label_th(value))
    items = entities.get("items")
    if isinstance(items, list):
        labels.extend(_entity_label_th(item) for item in items)
    return tuple(labels)


def _gold_direction(gold: Mapping[str, object]) -> tuple[Direction, str | None]:
    value = gold.get("value")
    if not isinstance(value, str):
        raise ValueError("gold direction answer needs a string value")
    try:
        direction = Direction(value)
    except ValueError as exc:
        raise ValueError(f"gold direction answer value {value!r} is not a direction") from exc
    frame = gold.get("frame")
    if frame is not None and not isinstance(frame, str):
        raise ValueError("gold direction answer frame must be a string")
    allowed = _FRAME_VALUES.get(frame) if frame is not None else None
    if allowed is not None and value not in allowed:
        raise ValueError(f"gold direction {value!r} is not valid for frame {frame!r}; expected {sorted(allowed)}")
    return direction, frame


def _gold_ordered_direction(gold: Mapping[str, object]) -> str | None:
    label = gold.get("direction")
    if label is None:
        return None
    if not isinstance(label, str) or not label.strip():
        raise ValueError("gold ordered answer direction must be a non-empty string")
    canonical = _canonical_order_direction(label)
    if canonical is None:
        raise ValueError(f"gold ordered answer direction {label!r} names no order")
    return canonical


def _direction_entity_match(reading: _DirectionReading, labels: Mapping[str, str | None]) -> bool | None:
    present = {role: text for role in ("subject", "reference") if (text := getattr(reading, role))}
    if not present:
        return None
    if not any(labels.values()):
        return None
    for role, text in present.items():
        label = labels.get(role)
        if label is not None and not _entity_matches(text, label):
            return False
    return True


def _multi_hop_entity_resolved(reading: _DirectionReading, labels: Mapping[str, str | None]) -> bool:
    role = "subject" if labels.get("subject") is not None else "reference"
    label = labels.get(role)
    named = getattr(reading, role)
    if label is None or named is None:
        return False
    return _entity_matches(named, label)


def _map_gold_index(predicted_key: str, gold_keys: list[str]) -> int | None:
    exact = [index for index, key in enumerate(gold_keys) if key == predicted_key]
    if len(exact) == 1:
        return exact[0]
    if exact:
        return None
    contained = [index for index, key in enumerate(gold_keys) if _contains_as_whole(predicted_key, key)]
    return contained[0] if len(contained) == 1 else None


def _verdict_direction(
    reading: _DirectionReading,
    parsed: dict[str, object],
    gold: Mapping[str, object],
    entities: object,
    task_type: str,
) -> RenderedVerdict:
    direction, frame = _gold_direction(gold)
    labels = _direction_gold_entities(gold, entities)
    entity_match = _direction_entity_match(reading, labels)
    allowed = _FRAME_VALUES.get(frame) if frame is not None else None
    if allowed is not None and reading.direction.value not in allowed:
        return RenderedVerdict(False, "frame_mismatch", parsed, entity_match)
    if reading.direction is not direction:
        return RenderedVerdict(False, "direction_mismatch", parsed, entity_match)
    if entity_match is False:
        return RenderedVerdict(False, "entity_mismatch", parsed, entity_match)
    if task_type == _MULTI_HOP and not _multi_hop_entity_resolved(reading, labels):
        return RenderedVerdict(False, "missing_entity", parsed, entity_match)
    return RenderedVerdict(True, "direction_match", parsed, entity_match)


def _verdict_ordered(
    reading: _OrderedReading, parsed: dict[str, object], gold: Mapping[str, object], entities: object
) -> RenderedVerdict:
    gold_labels = _ordered_gold_items(gold, entities)
    gold_keys = [_entity_key(label) for label in gold_labels]
    gold_direction = _gold_ordered_direction(gold)
    if len(reading.items) != len(gold_keys):
        return RenderedVerdict(False, "item_mismatch", parsed, False)
    mapped = [_map_gold_index(_entity_key(item), gold_keys) for item in reading.items]
    if any(index is None for index in mapped) or len(set(mapped)) != len(mapped):
        return RenderedVerdict(False, "item_mismatch", parsed, False)
    if gold_direction is not None and reading.direction is not None and reading.direction != gold_direction:
        return RenderedVerdict(False, "direction_label_mismatch", parsed, True)
    if mapped != list(range(len(gold_keys))):
        return RenderedVerdict(False, "wrong_order", parsed, True)
    return RenderedVerdict(True, "ordered_match", parsed, True)


def _verdict_set(
    reading: _SetReading, parsed: dict[str, object], gold: Mapping[str, object], entities: object
) -> RenderedVerdict:
    gold_symbols = _gold_set_symbols(gold)
    gold_labels = _set_gold_entity_labels(entities)
    if reading.named_entities and gold_labels:
        if not all(any(_entity_matches(text, label) for label in gold_labels) for text in reading.named_entities):
            return RenderedVerdict(False, "entity_mismatch", parsed, False)
        entity_match: bool | None = True
    else:
        entity_match = None
    if set(reading.values) != set(gold_symbols):
        return RenderedVerdict(False, "set_mismatch", parsed, entity_match)
    return RenderedVerdict(True, "set_match", parsed, entity_match)


def rendered_verdict(
    answer_text: str,
    *,
    answer_type: str,
    gold: dict[str, object],
    entities: dict[str, object] | None,
    task_type: str,
) -> RenderedVerdict:
    """Compare one completion with the rendered gold answer; the final answer is the only one scored.

    A completion without a delimited final answer can still match when `answer_text` is
    itself a structured answer form (a bare direction, arrow form, chain, or two-part set);
    a prose reasoning trace never earns correctness.
    """
    if not isinstance(answer_text, str):
        raise TypeError(f"answer text must be a string, got {type(answer_text).__name__}")
    if not isinstance(task_type, str) or not task_type.strip():
        raise ValueError("task_type must be a non-empty string")
    coerced_type = _coerce_rendered_type(answer_type)
    _require_gold_mapping(gold)
    _require_gold_kind(gold, coerced_type)
    _require_entities(entities)
    designated = extract_final_answer(answer_text)
    if designated is not None:
        reading, reason = _parse_rendered_core(designated, coerced_type)
    else:
        reading, reason = _parse_unwrapped(answer_text, coerced_type)
    if reading is None:
        return RenderedVerdict(False, reason, None, None)
    parsed = _public_reading(reading)
    if coerced_type is AnswerType.DIRECTION:
        return _verdict_direction(reading, parsed, gold, entities, task_type.strip())
    if coerced_type is AnswerType.ORDERED:
        return _verdict_ordered(reading, parsed, gold, entities)
    return _verdict_set(reading, parsed, gold, entities)
