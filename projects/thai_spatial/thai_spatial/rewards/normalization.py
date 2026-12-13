"""Deterministic Thai answer normalization: one surface form to one `SymbolicAnswer`.

`parse_answer` maps a cleaned Thai answer onto the requested answer type and returns
`None` for anything empty, ambiguous or written as another type; `answers_equal`
compares two answers by the rule that type defines. Accepted vocabulary comes from
`thai_spatial.thai_lexicon` plus the reward-specific synonyms and misspellings below,
so the generator and the reward can never disagree about a canonical form.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence

from ..schemas import AnswerType, Direction, SymbolicAnswer
from ..thai_lexicon import (
    BOOLEAN_ALIASES_TH,
    CLASSIFIER_TH,
    DEFAULT_CLASSIFIER_TH,
    DIRECTION_ALIASES_TH,
    THAI_DIGITS,
    THAI_NUMBER_WORDS,
)

#: Thai direction synonyms accepted on top of `DIRECTION_ALIASES_TH`.
DIRECTION_SYNONYMS_TH: dict[Direction, tuple[str, ...]] = {
    Direction.LEFT: ("ซีกซ้าย", "ฝั่งซ้าย", "ด้านซ้ายมือ", "ซ้ายสุด"),
    Direction.RIGHT: ("ซีกขวา", "ฝั่งขวา", "ด้านขวามือ", "ขวาสุด"),
    Direction.ABOVE: ("เหนือ", "ด้านเหนือ", "สูงกว่า", "ด้านบนสุด"),
    Direction.BELOW: ("ใต้", "ด้านใต้", "ต่ำกว่า", "ด้านล่างสุด"),
    Direction.FRONT: ("ด้านหน้าสุด", "ข้างหน้าสุด", "ด้านน่า"),
    Direction.BEHIND: ("ด้านหลังสุด", "ข้างหลังสุด", "ด้านหลง"),
    Direction.INSIDE: ("ด้านในสุด", "ข้างในสุด", "ภายในสุด"),
    Direction.OUTSIDE: ("ด้านนอกสุด", "ข้างนอกสุด", "ภายนอกสุด"),
}

#: Common Thai misspellings of direction words, mapped to their intended direction.
DIRECTION_MISSPELLINGS_TH: dict[Direction, tuple[str, ...]] = {
    Direction.LEFT: ("ซาย", "ซ้าม", "ซ้ายมื", "ด่านซ้าย", "ด่านซ้ายมือ", "ด้านซาย"),
    Direction.RIGHT: ("ขว่า", "ขว้ม", "ขวามื", "ด่านขวา", "ด่านขวามือ"),
    Direction.ABOVE: ("ด่านบน", "ด่านบนสุด"),
    Direction.BELOW: ("ด้านล้าง", "ด่านล่าง", "ด่านล้าง", "ด่านล่างสุด"),
    Direction.FRONT: ("ด่านหน้า", "ด่านน่า"),
    Direction.BEHIND: ("ด่านหลัง", "ด่านหลง"),
    Direction.INSIDE: ("ด่านใน", "ด่านในสุด"),
    Direction.OUTSIDE: ("ด่านนอก", "ด่านนอกสุด"),
}

#: Boolean surfaces accepted on top of `BOOLEAN_ALIASES_TH`; negatives are kept first
#: in the lookup so a negated form can never collapse onto its affirmative substring.
BOOLEAN_EXTRA_TH: dict[str, bool] = {
    "ไม่ใช่แล้ว": False,
    "ไม่ใช่เลย": False,
    "ไม่ถูก": False,
    "ไม่เลย": False,
    "ไม่": False,
    "false": False,
    "no": False,
    "ใช่แล้ว": True,
    "ใช่เลย": True,
    "ถูกต้องแล้ว": True,
    "จริงๆ": True,
    "แน่นอน": True,
    "true": True,
    "yes": True,
}

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"), None)

#: NFKC compatibility-decomposes Thai SARA AM (U+0E33) into NIKHAHIT + SARA AA;
#: recomposing keeps one canonical spelling for every word containing "ำ".
_SARA_AM_RE = re.compile("\u0e4d\u0e32")

_REASONING_TOKEN_RE = re.compile(
    r"<\|im_start\|>\s*assistant"
    r"|<\|im_end\|>"
    r"|</?think(?:ing)?\s*>"
    r"|<\|[A-Za-z0-9_]+\|>"
    r"|<｜[^｜\n]{1,64}｜>"
)

_SPACE_RE = re.compile(r"\s+")

_TRIM_CHARS = " \t\r\n.,;:!?…\"'“”‘’()[]{}<>«»《》`*_~|#-–—"

#: A leading ASCII hyphen is kept when it is a negative sign a COUNT must reject.
_LEADING_TRIM_CHARS = _TRIM_CHARS.replace("-", "")

_WRAPPER_PAIRS: tuple[tuple[str, str], ...] = (
    ("(", ")"),
    ("[", "]"),
    ("{", "}"),
    ("“", "”"),
    ("‘", "’"),
    ('"', '"'),
    ("'", "'"),
    ("«", "»"),
    ("「", "」"),
    ("（", "）"),
    ("【", "】"),
    ("《", "》"),
)

_MARKDOWN_WRAPPERS: tuple[str, ...] = ("**", "__", "*", "_", "`")

_POLITE_PARTICLES = tuple(
    sorted(
        {
            "ครับผม",
            "ครับ",
            "ค่ะ",
            "คะ",
            "นะคะ",
            "นะจ๊ะ",
            "นะจ้ะ",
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

_COMMON_PREFIXES: tuple[str, ...] = (
    "คำตอบสุดท้ายคือ",
    "คำตอบสุดท้าย",
    "คำตอบคือ",
    "คำตอบ",
    "ตอบว่า",
    "ตอบ",
    "ดังนั้น",
    "เพราะฉะนั้น",
    "สรุปว่า",
    "สรุป",
)

_BOOLEAN_PREFIXES: tuple[str, ...] = (*_COMMON_PREFIXES, "คือ", "เป็น")

_DIRECTION_PREFIXES: tuple[str, ...] = (
    *_COMMON_PREFIXES,
    "อยู่ที่",
    "อยู่ทาง",
    "อยู่ด้าน",
    "อยู่ข้าง",
    "อยู่ใน",
    "อยู่",
    "ไปทาง",
    "คือ",
    "เป็น",
)

_COUNT_PREFIXES: tuple[str, ...] = (
    *_COMMON_PREFIXES,
    "จำนวนทั้งสิ้น",
    "จำนวน",
    "ทั้งหมด",
    "มี",
    "รวม",
    "ทั้ง",
    "คือ",
)

_LIST_PREFIXES: tuple[str, ...] = (*_COMMON_PREFIXES, "ลำดับคือ", "ลำดับ", "รายการ")

_THAI_DIGIT_TRANSLATION = {ord(glyph): str(value) for value, glyph in enumerate(THAI_DIGITS)}

_ONES_TH: tuple[str, ...] = ("ศูนย์", "หนึ่ง", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า")

_TENS_TH: dict[int, str] = {
    1: "สิบ",
    2: "ยี่สิบ",
    3: "สามสิบ",
    4: "สี่สิบ",
    5: "ห้าสิบ",
    6: "หกสิบ",
    7: "เจ็ดสิบ",
    8: "แปดสิบ",
    9: "เก้าสิบ",
}

_COUNT_CLASSIFIERS = tuple(
    sorted(
        set(CLASSIFIER_TH.values()) | {DEFAULT_CLASSIFIER_TH, "อัน", "ลูก", "คู่", "ชุด", "กลุ่ม", "แถว", "รายการ"},
        key=len,
        reverse=True,
    )
)

_ASCII_DIGITS_RE = re.compile(r"[0-9]+")
_GROUPED_DIGITS_RE = re.compile(r"[0-9]{1,3}(?:,[0-9]{3})+")
_LIST_MARKER_RE = re.compile(r"^(?:\d+[.)]|[-*•])\s*")
_ITEM_SPLIT_RE = re.compile(r"\s*(?:,|;|，|；|>|→|และก็|และ|กับ|แล้วก็|แล้ว)\s*|\n+")


def strip_reasoning_tokens(text: str) -> str:
    """Replace chat and thinking control tokens with whitespace so they never count as text."""
    return _REASONING_TOKEN_RE.sub("\n", text)


def clean_surface(text: str) -> str:
    """Normalize one answer surface: NFKC, no zero-width or control tokens, no wrappers or particles."""
    if not isinstance(text, str):
        raise TypeError(f"answer text must be a string, got {type(text).__name__}")
    cleaned = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    cleaned = _SARA_AM_RE.sub("\u0e33", cleaned)
    cleaned = strip_reasoning_tokens(cleaned)
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    cleaned = _strip_edges(_strip_wrappers(cleaned))
    cleaned = _strip_edges(_strip_particles(cleaned))
    return _SPACE_RE.sub(" ", cleaned).strip()


def _clean_list_text(text: str) -> str:
    cleaned = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    cleaned = _SARA_AM_RE.sub("\u0e33", cleaned)
    cleaned = strip_reasoning_tokens(cleaned).replace("\u00a0", " ")
    lines = (_SPACE_RE.sub(" ", line).strip() for line in cleaned.splitlines())
    return "\n".join(line for line in lines if line)


def parse_answer(
    text: str,
    answer_type: AnswerType,
    *,
    aliases: list[str] | None = None,
    symbolic_surfaces: Mapping[str, Sequence[str]] | None = None,
) -> SymbolicAnswer | None:
    """Parse one Thai surface form as `answer_type`; `None` when it is not exactly that answer.

    `aliases` is the accepted surface set for a LABEL answer, canonical form first.
    `symbolic_surfaces` maps each symbolic item (an object id for SET/ORDERED, the
    symbolic value for LABEL) to its accepted surface strings: SET/ORDERED parsed
    items are translated back to symbolic items, and a LABEL surface that maps to a
    symbolic item is accepted. A surface shared by two symbolic items stays
    ambiguous and never matches, so it cannot produce a false positive.
    """
    answer_type = _coerce_answer_type(answer_type)
    inverse = _build_symbolic_inverse(symbolic_surfaces)
    if answer_type is AnswerType.SET or answer_type is AnswerType.ORDERED:
        items = _split_items(_strip_prefixes(_clean_list_text(text), _LIST_PREFIXES))
        if not items:
            return None
        mapped = _map_items_to_symbolic(items, inverse)
        if answer_type is AnswerType.SET:
            return _parse_set(mapped, answer_type)
        return SymbolicAnswer(type=answer_type, value=mapped)
    cleaned = clean_surface(text)
    if not cleaned:
        return None
    if answer_type is AnswerType.BOOLEAN:
        return _parse_boolean(cleaned, answer_type)
    if answer_type is AnswerType.DIRECTION:
        return _parse_direction(cleaned, answer_type)
    if answer_type is AnswerType.COUNT:
        return _parse_count(cleaned, answer_type)
    if answer_type is AnswerType.LABEL:
        return _parse_label(cleaned, answer_type, aliases, inverse, symbolic_surfaces)
    raise ValueError(f"unsupported answer type {answer_type!r}")


def answers_equal(
    predicted: SymbolicAnswer | None,
    gold: SymbolicAnswer,
    *,
    symbolic_surfaces: Mapping[str, Sequence[str]] | None = None,
) -> bool:
    """Compare a predicted answer with the gold one by the gold type's own rule.

    With `symbolic_surfaces`, item surfaces are translated to their symbolic items
    before a SET/ORDERED comparison and LABEL forms are expanded to the mapped
    symbolic item, so a Thai label can match an object-id gold.
    """
    if predicted is None:
        return False
    predicted_type = _coerce_answer_type(predicted.type)
    gold_type = _coerce_answer_type(gold.type)
    if predicted_type is not gold_type:
        return False
    if gold_type is AnswerType.BOOLEAN:
        return isinstance(predicted.value, bool) and isinstance(gold.value, bool) and predicted.value is gold.value
    if gold_type is AnswerType.COUNT:
        return type(predicted.value) is int and type(gold.value) is int and predicted.value == gold.value
    if gold_type is AnswerType.DIRECTION:
        try:
            return Direction(predicted.value) is Direction(gold.value)
        except (TypeError, ValueError):
            return False
    inverse = _build_symbolic_inverse(symbolic_surfaces)
    if gold_type is AnswerType.LABEL:
        predicted_keys = _label_keys(predicted, inverse, symbolic_surfaces)
        return bool(predicted_keys & _label_keys(gold, inverse, symbolic_surfaces))
    predicted_keys = _item_keys(predicted.value)
    gold_keys = _item_keys(gold.value)
    if predicted_keys is None or not gold_keys:
        return False
    if inverse:
        predicted_keys = [inverse.get(key, key) for key in predicted_keys]
        gold_keys = [inverse.get(key, key) for key in gold_keys]
    if gold_type is AnswerType.SET:
        return set(predicted_keys) == set(gold_keys)
    if gold_type is AnswerType.ORDERED:
        return predicted_keys == gold_keys
    return False


def _coerce_answer_type(answer_type: object) -> AnswerType:
    if isinstance(answer_type, AnswerType):
        return answer_type
    try:
        return AnswerType(answer_type)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise TypeError(f"answer_type must be an AnswerType or its value, got {answer_type!r}") from exc


def _build_symbolic_inverse(symbolic_surfaces: Mapping[str, Sequence[str]] | None) -> dict[str, str]:
    inverse: dict[str, str] = {}
    ambiguous: set[str] = set()
    if not symbolic_surfaces:
        return inverse
    for symbolic_item, surfaces in symbolic_surfaces.items():
        if not isinstance(symbolic_item, str) or not symbolic_item:
            continue
        for surface in (symbolic_item, *surfaces):
            if not isinstance(surface, str):
                continue
            key = _surface_key(surface)
            if not key:
                continue
            existing = inverse.get(key)
            if existing is not None and existing != symbolic_item:
                ambiguous.add(key)
            else:
                inverse[key] = symbolic_item
    for key in ambiguous:
        inverse.pop(key, None)
    return inverse


def _map_items_to_symbolic(items: list[str], inverse: Mapping[str, str]) -> list[str]:
    if not inverse:
        return list(items)
    return [inverse.get(_surface_key(item), item) for item in items]


def _symbolic_canonical_surface(
    symbolic_surfaces: Mapping[str, Sequence[str]] | None,
    symbolic_item: str,
    fallback: str,
) -> str:
    if symbolic_surfaces:
        for surface in symbolic_surfaces.get(symbolic_item, ()):
            if isinstance(surface, str):
                cleaned = clean_surface(surface)
                if cleaned:
                    return cleaned
    return fallback


def _parse_boolean(cleaned: str, answer_type: AnswerType) -> SymbolicAnswer | None:
    value = _BOOLEAN_LOOKUP.get(_strip_prefixes(cleaned, _BOOLEAN_PREFIXES).casefold())
    if value is None:
        return None
    return SymbolicAnswer(type=answer_type, value=value)


def _parse_direction(cleaned: str, answer_type: AnswerType) -> SymbolicAnswer | None:
    direction = _DIRECTION_LOOKUP.get(_strip_prefixes(cleaned, _DIRECTION_PREFIXES))
    if direction is None:
        return None
    return SymbolicAnswer(type=answer_type, value=direction)


def _parse_count(cleaned: str, answer_type: AnswerType) -> SymbolicAnswer | None:
    compact = _strip_prefixes(cleaned, _COUNT_PREFIXES).replace(" ", "")
    compact = compact.translate(_THAI_DIGIT_TRANSLATION)
    compact = _strip_count_classifiers(compact)
    value = _count_value(compact)
    if value is None:
        return None
    return SymbolicAnswer(type=answer_type, value=value)


def _parse_label(
    cleaned: str,
    answer_type: AnswerType,
    aliases: list[str] | None,
    inverse: Mapping[str, str],
    symbolic_surfaces: Mapping[str, Sequence[str]] | None,
) -> SymbolicAnswer | None:
    if inverse:
        symbolic_item = inverse.get(_surface_key(cleaned))
        if symbolic_item is not None:
            label_th = _symbolic_canonical_surface(symbolic_surfaces, symbolic_item, cleaned)
            return SymbolicAnswer(type=answer_type, value=symbolic_item, label_th=label_th)
        if not aliases:
            return None
    if aliases:
        surfaces = [surface for surface in (clean_surface(alias) for alias in aliases) if surface]
        if surfaces:
            canonical = surfaces[0]
            key = _surface_key(cleaned)
            matched = next((surface for surface in surfaces if _surface_key(surface) == key), None)
            if matched is None:
                return None
            return SymbolicAnswer(type=answer_type, value=matched, label_th=canonical)
    value = _strip_prefixes(cleaned, _COMMON_PREFIXES)
    if not value:
        return None
    return SymbolicAnswer(type=answer_type, value=value, label_th=value)


def _parse_set(items: list[str], answer_type: AnswerType) -> SymbolicAnswer | None:
    unique: list[str] = []
    seen: set[str] = set()
    for item in items:
        key = _surface_key(item)
        if key and key not in seen:
            seen.add(key)
            unique.append(item)
    if not unique:
        return None
    return SymbolicAnswer(type=answer_type, value=unique)


def _strip_prefixes(text: str, prefixes: tuple[str, ...]) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in sorted(prefixes, key=len, reverse=True):
            if not text.startswith(prefix) or len(text) == len(prefix):
                continue
            remainder = text[len(prefix) :].lstrip(" \t:：=-–—")
            if remainder:
                text = remainder
                changed = True
                break
    return text


def _strip_wrappers(text: str) -> str:
    for _ in range(3):
        stripped = _strip_one_wrapper(text)
        if stripped == text:
            return text
        text = stripped
    return text


def _strip_one_wrapper(text: str) -> str:
    for opening, closing in _WRAPPER_PAIRS:
        if len(text) >= 2 and text.startswith(opening) and text.endswith(closing):
            inner = text[len(opening) : len(text) - len(closing)].strip()
            if inner:
                return inner
    for marker in _MARKDOWN_WRAPPERS:
        if len(text) > 2 * len(marker) and text.startswith(marker) and text.endswith(marker):
            inner = text[len(marker) : -len(marker)].strip()
            if inner:
                return inner
    return text


def _strip_edges(text: str) -> str:
    text = text.strip()
    while text and text[0] in _LEADING_TRIM_CHARS:
        text = text.lstrip(_LEADING_TRIM_CHARS)
    return text.rstrip(_TRIM_CHARS)


def _strip_particles(text: str) -> str:
    for _ in range(4):
        previous = text
        for particle in _POLITE_PARTICLES:
            if text.endswith(particle) and len(text) > len(particle):
                text = text[: -len(particle)].rstrip(_TRIM_CHARS)
                break
        if text == previous:
            break
    return text


def _strip_count_classifiers(compact: str) -> str:
    changed = True
    while changed:
        changed = False
        for classifier in _COUNT_CLASSIFIERS:
            if compact.endswith(classifier) and len(compact) > len(classifier):
                compact = compact[: -len(classifier)]
                changed = True
                break
    return compact


def _count_value(compact: str) -> int | None:
    if _ASCII_DIGITS_RE.fullmatch(compact):
        value: int | None = int(compact)
    elif _GROUPED_DIGITS_RE.fullmatch(compact):
        value = int(compact.replace(",", ""))
    else:
        value = _THAI_NUMERAL_WORDS.get(compact)
    if value is None or not 0 <= value <= 999:
        return None
    return value


def _split_items(text: str) -> list[str]:
    items: list[str] = []
    for chunk in _ITEM_SPLIT_RE.split(text):
        item = _LIST_MARKER_RE.sub("", chunk.strip())
        item = clean_surface(item)
        if item:
            items.append(item)
    return items


def _surface_key(text: str) -> str:
    return clean_surface(text).casefold()


def _answer_surface_keys(answer: SymbolicAnswer) -> set[str]:
    keys: set[str] = set()
    for value in (answer.value, answer.label_th):
        if isinstance(value, str):
            key = _surface_key(value)
            if key:
                keys.add(key)
    return keys


def _label_keys(
    answer: SymbolicAnswer,
    inverse: Mapping[str, str],
    symbolic_surfaces: Mapping[str, Sequence[str]] | None,
) -> set[str]:
    keys = _answer_surface_keys(answer)
    if not inverse:
        return keys
    for candidate in (answer.value, answer.label_th):
        if not isinstance(candidate, str):
            continue
        symbolic_item = inverse.get(_surface_key(candidate))
        if symbolic_item is None:
            continue
        keys.add(_surface_key(symbolic_item))
        if symbolic_surfaces:
            for surface in symbolic_surfaces.get(symbolic_item, ()):
                if isinstance(surface, str):
                    surface_key = _surface_key(surface)
                    if surface_key:
                        keys.add(surface_key)
    return keys


def _item_keys(items: object) -> list[str] | None:
    if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
        return None
    keys: list[str] = []
    for item in items:
        key = _surface_key(item)
        if not key:
            return None
        keys.append(key)
    return keys


def _thai_numeral_word(value: int) -> str:
    if value < 10:
        return _ONES_TH[value]
    if value < 20:
        remainder = value - 10
        if remainder == 0:
            return "สิบ"
        return "สิบ" + ("เอ็ด" if remainder == 1 else _ONES_TH[remainder])
    tens, remainder = divmod(value, 10)
    prefix = _TENS_TH[tens]
    if remainder == 0:
        return prefix
    return prefix + ("เอ็ด" if remainder == 1 else _ONES_TH[remainder])


def _build_direction_lookup() -> dict[str, Direction]:
    lookup: dict[str, Direction] = {}
    for table in (DIRECTION_ALIASES_TH, DIRECTION_SYNONYMS_TH, DIRECTION_MISSPELLINGS_TH):
        for direction, aliases in table.items():
            for alias in aliases:
                key = clean_surface(alias)
                current = lookup.get(key)
                if current is not None and current is not direction:
                    raise RuntimeError(f"direction alias {alias!r} maps to both {current} and {direction}")
                lookup[key] = direction
    return lookup


def _build_boolean_lookup() -> dict[str, bool]:
    lookup: dict[str, bool] = {}
    for value in (False, True):
        for alias in BOOLEAN_ALIASES_TH[value]:
            lookup[clean_surface(alias).casefold()] = value
    for alias, value in BOOLEAN_EXTRA_TH.items():
        lookup[clean_surface(alias).casefold()] = value
    return lookup


def _build_thai_numeral_words() -> dict[str, int]:
    words: dict[str, int] = {}
    for value in range(100):
        word = _thai_numeral_word(value)
        words[word] = value
        canonical = THAI_NUMBER_WORDS.get(value)
        if canonical is not None and canonical != word:
            raise RuntimeError(f"THAI_NUMBER_WORDS[{value}] is {canonical!r}, the reward parser composes {word!r}")
    for value, word in THAI_NUMBER_WORDS.items():
        words.setdefault(word, value)
    words.setdefault("นึง", 1)
    return words


_DIRECTION_LOOKUP = _build_direction_lookup()
_BOOLEAN_LOOKUP = _build_boolean_lookup()
_THAI_NUMERAL_WORDS = _build_thai_numeral_words()
