"""Semantic answer contracts: what shape of answer a Thai question can accept.

A count cue answers a COUNT, a boolean cue a BOOLEAN, a left/right/above/below choice
a DIRECTION, a "which one" cue one LABEL, and only an explicit ordering request may
carry an ORDERED truth. The module reports violations with stable codes and
canonicalizes surfaces so the natural answer round-trips through the real reward
normalization (`thai_spatial.rewards.normalization`), never a local matcher.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from ..rewards.normalization import (
    BOOLEAN_EXTRA_TH,
    DIRECTION_MISSPELLINGS_TH,
    DIRECTION_SYNONYMS_TH,
    answers_equal,
    clean_surface,
    parse_answer,
)
from ..schemas.qa import AnswerType, Direction, SymbolicAnswer
from ..thai_lexicon import BOOLEAN_ALIASES_TH, DIRECTION_ALIASES_TH, DIRECTION_CANONICAL_TH

Severity = Literal["error", "warning"]

#: Every code `validate_answer_contract` may report; stable, machine-readable names.
ANSWER_CONTRACT_CODES: tuple[str, ...] = (
    "answer_type_mismatch",
    "answer_type_undetermined",
    "answer_th_contradicts_symbolic",
    "answer_th_needs_canonicalization",
    "answer_th_not_normalizable",
    "answer_adds_absent_constraint",
    "comparison_axis_without_direction_ontology",
    "compound_question",
    "count_answer_approximate_or_range",
    "label_answer_is_reasoning",
    "label_answer_names_comparator",
    "ordered_answer_for_single_entity_question",
    "ordered_answer_without_order_cue",
    "ordered_item_not_named_in_question",
)


class AnswerContractQuestion(Protocol):
    """The record fields a contract check reads; `VlmQuestion` and `QARecord` satisfy it."""

    question_th: str
    answer_th: str
    answer_symbolic: SymbolicAnswer


@dataclass(frozen=True, kw_only=True)
class AnswerContractFinding:
    """One semantic contract violation or review warning with a stable code."""

    code: str
    detail: str
    severity: Severity = "error"

    def to_dict(self) -> dict[str, str]:
        """Return the JSON-safe form the pipeline stores on a candidate record."""
        return {"code": self.code, "detail": self.detail, "severity": self.severity}


@dataclass(frozen=True, kw_only=True)
class NormalizedAnswer:
    """A canonical Thai surface and symbolic answer that round-trips through the reward."""

    answer_th: str
    answer_symbolic: SymbolicAnswer
    changes: tuple[str, ...] = ()

    @property
    def changed(self) -> bool:
        """Whether canonicalization actually altered the record's answer."""
        return bool(self.changes)

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe form the pipeline stores on a candidate record."""
        return {
            "answer_th": self.answer_th,
            "answer_symbolic": self.answer_symbolic.to_dict(),
            "changes": list(self.changes),
        }


# ---------------------------------------------------------------------------
# Thai question cues
# ---------------------------------------------------------------------------

_BOOLEAN_CUE_RE = re.compile(r"(?:หรือไม่|หรือเปล่า|ใช่ไหม|ใช่หรือไม่|ไหม|มั้ย)(?=[\s?？]|$|[ครับค่ะคะนะ])")
_COUNT_INTERROGATIVE_RE = re.compile(r"(?:กี่(?!ย)|จำนวน(?:ทั้งสิ้น)?เท่า|เท่าไร|เท่าไหร่)")
_COUNT_INSTRUCTION_RE = re.compile(r"นับจำนวน")
_LOCATION_CUE_RE = re.compile(r"(?:ที่ไหน|ตรงไหน|บริเวณ(?:ใด|ไหน)|ส่วน(?:ใด|ไหน)|ตำแหน่ง(?:ใด|ไหน)|แห่ง(?:ใด|ไหน))")
_DIRECTION_POSITION_RE = re.compile(r"(?:ด้าน|ทาง|ฝั่ง|ทิศ)(?:ใด|ไหน)")
_LABEL_CUE_RE = re.compile(r"(?:สิ่งใด|วัตถุใด|อะไร|ใคร|อันใด|ชิ้นใด|ตัวใด|คนใด|คันใด|หลังใด|องค์ใด|ภาพใด|ผู้ใด|ยี่ห้อใด|แบบใด|ทรงใด)")
_ORDER_ANSWER_RE = re.compile(r"(?:ได้)?ลำดับ(?:ใด|อย่างไร|เป็นอย่างไร|ได้แก่)")
_ORDER_PHRASE_RE = re.compile(r"(?:เรียงลำดับ|จัดลำดับ|ไล่ลำดับ)")
_ORDER_IMPERATIVE_RE = re.compile(r"^\s*(?:จง\s*)?(?:เรียงลำดับ|เรียง|จัดลำดับ|ไล่ลำดับ)")
_ORDINAL_PICK_RE = re.compile(
    r"(?:อยู่|ใน|เป็น|ไว้)?(?:ลำดับ(?:ที่)?(?:แรก|สุดท้าย|ที่หนึ่ง|ที่สอง|ที่สาม|ที่ 1|ที่ 2|ที่ 3)"
    r"|อันดับ(?:แรก|ที่หนึ่ง|ที่สอง|สุดท้าย))"
)
_ANY_LABEL_RE = re.compile(r"(?:ใด|ไหน)")
_OR_CHOICE_RE = re.compile(r"(?<!หรือ)หรือ(?!ไม่|เปล่า)")
_COMPACT_STRIP_RE = re.compile(r"[\s,.;:!?\"'()\[\]{}]+")
_PLURAL_RE = re.compile(r"บ้าง")

#: Direction words grouped by the comparison axis a "A หรือ B" question selects on.
_DIRECTION_AXES: tuple[tuple[str, Direction, tuple[str, ...]], ...] = (
    ("left_right", Direction.LEFT, ("ซ้าย", "ซ้ายมือ")),
    ("left_right", Direction.RIGHT, ("ขวา", "ขวามือ")),
    ("up_down", Direction.ABOVE, ("สูงกว่า", "สูง", "เหนือกว่า", "เหนือ", "ด้านบน", "ข้างบน", "บน")),
    ("up_down", Direction.BELOW, ("ต่ำกว่า", "ต่ำ", "ใต้กว่า", "ใต้", "ด้านล่าง", "ข้างล่าง", "ล่าง")),
    ("front_behind", Direction.FRONT, ("หน้ากว่า", "หน้า")),
    ("front_behind", Direction.BEHIND, ("หลังกว่า", "หลัง")),
    ("inside_outside", Direction.INSIDE, ("ใน",)),
    ("inside_outside", Direction.OUTSIDE, ("นอก",)),
)
#: Comparators the ontology cannot express as a direction; a LABEL answer keeps them.
_UNDIRECTED_COMPARATORS = ("ใกล้กว่า", "ใกล้", "ไกลกว่า", "ไกล", "ใหญ่กว่า", "ใหญ่", "เล็กกว่า", "เล็ก")
_AXIS_FAMILY_DIRECTIONS: dict[str, Direction | None] = {
    family: direction for family, direction, _ in _DIRECTION_AXES
} | {"near_far": None, "size": None}
_PREFIX_WORDS = ("ด้าน", "ทาง", "ฝั่ง", "ข้าง")
#: A bare axis word is only a direction when it does not continue a noun (ชั้นบนสุด).
_THAI_CONSONANT_GUARD = r"(?<![\u0e01-\u0e2e\u0e40-\u0e44\u0e30-\u0e3a])"


def _axis_word_pattern(word: str) -> str:
    prefixed = "(?:" + "|".join(_PREFIX_WORDS) + ")"
    if word in _UNDIRECTED_COMPARATORS or word.endswith("กว่า"):
        return re.escape(word)
    return f"(?:{prefixed}{re.escape(word)}|{_THAI_CONSONANT_GUARD}{re.escape(word)})"


def _build_axis_patterns() -> tuple[tuple[str, Direction | None, re.Pattern[str]], ...]:
    patterns: list[tuple[str, Direction | None, re.Pattern[str]]] = []
    for family, direction, words in _DIRECTION_AXES:
        for word in words:
            patterns.append((family, direction, re.compile(_axis_word_pattern(word))))
    for word in _UNDIRECTED_COMPARATORS:
        family = "near_far" if word.startswith(("ใกล้", "ไกล")) else "size"
        patterns.append((family, None, re.compile(re.escape(word))))
    return tuple(patterns)


_AXIS_PATTERNS = _build_axis_patterns()


def _build_axis_tail_words() -> tuple[tuple[str, str, Direction | None], ...]:
    """Axis surfaces matched directly after "หรือ", where a noun-compound guard is moot."""
    variants: list[tuple[str, str, Direction | None]] = []
    for family, direction, words in _DIRECTION_AXES:
        for word in words:
            variants.append((word, family, direction))
            variants.extend((prefix + word, family, direction) for prefix in _PREFIX_WORDS)
    for word in _UNDIRECTED_COMPARATORS:
        family = "near_far" if word.startswith(("ใกล้", "ไกล")) else "size"
        variants.append((word, family, None))
    return tuple(sorted(variants, key=lambda item: len(item[0]), reverse=True))


_AXIS_TAIL_WORDS = _build_axis_tail_words()


@dataclass(frozen=True, kw_only=True)
class _QuestionCues:
    """Positions of every answer-request cue found in one Thai question."""

    booleans: tuple[int, ...]
    counts: tuple[int, ...]
    labels: tuple[int, ...]
    direction_positions: tuple[int, ...]
    locations: tuple[int, ...]
    orders: tuple[int, ...]
    ordinals: tuple[int, ...]
    choices: tuple[tuple[int, str], ...]
    choice_particle: bool
    plural: bool

    @property
    def single_entity(self) -> bool:
        return bool(self.labels or self.ordinals) and not self.plural


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < span_end and span_start < end for span_start, span_end in spans)


def _axis_mentions(text: str) -> list[tuple[int, int, str, Direction | None]]:
    """Return every direction/comparator word, longest surface first at each site."""
    spans: list[tuple[int, int, str, Direction | None]] = []
    for family, direction, pattern in _AXIS_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.start(), match.end()
            if any(start < span_end and span_start < end for span_start, span_end, _, _ in spans):
                continue
            spans.append((start, end, family, direction))
    return sorted(spans, key=lambda span: span[0])


def _axis_after_or(text: str, position: int) -> tuple[int, str, Direction | None] | None:
    """Match an axis word directly after an "หรือ" separator, where the guard is void."""
    position += len("หรือ")
    tail = text[position:]
    stripped = tail.lstrip()
    offset = position + len(tail) - len(stripped)
    for word, family, direction in _AXIS_TAIL_WORDS:
        if stripped.startswith(word):
            return offset, family, direction
    return None


def _question_cues(question_th: str) -> _QuestionCues:
    """Find the answer-request cues; that is, what the question asks the answer to be."""
    masked: list[tuple[int, int]] = []
    booleans: list[int] = []
    for match in _BOOLEAN_CUE_RE.finditer(question_th):
        booleans.append(match.start())
        masked.append((match.start(), match.end()))
    direction_positions: list[int] = []
    for match in _DIRECTION_POSITION_RE.finditer(question_th):
        direction_positions.append(match.start())
        masked.append((match.start(), match.end()))
    locations: list[int] = []
    for match in _LOCATION_CUE_RE.finditer(question_th):
        locations.append(match.start())
        masked.append((match.start(), match.end()))
    labels: list[int] = []
    for match in _LABEL_CUE_RE.finditer(question_th):
        labels.append(match.start())
        masked.append((match.start(), match.end()))
    orders: list[int] = []
    order_spans: list[tuple[int, int]] = []
    for pattern in (_ORDER_ANSWER_RE, _ORDER_PHRASE_RE, _ORDER_IMPERATIVE_RE):
        for match in pattern.finditer(question_th):
            if _overlaps(match.start(), match.end(), order_spans):
                continue
            orders.append(match.start())
            order_spans.append((match.start(), match.end()))
    masked.extend(order_spans)
    ordinals: list[int] = []
    for match in _ORDINAL_PICK_RE.finditer(question_th):
        ordinals.append(match.start())
        masked.append((match.start(), match.end()))
    for match in _ANY_LABEL_RE.finditer(question_th):
        if _overlaps(match.start(), match.end(), masked):
            continue
        labels.append(match.start())
        masked.append((match.start(), match.end()))
    counts: list[int] = [match.start() for match in _COUNT_INTERROGATIVE_RE.finditer(question_th)]
    if not booleans:
        counts.extend(match.start() for match in _COUNT_INSTRUCTION_RE.finditer(question_th))
    mentions = _axis_mentions(question_th)
    choices: list[tuple[int, str]] = []
    used_choice = False
    for match in re.finditer("หรือ", question_th):
        if _overlaps(match.start(), match.end(), masked):
            continue
        before = [mention for mention in mentions if mention[1] <= match.start() and match.start() - mention[1] <= 16]
        after = _axis_after_or(question_th, match.start())
        if before and after is not None:
            nearest = max(before, key=lambda mention: mention[1])
            if nearest[2] == after[1]:
                choices.append((match.start(), nearest[2]))
                used_choice = True
    choice_particle = not used_choice and bool(_OR_CHOICE_RE.search(question_th))
    return _QuestionCues(
        booleans=tuple(booleans),
        counts=tuple(counts),
        labels=tuple(sorted(labels)),
        direction_positions=tuple(direction_positions),
        locations=tuple(locations),
        orders=tuple(orders),
        ordinals=tuple(ordinals),
        choices=tuple(choices),
        choice_particle=choice_particle,
        plural=bool(_PLURAL_RE.search(question_th)),
    )


def _expected_answer_types(cues: _QuestionCues) -> tuple[AnswerType, ...]:
    expected: list[AnswerType] = []

    def add(answer_type: AnswerType) -> None:
        if answer_type not in expected:
            expected.append(answer_type)

    if cues.orders:
        add(AnswerType.ORDERED)
    if cues.counts:
        add(AnswerType.COUNT)
    if cues.booleans:
        add(AnswerType.BOOLEAN)
    first_label = min((*cues.labels, *cues.locations), default=None)
    for position, family in cues.choices:
        if first_label is not None and first_label < position:
            continue
        if _AXIS_FAMILY_DIRECTIONS[family] is not None:
            add(AnswerType.DIRECTION)
        else:
            add(AnswerType.LABEL)
    if cues.direction_positions:
        add(AnswerType.DIRECTION)
    if cues.locations:
        add(AnswerType.LABEL)
        add(AnswerType.DIRECTION)
    if cues.labels:
        add(AnswerType.LABEL)
    if cues.choice_particle:
        add(AnswerType.LABEL)
    if cues.plural:
        add(AnswerType.SET)
    return tuple(expected)


def expected_answer_types(question_th: str) -> tuple[AnswerType, ...]:
    """Return the answer types the question's Thai cues allow, most specific first.

    The tuple is the contract: a record whose `answer_symbolic.type` is not in it does
    not answer the question that was asked. An empty tuple means no cue was recognized,
    which is reported as `answer_type_undetermined` rather than guessed at.
    """
    return _expected_answer_types(_question_cues(question_th))


# ---------------------------------------------------------------------------
# Reply-surface helpers
# ---------------------------------------------------------------------------


def _compact(text: str) -> str:
    """Comparison key for containment checks: no spaces or punctuation, casefolded."""
    return _COMPACT_STRIP_RE.sub("", clean_surface(text).casefold())


def _evidence_text(question: AnswerContractQuestion) -> str:
    """Grounded labels, visual evidence and question text: what the answer may name."""
    parts = [question.question_th]
    for attribute in ("grounded_labels", "visual_evidence"):
        value = getattr(question, attribute, ()) or ()
        if isinstance(value, list | tuple):
            parts.extend(str(item) for item in value if str(item).strip())
    return " ".join(parts)


def _symbolic_items(answer: SymbolicAnswer) -> list[str]:
    return [str(item) for item in answer.value] if isinstance(answer.value, list) else []


def _surface_for_item(question: AnswerContractQuestion, item: str) -> str:
    """Resolve an ORDERED/SET symbolic item to its Thai surface when the record carries one."""
    surfaces = getattr(question, "symbolic_surfaces", None)
    if isinstance(surfaces, dict):
        for surface in surfaces.get(item, ()):
            cleaned = clean_surface(str(surface))
            if cleaned:
                return cleaned
    return clean_surface(item)


def _named_in_question(question: AnswerContractQuestion, surface: str) -> bool:
    needle = _compact(surface)
    if not needle:
        return False
    return needle in _compact(_evidence_text(question))


_LOCATIVE_RE = re.compile(r"(?:ใต้|บน|ใน|นอก|ระหว่าง|ริม|กลาง|ใกล้|ไกลจาก)([\u0e00-\u0e7f]{2,})")


def _absent_constraints(question: AnswerContractQuestion, text: str) -> list[str]:
    """Locative filters in `text` that the question and its evidence never mention."""
    known = _compact(_evidence_text(question))
    absent: list[str] = []
    for match in _LOCATIVE_RE.finditer(text):
        phrase = match.group(0)
        if _compact(phrase) and _compact(phrase) not in known:
            absent.append(phrase)
    return list(dict.fromkeys(absent))


# ---------------------------------------------------------------------------
# Direction vocabulary shared with the reward normalizer
# ---------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class _DirectionMention:
    start: int
    end: int
    surface: str
    direction: Direction
    prefixed: bool


def _build_direction_surfaces() -> tuple[tuple[str, Direction], ...]:
    lookup: dict[str, Direction] = {}
    for table in (DIRECTION_ALIASES_TH, DIRECTION_SYNONYMS_TH, DIRECTION_MISSPELLINGS_TH):
        for direction, aliases in table.items():
            for alias in aliases:
                cleaned = clean_surface(alias)
                if cleaned and cleaned not in lookup:
                    lookup[cleaned] = direction
    return tuple(sorted(lookup.items(), key=lambda item: len(item[0]), reverse=True))


_DIRECTION_SURFACES = _build_direction_surfaces()


def _direction_mentions(text: str) -> tuple[_DirectionMention, ...]:
    """Every direction surface in `text`, longest form first so "ด้านบน" beats "บน"."""
    spans: list[tuple[int, int, str, Direction]] = []
    for surface, direction in _DIRECTION_SURFACES:
        position = text.find(surface)
        while position != -1:
            end = position + len(surface)
            if not any(position < span_end and span_start < end for span_start, span_end, _, _ in spans):
                spans.append((position, end, surface, direction))
            position = text.find(surface, position + 1)
    mentions = [
        _DirectionMention(
            start=start,
            end=end,
            surface=surface,
            direction=direction,
            prefixed=surface.startswith(_PREFIX_WORDS),
        )
        for start, end, surface, direction in spans
    ]
    return tuple(sorted(mentions, key=lambda mention: mention.start))


_COMPARATOR_DIRECTIONS: tuple[tuple[str, Direction], ...] = (
    ("สูงกว่า", Direction.ABOVE),
    ("เหนือกว่า", Direction.ABOVE),
    ("ต่ำกว่า", Direction.BELOW),
    ("ใต้กว่า", Direction.BELOW),
    ("หน้ากว่า", Direction.FRONT),
    ("หลังกว่า", Direction.BEHIND),
    ("ซ้ายกว่า", Direction.LEFT),
    ("ขวากว่า", Direction.RIGHT),
)


def _comparator_direction(text: str) -> Direction | None:
    """The single spatial comparator ("สูงกว่า" etc.) in `text`, if exactly one appears."""
    directions = [direction for word, direction in _COMPARATOR_DIRECTIONS if word in text]
    return directions[0] if len(set(directions)) == 1 else None


def _canonical_direction_surface(mention: _DirectionMention) -> str:
    """Keep a self-describing direction phrase, otherwise render the canonical surface."""
    if mention.prefixed or mention.surface.endswith("กว่า"):
        return mention.surface
    return DIRECTION_CANONICAL_TH[mention.direction]


# ---------------------------------------------------------------------------
# Rule checks
# ---------------------------------------------------------------------------


def _boolean_canonical(value: bool) -> str:
    return BOOLEAN_ALIASES_TH[value][0]


def _looks_like_reasoning(surface: str) -> bool:
    """Whether a label surface is a sentence with a claim rather than an entity name."""
    return any(
        marker in surface for marker in (" แต่", " เพราะ", " คือ", " โดย", " ซึ่ง", "ที่ระดับ", "ในภาพ", "ดูใหญ่", "ดูเล็ก")
    )


def _count_answer_is_approximate(text: str) -> bool:
    return bool(re.search(r"(?:ประมาณ|ราว|เกือบ|มากกว่า|น้อยกว่า|เกินกว่า|หรือ|\d\s*[-–—~]\s*\d|ตั้งแต่|ถึง)", text))


def _is_comparator_surface(surface: str) -> bool:
    return any(word in surface for word in _UNDIRECTED_COMPARATORS)


def _ordered_contract_findings(question: AnswerContractQuestion, cues: _QuestionCues) -> list[AnswerContractFinding]:
    findings: list[AnswerContractFinding] = []
    items = _symbolic_items(question.answer_symbolic)
    if cues.single_entity:
        findings.append(
            AnswerContractFinding(
                code="ordered_answer_for_single_entity_question",
                detail=(
                    f"the question asks for one entity (label/ordinal cue) but the ground truth is "
                    f"{question.answer_symbolic.type.value} with {len(items)} items {items}"
                ),
            )
        )
    elif question.answer_symbolic.type is AnswerType.ORDERED and not cues.orders:
        findings.append(
            AnswerContractFinding(
                code="ordered_answer_without_order_cue",
                detail=(
                    "the ground truth is ordered but the question never asks to order the items (no เรียงลำดับ/ลำดับ cue)"
                ),
            )
        )
    missing = [
        surface
        for surface in (_surface_for_item(question, item) for item in items)
        if not _named_in_question(question, surface)
    ]
    if missing:
        findings.append(
            AnswerContractFinding(
                code="ordered_item_not_named_in_question",
                detail=f"ordered item(s) {missing} are not named in the question or its evidence",
            )
        )
    absent = [phrase for item in items for phrase in _absent_constraints(question, _surface_for_item(question, item))]
    if absent:
        findings.append(
            AnswerContractFinding(
                code="answer_adds_absent_constraint",
                detail=f"ordered item(s) add constraint(s) {sorted(set(absent))} absent from the question",
            )
        )
    return findings


_OPEN_LABEL_RE = re.compile(r"(?:อะไร|ที่ไหน|ตรงไหน|บริเวณ|ส่วนใด|ตำแหน่ง|แห่งใด)")


def _closed_label_question(question: AnswerContractQuestion, cues: _QuestionCues) -> bool:
    """A "which one" question with candidate entities, as opposed to an open "what/where"."""
    return bool(cues.labels) and not cues.locations and not _OPEN_LABEL_RE.search(question.question_th)


def _label_contract_findings(question: AnswerContractQuestion, cues: _QuestionCues) -> list[AnswerContractFinding]:
    findings: list[AnswerContractFinding] = []
    answer = question.answer_symbolic
    label_th = clean_surface(answer.label_th or "")
    answer_th = clean_surface(question.answer_th)
    if _looks_like_reasoning(label_th) or _looks_like_reasoning(answer_th):
        return [
            AnswerContractFinding(
                code="label_answer_is_reasoning",
                detail=f"label surface {answer_th!r} is a reasoning sentence, not an entity name",
            )
        ]
    if _is_comparator_surface(clean_surface(str(answer.value))) and not any(
        _AXIS_FAMILY_DIRECTIONS[family] is None for _, family in cues.choices
    ):
        findings.append(
            AnswerContractFinding(
                code="label_answer_names_comparator",
                detail=(f"label value {answer.value!r} is a comparator, but a label answer must name an entity"),
            )
        )
    if _closed_label_question(question, cues):
        absent = _absent_constraints(question, answer_th or label_th)
        if absent:
            findings.append(
                AnswerContractFinding(
                    code="answer_adds_absent_constraint",
                    detail=f"label answer adds constraint(s) {absent} absent from the question",
                )
            )
    return findings


def _count_contract_findings(question: AnswerContractQuestion) -> list[AnswerContractFinding]:
    findings: list[AnswerContractFinding] = []
    if _count_answer_is_approximate(clean_surface(question.answer_th)):
        findings.append(
            AnswerContractFinding(
                code="count_answer_approximate_or_range",
                detail=(
                    f"count answer {question.answer_th!r} is an approximation or range, so the count "
                    "ground truth cannot be stated exactly"
                ),
            )
        )
    absent = _absent_constraints(question, clean_surface(question.answer_th))
    if absent:
        findings.append(
            AnswerContractFinding(
                code="answer_adds_absent_constraint",
                detail=f"count answer adds filter(s) {absent} absent from the question",
            )
        )
    return findings


def _compound_finding(cues: _QuestionCues) -> AnswerContractFinding | None:
    components: list[str] = []
    label_requests = len(cues.labels) + len(cues.locations)
    if label_requests >= 2:
        components.append(f"{label_requests} label/location requests")
    if len(cues.counts) >= 2:
        components.append(f"{len(cues.counts)} count requests")
    if len(cues.booleans) >= 2:
        components.append(f"{len(cues.booleans)} boolean requests")
    if len(cues.direction_positions) >= 2:
        components.append(f"{len(cues.direction_positions)} direction requests")
    if cues.orders and any((label_requests, cues.counts, cues.booleans, cues.direction_positions)):
        components.append("an ordering request joined to another answer request")
    if cues.direction_positions and (label_requests or cues.counts or cues.booleans):
        components.append("a direction request joined to another answer request")
    if label_requests and (cues.counts or cues.booleans):
        components.append("a label request joined to another answer request")
    if not components:
        return None
    return AnswerContractFinding(
        code="compound_question",
        detail=(
            "the question requests several answer components ("
            + "; ".join(components)
            + "); this ontology has no compound answer type"
        ),
    )


# ---------------------------------------------------------------------------
# Round-trip and canonicalization
# ---------------------------------------------------------------------------


def _roundtrip_detail(question: AnswerContractQuestion, parsed: SymbolicAnswer | None) -> str:
    answer = question.answer_symbolic
    if parsed is None:
        return f"thai_spatial.rewards.normalization could not read {question.answer_th!r} as {answer.type.value}"
    return (
        f"the reward normalization read {question.answer_th!r} as {parsed.to_dict()!r}, "
        f"but the ground truth is {answer.to_dict()!r}"
    )


def natural_answer_roundtrip(question: AnswerContractQuestion) -> tuple[bool, str]:
    """Whether `answer_th` parses back to `answer_symbolic` under the real reward normalizer.

    Uses `thai_spatial.rewards.normalization.parse_answer` and `answers_equal` as the
    reward does, without reimplementing the parsing rules. Returns `(ok, detail)` where
    `detail` names the parse failure or mismatch.
    """
    parsed = parse_answer(question.answer_th, question.answer_symbolic.type)
    if parsed is not None and answers_equal(parsed, question.answer_symbolic):
        return True, f"the reward normalization reproduces {question.answer_symbolic.to_dict()!r}"
    return False, _roundtrip_detail(question, parsed)


def _boolean_surfaces() -> tuple[str, ...]:
    surfaces = {alias for aliases in BOOLEAN_ALIASES_TH.values() for alias in aliases}
    surfaces.update(BOOLEAN_EXTRA_TH)
    return tuple(
        sorted((clean_surface(surface) for surface in surfaces if clean_surface(surface)), key=len, reverse=True)
    )


_BOOLEAN_SURFACES = _boolean_surfaces()


def _normalize_boolean(question: AnswerContractQuestion) -> NormalizedAnswer | None:
    answer = question.answer_symbolic
    if not isinstance(answer.value, bool):
        return None
    cleaned = clean_surface(question.answer_th)
    parsed = parse_answer(cleaned, AnswerType.BOOLEAN)
    if parsed is not None and parsed.value is answer.value:
        return NormalizedAnswer(answer_th=question.answer_th, answer_symbolic=answer)
    for surface in _BOOLEAN_SURFACES:
        if not cleaned.startswith(surface):
            continue
        if not cleaned[len(surface) :].strip():
            continue
        parsed_surface = parse_answer(surface, AnswerType.BOOLEAN)
        if parsed_surface is not None and parsed_surface.value is answer.value:
            return NormalizedAnswer(
                answer_th=_boolean_canonical(answer.value),
                answer_symbolic=answer,
                changes=("answer_th",),
            )
    question_direction = _comparator_direction(question.question_th)
    answer_direction = _comparator_direction(cleaned)
    if question_direction is not None and answer_direction is not None:
        value = answer_direction is question_direction
        if value is answer.value:
            return NormalizedAnswer(
                answer_th=_boolean_canonical(answer.value),
                answer_symbolic=answer,
                changes=("answer_th",),
            )
    return None


def _normalize_direction(question: AnswerContractQuestion, answer: SymbolicAnswer) -> NormalizedAnswer | None:
    if answer.type is not AnswerType.DIRECTION:
        return None
    parsed = parse_answer(question.answer_th, AnswerType.DIRECTION)
    if parsed is not None and answers_equal(parsed, answer):
        return NormalizedAnswer(answer_th=question.answer_th, answer_symbolic=answer)
    gold = Direction(str(answer.value))
    mentions = [
        mention for mention in _direction_mentions(clean_surface(question.answer_th)) if mention.direction is gold
    ]
    if not mentions:
        return None
    surface = _canonical_direction_surface(mentions[0])
    return NormalizedAnswer(answer_th=surface, answer_symbolic=answer, changes=("answer_th",))


def _normalize_label_to_direction(
    question: AnswerContractQuestion, answer: SymbolicAnswer, expected: tuple[AnswerType, ...]
) -> NormalizedAnswer | None:
    if AnswerType.DIRECTION not in expected or answer.type is not AnswerType.LABEL:
        return None
    value = clean_surface(str(answer.value))
    label = clean_surface(answer.label_th or "")
    answer_text = clean_surface(question.answer_th)
    gold: Direction | None = None
    for surface, direction in _DIRECTION_SURFACES:
        if surface in value or surface in label:
            gold = direction
            break
    if gold is None:
        gold = _comparator_direction(answer_text)
    if gold is None:
        return None
    surface = DIRECTION_CANONICAL_TH[gold]
    for mention in _direction_mentions(answer_text):
        if mention.direction is gold:
            surface = _canonical_direction_surface(mention)
            break
    return NormalizedAnswer(
        answer_th=surface,
        answer_symbolic=SymbolicAnswer(type=AnswerType.DIRECTION, value=gold.value),
        changes=("answer_type", "answer_symbolic", "answer_th"),
    )


def _normalize_label(question: AnswerContractQuestion, answer: SymbolicAnswer) -> NormalizedAnswer | None:
    value = clean_surface(str(answer.value))
    label = clean_surface(answer.label_th or "")
    answer_text = clean_surface(question.answer_th)
    parsed = parse_answer(question.answer_th, AnswerType.LABEL)
    if parsed is not None and answers_equal(parsed, answer) and not _looks_like_reasoning(label):
        return NormalizedAnswer(answer_th=question.answer_th, answer_symbolic=answer)
    if _looks_like_reasoning(label) or _looks_like_reasoning(answer_text):
        candidate = value if any("\u0e00" <= char <= "\u0e7f" for char in value) else label
        if not candidate or _looks_like_reasoning(candidate):
            return None
        canonical = SymbolicAnswer(type=AnswerType.LABEL, value=candidate, label_th=candidate)
        return NormalizedAnswer(
            answer_th=candidate,
            answer_symbolic=canonical,
            changes=("answer_th", "label_th", "answer_symbolic"),
        )
    if answer_text and answer_text != label:
        candidate = label or value
        if not candidate:
            return None
        canonical = SymbolicAnswer(type=AnswerType.LABEL, value=answer.value, label_th=candidate)
        return NormalizedAnswer(
            answer_th=candidate,
            answer_symbolic=canonical,
            changes=("answer_th", "label_th"),
        )
    surface = label or value
    changes = () if clean_surface(question.answer_th) == surface else ("answer_th", "label_th")
    return NormalizedAnswer(answer_th=surface, answer_symbolic=answer, changes=changes)


def _normalize_ordered(question: AnswerContractQuestion) -> NormalizedAnswer | None:
    parsed = parse_answer(question.answer_th, question.answer_symbolic.type)
    if parsed is not None and answers_equal(parsed, question.answer_symbolic):
        return NormalizedAnswer(answer_th=question.answer_th, answer_symbolic=question.answer_symbolic)
    items = [_surface_for_item(question, item) for item in _symbolic_items(question.answer_symbolic)]
    if not items or any(not _named_in_question(question, surface) for surface in items):
        return None
    joined = ", ".join(items)
    return NormalizedAnswer(
        answer_th=joined,
        answer_symbolic=question.answer_symbolic,
        changes=() if clean_surface(question.answer_th) == joined else ("answer_th",),
    )


def _normalize_count(question: AnswerContractQuestion) -> NormalizedAnswer | None:
    answer = question.answer_symbolic
    if isinstance(answer.value, bool) or not isinstance(answer.value, int):
        return None
    parsed = parse_answer(question.answer_th, AnswerType.COUNT)
    if parsed is not None and answers_equal(parsed, answer):
        return NormalizedAnswer(answer_th=question.answer_th, answer_symbolic=answer)
    if _count_answer_is_approximate(clean_surface(question.answer_th)):
        return None
    if _absent_constraints(question, clean_surface(question.answer_th)):
        return None
    return NormalizedAnswer(
        answer_th=str(answer.value),
        answer_symbolic=answer,
        changes=("answer_th",),
    )


def normalize_answer_contract(question: AnswerContractQuestion) -> NormalizedAnswer | None:
    """Canonicalize the answer surface so it round-trips; `None` when it cannot.

    Direction synonyms such as สูงกว่า/เหนือกว่า become the ontology's DIRECTION, a
    supported comparison typed as LABEL becomes DIRECTION, a boolean explained in a
    sentence becomes ใช่/ไม่ใช่, and ORDERED items are joined so the reward splitter
    reads them. Structural violations (compound question, one-entity question with an
    ordered truth, unnamed or approximate items) are never papered over: they return
    `None` instead of a superficially canonical answer.
    """
    cues = _question_cues(question.question_th)
    if _compound_finding(cues) is not None:
        return None
    answer = question.answer_symbolic
    if answer.type is AnswerType.ORDERED:
        if cues.single_entity or not cues.orders:
            return None
        return _normalize_ordered(question)
    expected = _expected_answer_types(cues)
    if expected and answer.type not in expected:
        normalized = _normalize_label_to_direction(question, answer, expected)
        if normalized is not None:
            return normalized
        return None
    if answer.type is AnswerType.BOOLEAN:
        return _normalize_boolean(question)
    if answer.type is AnswerType.DIRECTION:
        return _normalize_direction(question, answer)
    if answer.type is AnswerType.LABEL:
        return _normalize_label(question, answer)
    if answer.type is AnswerType.COUNT:
        return _normalize_count(question)
    return None


def _normalized_roundtrips(normalized: NormalizedAnswer) -> bool:
    parsed = parse_answer(normalized.answer_th, normalized.answer_symbolic.type)
    return parsed is not None and answers_equal(parsed, normalized.answer_symbolic)


# ---------------------------------------------------------------------------
# Public validation
# ---------------------------------------------------------------------------


def validate_answer_contract(question: AnswerContractQuestion) -> list[AnswerContractFinding]:
    """Return the semantic answer-contract findings for one parsed question record.

    Errors reject the record (wrong answer type, compound request, ordered truth for a
    one-entity question, unnamed/approximate items, an answer naming an absent filter,
    a label surface that is reasoning, an answer the reward cannot read). Warnings keep
    the record but ask for canonicalization or record the ontology gap for near/far and
    size comparisons.
    """
    cues = _question_cues(question.question_th)
    answer = question.answer_symbolic
    findings: list[AnswerContractFinding] = []
    expected = _expected_answer_types(cues)
    if not expected:
        findings.append(
            AnswerContractFinding(
                code="answer_type_undetermined",
                detail=f"no answer-type cue was recognized in question {question.question_th!r}",
                severity="warning",
            )
        )
    elif answer.type not in expected:
        findings.append(
            AnswerContractFinding(
                code="answer_type_mismatch",
                detail=(
                    f"the question cues expect {[answer_type.value for answer_type in expected]}, "
                    f"but the symbolic answer is {answer.type.value}"
                ),
            )
        )
    compound = _compound_finding(cues)
    if compound is not None:
        findings.append(compound)
    if answer.type in (AnswerType.ORDERED, AnswerType.SET):
        findings.extend(_ordered_contract_findings(question, cues))
    elif answer.type is AnswerType.COUNT:
        findings.extend(_count_contract_findings(question))
    elif answer.type is AnswerType.LABEL:
        findings.extend(_label_contract_findings(question, cues))
    if any(_AXIS_FAMILY_DIRECTIONS[family] is None for _, family in cues.choices) and (
        answer.type is AnswerType.LABEL and _is_comparator_surface(clean_surface(str(answer.value)))
    ):
        findings.append(
            AnswerContractFinding(
                code="comparison_axis_without_direction_ontology",
                detail=(
                    f"comparison answer {answer.value!r} has no DIRECTION value in the ontology "
                    "(near/far and size comparisons stay LABEL surfaces)"
                ),
                severity="warning",
            )
        )
    roundtrip_ok, roundtrip_detail = natural_answer_roundtrip(question)
    if not roundtrip_ok:
        normalized = normalize_answer_contract(question)
        if normalized is not None and _normalized_roundtrips(normalized):
            findings.append(
                AnswerContractFinding(
                    code="answer_th_needs_canonicalization",
                    detail=f"{roundtrip_detail}; canonical form is {normalized.answer_th!r}",
                    severity="warning",
                )
            )
        elif _answer_contradicts_symbolic(question):
            findings.append(
                AnswerContractFinding(
                    code="answer_th_contradicts_symbolic",
                    detail=roundtrip_detail,
                )
            )
        else:
            findings.append(
                AnswerContractFinding(
                    code="answer_th_not_normalizable",
                    detail=roundtrip_detail,
                )
            )
    return findings


def _answer_contradicts_symbolic(question: AnswerContractQuestion) -> bool:
    """Whether a readable surface value disagrees with the truth (rather than being unreadable)."""
    answer = question.answer_symbolic
    if answer.type in (AnswerType.ORDERED, AnswerType.SET):
        return False
    parsed = parse_answer(question.answer_th, answer.type)
    return parsed is not None and not answers_equal(parsed, answer)


def answer_contract_report(question: AnswerContractQuestion) -> dict[str, Any]:
    """Return the serializable answer-contract record a candidate's `answer_contract` holds."""
    findings = validate_answer_contract(question)
    roundtrip_ok, roundtrip_detail = natural_answer_roundtrip(question)
    normalized = normalize_answer_contract(question)
    return {
        "expected_answer_types": [answer_type.value for answer_type in expected_answer_types(question.question_th)],
        "findings": [finding.to_dict() for finding in findings],
        "clean": not any(finding.severity == "error" for finding in findings),
        "roundtrip_ok": roundtrip_ok,
        "roundtrip_detail": roundtrip_detail,
        "normalized": None if normalized is None else normalized.to_dict(),
    }
