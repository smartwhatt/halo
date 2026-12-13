"""Question identity across sources: exact, normalized and near-duplicate keys.

`question_keys` gives the two hashes that collapse one question across sources;
`QuestionDedup` keeps the accepted questions and reports the exact, normalized or
near duplicate that refuses a candidate; `BenchmarkMatcher` reports a question that
matches a reference GSM8K/MATH question or an upstream benchmark corpus name.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from thai_spatial.data.curation.filters import Rejection
from thai_spatial.data.curation.language import comparison_text, normalize_surface, shingle_hashes

#: Character n-gram size a near-duplicate pair shares.
SHINGLE_CHARS = 8

#: Equal MinHash signature components a pair needs for a near-duplicate report.
SIGNATURE_SIZE = 8

#: Signature components per LSH bucket, and how many buckets each question fills.
BAND_SIZE = 2
BAND_COUNT = SIGNATURE_SIZE // BAND_SIZE

#: Default estimated Jaccard at or above which two questions are near duplicates.
MIN_DUPLICATE_JACCARD = 0.85

#: A leading list number or task number, which some sources add to the question text.
_ENUMERATION_RE = re.compile(r"^(?:\d+\s*[.)]|ข้อ\s*\d+\s*[.:]?|[-•*])\s*")

_MASK_64 = (1 << 64) - 1


@dataclass(frozen=True)
class QuestionKeys:
    """The exact and normalized hashes a question is deduplicated by."""

    exact: str
    normalized: str


@dataclass(frozen=True)
class DuplicateMatch:
    """The accepted question (or benchmark reference) a candidate duplicates and how closely."""

    item_id: str
    jaccard: float


@dataclass(frozen=True)
class BenchmarkMatch:
    """The reference benchmark a question contaminates, and whether exact, normalized or near."""

    reference: str
    kind: str


def _build_permutations(count: int) -> tuple[tuple[int, int], ...]:
    permutations: list[tuple[int, int]] = []
    for index in range(count):
        digest = hashlib.blake2b(f"thai-curation-minhash-{index}".encode(), digest_size=16).digest()
        multiplier = int.from_bytes(digest[:8], "big") | 1
        increment = int.from_bytes(digest[8:], "big")
        permutations.append((multiplier, increment))
    return tuple(permutations)


_PERMUTATIONS = _build_permutations(SIGNATURE_SIZE)


def _signature(text: str) -> tuple[int, ...]:
    shingles = shingle_hashes(text, SHINGLE_CHARS)
    if not shingles:
        return ()
    return tuple(min((multiplier * shingle + increment) & _MASK_64 for shingle in shingles)
                 for multiplier, increment in _PERMUTATIONS)


def _band_key(index: int, signature: tuple[int, ...]) -> tuple[int, ...]:
    return (index, *signature[index * BAND_SIZE : (index + 1) * BAND_SIZE])


def _question_normal_form(question: str) -> str:
    normalized = normalize_surface(question)
    stripped = _ENUMERATION_RE.sub("", normalized)
    return comparison_text(stripped)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def question_keys(question: str) -> QuestionKeys:
    """The exact (whitespace/case-folded) and normalized (punctuation and numbering removed) hashes."""
    exact = _sha256(normalize_surface(question))
    normalized = _sha256(_question_normal_form(question))
    return QuestionKeys(exact=exact, normalized=normalized)


def find_provenance_match(upstream_id: str | None, upstream_source: str | None, patterns: Sequence[str]) -> str | None:
    """The first benchmark corpus name in a row's upstream id or source, or `None`."""
    haystack = " ".join(part for part in (upstream_id, upstream_source) if part).casefold()
    if not haystack:
        return None
    for pattern in patterns:
        if pattern.casefold() in haystack:
            return pattern
    return None


class NearDuplicateIndex:
    """Banded MinHash index over character shingles, answering near-duplicate queries in O(bucket)."""

    def __init__(self, min_jaccard: float = MIN_DUPLICATE_JACCARD) -> None:
        if isinstance(min_jaccard, bool) or not isinstance(min_jaccard, int | float) or not 0.0 < min_jaccard <= 1.0:
            raise ValueError("min_jaccard must be in (0, 1]")
        self._min_jaccard = float(min_jaccard)
        self._signatures: dict[str, tuple[int, ...]] = {}
        self._buckets: dict[tuple[int, ...], list[str]] = {}

    def add(self, item_id: str, text: str) -> None:
        """Index one item; a repeated item id makes the match ambiguous and raises."""
        if item_id in self._signatures:
            raise ValueError(f"item {item_id!r} is already indexed")
        signature = _signature(text)
        self._signatures[item_id] = signature
        for index in range(BAND_COUNT):
            if signature:
                self._buckets.setdefault(_band_key(index, signature), []).append(item_id)

    def find(self, text: str) -> DuplicateMatch | None:
        """The most similar indexed item at or above the threshold, or `None`."""
        signature = _signature(text)
        if not signature:
            return None
        candidates: set[str] = set()
        for index in range(BAND_COUNT):
            candidates.update(self._buckets.get(_band_key(index, signature), ()))
        best: DuplicateMatch | None = None
        for item_id in candidates:
            other = self._signatures[item_id]
            agreement = sum(1 for left, right in zip(signature, other, strict=True) if left == right)
            jaccard = agreement / SIGNATURE_SIZE
            if jaccard < self._min_jaccard:
                continue
            if best is None or jaccard > best.jaccard or (jaccard == best.jaccard and item_id < best.item_id):
                best = DuplicateMatch(item_id=item_id, jaccard=jaccard)
        return best

    def __len__(self) -> int:
        return len(self._signatures)


class QuestionDedup:
    """Exact, normalized and near-duplicate question identity across the whole mixture."""

    def __init__(self, min_jaccard: float = MIN_DUPLICATE_JACCARD) -> None:
        self._exact: set[str] = set()
        self._normalized: set[str] = set()
        self._near = NearDuplicateIndex(min_jaccard)

    def find_duplicate(self, question: str) -> Rejection | None:
        """The duplicate reason `question` repeats an accepted question, or `None`."""
        keys = question_keys(question)
        if keys.exact in self._exact:
            return Rejection.DUPLICATE_EXACT
        if keys.normalized in self._normalized:
            return Rejection.DUPLICATE_NORMALIZED
        if self._near.find(question) is not None:
            return Rejection.DUPLICATE_NEAR
        return None

    def add(self, question: str) -> None:
        """Remember one accepted question for later exact, normalized and near checks."""
        keys = question_keys(question)
        self._exact.add(keys.exact)
        self._normalized.add(keys.normalized)
        self._near.add(keys.exact, question)

    def __len__(self) -> int:
        return len(self._exact)


class BenchmarkMatcher:
    """Reference benchmark questions indexed by exact, normalized and near identity."""

    def __init__(self, references: Mapping[str, Sequence[str]], min_jaccard: float = MIN_DUPLICATE_JACCARD) -> None:
        self._exact: dict[str, str] = {}
        self._normalized: dict[str, str] = {}
        self._near = NearDuplicateIndex(min_jaccard)
        self._reference_of: dict[str, str] = {}
        for reference, questions in references.items():
            for position, question in enumerate(questions):
                item_id = f"{reference}#{position}"
                self._reference_of[item_id] = reference
                keys = question_keys(question)
                self._exact.setdefault(keys.exact, reference)
                self._normalized.setdefault(keys.normalized, reference)
                self._near.add(item_id, question)

    def match(self, question: str) -> BenchmarkMatch | None:
        """The benchmark reference `question` duplicates, or `None`."""
        keys = question_keys(question)
        if keys.exact in self._exact:
            return BenchmarkMatch(reference=self._exact[keys.exact], kind="exact")
        if keys.normalized in self._normalized:
            return BenchmarkMatch(reference=self._normalized[keys.normalized], kind="normalized")
        near = self._near.find(question)
        if near is not None:
            return BenchmarkMatch(reference=self._reference_of[near.item_id], kind="near")
        return None

    def __len__(self) -> int:
        return len(self._reference_of)
