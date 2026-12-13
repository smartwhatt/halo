"""Thai text measures shared by the curation filters and duplicate matching.

`normalize_surface` maps a question or answer to a comparison form (NFKC, Thai
digits transliterated, casefolded, whitespace collapsed); `char_ngrams` and
`ngram_containment` measure shared text; `extract_numbers` names stated values.
Every measure is deterministic and dependency-free.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from decimal import Decimal, InvalidOperation

#: One run of characters two compared texts can share; Thai has no word spaces.
_ALNUM_RUN_RE = re.compile(r"[0-9a-z\u0e00-\u0e7f]+")

#: A numeric literal with optional grouping commas or a decimal fraction.
_NUMBER_RE = re.compile(r"(?<![0-9a-z\u0e00-\u0e7f])\d[\d,]*(?:\.\d+)?")

#: A trailing conjunction, auxiliary or classifier word ends a clause, not a thought.
_TRAILING_CONJUNCTION_RE = re.compile(
    r"(?:และ|หรือ|ที่|ของ|ใน|ให้|ต้อง|ว่า|คือ|แต่|เมื่อ|จาก|ทั้ง|จะ|กำลัง|เพื่อ|โดย|จน|ถ้า|เพราะ|ซึ่ง|ต่อ|กับ)\s*$"
)

_THAI_DIGIT_TRANSLATION = str.maketrans({chr(0x0E50 + value): str(value) for value in range(10)})


def normalize_surface(text: str) -> str:
    """NFKC, Thai digits to ASCII, casefolded, whitespace collapsed; nothing else changes."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    normalized = unicodedata.normalize("NFKC", text).translate(_THAI_DIGIT_TRANSLATION)
    return " ".join(normalized.casefold().split())


def comparison_text(text: str) -> str:
    """The normalized alphanumeric runs of `text`, single-spaced, for n-gram comparison."""
    return " ".join(_ALNUM_RUN_RE.findall(normalize_surface(text)))


def char_ngrams(text: str, size: int = 8) -> Counter[str]:
    """Overlapping character n-grams of `comparison_text(text)`; empty text gives none."""
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError("ngram size must be a positive integer")
    run = comparison_text(text)
    if len(run) < size:
        return Counter([run]) if run else Counter()
    return Counter(run[index : index + size] for index in range(len(run) - size + 1))


def ngram_containment(text: str, reference: str, size: int = 8) -> float:
    """Share of `text`'s n-gram occurrences also present in `reference`, in [0, 1]; empty scores 1.0."""
    grams = char_ngrams(text, size)
    total = sum(grams.values())
    if not total:
        return 1.0
    reference_grams = char_ngrams(reference, size)
    hit = sum(count for gram, count in grams.items() if gram in reference_grams)
    return hit / total


def shingle_hashes(text: str, size: int = 8) -> set[int]:
    """The distinct 64-bit hashes of `comparison_text(text)`'s character n-grams."""
    return {_hash_gram(gram) for gram in char_ngrams(text, size)}


def is_clause_cut(text: str) -> bool:
    """Whether `text` ends on a conjunction or auxiliary word, i.e. mid-clause."""
    return bool(_TRAILING_CONJUNCTION_RE.search(text.rstrip()))


def extract_numbers(text: str) -> set[str]:
    """The distinct numeric values `text` states, canonicalized so `2,152,500` equals `2152500`."""
    numbers: set[str] = set()
    for match in _NUMBER_RE.finditer(normalize_surface(text)):
        raw = match.group(0).replace(",", "").rstrip(".")
        try:
            value = Decimal(raw)
        except InvalidOperation:
            continue
        if value == value.to_integral_value():
            numbers.add(str(value.to_integral_value()))
        else:
            numbers.add(format(value.normalize(), "f"))
    return numbers


def _hash_gram(gram: str) -> int:
    return int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "big")
