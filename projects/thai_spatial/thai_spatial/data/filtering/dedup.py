"""Exact and perceptual deduplication.

Exact duplicates are found by content hash. Near duplicates use the 64-bit
difference hash compared by Hamming distance: a pair at or below the duplicate
threshold is rejected, and a looser threshold groups images of the same scene so
splits can keep a whole group on one side. Candidate lookup uses four 16-bit band
buckets, so the run stays linear instead of comparing every pair.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, kw_only=True)
class DedupConfig:
    """Hamming-distance thresholds and the band layout for candidate lookup."""

    #: Pairs at or below this distance are treated as the same image.
    duplicate_max_hamming: int = 6
    #: Pairs at or below this distance share a near-duplicate group (split unit).
    group_max_hamming: int = 12
    band_bits: int = 16
    band_count: int = 4

    def __post_init__(self) -> None:
        if not 0 <= self.duplicate_max_hamming <= self.group_max_hamming <= 64:
            raise ValueError("dedup thresholds must satisfy 0 <= duplicate <= group <= 64")
        if self.band_count * self.band_bits != 64:
            raise ValueError("band_count * band_bits must equal 64")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> DedupConfig:
        """Build from YAML, refusing unknown keys."""
        known = {name for name in cls.__dataclass_fields__}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ValueError(f"unknown dedup config key(s): {unknown}")
        return cls(**mapping)


def hamming_hex(first: str, second: str) -> int:
    """Hamming distance between two 16-hex-character 64-bit hashes."""
    return (int(first, 16) ^ int(second, 16)).bit_count()


def near_duplicate_group_id(image_id: str) -> str:
    """Derive a stable group id for an image that starts its own group."""
    digest = hashlib.sha256(image_id.encode("utf-8")).hexdigest()[:12]
    return f"nd_{digest}"


def _bands(hash_hex: str, config: DedupConfig) -> list[int]:
    value = int(hash_hex, 16)
    mask = (1 << config.band_bits) - 1
    return [(value >> (index * config.band_bits)) & mask for index in range(config.band_count)]


@dataclass
class DuplicateMatch:
    """The closest known image a candidate resembles, if any."""

    image_id: str
    hamming: int
    group_id: str | None


class NearDuplicateIndex:
    """Incremental band-LSH index over accepted images' difference hashes."""

    def __init__(self, config: DedupConfig | None = None) -> None:
        self._config = config or DedupConfig()
        self._buckets: dict[tuple[int, int], list[str]] = {}
        self._hashes: dict[str, str] = {}
        self._groups: dict[str, str] = {}

    def add(self, image_id: str, dhash: str, group_id: str | None = None) -> None:
        """Index one accepted image; a group id defaults to a fresh group."""
        if image_id in self._hashes:
            raise ValueError(f"image {image_id!r} is already indexed")
        self._hashes[image_id] = dhash
        self._groups[image_id] = group_id or near_duplicate_group_id(image_id)
        for index, band in enumerate(_bands(dhash, self._config)):
            self._buckets.setdefault((index, band), []).append(image_id)

    def group_of(self, image_id: str) -> str | None:
        """Return the near-duplicate group an indexed image belongs to."""
        return self._groups.get(image_id)

    def find(self, dhash: str, exclude: Iterable[str] = ()) -> DuplicateMatch | None:
        """Return the closest indexed image within the grouping threshold."""
        excluded = set(exclude)
        candidates: set[str] = set()
        for index, band in enumerate(_bands(dhash, self._config)):
            for image_id in self._buckets.get((index, band), ()):
                if image_id not in excluded:
                    candidates.add(image_id)
        best: DuplicateMatch | None = None
        for image_id in candidates:
            distance = hamming_hex(dhash, self._hashes[image_id])
            if distance > self._config.group_max_hamming:
                continue
            if best is None or distance < best.hamming:
                best = DuplicateMatch(image_id=image_id, hamming=distance, group_id=self._groups[image_id])
        return best

    def classify(self, sha256: str, dhash: str, seen_sha256: set[str]) -> tuple[str, DuplicateMatch | None]:
        """Classify a candidate: "exact", "near", "group" or "unique"."""
        if sha256 in seen_sha256:
            return "exact", None
        match = self.find(dhash)
        if match is None:
            return "unique", None
        if match.hamming <= self._config.duplicate_max_hamming:
            return "near", match
        return "group", match

    def __len__(self) -> int:
        return len(self._hashes)


def assign_near_duplicate_groups(
    items: Iterable[tuple[str, str]], config: DedupConfig | None = None
) -> dict[str, str]:
    """Group (image_id, dhash) pairs by Hamming distance, deterministically.

    Groups are keyed by the smallest image id in the group so repeated runs over
    the same records produce the same group ids.
    """
    settings = config or DedupConfig()
    items = list(items)
    parent = {image_id: image_id for image_id, _ in items}

    def find_root(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(first: str, second: str) -> None:
        root_first, root_second = find_root(first), find_root(second)
        if root_first != root_second:
            parent[max(root_first, root_second)] = min(root_first, root_second)

    index = NearDuplicateIndex(settings)
    for image_id, dhash in items:
        match = index.find(dhash)
        if match is not None:
            union(image_id, match.image_id)
        index.add(image_id, dhash)
    groups: dict[str, list[str]] = {}
    for image_id, _ in items:
        groups.setdefault(find_root(image_id), []).append(image_id)
    assignment: dict[str, str] = {}
    for members in groups.values():
        group_id = near_duplicate_group_id(min(members))
        for member in members:
            assignment[member] = group_id
    return assignment
