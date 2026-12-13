"""Deterministic stratified selection over frozen real-image rows.

Every selection is a pure function of the row ids, the requested allocation and the seed: rows are
ranked by a seeded SHA-256 of their id, so the same seed returns the same rows whatever order the
input arrives in. The post-training set builder, the hero curriculum sampler and the medium/hard
split builder can all select through this module instead of each keeping its own RNG schedule.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence


def stable_rank(seed: int, key: str) -> str:
    """The deterministic rank of one row id under a seed; sorts lexicographically and never collides."""
    return hashlib.sha256(f"{seed}\x1f{key}".encode()).hexdigest()


def stratum_label(*values: str | None) -> str:
    """The canonical name of a stratum: the values joined by '/', an absent one shown as 'unknown'."""
    return "/".join(value if value else "unknown" for value in values)


def count_strata[RowT](rows: Sequence[RowT], stratum: Callable[[RowT], str]) -> dict[str, int]:
    """Count rows per stratum, in sorted stratum order."""
    counts: dict[str, int] = {}
    for row in rows:
        name = stratum(row)
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items()))


def allocate_proportional(counts: Mapping[str, int], total: int, *, minimum_one: bool = True) -> dict[str, int]:
    """Split ``total`` across strata in proportion to ``counts``, deterministically.

    Floors the exact shares, then gives the remaining rows to the largest fractional parts (ties
    broken by stratum name). With ``minimum_one`` every non-empty stratum gets a row first when
    ``total`` allows it, so a rare stratum is represented instead of rounded away. A total above the
    candidate count raises: the caller reports the shortfall rather than padding.
    """
    if total < 0:
        raise ValueError(f"a stratified allocation cannot be negative, got {total}")
    population = sum(counts.values())
    if total > population:
        raise ValueError(f"cannot allocate {total} rows from {population} candidates")
    allocation = {name: 0 for name in sorted(counts)}
    if total == 0 or population == 0:
        return allocation
    remaining = total
    if minimum_one:
        for name in allocation:
            if counts[name] > 0 and remaining > 0:
                allocation[name] = 1
                remaining -= 1
    if remaining == 0:
        return allocation
    remaining_population = sum(counts[name] - allocation[name] for name in counts)
    exact = {
        name: (counts[name] - allocation[name]) * remaining / remaining_population if remaining_population else 0.0
        for name in counts
    }
    for name, share in exact.items():
        allocation[name] += math.floor(share)
    unassigned = total - sum(allocation.values())
    ranked = sorted(
        counts,
        key=lambda name: (-(exact[name] - math.floor(exact[name])), name),
    )
    for name in ranked[:unassigned]:
        allocation[name] += 1
    for name, assigned in allocation.items():
        if assigned > counts[name]:
            raise ValueError(f"stratum {name!r} was allocated {assigned} rows but holds {counts[name]}")
    return allocation


def select_stratified[RowT](
    rows: Sequence[RowT],
    *,
    stratum: Callable[[RowT], str],
    allocation: Mapping[str, int],
    seed: int,
    key: Callable[[RowT], str],
) -> list[RowT]:
    """Select exactly ``allocation[stratum]`` rows per stratum and return them sorted by row key.

    Selection inside a stratum is by ``stable_rank``, so the result depends only on the seed and the
    candidate ids, never on input order. An allocation the candidate pool cannot fill raises rather
    than silently shrinking, because a short stratum changes what a sample means.
    """
    groups: dict[str, list[RowT]] = {}
    for row in rows:
        groups.setdefault(stratum(row), []).append(row)
    selected: list[RowT] = []
    for name in sorted(allocation):
        count = allocation[name]
        if count < 0:
            raise ValueError(f"stratum {name!r} cannot take a negative allocation, got {count}")
        candidates = groups.get(name, [])
        if count > len(candidates):
            raise ValueError(
                f"stratum {name!r} was allocated {count} rows but holds only {len(candidates)} candidates"
            )
        ranked = sorted(candidates, key=lambda row: (stable_rank(seed, key(row)), key(row)))
        selected.extend(ranked[:count])
    return sorted(selected, key=key)


def select_main_pool[RowT](
    pool: Sequence[RowT],
    empirical_difficulty: Mapping[str, float],
    *,
    rows: int,
    seed: int,
    key: Callable[[RowT], str],
    anchor: float = 0.5,
) -> list[RowT]:
    """The documented hook for the not-yet-frozen 1,000-question main RL pool.

    Calibration rollouts replace structural guesses with an empirical success rate per question; the
    questions worth training on are the ones whose rate sits closest to ``anchor`` (a non-zero,
    non-perfect success rate still leaves gradient signal). Rows are ranked by distance from the
    anchor, ties broken by ``stable_rank``; every pool row needs a measured rate, since silently
    dropping unmeasured rows would bias the pool.
    """
    if rows < 1:
        raise ValueError(f"the main pool must hold at least one row, got {rows}")
    if rows > len(pool):
        raise ValueError(f"cannot select {rows} main-pool rows from {len(pool)} pool rows")
    missing = [key(row) for row in pool if key(row) not in empirical_difficulty]
    if missing:
        raise ValueError(f"empirical difficulty is missing for {len(missing)} pool row(s), first {missing[0]!r}")
    ranked = sorted(
        pool,
        key=lambda row: (abs(float(empirical_difficulty[key(row)]) - anchor), stable_rank(seed, key(row)), key(row)),
    )
    return sorted(ranked[:rows], key=key)
