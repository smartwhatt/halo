"""Dataset-level candidate balancing: the six-per-image default, targets and retries.

Generation produces several candidates per image; per-candidate checks decide which are
acceptable and this module decides how a dataset built from them should look. It owns
the revised six-candidates-per-image default, the target distributions for answer
types, task types, spatial skills and difficulty bands, the balance report (counts,
shares, target gaps and normalized entropy), the targeted retry decisions for missing
difficulty tiers and underrepresented skills, and a deterministic seeded selection that
balances a candidate pool across images.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from ..schemas.qa import AnswerType, DifficultyBand, TaskType
from .contracts import SpatialPrimitive, VlmQuestion

#: Revised generation default: two candidates per difficulty tier, six per image.
DEFAULT_CANDIDATES_PER_TIER = 2
DEFAULT_CANDIDATES_PER_IMAGE = 6
#: One selected question per difficulty band, mirroring the pipeline's per-image selection.
DEFAULT_SELECTED_PER_IMAGE = len(DifficultyBand)
#: Minimum target-share gap that justifies asking generation for another skill candidate.
DEFAULT_RETRY_MIN_GAP = 0.05
#: Dimension names shared by the target maps, the balance report and retry decisions.
ANSWER_TYPE_DIMENSION = "answer_type"
TASK_TYPE_DIMENSION = "task_type"
SKILL_DIMENSION = "skill"
DIFFICULTY_DIMENSION = "difficulty_band"
BALANCE_DIMENSIONS = (ANSWER_TYPE_DIMENSION, TASK_TYPE_DIMENSION, SKILL_DIMENSION, DIFFICULTY_DIMENSION)
#: Retry reasons a `RetryDecision` records.
MISSING_DIFFICULTY_TIER = "missing_difficulty_tier"
UNDERREPRESENTED_SKILL = "underrepresented_skill"


class BalanceTargetsError(ValueError):
    """A balance target distribution is empty, non-numeric or does not sum to one."""


def _uniform_weights(values: Iterable[str]) -> Mapping[str, float]:
    """Give every distinct value the same share of one target distribution."""
    keys = sorted(set(values))
    if not keys:
        raise BalanceTargetsError("a target distribution needs at least one value")
    weight = 1.0 / len(keys)
    return MappingProxyType({key: weight for key in keys})


#: The three spatial answer shapes the dataset targets; label/set/ordered answers are not balanced on.
DEFAULT_ANSWER_TYPE_TARGETS: Mapping[str, float] = _uniform_weights(
    (AnswerType.BOOLEAN.value, AnswerType.DIRECTION.value, AnswerType.COUNT.value)
)
#: Existence questions are structurally rejected, so no target ever asks generation for one.
DEFAULT_TASK_TYPE_TARGETS: Mapping[str, float] = _uniform_weights(
    task.value for task in TaskType if task is not TaskType.EXISTENCE
)
#: A question's spatial skills are the distinct primitives of its reasoning chain.
DEFAULT_SKILL_TARGETS: Mapping[str, float] = _uniform_weights(primitive.value for primitive in SpatialPrimitive)
DEFAULT_DIFFICULTY_TARGETS: Mapping[str, float] = _uniform_weights(band.value for band in DifficultyBand)


def default_candidate_counts() -> dict[str, int]:
    """Candidates to request per difficulty band for one image under the default allocation."""
    return {band.value: DEFAULT_CANDIDATES_PER_TIER for band in DifficultyBand}


@dataclass(frozen=True, kw_only=True)
class BalanceTargets:
    """Target share per balance dimension; every distribution must sum to one."""

    answer_types: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_ANSWER_TYPE_TARGETS))
    task_types: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_TASK_TYPE_TARGETS))
    skills: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_SKILL_TARGETS))
    difficulty_bands: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_DIFFICULTY_TARGETS))

    def __post_init__(self) -> None:
        for name in ("answer_types", "task_types", "skills", "difficulty_bands"):
            weights = {str(key): float(value) for key, value in getattr(self, name).items()}
            if not weights:
                raise BalanceTargetsError(f"{name} target is empty; every balance dimension needs a value")
            if any(not key for key in weights):
                raise BalanceTargetsError(f"{name} target names an empty value")
            if any(not math.isfinite(weight) or weight < 0.0 for weight in weights.values()):
                raise BalanceTargetsError(f"{name} target weights must be finite and non-negative")
            total = sum(weights.values())
            if not math.isclose(total, 1.0, abs_tol=1e-6):
                raise BalanceTargetsError(f"{name} target weights sum to {total}, not 1")
            object.__setattr__(self, name, MappingProxyType(weights))

    @property
    def distributions(self) -> Mapping[str, Mapping[str, float]]:
        """Every target distribution keyed by `BALANCE_DIMENSIONS`."""
        return MappingProxyType(
            {
                ANSWER_TYPE_DIMENSION: self.answer_types,
                TASK_TYPE_DIMENSION: self.task_types,
                SKILL_DIMENSION: self.skills,
                DIFFICULTY_DIMENSION: self.difficulty_bands,
            }
        )

    def to_dict(self) -> dict[str, dict[str, float]]:
        return {dimension: dict(distribution) for dimension, distribution in self.distributions.items()}


def _require_member(enum_type: type[StrEnum], value: str, field_name: str) -> None:
    """Raise unless `value` is a member of `enum_type`, naming the allowed values."""
    try:
        enum_type(value)
    except ValueError as error:
        allowed = ", ".join(member.value for member in enum_type)
        raise ValueError(f"CandidateProfile.{field_name} {value!r} is not one of: {allowed}") from error


@dataclass(frozen=True, kw_only=True)
class CandidateProfile:
    """One candidate reduced to the dimensions a dataset balance target measures."""

    candidate_id: str
    image_id: str
    answer_type: str
    task_type: str
    difficulty_band: str
    skills: tuple[str, ...] = ()
    score: float = 0.0

    def __post_init__(self) -> None:
        for name in ("candidate_id", "image_id"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"CandidateProfile.{name} must be non-empty")
        _require_member(AnswerType, self.answer_type, "answer_type")
        _require_member(TaskType, self.task_type, "task_type")
        _require_member(DifficultyBand, self.difficulty_band, "difficulty_band")
        if not math.isfinite(self.score):
            raise ValueError("CandidateProfile.score must be finite")
        skills = tuple(sorted({str(skill).strip() for skill in self.skills if str(skill).strip()}))
        object.__setattr__(self, "skills", skills)

    @classmethod
    def from_question(
        cls,
        question: VlmQuestion,
        *,
        candidate_id: str,
        image_id: str,
        score: float = 0.0,
    ) -> CandidateProfile:
        """Derive the balance dimensions from a question's own typed annotations."""
        return cls(
            candidate_id=candidate_id,
            image_id=image_id,
            answer_type=question.answer_symbolic.type.value,
            task_type=question.task_type.value,
            difficulty_band=question.difficulty_band.value,
            skills=tuple(step.primitive.value for step in question.operation_steps),
            score=score,
        )


class RetryKind(StrEnum):
    """Which balance dimension a retry targets."""

    DIFFICULTY_TIER = "difficulty_tier"
    SKILL = "skill"


@dataclass(frozen=True, kw_only=True)
class RetryDecision:
    """One targeted generation retry: which value is missing or underrepresented, and where."""

    kind: RetryKind
    value: str
    reason: str
    gap: float
    observed: int
    image_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "value": self.value,
            "reason": self.reason,
            "gap": round(self.gap, 6),
            "observed": self.observed,
            "image_ids": list(self.image_ids),
        }


@dataclass(frozen=True, kw_only=True)
class DimensionBalance:
    """Observed counts, shares, target gaps and normalized entropy for one dimension."""

    dimension: str
    counts: Mapping[str, int]
    shares: Mapping[str, float]
    targets: Mapping[str, float]
    gaps: Mapping[str, float]
    normalized_entropy: float
    missing: tuple[str, ...]

    @property
    def mean_absolute_gap(self) -> float:
        """Average absolute distance from the target shares; zero is a perfectly balanced dimension."""
        return sum(abs(gap) for gap in self.gaps.values()) / len(self.gaps) if self.gaps else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "counts": dict(self.counts),
            "shares": {value: round(share, 6) for value, share in self.shares.items()},
            "targets": {value: round(target, 6) for value, target in self.targets.items()},
            "gaps": {value: round(gap, 6) for value, gap in self.gaps.items()},
            "normalized_entropy": round(self.normalized_entropy, 6),
            "mean_absolute_gap": round(self.mean_absolute_gap, 6),
            "missing": list(self.missing),
        }


@dataclass(frozen=True, kw_only=True)
class BalanceReport:
    """Dataset-level balance report: per-dimension counts, gaps, entropy and retry decisions."""

    candidates: int
    images: int
    dimensions: Mapping[str, DimensionBalance]
    retries: tuple[RetryDecision, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidates": self.candidates,
            "images": self.images,
            "dimensions": {dimension: balance.to_dict() for dimension, balance in self.dimensions.items()},
            "retries": [decision.to_dict() for decision in self.retries],
        }


def _dimension_values(profile: CandidateProfile) -> dict[str, tuple[str, ...]]:
    """The balance-dimension values one candidate contributes; skills are multi-valued."""
    return {
        ANSWER_TYPE_DIMENSION: (profile.answer_type,),
        TASK_TYPE_DIMENSION: (profile.task_type,),
        SKILL_DIMENSION: profile.skills,
        DIFFICULTY_DIMENSION: (profile.difficulty_band,),
    }


def _image_ids(profiles: Sequence[CandidateProfile]) -> tuple[str, ...]:
    return tuple(sorted({profile.image_id for profile in profiles}))


def _images_missing(
    profiles: Sequence[CandidateProfile],
    dimension: str,
    value: str,
    image_ids: Sequence[str],
) -> tuple[str, ...]:
    """The pool images that currently have no candidate carrying `value` in `dimension`."""
    present = {profile.image_id for profile in profiles if value in _dimension_values(profile)[dimension]}
    return tuple(image_id for image_id in image_ids if image_id not in present)


def _normalized_entropy(counts: Mapping[str, int], categories: Sequence[str]) -> float:
    """Shannon entropy over the categories, divided by the entropy of a uniform spread."""
    total = sum(counts.values())
    if total == 0 or len(categories) < 2:
        return 0.0
    entropy = -sum((count / total) * math.log(count / total) for count in counts.values() if count > 0)
    return min(1.0, entropy / math.log(len(categories)))


def _dimension_balance(
    dimension: str,
    profiles: Sequence[CandidateProfile],
    targets: Mapping[str, float],
) -> DimensionBalance:
    """Build one dimension's counts, shares, target gaps and normalized entropy."""
    counts = Counter(value for profile in profiles for value in _dimension_values(profile)[dimension])
    categories = sorted(set(targets) | set(counts))
    total = sum(counts.values())
    shares = {value: counts[value] / total if total else 0.0 for value in categories}
    target_shares = {value: targets.get(value, 0.0) for value in categories}
    return DimensionBalance(
        dimension=dimension,
        counts=dict(sorted(counts.items())),
        shares=shares,
        targets=target_shares,
        gaps={value: target_shares[value] - shares[value] for value in categories},
        normalized_entropy=_normalized_entropy(counts, categories),
        missing=tuple(sorted(value for value, target in targets.items() if target > 0.0 and counts[value] == 0)),
    )


def _candidate_deficit(
    targets: BalanceTargets,
    counts: Mapping[str, Counter[str]],
    profile: CandidateProfile,
) -> float:
    """How much selecting `profile` would close the current target-share gaps."""
    distributions = targets.distributions
    deficit = 0.0
    for dimension, values in _dimension_values(profile).items():
        total = sum(counts[dimension].values())
        for value in values:
            target = distributions[dimension].get(value, 0.0)
            share = counts[dimension][value] / total if total else 0.0
            deficit += target - share
    return deficit


def _seeded_rank(seed: int, profile: CandidateProfile) -> int:
    """A deterministic tie-break hash: same seed and candidate, same rank, on every run."""
    digest = hashlib.sha256(f"{seed}:{profile.image_id}:{profile.candidate_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def balance_report(
    profiles: Sequence[CandidateProfile],
    *,
    targets: BalanceTargets | None = None,
    min_gap: float = DEFAULT_RETRY_MIN_GAP,
) -> BalanceReport:
    """Report the pool's current distribution against the targets and the retries it needs."""
    targets = targets or BalanceTargets()
    dimensions = {
        dimension: _dimension_balance(dimension, profiles, targets.distributions[dimension])
        for dimension in BALANCE_DIMENSIONS
    }
    return BalanceReport(
        candidates=len(profiles),
        images=len({profile.image_id for profile in profiles}),
        dimensions=MappingProxyType(dimensions),
        retries=retry_decisions(profiles, targets=targets, min_gap=min_gap),
    )


def retry_decisions(
    profiles: Sequence[CandidateProfile],
    *,
    targets: BalanceTargets | None = None,
    image_ids: Sequence[str] | None = None,
    min_gap: float = DEFAULT_RETRY_MIN_GAP,
    limit: int | None = None,
) -> tuple[RetryDecision, ...]:
    """Decide which difficulty tiers and skills another generation attempt should target.

    A difficulty band with a positive target and no candidate in the pool earns a retry;
    a skill earns one when its observed share trails its target by at least `min_gap`. Missing bands
    come first in enum order, then skills from largest gap to smallest, ties by value.
    `image_ids` names the images a retry may cover (default: the pool's own images), and
    each decision lists the images that currently lack its value. `limit` caps the list.
    """
    targets = targets or BalanceTargets()
    if not 0.0 <= min_gap <= 1.0:
        raise ValueError(f"min_gap must be within [0, 1], got {min_gap}")
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")
    pool_images = tuple(sorted(set(image_ids) if image_ids is not None else _image_ids(profiles)))
    decisions: list[RetryDecision] = []
    band_counts = Counter(profile.difficulty_band for profile in profiles)
    for band in DifficultyBand:
        target = targets.difficulty_bands.get(band.value, 0.0)
        if target > 0.0 and band_counts[band.value] == 0:
            decisions.append(
                RetryDecision(
                    kind=RetryKind.DIFFICULTY_TIER,
                    value=band.value,
                    reason=MISSING_DIFFICULTY_TIER,
                    gap=target,
                    observed=0,
                    image_ids=_images_missing(profiles, DIFFICULTY_DIMENSION, band.value, pool_images),
                )
            )
    skill_counts = Counter(skill for profile in profiles for skill in profile.skills)
    total_skills = sum(skill_counts.values())
    underrepresented: list[tuple[float, str, int]] = []
    for skill, target in targets.skills.items():
        observed = skill_counts.get(skill, 0)
        gap = target - (observed / total_skills if total_skills else 0.0)
        if gap >= min_gap:
            underrepresented.append((gap, skill, observed))
    for gap, skill, observed in sorted(underrepresented, key=lambda item: (-item[0], item[1])):
        decisions.append(
            RetryDecision(
                kind=RetryKind.SKILL,
                value=skill,
                reason=UNDERREPRESENTED_SKILL,
                gap=gap,
                observed=observed,
                image_ids=_images_missing(profiles, SKILL_DIMENSION, skill, pool_images),
            )
        )
    return tuple(decisions if limit is None else decisions[:limit])


def select_balanced(
    profiles: Sequence[CandidateProfile],
    *,
    targets: BalanceTargets | None = None,
    limit: int | None = None,
    per_image: int | None = DEFAULT_SELECTED_PER_IMAGE,
    seed: int = 0,
) -> tuple[CandidateProfile, ...]:
    """Select a balanced subset of a candidate pool with deterministic seeded tie-breaks.

    Candidates are ordered by (image id, candidate id) before selection so the result does
    not depend on the input order. Each step adds the candidate whose dimension values
    close the largest target-share gap; ties prefer the higher quality `score` and then a
    seeded hash of the candidate, so one seed always reproduces one selection. `per_image`
    caps how many candidates one image contributes and `limit` caps the selection size.
    """
    targets = targets or BalanceTargets()
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")
    if per_image is not None and per_image < 0:
        raise ValueError(f"per_image must be non-negative, got {per_image}")
    ordered = sorted(profiles, key=lambda profile: (profile.image_id, profile.candidate_id))
    keys = [(profile.image_id, profile.candidate_id) for profile in ordered]
    if len(set(keys)) != len(keys):
        raise ValueError("select_balanced needs a unique (image_id, candidate_id) per candidate")
    if limit == 0:
        return ()
    counts: dict[str, Counter[str]] = {dimension: Counter() for dimension in BALANCE_DIMENSIONS}
    image_counts: Counter[str] = Counter()
    selected: list[CandidateProfile] = []
    remaining = list(ordered)
    while remaining and (limit is None or len(selected) < limit):
        eligible = [
            profile for profile in remaining if per_image is None or image_counts[profile.image_id] < per_image
        ]
        if not eligible:
            break
        chosen = max(
            eligible,
            key=lambda profile: (
                _candidate_deficit(targets, counts, profile),
                profile.score,
                _seeded_rank(seed, profile),
            ),
        )
        selected.append(chosen)
        image_counts[chosen.image_id] += 1
        for dimension, values in _dimension_values(chosen).items():
            counts[dimension].update(values)
        remaining.remove(chosen)
    return tuple(selected)
