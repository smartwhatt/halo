"""Difficulty scoring on three independent axes.

Compositional difficulty comes from what the program does, perceptual difficulty
from how hard the visual evidence is to read, linguistic difficulty from how hard
the Thai question is to parse. Keeping them separate lets curriculum mixing target
one axis at a time and lets a later policy-rollout calibration replace these
hand-set formulas without changing the record schema.

The question generator calls `score_difficulty(DifficultyFeatures(...))`; the
weights and band cut-offs are tunable from the generation config.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any

from ..schemas import Difficulty, DifficultyBand


@dataclass(frozen=True, kw_only=True)
class DifficultyFeatures:
    """Everything the scorer is allowed to look at for one generated question."""

    program_hops: int = 1
    logical_ops: int = 0
    relation_families: int = 1
    distinct_objects: int = 2
    detection_confidence_mean: float = 1.0
    min_object_area: float = 0.10
    occlusion: bool = False
    depth_layers: int = 1
    template_characters: int = 40
    frame_is_explicit: bool = True
    direction_alias_ambiguity: float = 0.0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Refuse values outside the ranges the formulas assume."""
        if self.program_hops < 1:
            raise ValueError("DifficultyFeatures.program_hops must be at least 1")
        if min(self.logical_ops, self.relation_families, self.distinct_objects, self.depth_layers) < 0:
            raise ValueError("DifficultyFeatures counts must be non-negative")
        if not 0.0 <= self.detection_confidence_mean <= 1.0:
            raise ValueError("DifficultyFeatures.detection_confidence_mean is outside [0, 1]")
        if not 0.0 <= self.min_object_area <= 1.0:
            raise ValueError("DifficultyFeatures.min_object_area is outside [0, 1]")
        if self.template_characters < 0:
            raise ValueError("DifficultyFeatures.template_characters must be non-negative")
        if not 0.0 <= self.direction_alias_ambiguity <= 1.0:
            raise ValueError("DifficultyFeatures.direction_alias_ambiguity is outside [0, 1]")


@dataclass(frozen=True, kw_only=True)
class DifficultyConfig:
    """Tunable weights and band cut-offs for the three axes."""

    #: Compositional sub-weights; the axis is a weighted mean of normalised features.
    hops_weight: float = 0.40
    logical_weight: float = 0.20
    families_weight: float = 0.20
    objects_weight: float = 0.20
    #: A chain of this many hops scores 1.0 on the hop feature.
    hops_at_saturation: int = 3
    logical_ops_at_saturation: int = 3
    families_at_saturation: int = 3
    objects_at_saturation: int = 6

    #: Perceptual sub-weights.
    confidence_weight: float = 0.40
    small_object_weight: float = 0.25
    occlusion_weight: float = 0.20
    depth_weight: float = 0.15
    #: Object area at or below which the small-object feature saturates.
    small_object_area_floor: float = 0.02
    depth_layers_at_saturation: int = 4

    #: Linguistic sub-weights.
    length_weight: float = 0.50
    ambiguity_weight: float = 0.30
    frame_weight: float = 0.20
    template_characters_at_saturation: int = 100

    #: Axis weights for the aggregate score.
    compositional_weight: float = 0.40
    perceptual_weight: float = 0.35
    linguistic_weight: float = 0.25

    #: Overall-score cut-offs for the easy/medium/hard bands; must be increasing.
    band_easy_max: float = 0.34
    band_medium_max: float = 0.66

    def __post_init__(self) -> None:
        """Refuse weights and saturations the formulas cannot use."""
        for name in (
            "hops_at_saturation",
            "logical_ops_at_saturation",
            "families_at_saturation",
            "objects_at_saturation",
            "depth_layers_at_saturation",
        ):
            if getattr(self, name) < 2:
                raise ValueError(f"difficulty config {name} must be at least 2")
        for name in (
            "hops_weight",
            "logical_weight",
            "families_weight",
            "objects_weight",
            "confidence_weight",
            "small_object_weight",
            "occlusion_weight",
            "depth_weight",
            "length_weight",
            "ambiguity_weight",
            "frame_weight",
            "compositional_weight",
            "perceptual_weight",
            "linguistic_weight",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"difficulty config {name} must be non-negative")
        if not 0.0 < self.band_easy_max < self.band_medium_max < 1.0:
            raise ValueError("difficulty band cut-offs must be increasing inside (0, 1)")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> DifficultyConfig:
        """Build a config from YAML, refusing unknown keys and invalid band order."""
        known = {field.name for field in fields(cls)}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ValueError(f"unknown difficulty config key(s): {unknown}")
        return cls(**mapping)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _normalised(count: int, saturation: int) -> float:
    """Map a non-negative count to [0, 1], saturating at `saturation`."""
    if saturation <= 0:
        raise ValueError("saturation must be positive")
    return _clamp(count / saturation)


def _weighted_mean(pairs: list[tuple[float, float]]) -> float:
    total_weight = sum(weight for _, weight in pairs)
    if total_weight <= 0.0:
        raise ValueError("difficulty weights must sum to a positive value")
    return _clamp(sum(value * weight for value, weight in pairs) / total_weight)


def score_difficulty(
    features: DifficultyFeatures,
    config: DifficultyConfig | None = None,
) -> Difficulty:
    """Score one question on the three axes and derive its band.

    Each feature is monotone in its count or difficulty: more hops, more logical
    operators, smaller or less-confident objects, and longer or more ambiguous
    Thai all raise their own axis, so a calibration can later replace the formula
    without changing the record shape.
    """
    features.validate()
    settings = config or DifficultyConfig()
    compositional = _weighted_mean(
        [
            (_normalised(features.program_hops - 1, settings.hops_at_saturation - 1), settings.hops_weight),
            (_normalised(features.logical_ops, settings.logical_ops_at_saturation), settings.logical_weight),
            (
                _normalised(features.relation_families - 1, settings.families_at_saturation - 1),
                settings.families_weight,
            ),
            (_normalised(features.distinct_objects - 1, settings.objects_at_saturation - 1), settings.objects_weight),
        ]
    )
    small_object = _clamp(1.0 - features.min_object_area / settings.small_object_area_floor)
    perceptual = _weighted_mean(
        [
            (1.0 - features.detection_confidence_mean, settings.confidence_weight),
            (small_object, settings.small_object_weight),
            (1.0 if features.occlusion else 0.0, settings.occlusion_weight),
            (_normalised(features.depth_layers - 1, settings.depth_layers_at_saturation - 1), settings.depth_weight),
        ]
    )
    linguistic = _weighted_mean(
        [
            (
                _normalised(features.template_characters, settings.template_characters_at_saturation),
                settings.length_weight,
            ),
            (features.direction_alias_ambiguity, settings.ambiguity_weight),
            (0.0 if features.frame_is_explicit else 1.0, settings.frame_weight),
        ]
    )
    overall = _clamp(
        compositional * settings.compositional_weight
        + perceptual * settings.perceptual_weight
        + linguistic * settings.linguistic_weight
    )
    if overall <= settings.band_easy_max:
        band = DifficultyBand.EASY
    elif overall <= settings.band_medium_max:
        band = DifficultyBand.MEDIUM
    else:
        band = DifficultyBand.HARD
    return Difficulty(
        band=band,
        overall=overall,
        compositional=compositional,
        perceptual=perceptual,
        linguistic=linguistic,
        features={
            "program_hops": float(features.program_hops),
            "logical_ops": float(features.logical_ops),
            "relation_families": float(features.relation_families),
            "distinct_objects": float(features.distinct_objects),
            "detection_confidence_mean": features.detection_confidence_mean,
            "min_object_area": features.min_object_area,
            "occlusion": 1.0 if features.occlusion else 0.0,
            "depth_layers": float(features.depth_layers),
            "template_characters": float(features.template_characters),
            "frame_is_explicit": 1.0 if features.frame_is_explicit else 0.0,
            "direction_alias_ambiguity": features.direction_alias_ambiguity,
        },
    )
