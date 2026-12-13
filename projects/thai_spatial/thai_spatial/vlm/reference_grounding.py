"""Entity-reference grounding: did the generator and the blind solver resolve the same objects?

A symbolic answer can agree while the two stages resolved different referents: a soy-sauce
bottle and a fish-sauce bottle can both sit left of the same anchor. This module parses the
optional `referenced_entities` declaration of each stage, validates its normalized bbox and
pointing evidence, and emits machine-readable findings for review.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from ..rewards.normalization import clean_surface
from .contracts import Agreement, VlmOutputError

#: Prompt-fragment version; `prompts/vlm_reference_grounding.md` documents the same version.
REFERENCE_GROUNDING_PROMPT_VERSION = "reference-grounding/1.0"

#: Finding code for a reference both stages resolved independently to the same object.
MATCHED = "matched"
#: Finding code for a generator reference the blind solver never resolved.
MISSING_REFERENCE = "missing_reference"
#: Finding code for a solver reference the generator never declared.
EXTRA_REFERENCE = "extra_reference"
#: Finding code for two matched labels whose distinguishing attributes contradict.
ATTRIBUTE_MISMATCH = "attribute_mismatch"
#: Finding code for one object resolved under two different labels.
LABEL_CONFLICT = "label_conflict"
#: Finding code for two matched labels whose bbox/point evidence disagrees.
GEOMETRY_MISMATCH = "geometry_mismatch"
#: Finding code for bbox/point evidence outside the normalized image contract.
INVALID_GEOMETRY = "invalid_geometry"
#: Every finding code a report may carry, in the order this module groups evidence.
GROUNDING_FINDING_CODES: tuple[str, ...] = (
    MATCHED,
    MISSING_REFERENCE,
    EXTRA_REFERENCE,
    ATTRIBUTE_MISMATCH,
    LABEL_CONFLICT,
    GEOMETRY_MISMATCH,
    INVALID_GEOMETRY,
)
#: Findings that send the reference resolution to review. An extra solver reference is
#: recorded but does not by itself reject: a solver may name an anchor the question uses
#: implicitly, so only a generator reference the solver could not confirm is a conflict.
REVIEW_FINDING_CODES = frozenset(
    {MISSING_REFERENCE, ATTRIBUTE_MISMATCH, LABEL_CONFLICT, GEOMETRY_MISMATCH, INVALID_GEOMETRY}
)
#: bbox IoU below which two boxes are read as different objects.
DEFAULT_MIN_BBOX_IOU = 0.5
#: Normalized point distance above which two points are read as different locations.
DEFAULT_POINT_TOLERANCE = 0.1

#: Appended to the generation prompt; `prompts/vlm_reference_grounding.md` mirrors it.
GENERATOR_REFERENCE_FRAGMENT = """Reference grounding (required for every question):
Add "referenced_entities" to each question object: one entry for every object the
question identifies or compares, in the order the reasoning resolves them. Entry shape:
{"label_th": "<Thai noun phrase>", "attributes": ["<Thai qualifier>"], "bbox": [x1, y1, x2, y2]}
- label_th: the concrete Thai noun for that one visible object. Do not paste the whole
  describing phrase: a green-labelled soy-sauce bottle is label_th "ขวดซีอิ๊ว" with
  attributes ["ฉลากสีเขียว"].
- attributes: the short Thai qualifiers that single this object out among others of the
  same kind (colour, label, print, size, shelf/row). Use [] when the noun alone names it.
- bbox: optional normalized [x1, y1, x2, y2] in 0..1 image coordinates with x1 < x2 and
  y1 < y2, covering the whole visible object. Omit it when the edge is unclear: a wrong
  box is worse than no box.
Never list an object you cannot see, and never enter a region or a question phrase that
is not one object."""

#: Appended to the blind-solve prompt; the solver never sees the generator's declaration.
SOLVER_REFERENCE_FRAGMENT = """Reference evidence (required for the blind solve):
Return "referenced_entities": every object you resolved from the image to answer the
question, each {"label_th": "<Thai noun phrase>", "attributes": ["<Thai qualifier>"],
"point": [x, y]}. Entry order is free.
- Name each object as the image shows it, never by copying a phrase you only assume the
  question author used. If the question says soy sauce and the bottle is fish sauce, the
  label is the fish sauce you see.
- attributes: the short Thai qualifiers you actually used to single the object out
  (colour, label, print, size, shelf/row). Use [] when the noun alone is unambiguous.
- point: optional normalized [x, y] in 0..1 image coordinates marking the object you
  resolved. Omit it when the object has no clear centre.
Never list an object you did not use. Use [] only when the question references no object."""


class GroundingStage(StrEnum):
    """Which VLM stage produced one reference declaration."""

    GENERATOR = "generator"
    SOLVER = "solver"


type Bbox = tuple[float, float, float, float]
type Pointing = tuple[float, float]


@dataclass(frozen=True, kw_only=True)
class ReferencedEntity:
    """One object a stage resolved, with the qualifiers that single it out and optional evidence.

    `label_th` and `attributes` are cleaned through the reward surface normalizer at
    construction. `bbox` and `point` must already be valid normalized geometry, or None;
    the parser records malformed raw geometry as an `invalid_geometry` finding and drops
    it instead of constructing an entity this class would reject.
    """

    label_th: str
    attributes: tuple[str, ...] = ()
    bbox: Bbox | None = None
    point: Pointing | None = None

    def __post_init__(self) -> None:
        label = clean_surface(self.label_th)
        if not label:
            raise ValueError("a referenced entity needs a non-empty label_th")
        object.__setattr__(self, "label_th", label)
        attributes: list[str] = []
        for attribute in self.attributes:
            cleaned = clean_surface(attribute)
            if cleaned and cleaned not in attributes:
                attributes.append(cleaned)
        object.__setattr__(self, "attributes", tuple(attributes))
        if self.bbox is not None:
            bbox = normalize_bbox(self.bbox)
            if bbox is None:
                raise ValueError(f"bbox {self.bbox!r} is not a normalized [x1, y1, x2, y2] box")
            object.__setattr__(self, "bbox", bbox)
        if self.point is not None:
            point = normalize_point(self.point)
            if point is None:
                raise ValueError(f"point {self.point!r} is not a normalized [x, y] point")
            object.__setattr__(self, "point", point)

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe form stored on a candidate record."""
        return {
            "label_th": self.label_th,
            "attributes": list(self.attributes),
            "bbox": None if self.bbox is None else list(self.bbox),
            "point": None if self.point is None else list(self.point),
        }


@dataclass(frozen=True, kw_only=True)
class GroundingFinding:
    """One machine-readable reference-grounding finding with its evidence labels."""

    code: str
    detail: str
    expected: str | None = None
    observed: str | None = None

    def __post_init__(self) -> None:
        if self.code not in GROUNDING_FINDING_CODES:
            raise ValueError(f"unknown grounding finding code {self.code!r}")
        if not self.detail.strip():
            raise ValueError("a grounding finding needs a detail")

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe form stored on a candidate record."""
        return {
            "code": self.code,
            "detail": self.detail,
            "expected": self.expected,
            "observed": self.observed,
        }


@dataclass(frozen=True, kw_only=True)
class ReferenceDeclaration:
    """One stage's parsed `referenced_entities`; `present` is False when the key is absent.

    `findings` holds the `invalid_geometry` findings of this declaration, which the
    comparison merges into its report. A declaration whose key is present but holds an
    empty list is a declaration of no references, not an absent one.
    """

    stage: GroundingStage
    present: bool
    entities: tuple[ReferencedEntity, ...] = ()
    findings: tuple[GroundingFinding, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.stage, GroundingStage):
            raise ValueError(f"stage must be a GroundingStage, got {self.stage!r}")
        if not self.present and (self.entities or self.findings):
            raise ValueError("an absent declaration carries no entities and no findings")

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe form stored on a candidate record."""
        return {
            "stage": self.stage.value,
            "present": self.present,
            "entities": [entity.to_dict() for entity in self.entities],
            "findings": [finding.to_dict() for finding in self.findings],
        }


type ReferenceInput = Mapping[str, Any] | list[Any] | tuple[Any, ...] | ReferenceDeclaration | None


@dataclass(frozen=True, kw_only=True)
class GroundingReport:
    """The reference-resolution verdict for one generated candidate.

    `checked` is False when either stage did not declare its references (or declared an
    empty list), and an unchecked report never requires review: missing evidence is
    unverified, not a disagreement. The thresholds the geometry checks used are recorded
    so a stored report reproduces its own verdict.
    """

    checked: bool
    generator: ReferenceDeclaration
    solver: ReferenceDeclaration
    findings: tuple[GroundingFinding, ...]
    unchecked_reason: str | None = None
    min_bbox_iou: float = DEFAULT_MIN_BBOX_IOU
    point_tolerance: float = DEFAULT_POINT_TOLERANCE

    def __post_init__(self) -> None:
        if not 0.0 < self.min_bbox_iou <= 1.0:
            raise ValueError(f"min_bbox_iou must be within (0, 1], got {self.min_bbox_iou}")
        if not 0.0 <= self.point_tolerance <= 1.0:
            raise ValueError(f"point_tolerance must be within [0, 1], got {self.point_tolerance}")
        if self.checked and self.unchecked_reason is not None:
            raise ValueError("a checked report carries no unchecked_reason")
        if not self.checked and self.unchecked_reason is None:
            raise ValueError("an unchecked report names what was missing")

    @property
    def matches(self) -> tuple[GroundingFinding, ...]:
        """The references both stages resolved independently."""
        return tuple(finding for finding in self.findings if finding.code == MATCHED)

    @property
    def disagreements(self) -> tuple[GroundingFinding, ...]:
        """Every finding that is not a confirmed match, including non-reviewing extras."""
        return tuple(finding for finding in self.findings if finding.code != MATCHED)

    @property
    def review_required(self) -> bool:
        """Whether a review-triggering reference disagreement was found."""
        return self.checked and any(finding.code in REVIEW_FINDING_CODES for finding in self.findings)

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-safe form stored on a candidate record."""
        counts: dict[str, int] = {}
        for finding in self.findings:
            counts[finding.code] = counts.get(finding.code, 0) + 1
        return {
            "checked": self.checked,
            "review_required": self.review_required,
            "unchecked_reason": self.unchecked_reason,
            "finding_counts": counts,
            "findings": [finding.to_dict() for finding in self.findings],
            "generator_entities": [entity.to_dict() for entity in self.generator.entities],
            "solver_entities": [entity.to_dict() for entity in self.solver.entities],
            "min_bbox_iou": self.min_bbox_iou,
            "point_tolerance": self.point_tolerance,
        }


# ---------------------------------------------------------------------------
# Normalized geometry
# ---------------------------------------------------------------------------


def _as_numbers(value: object, count: int) -> tuple[float, ...] | None:
    """Read `count` finite real numbers from a list/tuple, refusing booleans, strings and NaN."""
    if not isinstance(value, list | tuple) or len(value) != count:
        return None
    numbers: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int | float):
            return None
        number = float(item)
        if not math.isfinite(number):
            return None
        numbers.append(number)
    return tuple(numbers)


def is_normalized_bbox(value: object) -> bool:
    """Whether `value` is [x1, y1, x2, y2] with 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1."""
    numbers = _as_numbers(value, 4)
    if numbers is None:
        return False
    x1, y1, x2, y2 = numbers
    return 0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0


def is_normalized_point(value: object) -> bool:
    """Whether `value` is [x, y] with both coordinates within [0, 1]."""
    numbers = _as_numbers(value, 2)
    return numbers is not None and all(0.0 <= number <= 1.0 for number in numbers)


def normalize_bbox(value: object) -> Bbox | None:
    """Return a float bbox after validating the normalized order; None when malformed.

    Only the four bounds above are normalized: integer coordinates become floats. A box
    with reversed edges, coordinates outside [0, 1] or a non-finite value is rejected.
    """
    numbers = _as_numbers(value, 4)
    if numbers is None or not is_normalized_bbox(numbers):
        return None
    x1, y1, x2, y2 = numbers
    return (x1, y1, x2, y2)


def normalize_point(value: object) -> Pointing | None:
    """Return a float [x, y] after validating the normalized image bounds; None when malformed."""
    numbers = _as_numbers(value, 2)
    if numbers is None or not is_normalized_point(numbers):
        return None
    x, y = numbers
    return (x, y)


def bbox_iou(first: tuple[float, ...], second: tuple[float, ...]) -> float:
    """Intersection-over-union of two normalized boxes; 0.0 when they do not overlap.

    Raises `ValueError` when either argument is not a normalized bbox, because two
    malformed boxes have no meaningful overlap to compare.
    """
    first_box = normalize_bbox(first)
    second_box = normalize_bbox(second)
    if first_box is None or second_box is None:
        raise ValueError("bbox_iou needs two normalized [x1, y1, x2, y2] boxes")
    left = max(first_box[0], second_box[0])
    top = max(first_box[1], second_box[1])
    right = min(first_box[2], second_box[2])
    bottom = min(first_box[3], second_box[3])
    if right <= left or bottom <= top:
        return 0.0
    intersection = (right - left) * (bottom - top)
    first_area = (first_box[2] - first_box[0]) * (first_box[3] - first_box[1])
    second_area = (second_box[2] - second_box[0]) * (second_box[3] - second_box[1])
    return intersection / (first_area + second_area - intersection)


def point_inside_bbox(point: tuple[float, ...], bbox: tuple[float, ...], *, margin: float = 0.0) -> bool:
    """Whether a normalized point falls inside a normalized box, widened by `margin`.

    Raises `ValueError` when the point, the box or the margin is malformed; `margin` is a
    normalized fraction of the image added on every side to tolerate pointing error.
    """
    normalized_point = normalize_point(point)
    normalized_bbox_value = normalize_bbox(bbox)
    if normalized_point is None or normalized_bbox_value is None:
        raise ValueError("point_inside_bbox needs a normalized [x, y] point and [x1, y1, x2, y2] box")
    if margin < 0.0 or not math.isfinite(margin):
        raise ValueError(f"margin must be a finite non-negative normalized fraction, got {margin}")
    x1, y1, x2, y2 = normalized_bbox_value
    x, y = normalized_point
    return x1 - margin <= x <= x2 + margin and y1 - margin <= y <= y2 + margin


# ---------------------------------------------------------------------------
# Label, attribute and alias normalization
# ---------------------------------------------------------------------------


def normalize_entity_label(label_th: str) -> str:
    """Return the comparison key of a Thai entity label: reward surface cleaning, casefold, no spaces.

    Reuses `thai_spatial.rewards.normalization.clean_surface` so punctuation wrappers,
    zero-width characters, polite particles and SARA-AM variants normalize exactly as
    they do in the reward. Only exact keys match; there is no substring or similarity
    fallback. Raises `ValueError` when the label normalizes to nothing.
    """
    cleaned = clean_surface(label_th)
    key = cleaned.replace(" ", "").casefold()
    if not key:
        raise ValueError(f"entity label {label_th!r} normalizes to an empty key")
    return key


def _attribute_key(attribute: str) -> str:
    """Comparison key of one Thai attribute: cleaned, casefolded, with the colour marker dropped.

    Dropping "สี" lets the same colour qualifier be written "ฉลากสีเขียว" or "ฉลากเขียว";
    the remaining words must still match exactly.
    """
    return clean_surface(attribute).replace(" ", "").replace("สี", "").casefold()


def _alias_lookup(aliases: Mapping[str, list[str] | tuple[str, ...]] | None) -> dict[str, str]:
    """Map each accepted label surface to its canonical key, dropping surfaces owned by several labels.

    A surface two canonical labels both accept is ambiguous as evidence and never maps,
    mirroring the reward normalizer's ambiguous-surface guard, so an alias can only add a
    true match and never produce a false one.
    """
    if not aliases:
        return {}
    owners: dict[str, set[str]] = {}
    for canonical, surfaces in aliases.items():
        canonical_key = normalize_entity_label(str(canonical))
        owners.setdefault(canonical_key, set()).add(canonical_key)
        for surface in surfaces:
            owners.setdefault(normalize_entity_label(str(surface)), set()).add(canonical_key)
    return {surface: next(iter(owner_set)) for surface, owner_set in owners.items() if len(owner_set) == 1}


def _label_key(entity: ReferencedEntity, alias_lookup: Mapping[str, str]) -> str:
    key = normalize_entity_label(entity.label_th)
    return alias_lookup.get(key, key)


def _attribute_display(entity: ReferencedEntity) -> dict[str, str]:
    """Comparison key -> the cleaned attribute surface it came from."""
    display: dict[str, str] = {}
    for attribute in entity.attributes:
        key = _attribute_key(attribute)
        if key:
            display.setdefault(key, attribute)
    return display


def _attribute_difference(generator: ReferencedEntity, solver: ReferencedEntity) -> tuple[list[str], list[str]] | None:
    """Attributes each side states and the other does not; None when a side states none."""
    expected = _attribute_display(generator)
    observed = _attribute_display(solver)
    if not expected or not observed:
        return None
    expected_only = [surface for key, surface in expected.items() if key not in observed]
    observed_only = [surface for key, surface in observed.items() if key not in expected]
    return expected_only, observed_only


def _attribute_compatibility(generator: ReferencedEntity, solver: ReferencedEntity) -> bool | None:
    """True for compatible attributes, False for a contradiction, None when not comparable.

    A subset on either side is compatible: a solver that confirms the generator's qualifier
    and adds one more has not disagreed, and a solver that names only the shared qualifier
    has not contradicted the generator. A contradiction needs a distinct entry on both
    sides.
    """
    difference = _attribute_difference(generator, solver)
    if difference is None:
        return None
    expected_only, observed_only = difference
    return not (expected_only and observed_only)


def _attribute_mismatch(generator: ReferencedEntity, solver: ReferencedEntity) -> GroundingFinding | None:
    """Contradicting attributes for one matched label; a subset on either side is compatible."""
    difference = _attribute_difference(generator, solver)
    if difference is None:
        return None
    expected_only, observed_only = difference
    if not expected_only or not observed_only:
        return None
    return GroundingFinding(
        code=ATTRIBUTE_MISMATCH,
        detail=(
            f"attributes for {generator.label_th!r} disagree: generator says {expected_only}, "
            f"solver says {observed_only}"
        ),
        expected=generator.label_th,
        observed=solver.label_th,
    )


def _shared_attributes(generator: ReferencedEntity, solver: ReferencedEntity) -> list[str]:
    """Attributes both stages state for entities they named differently (same-object evidence)."""
    expected = _attribute_display(generator)
    observed = _attribute_display(solver)
    return [surface for key, surface in expected.items() if key in observed]


# ---------------------------------------------------------------------------
# Parsing the two stage declarations
# ---------------------------------------------------------------------------


def _parse_attributes(value: object, *, stage: GroundingStage, index: int) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        items: list[object] = [value]
    elif isinstance(value, list | tuple):
        items = list(value)
    else:
        raise VlmOutputError(f"{stage.value} referenced_entities[{index}].attributes must be a list of strings")
    attributes: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise VlmOutputError(f"{stage.value} referenced_entities[{index}].attributes entries must be strings")
        if clean_surface(item):
            attributes.append(item)
    return attributes


def _entity_fields(raw: object, *, stage: GroundingStage, index: int) -> tuple[str, list[str], object, object]:
    """Read label, attributes and raw geometry from one mapping or `ReferencedEntity`."""
    if isinstance(raw, ReferencedEntity):
        return raw.label_th, list(raw.attributes), raw.bbox, raw.point
    if not isinstance(raw, Mapping):
        raise VlmOutputError(f"{stage.value} referenced_entities[{index}] must be an object")
    label = raw.get("label_th")
    if not isinstance(label, str) or not label.strip():
        raise VlmOutputError(f"{stage.value} referenced_entities[{index}].label_th must be a non-empty string")
    attributes = _parse_attributes(raw.get("attributes"), stage=stage, index=index)
    return label, attributes, raw.get("bbox"), raw.get("point")


def _invalid_geometry(stage: GroundingStage, label: str, field_name: str, raw: object) -> GroundingFinding:
    expectation = (
        "normalized [x1, y1, x2, y2] box inside 0..1 with x1 < x2 and y1 < y2"
        if field_name == "bbox"
        else "normalized [x, y] point inside 0..1"
    )
    return GroundingFinding(
        code=INVALID_GEOMETRY,
        detail=f"{stage.value} {field_name} {raw!r} for {label!r} is not a {expectation}",
        expected=label if stage is GroundingStage.GENERATOR else None,
        observed=label if stage is GroundingStage.SOLVER else None,
    )


def _parse_entity(
    raw: object, *, stage: GroundingStage, index: int
) -> tuple[ReferencedEntity, list[GroundingFinding]]:
    """Parse one entity; malformed geometry becomes a finding and is dropped, a missing label raises."""
    label, attributes, raw_bbox, raw_point = _entity_fields(raw, stage=stage, index=index)
    bbox: Bbox | None = None
    point: Pointing | None = None
    invalid: list[tuple[str, object]] = []
    if raw_bbox is not None:
        bbox = normalize_bbox(raw_bbox)
        if bbox is None:
            invalid.append(("bbox", raw_bbox))
    if raw_point is not None:
        point = normalize_point(raw_point)
        if point is None:
            invalid.append(("point", raw_point))
    try:
        entity = ReferencedEntity(label_th=label, attributes=tuple(attributes), bbox=bbox, point=point)
    except ValueError as error:
        raise VlmOutputError(f"{stage.value} referenced_entities[{index}] is malformed: {error}") from error
    findings = [_invalid_geometry(stage, entity.label_th, field_name, raw) for field_name, raw in invalid]
    return entity, findings


def parse_referenced_entities(payload: ReferenceInput, *, stage: GroundingStage) -> ReferenceDeclaration:
    """Parse one stage's `referenced_entities` list into a `ReferenceDeclaration`.

    `payload` is the stage's JSON object (the question object for the generator, the
    solver object for the solver) or the entity list itself. A missing key or `null`
    means the stage did not declare references; a malformed entry raises `VlmOutputError`
    so the pipeline can treat it as a contract violation, while malformed geometry is
    recorded as an `invalid_geometry` finding and dropped from the entity.
    """
    if payload is None:
        return ReferenceDeclaration(stage=stage, present=False)
    if isinstance(payload, Mapping):
        if "referenced_entities" not in payload:
            return ReferenceDeclaration(stage=stage, present=False)
        raw_value = payload["referenced_entities"]
    else:
        raw_value = payload
    if raw_value is None:
        return ReferenceDeclaration(stage=stage, present=False)
    if isinstance(raw_value, Mapping):
        raw_items: list[object] = [raw_value]
    elif isinstance(raw_value, list | tuple):
        raw_items = list(raw_value)
    else:
        raise VlmOutputError(f"{stage.value} referenced_entities must be a list of objects")
    entities: list[ReferencedEntity] = []
    findings: list[GroundingFinding] = []
    for index, raw in enumerate(raw_items, start=1):
        entity, entity_findings = _parse_entity(raw, stage=stage, index=index)
        entities.append(entity)
        findings.extend(entity_findings)
    return ReferenceDeclaration(
        stage=stage,
        present=True,
        entities=tuple(entities),
        findings=tuple(findings),
    )


def _declaration(value: ReferenceInput, *, stage: GroundingStage) -> ReferenceDeclaration:
    """Coerce raw payloads, entity lists and declarations into one stage's declaration."""
    if isinstance(value, ReferenceDeclaration):
        if value.stage is not stage:
            raise ValueError(f"a {stage.value} declaration is required, got a {value.stage.value} declaration")
        return value
    if value is None or isinstance(value, Mapping | list | tuple):
        return parse_referenced_entities(value, stage=stage)
    raise TypeError(
        "a reference input must be a stage payload, an entity list or a ReferenceDeclaration, "
        f"got {type(value).__name__}"
    )


# ---------------------------------------------------------------------------
# Comparing the two resolutions
# ---------------------------------------------------------------------------


def _compare_geometry(
    generator: ReferencedEntity,
    solver: ReferencedEntity,
    *,
    min_bbox_iou: float,
    point_tolerance: float,
) -> tuple[bool | None, str]:
    """Compare whatever normalized geometry both entities carry; `(None, "")` when nothing is comparable.

    Both boxes compare by IoU; a box against a point compares by containment widened by
    `point_tolerance` so a small pointing error still agrees; two points compare by
    distance. A bbox wins over a point when a stage supplied both.
    """
    if generator.bbox is not None and solver.bbox is not None:
        iou = bbox_iou(generator.bbox, solver.bbox)
        return iou >= min_bbox_iou, f"bbox IoU {iou:.2f} (threshold {min_bbox_iou:.2f})"
    if generator.bbox is not None and solver.point is not None:
        inside = point_inside_bbox(solver.point, generator.bbox, margin=point_tolerance)
        side = "inside" if inside else "outside"
        return inside, f"solver point {side} the generator bbox"
    if solver.bbox is not None and generator.point is not None:
        inside = point_inside_bbox(generator.point, solver.bbox, margin=point_tolerance)
        side = "inside" if inside else "outside"
        return inside, f"generator point {side} the solver bbox"
    if generator.point is not None and solver.point is not None:
        distance = math.dist(generator.point, solver.point)
        return distance <= point_tolerance, f"point distance {distance:.3f} (tolerance {point_tolerance:.3f})"
    return None, ""


def _pair_rank(
    generator: ReferencedEntity,
    solver: ReferencedEntity,
    *,
    min_bbox_iou: float,
    point_tolerance: float,
) -> int:
    """Preference among solver entities sharing a label: agreeing evidence outranks contradicting evidence.

    Repeated labels (two bottles of the same kind) need the pair whose attributes and
    geometry agree to consume the same solver entry the generator meant; otherwise a
    same-label match can pair one reference with the other bottle's evidence.
    """
    geometry_agreed, _ = _compare_geometry(
        generator, solver, min_bbox_iou=min_bbox_iou, point_tolerance=point_tolerance
    )
    attributes_agree = _attribute_compatibility(generator, solver)
    rank = 0
    if geometry_agreed is True:
        rank += 4
    elif geometry_agreed is False:
        rank -= 4
    if attributes_agree is True:
        rank += 2
    elif attributes_agree is False:
        rank -= 2
    return rank


def _same_object_evidence(
    generator: ReferencedEntity,
    solver: ReferencedEntity,
    *,
    min_bbox_iou: float,
    point_tolerance: float,
) -> str | None:
    """Evidence that two differently labelled references are the same object, or None.

    Comparable geometry decides: agreeing geometry is same-object evidence, disagreeing
    geometry is different-object evidence even when attributes overlap. With no
    comparable geometry, a shared distinguishing attribute is the only evidence.
    """
    agreed, detail = _compare_geometry(generator, solver, min_bbox_iou=min_bbox_iou, point_tolerance=point_tolerance)
    if agreed is not None:
        return detail if agreed else None
    shared = _shared_attributes(generator, solver)
    if shared:
        return "shared attributes " + ", ".join(repr(surface) for surface in shared)
    return None


def _unchecked_reason(generator: ReferenceDeclaration, solver: ReferenceDeclaration) -> str | None:
    reasons: list[str] = []
    if not generator.present:
        reasons.append("the generator did not declare referenced_entities")
    elif not generator.entities:
        reasons.append("the generator declared no referenced_entities")
    if not solver.present:
        reasons.append("the blind solver did not declare referenced_entities")
    elif not solver.entities:
        reasons.append("the blind solver declared no referenced_entities")
    return "; ".join(reasons) if reasons else None


def compare_reference_grounding(
    generator: ReferenceInput,
    solver: ReferenceInput,
    *,
    aliases: Mapping[str, list[str] | tuple[str, ...]] | None = None,
    min_bbox_iou: float = DEFAULT_MIN_BBOX_IOU,
    point_tolerance: float = DEFAULT_POINT_TOLERANCE,
) -> GroundingReport:
    """Compare the generator's and the blind solver's independent reference resolution.

    Each input is a stage payload carrying `referenced_entities` (absent, `null` and an
    empty list mean nothing was resolved), an entity list, or an already-parsed
    `ReferenceDeclaration`. `aliases` maps a canonical Thai label to surfaces the stage
    may use for it; a surface several canonical labels accept stays ambiguous and never
    matches. Labels match only by normalized equality; a label pair that describes the
    same object through agreeing geometry or a shared attribute is a `label_conflict`.
    Matched labels also compare attributes (contradictions only) and optional geometry
    (IoU, box containment or point distance; the point tolerance also widens the box for
    containment). The report's threshold fields record the two tolerances the verdict used.
    """
    generator_declaration = _declaration(generator, stage=GroundingStage.GENERATOR)
    solver_declaration = _declaration(solver, stage=GroundingStage.SOLVER)
    reason = _unchecked_reason(generator_declaration, solver_declaration)
    if reason is not None:
        findings = generator_declaration.findings + solver_declaration.findings
        return GroundingReport(
            checked=False,
            generator=generator_declaration,
            solver=solver_declaration,
            findings=findings,
            unchecked_reason=reason,
            min_bbox_iou=min_bbox_iou,
            point_tolerance=point_tolerance,
        )
    alias_lookup = _alias_lookup(aliases)
    findings: list[GroundingFinding] = list(generator_declaration.findings) + list(solver_declaration.findings)
    solver_entities = solver_declaration.entities
    matched_solver: set[int] = set()
    unmatched_generator: list[ReferencedEntity] = []
    for generator_entity in generator_declaration.entities:
        key = _label_key(generator_entity, alias_lookup)
        candidates = [
            index
            for index, solver_entity in enumerate(solver_entities)
            if index not in matched_solver and _label_key(solver_entity, alias_lookup) == key
        ]
        match_index = (
            max(
                candidates,
                key=lambda index: _pair_rank(
                    generator_entity,
                    solver_entities[index],
                    min_bbox_iou=min_bbox_iou,
                    point_tolerance=point_tolerance,
                ),
            )
            if candidates
            else None
        )
        if match_index is None:
            unmatched_generator.append(generator_entity)
            continue
        matched_solver.add(match_index)
        solver_entity = solver_entities[match_index]
        geometry_agreed, geometry_detail = _compare_geometry(
            generator_entity,
            solver_entity,
            min_bbox_iou=min_bbox_iou,
            point_tolerance=point_tolerance,
        )
        attributes_agree = _attribute_compatibility(generator_entity, solver_entity)
        matched_detail = f"both stages resolve {generator_entity.label_th!r}"
        if attributes_agree:
            matched_detail += "; attributes agree"
        if geometry_agreed is not None:
            matched_detail += f"; {geometry_detail}"
        findings.append(
            GroundingFinding(
                code=MATCHED,
                detail=matched_detail,
                expected=generator_entity.label_th,
                observed=solver_entity.label_th,
            )
        )
        attribute_finding = _attribute_mismatch(generator_entity, solver_entity)
        if attribute_finding is not None:
            findings.append(attribute_finding)
        if geometry_agreed is False:
            findings.append(
                GroundingFinding(
                    code=GEOMETRY_MISMATCH,
                    detail=f"geometry for {generator_entity.label_th!r} disagrees: {geometry_detail}",
                    expected=generator_entity.label_th,
                    observed=solver_entity.label_th,
                )
            )
    unmatched_solver = [index for index in range(len(solver_entities)) if index not in matched_solver]
    missing: list[ReferencedEntity] = []
    for generator_entity in unmatched_generator:
        conflict_index = None
        conflict_evidence = ""
        for solver_index in unmatched_solver:
            evidence = _same_object_evidence(
                generator_entity,
                solver_entities[solver_index],
                min_bbox_iou=min_bbox_iou,
                point_tolerance=point_tolerance,
            )
            if evidence is not None:
                conflict_index = solver_index
                conflict_evidence = evidence
                break
        if conflict_index is None:
            missing.append(generator_entity)
            continue
        unmatched_solver.remove(conflict_index)
        solver_entity = solver_entities[conflict_index]
        findings.append(
            GroundingFinding(
                code=LABEL_CONFLICT,
                detail=(
                    "generator and solver resolve the same object under different labels: "
                    f"generator {generator_entity.label_th!r}, solver {solver_entity.label_th!r} "
                    f"({conflict_evidence})"
                ),
                expected=generator_entity.label_th,
                observed=solver_entity.label_th,
            )
        )
    for generator_entity in missing:
        attributes = (
            f"; generator attributes: {list(generator_entity.attributes)}" if generator_entity.attributes else ""
        )
        findings.append(
            GroundingFinding(
                code=MISSING_REFERENCE,
                detail=(
                    f"the generator's reference {generator_entity.label_th!r} has no solver counterpart, "
                    f"so the blind solver did not independently resolve that object{attributes}"
                ),
                expected=generator_entity.label_th,
            )
        )
    for solver_index in unmatched_solver:
        solver_entity = solver_entities[solver_index]
        findings.append(
            GroundingFinding(
                code=EXTRA_REFERENCE,
                detail=(
                    f"the blind solver resolved {solver_entity.label_th!r}, which the generator did not "
                    "declare as a reference"
                ),
                observed=solver_entity.label_th,
            )
        )
    return GroundingReport(
        checked=True,
        generator=generator_declaration,
        solver=solver_declaration,
        findings=tuple(findings),
        min_bbox_iou=min_bbox_iou,
        point_tolerance=point_tolerance,
    )


def grounding_agreement(report: GroundingReport) -> Agreement:
    """Map a report onto the answer `Agreement` vocabulary for a combined verdict.

    Checked references with no review-triggering finding agree; any review finding
    disagrees; a report the stages did not fill in stays unverified.
    """
    if not report.checked:
        return Agreement.UNVERIFIED
    return Agreement.DISAGREE if report.review_required else Agreement.AGREE


def reference_rejection_codes(report: GroundingReport) -> tuple[str, ...]:
    """Pipeline rejection codes (`reference:<finding>`) for the findings that require review.

    An unchecked report returns no codes: absent declarations are unverified, not failed.
    """
    if not report.checked:
        return ()
    codes = [f"reference:{finding.code}" for finding in report.findings if finding.code in REVIEW_FINDING_CODES]
    return tuple(dict.fromkeys(codes))
