"""Image-conditioned spatial affordance assessment for VLM question generation.

Before the generator proposes candidates it reports what the image can carry: how many
distinguishable objects and spatial relations it shows, how many depth layers and unique
references those objects have, and how many compositional opportunities exist. The
assessment is one JSON member of the same multimodal generation call; deterministic
checks derive the difficulty bands and skills the evidence supports, reject images that
carry no meaningful question, and narrow the sampled skill set and difficulty targets.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ..schemas.qa import DifficultyBand
from .contracts import SpatialPrimitive, VlmOutputError
from .difficulty_policy import MEANINGFUL_PRIMITIVES
from .skills import SKILL_SPECS, SkillId, SkillSpec

#: Version of the affordance contract and its deterministic support rules.
AFFORDANCE_CONTRACT_VERSION = "vlm-affordance/1.0"
#: JSON member the generator adds to its one structured generation response.
AFFORDANCE_PAYLOAD_KEY = "affordance"
#: Project root (this file is thai_spatial/vlm/affordance.py).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AFFORDANCE_PROMPT_PATH = _PROJECT_ROOT / "prompts" / "vlm_affordance.md"
_BAND_SEQUENCE = (DifficultyBand.EASY, DifficultyBand.MEDIUM, DifficultyBand.HARD)
_REJECTION_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{2,47}$")


class AffordanceRejectionCode(StrEnum):
    """Rejection codes the deterministic support check derives from the reported evidence."""

    NOTHING_DISTINGUISHABLE = "nothing_distinguishable"
    NO_SPATIAL_RELATION = "no_spatial_relation"
    NO_UNIQUE_REFERENCE = "no_unique_reference"


@dataclass(frozen=True, kw_only=True)
class AffordancePolicy:
    """Evidence floors: a simple image earns only easy, richer evidence earns more bands.

    Admission needs two distinguishable, uniquely referenceable objects and one reliable
    spatial relation; medium needs a third object and a second relation plus depth
    layering or a compositional opportunity; hard additionally needs a third relation,
    two depth layers and two compositional opportunities.
    """

    version: str = AFFORDANCE_CONTRACT_VERSION
    min_objects: int = 2
    min_relations: int = 1
    min_unique_references: int = 2
    medium_min_objects: int = 3
    medium_min_relations: int = 2
    medium_min_depth_layers: int = 2
    medium_min_compositional_opportunities: int = 1
    hard_min_objects: int = 3
    hard_min_relations: int = 3
    hard_min_depth_layers: int = 2
    hard_min_compositional_opportunities: int = 2

    def __post_init__(self) -> None:
        if not self.version.strip():
            raise ValueError("affordance policy version must be non-empty")
        for name in (
            "min_objects",
            "min_relations",
            "min_unique_references",
            "medium_min_objects",
            "medium_min_relations",
            "medium_min_depth_layers",
            "medium_min_compositional_opportunities",
            "hard_min_objects",
            "hard_min_relations",
            "hard_min_depth_layers",
            "hard_min_compositional_opportunities",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"affordance policy {name} must be a positive integer")
        if self.medium_min_objects < self.min_objects:
            raise ValueError("medium_min_objects must not be below min_objects")
        if self.hard_min_objects < self.medium_min_objects:
            raise ValueError("hard_min_objects must not be below medium_min_objects")
        if self.medium_min_relations < self.min_relations:
            raise ValueError("medium_min_relations must not be below min_relations")
        if self.hard_min_relations < self.medium_min_relations:
            raise ValueError("hard_min_relations must not be below medium_min_relations")
        if self.medium_min_depth_layers < 1:
            raise ValueError("medium_min_depth_layers must be at least 1")
        if self.medium_min_compositional_opportunities < 1:
            raise ValueError("medium_min_compositional_opportunities must be at least 1")
        for name in ("hard_min_depth_layers", "hard_min_compositional_opportunities"):
            if getattr(self, name) < getattr(self, name.replace("hard_", "medium_")):
                raise ValueError(f"{name} must not be below its medium counterpart")


DEFAULT_AFFORDANCE_POLICY = AffordancePolicy()


@dataclass(frozen=True, kw_only=True)
class SkillAffordanceRequirement:
    """Image-side evidence a skill needs before it can be requested for a scene."""

    min_objects: int = 2
    min_relations: int = 1
    min_depth_layers: int = 1
    min_compositional_opportunities: int = 0

    def __post_init__(self) -> None:
        if self.min_objects < 2:
            raise ValueError("a spatial skill needs at least two distinguishable objects")
        for name in ("min_relations", "min_depth_layers", "min_compositional_opportunities"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"skill affordance requirement {name} must be a non-negative integer")


#: Evidence each catalog skill needs; operation requirements come from its `SkillSpec`.
SKILL_AFFORDANCE_REQUIREMENTS: Mapping[SkillId, SkillAffordanceRequirement] = MappingProxyType(
    {
        SkillId.CONDITIONAL_COUNTING: SkillAffordanceRequirement(min_compositional_opportunities=1),
        SkillId.MULTI_HOP_REFERENCE: SkillAffordanceRequirement(min_objects=3, min_relations=2),
        SkillId.LOGICAL_COMPOSITION: SkillAffordanceRequirement(
            min_objects=3, min_relations=2, min_compositional_opportunities=1
        ),
        SkillId.SPATIAL_COMPARISON: SkillAffordanceRequirement(),
        SkillId.DEPTH_ORDERING: SkillAffordanceRequirement(min_depth_layers=2),
        SkillId.PERSPECTIVE_TRANSFORM: SkillAffordanceRequirement(min_relations=2),
        SkillId.RELATIVE_POSITION: SkillAffordanceRequirement(),
    }
)


@dataclass(frozen=True, kw_only=True)
class AffordanceRejection:
    """Verdict that the image supports no meaningful spatial question."""

    code: str
    reason: str

    def validate(self) -> None:
        if not isinstance(self.code, str) or not _REJECTION_CODE_RE.match(self.code):
            raise VlmOutputError("affordance.rejection.code must be a lower_snake_case machine code")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise VlmOutputError("affordance.rejection.reason must explain why the image carries no question")

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "reason": self.reason}


@dataclass(kw_only=True)
class ImageAffordanceAssessment:
    """One image's reported spatial affordance and the questions it claims to carry.

    The counts are the generator's reading of the image; `supported_skills` and
    `difficulty_bands` are its claims, narrowed deterministically by
    `assess_affordance_support`. A rejected image declares no skill and no band.
    """

    image_id: str
    distinguishable_objects: int
    spatial_relations: int
    depth_layers: int
    unique_references: int
    compositional_opportunities: int
    available_operations: tuple[SpatialPrimitive, ...]
    supported_skills: tuple[SkillId, ...]
    difficulty_bands: tuple[DifficultyBand, ...]
    rejection: AffordanceRejection | None = None

    def validate(self) -> None:
        """Raise `VlmOutputError` unless the assessment is arithmetic and structurally coherent."""
        if not self.image_id.strip():
            raise VlmOutputError("affordance assessment needs a non-empty image_id")
        for name in (
            "distinguishable_objects",
            "spatial_relations",
            "unique_references",
            "compositional_opportunities",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise VlmOutputError(f"affordance.{name} must be a non-negative integer")
        if isinstance(self.depth_layers, bool) or not isinstance(self.depth_layers, int) or self.depth_layers < 1:
            raise VlmOutputError("affordance.depth_layers must be a positive integer")
        if self.unique_references > self.distinguishable_objects:
            raise VlmOutputError("affordance.unique_references must not exceed distinguishable_objects")
        for operation in self.available_operations:
            if not isinstance(operation, SpatialPrimitive):
                raise VlmOutputError("affordance.available_operations must contain spatial primitives")
        if len(set(self.available_operations)) != len(self.available_operations):
            raise VlmOutputError("affordance.available_operations repeats an operation")
        for skill_id in self.supported_skills:
            if not isinstance(skill_id, SkillId):
                raise VlmOutputError("affordance.supported_skills must contain SkillId members")
        if len(set(self.supported_skills)) != len(self.supported_skills):
            raise VlmOutputError("affordance.supported_skills repeats a skill")
        for band in self.difficulty_bands:
            if not isinstance(band, DifficultyBand):
                raise VlmOutputError("affordance.difficulty_bands must contain difficulty bands")
        if self.rejection is not None:
            if not isinstance(self.rejection, AffordanceRejection):
                raise VlmOutputError("affordance.rejection must be an AffordanceRejection or null")
            self.rejection.validate()
            if self.supported_skills or self.difficulty_bands:
                raise VlmOutputError("a rejected image carries no supported skills or difficulty bands")
            return
        if not self.supported_skills:
            raise VlmOutputError("an image without a rejection must declare supported_skills")
        if not self.difficulty_bands:
            raise VlmOutputError("an image without a rejection must declare supported_difficulty_bands")
        if self.difficulty_bands != _BAND_SEQUENCE[: len(self.difficulty_bands)]:
            raise VlmOutputError(
                "affordance.supported_difficulty_bands must be a leading prefix of easy, medium, hard"
            )
        if not MEANINGFUL_PRIMITIVES & set(self.available_operations):
            raise VlmOutputError(
                "an image without a rejection must list at least one meaningful operation in available_operations"
            )
        available = set(self.available_operations)
        for skill_id in self.supported_skills:
            spec = SKILL_SPECS[skill_id]
            missing = spec.required_primitives - available
            if missing:
                names = ", ".join(sorted(primitive.value for primitive in missing))
                raise VlmOutputError(
                    f"supported skill {skill_id.value} requires {names}, which available_operations does not list"
                )
            if spec.required_any_primitives and not spec.required_any_primitives & available:
                names = ", ".join(sorted(primitive.value for primitive in spec.required_any_primitives))
                raise VlmOutputError(
                    f"supported skill {skill_id.value} requires one of {names}, "
                    "which available_operations does not list"
                )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the generator JSON member; the image id is pipeline-side."""
        return {
            "distinguishable_objects": self.distinguishable_objects,
            "spatial_relations": self.spatial_relations,
            "depth_layers": self.depth_layers,
            "unique_references": self.unique_references,
            "compositional_opportunities": self.compositional_opportunities,
            "available_operations": [primitive.value for primitive in self.available_operations],
            "supported_skills": [skill_id.value for skill_id in self.supported_skills],
            "supported_difficulty_bands": [band.value for band in self.difficulty_bands],
            "rejection": None if self.rejection is None else self.rejection.to_dict(),
        }


@dataclass(frozen=True, kw_only=True)
class AffordanceSupport:
    """Deterministic verdict on one parsed assessment: admission, narrowed claims, defects.

    `skills` and `bands` are what the generator claimed intersected with what the
    evidence supports; an overclaim is reported in `failed_codes` instead of being
    trusted. `usable` is the pipeline gate: the image can carry at least one skill.
    """

    policy_version: str
    admitted: bool
    rejection: AffordanceRejection | None
    skills: tuple[SkillId, ...]
    bands: tuple[DifficultyBand, ...]
    failed_codes: tuple[str, ...]
    detail: str

    def __post_init__(self) -> None:
        if not self.policy_version.strip():
            raise ValueError("AffordanceSupport.policy_version must be non-empty")
        if not self.detail.strip():
            raise ValueError("AffordanceSupport.detail must explain the verdict")
        if self.admitted and self.rejection is not None:
            raise ValueError("an admitted image carries no rejection verdict")
        if not self.admitted and (self.rejection is None or self.skills or self.bands):
            raise ValueError("an unadmitted image needs a rejection and no skills or bands")

    @property
    def consistent(self) -> bool:
        """True when the image is admitted and its claims need no narrowing."""
        return self.admitted and not self.failed_codes

    @property
    def usable(self) -> bool:
        """True when the image can carry at least one supported skill and band."""
        return self.admitted and bool(self.skills) and bool(self.bands)

    def to_record(self) -> dict[str, Any]:
        """Serialize for pipeline provenance and candidate records."""
        return {
            "policy_version": self.policy_version,
            "admitted": self.admitted,
            "usable": self.usable,
            "consistent": self.consistent,
            "rejection": None if self.rejection is None else self.rejection.to_dict(),
            "supported_skills": [skill_id.value for skill_id in self.skills],
            "supported_difficulty_bands": [band.value for band in self.bands],
            "failed_codes": list(self.failed_codes),
            "detail": self.detail,
        }


def _count(payload: Mapping[str, Any], key: str, *, minimum: int = 0) -> int:
    if key not in payload:
        raise VlmOutputError(f"affordance.{key} is required")
    value = payload[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise VlmOutputError(f"affordance.{key} must be an integer")
    if value < minimum:
        raise VlmOutputError(f"affordance.{key} must be at least {minimum}")
    return int(value)


def _enum_member(enum_type: type, text: str, field_name: str) -> Any:
    for candidate in (text, text.lower(), text.upper()):
        try:
            return enum_type(candidate)
        except ValueError:
            continue
    valid = ", ".join(member.value for member in enum_type)
    raise VlmOutputError(f"affordance.{field_name} must be one of: {valid}")


def _members(payload: Mapping[str, Any], key: str, enum_type: type) -> tuple[Any, ...]:
    if key not in payload:
        raise VlmOutputError(f"affordance.{key} is required")
    raw = payload[key]
    if not isinstance(raw, list):
        raise VlmOutputError(f"affordance.{key} must be a list")
    members: list[Any] = []
    for index, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise VlmOutputError(f"affordance.{key}[{index}] must be a non-empty string")
        members.append(_enum_member(enum_type, item.strip(), f"{key}[{index}]"))
    return tuple(members)


def _rejection(raw: Any) -> AffordanceRejection | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise VlmOutputError("affordance.rejection must be an object or null")
    code = raw.get("code")
    if not isinstance(code, str) or not _REJECTION_CODE_RE.match(code.strip()):
        raise VlmOutputError("affordance.rejection.code must be a lower_snake_case machine code")
    reason = raw.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise VlmOutputError("affordance.rejection.reason must explain why the image carries no question")
    return AffordanceRejection(code=code.strip(), reason=reason.strip())


def affordance_from_payload(payload: Mapping[str, Any], *, image_id: str) -> ImageAffordanceAssessment:
    """Parse the generator's `affordance` member; raises `VlmOutputError` with the defect."""
    if not isinstance(payload, Mapping):
        raise VlmOutputError("affordance must be a JSON object")
    if not image_id.strip():
        raise ValueError("image_id must be non-empty")
    assessment = ImageAffordanceAssessment(
        image_id=image_id,
        distinguishable_objects=_count(payload, "distinguishable_objects"),
        spatial_relations=_count(payload, "spatial_relations"),
        depth_layers=_count(payload, "depth_layers", minimum=1),
        unique_references=_count(payload, "unique_references"),
        compositional_opportunities=_count(payload, "compositional_opportunities"),
        available_operations=_members(payload, "available_operations", SpatialPrimitive),
        supported_skills=_members(payload, "supported_skills", SkillId),
        difficulty_bands=_members(payload, "supported_difficulty_bands", DifficultyBand),
        rejection=_rejection(payload.get("rejection")),
    )
    assessment.validate()
    return assessment


def affordance_from_generation_payload(payload: Mapping[str, Any], *, image_id: str) -> ImageAffordanceAssessment:
    """Parse the affordance member of a full generator response object."""
    if not isinstance(payload, Mapping):
        raise VlmOutputError("generator output must be a JSON object")
    if AFFORDANCE_PAYLOAD_KEY not in payload:
        raise VlmOutputError(f"generator output is missing the {AFFORDANCE_PAYLOAD_KEY!r} assessment object")
    return affordance_from_payload(payload[AFFORDANCE_PAYLOAD_KEY], image_id=image_id)


def _floor_violations(
    assessment: ImageAffordanceAssessment, policy: AffordancePolicy
) -> tuple[AffordanceRejection, ...]:
    """Every admission floor the reported evidence misses, as canonical rejections."""
    violations: list[AffordanceRejection] = []
    if assessment.distinguishable_objects < policy.min_objects:
        violations.append(
            AffordanceRejection(
                code=AffordanceRejectionCode.NOTHING_DISTINGUISHABLE.value,
                reason=(
                    f"the image shows {assessment.distinguishable_objects} distinguishable object(s); "
                    f"at least {policy.min_objects} are required"
                ),
            )
        )
    if assessment.spatial_relations < policy.min_relations:
        violations.append(
            AffordanceRejection(
                code=AffordanceRejectionCode.NO_SPATIAL_RELATION.value,
                reason=(
                    f"the image shows {assessment.spatial_relations} spatial relation(s); "
                    f"at least {policy.min_relations} is required"
                ),
            )
        )
    if assessment.unique_references < policy.min_unique_references:
        violations.append(
            AffordanceRejection(
                code=AffordanceRejectionCode.NO_UNIQUE_REFERENCE.value,
                reason=(
                    f"{assessment.unique_references} object(s) have a unique visual reference; "
                    f"at least {policy.min_unique_references} are required"
                ),
            )
        )
    return tuple(violations)


def _is_admitted(assessment: ImageAffordanceAssessment, policy: AffordancePolicy) -> bool:
    return assessment.rejection is None and not _floor_violations(assessment, policy)


def _skill_is_afforded(
    assessment: ImageAffordanceAssessment, skill_id: SkillId, available: set[SpatialPrimitive]
) -> bool:
    requirement = SKILL_AFFORDANCE_REQUIREMENTS[skill_id]
    spec = SKILL_SPECS[skill_id]
    return (
        assessment.distinguishable_objects >= requirement.min_objects
        and assessment.spatial_relations >= requirement.min_relations
        and assessment.depth_layers >= requirement.min_depth_layers
        and assessment.compositional_opportunities >= requirement.min_compositional_opportunities
        and spec.required_primitives <= available
        and (not spec.required_any_primitives or bool(spec.required_any_primitives & available))
    )


def resolve_afforded_bands(
    assessment: ImageAffordanceAssessment, *, policy: AffordancePolicy | None = None
) -> tuple[DifficultyBand, ...]:
    """Difficulty bands the reported evidence supports; empty when the image is rejected."""
    settings = policy or DEFAULT_AFFORDANCE_POLICY
    if not _is_admitted(assessment, settings):
        return ()
    bands: list[DifficultyBand] = [DifficultyBand.EASY]
    if (
        assessment.distinguishable_objects >= settings.medium_min_objects
        and assessment.spatial_relations >= settings.medium_min_relations
        and (
            assessment.depth_layers >= settings.medium_min_depth_layers
            or assessment.compositional_opportunities >= settings.medium_min_compositional_opportunities
        )
    ):
        bands.append(DifficultyBand.MEDIUM)
    if (
        assessment.distinguishable_objects >= settings.hard_min_objects
        and assessment.spatial_relations >= settings.hard_min_relations
        and assessment.depth_layers >= settings.hard_min_depth_layers
        and assessment.compositional_opportunities >= settings.hard_min_compositional_opportunities
    ):
        bands.append(DifficultyBand.HARD)
    return tuple(bands)


def resolve_afforded_skills(
    assessment: ImageAffordanceAssessment, *, policy: AffordancePolicy | None = None
) -> tuple[SkillId, ...]:
    """Catalog skills the evidence and available operations support, in catalog order."""
    settings = policy or DEFAULT_AFFORDANCE_POLICY
    if not _is_admitted(assessment, settings):
        return ()
    available = set(assessment.available_operations)
    return tuple(skill_id for skill_id in SkillId if _skill_is_afforded(assessment, skill_id, available))


def assess_affordance_support(
    assessment: ImageAffordanceAssessment, *, policy: AffordancePolicy | None = None
) -> AffordanceSupport:
    """Check one parsed assessment deterministically and narrow its claims to the evidence.

    A generator rejection stands as a consistent no-question verdict. Missing admission
    floors reject the image deterministically. Otherwise the declared skills and bands
    are capped by the derived ones, and every claim the evidence cannot support is
    reported in `failed_codes` rather than trusted.
    """
    settings = policy or DEFAULT_AFFORDANCE_POLICY
    if assessment.rejection is not None:
        return AffordanceSupport(
            policy_version=settings.version,
            admitted=False,
            rejection=assessment.rejection,
            skills=(),
            bands=(),
            failed_codes=(),
            detail=f"the generator rejected the image: {assessment.rejection.reason}",
        )
    violations = _floor_violations(assessment, settings)
    if violations:
        return AffordanceSupport(
            policy_version=settings.version,
            admitted=False,
            rejection=violations[0],
            skills=(),
            bands=(),
            failed_codes=tuple(violation.code for violation in violations),
            detail="below the admission floor: " + " | ".join(violation.reason for violation in violations),
        )
    afforded_bands = resolve_afforded_bands(assessment, policy=settings)
    afforded_skills = resolve_afforded_skills(assessment, policy=settings)
    bands = tuple(band for band in assessment.difficulty_bands if band in afforded_bands)
    declared_skills = set(assessment.supported_skills)
    skills = tuple(skill_id for skill_id in afforded_skills if skill_id in declared_skills)
    failed: list[str] = [
        f"unsupported_band:{band.value}" for band in assessment.difficulty_bands if band not in afforded_bands
    ]
    failed.extend(
        f"unsupported_skill:{skill_id.value}"
        for skill_id in assessment.supported_skills
        if skill_id not in afforded_skills
    )
    detail = (
        "evidence narrows the claim: " + ", ".join(failed)
        if failed
        else f"assessment consistent: {len(skills)} skill(s) over {len(bands)} band(s)"
    )
    return AffordanceSupport(
        policy_version=settings.version,
        admitted=True,
        rejection=None,
        skills=skills,
        bands=bands,
        failed_codes=tuple(failed),
        detail=detail,
    )


def filter_supported_skills(
    sampled: Sequence[SkillSpec],
    assessment: ImageAffordanceAssessment,
    *,
    policy: AffordancePolicy | None = None,
) -> tuple[SkillSpec, ...]:
    """Keep the sampled skills this image can carry (declared claim capped by the evidence)."""
    supported = set(assess_affordance_support(assessment, policy=policy).skills)
    return tuple(spec for spec in sampled if spec.skill_id in supported)


def _difficulty_band(band: DifficultyBand | str) -> DifficultyBand:
    try:
        return DifficultyBand(str(band).strip().lower())
    except ValueError as error:
        valid = ", ".join(member.value for member in DifficultyBand)
        raise ValueError(f"unknown difficulty band {band!r}; expected one of: {valid}") from error


def cap_difficulty_bands(
    requested: Sequence[DifficultyBand | str],
    assessment: ImageAffordanceAssessment,
    *,
    policy: AffordancePolicy | None = None,
) -> tuple[DifficultyBand, ...]:
    """Cap requested difficulty bands to the ones the image supports, in easy-to-hard order."""
    allowed = set(assess_affordance_support(assessment, policy=policy).bands)
    resolved = {_difficulty_band(band) for band in requested}
    return tuple(band for band in _BAND_SEQUENCE if band in resolved and band in allowed)


def load_affordance_fragment(path: Path | str | None = None) -> str:
    """Read the affordance prompt fragment; an explicit path overrides the project default."""
    target = Path(path) if path is not None else DEFAULT_AFFORDANCE_PROMPT_PATH
    text = target.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"affordance prompt file {target} is empty")
    return text


def _operation_requirement_text(spec: SkillSpec) -> str:
    required = [primitive.value for primitive in SpatialPrimitive if primitive in spec.required_primitives]
    any_of = [primitive.value for primitive in SpatialPrimitive if primitive in spec.required_any_primitives]
    parts = list(required)
    if any_of:
        parts.append("one of " + " / ".join(any_of))
    return " + ".join(parts) if parts else "none"


def affordance_schema_text() -> str:
    """The literal JSON member the generator adds, with vocabularies generated from the enums."""
    primitives = " | ".join(primitive.value for primitive in SpatialPrimitive)
    skills = "\n".join(
        f"- {skill_id.value}: {SKILL_SPECS[skill_id].description_en} "
        f"Required operations: {_operation_requirement_text(SKILL_SPECS[skill_id])}."
        for skill_id in SkillId
    )
    rejection_codes = ", ".join(code.value for code in AffordanceRejectionCode)
    return f"""Add this member as the FIRST member of the single JSON object you return, before
"questions". Inspect the image, write the assessment, and only then generate the
candidates it allows:

{{
  "affordance": {{
    "distinguishable_objects": <int>,
    "spatial_relations": <int>,
    "depth_layers": <int >= 1>,
    "unique_references": <int>,
    "compositional_opportunities": <int>,
    "available_operations": [
      "<one of: {primitives}>"
    ],
    "supported_skills": ["<one of the skill ids below>"],
    "supported_difficulty_bands": ["<a leading prefix of: easy, medium, hard>"],
    "rejection": null | {{"code": "<lower_snake_case code>", "reason": "<why no meaningful question exists>"}}
  }}
}}

A deterministic checker re-derives the bands and skills from these counts before the
candidates are accepted:
- admission needs distinguishable_objects >= 2, spatial_relations >= 1 and unique_references >= 2.
- supported_difficulty_bands is a leading prefix: ["easy"], ["easy", "medium"] or
  ["easy", "medium", "hard"]; a sparse image supports easy only.
- medium/hard are earned only by enough relations, depth layers and compositional
  opportunities; claiming them from a simple image is rejected.
- every supported_skills entry must be one of the skill ids below, and its required
  operations must appear in available_operations.
- a rejection carries empty supported_skills and supported_difficulty_bands, and no questions.
- canonical rejection codes: {rejection_codes}; any other
  lower_snake_case code is allowed for a visual or content reason.

Spatial skills (choose only what this image can carry):
{skills}"""


def affordance_prompt_section() -> str:
    """Prompt addition that makes one multimodal call assess the image before generating."""
    return (
        f"Affordance contract version: {AFFORDANCE_CONTRACT_VERSION}.\n\n"
        + load_affordance_fragment().strip()
        + "\n\n"
        + affordance_schema_text().strip()
    )
