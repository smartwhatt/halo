"""Question/answer records: the unit of SFT and RL data.

A record joins a Thai question to a symbolic ground truth that never reaches the
model, an optional Thailand-grounded reasoning trace, the functional program that
produced the truth, and the independent verification that admitted it. Difficulty
is tracked on three separate axes so curriculum mixing can target one axis at a
time and later be calibrated against policy rollout success.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from .codec import Record, SchemaError
from .image import Domain
from .scene_graph import ReferenceFrame
from .version import QA_SCHEMA_VERSION

_QA_ID_RE = re.compile(r"^qa_[0-9a-f]{16}$")
_IMAGE_ID_RE = re.compile(r"^img_[0-9a-f]{16}$")


class Direction(StrEnum):
    """Canonical answer values for a relative-position question."""

    LEFT = "left"
    RIGHT = "right"
    ABOVE = "above"
    BELOW = "below"
    FRONT = "front"
    BEHIND = "behind"
    INSIDE = "inside"
    OUTSIDE = "outside"


class TaskType(StrEnum):
    """The spatial capability a question exercises."""

    RELATIVE_POSITION = "relative_position"
    DEPTH_ORDER = "depth_order"
    ORDERING = "ordering"
    CONTAINMENT = "containment"
    SPATIAL_COUNTING = "spatial_counting"
    COMPARISON = "comparison"
    MULTI_HOP = "multi_hop"
    LOGICAL_COMPOSITION = "logical_composition"
    PERSPECTIVE = "perspective"
    EXISTENCE = "existence"


class DifficultyBand(StrEnum):
    """Where a question sits on the calibrated easy/medium/hard ladder."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class AnswerType(StrEnum):
    """The shape of a symbolic answer, which fixes the normalizer that compares it."""

    BOOLEAN = "boolean"
    COUNT = "count"
    DIRECTION = "direction"
    LABEL = "label"
    SET = "set"
    ORDERED = "ordered"


class VerifierKind(StrEnum):
    """Which verifier admitted a question."""

    DETERMINISTIC = "deterministic"
    LLM = "llm"
    NONE = "none"


class VerificationStatus(StrEnum):
    """Verification outcome; only verified and pending records may be exported."""

    VERIFIED = "verified"
    REJECTED = "rejected"
    PENDING = "pending"


@dataclass(kw_only=True)
class SymbolicAnswer(Record):
    """Language-independent ground truth. `value` is interpreted through `type`."""

    type: AnswerType
    value: bool | int | str | list[str] | None
    schema_version: str = QA_SCHEMA_VERSION
    label_th: str | None = None

    def validate(self) -> None:
        self.require_schema_version(QA_SCHEMA_VERSION)
        if self.type is AnswerType.BOOLEAN:
            if not isinstance(self.value, bool):
                raise SchemaError("SymbolicAnswer: a boolean answer needs a boolean value")
        elif self.type is AnswerType.COUNT:
            if isinstance(self.value, bool) or not isinstance(self.value, int) or self.value < 0:
                raise SchemaError("SymbolicAnswer: a count answer needs a non-negative integer value")
        elif self.type is AnswerType.DIRECTION:
            if self.value not in set(Direction):
                raise SchemaError(f"SymbolicAnswer: {self.value!r} is not a direction")
        elif self.type is AnswerType.LABEL:
            if not isinstance(self.value, str) or not self.value:
                raise SchemaError("SymbolicAnswer: a label answer needs a non-empty string value")
            if not self.label_th:
                raise SchemaError("SymbolicAnswer: a label answer needs its Thai surface form in label_th")
        elif self.type in (AnswerType.SET, AnswerType.ORDERED):
            if not isinstance(self.value, list) or any(not isinstance(item, str) or not item for item in self.value):
                raise SchemaError(f"SymbolicAnswer: a {self.type.value} answer needs a list of non-empty strings")
            if self.type is AnswerType.SET and len(set(self.value)) != len(self.value):
                raise SchemaError("SymbolicAnswer: a set answer must not repeat a value")

    @property
    def canonical(self) -> str:
        """A stable, hashable rendering used by rewards and deduplication."""
        return self.to_dict().__str__()


@dataclass(kw_only=True)
class Difficulty(Record):
    """Three independent difficulty axes plus their aggregate band."""

    band: DifficultyBand
    overall: float
    compositional: float
    perceptual: float
    linguistic: float
    schema_version: str = QA_SCHEMA_VERSION
    features: dict[str, float] = field(default_factory=dict)

    def validate(self) -> None:
        self.require_schema_version(QA_SCHEMA_VERSION)
        for name in ("overall", "compositional", "perceptual", "linguistic"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise SchemaError(f"Difficulty.{name} is outside [0, 1]")


@dataclass(kw_only=True)
class VerificationCheck(Record):
    """One named check in the verifier's report."""

    name: str
    passed: bool
    schema_version: str = QA_SCHEMA_VERSION
    detail: str = ""

    def validate(self) -> None:
        self.require_schema_version(QA_SCHEMA_VERSION)
        if not self.name:
            raise SchemaError("VerificationCheck.name is empty")


@dataclass(kw_only=True)
class VerificationInfo(Record):
    """The verifier's verdict and every check it ran."""

    status: VerificationStatus
    verifier: VerifierKind
    checks: list[VerificationCheck]
    schema_version: str = QA_SCHEMA_VERSION
    verified_at: str = ""
    notes: list[str] = field(default_factory=list)

    def validate(self) -> None:
        self.require_schema_version(QA_SCHEMA_VERSION)
        failed = [check.name for check in self.checks if not check.passed]
        if self.status is VerificationStatus.VERIFIED and failed:
            raise SchemaError(f"VerificationInfo: verified status with failed checks {failed}")
        if self.status is VerificationStatus.REJECTED and not failed:
            raise SchemaError("VerificationInfo: rejected status with no failed check")
        if self.status is VerificationStatus.VERIFIED and not self.checks:
            raise SchemaError("VerificationInfo: verified status with no checks")


@dataclass(kw_only=True)
class LlmInfo(Record):
    """A language model that helped generate a reasoning trace or a question."""

    provider: str
    model: str
    revision: str
    schema_version: str = QA_SCHEMA_VERSION

    def validate(self) -> None:
        self.require_schema_version(QA_SCHEMA_VERSION)
        if not self.provider or not self.model or not self.revision:
            raise SchemaError("LlmInfo: provider, model and revision are required")


@dataclass(kw_only=True)
class GenerationInfo(Record):
    """How a QA record was produced, so a dataset version can replay it."""

    method: Literal["program_first", "llm_assisted", "manual", "vlm_first"]
    generator_version: str
    created_at: str
    config_hash: str
    schema_version: str = QA_SCHEMA_VERSION
    prompt_version: str | None = None
    seed: int | None = None
    llm: LlmInfo | None = None

    def validate(self) -> None:
        self.require_schema_version(QA_SCHEMA_VERSION)
        if not self.generator_version or not self.config_hash:
            raise SchemaError("GenerationInfo: generator_version and config_hash are required")
        if self.llm is not None and self.method != "llm_assisted":
            raise SchemaError("GenerationInfo: an llm entry requires method llm_assisted")


# ---------------------------------------------------------------------------
# VLM-first generation provenance (additive; deterministic records leave it null)
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class VlmCall(Record):
    """One provider call with enough accounting to reproduce and price a pilot."""

    provider: str
    model: str
    prompt_version: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_seconds: float = 0.0
    schema_version: str = QA_SCHEMA_VERSION

    def validate(self) -> None:
        self.require_schema_version(QA_SCHEMA_VERSION)
        for name in ("provider", "model", "prompt_version"):
            if not getattr(self, name):
                raise SchemaError(f"VlmCall.{name} is empty")
        if min(self.tokens_in, self.tokens_out) < 0 or self.cost_usd < 0 or self.latency_seconds < 0:
            raise SchemaError("VlmCall counters must be non-negative")


@dataclass(kw_only=True)
class SolverEvidence(Record):
    """Blind-solve result for one accepted question (image + question only)."""

    answer_th: str
    answer_symbolic: SymbolicAnswer
    confidence: float
    reasoning_th: str
    ambiguity_flags: list[str] = field(default_factory=list)
    call: VlmCall | None = None
    schema_version: str = QA_SCHEMA_VERSION

    def validate(self) -> None:
        self.require_schema_version(QA_SCHEMA_VERSION)
        if not self.answer_th or not self.reasoning_th:
            raise SchemaError("SolverEvidence needs answer_th and reasoning_th")
        if not 0.0 <= self.confidence <= 1.0:
            raise SchemaError("SolverEvidence.confidence must be within [0, 1]")
        self.answer_symbolic.validate()


@dataclass(kw_only=True)
class CriticEvidence(Record):
    """Independent critic verdict and per-axis reasons for one question."""

    overall_pass: bool
    dimensions: dict[str, dict[str, Any]]
    rejection_codes: list[str] = field(default_factory=list)
    call: VlmCall | None = None
    schema_version: str = QA_SCHEMA_VERSION

    def validate(self) -> None:
        self.require_schema_version(QA_SCHEMA_VERSION)
        expected = {"meaningfulness", "thai_quality", "ambiguity", "cultural_grounding", "spatial_difficulty"}
        if set(self.dimensions) != expected:
            raise SchemaError(f"CriticEvidence.dimensions must hold exactly {sorted(expected)}")
        for name, dimension in self.dimensions.items():
            if not isinstance(dimension.get("passed"), bool):
                raise SchemaError(f"CriticEvidence.{name}.passed must be a boolean")
            score = dimension.get("score")
            if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
                raise SchemaError(f"CriticEvidence.{name}.score must be an integer within 1-5")
            if not isinstance(dimension.get("reason"), str) or not dimension["reason"].strip():
                raise SchemaError(f"CriticEvidence.{name}.reason is empty")


@dataclass(kw_only=True)
class VlmProvenance(Record):
    """Everything a VLM-first record must carry beside the shared QA fields."""

    constitution_version: str
    image_suitability: str
    cultural_relevance: str
    cultural_evidence: list[str] = field(default_factory=list)
    visual_evidence: list[str] = field(default_factory=list)
    spatial_operations: list[str] = field(default_factory=list)
    uncertainty_flags: list[str] = field(default_factory=list)
    #: Typed operation chain of the selected question (LOCATE/RELATE/.../TRANSFORM).
    reasoning_primitives: list[str] = field(default_factory=list)
    primitive_dependencies: list[dict[str, Any]] = field(default_factory=list)
    generator: VlmCall | None = None
    solver: SolverEvidence | None = None
    critic: CriticEvidence | None = None
    agreement: Literal["agree", "disagree", "unverified"] = "unverified"
    deterministic_crosscheck: dict[str, Any] | None = None
    candidate_rank: int | None = None
    candidates_generated: int | None = None
    selection_policy: str | None = None
    affordance: dict[str, Any] | None = None
    reference_grounding: dict[str, Any] | None = None
    repair: dict[str, Any] | None = None
    schema_version: str = QA_SCHEMA_VERSION

    def validate(self) -> None:
        self.require_schema_version(QA_SCHEMA_VERSION)
        if not self.constitution_version:
            raise SchemaError("VlmProvenance.constitution_version is empty")
        if self.image_suitability not in ("suitable", "uncertain", "unsuitable"):
            raise SchemaError("VlmProvenance.image_suitability has an unknown value")
        if self.cultural_relevance not in ("thai_cultural", "thai_context", "generic", "not_thai"):
            raise SchemaError("VlmProvenance.cultural_relevance has an unknown value")
        for name in ("candidate_rank", "candidates_generated"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise SchemaError(f"VlmProvenance.{name} must be non-negative")


@dataclass(kw_only=True)
class QARecord(Record):
    """One question about one image with its symbolic truth, Thai answer and provenance."""

    qa_id: str
    image_id: str
    domain: Domain
    split: Literal["train", "val", "test"]
    question_th: str
    answer_th: str
    answer_symbolic: SymbolicAnswer
    program: str
    task_type: TaskType
    difficulty: Difficulty
    reference_frame: ReferenceFrame
    verification: VerificationInfo
    generation: GenerationInfo
    schema_version: str = QA_SCHEMA_VERSION
    reasoning_th: str | None = None
    answer_aliases_th: list[str] = field(default_factory=list)
    #: Per-item surface forms for answers whose symbolic value is not already a
    #: surface string (object ids in SET/ORDERED, optional for LABEL). Keys are the
    #: symbolic item values; values are accepted Thai (or Latin) surface strings.
    symbolic_surfaces: dict[str, list[str]] = field(default_factory=dict)
    required_objects: list[str] = field(default_factory=list)
    reference_object_id: str | None = None
    template_id: str | None = None
    #: Present only for VLM-first records; deterministic/Rendered records leave it null.
    vlm: VlmProvenance | None = None

    def validate(self) -> None:
        self.require_schema_version(QA_SCHEMA_VERSION)
        if not _QA_ID_RE.fullmatch(self.qa_id):
            raise SchemaError("QARecord.qa_id must match 'qa_' + 16 lowercase hex characters")
        if not _IMAGE_ID_RE.fullmatch(self.image_id):
            raise SchemaError("QARecord.image_id must match 'img_' + 16 lowercase hex characters")
        if not self.question_th.strip():
            raise SchemaError("QARecord.question_th is empty")
        if not self.answer_th.strip():
            raise SchemaError("QARecord.answer_th is empty")
        if not self.program.strip():
            raise SchemaError("QARecord.program is empty")
        if self.reference_frame is ReferenceFrame.OBJECT and not self.reference_object_id:
            raise SchemaError("QARecord: an object reference frame names reference_object_id")
        if self.reference_frame is not ReferenceFrame.OBJECT and self.reference_object_id:
            raise SchemaError("QARecord: reference_object_id is only valid for the object frame")
        if self.split in ("val", "test") and self.reasoning_th is None:
            raise SchemaError("QARecord: val and test records carry a reasoning_th trace for scoring consistency")
        self._validate_symbolic_surfaces()
        if self.vlm is not None:
            self.vlm.validate()

    def _validate_symbolic_surfaces(self) -> None:
        """Per-item surfaces must name real symbolic items and carry a surface form."""
        answer = self.answer_symbolic
        items: set[str]
        if answer.type in (AnswerType.SET, AnswerType.ORDERED):
            items = set(answer.value) if isinstance(answer.value, list) else set()
        elif answer.type is AnswerType.LABEL:
            items = {answer.value} if isinstance(answer.value, str) else set()
        else:
            if self.symbolic_surfaces:
                raise SchemaError("QARecord: symbolic_surfaces is only valid for label, set and ordered answers")
            return
        for item, surfaces in self.symbolic_surfaces.items():
            if item not in items:
                raise SchemaError(f"QARecord.symbolic_surfaces names {item!r}, which is not a symbolic answer item")
            if not surfaces or any(not isinstance(surface, str) or not surface.strip() for surface in surfaces):
                raise SchemaError(f"QARecord.symbolic_surfaces[{item!r}] must hold non-empty surface strings")
