"""Typed contracts for VLM-first question generation, solving and criticism.

The deterministic pipeline stays the baseline; VLM stages exchange strict JSON through
these dataclasses so every provider adapter and test speaks the same language. Both
the rendered and the real-image pipelines produce `QARecord` records; generation
provenance lives in the `vlm` field added to that schema (`schemas/vlm.py`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from ..schemas.qa import DifficultyBand, ReferenceFrame, SymbolicAnswer, TaskType

#: Hard cap on candidates requested in one multimodal call (3 per difficulty tier).
MAX_CANDIDATES_PER_IMAGE = 9
CONSTITUTION_VERSION = "vlm-constitution/2.2"
SUPPORTED_ANSWER_TYPES = frozenset({"boolean", "count", "label", "direction", "ordered"})


class ImageSuitability(StrEnum):
    """Whether the image can carry meaningful spatial questions at all."""

    SUITABLE = "suitable"
    UNCERTAIN = "uncertain"
    UNSUITABLE = "unsuitable"


class CulturalRelevance(StrEnum):
    """Visual cultural reading, separate from collection provenance/category claims."""

    THAI_CULTURAL = "thai_cultural"
    THAI_CONTEXT = "thai_context"
    GENERIC = "generic"
    NOT_THAI = "not_thai"


class SpatialPrimitive(StrEnum):
    """The elementary spatial operations a question's reasoning chain is built from."""

    LOCATE = "LOCATE"
    RELATE = "RELATE"
    COMPARE = "COMPARE"
    FILTER = "FILTER"
    INTERSECT = "INTERSECT"
    EXCLUDE = "EXCLUDE"
    COUNT = "COUNT"
    ORDER = "ORDER"
    TRANSFORM = "TRANSFORM"


#: Primitives that only identify an entity; they cannot carry difficulty on their own.
RECOGNITION_PRIMITIVES = frozenset({SpatialPrimitive.LOCATE})


class Agreement(StrEnum):
    """Generator/solver/deterministic answer agreement for one accepted question."""

    AGREE = "agree"
    DISAGREE = "disagree"
    UNVERIFIED = "unverified"


class VlmOutputError(ValueError):
    """A provider returned JSON outside the generation contract."""


@dataclass(kw_only=True)
class OperationStep:
    """One node of a question's typed reasoning chain."""

    step: int
    primitive: SpatialPrimitive
    target: str
    depends_on: list[int] = field(default_factory=list)
    detail: str = ""

    def validate(self) -> None:
        if self.step < 1:
            raise VlmOutputError("operation step numbers are 1-based")
        if not self.target.strip():
            raise VlmOutputError("every operation step names its target")
        if any(dependency < 1 or dependency >= self.step for dependency in self.depends_on):
            raise VlmOutputError("operation step dependencies must refer to earlier steps")
        if len(set(self.depends_on)) != len(self.depends_on):
            raise VlmOutputError("operation step dependencies repeat a step")

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "primitive": self.primitive.value,
            "target": self.target,
            "depends_on": list(self.depends_on),
            "detail": self.detail,
        }


def validate_operation_chain(steps: list[OperationStep]) -> None:
    """Validate ordering, dependencies and that the chain ends in a real operation."""
    seen: set[int] = set()
    for position, step in enumerate(steps, start=1):
        step.validate()
        if step.step != position:
            raise VlmOutputError("operation steps must be numbered 1..n in order")
        if any(dependency not in seen for dependency in step.depends_on):
            raise VlmOutputError("an operation step depends on an unknown step")
        seen.add(step.step)


@dataclass(kw_only=True)
class VlmQuestion:
    """One generated question with its symbolic answer and evidence."""

    question_th: str
    answer_th: str
    answer_symbolic: SymbolicAnswer
    task_type: TaskType
    difficulty_band: DifficultyBand
    reference_frame: ReferenceFrame
    visual_evidence: list[str]
    spatial_operations: list[str]
    reasoning_th: str
    #: Typed reasoning chain; empty only for legacy records, never for new candidates.
    operation_steps: list[OperationStep] = field(default_factory=list)
    #: Skill spec this candidate was generated for (skill-conditioned generation).
    requested_skill: str | None = None
    #: Independently declared referenced objects (label/attributes/optional bbox).
    referenced_entities: list[dict[str, Any]] = field(default_factory=list)
    #: Thai labels of the objects the question depends on; enables deterministic cross-checks.
    grounded_labels: list[str] = field(default_factory=list)
    uncertainty_flags: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if not self.question_th.strip() or not self.answer_th.strip():
            raise VlmOutputError("question_th and answer_th must be non-empty")
        if not self.reasoning_th.strip():
            raise VlmOutputError("reasoning_th must explain the answer")
        if not self.visual_evidence:
            raise VlmOutputError("visual_evidence must name what is visible in the image")
        if not self.spatial_operations:
            raise VlmOutputError("every question needs at least one spatial operation")
        if self.operation_steps:
            validate_operation_chain(self.operation_steps)
        self.answer_symbolic.validate()


@dataclass(kw_only=True)
class VlmImageAssessment:
    """The generator's whole-image verdict plus up to three questions."""

    image_id: str
    suitability: ImageSuitability
    suitability_reason: str
    cultural_relevance: CulturalRelevance
    cultural_evidence: list[str]
    questions: list[VlmQuestion] = field(default_factory=list)
    uncertainty_flags: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if not self.suitability_reason.strip():
            raise VlmOutputError("suitability_reason is required even when unsuitable")
        if len(self.questions) > MAX_CANDIDATES_PER_IMAGE:
            raise VlmOutputError(f"at most {MAX_CANDIDATES_PER_IMAGE} candidate questions are allowed")
        if self.suitability is not ImageSuitability.SUITABLE and self.questions:
            raise VlmOutputError("an unsuitable/uncertain image carries no generated questions")
        seen: set[tuple[str, str]] = set()
        for question in self.questions:
            question.validate()
            key = (question.question_th.strip().lower(), question.task_type.value)
            if key in seen:
                raise VlmOutputError("duplicate question variants are not allowed")
            seen.add(key)


@dataclass(kw_only=True)
class SolverAnswer:
    """Blind solve output: the image and question only, never the generator answer."""

    answer_th: str
    answer_symbolic: SymbolicAnswer
    confidence: float
    reasoning_th: str
    ambiguity_flags: list[str] = field(default_factory=list)
    referenced_entities: list[dict[str, Any]] = field(default_factory=list)

    def validate(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise VlmOutputError("solver confidence must be within [0, 1]")
        if not self.answer_th.strip():
            raise VlmOutputError("solver answer_th is empty")
        self.answer_symbolic.validate()


@dataclass(kw_only=True)
class CriticDimension:
    """One independent critic axis (meaningfulness, Thai quality, ...)."""

    passed: bool
    score: int
    reason: str


@dataclass(kw_only=True)
class CriticVerdict:
    """Independent critic output for one question: five axes plus an overall verdict."""

    meaningfulness: CriticDimension
    thai_quality: CriticDimension
    ambiguity: CriticDimension
    cultural_grounding: CriticDimension
    spatial_difficulty: CriticDimension
    overall_pass: bool
    rejection_codes: list[str] = field(default_factory=list)

    def dimensions(self) -> dict[str, CriticDimension]:
        return {
            "meaningfulness": self.meaningfulness,
            "thai_quality": self.thai_quality,
            "ambiguity": self.ambiguity,
            "cultural_grounding": self.cultural_grounding,
            "spatial_difficulty": self.spatial_difficulty,
        }

    def validate(self) -> None:
        for name, dimension in self.dimensions().items():
            if not 1 <= dimension.score <= 5:
                raise VlmOutputError(f"critic dimension {name} score must be within 1-5")
            if not dimension.reason.strip():
                raise VlmOutputError(f"critic dimension {name} needs a reason")

    @property
    def failed_dimensions(self) -> list[str]:
        return [name for name, dimension in self.dimensions().items() if not dimension.passed]


#: Cyrillic, Armenian, Hebrew, Arabic, Devanagari, Bengali and similar scripts.
ANY_OTHER_SCRIPT_RE = re.compile(r"[\u0400-\u04ff\u0530-\u058f\u0590-\u05ff\u0600-\u06ff\u0900-\u097f\u0980-\u09ff]")
_VIETNAMESE_LATIN_RE = re.compile(r"[\u00c0-\u00ff\u0100-\u024f\u0300-\u036f]")
_CJK_SCRIPTS_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_ALLOWED_LATIN_ACRONYM_RE = re.compile(r"^[A-Z]{2,20}$")
_QUOTED_ENTITY_RE = re.compile(r"['\"][^'\"]{1,80}['\"]")


def ensure_thai_surface(text: str, field_name: str, *, require_thai: bool = True) -> None:
    """Reject mixed-language Thai fields (Qwen4 leaks other languages mid-sentence).

    Thai field text must use Thai script; digits, punctuation and upper-case acronyms
    (BTS, MRT, ...) are allowed, but Vietnamese/Chinese/other scripts and lower-case
    Latin words (which indicate untranslated text) are rejected so the generator can
    repair the answer in Thai.
    """
    if _CJK_SCRIPTS_RE.search(text):
        raise VlmOutputError(f"{field_name} contains Chinese/Japanese/Korean script")
    if _VIETNAMESE_LATIN_RE.search(text):
        raise VlmOutputError(f"{field_name} contains Vietnamese/other extended Latin diacritics")
    if ANY_OTHER_SCRIPT_RE.search(text):
        raise VlmOutputError(f"{field_name} contains a non-Thai script")
    thai_chars = sum(1 for char in text if "\u0e00" <= char <= "\u0e7f")
    # Quoted sign/brand names and uppercase signage are legitimate real-image entities;
    # they may stay in Latin script while the question itself is Thai.
    surface = _QUOTED_ENTITY_RE.sub("", text)
    for word in _LATIN_WORD_RE.findall(surface):
        if not _ALLOWED_LATIN_ACRONYM_RE.match(word):
            raise VlmOutputError(f"{field_name} contains Latin text {word!r}; use Thai script")
    if require_thai and thai_chars == 0:
        raise VlmOutputError(f"{field_name} contains no Thai script")


def _text(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise VlmOutputError(f"missing non-empty string field {key!r}")
    return value.strip()


def _entity_list(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise VlmOutputError("referenced_entities must be a list")
    entities: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise VlmOutputError(f"referenced_entities[{index}] must be an object")
        label = item.get("label_th")
        if not isinstance(label, str) or not label.strip():
            raise VlmOutputError(f"referenced_entities[{index}] needs label_th")
        entities.append(item)
    return entities


def _text_list(payload: dict[str, Any], key: str, *, required: bool = True) -> list[str]:
    value = payload.get(key)
    if value is None and not required:
        return []
    # Vision models occasionally return a single string where the contract lists an
    # array; accept that shape rather than burning a repair call on it.
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise VlmOutputError(f"field {key!r} must be a list of strings")
    return [item.strip() for item in value if item.strip()]


def _enum(enum_type: type, payload: dict[str, Any], key: str) -> Any:
    raw = payload.get(key)
    if isinstance(raw, str):
        raw = raw.strip().lower()
    try:
        return enum_type(str(raw))
    except ValueError as error:
        valid = ", ".join(member.value for member in enum_type)
        raise VlmOutputError(f"field {key!r} must be one of: {valid}") from error


def _symbolic(payload: dict[str, Any]) -> SymbolicAnswer:
    raw = payload.get("answer_symbolic")
    if not isinstance(raw, dict):
        raise VlmOutputError("answer_symbolic must be an object")
    answer_type = str(raw.get("type", ""))
    if answer_type not in SUPPORTED_ANSWER_TYPES:
        raise VlmOutputError(f"unsupported answer_symbolic.type {answer_type!r}")
    if answer_type == "label" and not raw.get("label_th"):
        # Inject the natural Thai answer before decoding, because SymbolicAnswer
        # validates during decode and a label without its Thai surface cannot decode.
        natural = payload.get("answer_th")
        if isinstance(natural, str) and natural.strip():
            raw = {**raw, "label_th": natural.strip()}
    try:
        answer = SymbolicAnswer.from_dict(raw)
    except ValueError as error:
        raise VlmOutputError(f"malformed answer_symbolic: {error}") from error
    answer.validate()
    return answer


def _parse_operation_steps(value: Any) -> list[OperationStep]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise VlmOutputError("operation_steps must be a list")
    steps: list[OperationStep] = []
    for index, raw in enumerate(value, start=1):
        if not isinstance(raw, dict):
            raise VlmOutputError(f"operation_steps[{index}] must be an object")
        try:
            primitive = SpatialPrimitive(str(raw.get("primitive", "")).strip().upper())
        except ValueError as error:
            raise VlmOutputError(f"operation_steps[{index}] has an unknown primitive") from error
        depends_raw = raw.get("depends_on", [])
        if not isinstance(depends_raw, list) or any(
            isinstance(dep, bool) or not isinstance(dep, int) for dep in depends_raw
        ):
            raise VlmOutputError(f"operation_steps[{index}].depends_on must be a list of step numbers")
        steps.append(
            OperationStep(
                step=int(raw.get("step", index)),
                primitive=primitive,
                target=str(raw.get("target", "")).strip(),
                depends_on=[int(dep) for dep in depends_raw],
                detail=str(raw.get("detail", "")).strip(),
            )
        )
    if steps:
        validate_operation_chain(steps)
    return steps


def question_from_payload(payload: dict[str, Any]) -> VlmQuestion:
    """Parse one generated question object; raises `VlmOutputError` with the reason."""
    if not isinstance(payload, dict):
        raise VlmOutputError("question must be an object")
    question_th = _text(payload, "question_th")
    answer_th = _text(payload, "answer_th")
    reasoning_th = _text(payload, "reasoning_th")
    symbolic = _symbolic(payload)
    ensure_thai_surface(question_th, "question_th")
    ensure_thai_surface(answer_th, "answer_th", require_thai=False)
    ensure_thai_surface(reasoning_th, "reasoning_th")
    grounded_labels = _text_list(payload, "grounded_labels", required=False)
    for label in grounded_labels:
        ensure_thai_surface(label, "grounded_labels")
    operation_steps = _parse_operation_steps(payload.get("operation_steps"))
    spatial_operations = _text_list(payload, "spatial_operations", required=False)
    if not spatial_operations and operation_steps:
        spatial_operations = list(dict.fromkeys(step.primitive.value for step in operation_steps))
    question = VlmQuestion(
        question_th=question_th,
        answer_th=answer_th,
        answer_symbolic=symbolic,
        task_type=_enum(TaskType, payload, "task_type"),
        difficulty_band=_enum(DifficultyBand, payload, "difficulty_band"),
        reference_frame=_enum(ReferenceFrame, payload, "reference_frame"),
        visual_evidence=_text_list(payload, "visual_evidence"),
        spatial_operations=spatial_operations,
        reasoning_th=reasoning_th,
        operation_steps=operation_steps,
        requested_skill=(str(payload.get("requested_skill") or "").strip() or None),
        referenced_entities=_entity_list(payload.get("referenced_entities")),
        grounded_labels=grounded_labels,
        uncertainty_flags=_text_list(payload, "uncertainty_flags", required=False),
    )
    question.validate()
    return question


def generation_from_payload(payload: dict[str, Any], *, image_id: str) -> VlmImageAssessment:
    """Parse a full generator payload into the generation contract."""
    if not isinstance(payload, dict):
        raise VlmOutputError("generator output must be a JSON object")
    raw_questions = payload.get("questions", [])
    if not isinstance(raw_questions, list):
        raise VlmOutputError("'questions' must be a list")
    suitability_reason = _text(payload, "suitability_reason")
    cultural_evidence = _text_list(payload, "cultural_evidence", required=False)
    questions: list[VlmQuestion] = []
    dropped: list[str] = []
    for index, item in enumerate(raw_questions):
        try:
            questions.append(question_from_payload(item))
        except VlmOutputError as error:
            # One malformed or mixed-language question must not sink the whole image;
            # the pipeline rejects that question and keeps the valid siblings.
            dropped.append(f"question[{index}]: {str(error)[:200]}")
    if raw_questions and not questions:
        raise VlmOutputError("all generated questions were invalid: " + " | ".join(dropped[:3]))
    flags = _text_list(payload, "uncertainty_flags", required=False)
    if dropped:
        flags = [*flags, f"dropped_invalid_questions={len(dropped)}"]
    assessment = VlmImageAssessment(
        image_id=image_id,
        suitability=_enum(ImageSuitability, payload, "image_suitability"),
        suitability_reason=suitability_reason,
        cultural_relevance=_enum(CulturalRelevance, payload, "cultural_relevance"),
        cultural_evidence=cultural_evidence,
        questions=questions,
        uncertainty_flags=flags,
    )
    assessment.validate()
    return assessment


def critic_from_payload(payload: dict[str, Any]) -> CriticVerdict:
    """Parse a critic payload into five scored dimensions."""
    if not isinstance(payload, dict):
        raise VlmOutputError("critic output must be a JSON object")

    def dimension(name: str) -> CriticDimension:
        raw = payload.get(name)
        if not isinstance(raw, dict):
            raise VlmOutputError(f"critic field {name!r} must be an object")
        if not isinstance(raw.get("passed"), bool):
            raise VlmOutputError(f"critic field {name}.passed must be a boolean")
        try:
            score = int(raw.get("score"))
        except (TypeError, ValueError) as error:
            raise VlmOutputError(f"critic field {name}.score must be an integer") from error
        return CriticDimension(passed=raw["passed"], score=score, reason=_text(raw, "reason"))

    verdict = CriticVerdict(
        meaningfulness=dimension("meaningfulness"),
        thai_quality=dimension("thai_quality"),
        ambiguity=dimension("ambiguity"),
        cultural_grounding=dimension("cultural_grounding"),
        spatial_difficulty=dimension("spatial_difficulty"),
        overall_pass=bool(payload.get("overall_pass")),
        rejection_codes=_text_list(payload, "rejection_codes", required=False),
    )
    verdict.validate()
    return verdict


def solver_from_payload(payload: dict[str, Any]) -> SolverAnswer:
    """Parse a blind-solver payload into the answer contract."""
    if not isinstance(payload, dict):
        raise VlmOutputError("solver output must be a JSON object")
    try:
        confidence = float(payload.get("confidence"))
    except (TypeError, ValueError) as error:
        raise VlmOutputError("solver confidence must be numeric") from error
    answer = SolverAnswer(
        answer_th=_text(payload, "answer_th"),
        answer_symbolic=_symbolic(payload),
        confidence=confidence,
        reasoning_th=_text(payload, "reasoning_th"),
        ambiguity_flags=_text_list(payload, "ambiguity_flags", required=False),
        referenced_entities=_entity_list(payload.get("referenced_entities")),
    )
    answer.validate()
    return answer


def loads_provider_json(text: str) -> dict[str, Any]:
    """Parse the JSON object a provider returned, tolerating a fenced code block."""
    stripped = text.strip()
    if stripped.startswith("```"):
        body = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        stripped = body.rsplit("```", 1)[0].strip()
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError as error:
        raise VlmOutputError(f"provider output is not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise VlmOutputError("provider output must be a JSON object")
    return payload


# ---------------------------------------------------------------------------
# Provider-facing protocol (implemented by thai_spatial/vlm/providers.py)
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class VisionRequest:
    """One multimodal completion request: system text, user text and the image file."""

    model: str
    system_prompt: str
    user_prompt: str
    image_path: str
    temperature: float = 0.2
    max_tokens: int = 1200
    response_schema: dict[str, Any] | None = None
    #: Free-form accounting tags (stage=generation|solver|critic, image_id, qa key...).
    metadata: dict[str, str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.metadata is None:
            self.metadata = {}


@dataclass(kw_only=True)
class VisionResponse:
    """One completion result with token/cost accounting and the raw JSON payload."""

    text: str
    payload: dict[str, Any] | None
    provider: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_seconds: float = 0.0


class StructuredVisionClient(Protocol):
    """Provider-agnostic multimodal client used by the generator, solver and critic."""

    provider: str

    def complete(self, request: VisionRequest) -> VisionResponse:
        """Run one multimodal completion; raise `VisionProviderError` on failure."""
        ...


class VisionProviderError(RuntimeError):
    """A provider call failed after retries (transport, HTTP or malformed response)."""
