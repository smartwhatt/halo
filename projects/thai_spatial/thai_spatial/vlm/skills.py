"""Explicit spatial skill specifications for skill-conditioned VLM question generation.

Generation is conditioned on a named spatial skill per image instead of a free-form
request: the orchestrator samples a skill mix from configurable weights, the generator
is asked for one candidate per skill, and every candidate is checked against the skill's
required operation structure before it can be accepted. A request the image cannot
support is rejected as a task, never faked with a recognition question.

Skill support is read from the same typed operation chain as `difficulty_policy`, so a
skill and its difficulty cannot disagree about what counts as reasoning: LOCATE is
identification, unconstrained aggregation is trivial, and redundant constraints are
dropped. Each spec carries bilingual descriptions, required answer types, positive
examples and rejection criteria; deterministic criteria are enforced by the support
check and the rest are stated for the critic.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from random import Random
from types import MappingProxyType
from typing import Any

from ..schemas import AnswerType, DifficultyBand, ReferenceFrame, SymbolicAnswer, TaskType
from .contracts import OperationStep, SpatialPrimitive, VlmQuestion
from .difficulty_policy import (
    MEANINGFUL_PRIMITIVES,
    OperationAnalysis,
    analyze_operations,
    dependency_ancestors,
)

#: Version of the skill catalog and its support rules; bump when a spec changes.
SKILL_SPEC_VERSION = "spatial-skills/1.0"


class SkillId(StrEnum):
    """The spatial skills generation can be conditioned on."""

    CONDITIONAL_COUNTING = "conditional_counting"
    MULTI_HOP_REFERENCE = "multi_hop_reference"
    LOGICAL_COMPOSITION = "logical_composition"
    SPATIAL_COMPARISON = "spatial_comparison"
    DEPTH_ORDERING = "depth_ordering"
    PERSPECTIVE_TRANSFORM = "perspective_transform"
    RELATIVE_POSITION = "relative_position"


#: Default sampling weights; every skill can appear, counting is the most frequent.
DEFAULT_SKILL_WEIGHTS: tuple[tuple[SkillId, float], ...] = (
    (SkillId.CONDITIONAL_COUNTING, 0.18),
    (SkillId.MULTI_HOP_REFERENCE, 0.16),
    (SkillId.LOGICAL_COMPOSITION, 0.16),
    (SkillId.SPATIAL_COMPARISON, 0.16),
    (SkillId.DEPTH_ORDERING, 0.14),
    (SkillId.PERSPECTIVE_TRANSFORM, 0.10),
    (SkillId.RELATIVE_POSITION, 0.10),
)

#: Deterministic failure codes shared by every skill's support check.
CODE_MISSING_OPERATION_STEPS = "missing_operation_steps"
CODE_RECOGNITION_ONLY_CHAIN = "recognition_only_chain"
CODE_EXISTENCE_QUESTION = "existence_question"
CODE_TRIVIAL_AGGREGATION = "trivial_aggregation"
CODE_MISSING_REQUIRED_PRIMITIVES = "missing_required_primitives"
CODE_MISSING_REQUIRED_ANY_PRIMITIVES = "missing_required_any_primitives"
CODE_INSUFFICIENT_OPERATIONS = "insufficient_meaningful_operations"
CODE_INSUFFICIENT_DEPTH = "insufficient_dependency_depth"
CODE_ANSWER_TYPE = "answer_type_not_supported"


@dataclass(frozen=True, kw_only=True)
class SkillRejectionCriterion:
    """One reason a candidate can fail or lose a skill."""

    code: str
    description: str
    #: True when the deterministic support check enforces it; False when the critic must.
    deterministic: bool = True

    def __post_init__(self) -> None:
        if not self.code.strip() or not self.description.strip():
            raise ValueError("a skill rejection criterion needs a code and a description")


COMMON_REJECTION_CRITERIA: tuple[SkillRejectionCriterion, ...] = (
    SkillRejectionCriterion(
        code=CODE_MISSING_OPERATION_STEPS,
        description="The candidate declares no typed operation chain, so no skill can be checked.",
    ),
    SkillRejectionCriterion(
        code=CODE_RECOGNITION_ONLY_CHAIN,
        description="Every operation is entity identification (LOCATE); identification is not spatial reasoning.",
    ),
    SkillRejectionCriterion(
        code=CODE_EXISTENCE_QUESTION,
        description="Existence questions (is there an X) exercise recognition, not a spatial skill.",
    ),
    SkillRejectionCriterion(
        code=CODE_TRIVIAL_AGGREGATION,
        description=(
            "A COUNT/INTERSECT/EXCLUDE has no meaningful operation as its input, so it aggregates raw detections."
        ),
    ),
    SkillRejectionCriterion(
        code=CODE_MISSING_REQUIRED_PRIMITIVES,
        description="An operation primitive the skill structurally requires is absent from the chain.",
    ),
    SkillRejectionCriterion(
        code=CODE_MISSING_REQUIRED_ANY_PRIMITIVES,
        description="None of the alternative operations the skill accepts appears in the chain.",
    ),
    SkillRejectionCriterion(
        code=CODE_INSUFFICIENT_OPERATIONS,
        description="The chain has fewer meaningful operations than the skill requires.",
    ),
    SkillRejectionCriterion(
        code=CODE_INSUFFICIENT_DEPTH,
        description="The meaningful operations are not chained deep enough for the skill.",
    ),
    SkillRejectionCriterion(
        code=CODE_ANSWER_TYPE,
        description="The symbolic answer type is outside the skill's valid answer types.",
    ),
)


@dataclass(frozen=True, kw_only=True)
class SkillExampleStep:
    """One operation of a positive example, numbered from its position in the chain."""

    primitive: SpatialPrimitive
    target: str
    depends_on: tuple[int, ...] = ()
    detail: str = ""

    def __post_init__(self) -> None:
        if not self.target.strip():
            raise ValueError("an example operation step names its target")


@dataclass(frozen=True, kw_only=True)
class SkillExample:
    """A positive example proving an image can carry the skill's required structure."""

    question_th: str
    answer_th: str
    answer_type: AnswerType
    answer_value: bool | int | str | list[str]
    task_type: TaskType
    steps: tuple[SkillExampleStep, ...]
    grounded_labels: tuple[str, ...] = ()
    note: str = ""

    def __post_init__(self) -> None:
        if not self.question_th.strip() or not self.answer_th.strip():
            raise ValueError("a positive example needs a Thai question and answer")
        if not self.steps:
            raise ValueError("a positive example needs at least one operation step")
        if len(self.grounded_labels) < 2 and self.answer_type is not AnswerType.BOOLEAN:
            raise ValueError("a positive example for a reference answer names at least two objects")


#: A deterministic skill rule: it returns the failure codes of one candidate.
SkillSupportCheck = Callable[[VlmQuestion, OperationAnalysis], tuple[str, ...]]


@dataclass(frozen=True, kw_only=True)
class SkillSpec:
    """Everything generation needs to request one skill and verify it was exercised."""

    skill_id: SkillId
    name_en: str
    name_th: str
    description_en: str
    description_th: str
    task_type_hint: TaskType
    valid_answer_types: frozenset[AnswerType]
    positive_examples: tuple[SkillExample, ...]
    rejection_criteria: tuple[SkillRejectionCriterion, ...]
    support_check: SkillSupportCheck
    required_primitives: frozenset[SpatialPrimitive] = frozenset()
    required_any_primitives: frozenset[SpatialPrimitive] = frozenset()
    min_meaningful_operations: int = 1
    min_dependency_depth: int = 1

    def __post_init__(self) -> None:
        for name in ("name_en", "name_th", "description_en", "description_th"):
            if not getattr(self, name).strip():
                raise ValueError(f"skill {self.skill_id.value} is missing {name}")
        if not any("\u0e00" <= character <= "\u0e7f" for character in self.name_th):
            raise ValueError(f"skill {self.skill_id.value} needs a Thai name")
        if not any("\u0e00" <= character <= "\u0e7f" for character in self.description_th):
            raise ValueError(f"skill {self.skill_id.value} needs a Thai description")
        if not self.valid_answer_types:
            raise ValueError(f"skill {self.skill_id.value} declares no valid answer type")
        if not self.positive_examples:
            raise ValueError(f"skill {self.skill_id.value} needs at least one positive example")
        if not self.rejection_criteria:
            raise ValueError(f"skill {self.skill_id.value} needs rejection criteria")
        codes = [criterion.code for criterion in self.rejection_criteria]
        if len(set(codes)) != len(codes):
            raise ValueError(f"skill {self.skill_id.value} repeats a rejection criterion code")
        if not self.required_primitives <= MEANINGFUL_PRIMITIVES:
            raise ValueError(f"skill {self.skill_id.value} requires a non-meaningful primitive")
        if not self.required_any_primitives <= MEANINGFUL_PRIMITIVES:
            raise ValueError(f"skill {self.skill_id.value} accepts a non-meaningful primitive")
        if self.required_primitives & self.required_any_primitives:
            raise ValueError(f"skill {self.skill_id.value} lists a primitive in both required sets")
        if self.min_meaningful_operations < 1 or self.min_dependency_depth < 1:
            raise ValueError(f"skill {self.skill_id.value} minimums must be at least 1")

    def _criterion(self, code: str) -> SkillRejectionCriterion | None:
        for criterion in (*COMMON_REJECTION_CRITERIA, *self.rejection_criteria):
            if criterion.code == code:
                return criterion
        return None


@dataclass(frozen=True, kw_only=True)
class SkillSupport:
    """Whether one candidate actually exercises one requested skill, with failure codes."""

    skill_id: SkillId
    supported: bool
    failed_codes: tuple[str, ...]
    detail: str

    def __post_init__(self) -> None:
        if self.supported == bool(self.failed_codes):
            raise ValueError("SkillSupport needs either a pass or at least one failure code")
        if not self.detail.strip():
            raise ValueError("SkillSupport.detail must explain the verdict")

    def to_record(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id.value,
            "supported": self.supported,
            "failed_codes": list(self.failed_codes),
            "detail": self.detail,
        }


@dataclass(frozen=True, kw_only=True)
class CandidateSkillMatch:
    """One generated candidate's skill support across the requested skills."""

    candidate_index: int
    supported_skills: tuple[SkillId, ...]
    failed_codes: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.candidate_index < 0:
            raise ValueError("candidate_index must be non-negative")

    def to_record(self) -> dict[str, Any]:
        return {
            "candidate_index": self.candidate_index,
            "supported_skills": [skill.value for skill in self.supported_skills],
            "failed_codes": list(self.failed_codes),
        }


@dataclass(frozen=True, kw_only=True)
class SkillCoverage:
    """Which of the requested skills the generated candidate set actually covers."""

    requested: tuple[SkillId, ...]
    matched: tuple[tuple[SkillId, int], ...]
    unmatched: tuple[SkillId, ...]
    candidates: tuple[CandidateSkillMatch, ...]

    @property
    def complete(self) -> bool:
        """True when every requested skill is covered by one accepted candidate."""
        return not self.unmatched

    def to_record(self) -> dict[str, Any]:
        return {
            "requested": [skill.value for skill in self.requested],
            "matched": [{"skill_id": skill.value, "candidate_index": index} for skill, index in self.matched],
            "unmatched": [skill.value for skill in self.unmatched],
            "complete": self.complete,
            "candidates": [candidate.to_record() for candidate in self.candidates],
        }


@dataclass(frozen=True, kw_only=True)
class SkillSamplingConfig:
    """Configurable per-image skill distribution and how many skills to request."""

    weights: tuple[tuple[SkillId, float], ...] = DEFAULT_SKILL_WEIGHTS
    min_skills_per_image: int = 2
    max_skills_per_image: int = 3

    def __post_init__(self) -> None:
        skill_ids = [skill_id for skill_id, _ in self.weights]
        if len(set(skill_ids)) != len(skill_ids):
            raise ValueError("skill sampling weights repeat a skill")
        if any(weight < 0.0 for _, weight in self.weights):
            raise ValueError("skill sampling weights must be non-negative")
        if sum(weight for _, weight in self.weights) <= 0.0:
            raise ValueError("at least one skill sampling weight must be positive")
        if self.min_skills_per_image < 1:
            raise ValueError("min_skills_per_image must be at least 1")
        if self.max_skills_per_image < self.min_skills_per_image:
            raise ValueError("max_skills_per_image must not be below min_skills_per_image")
        if self.max_skills_per_image > len(self.available_skills()):
            raise ValueError("max_skills_per_image exceeds the number of weighted skills")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> SkillSamplingConfig:
        """Build a config from YAML; `weights` maps skill ids to non-negative weights."""
        known = {"weights", "min_skills_per_image", "max_skills_per_image"}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ValueError(f"unknown skill sampling config key(s): {unknown}")
        values = dict(mapping)
        if "weights" in values:
            raw_weights = values["weights"]
            if not isinstance(raw_weights, Mapping):
                raise ValueError("skill sampling weights must be a mapping of skill id to weight")
            values["weights"] = tuple(
                (SkillId(str(skill_id)), float(weight)) for skill_id, weight in raw_weights.items()
            )
        return cls(**values)

    def weight_of(self, skill_id: SkillId) -> float:
        """Sampling weight of one skill; unlisted skills weigh nothing."""
        for candidate, weight in self.weights:
            if candidate is skill_id:
                return weight
        return 0.0

    def available_skills(self) -> tuple[SkillId, ...]:
        """Skills with a positive weight, in catalog order."""
        return tuple(skill_id for skill_id, weight in self.weights if weight > 0.0)


DEFAULT_SKILL_SAMPLING = SkillSamplingConfig()


def _check_conditional_counting(question: VlmQuestion, analysis: OperationAnalysis) -> tuple[str, ...]:
    """A count is conditional only when the count consumes a non-redundant constraint."""
    all_counts = [step for step in question.operation_steps if step.primitive is SpatialPrimitive.COUNT]
    if not all_counts:
        return ()
    ancestors = dependency_ancestors(question)
    meaningful = set(analysis.meaningful_steps)
    constraints = {
        step.step
        for step in question.operation_steps
        if step.step in meaningful
        and step.primitive in {SpatialPrimitive.FILTER, SpatialPrimitive.INTERSECT, SpatialPrimitive.EXCLUDE}
    }
    counts = [step for step in all_counts if step.step in meaningful and ancestors[step.step] & constraints]
    return () if counts else ("count_without_spatial_filter",)


def _check_multi_hop_reference(question: VlmQuestion, analysis: OperationAnalysis) -> tuple[str, ...]:
    """Multi-hop reference resolution needs two meaningful references chained on earlier ones."""
    del question  # the operation analysis already carries the dependency structure
    return () if analysis.dependent_operations >= 2 else ("insufficient_reference_hops",)


def _check_logical_composition(question: VlmQuestion, analysis: OperationAnalysis) -> tuple[str, ...]:
    """Logical composition needs two non-redundant constraints combined by INTERSECT/EXCLUDE."""
    del question
    failed: list[str] = []
    if analysis.constraint_operations < 2:
        failed.append("single_constraint_relabeled")
    if analysis.redundant_steps or analysis.implied_steps:
        failed.append("redundant_constraints")
    return tuple(failed)


def _check_spatial_comparison(question: VlmQuestion, analysis: OperationAnalysis) -> tuple[str, ...]:
    """A comparison names two grounded references; otherwise it has nothing to compare."""
    del analysis
    return () if len(question.grounded_labels) >= 2 else ("missing_grounded_references",)


def _check_depth_ordering(question: VlmQuestion, analysis: OperationAnalysis) -> tuple[str, ...]:
    """A depth ordering answers with an ordered list of at least two items."""
    del analysis
    value = question.answer_symbolic.value
    return () if isinstance(value, list) and len(value) >= 2 else ("ordered_answer_too_short",)


def _check_perspective_transform(question: VlmQuestion, analysis: OperationAnalysis) -> tuple[str, ...]:
    """A viewpoint change must consume an earlier observation of the scene."""
    transforms = [
        step
        for step in question.operation_steps
        if step.primitive is SpatialPrimitive.TRANSFORM and step.step in analysis.meaningful_steps
    ]
    if not transforms:
        return ()
    return () if any(step.depends_on for step in transforms) else ("transform_without_dependency",)


def _check_relative_position(question: VlmQuestion, analysis: OperationAnalysis) -> tuple[str, ...]:
    """Relative position is the plain image-frame skill; a TRANSFORM belongs to perspective."""
    del analysis
    if any(step.primitive is SpatialPrimitive.TRANSFORM for step in question.operation_steps):
        return ("perspective_not_relative_position",)
    return ()


def _partial_counting_example() -> tuple[SkillExample, ...]:
    return (
        SkillExample(
            question_th="บนหลังช้างมีคนนั่งอยู่กี่คน",
            answer_th="2 คน",
            answer_type=AnswerType.COUNT,
            answer_value=2,
            task_type=TaskType.SPATIAL_COUNTING,
            grounded_labels=("คน", "ช้าง"),
            steps=(
                SkillExampleStep(
                    primitive=SpatialPrimitive.FILTER,
                    target="คนทั้งหมดในภาพ",
                    detail="คัดเฉพาะคนที่นั่งอยู่บนตัวช้าง",
                ),
                SkillExampleStep(
                    primitive=SpatialPrimitive.COUNT,
                    target="คนที่นั่งบนช้าง",
                    depends_on=(1,),
                    detail="นับจำนวนคนที่ผ่านการคัดกรอง",
                ),
            ),
            note=(
                "A spatial constraint (sitting on the elephant) narrows the count; "
                "the count itself is not recognition."
            ),
        ),
        SkillExample(
            question_th="มีกี่คนที่นั่งอยู่ในแถวหน้าของรถ",
            answer_th="2 คน",
            answer_type=AnswerType.COUNT,
            answer_value=2,
            task_type=TaskType.SPATIAL_COUNTING,
            grounded_labels=("คน", "รถ"),
            steps=(
                SkillExampleStep(
                    primitive=SpatialPrimitive.FILTER,
                    target="บุคคลทั้งหมดในภาพ",
                    detail="คัดเฉพาะคนที่นั่งอยู่ในแถวหน้าของรถ",
                ),
                SkillExampleStep(
                    primitive=SpatialPrimitive.COUNT,
                    target="บุคคลที่ผ่านการคัดกรองจากขั้นที่ 1",
                    depends_on=(1,),
                    detail="นับจำนวนคนในแถวหน้า",
                ),
            ),
            note="Count only after the front-row constraint: a bare LOCATE-COUNT would be unconstrained counting.",
        ),
    )


def _multi_hop_reference_example() -> tuple[SkillExample, ...]:
    return (
        SkillExample(
            question_th="ปุยฝ้ายวางอยู่หน้าขวดน้ำมันกี่ขวด โดยนับเฉพาะขวดที่ปุยฝ้ายบังอยู่ตรงฐานขวด",
            answer_th="3 ขวด",
            answer_type=AnswerType.COUNT,
            answer_value=3,
            task_type=TaskType.MULTI_HOP,
            grounded_labels=("ปุยฝ้าย", "ขวดน้ำมัน"),
            steps=(
                SkillExampleStep(primitive=SpatialPrimitive.LOCATE, target="ปุยฝ้ายทุกก้อนในภาพ"),
                SkillExampleStep(primitive=SpatialPrimitive.LOCATE, target="ขวดน้ำมันทุกขวด"),
                SkillExampleStep(
                    primitive=SpatialPrimitive.RELATE,
                    target="ปุยฝ้ายกับฐานขวดน้ำมัน",
                    depends_on=(1, 2),
                    detail="ตรวจว่าปุยฝ้ายแต่ละก้อนอยู่หน้าและบังฐานขวดใด",
                ),
                SkillExampleStep(
                    primitive=SpatialPrimitive.FILTER,
                    target="ขวดที่ฐานถูกปุยฝ้ายบัง",
                    depends_on=(3,),
                    detail="คัดเฉพาะขวดที่ถูกบังฐานด้วยปุยฝ้าย",
                ),
                SkillExampleStep(
                    primitive=SpatialPrimitive.COUNT,
                    target="ขวดที่ผ่านเงื่อนไข",
                    depends_on=(4,),
                    detail="นับจำนวนขวดที่คัดได้",
                ),
            ),
            note=(
                "Three chained meaningful hops: RELATE resolves which boxes the cotton "
                "occludes, FILTER keeps them, COUNT reports them."
            ),
        ),
    )


def _logical_composition_example() -> tuple[SkillExample, ...]:
    return (
        SkillExample(
            question_th="นับจำนวนรถโดยสารที่จอดอยู่ทางด้านซ้ายของรถคันหน้าและอยู่ไกลกว่ารถคันหน้า",
            answer_th="หนึ่งคัน",
            answer_type=AnswerType.COUNT,
            answer_value=1,
            task_type=TaskType.LOGICAL_COMPOSITION,
            grounded_labels=("รถโดยสาร", "รถคันหน้า"),
            steps=(
                SkillExampleStep(
                    primitive=SpatialPrimitive.LOCATE,
                    target="รถโดยสารคันหน้า",
                    detail="ระบุตำแหน่งรถคันหน้า",
                ),
                SkillExampleStep(
                    primitive=SpatialPrimitive.FILTER,
                    target="รถโดยสารทั้งหมด",
                    depends_on=(1,),
                    detail="คัดเฉพาะรถที่อยู่ทางซ้ายของรถคันหน้า",
                ),
                SkillExampleStep(
                    primitive=SpatialPrimitive.INTERSECT,
                    target="รถที่ผ่านการคัดกรอง",
                    depends_on=(2,),
                    detail="รวมเงื่อนไขอยู่ไกลกว่ารถคันหน้าด้วยขนาดที่ปรากฏ",
                ),
                SkillExampleStep(
                    primitive=SpatialPrimitive.COUNT,
                    target="รถที่ตรงทั้งสองเงื่อนไข",
                    depends_on=(3,),
                    detail="นับจำนวนรถที่เหลือ",
                ),
            ),
            note="FILTER then INTERSECT combine two distinct spatial constraints; neither constraint is repeated.",
        ),
    )


def _spatial_comparison_example() -> tuple[SkillExample, ...]:
    return (
        SkillExample(
            question_th="กระถางต้นไม้ที่วางอยู่หน้าเรือนไม้หลังใหญ่ อยู่สูงกว่าหรือต่ำกว่าผิวน้ำ",
            answer_th="สูงกว่าผิวน้ำ",
            answer_type=AnswerType.DIRECTION,
            answer_value="above",
            task_type=TaskType.COMPARISON,
            grounded_labels=("กระถางต้นไม้", "ผิวน้ำ"),
            steps=(
                SkillExampleStep(
                    primitive=SpatialPrimitive.COMPARE,
                    target="กระถางต้นไม้กับผิวน้ำ",
                    detail="เปรียบเทียบตำแหน่งแนวตั้งของกระถางกับผิวน้ำ",
                ),
            ),
            note="COMPARE between two grounded references on one spatial property (vertical position).",
        ),
    )


def _depth_ordering_example() -> tuple[SkillExample, ...]:
    return (
        SkillExample(
            question_th="เรียงลำดับรถจากใกล้ผู้ชมที่สุดไปไกลที่สุด ระหว่างรถสีขาว รถสีเงิน และรถสีแดง",
            answer_th="รถสีขาว รถสีเงิน รถสีแดง",
            answer_type=AnswerType.ORDERED,
            answer_value=["รถสีขาว", "รถสีเงิน", "รถสีแดง"],
            task_type=TaskType.DEPTH_ORDER,
            grounded_labels=("รถสีขาว", "รถสีเงิน", "รถสีแดง"),
            steps=(
                SkillExampleStep(primitive=SpatialPrimitive.LOCATE, target="รถสีขาว รถสีเงิน รถสีแดง"),
                SkillExampleStep(
                    primitive=SpatialPrimitive.ORDER,
                    target="รถทั้งสามคัน",
                    depends_on=(1,),
                    detail="เรียงลำดับตามความใกล้–ไกลจากผู้ชม",
                ),
            ),
            note="ORDER answers with an ordered list along a depth dimension; at least two items are ordered.",
        ),
        SkillExample(
            question_th="เรียงลำดับจากใกล้ไปไกลของส่วนต่าง ๆ ของรถ: กระจังหน้า กระจกหน้า และล้อหลังซ้าย",
            answer_th="กระจังหน้า กระจกหน้า ล้อหลังซ้าย",
            answer_type=AnswerType.ORDERED,
            answer_value=["กระจังหน้า", "กระจกหน้า", "ล้อหลังซ้าย"],
            task_type=TaskType.DEPTH_ORDER,
            grounded_labels=("กระจังหน้า", "กระจกหน้า", "ล้อหลังซ้าย"),
            steps=(
                SkillExampleStep(primitive=SpatialPrimitive.LOCATE, target="กระจังหน้า กระจกหน้า และล้อหลังซ้าย"),
                SkillExampleStep(
                    primitive=SpatialPrimitive.COMPARE,
                    target="ความลึกเชิงสัมพัทธ์ของสามส่วน",
                    depends_on=(1,),
                    detail="ประเมินว่าส่วนใดใกล้หรือไกลกว่า",
                ),
                SkillExampleStep(
                    primitive=SpatialPrimitive.ORDER,
                    target="สามส่วนของรถ",
                    depends_on=(2,),
                    detail="เรียงลำดับจากใกล้ไปไกล",
                ),
            ),
            note="A real comparison feeds the ordering, so the order is derived rather than assumed.",
        ),
    )


def _perspective_transform_example() -> tuple[SkillExample, ...]:
    return (
        SkillExample(
            question_th="ถ้ามองจากด้านหลังชั้นวางวัตถุเหล่านี้ ขวดจุกสีแดงจะอยู่ทางซ้ายหรือขวาของขวดคอยาว",
            answer_th="ทางขวา",
            answer_type=AnswerType.DIRECTION,
            answer_value="right",
            task_type=TaskType.PERSPECTIVE,
            grounded_labels=("ขวดจุกสีแดง", "ขวดคอยาว"),
            steps=(
                SkillExampleStep(primitive=SpatialPrimitive.LOCATE, target="ขวดจุกสีแดงและขวดคอยาว"),
                SkillExampleStep(
                    primitive=SpatialPrimitive.TRANSFORM,
                    target="มุมมองจากด้านหลังชั้นวาง",
                    depends_on=(1,),
                    detail="กลับทิศซ้าย-ขวาตามมุมมองใหม่",
                ),
                SkillExampleStep(
                    primitive=SpatialPrimitive.RELATE,
                    target="ขวดจุกสีแดงกับขวดคอยาวในมุมมองใหม่",
                    depends_on=(2,),
                    detail="ประเมินตำแหน่งในมุมมองจากด้านหลัง",
                ),
            ),
            note=(
                "TRANSFORM consumes the observed layout and the final relation is evaluated in the transformed frame."
            ),
        ),
    )


def _relative_position_example() -> tuple[SkillExample, ...]:
    return (
        SkillExample(
            question_th="รถสีเงินคันที่อยู่ตรงกลางภาพ จอดอยู่ข้างหน้าหรือข้างหลังรถสีแดง",
            answer_th="จอดอยู่ข้างหน้ารถสีแดง",
            answer_type=AnswerType.DIRECTION,
            answer_value="front",
            task_type=TaskType.RELATIVE_POSITION,
            grounded_labels=("รถสีเงิน", "รถสีแดง"),
            steps=(
                SkillExampleStep(
                    primitive=SpatialPrimitive.RELATE,
                    target="รถสีเงินกับรถสีแดง",
                    detail="ประเมินความสัมพันธ์หน้า–หลังระหว่างรถสองคัน",
                ),
            ),
            note="One image-frame relation between two visible objects; no viewpoint change is implied.",
        ),
    )


def _spec(
    *,
    skill_id: SkillId,
    name_en: str,
    name_th: str,
    description_en: str,
    description_th: str,
    task_type_hint: TaskType,
    valid_answer_types: frozenset[AnswerType],
    positive_examples: tuple[SkillExample, ...],
    rejection_criteria: tuple[SkillRejectionCriterion, ...],
    support_check: SkillSupportCheck,
    required_primitives: frozenset[SpatialPrimitive] = frozenset(),
    required_any_primitives: frozenset[SpatialPrimitive] = frozenset(),
    min_meaningful_operations: int = 1,
    min_dependency_depth: int = 1,
) -> SkillSpec:
    """Build one catalog entry; keeps the registry literal readable and uniformly validated."""
    return SkillSpec(
        skill_id=skill_id,
        name_en=name_en,
        name_th=name_th,
        description_en=description_en,
        description_th=description_th,
        task_type_hint=task_type_hint,
        valid_answer_types=valid_answer_types,
        positive_examples=positive_examples,
        rejection_criteria=rejection_criteria,
        support_check=support_check,
        required_primitives=required_primitives,
        required_any_primitives=required_any_primitives,
        min_meaningful_operations=min_meaningful_operations,
        min_dependency_depth=min_dependency_depth,
    )


SKILL_SPECS: Mapping[SkillId, SkillSpec] = MappingProxyType(
    {
        SkillId.CONDITIONAL_COUNTING: _spec(
            skill_id=SkillId.CONDITIONAL_COUNTING,
            name_en="Conditional counting",
            name_th="การนับตามเงื่อนไขเชิงพื้นที่",
            description_en="Count only the objects that satisfy a spatial constraint and answer with the count.",
            description_th="นับเฉพาะวัตถุที่ผ่านเงื่อนไขเชิงพื้นที่ แล้วตอบเป็นจำนวน",
            task_type_hint=TaskType.SPATIAL_COUNTING,
            valid_answer_types=frozenset({AnswerType.COUNT}),
            positive_examples=_partial_counting_example(),
            rejection_criteria=(
                SkillRejectionCriterion(
                    code="count_without_spatial_filter",
                    description="COUNT must consume a non-redundant FILTER/INTERSECT/EXCLUDE, not raw detections.",
                ),
                SkillRejectionCriterion(
                    code="count_not_uniquely_readable",
                    description=(
                        "Cropped, occluded or uncertain objects must not be counted unless the count stays unique."
                    ),
                    deterministic=False,
                ),
            ),
            support_check=_check_conditional_counting,
            required_primitives=frozenset({SpatialPrimitive.COUNT}),
            required_any_primitives=frozenset(
                {SpatialPrimitive.FILTER, SpatialPrimitive.INTERSECT, SpatialPrimitive.EXCLUDE}
            ),
            min_meaningful_operations=2,
            min_dependency_depth=2,
        ),
        SkillId.MULTI_HOP_REFERENCE: _spec(
            skill_id=SkillId.MULTI_HOP_REFERENCE,
            name_en="Multi-hop reference resolution",
            name_th="การอ้างอิงวัตถุหลายทอด",
            description_en="Resolve an object through two or more chained spatial references before answering.",
            description_th="อ้างอิงวัตถุผ่านการเชื่อมโยงเชิงพื้นที่อย่างน้อยสองทอดก่อนตอบ",
            task_type_hint=TaskType.MULTI_HOP,
            valid_answer_types=frozenset(
                {AnswerType.LABEL, AnswerType.DIRECTION, AnswerType.BOOLEAN, AnswerType.COUNT}
            ),
            positive_examples=_multi_hop_reference_example(),
            rejection_criteria=(
                SkillRejectionCriterion(
                    code="insufficient_reference_hops",
                    description="At least two meaningful operations must consume an earlier meaningful operation.",
                ),
                SkillRejectionCriterion(
                    code="unresolved_intermediate_reference",
                    description=(
                        "Every intermediate reference must resolve to a visible object; "
                        "an absent one rejects the question."
                    ),
                    deterministic=False,
                ),
            ),
            support_check=_check_multi_hop_reference,
            required_any_primitives=frozenset({SpatialPrimitive.RELATE, SpatialPrimitive.COMPARE}),
            min_meaningful_operations=3,
            min_dependency_depth=3,
        ),
        SkillId.LOGICAL_COMPOSITION: _spec(
            skill_id=SkillId.LOGICAL_COMPOSITION,
            name_en="Logical composition",
            name_th="การรวมเงื่อนไขเชิงตรรกะ",
            description_en="Combine two or more distinct spatial constraints with an intersection or exclusion.",
            description_th="รวมเงื่อนไขเชิงพื้นที่ที่ต่างกันตั้งแต่สองเงื่อนไขด้วยการตัดกันหรือการตัดออก",
            task_type_hint=TaskType.LOGICAL_COMPOSITION,
            valid_answer_types=frozenset(
                {AnswerType.COUNT, AnswerType.LABEL, AnswerType.SET, AnswerType.ORDERED, AnswerType.BOOLEAN}
            ),
            positive_examples=_logical_composition_example(),
            rejection_criteria=(
                SkillRejectionCriterion(
                    code="single_constraint_relabeled",
                    description=(
                        "A single FILTER labelled INTERSECT is not logical composition; two constraints are required."
                    ),
                ),
                SkillRejectionCriterion(
                    code="redundant_constraints",
                    description=(
                        "A repeated condition or a constraint implied by an earlier stricter one adds no logic."
                    ),
                ),
                SkillRejectionCriterion(
                    code="tautological_combination",
                    description="The combination must not be true or false for every object by construction.",
                    deterministic=False,
                ),
            ),
            support_check=_check_logical_composition,
            required_any_primitives=frozenset({SpatialPrimitive.INTERSECT, SpatialPrimitive.EXCLUDE}),
            min_meaningful_operations=2,
            min_dependency_depth=2,
        ),
        SkillId.SPATIAL_COMPARISON: _spec(
            skill_id=SkillId.SPATIAL_COMPARISON,
            name_en="Meaningful spatial comparison",
            name_th="การเปรียบเทียบเชิงพื้นที่",
            description_en="Compare one spatial property of two grounded objects, not a commonsense property.",
            description_th="เปรียบเทียบสมบัติเชิงพื้นที่อย่างหนึ่งของวัตถุสองชิ้นที่ยืนยันได้จากภาพ",
            task_type_hint=TaskType.COMPARISON,
            valid_answer_types=frozenset({AnswerType.BOOLEAN, AnswerType.DIRECTION, AnswerType.LABEL}),
            positive_examples=_spatial_comparison_example(),
            rejection_criteria=(
                SkillRejectionCriterion(
                    code="missing_grounded_references",
                    description="The comparison must name two grounded objects it compares.",
                ),
                SkillRejectionCriterion(
                    code="commonsense_comparison",
                    description="A comparison answerable without the image (a car larger than its wheel) is rejected.",
                    deterministic=False,
                ),
                SkillRejectionCriterion(
                    code="apparent_size_overclaim",
                    description="Image-plane size must be asked as apparent size, never asserted as physical size.",
                    deterministic=False,
                ),
            ),
            support_check=_check_spatial_comparison,
            required_primitives=frozenset({SpatialPrimitive.COMPARE}),
        ),
        SkillId.DEPTH_ORDERING: _spec(
            skill_id=SkillId.DEPTH_ORDERING,
            name_en="Depth ordering",
            name_th="การเรียงลำดับความลึก",
            description_en="Order two or more objects along a depth dimension and answer with the ordered list.",
            description_th="เรียงลำดับวัตถุตั้งแต่สองชิ้นตามมิติความลึก แล้วตอบเป็นรายการเรียงลำดับ",
            task_type_hint=TaskType.DEPTH_ORDER,
            valid_answer_types=frozenset({AnswerType.ORDERED}),
            positive_examples=_depth_ordering_example(),
            rejection_criteria=(
                SkillRejectionCriterion(
                    code="ordered_answer_too_short",
                    description="An ordering answers with at least two ordered items; one item is not an ordering.",
                ),
                SkillRejectionCriterion(
                    code="non_depth_ordering",
                    description=(
                        "The ordering must use a depth dimension (near/far, front/behind), not left-right order."
                    ),
                    deterministic=False,
                ),
                SkillRejectionCriterion(
                    code="unstable_order_evidence",
                    description="Each adjacent pair in the order must be distinguishable from the image.",
                    deterministic=False,
                ),
            ),
            support_check=_check_depth_ordering,
            required_primitives=frozenset({SpatialPrimitive.ORDER}),
        ),
        SkillId.PERSPECTIVE_TRANSFORM: _spec(
            skill_id=SkillId.PERSPECTIVE_TRANSFORM,
            name_en="Perspective transform",
            name_th="การเปลี่ยนมุมมองเชิงพื้นที่",
            description_en="Reason in an alternative viewpoint that is grounded in the observed layout.",
            description_th="ให้เหตุผลในมุมมองทางเลือกที่ยึดโยงกับตำแหน่งวัตถุที่เห็นในภาพ",
            task_type_hint=TaskType.PERSPECTIVE,
            valid_answer_types=frozenset({AnswerType.DIRECTION, AnswerType.BOOLEAN, AnswerType.LABEL}),
            positive_examples=_perspective_transform_example(),
            rejection_criteria=(
                SkillRejectionCriterion(
                    code="transform_without_dependency",
                    description="TRANSFORM must consume an earlier observation of the scene, not stand alone.",
                ),
                SkillRejectionCriterion(
                    code="unsupported_viewpoint",
                    description=(
                        "The new viewpoint must be visually inferable (front/behind/side); a floor plan is not."
                    ),
                    deterministic=False,
                ),
                SkillRejectionCriterion(
                    code="camera_disclaimer_not_transform",
                    description="A repeated camera-perspective disclaimer is not a viewpoint transformation.",
                    deterministic=False,
                ),
            ),
            support_check=_check_perspective_transform,
            required_primitives=frozenset({SpatialPrimitive.TRANSFORM}),
        ),
        SkillId.RELATIVE_POSITION: _spec(
            skill_id=SkillId.RELATIVE_POSITION,
            name_en="Relative position",
            name_th="ตำแหน่งสัมพัทธ์",
            description_en="Evaluate one image-frame relation between two visible objects.",
            description_th="ประเมินความสัมพันธ์เชิงตำแหน่งหนึ่งอย่างระหว่างวัตถุสองชิ้นในกรอบภาพ",
            task_type_hint=TaskType.RELATIVE_POSITION,
            valid_answer_types=frozenset({AnswerType.BOOLEAN, AnswerType.DIRECTION, AnswerType.LABEL}),
            positive_examples=_relative_position_example(),
            rejection_criteria=(
                SkillRejectionCriterion(
                    code="perspective_not_relative_position",
                    description=(
                        "A chain with TRANSFORM belongs to perspective_transform, not plain relative position."
                    ),
                ),
                SkillRejectionCriterion(
                    code="trivial_relation",
                    description=(
                        "The relation must not follow from fixed object structure alone (a wheel below a window)."
                    ),
                    deterministic=False,
                ),
                SkillRejectionCriterion(
                    code="ambiguous_reference",
                    description="Both objects must be uniquely identifiable in the image.",
                    deterministic=False,
                ),
            ),
            support_check=_check_relative_position,
            required_primitives=frozenset({SpatialPrimitive.RELATE}),
        ),
    }
)


def skill_specs() -> tuple[SkillSpec, ...]:
    """Every catalog entry in stable `SkillId` order (for prompt assembly)."""
    return tuple(SKILL_SPECS[skill_id] for skill_id in SkillId)


def get_skill_spec(skill_id: SkillId | str) -> SkillSpec:
    """Look up one skill spec; an unknown id raises with the valid ids named."""
    try:
        resolved = SkillId(skill_id)
    except ValueError as error:
        valid = ", ".join(member.value for member in SkillId)
        raise ValueError(f"unknown spatial skill {skill_id!r}; expected one of: {valid}") from error
    return SKILL_SPECS[resolved]


def check_skill_support(question: VlmQuestion, skill_id: SkillId | str) -> SkillSupport:
    """Check that one candidate's operation chain actually exercises the requested skill."""
    spec = get_skill_spec(skill_id)
    analysis = analyze_operations(question)
    failed: list[str] = []
    if not question.operation_steps:
        failed.append(CODE_MISSING_OPERATION_STEPS)
    if question.task_type is TaskType.EXISTENCE:
        failed.append(CODE_EXISTENCE_QUESTION)
    if analysis.trivial_steps:
        failed.append(CODE_TRIVIAL_AGGREGATION)
    if analysis.meaningful_operations == 0:
        failed.append(CODE_RECOGNITION_ONLY_CHAIN)
    meaningful = set(analysis.meaningful_primitives)
    if spec.required_primitives - meaningful:
        failed.append(CODE_MISSING_REQUIRED_PRIMITIVES)
    if spec.required_any_primitives and not spec.required_any_primitives & meaningful:
        failed.append(CODE_MISSING_REQUIRED_ANY_PRIMITIVES)
    if analysis.meaningful_operations < spec.min_meaningful_operations:
        failed.append(CODE_INSUFFICIENT_OPERATIONS)
    if analysis.meaningful_depth < spec.min_dependency_depth:
        failed.append(CODE_INSUFFICIENT_DEPTH)
    if question.answer_symbolic.type not in spec.valid_answer_types:
        failed.append(CODE_ANSWER_TYPE)
    failed.extend(spec.support_check(question, analysis))
    codes = tuple(dict.fromkeys(failed))
    if not codes:
        detail = f"structure satisfies {spec.skill_id.value} ({analysis.meaningful_operations} meaningful operations)"
    else:
        explained = [f"{code}: {_describe_code(spec, code)}" for code in codes]
        detail = f"does not satisfy {spec.skill_id.value}: " + " | ".join(explained)
    return SkillSupport(skill_id=spec.skill_id, supported=not codes, failed_codes=codes, detail=detail)


def _describe_code(spec: SkillSpec, code: str) -> str:
    criterion = spec._criterion(code)
    return criterion.description if criterion is not None else "unknown rejection code"


def validate_skill_coverage(questions: Sequence[VlmQuestion], requested: Sequence[SkillId | str]) -> SkillCoverage:
    """Match generated candidates one-to-one to the requested skills.

    A candidate is accepted for a request only when its operation chain satisfies that
    skill; an unmatched request is a rejected task the orchestrator may retry, and a
    candidate that satisfies no request is reported with its closest request's codes.
    """
    requested_ids = tuple(get_skill_spec(skill).skill_id for skill in requested)
    if not requested_ids:
        raise ValueError("at least one skill must be requested")
    if len(set(requested_ids)) != len(requested_ids):
        raise ValueError("the same skill must not be requested twice")
    supports = [[check_skill_support(question, skill_id) for skill_id in requested_ids] for question in questions]
    assigned: set[int] = set()
    matched: list[tuple[SkillId, int]] = []
    for column, skill_id in enumerate(requested_ids):
        for index, row in enumerate(supports):
            if index not in assigned and row[column].supported:
                matched.append((skill_id, index))
                assigned.add(index)
                break
    covered = {skill_id for skill_id, _ in matched}
    unmatched = tuple(skill_id for skill_id in requested_ids if skill_id not in covered)
    candidates: list[CandidateSkillMatch] = []
    for index, row in enumerate(supports):
        supported_skills = tuple(skill_id for column, skill_id in enumerate(requested_ids) if row[column].supported)
        if index in assigned:
            failed_codes: tuple[str, ...] = ()
        else:
            closest = min(range(len(requested_ids)), key=lambda column: (len(row[column].failed_codes), column))
            failed_codes = tuple(f"{requested_ids[closest].value}:{code}" for code in row[closest].failed_codes)
        candidates.append(
            CandidateSkillMatch(
                candidate_index=index,
                supported_skills=supported_skills,
                failed_codes=failed_codes,
            )
        )
    return SkillCoverage(
        requested=requested_ids,
        matched=tuple(matched),
        unmatched=unmatched,
        candidates=tuple(candidates),
    )


def example_question(example: SkillExample, *, difficulty_band: DifficultyBand = DifficultyBand.MEDIUM) -> VlmQuestion:
    """Build a validated `VlmQuestion` from a positive example (band is not part of a skill)."""
    steps = [
        OperationStep(
            step=index,
            primitive=step.primitive,
            target=step.target,
            depends_on=list(step.depends_on),
            detail=step.detail,
        )
        for index, step in enumerate(example.steps, start=1)
    ]
    symbolic = SymbolicAnswer(
        type=example.answer_type,
        value=example.answer_value,
        label_th=example.answer_th if example.answer_type is AnswerType.LABEL else None,
    )
    question = VlmQuestion(
        question_th=example.question_th,
        answer_th=example.answer_th,
        answer_symbolic=symbolic,
        task_type=example.task_type,
        difficulty_band=difficulty_band,
        reference_frame=ReferenceFrame.IMAGE,
        visual_evidence=["ภาพแสดงวัตถุที่อ้างถึง"],
        spatial_operations=[step.primitive.value for step in steps],
        reasoning_th="ให้เหตุผลจากตำแหน่งของวัตถุที่เห็นในภาพ",
        operation_steps=steps,
        grounded_labels=list(example.grounded_labels),
        uncertainty_flags=[],
    )
    question.validate()
    return question


def _weighted_sample_without_replacement(
    rng: Random, candidates: tuple[SkillId, ...], config: SkillSamplingConfig, count: int
) -> tuple[SkillId, ...]:
    """Draw `count` distinct skills without replacement, proportional to their weights."""
    remaining = list(candidates)
    picked: list[SkillId] = []
    for _ in range(count):
        total = sum(config.weight_of(skill_id) for skill_id in remaining)
        threshold = rng.random() * total
        cumulative = 0.0
        selected = remaining[-1]
        for skill_id in remaining:
            cumulative += config.weight_of(skill_id)
            if threshold < cumulative:
                selected = skill_id
                break
        picked.append(selected)
        remaining.remove(selected)
    return tuple(picked)


def sample_skill_requests(
    *, image_id: str, seed: int, config: SkillSamplingConfig | None = None
) -> tuple[SkillSpec, ...]:
    """Sample the skills one image is asked to produce, deterministically per (seed, image)."""
    if not image_id.strip():
        raise ValueError("image_id must be non-empty")
    settings = config or DEFAULT_SKILL_SAMPLING
    available = settings.available_skills()
    rng = Random(f"{seed}:{image_id}")
    count = rng.randint(settings.min_skills_per_image, min(settings.max_skills_per_image, len(available)))
    chosen = _weighted_sample_without_replacement(rng, available, settings, count)
    return tuple(SKILL_SPECS[skill_id] for skill_id in chosen)
