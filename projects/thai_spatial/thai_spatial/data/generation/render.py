"""Thai rendering of a sketched program: question, canonical answer and reasoning.

The renderer is deterministic and graph-grounded. It names objects with their Thai
label (a sketch only keeps objects whose Thai label is unique in the graph), uses
the frozen lexicons for directions and classifiers, states the reference frame
when the question is asked from someone's perspective, and never writes a numeral
into a counting question. The reasoning trace walks the program's execution steps
and states only evidence those steps carry; it ends with the answer statement.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from ...schemas import (
    AnswerType,
    Direction,
    RelationType,
    SceneGraph,
    SceneObject,
    SymbolicAnswer,
    TaskType,
)
from ...spatial.programs import (
    ExecutionStep,
    Program,
    ProgramError,
    ProgramResult,
    direction_axis,
    parse_evidence,
    program_children,
    symbolic_answer,
)
from ...thai_lexicon import (
    BOOLEAN_ALIASES_TH,
    DIRECTION_ALIASES_TH,
    DIRECTION_CANONICAL_TH,
    RELATION_QUESTION_TH,
    classifier_for,
    render_count_th,
)
from .sketches import QuestionSketch

#: Short direction words a two-choice direction question offers.
DIRECTION_WORD_TH: dict[RelationType, str] = {
    RelationType.LEFT_OF: "ทางซ้าย",
    RelationType.RIGHT_OF: "ทางขวา",
    RelationType.ABOVE: "ด้านบน",
    RelationType.BELOW: "ด้านล่าง",
    RelationType.IN_FRONT_OF: "ด้านหน้า",
    RelationType.BEHIND: "ด้านหลัง",
    RelationType.ON_PERSONS_LEFT: "ทางซ้ายมือ",
    RelationType.ON_PERSONS_RIGHT: "ทางขวามือ",
    RelationType.IN_FRONT_OF_PERSON: "ด้านหน้า",
    RelationType.BEHIND_PERSON: "ด้านหลัง",
}

#: Thai phrase that makes a question's non-viewer reference frame explicit.
FRAME_MARKER_TH = "จากมุมมองของ"

#: Person pronoun used when a question is asked from a person's viewpoint.
_PERSON_PRONOUN_TH = "เขา"

_SPACE = " "


class RenderError(ValueError):
    """The program's shape cannot be rendered into a grounded Thai question."""

    code = "unrenderable_program"

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class RenderLimits:
    """Length bounds a rendered question, answer and reasoning must respect."""

    min_question_chars: int
    max_question_chars: int
    max_answer_chars: int
    max_reasoning_chars: int

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> RenderLimits:
        """Build the limits from YAML, refusing unknown keys."""
        known = {"min_question_chars", "max_question_chars", "max_answer_chars", "max_reasoning_chars"}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ValueError(f"unknown render limit key(s): {unknown}")
        limits = cls(
            min_question_chars=int(mapping.get("min_question_chars", 8)),
            max_question_chars=int(mapping.get("max_question_chars", 160)),
            max_answer_chars=int(mapping.get("max_answer_chars", 120)),
            max_reasoning_chars=int(mapping.get("max_reasoning_chars", 700)),
        )
        limits.validate()
        return limits

    def validate(self) -> None:
        """Refuse bounds that cannot all hold."""
        if not 1 <= self.min_question_chars < self.max_question_chars:
            raise ValueError("render limits need 1 <= min_question_chars < max_question_chars")
        if self.max_answer_chars < 1 or self.max_reasoning_chars < 1:
            raise ValueError("render answer/reasoning limits must be positive")


@dataclass(frozen=True)
class RenderConfig:
    """Template identity plus the length bounds rendering enforces."""

    template_version: str
    limits: RenderLimits

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> RenderConfig:
        """Build the render config from YAML, refusing unknown keys."""
        known = {"template_version", "limits"}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ValueError(f"unknown render config key(s): {unknown}")
        template_version = mapping.get("template_version")
        if not isinstance(template_version, str) or not template_version:
            raise ValueError("render.template_version is required")
        limits_raw = mapping.get("limits")
        if not isinstance(limits_raw, Mapping):
            raise ValueError("render.limits must be a mapping")
        return cls(template_version=template_version, limits=RenderLimits.from_mapping(limits_raw))


@dataclass(frozen=True)
class RenderedAnswer:
    """Canonical Thai answer surface plus the other surfaces a reward accepts."""

    answer_th: str
    aliases_th: list[str]


@dataclass(frozen=True)
class RenderedQuestion:
    """Everything the Thai half of a question contributes to a QARecord."""

    question_th: str
    answer_th: str
    answer_aliases_th: list[str]
    reasoning_th: str


def render_sketch(
    sketch: QuestionSketch,
    result: ProgramResult,
    scene: SceneGraph,
    config: RenderConfig,
) -> RenderedQuestion:
    """Render a sketch's question, canonical answer and program-grounded reasoning."""
    program = sketch.program
    try:
        answer = symbolic_answer(program, result)
    except ProgramError as exc:
        raise RenderError("no_answer", f"the program states no answer: {exc}") from exc
    question = _question_th(program, sketch.task_type, scene, result)
    rendered = render_answer_text(program, answer, result, scene)
    reasoning = _reasoning_th(program, result, answer, rendered.answer_th)
    _check_limits(question, rendered.answer_th, reasoning, config.limits)
    return RenderedQuestion(
        question_th=question,
        answer_th=rendered.answer_th,
        answer_aliases_th=rendered.aliases_th,
        reasoning_th=reasoning,
    )


def render_answer_text(
    program: Program,
    answer: SymbolicAnswer,
    result: ProgramResult,
    scene: SceneGraph,
) -> RenderedAnswer:
    """Render the canonical Thai surface of a symbolic answer and its accepted variants."""
    match answer.type:
        case AnswerType.BOOLEAN:
            aliases = list(BOOLEAN_ALIASES_TH[bool(answer.value)])
            return RenderedAnswer(answer_th=aliases[0], aliases_th=aliases)
        case AnswerType.DIRECTION:
            direction = _direction_value(answer)
            canonical = DIRECTION_CANONICAL_TH[direction]
            aliases = _dedupe([*DIRECTION_ALIASES_TH[direction], canonical + "ครับ", canonical + "ค่ะ"])
            return RenderedAnswer(answer_th=canonical, aliases_th=aliases)
        case AnswerType.COUNT:
            count_value = int(answer.value)  # type: ignore[arg-type]
            canonical = render_count_th(count_value)
            caster = _count_classifier(program, scene)
            aliases = _dedupe([canonical, canonical + caster, canonical + "ครับ", canonical + "ค่ะ"])
            return RenderedAnswer(answer_th=canonical, aliases_th=aliases)
        case AnswerType.LABEL:
            label_th = answer.label_th or ""
            if not label_th:
                raise RenderError("no_answer", "a label answer needs its Thai surface")
            aliases = _dedupe([label_th, label_th + "ครับ", label_th + "ค่ะ"])
            return RenderedAnswer(answer_th=label_th, aliases_th=aliases)
        case AnswerType.SET:
            labels = sorted(_labels_for_ids(result, answer.value))  # type: ignore[arg-type]
            canonical = ", ".join(_duplicate_free(labels, "set"))
            return RenderedAnswer(answer_th=canonical, aliases_th=[canonical])
        case AnswerType.ORDERED:
            labels = _labels_for_ids(result, answer.value)  # type: ignore[arg-type]
            canonical = ", ".join(_duplicate_free(labels, "ordered"))
            return RenderedAnswer(answer_th=canonical, aliases_th=[canonical])
    raise RenderError("no_answer", f"cannot render answer type {answer.type.value!r}")


def render_symbolic_surfaces(answer: SymbolicAnswer, result: ProgramResult) -> dict[str, list[str]]:
    """Map each list-answer item (an object id) to the Thai surfaces its rendering uses."""
    if answer.type not in (AnswerType.SET, AnswerType.ORDERED):
        return {}
    if not isinstance(answer.value, list):
        raise RenderError("no_answer", "a list answer needs a list of items")
    surfaces: dict[str, list[str]] = {}
    for item in answer.value:
        binding = result.bindings.get(item)
        if binding is None or not binding.label_th:
            raise RenderError("no_answer", f"the trace never bound a Thai label for {item!r}")
        surfaces[item] = [binding.label_th]
    return surfaces


def has_explicit_frame(question_th: str) -> bool:
    """Whether a question states from whose viewpoint it is asked."""
    return FRAME_MARKER_TH in question_th


def _question_th(program: Program, task_type: TaskType, scene: SceneGraph, result: ProgramResult) -> str:
    match task_type:
        case TaskType.RELATIVE_POSITION:
            return _relative_position_question(program, scene)
        case TaskType.DEPTH_ORDER:
            return _depth_order_question(program, result, scene)
        case TaskType.CONTAINMENT:
            return _containment_question(program, scene)
        case TaskType.SPATIAL_COUNTING:
            return _counting_question(program, scene)
        case TaskType.COMPARISON:
            return _comparison_question(program, scene)
        case TaskType.MULTI_HOP:
            return _multi_hop_question(program, scene)
        case TaskType.LOGICAL_COMPOSITION:
            return _logical_question(program, scene)
        case TaskType.PERSPECTIVE:
            return _perspective_question(program, scene)
        case TaskType.EXISTENCE:
            return _existence_question(program, scene)
    raise RenderError("unrenderable_program", f"task type {task_type.value!r} has no template")


def _relative_position_question(program: Program, scene: SceneGraph) -> str:
    node = _expect_op(program, "relation")
    if node.get("answer") == "direction":
        return _direction_choice_question(node, scene)
    subject_np = _selector_label(node["subject"], scene)
    object_np = _selector_label(node["object"], scene)
    phrase = _relation_phrase(node)
    return f"{subject_np}{phrase}{object_np}หรือไม่?"


def _containment_question(program: Program, scene: SceneGraph) -> str:
    node = _expect_relation(program, RelationType.INSIDE)
    subject_np = _selector_label(node["subject"], scene)
    object_np = _selector_label(node["object"], scene)
    return f"{subject_np}{RELATION_QUESTION_TH[RelationType.INSIDE]}{object_np}หรือไม่?"


def _perspective_question(program: Program, scene: SceneGraph) -> str:
    node = _expect_op(program, "relation")
    subject_np = _selector_label(node["subject"], scene)
    person = _selector_object(node["object"], scene)
    person_np = person.label_th
    frame = f"{FRAME_MARKER_TH}{person_np}ในภาพ"
    if node.get("answer") == "direction":
        first, second = direction_axis(node["predicate"])
        first_word = DIRECTION_WORD_TH[first]
        second_word = DIRECTION_WORD_TH[second]
        return f"{frame} {subject_np}อยู่{first_word}หรือ{second_word}ของ{_PERSON_PRONOUN_TH}?"
    phrase = _relation_phrase(node)
    return f"{frame} {subject_np}{phrase}{_PERSON_PRONOUN_TH}หรือไม่?"


def _counting_question(program: Program, scene: SceneGraph) -> str:
    node = _expect_op(program, "count")
    source = node["source"]
    if source["op"] != "select_label":
        raise RenderError("unrenderable_program", "a counting question needs a label group")
    label = source["label"]
    matched = scene.objects_by_label(label)
    if not matched:
        raise RenderError("unrenderable_program", f"counting label {label!r} matches no object")
    label_th = _single_label_th(matched, "counting group")
    caster = classifier_for(label)
    return f"ในภาพมี{label_th}ทั้งหมดกี่{caster}?"


def _existence_question(program: Program, scene: SceneGraph) -> str:
    node = _expect_op(program, "exists")
    source = node["source"]
    if source["op"] != "select_label":
        raise RenderError("unrenderable_program", "an existence question needs a label group")
    matched = scene.objects_by_label(source["label"])
    if not matched:
        raise RenderError("unrenderable_program", f"existence label {source['label']!r} matches no object")
    label_th = _single_label_th(matched, "existence group")
    return f"ในภาพมี{label_th}หรือไม่?"


def _comparison_question(program: Program, scene: SceneGraph) -> str:
    node = _expect_op(program, "compare_area")
    first = _selector_label(node["subject"], scene)
    second = _selector_label(node["object"], scene)
    return f"เมื่อมองจากภาพ {first}หรือ{second}มีขนาดใหญ่กว่ากัน?"


def _depth_order_question(program: Program, result: ProgramResult, scene: SceneGraph) -> str:
    ordered_ids = result.value
    if not isinstance(ordered_ids, list):
        raise RenderError("unrenderable_program", "a depth-order program returned no ordered ids")
    answer_labels = _labels_for_ids_from_scene(scene, ordered_ids)
    naming_ids = sorted(_resolved_ids(program, scene))
    naming_labels = [scene.object_by_id(object_id).label_th for object_id in naming_ids]
    if naming_labels == answer_labels and len(naming_labels) > 1:
        naming_labels = [*naming_labels[1:], naming_labels[0]]
    list_phrase = _thai_list(naming_labels)
    return f"{list_phrase} เรียงจากใกล้สุดไปไกลสุดเป็นลำดับใด?"


def _multi_hop_question(program: Program, scene: SceneGraph) -> str:
    node = _expect_op(program, "and", "or")
    joiner = " และ" if node["op"] == "and" else " หรือ"
    clauses = [_relation_clause(operand, scene) for operand in node["operands"]]
    return joiner.join(clauses) + "ใช่หรือไม่?"


def _logical_question(program: Program, scene: SceneGraph) -> str:
    node = _expect_op(program, "and", "or", "not")
    if node["op"] == "not":
        negation = _negated_relation_clause(node["operand"], scene)
        return f"{negation}ใช่หรือไม่?"
    joiner = " และ" if node["op"] == "and" else " หรือ"
    clauses = [_relation_clause(operand, scene) for operand in node["operands"]]
    return f"{joiner}".join(clauses) + "ใช่หรือไม่?"


def _direction_choice_question(node: Program, scene: SceneGraph) -> str:
    subject_np = _selector_label(node["subject"], scene)
    object_np = _selector_label(node["object"], scene)
    first, second = direction_axis(node["predicate"])
    return f"{subject_np}อยู่{DIRECTION_WORD_TH[first]}หรือ{DIRECTION_WORD_TH[second]}ของ{object_np}?"


def _relation_phrase(node: Program) -> str:
    predicate = RelationType(node["predicate"])
    phrase = RELATION_QUESTION_TH.get(predicate)
    if phrase is None:
        raise RenderError("unrenderable_program", f"relation {predicate.value!r} has no Thai phrase")
    return phrase


def _relation_clause(node: Program, scene: SceneGraph) -> str:
    relation_node = _expect_op(node, "relation")
    subject_np = _selector_label(relation_node["subject"], scene)
    object_np = _selector_label(relation_node["object"], scene)
    return f"{subject_np}{_relation_phrase(relation_node)}{object_np}"


def _negated_relation_clause(node: Program, scene: SceneGraph) -> str:
    relation_node = _expect_op(node, "relation")
    subject_np = _selector_label(relation_node["subject"], scene)
    object_np = _selector_label(relation_node["object"], scene)
    return f"{subject_np}{_negated_phrase(relation_node)}{object_np}"


def _negated_phrase(node: Program) -> str:
    phrase = _relation_phrase(node)
    if not phrase.startswith("อยู่"):
        raise RenderError("unrenderable_program", f"relation phrase {phrase!r} cannot be negated")
    return "ไม่ได้" + phrase


def _reasoning_th(
    program: Program,
    result: ProgramResult,
    answer: SymbolicAnswer,
    answer_th: str,
) -> str:
    sentences: list[str] = []
    steps = iter(result.steps)
    for node, step in _walk_with_steps(program, steps):
        if node["op"] in ("ref", "select_label", "select_attr"):
            continue
        sentence = _evidence_sentence(node, step, result)
        if sentence:
            sentences.append(sentence)
    if not 2 <= len(sentences) + 1 <= 4:
        raise RenderError("unrenderable_program", "the reasoning trace needs two to four sentences")
    sentences.append(f"ดังนั้นคำตอบคือ{answer_th}")
    return _SPACE.join(sentences)


def _walk_with_steps(
    node: Program,
    steps: Iterator[ExecutionStep],
) -> Iterator[tuple[Program, ExecutionStep]]:
    for child in program_children(node):
        yield from _walk_with_steps(child, steps)
    try:
        step = next(steps)
    except StopIteration:
        raise RenderError("unrenderable_program", "the execution trace is shorter than the program") from None
    if step.op != node["op"]:
        raise RenderError("unrenderable_program", f"trace step {step.op!r} does not match node {node['op']!r}")
    yield node, step


def _evidence_sentence(node: Program, step: ExecutionStep, result: ProgramResult) -> str:
    match node["op"]:
        case "relation":
            return _relation_sentence(node, step, result)
        case "count":
            return _count_sentence(node, step, result)
        case "exists":
            labels = _step_labels(step, result)
            label_th = labels[0] if labels else ""
            return f"ในภาพตรวจพบ{label_th}อย่างน้อยหนึ่งรายการ"
        case "depth_order":
            labels = _step_labels(step, result)
            return f"เมื่อเรียงตามความลึกจากใกล้ไปไกล ได้แก่ {_thai_list(labels)}"
        case "closer":
            fields = parse_evidence(step.evidence)
            labels = _binding_labels(result)
            nearer = labels.get(fields.get("nearer_id", ""), "")
            others = [label for object_id, label in labels.items() if object_id != fields.get("nearer_id", "")]
            farther = others[0] if others else ""
            return f"เมื่อพิจารณาความลึก {nearer}อยู่ใกล้กว่า{farther}"
        case "compare_area":
            fields = parse_evidence(step.evidence)
            labels = _binding_labels(result)
            larger = labels.get(fields.get("larger_id", ""), "")
            others = [label for object_id, label in labels.items() if object_id != fields.get("larger_id", "")]
            smaller = others[0] if others else ""
            return f"เมื่อมองจากภาพ พื้นที่ของ{larger}ใหญ่กว่าพื้นที่ของ{smaller}"
        case "and":
            return _logical_sentence(step, "ทั้งสองข้อความเป็นจริง", "มีอย่างน้อยหนึ่งข้อความที่ไม่เป็นจริง")
        case "or":
            return _logical_sentence(step, "มีอย่างน้อยหนึ่งข้อความที่เป็นจริง", "ทั้งสองข้อความไม่เป็นจริง")
        case "not":
            fields = parse_evidence(step.evidence)
            return "ข้อความเดิมไม่เป็นจริง" if fields.get("operand") == "true" else "ข้อความเดิมเป็นจริง"
    raise RenderError("unrenderable_program", f"no reasoning template for op {node['op']!r}")


def _relation_sentence(node: Program, step: ExecutionStep, result: ProgramResult) -> str:
    fields = parse_evidence(step.evidence)
    labels = _binding_labels(result)
    subject_np = labels.get(step.object_ids[0], "") if len(step.object_ids) > 0 else ""
    object_np = labels.get(step.object_ids[1], "") if len(step.object_ids) > 1 else ""
    frame = fields.get("frame", "image")
    holds = fields.get("holds") == "true"
    if frame == "object":
        prefix = f"{FRAME_MARKER_TH}{object_np}ในภาพ "
        return f"{prefix}{subject_np}{_affirm_or_negate(node, holds)}{_PERSON_PRONOUN_TH}"
    qualifier = "ในภาพ" if frame == "image" else "เมื่อพิจารณาความลึก"
    return f"{subject_np}{_affirm_or_negate(node, holds)}{object_np}{qualifier}"


def _affirm_or_negate(node: Program, holds: bool) -> str:
    return _relation_phrase(node) if holds else _negated_phrase(node)


def _count_sentence(node: Program, step: ExecutionStep, result: ProgramResult) -> str:
    labels = _step_labels(step, result)
    label_th = labels[0] if labels else ""
    fields = parse_evidence(step.evidence)
    count_value = int(fields.get("matched", "0"))
    source = node["source"]
    caster = classifier_for(source["label"]) if source["op"] == "select_label" else "ชิ้น"
    return f"ในภาพตรวจพบ{label_th}จำนวน{render_count_th(count_value)}{caster}"


def _logical_sentence(step: ExecutionStep, true_sentence: str, false_sentence: str) -> str:
    return true_sentence if step.outcome == "true" else false_sentence


def _check_limits(question: str, answer_th: str, reasoning: str, limits: RenderLimits) -> None:
    if not limits.min_question_chars <= len(question) <= limits.max_question_chars:
        raise RenderError("question_length", f"question length {len(question)} is outside the configured bounds")
    if len(answer_th) > limits.max_answer_chars:
        raise RenderError("answer_length", f"answer length {len(answer_th)} exceeds the configured limit")
    if len(reasoning) > limits.max_reasoning_chars:
        raise RenderError("reasoning_length", f"reasoning length {len(reasoning)} exceeds the configured limit")
    if "  " in question or "  " in reasoning:
        raise RenderError("naturalness", "rendered Thai must not contain doubled spaces")
    if not question.endswith("?"):
        raise RenderError("naturalness", "a rendered question must end with a question mark")


def _direction_value(answer: SymbolicAnswer) -> Direction:
    try:
        return Direction(answer.value)  # type: ignore[arg-type]
    except ValueError as exc:
        raise RenderError("no_answer", f"{answer.value!r} is not a direction") from exc


def _expect_op(program: Program, *ops: str) -> Program:
    if program["op"] not in ops:
        raise RenderError("unrenderable_program", f"expected op {' or '.join(ops)}, got {program['op']!r}")
    return program


def _expect_relation(program: Program, predicate: RelationType) -> Program:
    node = _expect_op(program, "relation")
    if node["predicate"] != predicate.value:
        raise RenderError("unrenderable_program", f"expected relation {predicate.value!r}")
    return node


def _selector_object(selector: Program, scene: SceneGraph) -> SceneObject:
    identifiers = _resolved_ids(selector, scene)
    if len(identifiers) != 1:
        raise RenderError("unrenderable_program", f"a selector resolved to {len(identifiers)} objects")
    return scene.object_by_id(identifiers[0])


def _selector_label(selector: Program, scene: SceneGraph) -> str:
    return _selector_object(selector, scene).label_th


def _resolved_ids(program: Program, scene: SceneGraph) -> list[str]:
    identifiers: list[str] = []
    for node in _iter_nodes(program):
        match node["op"]:
            case "ref":
                identifiers.append(node["object_id"])
            case "select_label":
                identifiers.extend(scene_object.object_id for scene_object in scene.objects_by_label(node["label"]))
            case "select_attr":
                identifiers.extend(
                    scene_object.object_id
                    for scene_object in scene.objects_by_label(node["label"])
                    if any(
                        attribute.name == node["attribute"] and attribute.value == node["value"]
                        for attribute in scene_object.attributes
                    )
                )
    return _dedupe(identifiers)


def _iter_nodes(program: Program) -> Iterator[Program]:
    for child in program_children(program):
        yield from _iter_nodes(child)
    yield program


def _single_label_th(objects: list[SceneObject], role: str) -> str:
    label_ths = {scene_object.label_th for scene_object in objects}
    if len(label_ths) != 1:
        raise RenderError("unrenderable_program", f"the {role} has several Thai labels {sorted(label_ths)}")
    return next(iter(label_ths))


def _count_classifier(program: Program, scene: SceneGraph) -> str:
    if program["op"] != "count":
        return "ชิ้น"
    source = program["source"]
    if source["op"] != "select_label":
        return "ชิ้น"
    return classifier_for(source["label"])


def _labels_for_ids_from_scene(scene: SceneGraph, identifiers: list[str]) -> list[str]:
    return [scene.object_by_id(object_id).label_th for object_id in identifiers]


def _binding_labels(result: ProgramResult) -> dict[str, str]:
    return {object_id: binding.label_th for object_id, binding in result.bindings.items()}


def _labels_for_ids(result: ProgramResult, identifiers: list[str]) -> list[str]:
    labels: list[str] = []
    for object_id in identifiers:
        binding = result.bindings.get(object_id)
        if binding is None or not binding.label_th:
            raise RenderError("no_answer", f"the trace never bound a Thai label for {object_id!r}")
        labels.append(binding.label_th)
    return labels


def _duplicate_free(labels: list[str], answer_role: str) -> list[str]:
    """List answers are only parseable when every item has a distinct surface."""
    if len(set(labels)) != len(labels):
        raise RenderError("ambiguous_set", f"the {answer_role} answer repeats a Thai surface: {labels}")
    return labels


def _step_labels(step: ExecutionStep, result: ProgramResult) -> list[str]:
    bindings = result.bindings
    labels: list[str] = []
    for object_id in step.object_ids:
        binding = bindings.get(object_id)
        if binding is not None:
            labels.append(binding.label_th)
    return labels


def _thai_list(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return " ".join(items[:-1]) + " และ" + items[-1]


def _dedupe(items: list[str]) -> list[str]:
    result: list[str] = []
    for item in items:
        if item not in result:
            result.append(item)
    return result
