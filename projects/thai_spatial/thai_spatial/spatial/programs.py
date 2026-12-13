"""Functional programs over a scene graph: the symbolic core of question generation.

A program is a nested JSON object whose every node carries an ``op`` key. The
language has selectors (``ref``, ``select_label``, ``select_attr``), spatial
queries (``relation``, ``count``, ``exists``, ``depth_order``, ``closer``,
``compare_area``) and Kleene three-valued logic (``and``, ``or``, ``not``) so a
missing depth measurement is never converted by negation into a claim.

Programs serialize to a canonical S-expression, parse back to an equal tree, and
hash stably; ``execute_program`` evaluates one against a ``SceneGraph`` and keeps
an ordered trace whose evidence strings the Thai renderer turns into a reasoning
trace. ``answer_type`` and ``symbolic_answer`` then turn a result into the
language-independent ground truth stored on a ``QARecord``.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from ..schemas import AnswerType, Direction, RelationType, SceneGraph, SceneObject, SymbolicAnswer
from ..thai_lexicon import RELATION_DIRECTION_ANSWER
from .relations import RELATION_FRAMES, RelationEvidence, RelationThresholds, evaluate_relation

type Program = dict[str, Any]

#: Ops that produce a set of object ids. They are the only legal operand of the
#: aggregate ops and of every singleton-consuming op.
SELECTOR_OPS: tuple[str, ...] = ("ref", "select_label", "select_attr")

#: Ops whose value is a boolean (or None when the evidence is absent).
BOOLEAN_OPS: tuple[str, ...] = ("relation", "exists", "and", "or", "not")

#: Every op the language defines.
PROGRAM_OPS: tuple[str, ...] = (
    "ref",
    "select_label",
    "select_attr",
    "relation",
    "count",
    "exists",
    "depth_order",
    "closer",
    "compare_area",
    "and",
    "or",
    "not",
)

_OBJECT_ID_RE = re.compile(r"^o[0-9]+$")
#: An atom is a bare token; anything else is written as a JSON string literal.
_ATOM_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")

#: Person-frame predicates have no entry in the frozen lexicon; they answer with
#: a direction relative to the person rather than to the image plane.
_PERSON_DIRECTIONS: dict[RelationType, Direction] = {
    RelationType.ON_PERSONS_LEFT: Direction.LEFT,
    RelationType.ON_PERSONS_RIGHT: Direction.RIGHT,
    RelationType.IN_FRONT_OF_PERSON: Direction.FRONT,
    RelationType.BEHIND_PERSON: Direction.BEHIND,
}

_DIRECTION_FOR_PREDICATE: dict[RelationType, Direction] = {**RELATION_DIRECTION_ANSWER, **_PERSON_DIRECTIONS}

#: Predicate pairs a direction question chooses between. The two predicates of an
#: axis are mutually exclusive, so exactly one may hold.
DIRECTION_AXES: tuple[tuple[RelationType, RelationType], ...] = (
    (RelationType.LEFT_OF, RelationType.RIGHT_OF),
    (RelationType.ABOVE, RelationType.BELOW),
    (RelationType.IN_FRONT_OF, RelationType.BEHIND),
    (RelationType.ON_PERSONS_LEFT, RelationType.ON_PERSONS_RIGHT),
    (RelationType.IN_FRONT_OF_PERSON, RelationType.BEHIND_PERSON),
)


class ProgramError(ValueError):
    """A program is malformed, refers to absent evidence, or cannot be answered exactly.

    ``code`` is a stable machine-readable rejection reason; generators count it
    and verifiers report it verbatim.
    """

    code: str = "program_error"


class ProgramParseError(ProgramError):
    """The S-expression is not syntactically a program."""

    code = "program_parse_error"


class InvalidProgramError(ProgramError):
    """The tree is syntactically fine but breaks an op's static contract."""

    code = "invalid_program"


class UnknownObjectError(ProgramError):
    """A ``ref`` names an object id the scene graph does not contain."""

    code = "unknown_object"


class EmptySelectionError(ProgramError):
    """A singleton operand resolved to no object."""

    code = "empty_selection"


class AmbiguousSelectionError(ProgramError):
    """A singleton operand resolved to more than one object."""

    code = "ambiguous_selection"


class MissingEvidenceError(ProgramError):
    """The scene graph carries no evidence for the quantity the op needs."""

    code = "missing_evidence"


class AmbiguousDepthOrderError(ProgramError):
    """Two objects sit within the depth tolerance, so their order is not decidable."""

    code = "ambiguous_depth_order"


class AmbiguousSizeComparisonError(ProgramError):
    """Two apparent areas are too close to name the larger one."""

    code = "ambiguous_size_comparison"


class NoAnswerEvidenceError(ProgramError):
    """The executed value is unknown, so no answer may be stated."""

    code = "no_answer_evidence"


class UnresolvableLabelError(ProgramError):
    """A label answer does not map back to exactly one scene object."""

    code = "unresolvable_label"


@dataclass(frozen=True)
class ExecutionStep:
    """One evaluated node, in post-order, with its machine-readable evidence."""

    op: str
    object_ids: tuple[str, ...]
    outcome: str
    evidence: str


@dataclass(frozen=True)
class ObjectBinding:
    """The scene facts about one object the program touched, for label answers."""

    object_id: str
    label: str
    label_th: str
    confidence: float
    area: float
    depth: float | None


@dataclass
class ProgramResult:
    """The value of a program and the ordered trace that produced it."""

    value: bool | int | str | list[str] | None
    steps: list[ExecutionStep]
    bindings: dict[str, ObjectBinding]


def ref(object_id: str) -> Program:
    """Select one object by id."""
    return {"op": "ref", "object_id": object_id}


def select_label(label: str) -> Program:
    """Select every object whose canonical label or alias is ``label``."""
    return {"op": "select_label", "label": label}


def select_attr(label: str, attribute: str, value: str) -> Program:
    """Select objects of ``label`` whose ``attribute`` equals ``value``."""
    return {"op": "select_attr", "label": label, "attribute": attribute, "value": value}


def relation(
    predicate: RelationType | str,
    subject: Program,
    object: Program,
    *,
    answer: Literal["boolean", "direction"] = "boolean",
) -> Program:
    """Test one spatial predicate between two singleton selectors.

    ``answer="direction"`` marks the node as the ground truth for a "where is A
    relative to B" question, whose answer is the predicate's canonical direction
    rather than a boolean.
    """
    node: Program = {
        "op": "relation",
        "predicate": RelationType(predicate).value,
        "subject": subject,
        "object": object,
    }
    if answer == "direction":
        node["answer"] = "direction"
    return node


def count(source: Program) -> Program:
    """Count the objects selected by ``source`` (an aggregate op)."""
    return {"op": "count", "source": source}


def exists(source: Program) -> Program:
    """Whether ``source`` selects at least one object (an aggregate op)."""
    return {"op": "exists", "source": source}


def depth_order(sources: list[Program]) -> Program:
    """Order two or more singleton selectors from nearest to farthest."""
    return {"op": "depth_order", "sources": list(sources)}


def closer(subject: Program, object: Program) -> Program:
    """Return the label of the nearer of two singleton selectors."""
    return {"op": "closer", "subject": subject, "object": object}


def compare_area(subject: Program, object: Program) -> Program:
    """Return the label of the larger of two selectors by apparent image area."""
    return {"op": "compare_area", "subject": subject, "object": object}


def logical_and(operands: list[Program]) -> Program:
    """Kleene conjunction of two or more boolean programs."""
    return {"op": "and", "operands": list(operands)}


def logical_or(operands: list[Program]) -> Program:
    """Kleene disjunction of two or more boolean programs."""
    return {"op": "or", "operands": list(operands)}


def negate(operand: Program) -> Program:
    """Kleene negation of a boolean program; unknown evidence stays unknown."""
    return {"op": "not", "operand": operand}


def direction_for_relation(predicate: RelationType | str) -> Direction:
    """Return the canonical direction a relation asserts for its subject."""
    resolved = RelationType(predicate)
    try:
        return _DIRECTION_FOR_PREDICATE[resolved]
    except KeyError as exc:
        raise NoAnswerEvidenceError(f"relation {resolved.value!r} asserts no direction") from exc


def direction_axis(predicate: RelationType | str) -> tuple[RelationType, RelationType]:
    """Return the mutually exclusive predicate pair ``predicate`` belongs to."""
    resolved = RelationType(predicate)
    for first, second in DIRECTION_AXES:
        if resolved in (first, second):
            return first, second
    raise NoAnswerEvidenceError(f"relation {resolved.value!r} sits on no direction axis")


def validate_program(program: Any) -> Program:
    """Return the canonical form of ``program`` or raise a typed error.

    Canonical form has exactly the keys each op declares, string predicates and
    no optional key whose value is the default.
    """
    if not isinstance(program, dict):
        raise InvalidProgramError(f"a program node is a mapping, got {type(program).__name__}")
    op = program.get("op")
    if not isinstance(op, str) or op not in PROGRAM_OPS:
        raise InvalidProgramError(f"unknown program op {op!r}")
    match op:
        case "ref":
            _check_keys(op, program, {"object_id"})
            object_id = _expect_str(op, program, "object_id")
            if not _OBJECT_ID_RE.fullmatch(object_id):
                raise InvalidProgramError(f"ref object_id {object_id!r} is not an object id")
            return {"op": op, "object_id": object_id}
        case "select_label":
            _check_keys(op, program, {"label"})
            return {"op": op, "label": _expect_str(op, program, "label")}
        case "select_attr":
            _check_keys(op, program, {"label", "attribute", "value"})
            return {
                "op": op,
                "label": _expect_str(op, program, "label"),
                "attribute": _expect_str(op, program, "attribute"),
                "value": _expect_str(op, program, "value"),
            }
        case "relation":
            _check_keys(op, program, {"predicate", "subject", "object"}, {"answer"})
            predicate = _expect_predicate(program)
            node: Program = {
                "op": op,
                "predicate": predicate.value,
                "subject": _validate_selector(program["subject"]),
                "object": _validate_selector(program["object"]),
            }
            answer = program.get("answer")
            if answer is not None:
                if answer != "direction":
                    raise InvalidProgramError("relation.answer must be 'direction' when present")
                direction_for_relation(predicate)
                node["answer"] = "direction"
            return node
        case "count" | "exists":
            _check_keys(op, program, {"source"})
            return {"op": op, "source": _validate_selector(program["source"])}
        case "depth_order":
            _check_keys(op, program, {"sources"})
            sources = program["sources"]
            if not isinstance(sources, list) or len(sources) < 2:
                raise InvalidProgramError("depth_order needs at least two sources")
            return {"op": op, "sources": [_validate_selector(source) for source in sources]}
        case "closer" | "compare_area":
            _check_keys(op, program, {"subject", "object"})
            return {
                "op": op,
                "subject": _validate_selector(program["subject"]),
                "object": _validate_selector(program["object"]),
            }
        case "and" | "or":
            _check_keys(op, program, {"operands"})
            operands = program["operands"]
            if not isinstance(operands, list) or len(operands) < 2:
                raise InvalidProgramError(f"{op} needs at least two operands")
            return {"op": op, "operands": [_validate_boolean(operand) for operand in operands]}
        case "not":
            _check_keys(op, program, {"operand"})
            return {"op": op, "operand": _validate_boolean(program["operand"])}
    raise InvalidProgramError(f"unknown program op {op!r}")  # unreachable: PROGRAM_OPS is exhaustive


def program_children(program: Program) -> tuple[Program, ...]:
    """Return a validated node's child programs in evaluation order."""
    node = validate_program(program)
    match node["op"]:
        case "ref" | "select_label" | "select_attr":
            return ()
        case "relation":
            return (node["subject"], node["object"])
        case "count" | "exists":
            return (node["source"],)
        case "depth_order":
            return tuple(node["sources"])
        case "closer" | "compare_area":
            return (node["subject"], node["object"])
        case "and" | "or":
            return tuple(node["operands"])
        case "not":
            return (node["operand"],)
    raise InvalidProgramError(f"unknown program op {node['op']!r}")


def generate_evidence(fields: dict[str, str | int | float]) -> str:
    """Join evidence fields into the stable ``key=value; ...`` string the trace stores."""
    return "; ".join(f"{key}={_sanitize(value)}" for key, value in sorted(fields.items()))


def parse_evidence(evidence: str) -> dict[str, str]:
    """Split an evidence string back into its fields."""
    fields: dict[str, str] = {}
    for part in evidence.split("; "):
        if not part:
            continue
        key, separator, value = part.partition("=")
        if separator:
            fields[key] = value
    return fields


def serialize_program(program: Program) -> str:
    """Return the canonical S-expression of ``program``."""
    node = validate_program(program)
    args = _serialize_args(node)
    return "(" + " ".join([node["op"], *args]) + ")"


def parse_program(text: str) -> Program:
    """Parse a canonical S-expression back into a validated program tree."""
    if not isinstance(text, str):
        raise ProgramParseError(f"program text must be a string, got {type(text).__name__}")
    parser = _Parser(_tokenize(text))
    program = parser.parse_node()
    parser.expect_end()
    return validate_program(program)


def program_hash(program: Program) -> str:
    """Return the stable SHA-256 hex digest of a program's canonical serialization."""
    return hashlib.sha256(serialize_program(program).encode("utf-8")).hexdigest()


def execute_program(
    program: Program,
    scene: SceneGraph,
    *,
    thresholds: RelationThresholds | None = None,
) -> ProgramResult:
    """Execute ``program`` over ``scene`` and return its value with an ordered trace."""
    node = validate_program(program)
    executor = _Executor(scene, thresholds or RelationThresholds())
    value = executor.evaluate(node)
    return ProgramResult(value=value, steps=executor.steps, bindings=executor.bindings)


def required_object_ids(result: ProgramResult) -> list[str]:
    """Every object id the execution touched, sorted for a deterministic record."""
    return sorted({object_id for step in result.steps for object_id in step.object_ids})


def answer_type(program: Program) -> AnswerType:
    """Return the shape of the symbolic answer the program produces."""
    node = validate_program(program)
    match node["op"]:
        case "ref" | "select_label" | "select_attr":
            return AnswerType.SET
        case "relation":
            return AnswerType.DIRECTION if node.get("answer") == "direction" else AnswerType.BOOLEAN
        case "count":
            return AnswerType.COUNT
        case "exists" | "and" | "or" | "not":
            return AnswerType.BOOLEAN
        case "depth_order":
            return AnswerType.ORDERED
        case "closer" | "compare_area":
            return AnswerType.LABEL
    raise InvalidProgramError(f"unknown program op {node['op']!r}")


def symbolic_answer(program: Program, result: ProgramResult) -> SymbolicAnswer:
    """Convert an execution result into the language-independent ground truth.

    A list answer holds object ids in evaluation order (sorted for a SET): the
    Thai item surfaces the reward normalizer needs are stored per item on the
    QARecord's `symbolic_surfaces`, so the symbolic value itself stays
    language-independent. Raises `NoAnswerEvidenceError` when the result is
    unknown, so a caller can never turn missing evidence into a stated answer.
    """
    node = validate_program(program)
    shape = answer_type(node)
    value = result.value
    if shape is AnswerType.BOOLEAN:
        if not isinstance(value, bool):
            raise NoAnswerEvidenceError("the program's truth is unknown")
        return SymbolicAnswer(type=AnswerType.BOOLEAN, value=value)
    if shape is AnswerType.DIRECTION:
        if value is not True:
            raise NoAnswerEvidenceError("a direction answer needs its relation to hold")
        return SymbolicAnswer(type=AnswerType.DIRECTION, value=direction_for_relation(node["predicate"]))
    if shape is AnswerType.COUNT:
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidProgramError("the count program returned a non-count value")
        return SymbolicAnswer(type=AnswerType.COUNT, value=value)
    if shape is AnswerType.LABEL:
        if not isinstance(value, str) or not value:
            raise NoAnswerEvidenceError("the comparison program returned no label")
        label_th = _label_th_for(result, value)
        return SymbolicAnswer(type=AnswerType.LABEL, value=value, label_th=label_th)
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise InvalidProgramError(f"a {shape.value} program returned a non-list value")
    if shape is AnswerType.SET:
        return SymbolicAnswer(type=AnswerType.SET, value=sorted(value))
    return SymbolicAnswer(type=AnswerType.ORDERED, value=list(value))


def _label_th_for(result: ProgramResult, label: str) -> str:
    """Resolve a label answer to the Thai surface of exactly one scene object."""
    matches = [binding for binding in result.bindings.values() if binding.label == label]
    if len(matches) != 1:
        raise UnresolvableLabelError(f"label {label!r} matches {len(matches)} objects, not one")
    return matches[0].label_th


def _check_keys(op: str, node: dict[str, Any], required: set[str], optional: set[str] | None = None) -> None:
    keys = set(node) - {"op"}
    missing = sorted(required - keys)
    unknown = sorted(keys - required - (optional or set()))
    if missing:
        raise InvalidProgramError(f"{op} is missing key(s) {missing}")
    if unknown:
        raise InvalidProgramError(f"{op} has unknown key(s) {unknown}")


def _expect_str(op: str, node: dict[str, Any], key: str) -> str:
    value = node[key]
    if not isinstance(value, str) or not value:
        raise InvalidProgramError(f"{op}.{key} must be a non-empty string")
    return value


def _expect_predicate(node: dict[str, Any]) -> RelationType:
    raw = node["predicate"]
    try:
        return RelationType(raw)
    except ValueError as exc:
        raise InvalidProgramError(f"relation.predicate {raw!r} is not a relation") from exc


def _validate_selector(node: Any) -> Program:
    if not isinstance(node, dict) or node.get("op") not in SELECTOR_OPS:
        raise InvalidProgramError("a selector operand must be ref, select_label or select_attr")
    return validate_program(node)


def _validate_boolean(node: Any) -> Program:
    if not isinstance(node, dict) or node.get("op") not in BOOLEAN_OPS:
        raise InvalidProgramError("a boolean operand must be relation, exists, and, or or not")
    return validate_program(node)


def _serialize_args(node: Program) -> list[str]:
    match node["op"]:
        case "ref":
            return [_atom(node["object_id"])]
        case "select_label":
            return [_atom(node["label"])]
        case "select_attr":
            return [_atom(node["label"]), _atom(node["attribute"]), _atom(node["value"])]
        case "relation":
            args = [_atom(node["predicate"]), _serialize_program(node["subject"]), _serialize_program(node["object"])]
            if node.get("answer") == "direction":
                args.append("answer=direction")
            return args
        case "count" | "exists":
            return [_serialize_program(node["source"])]
        case "depth_order":
            return [_serialize_program(source) for source in node["sources"]]
        case "closer" | "compare_area":
            return [_serialize_program(node["subject"]), _serialize_program(node["object"])]
        case "and" | "or":
            return [_serialize_program(operand) for operand in node["operands"]]
        case "not":
            return [_serialize_program(node["operand"])]
    raise InvalidProgramError(f"unknown program op {node['op']!r}")


def _serialize_program(program: Program) -> str:
    return "(" + " ".join([program["op"], *_serialize_args(program)]) + ")"


def _atom(value: str) -> str:
    if _ATOM_RE.fullmatch(value):
        return value
    return json.dumps(value, ensure_ascii=False)


def _sanitize(value: str | int | float) -> str:
    """Keep the evidence string parseable: fields are separated by '; ' and '='."""
    return str(value).replace(";", ",").replace("=", ":")


@dataclass(frozen=True)
class _Token:
    kind: Literal["open", "close", "atom"]
    text: str


def _tokenize(text: str) -> list[_Token]:
    tokens: list[_Token] = []
    index = 0
    length = len(text)
    while index < length:
        character = text[index]
        if character.isspace():
            index += 1
            continue
        if character == "(":
            tokens.append(_Token(kind="open", text="("))
            index += 1
            continue
        if character == ")":
            tokens.append(_Token(kind="close", text=")"))
            index += 1
            continue
        if character == '"':
            end = index + 1
            escaped = False
            while end < length:
                current = text[end]
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    break
                end += 1
            if end >= length:
                raise ProgramParseError("unterminated string literal in program")
            try:
                value = json.loads(text[index : end + 1])
            except json.JSONDecodeError as exc:
                raise ProgramParseError(f"bad string literal in program: {exc}") from exc
            tokens.append(_Token(kind="atom", text=value))
            index = end + 1
            continue
        start = index
        while index < length and not text[index].isspace() and text[index] not in "()":
            index += 1
        if start == index:
            raise ProgramParseError(f"unexpected character {text[index]!r} in program")
        tokens.append(_Token(kind="atom", text=text[start:index]))
    return tokens


class _Parser:
    """Recursive-descent parser over the token list."""

    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._position = 0

    def parse_node(self) -> Program:
        self._expect("open")
        op = self._take_atom()
        if op not in PROGRAM_OPS:
            raise ProgramParseError(f"unknown program op {op!r}")
        node = self._parse_body(op)
        self._expect("close")
        return node

    def expect_end(self) -> None:
        if self._position != len(self._tokens):
            raise ProgramParseError("trailing tokens after program")

    def _parse_body(self, op: str) -> Program:
        match op:
            case "ref":
                node: Program = {"op": op, "object_id": self._take_atom()}
            case "select_label":
                node = {"op": op, "label": self._take_atom()}
            case "select_attr":
                node = {
                    "op": op,
                    "label": self._take_atom(),
                    "attribute": self._take_atom(),
                    "value": self._take_atom(),
                }
            case "relation":
                predicate = self._take_atom()
                node = {"op": op, "predicate": predicate, "subject": self.parse_node(), "object": self.parse_node()}
                self._parse_relation_extras(node)
            case "count" | "exists":
                node = {"op": op, "source": self.parse_node()}
            case "depth_order":
                node = {"op": op, "sources": self._parse_nodes(2)}
            case "closer" | "compare_area":
                node = {"op": op, "subject": self.parse_node(), "object": self.parse_node()}
            case "and" | "or":
                node = {"op": op, "operands": self._parse_nodes(2)}
            case "not":
                node = {"op": op, "operand": self.parse_node()}
            case _:
                raise ProgramParseError(f"unknown program op {op!r}")
        return node

    def _parse_relation_extras(self, node: Program) -> None:
        while self._peek_kind() == "atom":
            token = self._take_atom()
            key, separator, value = token.partition("=")
            if not separator or key != "answer" or value != "direction":
                raise ProgramParseError(f"unexpected argument {token!r} after relation operands")
            node["answer"] = "direction"

    def _parse_nodes(self, minimum: int) -> list[Program]:
        nodes: list[Program] = []
        while self._peek_kind() == "open":
            nodes.append(self.parse_node())
        if len(nodes) < minimum:
            raise ProgramParseError(f"expected at least {minimum} child programs, got {len(nodes)}")
        return nodes

    def _peek_kind(self) -> str:
        if self._position >= len(self._tokens):
            raise ProgramParseError("unexpected end of program")
        return self._tokens[self._position].kind

    def _take_atom(self) -> str:
        if self._position >= len(self._tokens):
            raise ProgramParseError("unexpected end of program")
        token = self._tokens[self._position]
        if token.kind != "atom":
            raise ProgramParseError(f"expected a token, got {token.text!r}")
        self._position += 1
        return token.text

    def _expect(self, kind: str) -> None:
        if self._position >= len(self._tokens):
            raise ProgramParseError("unexpected end of program")
        token = self._tokens[self._position]
        if token.kind != kind:
            raise ProgramParseError(f"expected {kind!r}, got {token.text!r}")
        self._position += 1


@dataclass
class _Executor:
    """One execution: the scene, its thresholds, the trace under construction."""

    scene: SceneGraph
    thresholds: RelationThresholds
    steps: list[ExecutionStep] = field(default_factory=list)
    bindings: dict[str, ObjectBinding] = field(default_factory=dict)

    def evaluate(self, node: Program) -> bool | int | str | list[str] | None:
        match node["op"]:
            case "ref" | "select_label" | "select_attr":
                return self._evaluate_selector(node)
            case "relation":
                return self._evaluate_relation(node)
            case "count" | "exists":
                return self._evaluate_aggregate(node)
            case "depth_order":
                return self._evaluate_depth_order(node)
            case "closer":
                return self._evaluate_closer(node)
            case "compare_area":
                return self._evaluate_compare_area(node)
            case "and" | "or":
                return self._evaluate_logical(node)
            case "not":
                return self._evaluate_not(node)
        raise InvalidProgramError(f"unknown program op {node['op']!r}")

    def _evaluate_selector(self, node: Program) -> list[str]:
        op = node["op"]
        if op == "ref":
            scene_object = self._object(node["object_id"])
            objects = [scene_object]
            evidence = {
                "object_id": scene_object.object_id,
                "label": scene_object.label,
                "label_th": scene_object.label_th,
            }
        elif op == "select_label":
            objects = self.scene.objects_by_label(node["label"])
            evidence = {"label": node["label"], "matched": len(objects)}
        else:
            matched = [
                scene_object
                for scene_object in self.scene.objects_by_label(node["label"])
                if any(
                    attribute.name == node["attribute"] and attribute.value == node["value"]
                    for attribute in scene_object.attributes
                )
            ]
            objects = matched
            evidence = {
                "attribute": node["attribute"],
                "label": node["label"],
                "matched": len(objects),
                "value": node["value"],
            }
        identifiers = [scene_object.object_id for scene_object in objects]
        for scene_object in objects:
            self._bind(scene_object)
        self.steps.append(
            ExecutionStep(
                op=op,
                object_ids=tuple(identifiers),
                outcome=f"matched_{len(identifiers)}",
                evidence=generate_evidence(evidence),
            )
        )
        return identifiers

    def _evaluate_relation(self, node: Program) -> bool | None:
        subject_id = self._singleton(self.evaluate(node["subject"]), "relation subject")
        object_id = self._singleton(self.evaluate(node["object"]), "relation object")
        predicate = RelationType(node["predicate"])
        subject = self._object(subject_id)
        other = self._object(object_id)
        outcome = evaluate_relation(predicate, subject, other, self.thresholds)
        value: bool | None = None if outcome is None else outcome.holds
        self.steps.append(
            ExecutionStep(
                op="relation",
                object_ids=(subject_id, object_id),
                outcome=_outcome(value),
                evidence=self._relation_evidence(predicate, outcome, subject_id, object_id),
            )
        )
        return value

    def _relation_evidence(
        self,
        predicate: RelationType,
        outcome: RelationEvidence | None,
        subject_id: str,
        object_id: str,
    ) -> str:
        evidence: dict[str, str | int | float] = {
            "subject_id": subject_id,
            "object_id": object_id,
            "predicate": predicate.value,
            "frame": RELATION_FRAMES[predicate],
        }
        if outcome is None:
            evidence["holds"] = "unknown"
            evidence["confidence"] = 0.0
            evidence["reason"] = "evidence absent"
        else:
            evidence["holds"] = "true" if outcome.holds else "false"
            evidence["confidence"] = round(outcome.confidence, 6)
            evidence["reason"] = outcome.reason
        return generate_evidence(evidence)

    def _evaluate_aggregate(self, node: Program) -> int | bool:
        identifiers = self.evaluate(node["source"])
        if not isinstance(identifiers, list):
            raise InvalidProgramError(f"{node['op']} needs a selector source")
        if node["op"] == "count":
            value: int | bool = len(identifiers)
        else:
            value = bool(identifiers)
        self.steps.append(
            ExecutionStep(
                op=node["op"],
                object_ids=tuple(identifiers),
                outcome=_outcome(value),
                evidence=generate_evidence({"matched": len(identifiers)}),
            )
        )
        return value

    def _evaluate_depth_order(self, node: Program) -> list[str]:
        identifiers: list[str] = []
        depths: dict[str, float] = {}
        for source in node["sources"]:
            object_id = self._singleton(self.evaluate(source), "depth_order source")
            if object_id in depths:
                raise InvalidProgramError(f"depth_order names object {object_id!r} twice")
            scene_object = self._object(object_id)
            if scene_object.depth is None:
                raise MissingEvidenceError(f"depth_order needs relative depth for {object_id!r}")
            depths[object_id] = scene_object.depth.relative_depth
            identifiers.append(object_id)
        self._require_separated_depths(depths)
        ordered = sorted(identifiers, key=lambda object_id: (depths[object_id], object_id))
        self.steps.append(
            ExecutionStep(
                op="depth_order",
                object_ids=tuple(ordered),
                outcome=_outcome(ordered),
                evidence=generate_evidence(
                    {
                        "depths": ",".join(f"{depth:.6f}" for depth in (depths[object_id] for object_id in ordered)),
                        "object_ids": ",".join(ordered),
                    }
                ),
            )
        )
        return ordered

    def _evaluate_closer(self, node: Program) -> str:
        subject_id = self._singleton(self.evaluate(node["subject"]), "closer subject")
        object_id = self._singleton(self.evaluate(node["object"]), "closer object")
        depths = self._depths_for((subject_id, object_id))
        self._require_separated_depths(depths)
        nearer_id = min(depths, key=lambda object_id: depths[object_id])
        label = self._object(nearer_id).label
        self.steps.append(
            ExecutionStep(
                op="closer",
                object_ids=(subject_id, object_id),
                outcome=nearer_id,
                evidence=generate_evidence(
                    {
                        "nearer_id": nearer_id,
                        "depths": ",".join(f"{depths[object_id]:.6f}" for object_id in (subject_id, object_id)),
                    }
                ),
            )
        )
        return label

    def _evaluate_compare_area(self, node: Program) -> str:
        subject_id = self._singleton(self.evaluate(node["subject"]), "compare_area subject")
        object_id = self._singleton(self.evaluate(node["object"]), "compare_area object")
        subject = self._object(subject_id)
        other = self._object(object_id)
        larger, smaller = (subject, other) if subject.area >= other.area else (other, subject)
        ratio = larger.area / smaller.area if smaller.area > 0.0 else 0.0
        if ratio < self.thresholds.size_min_area_ratio:
            raise AmbiguousSizeComparisonError(
                f"apparent area ratio {ratio:.3f} is below {self.thresholds.size_min_area_ratio:.3f}"
            )
        self.steps.append(
            ExecutionStep(
                op="compare_area",
                object_ids=(subject_id, object_id),
                outcome=larger.object_id,
                evidence=generate_evidence(
                    {
                        "area_ratio": round(ratio, 6),
                        "larger_id": larger.object_id,
                        "object_id": object_id,
                        "subject_id": subject_id,
                    }
                ),
            )
        )
        return larger.label

    def _evaluate_logical(self, node: Program) -> bool | None:
        values = [self.evaluate(operand) for operand in node["operands"]]
        operands = [value for value in values if isinstance(value, bool) or value is None]
        if len(operands) != len(values):
            raise InvalidProgramError(f"{node['op']} needs boolean operands")
        if node["op"] == "and":
            value: bool | None = False if False in operands else (None if None in operands else True)
        else:
            value = True if True in operands else (None if None in operands else False)
        self.steps.append(
            ExecutionStep(
                op=node["op"],
                object_ids=tuple(sorted({identifier for step in self.steps for identifier in step.object_ids})),
                outcome=_outcome(value),
                evidence=generate_evidence({"operands": ",".join(_outcome(operand) for operand in operands)}),
            )
        )
        return value

    def _evaluate_not(self, node: Program) -> bool | None:
        value = self.evaluate(node["operand"])
        if not isinstance(value, bool) and value is not None:
            raise InvalidProgramError("not needs a boolean operand")
        result = None if value is None else not value
        self.steps.append(
            ExecutionStep(
                op="not",
                object_ids=tuple(sorted({identifier for step in self.steps for identifier in step.object_ids})),
                outcome=_outcome(result),
                evidence=generate_evidence({"operand": _outcome(value)}),
            )
        )
        return result

    def _require_separated_depths(self, depths: dict[str, float]) -> None:
        identifiers = sorted(depths)
        for index, first in enumerate(identifiers):
            for second in identifiers[index + 1 :]:
                if abs(depths[first] - depths[second]) < self.thresholds.depth_min_gap:
                    raise AmbiguousDepthOrderError(
                        f"depths of {first!r} and {second!r} differ by less than {self.thresholds.depth_min_gap:.3f}"
                    )

    def _depths_for(self, identifiers: tuple[str, ...]) -> dict[str, float]:
        depths: dict[str, float] = {}
        for object_id in identifiers:
            scene_object = self._object(object_id)
            if scene_object.depth is None:
                raise MissingEvidenceError(f"relative depth is absent for {object_id!r}")
            depths[object_id] = scene_object.depth.relative_depth
        return depths

    def _singleton(self, identifiers: list[str], role: str) -> str:
        if not identifiers:
            raise EmptySelectionError(f"{role} matched no object")
        if len(identifiers) > 1:
            raise AmbiguousSelectionError(f"{role} matched {len(identifiers)} objects: {identifiers}")
        return identifiers[0]

    def _object(self, object_id: str) -> SceneObject:
        try:
            return self.scene.object_by_id(object_id)
        except KeyError as exc:
            raise UnknownObjectError(f"scene {self.scene.image_id} has no object {object_id!r}") from exc

    def _bind(self, scene_object: SceneObject) -> None:
        if scene_object.object_id in self.bindings:
            return
        depth = scene_object.depth.relative_depth if scene_object.depth is not None else None
        self.bindings[scene_object.object_id] = ObjectBinding(
            object_id=scene_object.object_id,
            label=scene_object.label,
            label_th=scene_object.label_th,
            confidence=scene_object.confidence,
            area=scene_object.area,
            depth=depth,
        )


def _outcome(value: bool | int | str | list[str] | None) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return ",".join(value)
    return str(value)
