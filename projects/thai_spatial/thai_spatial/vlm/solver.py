"""Blind VLM solving: answer one question from the image alone and compare it with the generator.

The solve prompt carries only the question text, its task type and the expected answer
shape, never the generator's answer, reasoning or evidence. Comparison is pure symbolic
equality with a normalized Thai-surface fallback, and the solver's own doubt is reported
in the reason without ever changing the verdict.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..rewards.normalization import answers_equal, parse_answer
from ..schemas import AnswerType, Direction, SymbolicAnswer
from .contracts import (
    SUPPORTED_ANSWER_TYPES,
    Agreement,
    SolverAnswer,
    StructuredVisionClient,
    VisionRequest,
    VisionResponse,
    VlmOutputError,
    VlmQuestion,
    loads_provider_json,
    solver_from_payload,
)

#: Solver confidence below which the comparison reason calls the answer doubtful.
LOW_CONFIDENCE_THRESHOLD = 0.5

_SOLVE_SYSTEM_PROMPT = """You are a blind solver for Thai spatial-reasoning questions. You see one photograph
and one question written about it; you never see the question author's answer.

Visual rules:
- Answer from the visible pixels only. Do not assume objects, text, occluded content or
  exact metric distances the photograph does not show.
- Resolve every object the question names to the single visible object it describes. If
  two objects could match, keep the closest reading and record the doubt in
  `ambiguity_flags`.
- Apply the reference frame the question states; if it states none, use the viewer's own
  left, right, front and back.

Answer rules:
- `answer_th` is a short, natural Thai sentence that states the answer.
- `answer_symbolic` is the same answer in the ontology shape described below.
- `confidence` is a number between 0 and 1: the chance that `answer_symbolic` is correct.
- `reasoning_th` is one or two Thai sentences that cite what in the image supports the
  answer.
- `ambiguity_flags` holds short snake_case flags for every reading the image does not
  settle; use [] when the answer is unique.

Answer ontology:
- boolean: value is true or false.
- count: value is a non-negative integer.
- label: value is the object's label and label_th is the Thai surface the question uses.
- direction: value is one of __DIRECTIONS__.
- ordered: value is the list of Thai object surfaces in the asked order.

Return ONLY one JSON object with this exact shape, no prose, no markdown and no code
fence:
{
  "answer_th": "short natural Thai answer",
  "answer_symbolic": {"type": "boolean|count|label|direction|ordered", "value": "..."},
  "confidence": 0.0,
  "reasoning_th": "one or two Thai sentences",
  "ambiguity_flags": []
}"""


@dataclass(frozen=True, kw_only=True)
class SolverOutcome:
    """A parsed blind answer plus the provider response it came from."""

    answer: SolverAnswer
    response: VisionResponse


def build_solve_prompt(question_th: str, task_type: str, answer_schema_hint: str) -> tuple[str, str]:
    """Return the (system, user) prompts for one blind solve.

    The caller supplies image-dependent facts only: the question text, its task type and
    the expected symbolic shape. The generator's answer, reasoning and evidence must
    never reach this function.
    """
    if not question_th.strip():
        raise ValueError("question_th must not be empty")
    directions = ", ".join(member.value for member in Direction)
    system_prompt = _SOLVE_SYSTEM_PROMPT.replace("__DIRECTIONS__", directions)
    from .reference_grounding import SOLVER_REFERENCE_FRAGMENT

    user_prompt = (
        f"Task type: {task_type}.\n"
        f"Question (Thai): {question_th}\n"
        f"The symbolic answer must match this shape exactly: {answer_schema_hint}\n"
        "Answer the question from the attached image and return the JSON object.\n\n" + SOLVER_REFERENCE_FRAGMENT
    )
    return system_prompt, user_prompt


def _known_answer_type(answer_type: object) -> AnswerType | None:
    try:
        return AnswerType(str(answer_type))
    except ValueError:
        return None


def _solver_answer_type(answer_type: object) -> AnswerType:
    resolved = _known_answer_type(answer_type)
    supported = ", ".join(sorted(SUPPORTED_ANSWER_TYPES))
    if resolved is None or resolved.value not in SUPPORTED_ANSWER_TYPES:
        raise VlmOutputError(f"the blind solver supports answer types {supported}, not {answer_type!r}")
    return resolved


def _answer_schema_hint(answer_type: AnswerType) -> str:
    match answer_type:
        case AnswerType.BOOLEAN:
            return '{"type": "boolean", "value": true or false}'
        case AnswerType.COUNT:
            return '{"type": "count", "value": <non-negative integer>}'
        case AnswerType.DIRECTION:
            directions = ", ".join(member.value for member in Direction)
            return f'{{"type": "direction", "value": "<one of: {directions}>"}}'
        case AnswerType.LABEL:
            return '{"type": "label", "value": "<object label>", "label_th": "<Thai surface>"}'
        case AnswerType.ORDERED:
            return '{"type": "ordered", "value": ["<Thai surface of item 1>", "<Thai surface of item 2>"]}'
        case _:
            raise AssertionError(f"no solver answer hint for answer type {answer_type}")


def _response_payload(response: VisionResponse) -> dict[str, Any]:
    if response.payload is not None:
        return response.payload
    return loads_provider_json(response.text)


def blind_solve(
    client: StructuredVisionClient,
    *,
    image_path: str,
    question: VlmQuestion,
    model: str,
    max_tokens: int = 600,
    temperature: float = 0.0,
) -> SolverOutcome:
    """Solve one question from the image alone and return its parsed answer and provider response.

    `question` contributes only its text, task type and answer type to the prompt. A
    single provider attempt is made; a contract violation raises `VlmOutputError`, and a
    transport failure raises `VisionProviderError`.
    """
    answer_type = _solver_answer_type(question.answer_symbolic.type)
    system_prompt, user_prompt = build_solve_prompt(
        question.question_th,
        question.task_type.value,
        _answer_schema_hint(answer_type),
    )
    request = VisionRequest(
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        image_path=image_path,
        temperature=temperature,
        max_tokens=max_tokens,
        metadata={"stage": "solver", "task_type": question.task_type.value},
    )
    response = client.complete(request)
    return SolverOutcome(answer=solver_from_payload(_response_payload(response)), response=response)


def is_ambiguous(solver: SolverAnswer) -> bool:
    """Whether the solver's own output carries doubt: low confidence or any ambiguity flag."""
    return solver.confidence < LOW_CONFIDENCE_THRESHOLD or bool(solver.ambiguity_flags)


def _direction_value(value: object) -> Direction | None:
    try:
        return Direction(str(value).strip().casefold())
    except ValueError:
        return None


def _symbolically_equal(
    expected: SymbolicAnswer,
    solver: SymbolicAnswer,
    symbolic_surfaces: Mapping[str, list[str]] | None,
) -> bool:
    """Compare two symbolic answers by the expected answer's rule, ignoring surface case and spacing."""
    expected_type = _known_answer_type(expected.type)
    solver_type = _known_answer_type(solver.type)
    if expected_type is None or solver_type is None or expected_type is not solver_type:
        return False
    if expected_type is AnswerType.DIRECTION:
        expected_direction = _direction_value(expected.value)
        return expected_direction is not None and expected_direction is _direction_value(solver.value)
    return answers_equal(solver, expected, symbolic_surfaces=symbolic_surfaces)


def _describe_answer(answer: SymbolicAnswer) -> str:
    answer_type = _known_answer_type(answer.type)
    rendered: object = answer.value
    if answer_type is AnswerType.DIRECTION:
        rendered = _direction_value(rendered) or rendered
    name = answer_type.value if answer_type is not None else str(answer.type)
    return f"{name}={rendered}"


def _confidence_note(solver: SolverAnswer) -> str:
    """Name the solver's own doubt after the comparison outcome, never to change the outcome."""
    notes: list[str] = []
    if solver.confidence < LOW_CONFIDENCE_THRESHOLD:
        notes.append(f"confidence {solver.confidence:.2f} is below {LOW_CONFIDENCE_THRESHOLD}")
    if solver.ambiguity_flags:
        notes.append("ambiguity flags: " + "; ".join(solver.ambiguity_flags))
    return "" if not notes else "; " + "; ".join(notes)


def compare_answers(
    expected: VlmQuestion,
    solver: SolverAnswer,
    *,
    symbolic_surfaces: Mapping[str, list[str]] | None = None,
) -> tuple[Agreement, str]:
    """Agree, disagree or verify the generator's answer against the blind solver's.

    Symbolic equality decides first. When the stages chose different symbolic types, the
    solver's Thai surface is parsed with the expected answer type and compared again, so a
    correct answer written as another type still agrees. Solver confidence and ambiguity
    flags never change the verdict; they only appear in the reason.
    """
    expected_answer = expected.answer_symbolic
    solver_answer = solver.answer_symbolic
    expected_type = _known_answer_type(expected_answer.type)
    note = _confidence_note(solver)
    if expected_type is None:
        return Agreement.UNVERIFIED, (
            f"expected answer type {expected_answer.type!r} is not in the answer ontology{note}"
        )
    if _symbolically_equal(expected_answer, solver_answer, symbolic_surfaces):
        return Agreement.AGREE, f"symbolic answers agree ({_describe_answer(expected_answer)}){note}"
    solver_type = _known_answer_type(solver_answer.type)
    if solver_type is not None and solver_type is expected_type:
        return Agreement.DISAGREE, (
            "symbolic answers disagree: "
            f"expected {_describe_answer(expected_answer)}, solver answered {_describe_answer(solver_answer)}{note}"
        )
    parsed = parse_answer(solver.answer_th, expected_type, symbolic_surfaces=symbolic_surfaces)
    if parsed is not None and answers_equal(parsed, expected_answer, symbolic_surfaces=symbolic_surfaces):
        return Agreement.AGREE, (
            f"symbolic types differ ({expected_type.value} vs {_describe_answer(solver_answer)}) "
            f"but the solver answer {solver.answer_th!r} normalizes to the expected answer{note}"
        )
    if solver_type is None:
        return Agreement.UNVERIFIED, (
            f"solver answer type {solver_answer.type!r} is not in the answer ontology and "
            f"its Thai answer does not normalize to the expected {expected_type.value} answer{note}"
        )
    return Agreement.DISAGREE, (
        f"symbolic types differ and the solver answer {solver.answer_th!r} does not normalize to "
        f"the expected {_describe_answer(expected_answer)}{note}"
    )
