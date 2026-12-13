"""Combined real + rendered reward: one completion scorer, correctness dispatched by source.

A real-image record keeps the deterministic composite reward bit-identically. A rendered
record rebuilds the unified-contract gold from the native `QARecord` and is judged by
`rendered_verdict`, so one completions file can feed mixed offline-GRPO groups. Extraction,
component bookkeeping and weight normalization stay shared; only correctness dispatches.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from ..schemas import AnswerType, Direction, Domain, QARecord, ReferenceFrame, TaskType
from .components import (
    ProcessRewardHook,
    RewardConfig,
    gated_language_bonus,
    score_answer_compliance,
    score_correctness,
    score_final_answer_language,
    score_process_reward,
    score_reasoning_language,
)
from .composite import RewardBreakdown, score_completion
from .extraction import ExtractionResult, extract_final_answer
from .rendered import rendered_verdict

_EMPTY_COMPLETION_ISSUE = "empty_completion"

#: Native reference frame -> the unified-contract frame name the rendered comparator reads.
_FRAME_NAMES: dict[ReferenceFrame, str] = {
    ReferenceFrame.IMAGE: "image_plane",
    ReferenceFrame.SCENE: "scene_depth",
    ReferenceFrame.OBJECT: "object",
}

#: The axis a rendered relation question type compares, when the template id names it.
_TEMPLATE_AXIS: dict[str, str] = {"pair_lr": "x", "pair_fb": "depth"}

#: The rendered partition pairs an ordered answer's frame with exactly one compared axis.
_FRAME_AXIS: dict[str, str] = {"image_plane": "x", "scene_depth": "depth"}

#: The only rendered ordering labels a program may name; anything else is not read as a direction.
_ORDER_LABELS = frozenset({"left_to_right", "right_to_left", "near_to_far", "far_to_near"})

#: Answer shapes the rendered comparator supports; every other type is unrepresentable.
_RENDERED_ANSWER_TYPES = frozenset({AnswerType.DIRECTION, AnswerType.ORDERED, AnswerType.SET})

#: A rendered ordering program text ends in the relation it followed ("... -> near_to_far").
_PROGRAM_ORDER_RE = re.compile(r"->\s*(?P<label>[a-z][a-z_]*)\s*$")


def is_rendered(qa: QARecord) -> bool:
    """Return whether the QA record belongs to the rendered-image partition."""
    return Domain(qa.domain) is Domain.RENDERED


def rendered_gold(qa: QARecord) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Rebuild the unified-contract gold and entities of one rendered QA record.

    The native record carries no unified gold, so the frame comes from `reference_frame`, item
    labels from `symbolic_surfaces`, the axis and ordering label from `template_id`/`program`, and
    the subject/reference pair from the first two `required_objects`. A rendered symbolic answer
    the contract cannot express raises `ValueError` instead of being guessed.
    """
    if not is_rendered(qa):
        raise ValueError(f"QA record {qa.qa_id} is not a rendered record")
    answer_type = _coerce_answer_type(qa.answer_symbolic.type)
    if answer_type not in _RENDERED_ANSWER_TYPES:
        raise ValueError(
            f"QA record {qa.qa_id}: rendered golds support direction/ordered/set, got {answer_type.value!r}"
        )
    frame = _coerce_frame(qa.reference_frame)
    if answer_type is AnswerType.DIRECTION:
        return _direction_gold(qa, frame)
    if answer_type is AnswerType.ORDERED:
        return _ordered_gold(qa, frame)
    return _set_gold(qa)


def score_combined_correctness(qa: QARecord, extraction: ExtractionResult) -> float:
    """Return 1.0 when the compliant final answer matches the gold; real rows use the symbolic rule.

    A rendered row is correct only through `rendered_verdict` on the extracted block, so an answer
    that only appears in the reasoning text never scores.
    """
    if not is_rendered(qa):
        return score_correctness(qa, extraction)
    if not extraction.compliant or extraction.text is None:
        return 0.0
    gold, entities = rendered_gold(qa)
    verdict = rendered_verdict(
        extraction.text,
        answer_type=_coerce_answer_type(qa.answer_symbolic.type).value,
        gold=gold,
        entities=entities,
        task_type=_task_type_value(qa.task_type),
    )
    return 1.0 if verdict.correct else 0.0


def score_combined_completion(
    completion: str,
    qa: QARecord,
    config: RewardConfig,
    *,
    alias_lookup: Mapping[str, Sequence[str]] | None = None,
    process_reward: ProcessRewardHook | None = None,
) -> RewardBreakdown:
    """Score one completion against one QA record; only correctness dispatches on the source.

    The real-image path delegates to `composite.score_completion`, so it stays bit-identical. The
    rendered path re-runs the same extraction and component bookkeeping with
    `score_combined_correctness` in place of `components.score_correctness`.
    """
    if not is_rendered(qa):
        return score_completion(completion, qa, config, alias_lookup=alias_lookup, process_reward=process_reward)
    if not isinstance(completion, str):
        raise TypeError(f"completion must be a string, got {type(completion).__name__}")
    # Kept expression-for-expression with composite.score_completion; only the correctness
    # component differs, so the weight math and component keys cannot drift between sources.
    weights = config.normalized_weights()
    active_weights = {name: weight for name, weight in weights.items() if weight > 0.0}
    if not completion.strip():
        return RewardBreakdown(
            total=0.0,
            components={name: 0.0 for name in active_weights},
            weights=active_weights,
            correct=False,
            compliant=False,
            language_score=0.0,
            extracted=None,
            issues=[_EMPTY_COMPLETION_ISSUE],
        )
    extraction = extract_final_answer(completion, config.extraction)
    correct_score = score_combined_correctness(qa, extraction)
    compliance_score = score_answer_compliance(extraction)
    final_answer_language_score = score_final_answer_language(extraction)
    language_score = score_reasoning_language(qa, completion, extraction, config)
    process_score = score_process_reward(qa, completion, config, process_reward)
    correct = correct_score >= 1.0
    # Correctness-gated auxiliary terms: an incorrect answer must score exactly zero, because a
    # rank-based group advantage would otherwise put positive gradient on a wrong but tidy answer.
    auxiliary_gate = 0.0 if config.gate_auxiliary_on_correct and not correct else 1.0
    language_component = language_score * auxiliary_gate
    compliance_component = compliance_score * auxiliary_gate
    final_answer_component = final_answer_language_score * auxiliary_gate
    weighted_total = (
        correct_score * config.correctness_weight
        + language_component * config.language_weight
        + compliance_component * config.compliance_weight
        + final_answer_component * config.final_answer_language_weight
        + gated_language_bonus(correct, language_score, config)
        + process_score * config.process_reward_weight
    )
    components = {
        "correctness": correct_score,
        "reasoning_language": language_component,
        "answer_compliance": compliance_component,
        "final_answer_language": final_answer_component,
        "gated_language": language_score if correct else 0.0,
        "process_reward": process_score,
    }
    total = min(1.0, max(0.0, weighted_total / config.weight_total()))
    return RewardBreakdown(
        total=total,
        components={name: components[name] for name in active_weights},
        weights=active_weights,
        correct=correct,
        compliant=compliance_score >= 1.0,
        language_score=language_score,
        extracted=extraction.text,
        issues=list(extraction.issues),
    )


def _coerce_answer_type(value: object) -> AnswerType:
    if isinstance(value, AnswerType):
        return value
    try:
        return AnswerType(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"answer type {value!r} is not a known answer type") from exc


def _coerce_direction(value: object) -> Direction:
    try:
        return Direction(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"rendered gold direction {value!r} is not a direction") from exc


def _coerce_frame(value: object) -> str:
    try:
        frame = ReferenceFrame(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"rendered gold reference frame {value!r} is not a reference frame") from exc
    return _FRAME_NAMES[frame]


def _task_type_value(value: object) -> str:
    try:
        return TaskType(value).value  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"task type {value!r} is not a known task type") from exc


def _program_object(program: object) -> dict[str, Any] | None:
    """Return the reasoning program as a JSON object when it is the serialized rendered program."""
    if not isinstance(program, str) or not program.lstrip().startswith("{"):
        return None
    try:
        data = json.loads(program)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _program_axis(program: object) -> str | None:
    """Recover the compared axis ("x" or "depth") the rendered program text or object names."""
    data = _program_object(program)
    if data is not None:
        axis = data.get("axis")
        return axis if axis in {"x", "depth"} else None
    if not isinstance(program, str):
        return None
    text = program.casefold()
    if "image x" in text:
        return "x"
    if "depth" in text:
        return "depth"
    return None


def _direction_axis(qa: QARecord) -> str | None:
    """The compared axis of a rendered direction question, from its template id or program."""
    if isinstance(qa.template_id, str):
        axis = _TEMPLATE_AXIS.get(qa.template_id.strip())
        if axis is not None:
            return axis
    return _program_axis(qa.program)


def _program_order_label(program: object) -> str | None:
    """Recover the rendered ordering relation the program names, or None when it names none."""
    data = _program_object(program)
    if data is not None:
        relation = data.get("relation")
        return relation if relation in _ORDER_LABELS else None
    if not isinstance(program, str):
        return None
    match = _PROGRAM_ORDER_RE.search(program)
    if match is None:
        return None
    label = match.group("label")
    return label if label in _ORDER_LABELS else None


def _item_entity(qa: QARecord, symbolic: object) -> dict[str, str]:
    """One symbolic answer item as a unified entity, with its first surface form as the Thai label."""
    if not isinstance(symbolic, str) or not symbolic:
        raise ValueError(f"QA record {qa.qa_id}: a rendered item must be a non-empty symbolic string")
    surfaces = qa.symbolic_surfaces.get(symbolic)
    if not surfaces:
        raise ValueError(f"QA record {qa.qa_id}: symbolic item {symbolic!r} has no surface in symbolic_surfaces")
    label = next((surface.strip() for surface in surfaces if isinstance(surface, str) and surface.strip()), None)
    if label is None:
        raise ValueError(f"QA record {qa.qa_id}: symbolic item {symbolic!r} has no non-empty label")
    return {"symbolic": symbolic, "label_th": label}


def _role_entity(qa: QARecord, text: object) -> dict[str, str]:
    """One required-object entry as a unified entity, keeping a symbolic id the surfaces name."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"QA record {qa.qa_id}: a required object must be a non-empty label")
    label = text.strip()
    if label in qa.symbolic_surfaces:
        return _item_entity(qa, label)
    for symbolic, surfaces in qa.symbolic_surfaces.items():
        if any(isinstance(surface, str) and surface.strip() == label for surface in surfaces):
            return {"symbolic": symbolic, "label_th": label}
    return {"symbolic": label, "label_th": label}


def _required_entities(qa: QARecord) -> dict[str, dict[str, str]] | None:
    """The first two required objects as the subject/reference pair, when the record names both."""
    labels = list(qa.required_objects)
    if len(labels) < 2:
        return None
    return {"subject": _role_entity(qa, labels[0]), "reference": _role_entity(qa, labels[1])}


def _direction_gold(qa: QARecord, frame: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    direction = _coerce_direction(qa.answer_symbolic.value)
    gold: dict[str, Any] = {"kind": "direction", "value": direction.value, "frame": frame}
    axis = _direction_axis(qa)
    if axis is not None:
        gold["axis"] = axis
    entities = _required_entities(qa)
    if entities is not None:
        gold.update(entities)
    return gold, entities


def _ordered_gold(qa: QARecord, frame: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    values = qa.answer_symbolic.value
    if not isinstance(values, list) or len(values) < 2:
        raise ValueError(f"QA record {qa.qa_id}: a rendered ordered answer needs at least two items")
    items = [_item_entity(qa, symbolic) for symbolic in values]
    axis = _program_axis(qa.program) or _FRAME_AXIS.get(frame)
    if axis is None:
        raise ValueError(f"QA record {qa.qa_id}: a rendered ordered answer under frame {frame!r} names no axis")
    gold = {
        "kind": "ordered",
        "frame": frame,
        "axis": axis,
        "direction": _program_order_label(qa.program),
        "items": items,
    }
    return gold, {"items": items}


def _set_gold(qa: QARecord) -> tuple[dict[str, Any], dict[str, Any] | None]:
    values = qa.answer_symbolic.value
    if not isinstance(values, list) or len(values) < 2:
        raise ValueError(f"QA record {qa.qa_id}: a rendered set answer needs at least two items")
    items = [_item_entity(qa, symbolic) for symbolic in values]
    return {"kind": "set", "frame": "mixed", "items": items}, _required_entities(qa)
