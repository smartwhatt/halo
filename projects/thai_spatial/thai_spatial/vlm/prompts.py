"""Prompt assembly for VLM-first generation, blind solving and criticism.

The constitution is a file asset (`prompts/vlm_question_constitution_v2.md`) so the
question-generation policy can be versioned and reviewed independently of code. The
JSON contract text is generated from the enums in `schemas.qa`, never hand-copied.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..schemas.qa import DifficultyBand, ReferenceFrame, TaskType
from .contracts import CONSTITUTION_VERSION, MAX_CANDIDATES_PER_IMAGE, VisionRequest

#: Project root (this file is thai_spatial/vlm/prompts.py).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONSTITUTION_PATH = _PROJECT_ROOT / "prompts" / "vlm_question_constitution_v2.md"
GENERATION_PROMPT_VERSION = f"vlm-generation/{CONSTITUTION_VERSION.split('/')[-1]}"
SOLVER_PROMPT_VERSION = "vlm-solver/1.0"
CRITIC_PROMPT_VERSION = "vlm-critic/1.0"

_ANSWER_ONTOLOGY = {
    "boolean": "value is true or false (e.g. a yes/no spatial relation question)",
    "count": "value is a non-negative integer",
    "label": "value is the canonical Thai label of the referenced object",
    "direction": "value is one of left|right|above|below|front|behind|near|far",
    "ordered": "value is a list of two or more item surface strings in the asked order",
}


def load_constitution(path: Path | str | None = None) -> str:
    """Read the generation constitution; an explicit path overrides the project default."""
    target = Path(path) if path is not None else DEFAULT_CONSTITUTION_PATH
    text = target.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"constitution file {target} is empty")
    return text


def output_contract_text(candidates_per_tier: int = 3) -> str:
    """The JSON contract the generator must satisfy, generated from the enums."""
    task_types = ", ".join(member.value for member in TaskType)
    difficulty = ", ".join(member.value for member in DifficultyBand)
    frames = ", ".join(member.value for member in ReferenceFrame)
    ontology = "\n".join(f"- {name}: {description}" for name, description in _ANSWER_ONTOLOGY.items())
    max_candidates = min(MAX_CANDIDATES_PER_IMAGE, candidates_per_tier * 3)
    return f"""Return ONLY one JSON object with this exact shape:

{{
  "image_suitability": "suitable | uncertain | unsuitable",
  "suitability_reason": "one or two sentences, required even when unsuitable",
  "cultural_relevance": "thai_cultural | thai_context | generic | not_thai",
  "cultural_evidence": ["what in the image supports that cultural reading"],
  "uncertainty_flags": ["short machine-readable flags, or []"],
  "questions": [
    {{
      "question_th": "natural Thai question",
      "answer_th": "concise natural Thai answer",
      "answer_symbolic": {{"type": "boolean|count|label|direction|ordered", "value": ...}},
      "task_type": "one of: {task_types}",
      "difficulty_band": "one of: {difficulty}",
      "reference_frame": "one of: {frames}",
      "grounded_labels": ["Thai label of each object the question depends on"],
      "visual_evidence": ["what is visible in the image that supports the question"],
      "spatial_operations": ["primitive name(s) used"],
      "operation_steps": [
        {{"step": 1, "primitive": "LOCATE|RELATE|COMPARE|FILTER|INTERSECT|EXCLUDE|COUNT|ORDER|TRANSFORM",
          "target": "the object(s)/region this step operates on",
          "depends_on": [], "detail": "what this step computes"}}
      ],
      "reasoning_th": "Thai reasoning steps that justify the answer",
      "uncertainty_flags": []
    }}
  ]
}}

Reasoning primitives (use these UPPERCASE names):
- LOCATE: find/identify the position of an object.
- RELATE: evaluate a spatial relation between two objects
  (left/right/front/behind/above/below/near/far/inside/contained).
- COMPARE: compare a spatial property of two objects (apparent size, image-plane position, relative depth, distance).
- FILTER: keep only objects satisfying a spatial constraint.
- INTERSECT: objects satisfying two or more conditions at once.
- EXCLUDE: remove objects that do not satisfy a constraint.
- COUNT: count the objects produced by earlier spatial steps.
- ORDER: order objects along a spatial dimension (left-to-right, near-to-far, bottom-to-top).
- TRANSFORM: reason from a stated alternative viewpoint/perspective.
Dependencies: `depends_on` names earlier step numbers. Every step after the first in a
medium or hard question must depend on at least one earlier step; an operation that
consumes an earlier operation's result counts as composition, while a repeated
standalone entity identification does not. Example for a medium candidate:
[{{"step":1,"primitive":"LOCATE","target":"ขวดน้ำปลา","depends_on":[]}},
 {{"step":2,"primitive":"RELATE","target":"ขวดน้ำปลากับชั้นวาง","depends_on":[1]}}].

Candidate quota: generate at most {candidates_per_tier} candidates for EACH difficulty band
(easy, medium, hard), at most {max_candidates} questions in total. Fewer is fine; return an
explicit image rejection when meaningful spatial questions cannot be constructed.

Difficulty contract (enforced by a separate deterministic checker):
- easy: exactly one elementary spatial operation (one step, no dependency).
- medium: at least two operations with at least one dependency/composition.
- hard: at least three operations with at least two dependent operations, or a supported
  perspective TRANSFORM, or at least two constraint primitives.
Entity identification alone is not reasoning; do not mark a recognition question medium/hard.

Answer ontology:
{ontology}

Rules for the JSON: at most {max_candidates} questions; no markdown, no prose
outside the object; every object label must be visible in the image (auxiliary
annotations are hints only, not facts).

Language rule (strict): question_th, answer_th, reasoning_th, suitability_reason,
cultural_evidence and grounded_labels MUST be Thai script only. Never insert English,
Vietnamese, Chinese or other-language words mid-sentence; write loanwords and brand
names in Thai. Upper-case acronyms (BTS, MRT, GPS) and digits are the only Latin
characters allowed. A separate validator rejects mixed-language output."""


def _skill_block(skill_specs: Sequence[Mapping[str, object]] | None) -> str:
    if not skill_specs:
        return ""
    lines = [
        "\nRequested spatial skills (generate at least one candidate for each, and set its requested_skill field):"
    ]
    for spec in skill_specs:
        lines.append(
            f"- {spec.get('skill_id')}: {spec.get('description', '')}; "
            f"required structure: {spec.get('required_structure', '')}; "
            f"valid answer types: {', '.join(spec.get('valid_answer_types', []))}; "
            f"rejection criteria: {spec.get('rejection_criteria', '')}"
        )
    return "\n".join(lines) + "\n"


def generation_response_schema() -> dict[str, object]:
    """JSON schema for the generator payload; used by structured-output providers."""
    primitive = ["LOCATE", "RELATE", "COMPARE", "FILTER", "INTERSECT", "EXCLUDE", "COUNT", "ORDER", "TRANSFORM"]
    task_types = [member.value for member in TaskType]
    difficulties = [member.value for member in DifficultyBand]
    frames = [member.value for member in ReferenceFrame]
    operation = {
        "type": "object",
        "properties": {
            "step": {"type": "integer"},
            "primitive": {"type": "string", "enum": primitive},
            "target": {"type": "string"},
            "depends_on": {"type": "array", "items": {"type": "integer"}},
            "detail": {"type": "string"},
        },
        "required": ["step", "primitive", "target", "depends_on"],
        "additionalProperties": False,
    }

    def symbolic_branch(kind: str, value_schema: dict[str, object]) -> dict[str, object]:
        properties: dict[str, object] = {"type": {"const": kind}, "value": value_schema}
        required = ["type", "value"]
        if kind == "label":
            properties["label_th"] = {"type": "string"}
            required.append("label_th")
        return {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        }

    symbolic = {
        "oneOf": [
            symbolic_branch("boolean", {"type": "boolean"}),
            symbolic_branch("count", {"type": "integer", "minimum": 0}),
            symbolic_branch("label", {"type": "string"}),
            symbolic_branch(
                "direction",
                {"type": "string", "enum": ["left", "right", "front", "behind", "above", "below"]},
            ),
            symbolic_branch("ordered", {"type": "array", "items": {"type": "string"}}),
        ]
    }
    question = {
        "type": "object",
        "properties": {
            "question_th": {"type": "string"},
            "answer_th": {"type": "string"},
            "answer_symbolic": symbolic,
            "task_type": {"type": "string", "enum": task_types},
            "difficulty_band": {"type": "string", "enum": difficulties},
            "reference_frame": {"type": "string", "enum": frames},
            "grounded_labels": {"type": "array", "items": {"type": "string"}},
            "visual_evidence": {"type": "array", "items": {"type": "string"}},
            "spatial_operations": {"type": "array", "items": {"type": "string"}},
            "operation_steps": {"type": "array", "items": operation},
            "reasoning_th": {"type": "string"},
            "uncertainty_flags": {"type": "array", "items": {"type": "string"}},
            "requested_skill": {"type": ["string", "null"]},
            "referenced_entities": {"type": "array", "items": {"type": "object"}},
        },
        "required": [
            "question_th",
            "answer_th",
            "answer_symbolic",
            "task_type",
            "difficulty_band",
            "reference_frame",
            "grounded_labels",
            "visual_evidence",
            "spatial_operations",
            "operation_steps",
            "reasoning_th",
            "uncertainty_flags",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "image_suitability": {"type": "string", "enum": ["suitable", "uncertain", "unsuitable"]},
            "suitability_reason": {"type": "string"},
            "cultural_relevance": {"type": "string", "enum": ["thai_cultural", "thai_context", "generic", "not_thai"]},
            "cultural_evidence": {"type": "array", "items": {"type": "string"}},
            "uncertainty_flags": {"type": "array", "items": {"type": "string"}},
            "questions": {"type": "array", "items": question},
        },
        "required": [
            "image_suitability",
            "suitability_reason",
            "cultural_relevance",
            "cultural_evidence",
            "uncertainty_flags",
            "questions",
        ],
        "additionalProperties": False,
    }


def generation_request(
    *,
    image_id: str,
    image_path: str,
    model: str,
    constitution: str,
    auxiliary_evidence: dict[str, object] | None = None,
    candidates_per_tier: int = 3,
    skill_specs: Sequence[Mapping[str, object]] | None = None,
    difficulty_targets: Sequence[str] | None = None,
    include_affordance: bool = False,
    include_reference_grounding: bool = False,
    temperature: float = 0.25,
    max_tokens: int = 6000,
) -> VisionRequest:
    """Build the generator request: image + constitution + taxonomy + delivery contract."""
    evidence_note = ""
    if auxiliary_evidence:
        evidence_note = (
            "\n\nAuxiliary annotation evidence (NOT authoritative; the image itself decides). "
            "Ignore any object that you cannot see:\n"
            + json.dumps(auxiliary_evidence, ensure_ascii=False, sort_keys=True)[:6000]
        )
    affordance_block = ""
    if include_affordance:
        from .affordance import affordance_prompt_section

        affordance_block = "\n" + affordance_prompt_section() + "\n"
    reference_block = ""
    if include_reference_grounding:
        from .reference_grounding import GENERATOR_REFERENCE_FRAGMENT

        reference_block = "\n" + GENERATOR_REFERENCE_FRAGMENT + "\n"
    user_prompt = (
        f"Image id: {image_id}.\n"
        "Inspect the attached photograph and generate candidate Thai spatial reasoning "
        "questions, up to the per-tier quota below, following the constitution.\n\n"
        + affordance_block
        + reference_block
        + output_contract_text(candidates_per_tier)
        + _skill_block(skill_specs)
        + (
            "\nFocus this retry on difficulty band(s): "
            + ", ".join(difficulty_targets)
            + "; return at most one candidate per requested band.\n"
            if difficulty_targets
            else ""
        )
        + evidence_note
    )
    system_prompt = (
        f"{constitution}\n\n"
        f"Constitution version: {CONSTITUTION_VERSION}.\n"
        "You are the question generator. A separate blind solver will answer each candidate "
        "from the image alone, a deterministic checker will verify the operation chain and "
        "difficulty, and a separate critic will review it. Do not include the answer in the "
        "question text and do not inflate difficulty with entity identification."
    )
    return VisionRequest(
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        image_path=image_path,
        temperature=temperature,
        max_tokens=max_tokens,
        response_schema=generation_response_schema(),
        metadata={"stage": "generation", "image_id": image_id},
    )


def repair_request(request: VisionRequest, *, error: str) -> VisionRequest:
    """Re-ask once after malformed JSON, repeating the image and naming the defect."""
    return VisionRequest(
        model=request.model,
        system_prompt=request.system_prompt,
        user_prompt=(
            request.user_prompt
            + "\n\nYour previous response violated the JSON contract: "
            + error[:500]
            + "\nReturn only one corrected JSON object."
        ),
        image_path=request.image_path,
        temperature=0.0,
        max_tokens=request.max_tokens,
        metadata={**request.metadata, "repair": "1"},
    )
