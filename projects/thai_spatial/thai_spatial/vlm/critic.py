"""Independent five-axis criticism of one generated question.

A separate provider call rates meaningfulness, Thai quality, ambiguity, cultural
grounding and spatial difficulty against a compact rubric and returns the structured
`CriticVerdict`. `critic_rejects` turns that verdict into the stable rejection reasons
a pipeline logs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .contracts import (
    CriticVerdict,
    StructuredVisionClient,
    VisionRequest,
    VisionResponse,
    VlmQuestion,
    critic_from_payload,
    loads_provider_json,
)

#: Rejection reason recorded when the critic rejects without naming a failed axis or code.
OVERALL_REJECTION_CODE = "overall_pass"

_CRITIC_SYSTEM_PROMPT = """You are an independent data-quality critic for a Thai spatial-reasoning dataset.
You see one photograph and one proposed question with the answer its author claims. You
do not rewrite the question; you rate it and reject it when it does not belong in the
dataset.

Score each axis from 1 (unusable) to 5 (excellent). `passed` is the binary gate for that
axis and `reason` gives concrete evidence from the image or the Thai text.

- meaningfulness: the question requires a genuine spatial operation chain (LOCATE,
  RELATE, COMPARE, FILTER, INTERSECT, EXCLUDE, COUNT, ORDER, TRANSFORM) that is
  grounded in what the image shows. Recognition-only, existence-only, tautological,
  commonsense-answerable, unconstrained-counting and answer-leaking questions fail.
  Check the declared operation steps: repeated entity identification is not reasoning.
- thai_quality: the Thai is natural, concise and correct, with the classifier a Thai
  speaker would use. Repeated camera-perspective disclaimers (for example
  `เมื่อมองจากภาพ`) fail when the image reference frame is already clear. Distinguish
  physical object size, apparent image size, image-plane position and relative depth;
  an uncalibrated photograph does not support claims about physical size.
- ambiguity: the question has exactly one answer under one stated reference frame; two
  plausible readings fail. Size/depth wording must state which framing it means.
- cultural_grounding: the wording is culturally plausible for what the image shows and
  any Thai cultural reading is visible in the image rather than invented or copied from
  metadata. Do not accept brand names, product identities or cultural identities that
  the visual evidence does not clearly support.
- spatial_difficulty: the declared difficulty must match the operation chain: easy is one
  elementary operation; medium composes at least two operations with a dependency; hard
  needs at least three operations with dependent steps, a supported perspective
  TRANSFORM, or multiple spatial constraints. Difficulty from rare vocabulary, blur,
  occlusion or length is inflation and fails. Also judge answer leakage (the answer
  appears in the question) explicitly in meaningfulness.

`overall_pass` is true only when every axis passes and the question is fit for the
dataset. `rejection_codes` lists short snake_case codes for the failures, for example
meaningless_question, unnatural_thai, ambiguous_question, invented_culture, not_spatial,
answer_leaked.

Return ONLY one JSON object with this exact shape, no prose, no markdown and no code
fence:
{
  "meaningfulness": {"passed": true, "score": 1, "reason": "one sentence"},
  "thai_quality": {"passed": true, "score": 1, "reason": "one sentence"},
  "ambiguity": {"passed": true, "score": 1, "reason": "one sentence"},
  "cultural_grounding": {"passed": true, "score": 1, "reason": "one sentence"},
  "spatial_difficulty": {"passed": true, "score": 1, "reason": "one sentence"},
  "overall_pass": true,
  "rejection_codes": []
}"""


@dataclass(frozen=True, kw_only=True)
class CriticOutcome:
    """A parsed critic verdict plus the provider response it came from."""

    verdict: CriticVerdict
    response: VisionResponse


def _question_context(question: VlmQuestion) -> dict[str, object]:
    return {
        "question_th": question.question_th,
        "task_type": question.task_type.value,
        "difficulty_band": question.difficulty_band.value,
        "reference_frame": question.reference_frame.value,
        "answer_th": question.answer_th,
        "answer_symbolic": question.answer_symbolic.to_dict(),
        "visual_evidence": list(question.visual_evidence),
        "spatial_operations": list(question.spatial_operations),
        "operation_steps": [step.to_dict() for step in question.operation_steps],
        "uncertainty_flags": list(question.uncertainty_flags),
    }


def build_critic_prompt(question: VlmQuestion) -> tuple[str, str]:
    """Return the (system, user) prompts for one independent five-axis judgement of `question`."""
    context = json.dumps(_question_context(question), ensure_ascii=False, sort_keys=True)
    user_prompt = (
        "Judge the proposed question below against the five axes using the attached photograph.\n\n"
        f"Question JSON:\n{context}\n\n"
        "Return only the JSON object."
    )
    return _CRITIC_SYSTEM_PROMPT, user_prompt


def _response_payload(response: VisionResponse) -> dict[str, Any]:
    if response.payload is not None:
        return response.payload
    return loads_provider_json(response.text)


def critique_question(
    client: StructuredVisionClient,
    *,
    image_path: str,
    question: VlmQuestion,
    model: str,
    max_tokens: int = 700,
    temperature: float = 0.0,
) -> CriticOutcome:
    """Ask the independent critic about one question and return its parsed verdict and provider response.

    A contract violation raises `VlmOutputError`; a transport failure raises
    `VisionProviderError`.
    """
    system_prompt, user_prompt = build_critic_prompt(question)
    request = VisionRequest(
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        image_path=image_path,
        temperature=temperature,
        max_tokens=max_tokens,
        metadata={"stage": "critic", "task_type": question.task_type.value},
    )
    response = client.complete(request)
    return CriticOutcome(verdict=critic_from_payload(_response_payload(response)), response=response)


def critic_rejects(verdict: CriticVerdict) -> list[str]:
    """List why the critic rejected a question: failed axes followed by rejection codes.

    A passing overall verdict rejects nothing and returns an empty list; a rejection with
    no failed axis and no code still returns `OVERALL_REJECTION_CODE` so the pipeline has
    a reason to log.
    """
    if verdict.overall_pass:
        return []
    reasons = list(verdict.failed_dimensions)
    reasons.extend(code for code in verdict.rejection_codes if code not in reasons)
    return reasons or [OVERALL_REJECTION_CODE]
