"""Image-aware VLM question generation with strict structured-output parsing."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from ..schemas.qa import VlmCall
from .contracts import (
    StructuredVisionClient,
    VisionProviderError,
    VisionResponse,
    VlmImageAssessment,
    VlmOutputError,
    generation_from_payload,
    loads_provider_json,
)
from .prompts import GENERATION_PROMPT_VERSION, generation_request, repair_request

logger = logging.getLogger(__name__)

#: One retry is allowed when the provider returns malformed JSON or an invalid contract.
MAX_PARSE_ATTEMPTS = 2


class GenerationError(RuntimeError):
    """The generator could not produce a valid structured result for one image."""

    def __init__(self, message: str, *, raw_text: str = "") -> None:
        self.raw_text = raw_text
        super().__init__(message)


@dataclass(kw_only=True)
class GeneratedImage:
    """A parsed whole-image generation result plus its call accounting."""

    assessment: VlmImageAssessment
    call: VlmCall
    raw_text: str = ""
    repaired: bool = False
    extra_calls: list[VlmCall] = field(default_factory=list)
    affordance: Any = None


def _combined_call(responses: list[VisionResponse], *, prompt_version: str) -> VlmCall:
    first = responses[0]
    return VlmCall(
        provider=first.provider,
        model=first.model,
        prompt_version=prompt_version,
        tokens_in=sum(response.tokens_in for response in responses),
        tokens_out=sum(response.tokens_out for response in responses),
        cost_usd=sum(response.cost_usd for response in responses),
        latency_seconds=sum(response.latency_seconds for response in responses),
    )


def _salvage_partial_payload(text: str) -> dict[str, object] | None:
    """Recover complete question objects from a truncated generator JSON object.

    A provider can stop mid-string at its output cap; retrying the whole image wastes
    tokens and often repeats the same truncation. This salvage is only used after the
    normal parse/retry path fails, and only complete, individually valid question objects
    are kept; anything incomplete is dropped and flagged for the answer-contract stage.
    """
    start = text.find('"questions"')
    if start < 0:
        return None
    array_start = text.find("[", start)
    if array_start < 0:
        return None
    questions: list[object] = []
    index = array_start + 1
    length = len(text)
    while index < length:
        while index < length and text[index] in " \t\r\n,":
            index += 1
        if index >= length or text[index] == "]":
            break
        if text[index] != "{":
            return None
        depth = 0
        in_string = False
        escaped = False
        obj_start = index
        while index < length:
            char = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    index += 1
                    try:
                        questions.append(json.loads(text[obj_start:index]))
                    except json.JSONDecodeError:
                        return None
                    break
            index += 1
        else:
            # Trailing truncated object: keep the complete questions before it.
            break
    if not questions:
        return None

    def field(name: str, default: str) -> str:
        match = re.search(rf'"{re.escape(name)}"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"', text)
        return match.group(1) if match else default

    suitability = field("image_suitability", "suitable")
    if suitability not in {"suitable", "unsuitable", "uncertain"}:
        suitability = "suitable"
    cultural = field("cultural_relevance", "neutral")
    if cultural not in {"thai_cultural", "neutral", "non_thai"}:
        cultural = "neutral"
    return {
        "image_suitability": suitability,
        "suitability_reason": field("suitability_reason", "salvaged truncated generation"),
        "cultural_relevance": cultural,
        "cultural_evidence": [],
        "uncertainty_flags": ["salvaged_partial_generation"],
        "questions": questions,
    }


def generate_image(
    client: StructuredVisionClient,
    *,
    image_id: str,
    image_path: str,
    model: str,
    constitution: str,
    auxiliary_evidence: dict[str, object] | None = None,
    candidates_per_tier: int = 3,
    skill_specs: list[dict[str, object]] | None = None,
    difficulty_targets: list[str] | None = None,
    require_affordance: bool = False,
    include_affordance: bool = False,
    require_reference_grounding: bool = False,
    temperature: float = 0.25,
    max_tokens: int = 12000,
) -> GeneratedImage:
    """Generate and parse candidate questions for one image.

    A malformed JSON/contract response is retried once with the defect named in the
    prompt; a second failure raises `GenerationError` carrying the raw provider text
    for diagnostics (the pipeline records the rejection instead of crashing).
    """
    request = generation_request(
        image_id=image_id,
        image_path=image_path,
        model=model,
        constitution=constitution,
        auxiliary_evidence=auxiliary_evidence,
        candidates_per_tier=candidates_per_tier,
        skill_specs=skill_specs,
        difficulty_targets=difficulty_targets,
        include_affordance=include_affordance or require_affordance,
        include_reference_grounding=require_reference_grounding,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    responses: list[VisionResponse] = []
    last_error: VlmOutputError | None = None
    raw_text = ""
    for attempt in range(MAX_PARSE_ATTEMPTS):
        try:
            response = client.complete(request)
        except VisionProviderError as error:
            # Empty/truncated assistant text and malformed JSON both surface here; one
            # stricter repair attempt is allowed before the image is recorded as rejected.
            last_error = VlmOutputError(str(error))
            logger.warning("generator provider failure for %s (attempt %d): %s", image_id, attempt + 1, error)
            if attempt + 1 < MAX_PARSE_ATTEMPTS:
                request = repair_request(request, error=str(error))
                continue
            raise GenerationError(f"generator call failed for {image_id}: {error}", raw_text="") from error
        responses.append(response)
        raw_text = response.text
        try:
            payload = loads_provider_json(response.text)
            assessment = generation_from_payload(payload, image_id=image_id)
            affordance = None
            if "affordance" in payload:
                from .affordance import affordance_from_generation_payload

                affordance = affordance_from_generation_payload(payload, image_id=image_id)
        except VlmOutputError as error:
            last_error = error
            logger.warning("generator contract failure for %s (attempt %d): %s", image_id, attempt + 1, error)
            if attempt + 1 >= MAX_PARSE_ATTEMPTS:
                salvaged = _salvage_partial_payload(response.text)
                if salvaged is not None:
                    try:
                        assessment = generation_from_payload(salvaged, image_id=image_id)
                    except VlmOutputError:
                        pass
                    else:
                        logger.warning(
                            "salvaged %d complete questions from truncated generator output for %s",
                            len(assessment.questions),
                            image_id,
                        )
                        return GeneratedImage(
                            affordance=None,
                            assessment=assessment,
                            call=_combined_call(responses, prompt_version=GENERATION_PROMPT_VERSION),
                            raw_text=raw_text,
                            repaired=True,
                        )
            if attempt + 1 < MAX_PARSE_ATTEMPTS:
                request = repair_request(request, error=str(error))
            continue
        return GeneratedImage(
            affordance=affordance,
            assessment=assessment,
            call=_combined_call(responses, prompt_version=GENERATION_PROMPT_VERSION),
            raw_text=raw_text,
            repaired=len(responses) > 1,
        )
    raise GenerationError(
        f"generator returned invalid structured output for {image_id}: {last_error}",
        raw_text=raw_text,
    )
