"""Thai synthetic-data prompt builders for the approved LLM providers.

The prompts live in `prompts/` as the versioned constitution; these builders only
assemble the JSON context a teacher model sees. Every builder returns
conversation messages and a stable request key, so a batch is resumable and a
prompt-version bump changes every key.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..paths import PROMPT_DIR
from ..schemas import QARecord, SceneGraph

PROMPT_VERSION = "llm-prompts/1.0"

#: Task name -> system prompt file under `prompts/`.
_SYSTEM_PROMPTS: dict[str, str] = {
    "reasoning": "reasoning_generation.md",
    "verification": "verification.md",
    "question_variation": "question_constitution.md",
}

#: User-message template per task; the single placeholder is `{{context}}`.
_USER_TEMPLATES: dict[str, str] = {
    "reasoning": (
        "Rewrite a model's step-by-step Thai reasoning for the question below.\n"
        "You may only restate facts present in the context: do not add new objects, "
        "attributes, distances or visual details, and do not change the answer.\n"
        "Use 2-4 natural Thai sentences that end with the final answer.\n\n"
        "Context JSON:\n{{context}}"
    ),
    "verification": (
        "Independently verify the question-answer record below against its symbolic "
        "answer and object evidence. Report each check as PASS or FAIL with one short "
        "reason, then one overall verdict line: VERDICT: PASS or VERDICT: FAIL.\n\n"
        "Context JSON:\n{{context}}"
    ),
    "question_variation": (
        "Write up to three natural Thai paraphrases of the question below that keep "
        "the same answer, reference frame and visual evidence. Do not reveal the "
        "answer and do not introduce new objects. Return one paraphrase per line.\n\n"
        "Context JSON:\n{{context}}"
    ),
}


@dataclass(frozen=True, kw_only=True)
class PromptBundle:
    """The messages for one request plus a hash that identifies the request."""

    messages: list[dict[str, str]]
    request_key: str
    prompt_version: str


def load_system_prompt(task: str, prompt_dir: Path | None = None) -> str:
    """Read the versioned system prompt for a synthesis task."""
    if task not in _SYSTEM_PROMPTS:
        raise ValueError(f"unknown LLM synthesis task {task!r}; choose one of {sorted(_SYSTEM_PROMPTS)}")
    path = (prompt_dir or PROMPT_DIR) / _SYSTEM_PROMPTS[task]
    if not path.is_file():
        raise FileNotFoundError(f"system prompt for task {task!r} is missing: {path}")
    return path.read_text(encoding="utf-8")


def _user_template(task: str) -> str:
    """Return the inline user-message template for a task."""
    return _USER_TEMPLATES[task]


def _request_key(task: str, payload: Any, prompt_version: str) -> str:
    serialized = json.dumps({"task": task, "payload": payload, "prompt_version": prompt_version}, sort_keys=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:32]


def _qa_context(record: QARecord, scene: SceneGraph | None) -> dict[str, Any]:
    """Compact JSON-safe context: the question, symbolic truth and cited objects only."""
    context: dict[str, Any] = {
        "qa_id": record.qa_id,
        "image_id": record.image_id,
        "domain": record.domain.value,
        "task_type": record.task_type.value,
        "question_th": record.question_th,
        "answer_th": record.answer_th,
        "answer_symbolic": record.answer_symbolic.to_dict(),
        "reference_frame": record.reference_frame.value,
        "required_objects": list(record.required_objects),
    }
    if scene is not None:
        cited = set(record.required_objects) | ({record.reference_object_id} if record.reference_object_id else set())
        context["objects"] = [
            {
                "object_id": scene_object.object_id,
                "label": scene_object.label,
                "label_th": scene_object.label_th,
                "bbox": scene_object.bbox,
                "confidence": scene_object.confidence,
                "depth": None
                if scene_object.depth is None
                else {
                    "relative_depth": scene_object.depth.relative_depth,
                    "layer": scene_object.depth.layer,
                },
                "attributes": [
                    {"name": attribute.name, "value": attribute.value}
                    for attribute in scene_object.attributes
                    if attribute.name != "classifier_th"
                ],
            }
            for scene_object in scene.objects
            if scene_object.object_id in cited
        ]
    return context


def build_reasoning_request(
    record: QARecord,
    scene: SceneGraph | None = None,
    *,
    prompt_dir: Path | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> PromptBundle:
    """Build the teacher request that rewrites the deterministic trace into natural Thai reasoning."""
    payload = _qa_context(record, scene)
    template = _user_template("reasoning")
    user = template.replace("{{context}}", json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return PromptBundle(
        messages=[
            {"role": "system", "content": load_system_prompt("reasoning", prompt_dir)},
            {"role": "user", "content": user},
        ],
        request_key=_request_key("reasoning", payload, prompt_version),
        prompt_version=prompt_version,
    )


def build_verification_request(
    record: QARecord,
    scene: SceneGraph | None = None,
    *,
    prompt_dir: Path | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> PromptBundle:
    """Build the optional independent LLM verifier request (the deterministic verifier stays the gate)."""
    payload = _qa_context(record, scene)
    if record.reasoning_th:
        payload["reasoning_th"] = record.reasoning_th
    template = _user_template("verification")
    user = template.replace("{{context}}", json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return PromptBundle(
        messages=[
            {"role": "system", "content": load_system_prompt("verification", prompt_dir)},
            {"role": "user", "content": user},
        ],
        request_key=_request_key("verification", payload, prompt_version),
        prompt_version=prompt_version,
    )


def build_question_variation_request(
    record: QARecord,
    scene: SceneGraph | None = None,
    *,
    prompt_dir: Path | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> PromptBundle:
    """Build a request for extra natural Thai phrasings of an already verified question.

    The response is a candidate list only: every variation must be re-verified by
    the deterministic verifier before it can become a QA record.
    """
    payload = _qa_context(record, scene)
    template = _user_template("question_variation")
    user = template.replace("{{context}}", json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return PromptBundle(
        messages=[
            {"role": "system", "content": load_system_prompt("question_variation", prompt_dir)},
            {"role": "user", "content": user},
        ],
        request_key=_request_key("question_variation", payload, prompt_version),
        prompt_version=prompt_version,
    )


REQUEST_BUILDERS: dict[str, Any] = {
    "reasoning": build_reasoning_request,
    "verification": build_verification_request,
    "question_variation": build_question_variation_request,
}
