"""Frozen real-image question rows to validated QARecords.

The freeze flattened each generated question into the private package's `qa` table, dropping the
nested QARecord; this module owns the inverse mapping, the task-type and difficulty derivation, and
the generation provenance the freeze recorded. The freeze-time subset builder and the post-training
preparation CLI both import it, so the two cannot reconstruct the record schema differently.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from thai_spatial.schemas import (
    AnswerType,
    Difficulty,
    DifficultyBand,
    Domain,
    GenerationInfo,
    QARecord,
    ReferenceFrame,
    SymbolicAnswer,
    TaskType,
    VerificationCheck,
    VerificationInfo,
    VerificationStatus,
    VerifierKind,
    VlmCall,
    VlmProvenance,
)

#: The generation method and recorded provenance of the frozen hybrid Mistral Batch pipeline.
GENERATOR_METHOD = "vlm_first"
GENERATOR_VERSION = "hybrid-mistral-batch-frozen/1"
GENERATOR_CONFIG_HASH = "hero-hybrid-frozen-30374"
GENERATOR_PROMPT_VERSION = "ground-localize-verbalize-verify-v1"
GENERATOR_CREATED_AT = "2026-12-12T00:00:00Z"
GENERATOR_SEED = 42

#: The batch model that generated and verified the frozen questions.
VLM_GENERATOR_PROVIDER = "mistral"
VLM_GENERATOR_MODEL = "mistral-large-2512"
CONSTITUTION_VERSION = "hybrid-grounded-v1"

#: Program kind -> task type. A relation question names its predicate; the other kinds do not.
RELATION_PREDICATES = frozenset({"left_of", "right_of", "above", "below"})
KIND_TO_TASK: dict[str, TaskType] = {
    "relation": TaskType.RELATIVE_POSITION,
    "between": TaskType.MULTI_HOP,
    "ordering": TaskType.DEPTH_ORDER,
    "size": TaskType.COMPARISON,
}

#: Structural band -> the three-axis difficulty band the schema stores.
STRUCTURAL_BAND_TO_DIFFICULTY: dict[str, DifficultyBand] = {
    "elementary": DifficultyBand.EASY,
    "intermediate": DifficultyBand.MEDIUM,
    "compositional": DifficultyBand.HARD,
}

#: Image Thai label -> the VLM provenance's cultural relevance term.
THAI_LABEL_TO_CULTURAL_RELEVANCE: dict[str, str] = {
    "thai": "thai_cultural",
    "thai_context": "thai_context",
}

_VERIFIED_STATUS = "llm_verified"
_UNKNOWN_CULTURAL_RELEVANCE = "generic"
_VERIFICATION_NOTES = (
    "automated LLM semantic verifier; not human-verified",
    "difficulty structural only; no policy rollouts",
)


def derive_qa_id(image_id: str, question_th: str) -> str:
    """The frozen package's stable question id: a content hash of the image id and question text."""
    if not image_id or not question_th:
        raise ValueError("derive_qa_id needs a non-empty image id and question")
    return "qa_" + hashlib.sha256(f"{image_id}::{question_th}".encode()).hexdigest()[:16]


def _required_text(row: Mapping[str, Any], name: str) -> str:
    """Read a required non-empty string field; an absent or blank value names the field."""
    value = row.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"frozen question row is missing required text field {name!r}")
    return value


def _decode_json(value: Any, where: str) -> Any:
    """Decode a JSON string, leaving an already-decoded value untouched."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{where} is not valid JSON: {exc}") from exc
    return value


def _mapping_field(row: Mapping[str, Any], nested: str, flat: str, *, required: bool) -> dict[str, Any]:
    """Read a mapping stored either nested under its record name or as a flattened JSON column."""
    value = row.get(nested)
    if value is None:
        value = _decode_json(row.get(flat), flat) if row.get(flat) is not None else None
    if value is None:
        if required:
            raise ValueError(f"frozen question row is missing required mapping {nested!r}")
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"frozen question row field {nested!r} must be a mapping")
    return {str(key): item for key, item in value.items()}


def _sequence_field(row: Mapping[str, Any], nested: str, flat: str, *, required: bool) -> list[Any]:
    """Read a list stored either nested under its record name or as a flattened JSON column."""
    value = row.get(nested)
    if value is None:
        value = _decode_json(row.get(flat), flat) if row.get(flat) is not None else None
    if value is None:
        if required:
            raise ValueError(f"frozen question row is missing required list {nested!r}")
        return []
    if not isinstance(value, list | tuple):
        raise ValueError(f"frozen question row field {nested!r} must be a list")
    return list(value)


def question_view(row: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a flattened package QA row or a freeze-time question record into one mapping."""
    if not isinstance(row, Mapping):
        raise ValueError(f"a frozen question row must be a mapping, got {type(row).__name__}")
    typed = row.get("typed_answer")
    if typed is None:
        typed = {
            "type": row.get("symbolic_type"),
            "value": _decode_json(row.get("symbolic_value_json"), "symbolic_value_json"),
            "label_th": row.get("symbolic_label_th"),
        }
    if not isinstance(typed, Mapping):
        raise ValueError("frozen question row field 'typed_answer' must be a mapping")
    return {
        "qa_id": row.get("qa_id"),
        "image_id": _required_text(row, "image_id"),
        "question_th": _required_text(row, "question_th"),
        "answer_th": _required_text(row, "answer_th"),
        "typed_answer": dict(typed),
        "program": _mapping_field(row, "program", "program_json", required=True),
        "program_text": row.get("program_text"),
        "objects": _sequence_field(row, "objects", "objects_json", required=True),
        "verification": _mapping_field(row, "verification", "verification_json", required=True),
        "structural_difficulty": _mapping_field(
            row, "structural_difficulty", "structural_difficulty_json", required=True
        ),
        "symbolic_surfaces": _mapping_field(row, "symbolic_surfaces", "symbolic_surfaces_json", required=False),
        "reasoning_operations": _sequence_field(
            row, "reasoning_operations", "reasoning_operations_json", required=False
        ),
        "confidence_tier": row.get("confidence_tier") or row.get("heuristic_confidence_tier"),
    }


def task_for(view: Mapping[str, Any]) -> TaskType:
    """The task type a question's program exercises; an unknown kind or relation predicate raises."""
    program = view["program"]
    kind = str(program.get("kind") or "")
    if kind not in KIND_TO_TASK:
        raise ValueError(f"frozen question program kind {kind!r} is not one of {sorted(KIND_TO_TASK)}")
    if kind == "relation":
        predicate = str(program.get("predicate") or "")
        if predicate not in RELATION_PREDICATES:
            raise ValueError(f"relation question predicate {predicate!r} is not one of {sorted(RELATION_PREDICATES)}")
    return KIND_TO_TASK[kind]


def difficulty_for(view: Mapping[str, Any]) -> Difficulty:
    """The three-axis difficulty: band and structural score recovered, perceptual/linguistic not recorded."""
    structural = view["structural_difficulty"]
    band_name = str(structural.get("band") or "")
    if band_name not in STRUCTURAL_BAND_TO_DIFFICULTY:
        raise ValueError(f"structural difficulty band {band_name!r} is not a known band")
    score = float(structural["score"])
    return Difficulty(
        band=STRUCTURAL_BAND_TO_DIFFICULTY[band_name],
        overall=score,
        compositional=score,
        perceptual=0.0,
        linguistic=0.0,
        features={key: float(value) for key, value in structural.items() if isinstance(value, int | float)},
    )


def template_reasoning(view: Mapping[str, Any]) -> str:
    """The program-derived Thai reasoning trace the freeze recorded for validation and test questions."""
    program = view["program"]
    kind = str(program.get("kind") or "")
    objects = {str(item["id"]): item for item in view["objects"] if isinstance(item, Mapping) and "id" in item}

    def label(object_id: Any) -> str:
        return str(objects.get(str(object_id), {}).get("label_th") or str(object_id))

    subject = label(program.get("subject"))
    reference = label(program.get("reference"))
    answer = view["answer_th"]
    if kind == "relation":
        return f"จากภาพ {subject} อยู่{answer}เมื่อเทียบกับ{reference} จึงตอบ{answer}"
    if kind == "between":
        first, second = label(program.get("anchor_a")), label(program.get("anchor_b"))
        return f"จากภาพ {subject} อยู่ระหว่าง{first}และ{second} จึงตอบ{answer}"
    if kind == "ordering":
        labels = " → ".join(label(object_id) for object_id in program.get("objects") or [])
        return f"เรียงตามตำแหน่งในภาพได้ {labels} จึงตอบตามลำดับนี้"
    if kind == "size":
        return f"จากภาพเมื่อเปรียบเทียบขนาดที่ปรากฏของ{subject}กับ{reference} จึงตอบ{answer}"
    raise ValueError(f"frozen question program kind {kind!r} has no reasoning template")


def verification_for(view: Mapping[str, Any]) -> VerificationInfo:
    """The verifier's report, rebuilt from the frozen package's recorded LLM verdict."""
    verdict = view["verification"]
    if str(verdict.get("status") or "") != _VERIFIED_STATUS:
        raise ValueError(f"frozen question verification status {verdict.get('status')!r} is not {_VERIFIED_STATUS!r}")
    valid = bool(verdict.get("valid"))
    consistent = bool(verdict.get("answer_consistent"))
    reason = str(verdict.get("reason") or "")
    passed = valid and consistent
    checks = [
        VerificationCheck(name="llm_valid", passed=valid, detail=reason),
        VerificationCheck(name="llm_answer_consistent", passed=consistent),
    ]
    return VerificationInfo(
        status=VerificationStatus.VERIFIED if passed else VerificationStatus.REJECTED,
        verifier=VerifierKind.LLM,
        checks=checks,
        notes=list(_VERIFICATION_NOTES),
    )


def generation_for() -> GenerationInfo:
    """How the frozen question was generated: the provenance the freeze recorded for every question."""
    return GenerationInfo(
        method=GENERATOR_METHOD,
        generator_version=GENERATOR_VERSION,
        created_at=GENERATOR_CREATED_AT,
        config_hash=GENERATOR_CONFIG_HASH,
        prompt_version=GENERATOR_PROMPT_VERSION,
        seed=GENERATOR_SEED,
    )


def vlm_provenance_for(view: Mapping[str, Any], image_thai_label: str) -> VlmProvenance:
    """The VLM-first provenance the freeze recorded: generator identity, evidence and known gaps."""
    labels = [str(item.get("label_th")) for item in view["objects"] if isinstance(item, Mapping)]
    return VlmProvenance(
        constitution_version=CONSTITUTION_VERSION,
        image_suitability="uncertain",
        cultural_relevance=THAI_LABEL_TO_CULTURAL_RELEVANCE.get(image_thai_label, _UNKNOWN_CULTURAL_RELEVANCE),
        cultural_evidence=[image_thai_label],
        visual_evidence=labels,
        spatial_operations=[str(item) for item in view["reasoning_operations"]],
        uncertainty_flags=["automated_llm_verifier_only", "structural_difficulty_provisional"],
        reasoning_primitives=[str(item) for item in view["reasoning_operations"]],
        generator=VlmCall(
            provider=VLM_GENERATOR_PROVIDER,
            model=VLM_GENERATOR_MODEL,
            prompt_version=GENERATOR_PROMPT_VERSION,
        ),
        agreement="unverified",
        candidate_rank=0,
        candidates_generated=2,
        selection_policy="hybrid_program_selection",
    )


def qa_record(
    view: Mapping[str, Any],
    *,
    image_domain: Domain,
    image_thai_label: str,
    split: str,
) -> QARecord:
    """One validated QARecord from a normalized frozen question view and its image's domain and label.

    The qa_id is re-derived and must equal the package's recorded id, so sample ids stay stable
    across runs. A question the recorded verifier rejected becomes a `REJECTED` record the caller
    excludes; nothing here invents a verdict or a difficulty axis the freeze did not record.
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"frozen question split {split!r} is not train, val or test")
    qa_id = derive_qa_id(view["image_id"], view["question_th"])
    if view.get("qa_id") is not None and view["qa_id"] != qa_id:
        raise ValueError(f"frozen qa_id {view['qa_id']!r} does not match the content-derived id {qa_id!r}")
    typed = view["typed_answer"]
    answer_type = str(typed.get("type") or "")
    if answer_type not in set(AnswerType):
        raise ValueError(f"frozen symbolic answer type {answer_type!r} is not a schema answer type")
    answer = SymbolicAnswer(type=AnswerType(answer_type), value=typed.get("value"), label_th=typed.get("label_th"))
    payload = {
        "qa_id": qa_id,
        "image_id": view["image_id"],
        "domain": image_domain.value,
        "split": split,
        "question_th": view["question_th"],
        "answer_th": view["answer_th"],
        "answer_symbolic": answer.to_dict(),
        "program": _program_text(view),
        "task_type": task_for(view).value,
        "difficulty": difficulty_for(view).to_dict(),
        "reference_frame": ReferenceFrame.IMAGE.value,
        "verification": verification_for(view).to_dict(),
        "generation": generation_for().to_dict(),
        "reasoning_th": None if split == "train" else template_reasoning(view),
        "answer_aliases_th": [],
        "symbolic_surfaces": dict(view["symbolic_surfaces"]),
        "required_objects": [
            str(item["id"]) for item in view["objects"] if isinstance(item, Mapping) and "id" in item
        ],
        "vlm": vlm_provenance_for(view, image_thai_label).to_dict(),
    }
    return QARecord.from_dict(payload)


def _program_text(view: Mapping[str, Any]) -> str:
    """The program's textual form, falling back to its canonical JSON when the freeze kept no text."""
    program_text = view.get("program_text")
    if isinstance(program_text, str) and program_text.strip():
        return program_text
    return json.dumps(view["program"], ensure_ascii=False, sort_keys=True)
