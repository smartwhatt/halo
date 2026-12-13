"""Convert Mistral batch generation outputs into candidate records and A/B/C tiers."""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections import Counter
from pathlib import Path
from typing import Any

from thai_spatial.vlm.contracts import generation_from_payload, loads_provider_json


def content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        for block in reversed(content):
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                return block["text"]
            if isinstance(block.get("text"), str) and block.get("type") != "thinking":
                return block["text"]
    return ""


RELIABLE_TASKS = {
    "relative_position",
    "multi_hop",
    "logical_composition",
    "perspective",
    "comparison",
    "spatial_counting",
}
UNRELIABLE_TASKS = {"depth_order"}
UNRELIABLE_ANSWERS = {"ordered"}


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default="mistral-large-2512")
    args = parser.parse_args()
    manifest = _rows(args.manifest)
    outputs = _rows(args.outputs)
    candidates: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    unsuitable = 0
    for output in outputs:
        index = int(output["custom_id"])
        image = manifest[index].get("image") or manifest[index]
        image_id = str(image["image_id"])
        storage = str((image.get("content") or {}).get("storage_path") or "")
        body = (output.get("response") or {}).get("body") or {}
        content = ((body.get("choices") or [{}])[0].get("message") or {}).get("content")
        try:
            assessment = generation_from_payload(loads_provider_json(content_text(content)), image_id=image_id)
        except Exception as error:
            errors.append({"custom_id": output.get("custom_id"), "image_id": image_id, "error": str(error)[:300]})
            continue
        if assessment.suitability.value != "suitable":
            unsuitable += 1
            continue
        usage = body.get("usage") or {}
        for index_q, question in enumerate(assessment.questions):
            answer = dataclasses.asdict(question.answer_symbolic)
            task = question.task_type.value
            answer_type = str(answer.get("type"))
            reliable = (
                task in RELIABLE_TASKS and task not in UNRELIABLE_TASKS and answer_type not in UNRELIABLE_ANSWERS
            )
            candidates.append(
                {
                    "candidate_id": f"batch::{image_id}::{index_q}",
                    "image_id": image_id,
                    "config": args.model,
                    "status": "selected",
                    "confidence_tier": "A" if reliable else "B",
                    "question": question.question_th,
                    "answer_th": question.answer_th,
                    "answer_symbolic": answer,
                    "task_type": task,
                    "difficulty_band": question.difficulty_band.value,
                    "image": {"preview": storage},
                    "usage": usage,
                }
            )
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "candidates.jsonl").write_text(
        "".join(json.dumps(candidate, ensure_ascii=False) + "\n" for candidate in candidates),
        encoding="utf-8",
    )
    for tier in ("A", "B"):
        (out / f"tier_{tier.lower()}.jsonl").write_text(
            "".join(
                json.dumps(candidate, ensure_ascii=False) + "\n"
                for candidate in candidates
                if candidate["confidence_tier"] == tier
            ),
            encoding="utf-8",
        )
    summary = {
        "outputs": len(outputs),
        "images_with_questions": len({candidate["image_id"] for candidate in candidates}),
        "candidates": len(candidates),
        "unsuitable_images": unsuitable,
        "parse_errors": len(errors),
        "tier_a": sum(candidate["confidence_tier"] == "A" for candidate in candidates),
        "tier_b": sum(candidate["confidence_tier"] == "B" for candidate in candidates),
        "task_types": dict(Counter(candidate["task_type"] for candidate in candidates)),
        "answer_types": dict(Counter(str(candidate["answer_symbolic"].get("type")) for candidate in candidates)),
        "usage": {
            "prompt_tokens": sum(
                int((output.get("response") or {}).get("body", {}).get("usage", {}).get("prompt_tokens") or 0)
                for output in outputs
            ),
            "completion_tokens": sum(
                int((output.get("response") or {}).get("body", {}).get("usage", {}).get("completion_tokens") or 0)
                for output in outputs
            ),
        },
        "errors": errors[:20],
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
