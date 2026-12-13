"""Re-check frozen selected questions with a second independent blind solver."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from thai_spatial.schemas.qa import DifficultyBand, SymbolicAnswer, TaskType
from thai_spatial.vlm.contracts import OperationStep, ReferenceFrame, VlmQuestion
from thai_spatial.vlm.providers import ProviderConfig, build_client
from thai_spatial.vlm.solver import blind_solve
from thai_spatial.vlm.verification_policy import compare_answers


def _load_env(path: Path) -> None:
    if path.is_file():
        for line in path.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def _question(record: dict) -> VlmQuestion:
    steps = [
        OperationStep(
            step=int(item.get("step", index + 1)),
            primitive=item["primitive"],
            target=str(item.get("target", "")),
            depends_on=list(item.get("depends_on", [])),
            detail=str(item.get("detail", "")),
        )
        for index, item in enumerate(record.get("operation_steps") or [])
    ]
    return VlmQuestion(
        question_th=str(record["question_th"]),
        answer_th=str(record["answer_th"]),
        answer_symbolic=SymbolicAnswer.from_dict(record["answer_symbolic"]),
        task_type=TaskType(record["task_type"]),
        difficulty_band=DifficultyBand(record["difficulty"]["band"]),
        reference_frame=ReferenceFrame(record.get("reference_frame", "image")),
        visual_evidence=list(record.get("visual_evidence") or ["cached"]),
        spatial_operations=list(record.get("spatial_operations") or ["cached"]),
        reasoning_th=str(record.get("reasoning_th", "cached")),
        operation_steps=steps,
        grounded_labels=list(record.get("grounded_labels") or []),
    )


def main() -> int:
    cache = Path(sys.argv[1])
    images = Path(sys.argv[2])
    out = Path(sys.argv[3])
    provider = sys.argv[4] if len(sys.argv) > 4 else "baseten"
    model = sys.argv[5] if len(sys.argv) > 5 else "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    max_tokens = int(sys.argv[6]) if len(sys.argv) > 6 else 800
    _load_env(Path(".secrets/vlm.env"))
    rows = [json.loads(line) for line in cache.read_text().splitlines() if line.strip()]
    seen: set[str] = set()
    selected: list[dict] = []
    for row in rows:
        image_id = str(row.get("image_id"))
        if image_id in seen:
            continue
        seen.add(image_id)
        for qa in (row.get("outcome") or {}).get("qa_records") or []:
            record = dict(qa)
            record["_image_path"] = str(images / f"{image_id}.jpg")
            selected.append(record)
    client = build_client(
        ProviderConfig(
            name=provider,
            model=model,
            reasoning_enabled=None if provider == "deepseek" else False,
            max_retries=2,
            timeout_seconds=300,
            supports_json_schema=False,
        )
    )
    results = []
    for record in selected:
        question = _question(record)
        result = {
            "image_id": record["_image_path"].split("/")[-1].split(".")[0],
            "question_th": question.question_th,
            "answer_th": question.answer_th,
        }
        try:
            report = blind_solve(
                client,
                image_path=record["_image_path"],
                question=question,
                model=model,
                max_tokens=max_tokens,
            )
            agreement, reason = compare_answers(question, report.answer)
            result.update(
                {
                    "ok": True,
                    "secondary_answer_th": report.answer.answer_th,
                    "secondary_symbolic": report.answer.answer_symbolic.to_dict(),
                    "agreement": agreement.value,
                    "reason": reason,
                    "ambiguous": bool(report.answer.ambiguity_flags),
                    "cost_usd": report.response.cost_usd,
                }
            )
        except Exception as error:  # record the provider failure per question
            message = f"{type(error).__name__}: {str(error)[:300]}"
            result.update({"ok": False, "error": message})
        results.append(result)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    accepted = [row for row in results if row.get("ok") and row["agreement"] == "agree" and not row["ambiguous"]]
    summary = {
        "questions": len(results),
        "secondary_ok": sum(1 for r in results if r.get("ok")),
        "accepted": len(accepted),
        "failed": sum(1 for r in results if not r.get("ok")),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
