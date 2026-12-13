"""Verify batch-generated candidates with non-batch blind solvers and accept agreements."""

from __future__ import annotations

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from thai_spatial.schemas.qa import DifficultyBand, ReferenceFrame, SymbolicAnswer, TaskType
from thai_spatial.vlm.contracts import VlmQuestion
from thai_spatial.vlm.providers import ProviderConfig, build_client
from thai_spatial.vlm.solver import blind_solve
from thai_spatial.vlm.verification_policy import compare_answers

SOLVERS = {
    "qwen": ("openrouter", "qwen/qwen4-35b-a3b"),
    "mistral": ("mistral", "mistral-large-2512"),
}


def _load_env() -> None:
    path = Path(".secrets/vlm.env")
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def _question(record: dict[str, Any]) -> VlmQuestion:
    return VlmQuestion(
        question_th=str(record["question"]),
        answer_th=str(record["answer_th"]),
        answer_symbolic=SymbolicAnswer.from_dict(record["answer_symbolic"]),
        task_type=TaskType(record["task_type"]),
        difficulty_band=DifficultyBand(record["difficulty_band"]),
        reference_frame=ReferenceFrame("image"),
        visual_evidence=["batch candidate"],
        spatial_operations=["batch"],
        reasoning_th="batch",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    _load_env()
    records = [json.loads(line) for line in args.candidates.read_text().splitlines() if line.strip()]
    if args.limit is not None:
        records = records[: args.limit]
    clients = {
        name: build_client(
            ProviderConfig(name=provider, model=model, reasoning_enabled=False, max_retries=1, timeout_seconds=120)
        )
        for name, (provider, model) in SOLVERS.items()
    }
    results = []
    lock = threading.Lock()

    def verify(record: dict[str, Any]) -> None:
        question = _question(record)
        path = args.images_dir / str(record["image"]["preview"])
        answers: dict[str, Any] = {}
        for name, client in clients.items():
            try:
                report = blind_solve(client, image_path=str(path), question=question, model=SOLVERS[name][1])
                agreement, reason = compare_answers(question, report.answer)
                answers[name] = {
                    "ok": True,
                    "answer_th": report.answer.answer_th,
                    "agreement": agreement.value,
                    "reason": reason,
                    "ambiguous": bool(report.answer.ambiguity_flags),
                }
            except Exception as error:  # provider failure is a rejection signal
                answers[name] = {"ok": False, "error": type(error).__name__}
        valid = [value for value in answers.values() if value.get("ok")]
        accepted = len(valid) == len(clients) and all(
            value["agreement"] == "agree" and not value["ambiguous"] for value in valid
        )
        row = dict(record)
        row["nonbatch_verification"] = answers
        row["status"] = "accepted" if accepted else "rejected"
        with lock:
            results.append(row)

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(verify, record) for record in records]
        for future in as_completed(futures):
            future.result()
    args.out.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results), encoding="utf-8")
    accepted = sum(row["status"] == "accepted" for row in results)
    print(
        json.dumps({"candidates": len(results), "accepted": accepted, "rejected": len(results) - accepted}, indent=1)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
