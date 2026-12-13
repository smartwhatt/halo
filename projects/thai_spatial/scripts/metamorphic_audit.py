"""Metamorphic left/right consistency audit for direction questions."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from PIL import Image

from scripts.recheck_secondary_solver import _question
from thai_spatial.vlm.providers import ProviderConfig, build_client
from thai_spatial.vlm.solver import blind_solve

INVERSE = {"left": "right", "right": "left"}


def load_env(path: Path) -> None:
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def candidates(cache: Path, images_dir: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = []
    for row in rows:
        for qa in (row.get("outcome") or {}).get("qa_records") or []:
            symbolic = qa.get("answer_symbolic") or {}
            if symbolic.get("type") != "direction" or symbolic.get("value") not in INVERSE:
                continue
            result.append(
                {
                    "qa": qa,
                    "image_path": str(images_dir / f"{row['image_id']}.jpg"),
                    "image_id": row["image_id"],
                }
            )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--provider", default="openrouter")
    parser.add_argument("--model", default="qwen/qwen4-35b-a3b")
    args = parser.parse_args()
    load_env(Path(".secrets/vlm.env"))
    work = candidates(args.cache, args.images_dir)
    if args.limit is not None:
        work = work[: args.limit]
    client = build_client(
        ProviderConfig(
            name=args.provider,
            model=args.model,
            reasoning_enabled=False,
            max_retries=1,
            timeout_seconds=120,
            supports_json_schema=False,
        )
    )
    lock = __import__("threading").Lock()
    results: dict[str, bool] = {}

    def check(item: dict[str, Any]) -> None:
        qa = item["qa"]
        question = _question(qa)
        expected = INVERSE[question.answer_symbolic.value]
        with Image.open(item["image_path"]) as image:
            flipped = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as handle:
                flipped.convert("RGB").save(handle.name, quality=92)
                temp_path = handle.name
        try:
            report = blind_solve(client, image_path=temp_path, question=question, model=args.model)
            passed = (
                report.answer.answer_symbolic.type.value == "direction"
                and report.answer.answer_symbolic.value == expected
            )
            passed = passed and not report.answer.ambiguity_flags
        except Exception:
            passed = False
        finally:
            Path(temp_path).unlink(missing_ok=True)
        with lock:
            results[str(qa["question_th"])] = passed

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(check, item) for item in work]
        for future in as_completed(futures):
            future.result()
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"checked": len(results), "passed": sum(results.values())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
