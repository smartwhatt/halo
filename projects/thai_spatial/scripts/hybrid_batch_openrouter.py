"""Batch version of the hybrid grounding + deterministic-program pipeline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from scripts.hybrid_grounded import (
    GROUND_PROMPT,
    LOCALIZE_PROMPT,
    VERBALIZE_PROMPT,
    VERIFY_PROMPT,
    answer_text,
    bbox_valid,
    json_from_text,
    programs_for,
    render_program,
)
from scripts.openrouter_batch_client import OpenRouterBatchClient

TEACHER = "google/gemini-4-neon:batch"
VERIFIER = "google/gemini-4-neon:batch"


def load_env() -> None:
    path = Path(".secrets/vlm.env")
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def run_batch(
    client: OpenRouterBatchClient, requests: list[dict[str, Any]], *, model: str, out_dir: Path, name: str
) -> dict[str, str]:
    run = client.run(requests, model=model, out_dir=out_dir, name=name, timeout=5400)
    return run.texts


def image_ref(path: Path, row: dict[str, Any], url_field: str | None) -> str:
    image = row.get("image") or row
    url = image.get(url_field) if url_field else None
    if not url:
        url = (image.get("content") or {}).get(url_field) if url_field else None
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        raise ValueError(f"row {image.get('image_id')} has no public {url_field} URL")
    return url


def request(model: str, prompt: str, ref: str) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": ref},
                ],
            }
        ],
        "max_tokens": 5000,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--image-url-field", default="file_url", help="remote image URL field; empty forces base64")
    args = parser.parse_args()
    load_env()
    client = OpenRouterBatchClient()
    rows = [json.loads(line) for line in args.pilot_file.read_text().splitlines() if line.strip()][: args.limit]
    paths = []
    refs = []
    for row in rows:
        image = row.get("image") or row
        path = args.data_root / str((image.get("content") or {}).get("storage_path"))
        paths.append(path)
        refs.append(image_ref(path, row, args.image_url_field or None))
    out = args.out_dir

    ground_req = [{"custom_id": str(i), "body": request(TEACHER, GROUND_PROMPT, ref)} for i, ref in enumerate(refs)]
    ground = run_batch(client, ground_req, model=TEACHER, out_dir=out, name="ground")
    proposals = []
    for i in range(len(rows)):
        try:
            proposals.append(
                [o for o in json_from_text(ground[str(i)]).get("objects", []) if bbox_valid(o.get("bbox"))]
            )
        except Exception:
            proposals.append([])
    localize_req = []
    for i, proposed in enumerate(proposals):
        if proposed:
            localize_req.append(
                {
                    "custom_id": str(i),
                    "body": request(VERIFIER, LOCALIZE_PROMPT + json.dumps(proposed, ensure_ascii=False), refs[i]),
                }
            )
    localized = run_batch(client, localize_req, model=VERIFIER, out_dir=out, name="localize")
    verified: dict[str, list[dict[str, Any]]] = {}
    for i in range(len(rows)):
        text = localized.get(str(i), "")
        items = json_from_text(text).get("objects", []) if text else []
        objects = []
        for item in items:
            if not item.get("valid", True):
                continue
            box = bbox_valid(item.get("bbox"))
            if box is None or not item.get("label_th"):
                continue
            objects.append(
                {"id": str(item.get("id") or f"o{len(objects) + 1}"), "label_th": str(item["label_th"]), "bbox": box}
            )
        if len(objects) >= 3:
            verified[str(i)] = objects

    verbal_req = []
    programs_by_image: dict[str, list[dict[str, Any]]] = {}
    for key, objects in verified.items():
        programs = programs_for(objects)[:12]
        if not programs:
            continue
        programs_by_image[key] = programs
        prompt = VERBALIZE_PROMPT.replace("{objects}", json.dumps(objects, ensure_ascii=False)).replace(
            "{programs}", json.dumps(programs, ensure_ascii=False)
        )
        verbal_req.append({"custom_id": key, "body": request(TEACHER, prompt, refs[int(key)])})
    verbal = run_batch(client, verbal_req, model=TEACHER, out_dir=out, name="verbalize")
    selected_rows = []
    for key in verbal:
        objects = verified[key]
        programs = programs_by_image[key]
        try:
            selected = json_from_text(verbal[key]).get("selected", [])[:2]
        except Exception:
            continue
        for item in selected:
            try:
                program = programs[int(item["program_index"])]
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            question = str(item.get("question_th") or "").strip()
            if not question:
                continue
            selected_rows.append(
                {
                    "image_index": int(key),
                    "question": question,
                    "program": program,
                    "objects": objects,
                    "answer": answer_text(program, objects),
                }
            )
    verify_req = []
    for idx, item in enumerate(selected_rows):
        prompt = (
            VERIFY_PROMPT.replace("{objects}", json.dumps(item["objects"], ensure_ascii=False))
            .replace("{program}", render_program(item["program"]))
            .replace("{question}", item["question"])
            .replace("{answer}", item["answer"])
        )
        verify_req.append({"custom_id": str(idx), "body": request(VERIFIER, prompt, refs[item["image_index"]])})
    verdicts = run_batch(client, verify_req, model=VERIFIER, out_dir=out, name="semantic_verify")
    final = []
    for idx, item in enumerate(selected_rows):
        try:
            verdict = json_from_text(verdicts.get(str(idx), "{}"))
        except Exception:
            continue
        if verdict.get("valid") and verdict.get("answer_consistent"):
            row = rows[item["image_index"]]
            image = row.get("image") or row
            final.append(
                {
                    "image_id": str(image["image_id"]),
                    "question_th": item["question"],
                    "answer_th": item["answer"],
                    "program": item["program"],
                    "symbolic": item["program"].get("answer"),
                    "objects": item["objects"],
                }
            )
    out.mkdir(parents=True, exist_ok=True)
    (out / "final.jsonl").write_text(
        "".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in final), encoding="utf-8"
    )
    summary = {
        "images": len(rows),
        "grounded_images": len(proposals),
        "localized_verified_images": len(verified),
        "verbalized_images": len(verbal),
        "candidate_questions": len(selected_rows),
        "accepted_questions": len(final),
        "yield": round(len(final) / len(rows), 3) if rows else 0,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
