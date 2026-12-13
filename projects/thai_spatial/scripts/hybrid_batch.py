"""Batch version of the hybrid grounding + deterministic-program pipeline."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from pathlib import Path
from typing import Any

from mistralai.client import Mistral
from mistralai.client.models.file import File

from scripts.hybrid_grounded import (
    GROUND_PROMPT,
    LOCALIZE_PROMPT,
    VERBALIZE_PROMPT,
    VERIFY_PROMPT,
    answer_text,
    bbox_valid,
    content_text,
    image_url,
    json_from_text,
    programs_for,
    render_program,
)

TEACHER = "mistral-large-2512"
VERIFIER = "mistral-large-2512"


def load_env() -> None:
    path = Path(".secrets/vlm.env")
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def run_batch(
    client: Mistral, requests: list[dict[str, Any]], *, model: str, out_dir: Path, name: str
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    request_path = out_dir / f"{name}-requests.jsonl"
    request_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in requests), encoding="utf-8"
    )
    uploaded = client.files.upload(
        file=File(fileName=request_path.name, content=request_path.read_bytes()), purpose="batch"
    )
    job = client.batch.jobs.create(endpoint="/v1/chat/completions", model=model, input_files=[uploaded.id])
    print("submitted", name, job.id, flush=True)
    last_completed = -1
    last_change = time.time()
    started = time.time()
    poll_errors = 0
    while True:
        try:
            job = client.batch.jobs.get(job_id=job.id, inline=False)
            poll_errors = 0
        except Exception as error:
            poll_errors += 1
            status = getattr(error, "status_code", None)
            print("poll-retry", name, type(error).__name__, str(error)[:200], flush=True)
            if isinstance(status, int) and 400 <= status < 500:
                raise RuntimeError(f"batch {name} poll failed with HTTP {status}") from error
            if poll_errors >= 5 or time.time() - started > 7200:
                raise RuntimeError(f"batch {name} poll failed {poll_errors} times") from error
            time.sleep(15)
            continue
        if job.status in {"SUCCESS", "FAILED", "CANCELLED", "TIMEOUT_EXCEEDED"}:
            break
        completed = int(job.completed_requests or 0)
        if completed != last_completed:
            last_completed = completed
            last_change = time.time()
        elif job.status == "RUNNING" and time.time() - last_change > 1800:
            print("stalled", name, completed, flush=True)
            with contextlib.suppress(Exception):
                client.batch.jobs.cancel(job_id=job.id)
            raise RuntimeError(f"batch {name} stalled at {completed} completed requests")
        print("poll", name, job.status, completed, flush=True)
        time.sleep(10)
    if job.status != "SUCCESS":
        raise RuntimeError(f"batch {name} ended {job.status}: {job.errors}")
    if not job.output_file:
        raise RuntimeError(
            f"batch {name} succeeded without an output file (failed={job.failed_requests}, errors={job.errors})"
        )
    response = client.files.download(file_id=job.output_file)
    content = response.read() if hasattr(response, "read") else response.content
    output_path = out_dir / f"{name}-outputs.jsonl"
    output_path.write_bytes(content)
    results: dict[str, str] = {}
    for line in content.decode("utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        body = (item.get("response") or {}).get("body") or {}
        choice = (body.get("choices") or [{}])[0]
        text = content_text((choice.get("message") or {}).get("content"))
        results[str(item.get("custom_id"))] = text
    return results


def image_ref(path: Path, row: dict[str, Any], url_field: str | None) -> str:
    if url_field:
        image = row.get("image") or row
        url = image.get(url_field) or ((image.get("content") or {}).get(url_field))
        if isinstance(url, str) and url.startswith("https://"):
            return url
    return image_url(path)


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
        "temperature": 0.0,
        "max_tokens": 5000,
        "response_format": {"type": "json_object"},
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
    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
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
