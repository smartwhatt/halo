"""Mistral Batch API smoke test for multimodal question generation."""

from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path
from typing import Any

import yaml
from mistralai.client import Mistral
from mistralai.client.models.file import File

from thai_spatial.vlm.prompts import generation_request, load_constitution


def load_env(path: Path) -> None:
    import os

    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def data_url(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/vlm_generation.yaml"))
    parser.add_argument("--pilot-file", type=Path, default=Path("data/vlm_prehero500/pilot_images.jsonl"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/batch_smoke10"))
    parser.add_argument("--model", default="mistral-large-2512")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--poll-seconds", type=int, default=10)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    args = parser.parse_args()
    load_env(Path(".secrets/vlm.env"))
    settings = yaml.safe_load(args.config.read_text())["vlm"]
    constitution = load_constitution(Path(str(settings["constitution"])))
    rows = [json.loads(line) for line in args.pilot_file.read_text().splitlines() if line.strip()][: args.limit]
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    requests = []
    for index, row in enumerate(rows):
        image = row.get("image") or row
        storage = str((image.get("content") or {}).get("storage_path") or "")
        image_path = args.data_root / storage
        request = generation_request(
            image_id=str(image["image_id"]),
            image_path=str(image_path),
            model=args.model,
            constitution=constitution,
            candidates_per_tier=int(settings.get("candidates_per_tier", 1)),
            max_tokens=12000,
        )
        body: dict[str, Any] = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": request.user_prompt},
                        {"type": "image_url", "image_url": {"url": data_url(image_path)}},
                    ],
                },
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "response_format": {"type": "json_object"},
        }
        if args.model.startswith("zai-glm"):
            body["reasoning_effort"] = "low"
        requests.append({"custom_id": str(index), "body": body})
    (out / "requests.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in requests), encoding="utf-8"
    )
    client = Mistral(api_key=__import__("os").environ["MISTRAL_API_KEY"])
    started = time.time()
    input_file = client.files.upload(
        file=File(fileName="batch_requests.jsonl", content=(out / "requests.jsonl").read_bytes()),
        purpose="batch",
    )
    state = {"input_file_id": input_file.id}
    job = client.batch.jobs.create(
        endpoint="/v1/chat/completions",
        model=args.model,
        input_files=[input_file.id],
        metadata={"purpose": "thai_spatial_batch_smoke"},
    )
    state.update(
        {
            "job_id": job.id,
            "status": job.status,
            "model": args.model,
            "requests": len(requests),
            "created_at": time.time(),
        }
    )
    (out / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print("submitted", json.dumps(state), flush=True)
    while True:
        job = client.batch.jobs.get(job_id=job.id, inline=True)
        state.update(
            {
                "status": job.status,
                "total": job.total_requests,
                "completed": job.completed_requests,
                "succeeded": job.succeeded_requests,
                "failed": job.failed_requests,
            }
        )
        (out / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        print("poll", json.dumps(state), flush=True)
        if job.status in {"SUCCESS", "FAILED", "CANCELLED", "TIMEOUT_EXCEEDED"}:
            break
        if time.time() - started > args.timeout_seconds:
            print("timeout", flush=True)
            return 2
        time.sleep(args.poll_seconds)
    outputs = []
    if job.outputs:
        for item in job.outputs:
            outputs.append(item.model_dump() if hasattr(item, "model_dump") else item)
    elif job.output_file:
        response = client.files.download(file_id=job.output_file)
        text = response.read().decode("utf-8") if hasattr(response, "read") else response.content.decode("utf-8")
        outputs = [json.loads(line) for line in text.splitlines() if line.strip()]
    (out / "outputs.json").write_text(json.dumps(outputs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    state.update(
        {
            "elapsed_seconds": round(time.time() - started, 2),
            "output_file": job.output_file,
            "error_file": job.error_file,
            "outputs": len(outputs),
        }
    )
    (out / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(state, ensure_ascii=False, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
