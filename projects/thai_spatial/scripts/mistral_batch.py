"""Byte-aware, resumable Mistral Batch API backend for generation pipelines."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from thai_spatial.vlm.prompts import generation_request, load_constitution

MAX_IMAGES_PER_SHARD = 500
MAX_JSONL_BYTES = 400_000_000


def content_text(content: object) -> str:
    """Extract the final text block from a Mistral/GLM content list."""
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


def load_env(path: Path) -> None:
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def _sdk():
    from mistralai.client import Mistral
    from mistralai.client.models.file import File

    return Mistral, File


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _data_url(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _image_path(row: dict[str, Any], data_root: Path) -> Path:
    image = row.get("image") or row
    storage = str((image.get("content") or {}).get("storage_path") or "")
    return data_root / storage


def _image_url(row: dict[str, Any], field: str | None) -> str | None:
    if not field:
        return None
    for source in (row, row.get("image") or {}):
        value: Any = source
        for part in field.split("."):
            if not isinstance(value, dict):
                value = None
                break
            value = value.get(part)
        if value:
            return str(value)
    return None


def build_generation_request(
    row: dict[str, Any],
    *,
    config: dict[str, Any],
    constitution: str,
    data_root: Path,
    model: str,
    image_url_field: str | None = None,
) -> dict[str, Any]:
    image = row.get("image") or row
    path = _image_path(row, data_root)
    remote = _image_url(row, image_url_field)
    request = generation_request(
        image_id=str(image["image_id"]),
        image_path=str(path),
        model=model,
        constitution=constitution,
        candidates_per_tier=int(config.get("candidates_per_tier", 1)),
        max_tokens=12000,
    )
    result: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": request.system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": request.user_prompt},
                    {"type": "image_url", "image_url": {"url": remote or _data_url(path)}},
                ],
            },
        ],
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
        "response_format": {"type": "json_object"},
    }
    if model.startswith("zai-glm"):
        result["reasoning_effort"] = "low"
    return result


def prepare(args: argparse.Namespace) -> int:
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "batch_state.json"
    if state_path.exists() and not args.force:
        raise SystemExit(f"{state_path} exists; use --force to rebuild")
    settings = yaml.safe_load(args.config.read_text())["vlm"] if args.config.is_file() else {}
    model = args.model or settings.get("generation_model") or "mistral-large-2512"
    if args.request_jsonl:
        rows = _read_jsonl(args.request_jsonl)
        prepared = [{"custom_id": row.get("custom_id", str(i)), "body": row["body"]} for i, row in enumerate(rows)]
    else:
        constitution = load_constitution(Path(str(settings["constitution"])))
        rows = _read_jsonl(args.pilot_file)
        if args.limit is not None:
            rows = rows[: args.limit]
        prepared = []
        for index, row in enumerate(rows):
            prepared.append(
                {
                    "custom_id": str(index),
                    "body": build_generation_request(
                        row,
                        config=settings,
                        constitution=constitution,
                        data_root=args.data_root,
                        model=model,
                        image_url_field=args.image_url_field,
                    ),
                }
            )
    shards = []
    current: list[dict[str, Any]] = []
    current_bytes = 0
    for item in prepared:
        line_bytes = len((json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8"))
        if current and (len(current) >= args.images_per_shard or current_bytes + line_bytes > args.max_jsonl_bytes):
            shards.append(current)
            current, current_bytes = [], 0
        current.append(item)
        current_bytes += line_bytes
    if current:
        shards.append(current)
    shard_state = []
    for index, shard in enumerate(shards):
        path = out / f"shard-{index:03d}-requests.jsonl"
        _write_jsonl(path, shard)
        fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
        shard_state.append(
            {
                "shard": index,
                "request_file": str(path),
                "fingerprint": fingerprint,
                "requests": len(shard),
                "bytes": path.stat().st_size,
                "input_file_id": None,
                "job_id": None,
                "output_file_id": None,
                "error_file_id": None,
                "status": "prepared",
                "succeeded": 0,
                "failed": 0,
                "retry_file": None,
            }
        )
    state = {"role": args.role, "model": model, "endpoint": "/v1/chat/completions", "shards": shard_state}
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "shards": len(shards),
                "requests": sum(s["requests"] for s in shard_state),
                "bytes": sum(s["bytes"] for s in shard_state),
            },
            indent=1,
        )
    )
    return 0


def _save(state_path: Path, state: dict[str, Any]) -> None:
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def submit(args: argparse.Namespace) -> int:
    Mistral, File = _sdk()
    state_path = args.out_dir / "batch_state.json"
    state = json.loads(state_path.read_text())
    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
    for shard in state["shards"]:
        if shard["job_id"]:
            continue
        request_file = Path(shard["request_file"])
        uploaded = client.files.upload(
            file=File(fileName=request_file.name, content=request_file.read_bytes()), purpose="batch"
        )
        shard["input_file_id"] = uploaded.id
        job = client.batch.jobs.create(
            endpoint=state["endpoint"],
            model=state["model"],
            input_files=[uploaded.id],
            metadata={"role": state["role"], "shard": str(shard["shard"])},
        )
        shard["job_id"] = job.id
        shard["status"] = job.status
        _save(state_path, state)
        print(
            "submitted",
            json.dumps({"shard": shard["shard"], "job_id": job.id, "input_file_id": uploaded.id}),
            flush=True,
        )
    return 0


def poll(args: argparse.Namespace) -> int:
    Mistral, _ = _sdk()
    state_path = args.out_dir / "batch_state.json"
    state = json.loads(state_path.read_text())
    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
    for shard in state["shards"]:
        if not shard["job_id"] or shard["status"] in {"SUCCESS", "FAILED", "CANCELLED", "TIMEOUT_EXCEEDED"}:
            continue
        job = client.batch.jobs.get(job_id=shard["job_id"], inline=False)
        shard.update(
            {
                "status": job.status,
                "total": job.total_requests,
                "completed": job.completed_requests,
                "succeeded": job.succeeded_requests,
                "failed": job.failed_requests,
                "output_file_id": job.output_file,
                "error_file_id": job.error_file,
            }
        )
        if job.status == "SUCCESS" and job.output_file:
            response = client.files.download(file_id=job.output_file)
            content = response.read() if hasattr(response, "read") else response.content
            output_path = args.out_dir / f"shard-{shard['shard']:03d}-outputs.jsonl"
            output_path.write_bytes(content)
            shard["output_path"] = str(output_path)
            shard["status"] = "SUCCESS"
            lines = [json.loads(line) for line in content.decode("utf-8").splitlines() if line.strip()]
            shard["output_lines"] = len(lines)
            shard["cost_usd"] = round(_estimate_cost(lines, args.price_input, args.price_output), 6)
        elif job.status in {"FAILED", "CANCELLED", "TIMEOUT_EXCEEDED"}:
            shard["status"] = job.status
        _save(state_path, state)
        print(
            "poll",
            json.dumps(
                {
                    "shard": shard["shard"],
                    "status": shard["status"],
                    "completed": shard.get("completed"),
                    "failed": shard.get("failed"),
                }
            ),
            flush=True,
        )
    total_cost = sum(float(shard.get("cost_usd") or 0.0) for shard in state["shards"])
    _save(state_path, state)
    print(json.dumps({"estimated_cost_usd": round(total_cost, 4)}, indent=1))
    return 0 if args.max_cost_usd <= 0 or total_cost <= args.max_cost_usd else 3


def _estimate_cost(lines: list[dict[str, Any]], price_in: float, price_out: float) -> float:
    total = 0.0
    for line in lines:
        usage = ((line.get("response") or {}).get("body") or {}).get("usage") or {}
        total += float(usage.get("prompt_tokens") or 0) / 1_000_000 * price_in
        total += float(usage.get("completion_tokens") or 0) / 1_000_000 * price_out
    return total


def status(args: argparse.Namespace) -> int:
    state = json.loads((args.out_dir / "batch_state.json").read_text())
    print(
        json.dumps(
            {
                s["shard"]: {
                    k: s.get(k)
                    for k in ("status", "requests", "completed", "succeeded", "failed", "job_id", "output_file_id")
                }
                for s in state["shards"]
            },
            indent=1,
        )
    )
    return 0


def retry(args: argparse.Namespace) -> int:
    """Build retry shards containing only failed/missing batch responses."""
    state_path = args.out_dir / "batch_state.json"
    state = json.loads(state_path.read_text())
    appended = 0
    for shard in list(state["shards"]):
        output_path = Path(shard.get("output_path") or "")
        if not output_path.is_file():
            continue
        original = {str(row["custom_id"]): row for row in _read_jsonl(Path(shard["request_file"]))}
        failed = []
        for line in _read_jsonl(output_path):
            response = line.get("response")
            error = line.get("error")
            if not response or error:
                custom_id = str(line.get("custom_id"))
                if custom_id in original:
                    failed.append(original[custom_id])
        if not failed:
            continue
        index = len(state["shards"])
        path = args.out_dir / f"retry-{index:03d}-requests.jsonl"
        _write_jsonl(path, failed)
        state["shards"].append(
            {
                "shard": index,
                "request_file": str(path),
                "fingerprint": hashlib.sha256(path.read_bytes()).hexdigest(),
                "requests": len(failed),
                "bytes": path.stat().st_size,
                "input_file_id": None,
                "job_id": None,
                "output_file_id": None,
                "error_file_id": None,
                "status": "prepared",
                "succeeded": 0,
                "failed": 0,
                "retry_of": shard["shard"],
            }
        )
        appended += 1
    _save(state_path, state)
    print(json.dumps({"retry_shards_added": appended}, indent=1))
    return 0


def watch(args: argparse.Namespace) -> int:
    """Poll until all jobs are terminal or the overall timeout expires."""
    deadline = time.time() + args.timeout_seconds
    while time.time() < deadline:
        code = poll(args)
        state = json.loads((args.out_dir / "batch_state.json").read_text())
        if all(s.get("status") in {"SUCCESS", "FAILED", "CANCELLED", "TIMEOUT_EXCEEDED"} for s in state["shards"]):
            return code
        time.sleep(args.interval_seconds)
    return 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--config", type=Path, default=Path("configs/data/vlm_generation.yaml"))
    p.add_argument("--pilot-file", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--model", default=None)
    p.add_argument("--role", default="generation")
    p.add_argument("--image-url-field", help="dot path to a remote image URL in each row; omit for base64")
    p.add_argument("--request-jsonl", type=Path)
    p.add_argument("--images-per-shard", type=int, default=MAX_IMAGES_PER_SHARD)
    p.add_argument("--max-jsonl-bytes", type=int, default=MAX_JSONL_BYTES)
    p.add_argument("--limit", type=int)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=prepare)
    p = sub.add_parser("submit")
    p.set_defaults(func=submit)
    p = sub.add_parser("poll")
    p.add_argument("--price-input", type=float, default=0.0)
    p.add_argument("--price-output", type=float, default=0.0)
    p.add_argument("--max-cost-usd", type=float, default=0.0)
    p.set_defaults(func=poll)
    p = sub.add_parser("retry")
    p.set_defaults(func=retry)
    p = sub.add_parser("status")
    p.set_defaults(func=status)
    p = sub.add_parser("watch")
    p.add_argument("--price-input", type=float, default=0.0)
    p.add_argument("--price-output", type=float, default=0.0)
    p.add_argument("--max-cost-usd", type=float, default=0.0)
    p.add_argument("--timeout-seconds", type=int, default=86400)
    p.add_argument("--interval-seconds", type=int, default=30)
    p.set_defaults(func=watch)
    args = parser.parse_args()
    load_env(Path(".secrets/vlm.env"))
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
