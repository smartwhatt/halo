"""Smoke-test the OpenRouter Batch API vision path on real manifest images.

Builds the hybrid pipeline's ground-stage prompt for 2-4 manifest rows, submits one
OpenRouter batch of public image URLs, waits for it, and fails unless every request
returns JSON with at least one object carrying a valid normalized bbox.

Run from the project root:

    python -m scripts.openrouter_batch_smoke --manifest data/vlm_pilot/dev5.jsonl --limit 2
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path
from typing import Any

from scripts.hybrid_grounded import GROUND_PROMPT, bbox_valid, json_from_text
from scripts.openrouter_batch_client import (
    BatchRun,
    OpenRouterBatchClient,
    OpenRouterBatchError,
    build_requests,
    finish_reason,
    load_env,
)

DEFAULT_MANIFEST = Path("data/vlm_pilot/dev5.jsonl")
DEFAULT_MODEL = "google/gemini-4-neon:batch"
DEFAULT_OUT_DIR = Path("data/openrouter_smoke")
MAX_IMAGES = 4


def load_rows(path: Path, limit: int) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"manifest {path} holds no rows")
    return rows[:limit]


def request_format(body: dict[str, Any]) -> dict[str, Any]:
    """The submitted body with the prompt abbreviated, so the report shows the exact shape."""
    messages = json.loads(json.dumps(body["messages"]))
    messages[0]["content"][0]["text"] = messages[0]["content"][0]["text"][:120] + " ..."
    return {**body, "messages": messages}


def assess(run: BatchRun, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    problems: list[str] = []
    images: list[dict[str, Any]] = []
    by_id = {str(row.get("custom_id")): row for row in run.results}
    for index, row in enumerate(rows):
        custom_id = str(index)
        image = row.get("image") or row
        entry: dict[str, Any] = {
            "custom_id": custom_id,
            "image_id": image.get("image_id"),
            "file_url": image.get("file_url"),
            "finish_reason": None,
            "parsed": None,
        }
        result = by_id.get(custom_id)
        if result is None:
            problems.append(f"request {custom_id} has no result row")
            images.append(entry)
            continue
        entry["finish_reason"] = finish_reason(result)
        text = run.texts.get(custom_id, "")
        if result.get("error"):
            problems.append(f"request {custom_id} failed: {json.dumps(result['error'])[:300]}")
        elif not text:
            problems.append(f"request {custom_id} returned no text (finish_reason={entry['finish_reason']})")
        else:
            try:
                payload = json_from_text(text)
            except Exception as error:  # provider text is data: report rather than crash
                problems.append(f"request {custom_id} returned unparsable JSON: {error}")
            else:
                objects = [item for item in payload.get("objects") or [] if isinstance(item, dict)]
                valid = [(item, bbox_valid(item.get("bbox"))) for item in objects]
                valid = [(item, box) for item, box in valid if box is not None]
                entry["parsed"] = {
                    "object_count": len(objects),
                    "valid_bbox_count": len(valid),
                    "objects": [
                        {
                            "id": item.get("id"),
                            "label_en": item.get("label_en"),
                            "label_th": item.get("label_th"),
                            "bbox": box,
                        }
                        for item, box in valid[:3]
                    ],
                }
                if not valid:
                    problems.append(f"request {custom_id} returned no object with a valid bbox")
        images.append(entry)
    counts = run.request_counts
    if counts.get("completed") != counts.get("total"):
        problems.append(f"batch counts are incomplete: {counts}")
    if counts.get("failed"):
        problems.append(f"batch reports {counts['failed']} failed requests")
    return images, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--limit", type=int, default=2, help=f"images to send, 1-{MAX_IMAGES}")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter batch model id")
    parser.add_argument("--provider", default=None, help="optional provider slug to pin, e.g. google-vertex")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-tokens", type=int, default=5000)
    parser.add_argument("--reasoning-effort", default="low", help="low/medium/high; empty disables the hint")
    parser.add_argument("--temperature", type=float, default=None, help="omit unless a provider needs it")
    parser.add_argument(
        "--json-object",
        action="store_true",
        help="send response_format json_object; the Gemini batch path returns empty objects with it",
    )
    parser.add_argument("--poll-interval", type=float, default=10.0)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--max-cost-usd", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true", help="build and print requests without submitting")
    args = parser.parse_args()
    if not 1 <= args.limit <= MAX_IMAGES:
        parser.error(f"--limit must be between 1 and {MAX_IMAGES}")

    load_env()
    rows = load_rows(args.manifest, args.limit)
    requests = build_requests(
        rows,
        model=args.model,
        prompt=GROUND_PROMPT,
        url_field="file_url",
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        json_object=args.json_object,
        reasoning_effort=args.reasoning_effort or None,
    )
    body_format = request_format(requests[0]["body"])
    invoke = [sys.executable, "-m", "scripts.openrouter_batch_smoke", *sys.argv[1:]]
    command = f"cd {Path.cwd()} && " + " ".join(shlex.quote(part) for part in invoke)
    print("request body format:", json.dumps(body_format, ensure_ascii=False), flush=True)
    print("reproduce:", command, flush=True)
    if args.dry_run:
        print(f"dry run: {len(requests)} request(s) built, nothing submitted", flush=True)
        return 0

    client = OpenRouterBatchClient()
    started = time.time()
    try:
        run = client.run(
            requests,
            model=args.model,
            out_dir=args.out_dir,
            name="ground",
            provider=args.provider,
            poll_interval=args.poll_interval,
            timeout=args.timeout,
        )
    except OpenRouterBatchError as error:
        print(f"smoke failed: {error}", flush=True)
        return 1
    images, problems = assess(run, rows)
    if run.cost_usd > args.max_cost_usd:
        problems.append(f"cost ${run.cost_usd:.4f} exceeds --max-cost-usd ${args.max_cost_usd:.2f}")
    report = {
        "status": run.status,
        "model_requested": args.model,
        "model_resolved": run.model,
        "provider": run.provider,
        "batch_id": run.batch_id,
        "elapsed_s": round(run.elapsed_s, 1),
        "request_counts": run.request_counts,
        "usage": run.usage,
        "cost_usd": round(run.cost_usd, 6),
        "image_count": len(rows),
        "generation_config": {
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "reasoning_effort": args.reasoning_effort or None,
            "response_format": "json_object" if args.json_object else None,
        },
        "request_body_format": body_format,
        "images": images,
        "artifacts": {
            "requests": str(args.out_dir / "ground-requests.jsonl"),
            "outputs": str(args.out_dir / "ground-outputs.jsonl"),
            "batch": str(args.out_dir / "ground-batch.json"),
            "report": str(args.out_dir / "report.json"),
        },
        "reproduce": command,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "problems": problems,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    headline_keys = ("status", "batch_id", "model_resolved", "provider", "elapsed_s", "cost_usd")
    print(json.dumps({key: report[key] for key in headline_keys}, ensure_ascii=False), flush=True)
    parsed = [image["parsed"] for image in images]
    print("parsed responses:", json.dumps(parsed, ensure_ascii=False)[:2000], flush=True)
    if problems:
        print("smoke failed:", json.dumps(problems, ensure_ascii=False), flush=True)
        return 1
    print(f"smoke passed in {time.time() - started:.1f}s; report at {args.out_dir / 'report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
