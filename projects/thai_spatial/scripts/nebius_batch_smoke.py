"""Two-image Nebius Token Factory vision smoke test for the batch inference path.

Builds two vision requests from a manifest (`file_url` public images), runs them through
`nebius_batch_client.run_batch` (Data Lab batch route first, legacy OpenAI-style route
second), and writes every request, state file and output under `--out-dir`.

The platform can refuse batch creation for an account (HTTP 403 on both routes). In that
case the smoke still validates the vision model end to end on the real-time endpoint and
records the exact refusal, so the run is evidence of what works and what is blocked. The
process exits 0 when a batch produced outputs, 3 when only the real-time fallback did.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.nebius_batch_client import (
    DEFAULT_ENV_FILE,
    DEFAULT_VISION_MODEL,
    BatchUnavailableError,
    NebiusApiError,
    NebiusBatchClient,
    manifest_vision_rows,
    read_jsonl,
    resolve_api_key,
    run_batch,
    summarize_records,
    write_jsonl,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = Path("data/vlm_pilot/dev5.jsonl")
DEFAULT_OUT_DIR = Path("data/batch_smoke_nebius")
#: Vision models that reason before answering (Nemotron 3.5 Super VL) spend most of the
#: budget on hidden reasoning, so the smoke gives the real-time fallback room to finish.
DEFAULT_SMOKE_MAX_TOKENS = 1200
DEFAULT_PROMPT = (
    "Describe the main subject of this photo in one short sentence, then name two visible "
    "objects with their approximate image positions (left/center/right)."
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(DEFAULT_MANIFEST))
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--model", default=DEFAULT_VISION_MODEL)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--out-dir", type=Path, default=Path(DEFAULT_OUT_DIR))
    parser.add_argument("--route", choices=("auto", "datalab", "openai"), default="auto")
    parser.add_argument("--image-mode", choices=("url", "base64"), default="url")
    parser.add_argument("--image-url-field", default="file_url")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_SMOKE_MAX_TOKENS)
    parser.add_argument("--completion-window", default="12h")
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    parser.add_argument("--timeout-seconds", type=float, default=3600.0)
    parser.add_argument(
        "--fallback-realtime",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="when batch creation is refused, still run the two images on /v1/chat/completions",
    )
    parser.add_argument("--env-file", type=Path, default=Path(DEFAULT_ENV_FILE))
    return parser.parse_args(argv)


def resolve_path(path: Path) -> Path:
    """Resolve a CLI path against the project root so the smoke runs from any directory."""
    return path if path.is_absolute() else PROJECT_ROOT / path


def realtime_vision(
    client: NebiusBatchClient,
    rows: list[dict[str, Any]],
    *,
    model: str,
    max_tokens: int,
) -> dict[str, Any]:
    """Run each vision row once on the real-time chat endpoint and record the answer."""
    outputs: list[dict[str, Any]] = []
    started_at = time.time()
    for row in rows:
        request_started = time.time()
        record: dict[str, Any] = {"custom_id": row["custom_id"]}
        try:
            response = client.chat_completion(model, row["messages"], max_tokens=max_tokens)
        except NebiusApiError as error:
            record.update({"status": error.status, "error": str(error)})
        else:
            choice = (response.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            record.update(
                {
                    "status": 200,
                    "content": message.get("content"),
                    "reasoning_content": message.get("reasoning_content"),
                    "finish_reason": choice.get("finish_reason"),
                    "usage": response.get("usage"),
                }
            )
        record["elapsed_seconds"] = round(time.time() - request_started, 2)
        outputs.append(record)
        print(
            f"[realtime] {record['custom_id']}: status={record.get('status')} "
            f"finish={record.get('finish_reason')} elapsed={record['elapsed_seconds']}s "
            f"content={json.dumps(record.get('content'), ensure_ascii=False)[:220]}",
            flush=True,
        )
        if record.get("error"):
            print(f"[realtime] error: {record['error']}", flush=True)
    return {
        "attempted": True,
        "model": model,
        "elapsed_seconds": round(time.time() - started_at, 2),
        "outputs": outputs,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    started_at = time.time()
    started_iso = datetime.now(UTC).isoformat(timespec="seconds")
    manifest = resolve_path(args.manifest)
    out_dir = resolve_path(args.out_dir)
    data_root = resolve_path(args.data_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = NebiusBatchClient(resolve_api_key(env_file=resolve_path(args.env_file)))

    manifest_rows = read_jsonl(manifest)
    rows = manifest_vision_rows(
        manifest_rows,
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        image_mode=args.image_mode,
        image_url_field=args.image_url_field,
        data_root=data_root,
        limit=args.limit,
    )
    if not rows:
        raise SystemExit(f"no manifest rows in {manifest}")
    write_jsonl(out_dir / "requests.jsonl", rows)
    print(
        json.dumps(
            {
                "manifest": str(manifest),
                "rows": [row["custom_id"] for row in rows],
                "model": args.model,
                "out_dir": str(out_dir),
            },
            indent=1,
        ),
        flush=True,
    )

    events: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "started_at": started_iso,
        "manifest": str(manifest),
        "model": args.model,
        "route_requested": args.route,
        "completion_window": args.completion_window,
        "artifacts_note": (
            "input datasets and uploaded batch files are kept on the account as evidence; ids are in this report"
        ),
        "rows": [
            {
                "custom_id": row["custom_id"],
                "image": row["messages"][0]["content"][1]["image_url"]["url"],
                "max_tokens": row["max_tokens"],
            }
            for row in rows
        ],
        "batch": {"attempted": True, "status": "unknown", "attempts": [], "artifacts": [], "records": []},
        "realtime_fallback": {"attempted": False},
        "events": events,
    }

    batch_failed_status: int | None = None
    try:
        state = run_batch(
            client,
            rows,
            model=args.model,
            route=args.route,
            completion_window=args.completion_window,
            poll_seconds=args.poll_seconds,
            timeout_seconds=args.timeout_seconds,
            on_event=lambda event: _record_event(events, event),
        )
    except BatchUnavailableError as error:
        batch_failed_status = 403
        report["batch"] = {
            "attempted": True,
            "status": "unavailable",
            "attempts": error.attempts,
            "records": [],
        }
        print(f"[batch] BLOCKED: {error}", flush=True)
        for attempt in error.attempts:
            print(
                f"[batch] route={attempt['route']} status={attempt.get('status')} detail={attempt.get('detail')}",
                flush=True,
            )
    except (NebiusApiError, TimeoutError) as error:
        batch_failed_status = 1
        report["batch"] = {"attempted": True, "status": "error", "error": str(error), "records": []}
        print(f"[batch] FAILED: {error}", flush=True)
    else:
        report["batch"] = {**state, "attempted": True}
        write_jsonl(out_dir / "batch_outputs.jsonl", state["records"])
        summary = summarize_records(state["records"])
        print(
            f"[batch] status={state['status']} route={state['route']} records={len(state['records'])} "
            f"finished_at={state.get('finished_at')}",
            flush=True,
        )
        for line in summary:
            print(
                f"[batch] {line['custom_id']}: {json.dumps(line['answer'], ensure_ascii=False)[:300]}",
                flush=True,
            )

    if report["batch"]["status"] != "succeeded" and args.fallback_realtime:
        report["realtime_fallback"] = realtime_vision(client, rows, model=args.model, max_tokens=args.max_tokens)
        write_jsonl(out_dir / "realtime_outputs.jsonl", report["realtime_fallback"]["outputs"])
    elif report["batch"]["status"] == "succeeded":
        report["realtime_fallback"] = {"attempted": False, "reason": "batch succeeded"}

    batch_ok = report["batch"]["status"] == "succeeded" and bool(report["batch"].get("records"))
    realtime_ok = any(output.get("content") for output in report["realtime_fallback"].get("outputs") or [])
    if batch_ok:
        verdict = "batch_ok"
        exit_code = 0
    elif realtime_ok:
        verdict = "batch_blocked_realtime_ok"
        exit_code = 3
    else:
        verdict = "failed"
        exit_code = 1
    report.update(
        {
            "verdict": verdict,
            "batch_failed_status": batch_failed_status,
            "elapsed_seconds": round(time.time() - started_at, 2),
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    )
    report["reproduce"] = reproduce_command(args)
    (out_dir / "smoke_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "verdict": verdict,
                "batch_status": report["batch"]["status"],
                "batch_attempts": report["batch"].get("attempts"),
                "realtime_outputs": [
                    {
                        "custom_id": output.get("custom_id"),
                        "content": output.get("content"),
                        "finish_reason": output.get("finish_reason"),
                        "elapsed_seconds": output.get("elapsed_seconds"),
                    }
                    for output in report["realtime_fallback"].get("outputs") or []
                ],
                "out_dir": str(out_dir),
                "report": str(out_dir / "smoke_report.json"),
                "elapsed_seconds": report["elapsed_seconds"],
                "reproduce": report["reproduce"],
            },
            indent=1,
            ensure_ascii=False,
        ),
        flush=True,
    )
    return exit_code


def _record_event(events: list[dict[str, Any]], event: dict[str, Any]) -> None:
    events.append(event)
    print("[batch] " + json.dumps(event, ensure_ascii=False), flush=True)


def reproduce_command(args: argparse.Namespace) -> str:
    """Exact command that re-runs this smoke from the project root."""
    parts = [
        "env/bin/python scripts/nebius_batch_smoke.py",
        f"--manifest {args.manifest}",
        f"--limit {args.limit}",
        f"--model {args.model}",
        f"--out-dir {args.out_dir}",
        f"--route {args.route}",
        f"--image-mode {args.image_mode}",
        f"--completion-window {args.completion_window}",
    ]
    return " ".join(parts)


if __name__ == "__main__":
    sys.exit(main())
