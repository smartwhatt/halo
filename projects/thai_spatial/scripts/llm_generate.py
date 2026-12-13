"""Run LLM-assisted synthesis through the approved inference providers.

Tasks: `reasoning` (rewrite deterministic Thai traces), `verification` (optional
independent LLM check), `question_variation` (extra Thai phrasings, re-verified
before use). Requests are resumable through a content hash, the batch stops at a
hard request budget, and no secret is printed or written.

Examples:
    python -m scripts.llm_generate --task reasoning --qa data_store/qa.jsonl \
        --scenes data_store/scenes.jsonl --config configs/data/llm.yaml \
        --provider openrouter --model <model-id> --output data_store/llm/reasoning.jsonl --limit 20
    python -m scripts.llm_generate --task reasoning ... --apply --output-qa data_store/qa_llm.jsonl
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from thai_spatial.config import ConfigError, load_config
from thai_spatial.llm.client import LLMConfig, LLMError, OpenAICompatibleLLM
from thai_spatial.llm.prompts import PROMPT_VERSION, REQUEST_BUILDERS, PromptBundle
from thai_spatial.schemas import (
    LlmInfo,
    QARecord,
    SceneGraph,
    read_jsonl,
    write_jsonl,
)

#: Abort a batch after this many consecutive provider failures; a bad key/model
#: should stop the run, not burn the request budget.
MAX_CONSECUTIVE_FAILURES = 5


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_task_config(
    config_path: Path, provider: str | None, model: str | None, overrides: dict[str, Any]
) -> LLMConfig:
    """Merge the task's provider/model settings into one client config.

    The provider entry supplies the base URL and key variable; the task entry
    supplies sampling; CLI values win over both.
    """
    config = load_config(config_path)
    tasks = config.get("tasks") or {}
    if not isinstance(tasks, Mapping) or not tasks:
        raise ConfigError(f"{config_path} holds no tasks mapping")
    task_name = overrides.pop("task")
    if task_name not in tasks:
        raise ConfigError(f"task {task_name!r} is not declared in {config_path}")
    task = dict(tasks[task_name])
    providers = config.get("providers") or {}
    chosen_provider = provider or task.get("provider")
    if chosen_provider not in providers:
        raise ConfigError(f"provider {chosen_provider!r} is not declared under providers in {config_path}")
    provider_settings = dict(providers[chosen_provider])
    merged: dict[str, Any] = {
        "provider": chosen_provider,
        "model": model or task.get("model") or "",
        "base_url": provider_settings.get("base_url"),
        "api_key_env": provider_settings.get("api_key_env"),
    }
    for key in (
        "temperature",
        "max_tokens",
        "timeout_seconds",
        "max_retries",
        "backoff_base_seconds",
        "headers",
        "params",
        "max_requests",
        "max_tokens_budget",
    ):
        if key in task:
            merged[key] = task[key]
        if key in overrides and overrides[key] is not None:
            merged[key] = overrides[key]
    merged["headers"] = tuple(tuple(header) for header in merged.get("headers") or ())
    return LLMConfig.from_mapping(merged)


def load_context(
    qa_path: Path, scenes_path: Path | None, limit: int | None
) -> list[tuple[QARecord, SceneGraph | None]]:
    """Load QA records and join scene graphs by image id."""
    scenes: dict[str, SceneGraph] = {}
    if scenes_path is not None:
        scenes = {scene.image_id: scene for scene in read_jsonl(scenes_path, SceneGraph)}
    rows = list(read_jsonl(qa_path, QARecord))
    if limit is not None:
        rows = rows[:limit]
    return [(record, scenes.get(record.image_id)) for record in rows]


def loaded_request_keys(output_path: Path) -> set[str]:
    """Read completed request hashes from an existing synthesis log (resume)."""
    if not output_path.exists():
        return set()
    completed: set[str] = set()
    with output_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if row.get("request_key") and row.get("response"):
                completed.add(row["request_key"])
    return completed


def pending_bundles(
    context: Iterable[tuple[QARecord, SceneGraph | None]],
    task: str,
    completed: set[str],
    prompt_dir: Path | None,
) -> list[tuple[QARecord, PromptBundle]]:
    """Build requests, dropping ones already completed for the same prompt version."""
    builder = REQUEST_BUILDERS[task]
    pending: list[tuple[QARecord, PromptBundle]] = []
    for record, scene in context:
        bundle = builder(record, scene, prompt_dir=prompt_dir)
        if bundle.request_key not in completed:
            pending.append((record, bundle))
    return pending


def _append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def _response_row(
    record: QARecord, task: str, bundle: PromptBundle, config: LLMConfig, *, response=None, error: str | None = None
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "qa_id": record.qa_id,
        "task": task,
        "request_key": bundle.request_key,
        "prompt_version": bundle.prompt_version,
        "provider": config.provider,
        "model": response.model if response is not None else config.model,
        "created_at": utc_now(),
        "error": error,
        "response": None,
        "usage": None,
    }
    if response is not None:
        row["response"] = response.text
        row["usage"] = dataclasses.asdict(response.usage)
    return row


def apply_reasoning(qa_path: Path, responses_path: Path, output_path: Path) -> int:
    """Write a QA file whose reasoning_th is the completed LLM trace, with provenance.

    Only records with a non-empty response are rewritten; every other record keeps
    its deterministic trace. Returns the number of rewritten records.
    """
    responses: dict[str, dict[str, Any]] = {}
    if responses_path.exists():
        with responses_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                if row.get("response"):
                    responses[row["qa_id"]] = row
    records = list(read_jsonl(qa_path, QARecord))
    updated = 0
    for index, record in enumerate(records):
        row = responses.get(record.qa_id)
        if row is None:
            continue
        generation = dataclasses.replace(
            record.generation,
            method="llm_assisted",
            prompt_version=str(row.get("prompt_version") or PROMPT_VERSION),
            llm=LlmInfo(
                provider=str(row.get("provider") or ""),
                model=str(row.get("model") or ""),
                revision=str(row.get("model") or ""),
            ),
        )
        records[index] = dataclasses.replace(record, reasoning_th=row["response"], generation=generation)
        updated += 1
    write_jsonl(output_path, records)
    return updated


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=sorted(REQUEST_BUILDERS))
    parser.add_argument("--qa", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/data/llm.yaml"))
    parser.add_argument("--prompt-dir", type=Path, default=None)
    parser.add_argument("--provider", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-requests", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="skip request hashes already in --output")
    parser.add_argument("--dry-run", action="store_true", help="print the request count and exit")
    parser.add_argument("--apply", action="store_true", help="write --output-qa with the LLM reasoning merged in")
    parser.add_argument("--output-qa", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.apply and args.output_qa is None:
        raise SystemExit("--apply needs --output-qa")
    overrides = {
        "task": args.task,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "max_requests": args.max_requests,
    }
    config = load_task_config(args.config, args.provider, args.model, overrides)
    context = load_context(args.qa, args.scenes, args.limit)
    completed = loaded_request_keys(args.output) if args.resume else set()
    pending = pending_bundles(context, args.task, completed, args.prompt_dir)
    print(
        f"task={args.task} provider={config.provider} model={config.model} "
        f"records={len(context)} pending={len(pending)} skipped={len(context) - len(pending)}"
    )
    if args.dry_run:
        print(f"dry run: would send {len(pending)} request(s); no network call, no key read")
        return 0
    client = OpenAICompatibleLLM(config)
    completed_count = 0
    failures = 0
    consecutive = 0
    for record, bundle in pending:
        try:
            response = client.chat(bundle.messages)
        except LLMError as error:
            if error.code == "budget":
                print(f"stopping: {error.detail}", file=sys.stderr)
                break
            _append_row(args.output, _response_row(record, args.task, bundle, config, error=error.code))
            failures += 1
            consecutive += 1
            print(f"error {record.qa_id}: {error.code}: {error.detail}", file=sys.stderr)
            if consecutive >= MAX_CONSECUTIVE_FAILURES or error.code in ("http_401", "http_403", "http_404"):
                print("stopping: provider refused the request; check the key/model", file=sys.stderr)
                break
            continue
        consecutive = 0
        _append_row(args.output, _response_row(record, args.task, bundle, config, response=response))
        completed_count += 1
    print(f"completed={completed_count} failed={failures} requests={client.requests_made} tokens={client.tokens_used}")
    if args.apply:
        rewritten = apply_reasoning(args.qa, args.output, args.output_qa)
        print(f"applied reasoning to {rewritten} QA record(s) at {args.output_qa}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
