"""Generate image-bearing rollouts from an OpenAI-compatible vision server.

Halo has no image-aware rollout generator, so this tool drives a vLLM OpenAI-compatible server
directly, one ``/v1/chat/completions`` request per sample, with the image as an ``image_url`` data URI
and the Thai question as text. The system message is the evaluation config's prompt, read from its one
home so training and inference cannot drift. Each completion row carries the behaviour-policy stamp that
produced it, and ``--resume`` refuses to append rows generated under a different policy.
"""


from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from thai_spatial.config import content_hash
from thai_spatial.data.export.halo_rows import ExportError, index_images, resolve_data_root, resolve_image_path
from thai_spatial.data.ingest.manifests import resolve_git_sha, write_manifest
from thai_spatial.evaluation.config import load_eval_config
from thai_spatial.paths import CONFIG_DIR
from thai_spatial.schemas import ImageRecord, QARecord, read_jsonl

#: The evaluation config that owns the system prompt; training rows, rollouts and evaluation share it.
DEFAULT_SYSTEM_PROMPT_CONFIG = CONFIG_DIR / "eval" / "eval.yaml"

#: Image file format (as stored on the ImageRecord) -> MIME type of its data URI.
IMAGE_FORMAT_MIME = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "GIF": "image/gif",
    "BMP": "image/bmp",
    "TIFF": "image/tiff",
}

#: Fallbacks when a record's format is missing, keyed by the stored file's suffix.
SUFFIX_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}

#: HTTP statuses worth retrying: rate limits and transient server failures.
RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})

#: The completion row keys: the reward script reads the first three, the stamp keeps the run traceable.
COMPLETION_ROW_KEYS = ("qa_id", "sample_index", "completion", "policy")

#: The prompt version stamped on every row; bump it when the prompt text changes meaning.
DEFAULT_PROMPT_VERSION = "thai-spatial-rollout-v1"

#: The local manifest schema written by ``--manifest-out``.
RUN_MANIFEST_SCHEMA = "rollout_run/1"


class RolloutError(RuntimeError):
    """The server, an input record or the output file made a rollout impossible."""


@dataclass(frozen=True)
class SamplingConfig:
    """The sampling and transport knobs of one generation run."""

    model: str
    model_revision: str | None = None
    temperature: float = 1.0
    top_p: float = 1.0
    max_tokens: int = 1024
    seed: int = 0
    num_samples: int = 4
    request_timeout: float = 120.0
    max_retries: int = 5
    retry_base_delay: float = 1.0

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise RolloutError("model must be a non-empty server model id")
        if self.model_revision is not None and not isinstance(self.model_revision, str):
            raise RolloutError("model_revision must be a string when given")
        if self.model_revision is not None and not self.model_revision.strip():
            raise RolloutError("model_revision must be a non-empty revision when given")
        if self.num_samples < 1:
            raise RolloutError(f"num_samples must be at least 1, got {self.num_samples}")
        if self.temperature < 0.0:
            raise RolloutError(f"temperature must be non-negative, got {self.temperature}")
        if not 0.0 < self.top_p <= 1.0:
            raise RolloutError(f"top_p must lie in (0, 1], got {self.top_p}")
        if self.max_tokens < 1:
            raise RolloutError(f"max_tokens must be at least 1, got {self.max_tokens}")
        if self.request_timeout <= 0:
            raise RolloutError(f"request_timeout must be positive, got {self.request_timeout}")
        if self.max_retries < 0 or self.retry_base_delay < 0:
            raise RolloutError("max_retries and retry_base_delay must be non-negative")


@dataclass
class GenerationSummary:
    """What one run asked for, completed, skipped on resume, and spent."""

    requested: int = 0
    completed: int = 0
    skipped: int = 0
    errors: int = 0
    interrupted: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: list[float] = field(default_factory=list)
    error_messages: list[str] = field(default_factory=list)

    def add_latency(self, milliseconds: float) -> None:
        self.latency_ms.append(milliseconds)

    def to_dict(self) -> dict[str, Any]:
        latencies = sorted(self.latency_ms)
        return {
            "requested": self.requested,
            "completed": self.completed,
            "skipped": self.skipped,
            "errors": self.errors,
            "interrupted": self.interrupted,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "requests": len(latencies),
            "latency_ms_p50": _percentile(latencies, 0.50),
            "latency_ms_p95": _percentile(latencies, 0.95),
            "error_messages": self.error_messages,
        }


def policy_stamp(sampling: SamplingConfig, system_prompt: str, prompt_version: str) -> dict[str, Any]:
    """The behaviour-policy stamp every completion row of one run carries.

    It names the model (and its revision when known), every sampling knob and the prompt by version
    and content hash, so a completion can never be scored against a policy that did not produce it.
    """
    if not isinstance(prompt_version, str) or not prompt_version.strip():
        raise RolloutError("prompt_version must be a non-empty string")
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise RolloutError("the system prompt must be a non-empty string")
    return {
        "model": sampling.model,
        "model_revision": sampling.model_revision,
        "seed": sampling.seed,
        "temperature": sampling.temperature,
        "top_p": sampling.top_p,
        "max_tokens": sampling.max_tokens,
        "num_samples": sampling.num_samples,
        "prompt_version": prompt_version,
        "prompt_sha256": content_hash({"prompt_version": prompt_version, "system_prompt": system_prompt}),
        "system_prompt_sha256": content_hash(system_prompt),
    }


def image_data_uri(path: str | Path, image_format: str | None = None) -> str:
    """Base64 data URI of an image file, its MIME type taken from the stored format, else the suffix."""
    target = Path(path)
    mime = IMAGE_FORMAT_MIME.get((image_format or "").upper()) or SUFFIX_MIME.get(target.suffix.lower())
    if mime is None:
        raise RolloutError(
            f"cannot infer the MIME type of {target} (format {image_format!r}); the ImageRecord's content.format "
            "or a known image suffix is needed to honour the image format"
        )
    encoded = base64.b64encode(target.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def build_chat_request(
    *,
    sampling: SamplingConfig,
    system_prompt: str,
    question: str,
    image_url: str,
    sample_index: int,
) -> dict[str, Any]:
    """The ``/v1/chat/completions`` body: a system turn and ONE user turn carrying the image and question."""
    if not question.strip():
        raise RolloutError("the question text is empty")
    return {
        "model": sampling.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": question},
                ],
            },
        ],
        "temperature": sampling.temperature,
        "top_p": sampling.top_p,
        "max_tokens": sampling.max_tokens,
        "seed": sampling.seed + sample_index,
    }


def request_completion(
    *,
    base_url: str,
    payload: dict[str, Any],
    api_key: str | None,
    sampling: SamplingConfig,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[str, dict[str, int]]:
    """POST one chat request and return ``(completion, usage)``, retrying retryable failures with backoff.

    The API key travels in the ``Authorization`` header only; no error message repeats it.
    """
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    attempt = 0
    while True:
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=sampling.request_timeout) as response:
                return _parse_response(response.read())
        except urllib.error.HTTPError as exc:
            detail = _http_error_detail(exc)
            if exc.code in RETRYABLE_STATUSES and attempt < sampling.max_retries:
                sleep(sampling.retry_base_delay * (2**attempt))
                attempt += 1
                continue
            raise RolloutError(f"{url} answered HTTP {exc.code}: {detail}") from exc
        except OSError as exc:
            if attempt < sampling.max_retries:
                sleep(sampling.retry_base_delay * (2**attempt))
                attempt += 1
                continue
            raise RolloutError(f"{url} could not be reached after {attempt + 1} attempts: {exc}") from exc


def generate_rollouts(
    *,
    base_url: str,
    qa: Sequence[QARecord],
    images: Sequence[ImageRecord],
    output: str | Path,
    system_prompt: str,
    sampling: SamplingConfig,
    concurrency: int = 8,
    limit: int | None = None,
    resume: bool = False,
    data_root: str | Path | None = None,
    check_image_paths: bool = True,
    api_key: str | None = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    manifest_out: str | Path | None = None,
) -> GenerationSummary:
    """Generate ``num_samples`` completions per QA record and append them to ``output``.

    Jobs are grouped per QA record and numbered ``0..num_samples-1``; a resumed run skips the keys
    already in ``output`` and requests only the rest. Every completed row is written and fsynced by the
    main thread as it arrives, so an interrupted run leaves a valid prefix that ``--resume`` continues.
    Each row carries this run's behaviour-policy stamp, a resumed file must match that stamp row for
    row, and ``manifest_out`` records the git revision, server identity and policy beside the rows.
    Server errors are counted and reported rather than raised; a malformed file raises `RolloutError`.
    """
    if concurrency < 1:
        raise RolloutError(f"concurrency must be at least 1, got {concurrency}")
    policy = policy_stamp(sampling, system_prompt, prompt_version)
    image_index = index_images(list(images))
    root = resolve_data_root(data_root)
    records = sorted(qa, key=lambda record: record.qa_id)
    if limit is not None:
        if limit < 1:
            raise RolloutError(f"limit must be at least 1, got {limit}")
        records = records[:limit]
    output_path = Path(output)
    manifest_path = Path(manifest_out) if manifest_out is not None else None
    done = _read_existing_keys(output_path, resume=resume, expected_policy=policy)
    summary = GenerationSummary(skipped=len(done))
    jobs = [
        (record, sample_index)
        for record in records
        for sample_index in range(sampling.num_samples)
        if (record.qa_id, sample_index) not in done
    ]
    summary.requested = len(jobs)
    for record in records:
        image = image_index.get(record.image_id)
        if image is None:
            raise RolloutError(f"QA record {record.qa_id} names image {record.image_id}, absent from the image input")
        resolve_image_path(image, root, check_exists=check_image_paths)
    run_manifest = _run_manifest(base_url, sampling, policy, output_path, manifest_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not jobs:
        _write_run_manifest(manifest_path, run_manifest, summary)
        return summary
    needed = {record.qa_id for record, _ in jobs}
    uris = {
        record.qa_id: image_data_uri(
            resolve_image_path(image_index[record.image_id], root, check_exists=check_image_paths),
            image_index[record.image_id].content.format,
        )
        for record in records
        if record.qa_id in needed
    }
    executor = ThreadPoolExecutor(max_workers=concurrency)
    pending: dict[Future[tuple[dict[str, Any], dict[str, int], float]], tuple[str, int]] = {}
    try:
        with output_path.open("a", encoding="utf-8") as handle:
            for record, sample_index in jobs:
                pending[
                    executor.submit(
                        _generate_one,
                        base_url=base_url,
                        sampling=sampling,
                        system_prompt=system_prompt,
                        question=record.question_th,
                        image_url=uris[record.qa_id],
                        qa_id=record.qa_id,
                        sample_index=sample_index,
                        api_key=api_key,
                        policy=policy,
                    )
                ] = (record.qa_id, sample_index)
            for future in as_completed(pending):
                qa_id, sample_index = pending[future]
                try:
                    row, usage, latency = future.result()
                except RolloutError as exc:
                    summary.errors += 1
                    summary.error_messages.append(f"{qa_id}[{sample_index}]: {exc}")
                    continue
                _append_row(handle, row)
                summary.completed += 1
                summary.prompt_tokens += usage.get("prompt_tokens", 0)
                summary.completion_tokens += usage.get("completion_tokens", 0)
                summary.add_latency(latency)
    except KeyboardInterrupt:
        summary.interrupted = True
        for future in pending:
            future.cancel()
        executor.shutdown(wait=False, cancel_futures=True)
        _write_run_manifest(manifest_path, run_manifest, summary)
        return summary
    executor.shutdown(wait=True)
    _write_run_manifest(manifest_path, run_manifest, summary)
    return summary


def _generate_one(
    *,
    base_url: str,
    sampling: SamplingConfig,
    system_prompt: str,
    question: str,
    image_url: str,
    qa_id: str,
    sample_index: int,
    api_key: str | None,
    policy: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, int], float]:
    payload = build_chat_request(
        sampling=sampling,
        system_prompt=system_prompt,
        question=question,
        image_url=image_url,
        sample_index=sample_index,
    )
    started = time.monotonic()
    completion, usage = request_completion(base_url=base_url, payload=payload, api_key=api_key, sampling=sampling)
    return (
        {"qa_id": qa_id, "sample_index": sample_index, "completion": completion, "policy": dict(policy)},
        usage,
        (time.monotonic() - started) * 1000.0,
    )


def _parse_response(raw: bytes) -> tuple[str, dict[str, int]]:
    """The first choice's text and the response usage; a reasoning-only answer falls back to its reasoning."""
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RolloutError(f"the server returned a non-JSON response: {_snippet(raw)}") from exc
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RolloutError(f"the server response carries no choices[0].message: {_snippet(raw)}") from exc
    completion = message.get("content") if isinstance(message, dict) else None
    if not isinstance(completion, str) or not completion.strip():
        reasoning = message.get("reasoning_content") if isinstance(message, dict) else None
        completion = reasoning if isinstance(reasoning, str) and reasoning.strip() else ""
    if not completion:
        raise RolloutError(f"the server returned an empty completion: {_snippet(raw)}")
    usage = data.get("usage") or {}
    return completion, {
        "prompt_tokens": _non_negative_int(usage.get("prompt_tokens")),
        "completion_tokens": _non_negative_int(usage.get("completion_tokens")),
    }


def _read_existing_keys(path: Path, *, resume: bool, expected_policy: Mapping[str, Any]) -> set[tuple[str, int]]:
    """The ``(qa_id, sample_index)`` pairs already written; a missing file or mismatch is judged first."""
    if not path.exists() or path.stat().st_size == 0:
        return set()
    if not resume:
        raise RolloutError(
            f"output file {path} already holds rows; pass --resume to append only the missing samples, or "
            "choose a new --output"
        )
    keys: set[tuple[str, int]] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise RolloutError(f"{path}:{line_number}: not valid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise RolloutError(f"{path}:{line_number}: expected a JSON object")
            missing = [key for key in COMPLETION_ROW_KEYS if key not in row]
            if missing:
                raise RolloutError(f"{path}:{line_number}: row is missing {missing}")
            _require_same_policy(path, line_number, row["policy"], expected_policy)
            qa_id = row["qa_id"]
            sample_index = row["sample_index"]
            if not isinstance(qa_id, str) or not qa_id:
                raise RolloutError(f"{path}:{line_number}: qa_id must be a non-empty string")
            if isinstance(sample_index, bool) or not isinstance(sample_index, int) or sample_index < 0:
                raise RolloutError(f"{path}:{line_number}: sample_index must be a non-negative integer")
            keys.add((qa_id, sample_index))
    return keys


def _require_same_policy(path: Path, line_number: int, existing: Any, expected: Mapping[str, Any]) -> None:
    """Refuse to append to rows generated under another behaviour policy: one file, one policy."""
    if not isinstance(existing, Mapping):
        raise RolloutError(f"{path}:{line_number}: row carries no policy stamp; regenerate it with this tool")
    differences = sorted(key for key in set(existing) | set(expected) if existing.get(key) != expected.get(key))
    if differences:
        raise RolloutError(
            f"{path}:{line_number}: policy stamp differs from this run's in {differences}; a resumed file must "
            "come from one policy, so use the original flags or choose a new --output"
        )


def _run_manifest(
    base_url: str,
    sampling: SamplingConfig,
    policy: Mapping[str, Any],
    output: Path,
    manifest_path: Path | None,
) -> dict[str, Any]:
    """The run facts ``--manifest-out`` records, independent of what the run then completes."""
    return {
        "schema": RUN_MANIFEST_SCHEMA,
        "git_sha": resolve_git_sha(),
        "server": {
            "base_url": base_url,
            "model": sampling.model,
            "model_revision": sampling.model_revision,
        },
        "sampling": {
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "max_tokens": sampling.max_tokens,
            "seed": sampling.seed,
            "num_samples": sampling.num_samples,
        },
        "system_prompt": {
            "version": policy["prompt_version"],
            "sha256": policy["system_prompt_sha256"],
        },
        "policy": dict(policy),
        "output": str(output),
        "manifest": str(manifest_path) if manifest_path is not None else None,
    }


def _write_run_manifest(
    manifest_path: Path | None, run_manifest: Mapping[str, Any], summary: GenerationSummary
) -> None:
    """Write the sidecar manifest with this run's row counts, or do nothing when none was requested."""
    if manifest_path is None:
        return
    write_manifest(
        manifest_path,
        {
            **run_manifest,
            "interrupted": summary.interrupted,
            "rows": {
                "requested": summary.requested,
                "completed": summary.completed,
                "skipped": summary.skipped,
                "errors": summary.errors,
            },
            "prompt_tokens": summary.prompt_tokens,
            "completion_tokens": summary.completion_tokens,
            "error_messages": list(summary.error_messages),
        },
    )


def _append_row(handle: TextIO, row: dict[str, Any]) -> None:
    """Append one JSONL row and fsync it, so an interrupted run keeps a resumable prefix."""
    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def _http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read()
    except OSError:
        return "no body"
    return _snippet(body)


def _snippet(raw: bytes, limit: int = 300) -> str:
    text = raw.decode("utf-8", errors="replace").strip()
    return text if len(text) <= limit else text[:limit] + "…"


def _non_negative_int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    position = min(len(values) - 1, max(0, round(fraction * (len(values) - 1))))
    return round(values[position], 3)


def build_parser() -> argparse.ArgumentParser:
    """The rollout generator's argument parser."""
    parser = argparse.ArgumentParser(
        prog="generate_rollouts",
        description="Generate image-bearing completions from an OpenAI-compatible vision server.",
    )
    parser.add_argument("--base-url", required=True, help="server base URL, e.g. http://localhost:8000/v1")
    parser.add_argument("--model", required=True, help="server model id")
    parser.add_argument("--model-revision", default=None, help="model revision to stamp on every row")
    parser.add_argument("--qa", required=True, type=Path, help="qa.jsonl (QARecord lines)")
    parser.add_argument("--images", required=True, type=Path, help="image.jsonl (ImageRecord lines)")
    parser.add_argument("--output", required=True, type=Path, help="completions JSONL to append to")
    parser.add_argument("--num-samples", type=int, default=4, help="completions per QA record")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0, help="base seed; sample i requests seed + i")
    parser.add_argument("--concurrency", type=int, default=8, help="in-flight requests")
    parser.add_argument("--limit", type=int, default=None, help="generate for the first N QA records only")
    parser.add_argument("--resume", action="store_true", help="skip (qa_id, sample_index) rows already on disk")
    parser.add_argument(
        "--system-prompt-config",
        type=Path,
        default=None,
        help=f"eval YAML holding the system_prompt (default: {DEFAULT_SYSTEM_PROMPT_CONFIG})",
    )
    parser.add_argument("--system-prompt-file", type=Path, default=None, help="plain-text system prompt instead")
    parser.add_argument(
        "--prompt-version",
        default=None,
        help="prompt version to stamp on rows (default: the eval config's prompt_version)",
    )
    parser.add_argument("--manifest-out", type=Path, default=None, help="sidecar JSON manifest for this run")
    parser.add_argument("--request-timeout", type=float, default=120.0, help="per-request timeout, seconds")
    parser.add_argument("--max-retries", type=int, default=5, help="retries for 429/5xx/timeouts")
    parser.add_argument("--retry-base-delay", type=float, default=1.0, help="first exponential-backoff delay, seconds")
    parser.add_argument("--data-root", type=Path, default=None, help="data root holding the stored images")
    parser.add_argument("--no-check-images", action="store_true", help="do not require image files to exist")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the generator; returns 0 on a complete run, 1 with errors, 2 on a refused input, 130 if interrupted."""
    args = build_parser().parse_args(argv)
    try:
        sampling = SamplingConfig(
            model=args.model,
            model_revision=args.model_revision,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            seed=args.seed,
            num_samples=args.num_samples,
            request_timeout=args.request_timeout,
            max_retries=args.max_retries,
            retry_base_delay=args.retry_base_delay,
        )
        system_prompt, prompt_version = _resolve_system_prompt(
            args.system_prompt_config, args.system_prompt_file, args.prompt_version
        )
        qa = list(read_jsonl(args.qa, QARecord))
        images = list(read_jsonl(args.images, ImageRecord))
        summary = generate_rollouts(
            base_url=args.base_url,
            qa=qa,
            images=images,
            output=args.output,
            system_prompt=system_prompt,
            sampling=sampling,
            concurrency=args.concurrency,
            limit=args.limit,
            resume=args.resume,
            data_root=args.data_root,
            check_image_paths=not args.no_check_images,
            api_key=os.environ.get("OPENAI_API_KEY") or None,
            prompt_version=prompt_version,
            manifest_out=args.manifest_out,
        )
    except (ExportError, RolloutError) as exc:
        print(f"generate_rollouts: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
    if summary.interrupted:
        return 130
    return 1 if summary.errors else 0


def _resolve_system_prompt(
    system_prompt_config: Path | None, system_prompt_file: Path | None, prompt_version: str | None
) -> tuple[str, str]:
    """The system prompt text and version one run sends: the eval config's prompt, or an explicit file.

    The evaluation config is the prompt's single home, so rollouts send the same instruction the trained
    model and the evaluation harness see; a plain-text file exists for experiments that must override it.
    """
    if system_prompt_config is not None and system_prompt_file is not None:
        raise RolloutError("pass only one of --system-prompt-config and --system-prompt-file")
    if system_prompt_file is not None:
        prompt = Path(system_prompt_file).read_text(encoding="utf-8").strip()
        if not prompt:
            raise RolloutError(f"system prompt file {system_prompt_file} is empty")
        return prompt, prompt_version or DEFAULT_PROMPT_VERSION
    config = load_eval_config(system_prompt_config or DEFAULT_SYSTEM_PROMPT_CONFIG)
    return config.system_prompt, prompt_version or config.prompt_version


if __name__ == "__main__":
    raise SystemExit(main())
