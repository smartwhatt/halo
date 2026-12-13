"""Live evaluation of a served VLM through an OpenAI-compatible chat-completions API.

The runner owns everything between a captured image and a scored row: it encodes
the image as a base64 data URL, builds the chat request, retries transient
failures, caches completed completions so an interrupted run resumes, and calls
the deterministic scorer passed in from `thai_spatial.evaluation.predictions`.
`--text-only` drops the image part, and a second image-less pass over the same
rows gives the text-only shortcut baseline. Only the standard library is used,
so the same command scores a local vLLM/SGLang server or a hosted endpoint.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from thai_spatial.evaluation.config import EvalConfig
from thai_spatial.evaluation.metrics import aggregate_results
from thai_spatial.schemas import ImageRecord, QARecord

#: A scorer turns one (question, completion) pair into a scored per-row mapping.
Scorer = Callable[[QARecord, str], Mapping[str, Any]]

_IMAGE_MIME_BY_SUFFIX: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}
_RETRYABLE_STATUS = frozenset({408, 409, 425, 429})
_ERROR_DETAIL_LIMIT = 400
_SAMPLE_INDEX = 0


class ModelRequestError(RuntimeError):
    """A chat-completions request failed in a way retrying cannot fix."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ResumeError(ValueError):
    """A resumed run's saved predictions do not belong to the current selection."""


def image_mime_type(path: str | Path) -> str:
    """Return the MIME type for a stored image file, raising on an unknown format."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix in _IMAGE_MIME_BY_SUFFIX:
        return _IMAGE_MIME_BY_SUFFIX[suffix]
    guessed = mimetypes.guess_type(file_path.name)[0]
    if guessed is not None and guessed.startswith("image/"):
        return guessed
    raise ValueError(f"cannot determine the image MIME type of {file_path}; use a jpg, png or webp image")


def image_data_url(path: str | Path) -> str:
    """Encode one image file as a `data:` URL usable in a chat content part."""
    file_path = Path(path)
    mime_type = image_mime_type(file_path)
    payload = base64.b64encode(file_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{payload}"


def resolve_image_path(image: ImageRecord, data_root: str | Path) -> Path:
    """Resolve an image record's storage path against the data root."""
    stored = Path(image.content.storage_path)
    return stored if stored.is_absolute() else Path(data_root) / stored


def build_messages(question_th: str, image_url: str | None, system_prompt: str) -> list[dict[str, Any]]:
    """Build the chat messages for one question, with the image part only when given."""
    content: list[dict[str, Any]] = []
    if image_url is not None:
        content.append({"type": "image_url", "image_url": {"url": image_url}})
    content.append({"type": "text", "text": question_th})
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


def build_request_body(
    model: str,
    messages: Sequence[Mapping[str, Any]],
    *,
    temperature: float,
    max_tokens: int,
    top_p: float,
    seed: int | None,
) -> dict[str, Any]:
    """Build the chat-completions request body; `seed` is sent only when the run sets one."""
    body: dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "stream": False,
    }
    if seed is not None:
        body["seed"] = seed
    return body


def _response_text(payload: Any) -> str:
    if not isinstance(payload, Mapping):
        raise ModelRequestError(f"chat-completions response is not a JSON object: {type(payload).__name__}")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ModelRequestError("chat-completions response has no choices")
    choice = choices[0]
    message = choice.get("message") if isinstance(choice, Mapping) else None
    content = message.get("content") if isinstance(message, Mapping) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = [part.get("text") for part in content if isinstance(part, Mapping)]
        joined = "".join(text for text in texts if isinstance(text, str))
        if joined:
            return joined
    raise ModelRequestError("chat-completions response carries no text content")


class OpenAICompatibleVisionModel:
    """A minimal chat-completions client for vision servers such as vLLM or SGLang."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key_env: str | None = None,
        timeout: float = 120.0,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 1024,
        max_retries: int = 4,
        backoff_initial: float = 1.0,
        backoff_max: float = 30.0,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url is empty; pass the server URL, e.g. http://localhost:8000/v1")
        if not model.strip():
            raise ValueError("model is empty; pass the served model name")
        if timeout <= 0.0:
            raise ValueError(f"timeout must be positive, got {timeout}")
        if max_retries < 0:
            raise ValueError(f"max_retries must be non-negative, got {max_retries}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.backoff_initial = backoff_initial
        self.backoff_max = backoff_max

    @classmethod
    def from_config(cls, config: EvalConfig, *, base_url: str, model: str) -> OpenAICompatibleVisionModel:
        """Build the client from the decoding and retry defaults in an eval config."""
        return cls(
            base_url,
            model,
            api_key_env=config.api_key_env,
            timeout=config.timeout_seconds,
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            max_retries=config.max_retries,
            backoff_initial=config.backoff_initial_seconds,
            backoff_max=config.backoff_max_seconds,
        )

    @property
    def endpoint(self) -> str:
        """Return the chat-completions URL; `base_url` names the server's versioned API root."""
        return f"{self.base_url}/chat/completions"

    def chat(
        self,
        question_th: str,
        *,
        system_prompt: str,
        image_url: str | None = None,
        seed: int | None = None,
    ) -> str:
        """Return one completion for a Thai question, optionally grounded on one image."""
        return self.complete(build_messages(question_th, image_url, system_prompt), seed=seed)

    def complete(self, messages: Sequence[Mapping[str, Any]], *, seed: int | None = None) -> str:
        """POST one chat request and return the assistant text, retrying transient failures."""
        body = build_request_body(
            self.model,
            messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            seed=seed,
        )
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        last_error = "no attempt was made"
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(self.endpoint, data=payload, headers=self._headers(), method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return _response_text(json.loads(response.read().decode("utf-8")))
            except urllib.error.HTTPError as exc:
                detail = self._error_detail(exc)
                last_error = f"HTTP {exc.code}: {detail}"
                if not self._is_retryable_status(exc.code):
                    raise ModelRequestError(
                        f"model server at {self.endpoint} returned HTTP {exc.code}: {detail}", status_code=exc.code
                    ) from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            except json.JSONDecodeError as exc:
                raise ModelRequestError(f"model server at {self.endpoint} returned a non-JSON response") from exc
            if attempt < self.max_retries:
                time.sleep(self._backoff_seconds(attempt))
        raise ModelRequestError(
            f"model server at {self.endpoint} failed after {self.max_retries + 1} attempts: {last_error}"
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env) if self.api_key_env else None
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _backoff_seconds(self, attempt: int) -> float:
        return min(self.backoff_initial * (2**attempt), self.backoff_max)

    @staticmethod
    def _is_retryable_status(status: int) -> bool:
        return status in _RETRYABLE_STATUS or status >= 500

    @staticmethod
    def _error_detail(exc: urllib.error.HTTPError) -> str:
        try:
            raw = exc.read().decode("utf-8", errors="replace")
        except (OSError, AttributeError):
            return ""
        return raw[:_ERROR_DETAIL_LIMIT]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")


def _read_saved_completions(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    completions: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ResumeError(f"{path}:{line_number} is not valid JSON: {exc}") from exc
            qa_id = row.get("qa_id") if isinstance(row, Mapping) else None
            completion = row.get("completion") if isinstance(row, Mapping) else None
            if not isinstance(qa_id, str) or not isinstance(completion, str):
                raise ResumeError(f"{path}:{line_number} needs string qa_id and completion")
            if qa_id in completions:
                raise ResumeError(f"{path}:{line_number} repeats qa_id {qa_id}")
            completions[qa_id] = completion
    return completions


def _select_rows(qa_records: Sequence[QARecord], split: str, limit: int | None) -> list[QARecord]:
    rows = [record for record in qa_records if record.split == split]
    if not rows:
        raise ValueError(f"no QA records for split {split!r} in the supplied QA file")
    if limit is not None:
        if limit < 1:
            raise ValueError(f"limit must be positive, got {limit}")
        rows = rows[:limit]
    return rows


def _resolve_images(rows: Sequence[QARecord], images: Mapping[str, ImageRecord], data_root: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    missing = sorted({row.image_id for row in rows if row.image_id not in images})
    if missing:
        raise ValueError(f"the image file is missing {len(missing)} image_id(s) used by the QA rows: {missing[:5]}")
    for row in rows:
        if row.image_id in paths:
            continue
        path = resolve_image_path(images[row.image_id], data_root)
        if not path.is_file():
            raise FileNotFoundError(f"image {row.image_id} is not on disk at {path}")
        paths[row.image_id] = path
    return paths


def _iter_completions(
    model: OpenAICompatibleVisionModel,
    rows: Sequence[QARecord],
    *,
    system_prompt: str,
    image_paths: Mapping[str, Path],
    seed: int,
    concurrency: int,
) -> Iterator[tuple[QARecord, str]]:
    def fetch(record: QARecord) -> str:
        url = image_data_url(image_paths[record.image_id]) if record.image_id in image_paths else None
        return model.chat(record.question_th, system_prompt=system_prompt, image_url=url, seed=seed)

    if concurrency <= 1:
        for record in rows:
            yield record, fetch(record)
        return
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(fetch, record): record for record in rows}
        for future in as_completed(futures):
            yield futures[future], future.result()


def _run_pass(
    model: OpenAICompatibleVisionModel,
    rows: Sequence[QARecord],
    *,
    scorer: Scorer,
    config: EvalConfig,
    seed: int,
    output_dir: Path,
    predictions_name: str,
    per_row_name: str,
    use_image: bool,
    image_paths: Mapping[str, Path],
    resume: bool,
) -> list[dict[str, Any]]:
    predictions_path = output_dir / predictions_name
    per_row_path = output_dir / per_row_name
    selected = {row.qa_id for row in rows}
    saved = _read_saved_completions(predictions_path) if resume else {}
    stray = sorted(set(saved) - selected)
    if stray:
        raise ResumeError(f"resume file {predictions_path} holds qa_id(s) outside the current selection: {stray[:5]}")

    completions: dict[str, str] = dict(saved)
    scored: dict[str, dict[str, Any]] = {}
    todo: list[QARecord] = []
    for row in rows:
        if row.qa_id in completions:
            scored[row.qa_id] = {**scorer(row, completions[row.qa_id]), "split": row.split}
        else:
            todo.append(row)

    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    if not resume and predictions_path.exists():
        predictions_path.unlink()
    if todo:
        for row, completion in _iter_completions(
            model,
            todo,
            system_prompt=config.system_prompt,
            image_paths=image_paths if use_image else {},
            seed=seed,
            concurrency=config.concurrency,
        ):
            completions[row.qa_id] = completion
            scored[row.qa_id] = {**scorer(row, completion), "split": row.split}
            _append_jsonl(
                predictions_path,
                {
                    "qa_id": row.qa_id,
                    "image_id": row.image_id,
                    "completion": completion,
                    "sample_index": _SAMPLE_INDEX,
                    "split": row.split,
                    "text_only": not use_image,
                },
            )

    ordered_rows = [scored[row.qa_id] for row in rows if row.qa_id in scored]
    _write_jsonl(
        predictions_path,
        [
            {
                "qa_id": row.qa_id,
                "image_id": row.image_id,
                "completion": completions[row.qa_id],
                "sample_index": _SAMPLE_INDEX,
                "split": row.split,
                "text_only": not use_image,
            }
            for row in rows
            if row.qa_id in scored
        ],
    )
    _write_jsonl(per_row_path, ordered_rows)
    return ordered_rows


def _train_gold_rows(qa_records: Sequence[QARecord]) -> list[dict[str, Any]]:
    return [
        {
            "qa_id": record.qa_id,
            "gold_symbolic": record.answer_symbolic.to_dict(),
            "gold_answer_text": record.answer_th,
        }
        for record in qa_records
        if record.split == "train"
    ]


def evaluate_model(
    model: OpenAICompatibleVisionModel,
    *,
    qa_records: Sequence[QARecord],
    images: Mapping[str, ImageRecord],
    data_root: str | Path,
    split: str,
    output_dir: str | Path,
    config: EvalConfig,
    scorer: Scorer,
    seed: int = 0,
    limit: int | None = None,
    resume: bool = False,
    text_only: bool = False,
    text_only_baseline: bool = False,
) -> dict[str, Any]:
    """Score one split against a live server and return the aggregate metrics.

    Writes `predictions.jsonl` and `per_row.jsonl` under `output_dir`; the
    text-only baseline, when requested, writes `predictions_text_only.jsonl` and
    `per_row_text_only.jsonl`. `--resume` reloads saved completions and scores
    them locally, so an interrupted run issues only the missing requests.
    """
    if text_only and text_only_baseline:
        raise ValueError("text_only and text_only_baseline are mutually exclusive: a text-only run has no image pass")
    rows = _select_rows(qa_records, split, limit)
    out = Path(output_dir)
    image_paths = {} if text_only else _resolve_images(rows, images, Path(data_root))

    main_rows = _run_pass(
        model,
        rows,
        scorer=scorer,
        config=config,
        seed=seed,
        output_dir=out,
        predictions_name="predictions.jsonl",
        per_row_name="per_row.jsonl",
        use_image=not text_only,
        image_paths=image_paths,
        resume=resume,
    )
    text_only_rows: list[dict[str, Any]] | None = None
    if text_only_baseline:
        text_only_rows = _run_pass(
            model,
            rows,
            scorer=scorer,
            config=config,
            seed=seed,
            output_dir=out,
            predictions_name="predictions_text_only.jsonl",
            per_row_name="per_row_text_only.jsonl",
            use_image=False,
            image_paths={},
            resume=resume,
        )
    return aggregate_results(
        main_rows,
        seed=seed,
        bootstrap_samples=config.bootstrap_samples,
        ci_alpha=config.ci_alpha,
        text_only_rows=text_only_rows,
        train_rows=_train_gold_rows(qa_records),
        accuracy_modes=config.accuracy_modes,
    )
