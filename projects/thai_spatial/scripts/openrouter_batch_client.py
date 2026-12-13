"""OpenRouter Batch API client for vision chat requests.

The hybrid pipeline turns manifest rows into JSON chat-completions requests; this client
submits them as one batch, polls it to a final status, and writes result rows in the same
JSONL shape the Mistral batch path writes, so the stage parsers read either client.

Batch mode accepts only public http(s) image URLs (no base64), so callers pass each
manifest row's ``file_url``. Batch is stricter than sync: content parts must be objects
(``{"image_url": {"url": ...}}``), every request in a batch must share one request
configuration, and ``response_format: json_object`` on the Gemini batch path returns
``{"objects": []}`` without reading the image, so JSON mode is off by default and callers
parse the model text. Requests built by ``hybrid_batch.request()`` are accepted as-is: bare
string image parts are rewritten in ``submit``. Standard library only: no SDK dependency.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

API_BASE = "https://openrouter.ai/api/v1"
DEFAULT_ENV_PATH = Path(".secrets/vlm.env")
FINAL_STATUSES = frozenset({"completed", "failed", "expired", "cancelled"})
DEFAULT_ENDPOINT = "/v1/chat/completions"


class OpenRouterBatchError(RuntimeError):
    """A batch API call failed, or the batch ended without usable output."""

    def __init__(self, message: str, *, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


def is_transient(error: OpenRouterBatchError) -> bool:
    """429 and 5xx (e.g. 503 while a just-accepted batch becomes readable) are retryable."""
    return error.status in (429, 503) or (error.status is not None and error.status >= 500)


def load_env(path: Path = DEFAULT_ENV_PATH) -> None:
    """Load KEY=VALUE lines into the environment without overriding it."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise OpenRouterBatchError("OPENROUTER_API_KEY is not set; put it in .secrets/vlm.env or export it")
    return key


def image_url_part(url: str) -> dict[str, Any]:
    if not url.startswith(("https://", "http://")):
        raise OpenRouterBatchError(f"OpenRouter batch needs a public image URL, got {url[:80]!r}")
    return {"type": "image_url", "image_url": {"url": url}}


def chat_body(
    model: str,
    prompt: str,
    image: dict[str, Any] | str,
    *,
    max_tokens: int = 5000,
    temperature: float | None = None,
    json_object: bool = False,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    image_part = image if isinstance(image, dict) else image_url_part(image)
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, image_part]}],
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        body["temperature"] = temperature
    if json_object:
        body["response_format"] = {"type": "json_object"}
    if reasoning_effort:
        body["reasoning"] = {"effort": reasoning_effort}
    return body


def build_request(custom_id: str | int, *, model: str, prompt: str, image: str, **options: Any) -> dict[str, Any]:
    return {"custom_id": str(custom_id), "body": chat_body(model, prompt, image, **options)}


def build_requests(
    rows: list[dict[str, Any]], *, model: str, prompt: str, url_field: str = "file_url", **options: Any
) -> list[dict[str, Any]]:
    """One request per manifest row, keyed by row index; image comes from ``url_field``."""
    requests = []
    for index, row in enumerate(rows):
        image = row.get("image") or row
        url = image.get(url_field) or ((image.get("content") or {}).get(url_field))
        if not isinstance(url, str) or not url.startswith(("https://", "http://")):
            raise OpenRouterBatchError(f"row {index} ({image.get('image_id')}) has no public {url_field}: {url!r}")
        requests.append(build_request(index, model=model, prompt=prompt, image=url, **options))
    return requests


def verify_uniform_config(requests: list[dict[str, Any]]) -> None:
    """One batch carries one request configuration; every non-message body field must match."""
    configs = {
        json.dumps(
            {key: value for key, value in request["body"].items() if key != "messages"},
            sort_keys=True,
        )
        for request in requests
    }
    if len(configs) > 1:
        raise OpenRouterBatchError(
            "batch requests must share one request configuration (model, max_tokens, "
            f"response_format, reasoning, ...); found {len(configs)} variants, split the batch"
        )


def normalize_request(request: dict[str, Any]) -> dict[str, Any]:
    """Rewrite hybrid-style bare-string image parts as the objects batch requires.

    ``hybrid_batch.request()`` emits ``{"type": "image_url", "image_url": <str>}``, which
    batch rejects with "Content parts must be objects"; a base64 data URI in that slot is
    rejected too, so it raises instead of silently failing the batch.
    """
    body = dict(request.get("body") or {})
    messages = []
    for message in body.get("messages") or []:
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                image = part.get("image_url") if isinstance(part, dict) else None
                if isinstance(image, str):
                    parts.append(image_url_part(image))
                else:
                    parts.append(part)
            content = parts
        messages.append({**message, "content": content})
    return {**request, "body": {**body, "messages": messages}}


def response_text(row: dict[str, Any]) -> str:
    """Assistant text from a chat-completions result row; empty on a failed request."""
    body = (row.get("response") or {}).get("body") or {}
    message = ((body.get("choices") or [{}])[0] or {}).get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        for block in reversed(content):
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                return block["text"]
    return ""


def finish_reason(row: dict[str, Any]) -> str | None:
    body = (row.get("response") or {}).get("body") or {}
    choice = (body.get("choices") or [{}])[0] or {}
    return choice.get("finish_reason")


def response_usage(row: dict[str, Any]) -> dict[str, Any]:
    return ((row.get("response") or {}).get("body") or {}).get("usage") or {}


@dataclass
class BatchRun:
    """A finished batch: final metadata plus text keyed by ``custom_id``."""

    name: str
    batch_id: str
    status: str
    model: str
    provider: str | None
    elapsed_s: float
    request_counts: dict[str, int]
    usage: dict[str, Any] | None
    texts: dict[str, str]
    results: list[dict[str, Any]]
    out_dir: Path
    error: str | None = None

    @property
    def cost_usd(self) -> float:
        return float((self.usage or {}).get("cost") or 0.0)

    @property
    def failed_ids(self) -> list[str]:
        return [str(row.get("custom_id")) for row in self.results if row.get("error")]

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "batch_id": self.batch_id,
            "status": self.status,
            "model": self.model,
            "provider": self.provider,
            "elapsed_s": round(self.elapsed_s, 1),
            "request_counts": self.request_counts,
            "usage": self.usage,
            "cost_usd": round(self.cost_usd, 6),
            "failed_ids": self.failed_ids,
            "out_dir": str(self.out_dir),
            "error": self.error,
        }


class OpenRouterBatchClient:
    def __init__(self, key: str | None = None, base_url: str = API_BASE, timeout: float = 90.0):
        self._key = key or api_key()
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def _call(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            f"{self._base_url}{path}",
            data=data,
            method=method,
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:2000]
            header = error.headers.get("Retry-After") if error.headers else None
            try:
                retry_after = float(header) if header is not None else None
            except ValueError:
                retry_after = None
            raise OpenRouterBatchError(
                f"{method} {path} -> HTTP {error.code}: {detail}",
                status=error.code,
                retry_after=retry_after,
            ) from error
        except urllib.error.URLError as error:
            raise OpenRouterBatchError(f"{method} {path} failed: {error.reason}") from error

    def submit(
        self,
        requests: list[dict[str, Any]],
        *,
        model: str,
        endpoint: str = DEFAULT_ENDPOINT,
        provider: str | None = None,
        completion_window: str = "24h",
    ) -> dict[str, Any]:
        """Create a batch; one model and one endpoint per batch. ``provider`` pins the runner."""
        if not requests:
            raise OpenRouterBatchError("refusing to submit an empty batch")
        requests = [normalize_request(request) for request in requests]
        verify_uniform_config(requests)
        # OpenRouter requires `requests` to be the last top-level field of the body.
        payload: dict[str, Any] = {
            "endpoint": endpoint,
            "model": model,
            "completion_window": completion_window,
        }
        if provider:
            payload["provider"] = {"only": [provider], "allow_fallbacks": False}
        payload["requests"] = requests
        return self._call("POST", "/batches", payload)

    def get(self, batch_id: str) -> dict[str, Any]:
        return self._call("GET", f"/batches/{batch_id}")

    def wait(
        self,
        batch_id: str,
        *,
        poll_interval: float = 10.0,
        timeout: float = 3600.0,
        on_poll: Any = None,
    ) -> dict[str, Any]:
        """Poll until a final status or ``timeout``; returns the last batch object."""
        started = time.time()
        last_line = ""
        while True:
            try:
                batch = self.get(batch_id)
            except OpenRouterBatchError as error:
                if not is_transient(error):
                    raise
                delay = error.retry_after or poll_interval
                if time.time() - started + delay > timeout:
                    raise
                print(f"poll {batch_id} retry after {delay:.0f}s (HTTP {error.status})", flush=True)
                time.sleep(delay)
                continue
            counts = batch.get("request_counts") or {}
            line = (
                f"poll {batch_id} {batch.get('status')} "
                f"{counts.get('completed', 0)}/{counts.get('total', 0)} completed, "
                f"{counts.get('failed', 0)} failed"
            )
            if line != last_line:
                print(line, flush=True)
                last_line = line
            if on_poll is not None:
                on_poll(batch)
            if batch.get("status") in FINAL_STATUSES:
                return batch
            if time.time() - started > timeout:
                raise OpenRouterBatchError(
                    f"batch {batch_id} did not finish within {timeout:.0f}s "
                    f"(status={batch.get('status')}); it may still complete server-side"
                )
            time.sleep(poll_interval)

    def results(self, batch_id: str, batch: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Result rows: inline when the batch carries them, else every page of /results."""
        batch = batch or self.get(batch_id)
        inline = batch.get("results")
        if inline is not None:
            return list(inline)
        rows: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            query = "?limit=500"
            if cursor:
                query += f"&cursor={urllib.parse.quote(cursor)}"
            page = self._call("GET", f"/batches/{batch_id}/results{query}")
            rows.extend(page.get("data") or [])
            cursor = page.get("next_cursor")
            if not page.get("has_more") or not cursor:
                return rows

    def run(
        self,
        requests: list[dict[str, Any]],
        *,
        model: str,
        out_dir: Path,
        name: str,
        endpoint: str = DEFAULT_ENDPOINT,
        provider: str | None = None,
        poll_interval: float = 10.0,
        timeout: float = 3600.0,
    ) -> BatchRun:
        """Submit, wait, and persist ``{name}-requests.jsonl`` / ``-batch.json`` / ``-outputs.jsonl``.

        The outputs file holds one raw result row per request, the shape the stage parsers
        already read from the Mistral batch path. Raises unless the batch ends ``completed``.
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{name}-requests.jsonl").write_text(
            "".join(json.dumps(request, ensure_ascii=False) + "\n" for request in requests),
            encoding="utf-8",
        )
        started = time.time()
        batch = self.submit(requests, model=model, endpoint=endpoint, provider=provider)
        batch_id = str(batch["id"])
        print(
            f"submitted {name} {batch_id} model={batch.get('model')} "
            f"provider={batch.get('provider')} status={batch.get('status')}",
            flush=True,
        )
        batch = self.wait(batch_id, poll_interval=poll_interval, timeout=timeout)
        elapsed = time.time() - started
        rows = self.results(batch_id, batch)
        (out / f"{name}-outputs.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        record = {key: value for key, value in batch.items() if key != "results"}
        record["results"] = None
        (out / f"{name}-batch.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        texts = {str(row.get("custom_id")): response_text(row) for row in rows}
        run = BatchRun(
            name=name,
            batch_id=batch_id,
            status=str(batch.get("status")),
            model=str(batch.get("model")),
            provider=batch.get("provider"),
            elapsed_s=elapsed,
            request_counts=batch.get("request_counts") or {},
            usage=batch.get("usage"),
            texts=texts,
            results=rows,
            out_dir=out,
            error=((batch.get("error") or {}) or {}).get("message"),
        )
        print(json.dumps(run.summary(), ensure_ascii=False), flush=True)
        if run.status != "completed":
            raise OpenRouterBatchError(
                f"batch {name} ({batch_id}) ended {run.status}: {run.error}; artifacts in {out}"
            )
        return run
