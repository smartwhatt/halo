"""Nebius Token Factory batch-inference client for vision requests.

Nebius exposes two batch routes: the legacy OpenAI-style `/v1/files` + `/v1/batches`
route (removed from the current docs, 50% batch pricing) and the current Data Lab route
(`POST /v1/datasets` -> `POST /v1/operations` type `batch_inference` -> exported result
dataset). `run_batch` tries the Data Lab route first, then the legacy route, and raises
`BatchUnavailableError` with every refusal recorded so a caller can fall back deliberately.

Standard library only (`urllib`), so it runs in the project's `env` on LANTA without an
extra dependency. Keys come from `NEBIUS_API_KEY`; no secret is written to state files.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

API_BASE_URL = "https://api.tokenfactory.nebius.com/v1"
DEFAULT_ENV_FILE = Path(".secrets/vlm.env")
API_KEY_ENV = "NEBIUS_API_KEY"
#: A vision model verified on the real-time endpoint; batch entitlement is a separate,
#: per-model platform gate, so this stays a default a caller overrides.
DEFAULT_VISION_MODEL = "nvidia/Nemotron-3.5-Super-VL"
#: Data Lab's documented batch window. The legacy route supports only "24h".
DEFAULT_COMPLETION_WINDOW = "12h"
LEGACY_COMPLETION_WINDOW = "24h"
DEFAULT_MAX_TOKENS = 300
BATCH_ENDPOINT = "/v1/chat/completions"
DATALAB_FOLDER = "/batch"
#: Rows the Data Lab batch input dataset needs: one message list and one token budget.
VISION_DATASET_SCHEMA: tuple[dict[str, Any], ...] = (
    {"name": "custom_id", "type": {"name": "string"}},
    {"name": "messages", "type": {"name": "json"}},
    {"name": "max_tokens", "type": {"name": "integer"}},
)
TERMINAL_OPERATION_STATUSES = frozenset({"succeeded", "failed", "cancelled", "unknown"})
TERMINAL_BATCH_STATUSES = frozenset({"completed", "failed", "expired", "cancelled"})
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 2.0
REQUEST_TIMEOUT_SECONDS = 180.0
ERROR_DETAIL_LIMIT = 2000
#: Output-record keys that may hold the model answer, most specific first.
_ANSWER_KEYS = ("content", "completion", "text", "output_text", "response")
_USER_AGENT = "thai-spatial-nebius-batch/0.1"


class NebiusApiError(RuntimeError):
    """One Nebius API call failed; `status` is the HTTP status (None for transport errors)."""

    def __init__(self, method: str, path: str, status: int | None, detail: str) -> None:
        super().__init__(f"{method} {path} -> HTTP {status}: {detail}")
        self.method = method
        self.path = path
        self.status = status
        self.detail = detail


class BatchUnavailableError(RuntimeError):
    """The platform refused to create a batch job on every route that was tried."""

    def __init__(self, model: str, attempts: Sequence[dict[str, Any]]) -> None:
        self.model = model
        self.attempts = list(attempts)
        summary = "; ".join(
            f"{attempt['route']}: HTTP {attempt.get('status')} {attempt.get('detail', '')}".strip()
            for attempt in self.attempts
        )
        super().__init__(f"batch inference unavailable for {model} ({summary})")


def load_env_file(path: Path) -> None:
    """Load `KEY=VALUE` lines into the environment without overwriting existing values."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def resolve_api_key(api_key: str | None = None, env_file: Path | None = None) -> str:
    """Return the API key from the argument, the environment, or `env_file`; fail loud."""
    if api_key:
        return api_key
    if env_file is not None:
        load_env_file(env_file)
    key = os.environ.get(API_KEY_ENV, "")
    if not key:
        raise SystemExit(f"{API_KEY_ENV} is not set; put it in .secrets/vlm.env or export it")
    return key


def build_vision_messages(prompt: str, image: str) -> list[dict[str, Any]]:
    """One user turn with the text prompt followed by an image URL or data URI."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image}},
            ],
        }
    ]


def image_data_uri(path: Path) -> str:
    """Base64 data URI for a local image, for manifests whose image is not public."""
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def manifest_image_ref(
    row: dict[str, Any],
    *,
    image_mode: str = "url",
    image_url_field: str = "file_url",
    data_root: Path | None = None,
) -> str:
    """Resolve one manifest row's image to a public `file_url` or a local base64 data URI."""
    image = row.get("image") or row
    if image_mode == "url":
        url = image.get(image_url_field)
        if not url:
            raise ValueError(f"manifest row {image.get('image_id')!r} has no {image_url_field!r} URL")
        return str(url)
    if image_mode != "base64":
        raise ValueError(f"image_mode must be 'url' or 'base64', not {image_mode!r}")
    storage = str((image.get("content") or {}).get("storage_path") or "")
    if not storage:
        raise ValueError(f"manifest row {image.get('image_id')!r} has no content.storage_path")
    return image_data_uri((data_root or Path("data")) / storage)


def manifest_vision_rows(
    manifest_rows: Iterable[dict[str, Any]],
    *,
    prompt: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    image_mode: str = "url",
    image_url_field: str = "file_url",
    data_root: Path | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Build Data Lab input rows from manifest rows, keyed by `image_id` for traceability."""
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(manifest_rows):
        if limit is not None and len(rows) >= limit:
            break
        image = row.get("image") or row
        custom_id = str(image.get("image_id") or index)
        image_ref = manifest_image_ref(
            row,
            image_mode=image_mode,
            image_url_field=image_url_field,
            data_root=data_root,
        )
        rows.append(
            {
                "custom_id": custom_id,
                "messages": build_vision_messages(prompt, image_ref),
                "max_tokens": max_tokens,
            }
        )
    return rows


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Rows of a JSONL file, skipping blank lines."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write rows as UTF-8 JSONL, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def to_batch_request_rows(rows: Sequence[dict[str, Any]], *, model: str) -> list[dict[str, Any]]:
    """Turn Data Lab input rows into the legacy OpenAI batch file format."""
    return [
        {
            "custom_id": str(row["custom_id"]),
            "method": "POST",
            "url": BATCH_ENDPOINT,
            "body": {
                "model": model,
                "messages": row["messages"],
                "max_tokens": int(row.get("max_tokens") or DEFAULT_MAX_TOKENS),
            },
        }
        for row in rows
    ]


def extract_answer(record: dict[str, Any]) -> str | None:
    """Pull the assistant text out of a batch output record of either route's shape."""
    for source in (record, record.get("response") or {}, (record.get("response") or {}).get("body") or {}):
        if not isinstance(source, dict):
            continue
        choices = source.get("choices")
        if isinstance(choices, list) and choices:
            message = choices[0].get("message") or {}
            content = message.get("content")
            if isinstance(content, str) and content:
                return content
        for key in _ANSWER_KEYS:
            value = source.get(key)
            if isinstance(value, str) and value:
                return value
            if isinstance(value, dict):
                nested = extract_answer(value)
                if nested:
                    return nested
    return None


class NebiusBatchClient:
    """Minimal client for Nebius Token Factory batch inference, files and Data Lab datasets."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = API_BASE_URL,
        timeout_seconds: float = REQUEST_TIMEOUT_SECONDS,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        raw: bool = False,
        content: bytes | None = None,
        content_type: str = "application/json",
    ) -> Any:
        url = self._url(path)
        body = content if content is not None else (json.dumps(payload).encode() if payload is not None else None)
        headers = {"Authorization": f"Bearer {self.api_key}", "User-Agent": _USER_AGENT}
        if body is not None:
            headers["Content-Type"] = content_type
        attempt = 0
        while True:
            request = urllib.request.Request(url, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    data = response.read()
                    return data if raw else json.loads(data)
            except urllib.error.HTTPError as error:
                status = error.code
                detail = self._error_detail(error)
                if status in RETRYABLE_STATUS and attempt < MAX_RETRIES:
                    attempt += 1
                    time.sleep(RETRY_BACKOFF_SECONDS * attempt)
                    continue
                raise NebiusApiError(method, path, status, detail) from error
            except (urllib.error.URLError, TimeoutError) as error:
                if attempt < MAX_RETRIES:
                    attempt += 1
                    time.sleep(RETRY_BACKOFF_SECONDS * attempt)
                    continue
                raise NebiusApiError(method, path, None, str(error)) from error

    def _url(self, path: str) -> str:
        return self.base_url + (path if path.startswith("/") else f"/{path}")

    @staticmethod
    def _error_detail(error: urllib.error.HTTPError) -> str:
        raw = error.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return raw[:ERROR_DETAIL_LIMIT]
        detail = parsed.get("detail") if isinstance(parsed, dict) else None
        if isinstance(detail, str):
            return detail[:ERROR_DETAIL_LIMIT]
        return json.dumps(detail if detail is not None else parsed, ensure_ascii=False)[:ERROR_DETAIL_LIMIT]

    # -- files -----------------------------------------------------------------
    def upload_file(self, content: bytes, filename: str, purpose: str = "batch") -> dict[str, Any]:
        """Upload a JSONL file through the multipart files endpoint."""
        boundary = f"----nebiussmoke{uuid.uuid4().hex}"
        parts = [
            f'--{boundary}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\n{purpose}\r\n'.encode(),
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                "Content-Type: application/jsonl\r\n\r\n"
            ).encode()
            + content
            + b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
        return self._request(
            "POST",
            "/files",
            content=b"".join(parts),
            content_type=f"multipart/form-data; boundary={boundary}",
        )

    def file_content(self, file_id: str) -> bytes:
        """Raw bytes of an uploaded or generated file."""
        return self._request("GET", f"/files/{file_id}/content", raw=True)

    # -- legacy OpenAI-style batches ------------------------------------------
    def create_batch(
        self,
        input_file_id: str,
        *,
        endpoint: str = BATCH_ENDPOINT,
        completion_window: str = LEGACY_COMPLETION_WINDOW,
        metadata: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Create a legacy OpenAI-style batch from an uploaded JSONL file."""
        payload: dict[str, Any] = {
            "input_file_id": input_file_id,
            "endpoint": endpoint,
            "completion_window": completion_window,
        }
        if metadata is not None:
            payload["metadata"] = metadata
        return self._request("POST", "/batches", payload)

    def get_batch(self, batch_id: str) -> dict[str, Any]:
        """Current state of a legacy batch."""
        return self._request("GET", f"/batches/{batch_id}")

    def wait_batch(
        self,
        batch_id: str,
        *,
        poll_seconds: float = 10.0,
        timeout_seconds: float = 3600.0,
        on_poll: Any = None,
    ) -> dict[str, Any]:
        """Poll a legacy batch until it reaches a terminal status."""
        deadline = time.monotonic() + timeout_seconds
        while True:
            batch = self.get_batch(batch_id)
            if on_poll is not None:
                on_poll(batch)
            if batch.get("status") in TERMINAL_BATCH_STATUSES:
                return batch
            if time.monotonic() > deadline:
                raise TimeoutError(f"batch {batch_id} still {batch.get('status')!r} after {timeout_seconds}s")
            time.sleep(poll_seconds)

    # -- Data Lab datasets and operations -------------------------------------
    def create_dataset(
        self,
        rows: Sequence[dict[str, Any]],
        *,
        name: str | None = None,
        folder: str = DATALAB_FOLDER,
        schema: Sequence[dict[str, Any]] = VISION_DATASET_SCHEMA,
    ) -> dict[str, Any]:
        """Create a Data Lab dataset from rows; vision messages go in a `json` column."""
        return self._request(
            "POST",
            "/datasets",
            {
                "name": name or f"nebius-batch-{int(time.time())}",
                "folder": folder,
                "schema": list(schema),
                "rows": list(rows),
            },
        )

    def get_dataset(self, dataset_id: str) -> dict[str, Any]:
        """Dataset metadata, including the current version id."""
        return self._request("GET", f"/datasets/{dataset_id}")

    def dataset_rows(self, dataset_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
        """Read back the first `limit` rows of a dataset (used to verify the input)."""
        content = self._request("GET", f"/datasets/{dataset_id}/content?limit={limit}&offset=0")
        return list(content.get("rows") or [])

    def export_dataset(self, dataset_id: str, *, fmt: str = "jsonl") -> bytes:
        """Export a dataset as JSONL (or CSV) bytes."""
        return self._request("GET", f"/datasets/{dataset_id}/export?format={fmt}", raw=True)

    def create_operation(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Submit a Data Lab operation (batch inference, file conversion, export, ...)."""
        return self._request("POST", "/operations", payload)

    def get_operation(self, operation_id: str) -> dict[str, Any]:
        """Current state of a Data Lab operation."""
        return self._request("GET", f"/operations/{operation_id}")

    def operation_errors(self, operation_id: str) -> list[str]:
        """Error strings of a failed Data Lab operation."""
        response = self._request("GET", f"/operations/{operation_id}/errors")
        return [str(item) for item in response.get("data") or []]

    def operation_results(self, operation_id: str) -> dict[str, Any]:
        """Result payload of a finished Data Lab operation (file id for dataset exports)."""
        return self._request("GET", f"/operations/{operation_id}/results")

    def wait_operation(
        self,
        operation_id: str,
        *,
        poll_seconds: float = 10.0,
        timeout_seconds: float = 3600.0,
        on_poll: Any = None,
    ) -> dict[str, Any]:
        """Poll a Data Lab operation until it reaches a terminal status."""
        deadline = time.monotonic() + timeout_seconds
        while True:
            operation = self.get_operation(operation_id)
            if on_poll is not None:
                on_poll(operation)
            if operation.get("status") in TERMINAL_OPERATION_STATUSES:
                return operation
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"operation {operation_id} still {operation.get('status')!r} after {timeout_seconds}s"
                )
            time.sleep(poll_seconds)

    # -- real-time fallback ----------------------------------------------------
    def chat_completion(
        self,
        model: str,
        messages: Sequence[dict[str, Any]],
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """One real-time vision chat completion (the fallback while batch is gated)."""
        return self._request(
            "POST",
            "/chat/completions",
            {"model": model, "messages": list(messages), "max_tokens": max_tokens, "temperature": temperature},
        )


def vision_batch_mapping(
    *, messages_column: str = "messages", max_tokens_column: str = "max_tokens", custom_id_column: str = "custom_id"
) -> dict[str, Any]:
    """Data Lab `text_messages` source mapping for the vision input dataset."""
    return {
        "type": "text_messages",
        "messages": {"type": "column", "name": messages_column},
        "max_tokens": {"type": "column", "name": max_tokens_column},
        "custom_id": {"type": "column", "name": custom_id_column},
    }


def run_batch(
    client: NebiusBatchClient,
    rows: Sequence[dict[str, Any]],
    *,
    model: str = DEFAULT_VISION_MODEL,
    route: str = "auto",
    completion_window: str = DEFAULT_COMPLETION_WINDOW,
    poll_seconds: float = 10.0,
    timeout_seconds: float = 3600.0,
    on_event: Any = None,
) -> dict[str, Any]:
    """Run one batch job over vision rows and return its state, outputs and evidence.

    `route` is `datalab`, `openai`, or `auto` (Data Lab first, legacy second). Every route
    that the platform refuses is recorded; if all are refused this raises
    `BatchUnavailableError` carrying the exact HTTP statuses and details.
    """
    routes = ("datalab", "openai") if route == "auto" else (route,)
    if not set(routes) <= {"datalab", "openai"}:
        raise ValueError(f"route must be 'auto', 'datalab' or 'openai', not {route!r}")
    attempts: list[dict[str, Any]] = []
    for current in routes:
        try:
            if current == "datalab":
                return _run_datalab_batch(
                    client,
                    rows,
                    model=model,
                    completion_window=completion_window,
                    poll_seconds=poll_seconds,
                    timeout_seconds=timeout_seconds,
                    on_event=on_event,
                )
            return _run_openai_batch(
                client,
                rows,
                model=model,
                poll_seconds=poll_seconds,
                timeout_seconds=timeout_seconds,
                on_event=on_event,
            )
        except NebiusApiError as error:
            attempts.append({"route": current, "status": error.status, "detail": error.detail})
            if on_event is not None:
                on_event({"event": "route_refused", "route": current, "status": error.status, "detail": error.detail})
    raise BatchUnavailableError(model, attempts)


def _emit(on_event: Any, event: dict[str, Any]) -> None:
    if on_event is not None:
        on_event({"at": round(time.time(), 3), **event})


def _run_datalab_batch(
    client: NebiusBatchClient,
    rows: Sequence[dict[str, Any]],
    *,
    model: str,
    completion_window: str,
    poll_seconds: float,
    timeout_seconds: float,
    on_event: Any,
) -> dict[str, Any]:
    started_at = time.time()
    dataset = client.create_dataset(rows)
    dataset_id = dataset["id"]
    dataset_version = dataset.get("current_version") or (dataset.get("current_version_summary") or {}).get("id")
    _emit(on_event, {"event": "dataset_created", "dataset_id": dataset_id, "version": dataset_version})
    operation = client.create_operation(
        {
            "type": "batch_inference",
            "params": {"model": model, "completion_window": completion_window, "sink_type": "datalab"},
            "src": [{"id": dataset_id, "version": dataset_version, "mapping": vision_batch_mapping()}],
            "dst": [],
        }
    )
    operation_id = operation["id"]
    _emit(on_event, {"event": "operation_created", "operation_id": operation_id, "status": operation.get("status")})
    operation = client.wait_operation(
        operation_id,
        poll_seconds=poll_seconds,
        timeout_seconds=timeout_seconds,
        on_poll=lambda op: _emit(
            on_event, {"event": "operation_poll", "operation_id": operation_id, "status": op.get("status")}
        ),
    )
    state: dict[str, Any] = {
        "route": "datalab",
        "model": model,
        "status": operation.get("status"),
        "input_dataset_id": dataset_id,
        "input_dataset_version": dataset_version,
        "operation_id": operation_id,
        "output_dataset_id": None,
        "output_file_id": None,
        "started_at": started_at,
        "finished_at": time.time(),
        "errors": [],
        "records": [],
    }
    if operation.get("status") != "succeeded":
        state["errors"] = client.operation_errors(operation_id)
        return state
    destination = operation.get("dst") or []
    if destination:
        state["output_dataset_id"] = destination[0]["id"]
        records = _jsonl_bytes_to_records(client.export_dataset(state["output_dataset_id"]))
    else:
        results = client.operation_results(operation_id)
        state["output_file_id"] = results.get("file_id")
        state["output_dataset_id"] = results.get("dataset_id") or results.get("id")
        if not state["output_file_id"] and not state["output_dataset_id"]:
            raise NebiusApiError("GET", f"/operations/{operation_id}/results", None, f"no result: {results}")
        records = (
            _jsonl_bytes_to_records(client.file_content(state["output_file_id"]))
            if state["output_file_id"]
            else _jsonl_bytes_to_records(client.export_dataset(state["output_dataset_id"]))
        )
    state["records"] = records
    _emit(on_event, {"event": "batch_completed", "route": "datalab", "records": len(records)})
    return state


def _run_openai_batch(
    client: NebiusBatchClient,
    rows: Sequence[dict[str, Any]],
    *,
    model: str,
    poll_seconds: float,
    timeout_seconds: float,
    on_event: Any,
) -> dict[str, Any]:
    started_at = time.time()
    request_rows = to_batch_request_rows(rows, model=model)
    jsonl = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in request_rows).encode()
    uploaded = client.upload_file(jsonl, f"nebius-batch-{int(started_at)}.jsonl")
    input_file_id = uploaded["id"]
    _emit(on_event, {"event": "file_uploaded", "file_id": input_file_id, "bytes": len(jsonl)})
    batch = client.create_batch(input_file_id, completion_window=LEGACY_COMPLETION_WINDOW)
    batch_id = batch["id"]
    _emit(on_event, {"event": "batch_created", "batch_id": batch_id, "status": batch.get("status")})
    batch = client.wait_batch(
        batch_id,
        poll_seconds=poll_seconds,
        timeout_seconds=timeout_seconds,
        on_poll=lambda value: _emit(
            on_event, {"event": "batch_poll", "batch_id": batch_id, "status": value.get("status")}
        ),
    )
    state: dict[str, Any] = {
        "route": "openai",
        "model": model,
        "status": batch.get("status"),
        "input_file_id": input_file_id,
        "batch_id": batch_id,
        "output_file_id": batch.get("output_file_id"),
        "error_file_id": batch.get("error_file_id"),
        "started_at": started_at,
        "finished_at": time.time(),
        "errors": [],
        "records": [],
    }
    if state["output_file_id"]:
        state["records"] = _jsonl_bytes_to_records(client.file_content(state["output_file_id"]))
    if state["error_file_id"]:
        state["errors"] = _jsonl_bytes_to_records(client.file_content(state["error_file_id"]))
    _emit(on_event, {"event": "batch_finished", "route": "openai", "records": len(state["records"])})
    return state


def _jsonl_bytes_to_records(content: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in content.decode("utf-8").splitlines() if line.strip()]


def summarize_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalized one-line-per-request view of either route's output records."""
    summaries: list[dict[str, Any]] = []
    for record in records:
        entries = record.get("results") if isinstance(record.get("results"), list) else [record]
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            summaries.append(
                {
                    "custom_id": entry.get("custom_id") or record.get("custom_id"),
                    "answer": extract_answer(entry),
                    "error": entry.get("error"),
                    "usage": entry.get("usage") or (entry.get("response") or {}).get("usage"),
                }
            )
    return summaries


def probe_batch_routes(
    client: NebiusBatchClient,
    *,
    model: str = DEFAULT_VISION_MODEL,
    timeout_seconds: float = 60.0,
) -> dict[str, Any]:
    """Attempt both batch routes with a one-row job and report whether the platform allows it."""
    rows = [
        {
            "custom_id": "probe-0",
            "messages": build_vision_messages("Reply with the single word: ok", "https://example.com/probe.jpg"),
            "max_tokens": 8,
        }
    ]
    evidence: dict[str, Any] = {"model": model, "routes": {}}
    for route in ("datalab", "openai"):
        try:
            state = run_batch(
                client, rows, model=model, route=route, timeout_seconds=timeout_seconds, poll_seconds=2.0
            )
            evidence["routes"][route] = {"available": True, "status": state.get("status"), "state": state}
        except BatchUnavailableError as error:
            attempt = error.attempts[0]
            evidence["routes"][route] = {
                "available": False,
                "status": attempt.get("status"),
                "detail": attempt.get("detail"),
            }
        except NebiusApiError as error:
            evidence["routes"][route] = {"available": False, "status": error.status, "detail": error.detail}
        except TimeoutError as error:
            evidence["routes"][route] = {"available": None, "detail": str(error)}
    evidence["available"] = any(route.get("available") for route in evidence["routes"].values())
    return evidence


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    probe = subparsers.add_parser("probe", help="check whether the platform accepts batch jobs on either route")
    probe.add_argument("--model", default=DEFAULT_VISION_MODEL)
    probe.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    args = parser.parse_args(argv)
    client = NebiusBatchClient(resolve_api_key(env_file=args.env_file))
    evidence = probe_batch_routes(client, model=args.model)
    print(json.dumps(evidence, indent=2, ensure_ascii=False))
    return 0 if evidence["available"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
