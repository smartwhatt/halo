"""Offline tests for the Nebius Token Factory batch client.

A local HTTP server stands in for the Token Factory API so both batch routes and the
platform-refusal path are exercised end to end without spending tokens. The tests fail if
the request shapes, polling state machine, result parsing or refusal reporting regress.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from scripts.nebius_batch_client import (
    BatchUnavailableError,
    NebiusBatchClient,
    extract_answer,
    manifest_vision_rows,
    run_batch,
    summarize_records,
)

ROWS = [
    {
        "custom_id": f"img_{index}",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image."},
                    {"type": "image_url", "image_url": {"url": f"https://example.com/{index}.jpg"}},
                ],
            }
        ],
        "max_tokens": 64,
    }
    for index in range(2)
]
BATCH_OUTPUT = {"custom_id": "img_0", "response": {"choices": [{"message": {"content": "two dogs"}}]}}
DATALAB_OUTPUT = {"custom_id": "img_0", "response": {"content": "two dogs"}}


class FakeNebiusApi:
    """Tiny stateful stand-in for the Token Factory files, batches and Data Lab endpoints."""

    def __init__(self, *, refuse_batches: bool = False) -> None:
        self.refuse_batches = refuse_batches
        self.datasets: dict[str, list[dict[str, Any]]] = {}
        self.uploads: dict[str, bytes] = {}
        self.batch_polls = 0
        self.operation_polls = 0
        self.requests: list[tuple[str, str]] = []
        self.file_counter = 0

    def handler(self) -> type[BaseHTTPRequestHandler]:
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:  # silence the test server
                pass

            def _raw_body(self) -> bytes:
                length = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(length) if length else b""

            def _json_body(self) -> dict[str, Any]:
                return json.loads(self._raw_body() or b"{}")

            def _send(self, status: int, payload: Any) -> None:
                body = json.dumps(payload).encode()
                self._send_bytes(status, body)

            def _send_bytes(self, status: int, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                path = self.path.split("?")[0]
                api.requests.append(("POST", path))
                if path == "/v1/files":
                    api.file_counter += 1
                    api.uploads[f"file-input-{api.file_counter}"] = self._raw_body()
                    self._send(200, {"id": f"file-input-{api.file_counter}", "object": "file", "purpose": "batch"})
                elif path == "/v1/batches":
                    if api.refuse_batches:
                        self._send(403, {"detail": "Creating new batch job is temporarily unavailable"})
                        return
                    self._send(200, {"id": "batch-1", "object": "batch", "status": "validating"})
                elif path == "/v1/datasets":
                    body = self._json_body()
                    dataset_id = f"dataset-{len(api.datasets)}"
                    api.datasets[dataset_id] = body.get("rows") or []
                    self._send(
                        200,
                        {
                            "id": dataset_id,
                            "status": "READY",
                            "current_version": "version-1",
                            "current_version_summary": {
                                "id": "version-1",
                                "row_count": len(api.datasets[dataset_id]),
                            },
                        },
                    )
                elif path == "/v1/operations":
                    if api.refuse_batches:
                        self._send(403, {"detail": "You don't have access to the resource or it does not exist"})
                        return
                    self._send(200, {"id": "operation-1", "type": "batch_inference", "status": "queued"})
                else:
                    self._send(404, {"detail": f"unknown path {path}"})

            def do_GET(self) -> None:
                path, _, query = self.path.partition("?")
                api.requests.append(("GET", path))
                if path == "/v1/batches/batch-1":
                    api.batch_polls += 1
                    if api.batch_polls == 1:
                        self._send(200, {"id": "batch-1", "status": "in_progress", "output_file_id": None})
                    else:
                        self._send(200, {"id": "batch-1", "status": "completed", "output_file_id": "file-output"})
                elif path == "/v1/files/file-output/content":
                    self._send_bytes(200, _jsonl([BATCH_OUTPUT]))
                elif path == "/v1/datasets/dataset-out/export":
                    assert "format=jsonl" in query
                    self._send_bytes(200, _jsonl([DATALAB_OUTPUT]))
                elif path == "/v1/operations/operation-1":
                    api.operation_polls += 1
                    if api.operation_polls == 1:
                        self._send(200, {"id": "operation-1", "status": "running", "dst": []})
                    else:
                        self._send(
                            200,
                            {
                                "id": "operation-1",
                                "status": "succeeded",
                                "dst": [{"id": "dataset-out", "version": "version-1"}],
                            },
                        )
                else:
                    self._send(404, {"detail": f"unknown path {path}"})

        return Handler


def _jsonl(records: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(record) + "\n" for record in records).encode()


def start_server(api: FakeNebiusApi) -> tuple[ThreadingHTTPServer, threading.Thread]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), api.handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def stop_server(server: ThreadingHTTPServer, thread: threading.Thread) -> None:
    server.shutdown()
    thread.join(timeout=5)


@pytest.fixture()
def fake_api() -> Iterator[tuple[FakeNebiusApi, ThreadingHTTPServer]]:
    api = FakeNebiusApi()
    server, thread = start_server(api)
    try:
        yield api, server
    finally:
        stop_server(server, thread)


@pytest.fixture()
def server(fake_api: tuple[FakeNebiusApi, ThreadingHTTPServer]) -> ThreadingHTTPServer:
    return fake_api[1]


@pytest.fixture()
def refusing_server() -> Iterator[ThreadingHTTPServer]:
    server, thread = start_server(FakeNebiusApi(refuse_batches=True))
    try:
        yield server
    finally:
        stop_server(server, thread)


def client_for(server: ThreadingHTTPServer) -> NebiusBatchClient:
    host, port = server.server_address
    return NebiusBatchClient("test-key", base_url=f"http://{host}:{port}/v1", timeout_seconds=5)


def test_openai_batch_route_polls_and_downloads_output(server: ThreadingHTTPServer) -> None:
    state = run_batch(client_for(server), ROWS, model="vision-model", route="openai", poll_seconds=0)
    assert state["route"] == "openai"
    assert state["status"] == "completed"
    assert state["batch_id"] == "batch-1"
    assert [record["custom_id"] for record in state["records"]] == ["img_0"]
    assert [summary["answer"] for summary in summarize_records(state["records"])] == ["two dogs"]


def test_datalab_batch_route_exports_result_dataset(
    fake_api: tuple[FakeNebiusApi, ThreadingHTTPServer],
) -> None:
    api, server = fake_api
    state = run_batch(client_for(server), ROWS, model="vision-model", route="datalab", poll_seconds=0)
    assert state["route"] == "datalab"
    assert state["status"] == "succeeded"
    assert state["output_dataset_id"] == "dataset-out"
    assert summarize_records(state["records"])[0]["answer"] == "two dogs"
    source_rows = api.datasets["dataset-0"]
    assert len(source_rows) == len(ROWS)
    assert source_rows[0]["messages"][0]["content"][1]["image_url"]["url"] == "https://example.com/0.jpg"


def test_batch_unavailable_records_every_route(refusing_server: ThreadingHTTPServer) -> None:
    with pytest.raises(BatchUnavailableError) as raised:
        run_batch(client_for(refusing_server), ROWS, model="vision-model", route="auto", poll_seconds=0)
    assert {attempt["route"] for attempt in raised.value.attempts} == {"datalab", "openai"}
    assert {attempt["status"] for attempt in raised.value.attempts} == {403}
    assert "temporarily unavailable" in json.dumps(raised.value.attempts)


def test_manifest_vision_rows_use_public_url_or_local_base64(tmp_path: Path) -> None:
    image = tmp_path / "images" / "sample.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"jpeg-bytes")
    url_row = {
        "image": {
            "image_id": "img_url",
            "file_url": "https://example.com/a.jpg",
            "content": {"storage_path": "images/sample.jpg"},
        }
    }
    base64_row = {"image_id": "img_base64", "content": {"storage_path": "images/sample.jpg"}}
    url_rows = manifest_vision_rows([url_row], prompt="p", data_root=tmp_path)
    assert url_rows[0]["custom_id"] == "img_url"
    assert url_rows[0]["messages"][0]["content"][1]["image_url"]["url"] == "https://example.com/a.jpg"
    base64_rows = manifest_vision_rows([base64_row], prompt="p", image_mode="base64", data_root=tmp_path)
    assert base64_rows[0]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_extract_answer_reads_both_record_shapes() -> None:
    assert extract_answer({"response": {"choices": [{"message": {"content": "chat"}}]}}) == "chat"
    assert extract_answer({"response": {"content": "text"}}) == "text"
    assert extract_answer({"response": {"body": {"choices": [{"message": {"content": "nested"}}]}}}) == "nested"
    assert extract_answer({"error": "boom"}) is None
