"""VLM provider client tests: request shape, retries, accounting and config resolution.

Every test runs against a threaded local HTTP server standing in for the provider, so
the suite never touches a real endpoint or a real key. Only `custom` provider configs
point at the fake server; the hosted-provider tests build a client and inspect its
resolved config without sending a request.
"""

from __future__ import annotations

import base64
import json
import threading
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from thai_spatial.vlm import providers
from thai_spatial.vlm.contracts import VisionProviderError, VisionRequest
from thai_spatial.vlm.providers import (
    MODEL_ENV_VAR,
    PROVIDER_BASE_URLS,
    PROVIDER_KEY_ENVS,
    PROVIDER_NAMES,
    OpenAICompatibleVisionClient,
    ProviderConfig,
    VisionProviderConfigError,
    build_client,
)

TEST_KEY_ENV = "TEST_VLM_API_KEY"
TEST_KEY = "test-key"
DEFAULT_TEXT = '{"ok": true}'


def _completion_body(
    text: str = DEFAULT_TEXT,
    *,
    usage: dict[str, int] | None = None,
    model: str = "fake-vlm-2026",
) -> bytes:
    return json.dumps(
        {
            "model": model,
            "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": usage or {"prompt_tokens": 100, "completion_tokens": 50},
        }
    ).encode()


class _FakeProvider:
    """A local OpenAI-compatible endpoint that records requests and replays queued responses."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.responses: deque[tuple[int, dict[str, str], bytes]] = deque()
        self.default_body = _completion_body()
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/v1"

    def enqueue(
        self,
        status: int = 200,
        *,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
    ) -> None:
        self.responses.append((status, headers or {}, self.default_body if body is None else body))

    def enqueue_disconnect(self) -> None:
        self.responses.append((-1, {}, b""))

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5.0)

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        provider = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                provider.requests.append(
                    {
                        "path": self.path,
                        "headers": {name.lower(): value for name, value in self.headers.items()},
                        "body": json.loads(raw),
                    }
                )
                try:
                    status, headers, body = provider.responses.popleft()
                except IndexError:
                    status, headers, body = 200, {}, provider.default_body
                if status < 0:
                    self.close_connection = True
                    return
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        return Handler


@pytest.fixture()
def provider() -> Iterator[_FakeProvider]:
    fake = _FakeProvider()
    try:
        yield fake
    finally:
        fake.close()


def _client(fake: _FakeProvider, **overrides: Any) -> OpenAICompatibleVisionClient:
    config: dict[str, Any] = {
        "name": "custom",
        "base_url": fake.base_url,
        "api_key_env": TEST_KEY_ENV,
        "model": "fake-vlm",
        "price_input_per_mtok": 1.0,
        "price_output_per_mtok": 2.0,
        "max_retries": 2,
        "timeout_seconds": 5.0,
    }
    config.update(overrides)
    client = build_client(config, {TEST_KEY_ENV: TEST_KEY})
    assert isinstance(client, OpenAICompatibleVisionClient)
    return client


def _request(image_path: Path | str = "", **overrides: Any) -> VisionRequest:
    values: dict[str, Any] = {
        "model": "fake-vlm",
        "system_prompt": "You write Thai spatial questions.",
        "user_prompt": "อธิบายภาพนี้",
        "image_path": str(image_path),
        "temperature": 0.1,
        "max_tokens": 64,
    }
    values.update(overrides)
    return VisionRequest(**values)


def _write_image(path: Path, image_format: str = "PNG") -> Path:
    Image.new("RGB", (8, 8), (12, 34, 56)).save(path, format=image_format)
    return path


def _sent_image_url(fake: _FakeProvider, index: int = -1) -> str:
    content = fake.requests[index]["body"]["messages"][1]["content"]
    image_part = next(part for part in content if part["type"] == "image_url")
    return image_part["image_url"]["url"]


def test_request_shape_headers_and_accounting(provider: _FakeProvider, tmp_path: Path) -> None:
    image = _write_image(tmp_path / "scene.png")
    client = _client(provider, extra_headers={"X-Title": "thai-spatial"})
    response = client.complete(_request(image))

    request = provider.requests[0]
    assert request["path"] == "/v1/chat/completions"
    headers = request["headers"]
    assert headers["authorization"] == f"Bearer {TEST_KEY}"
    assert headers["content-type"] == "application/json"
    assert headers["user-agent"] == "thai-spatial-vlm/0.1"
    assert headers["x-title"] == "thai-spatial"

    body = request["body"]
    assert body["model"] == "fake-vlm"
    assert body["temperature"] == 0.1
    assert body["max_tokens"] == 64
    assert body["response_format"] == {"type": "json_object"}
    system_message, user_message = body["messages"]
    assert system_message == {"role": "system", "content": "You write Thai spatial questions."}
    assert user_message["role"] == "user"
    text_part, image_part = user_message["content"]
    assert text_part == {"type": "text", "text": "อธิบายภาพนี้"}
    assert image_part == {"type": "image_url", "image_url": {"url": _sent_image_url(provider)}}
    image_url = image_part["image_url"]["url"]
    assert image_url.startswith("data:image/png;base64,")
    assert base64.b64decode(image_url.split(",", 1)[1]) == image.read_bytes()

    assert response.text == DEFAULT_TEXT
    assert response.payload == {"ok": True}
    assert response.provider == "custom"
    assert response.model == "fake-vlm-2026"
    assert (response.tokens_in, response.tokens_out) == (100, 50)
    assert response.cost_usd == pytest.approx(100 / 1_000_000 + 50 / 1_000_000 * 2.0)
    assert response.latency_seconds >= 0.0


@pytest.mark.parametrize(
    ("image_format", "filename", "mime_type"),
    [
        ("PNG", "misleading.jpg", "image/png"),
        ("JPEG", "photo.jpeg", "image/jpeg"),
        ("WEBP", "photo.webp", "image/webp"),
        ("GIF", "photo.gif", "image/gif"),
    ],
)
def test_image_format_is_detected_from_content(
    provider: _FakeProvider, tmp_path: Path, image_format: str, filename: str, mime_type: str
) -> None:
    image = _write_image(tmp_path / filename, image_format)
    response = _client(provider).complete(_request(image))

    image_url = _sent_image_url(provider)
    assert image_url.startswith(f"data:{mime_type};base64,")
    assert base64.b64decode(image_url.split(",", 1)[1]) == image.read_bytes()
    assert response.payload == {"ok": True}


def test_response_format_switches_between_json_object_and_json_schema(provider: _FakeProvider, tmp_path: Path) -> None:
    image = _write_image(tmp_path / "scene.png")
    schema = {"type": "object", "properties": {"image_suitability": {"type": "string"}}}

    _client(provider).complete(_request(image, response_schema=schema))
    assert provider.requests[-1]["body"]["response_format"] == {"type": "json_object"}

    strict = _client(provider, supports_json_schema=True)
    strict.complete(_request(image, response_schema=schema))
    assert provider.requests[-1]["body"]["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "vlm_output", "schema": schema, "strict": True},
    }

    strict.complete(_request(image))
    assert provider.requests[-1]["body"]["response_format"] == {"type": "json_object"}


def test_alternate_usage_names_and_fenced_payload_are_parsed(provider: _FakeProvider, tmp_path: Path) -> None:
    provider.enqueue(
        body=_completion_body(
            '```json\n{"answer_th": "ใช่"}\n```',
            usage={"input_tokens": 10, "output_tokens": 5},
        )
    )
    image = _write_image(tmp_path / "scene.png")
    response = _client(provider).complete(_request(image))

    assert response.payload == {"answer_th": "ใช่"}
    assert (response.tokens_in, response.tokens_out) == (10, 5)
    assert response.cost_usd == pytest.approx(10 / 1_000_000 + 5 / 1_000_000 * 2.0)


def test_request_model_overrides_the_configured_default(provider: _FakeProvider, tmp_path: Path) -> None:
    image = _write_image(tmp_path / "scene.png")
    client = _client(provider)

    client.complete(_request(image, model="vendor/other-vlm"))
    assert provider.requests[-1]["body"]["model"] == "vendor/other-vlm"

    client.complete(_request(image, model=""))
    assert provider.requests[-1]["body"]["model"] == "fake-vlm"


def test_429_retry_after_is_respected_then_succeeds(
    provider: _FakeProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    delays: list[float] = []
    monkeypatch.setattr(providers.time, "sleep", delays.append)
    provider.enqueue(status=429, headers={"Retry-After": "0"})
    response = _client(provider, max_retries=2).complete(_request(_write_image(tmp_path / "scene.png")))

    assert response.payload == {"ok": True}
    assert len(provider.requests) == 2
    assert delays == [0.0]


def test_dropped_connection_is_retried_with_backoff(
    provider: _FakeProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    delays: list[float] = []
    monkeypatch.setattr(providers.time, "sleep", delays.append)
    provider.enqueue_disconnect()
    response = _client(provider, max_retries=1).complete(_request(_write_image(tmp_path / "scene.png")))

    assert response.payload == {"ok": True}
    assert len(provider.requests) == 2
    assert delays == [1.0]


def test_retryable_status_exhausts_max_retries(provider: _FakeProvider, tmp_path: Path) -> None:
    for _ in range(3):
        provider.enqueue(status=503, headers={"Retry-After": "0"})
    with pytest.raises(VisionProviderError, match="after 3 attempt"):
        _client(provider, max_retries=2).complete(_request(_write_image(tmp_path / "scene.png")))
    assert len(provider.requests) == 3


def test_permanent_4xx_is_not_retried_and_names_the_key_variable(provider: _FakeProvider, tmp_path: Path) -> None:
    provider.enqueue(status=401, body=b'{"error": {"message": "invalid api key"}}')
    with pytest.raises(VisionProviderError) as caught:
        _client(provider, max_retries=3).complete(_request(_write_image(tmp_path / "scene.png")))

    message = str(caught.value)
    assert "HTTP 401" in message
    assert TEST_KEY_ENV in message
    assert TEST_KEY not in message
    assert len(provider.requests) == 1


@pytest.mark.parametrize(
    ("body", "match"),
    [
        (b"<html>not json</html>", "non-JSON"),
        (json.dumps({"choices": []}).encode(), "no choices"),
        (json.dumps({"choices": [{"message": {"content": ""}}]}).encode(), "no assistant text"),
    ],
)
def test_malformed_response_envelope_is_loud(provider: _FakeProvider, tmp_path: Path, body: bytes, match: str) -> None:
    provider.enqueue(body=body)
    client = _client(provider)
    with pytest.raises(VisionProviderError, match=match):
        client.complete(_request(_write_image(tmp_path / "scene.png")))


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("not json at all", "JSON contract"),
        ("```json\n[1, 2]\n```", "JSON object"),
    ],
)
def test_content_outside_the_json_contract_is_a_provider_error(
    provider: _FakeProvider, tmp_path: Path, content: str, match: str
) -> None:
    provider.enqueue(body=_completion_body(content))
    client = _client(provider)
    with pytest.raises(VisionProviderError, match=match):
        client.complete(_request(_write_image(tmp_path / "scene.png")))


def test_encoded_image_is_cached_until_the_file_changes(
    provider: _FakeProvider, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = _write_image(tmp_path / "scene.png")
    opens = {"count": 0}
    original_open = Image.open

    def counting_open(*args: Any, **kwargs: Any) -> Image.Image:
        opens["count"] += 1
        return original_open(*args, **kwargs)

    monkeypatch.setattr(Image, "open", counting_open)
    client = _client(provider)
    client.complete(_request(image))
    client.complete(_request(image))

    assert opens["count"] == 1
    assert _sent_image_url(provider, 0) == _sent_image_url(provider, 1)

    Image.new("RGB", (9, 9), (1, 2, 3)).save(image)
    client.complete(_request(image))
    assert opens["count"] == 2
    assert _sent_image_url(provider, 2) != _sent_image_url(provider, 0)


def test_unsupported_or_unreadable_image_fails_before_any_request(provider: _FakeProvider, tmp_path: Path) -> None:
    bmp = tmp_path / "scene.bmp"
    Image.new("RGB", (8, 8)).save(bmp, format="BMP")
    not_an_image = tmp_path / "not-an-image.png"
    not_an_image.write_text("hello", encoding="utf-8")
    client = _client(provider)

    with pytest.raises(VisionProviderError, match="unsupported format BMP"):
        client.complete(_request(bmp))
    with pytest.raises(VisionProviderError, match="cannot be decoded"):
        client.complete(_request(not_an_image))
    with pytest.raises(VisionProviderError, match="cannot be read"):
        client.complete(_request(tmp_path / "absent.png"))
    with pytest.raises(VisionProviderError, match="image_path is empty"):
        client.complete(_request(image_path=""))
    assert provider.requests == []


def test_client_is_shared_safely_across_threads(provider: _FakeProvider, tmp_path: Path) -> None:
    image = _write_image(tmp_path / "scene.png")
    client = _client(provider)
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(lambda _: client.complete(_request(image)), range(6)))

    assert all(response.payload == {"ok": True} for response in responses)
    assert len(provider.requests) == 6


def test_provider_tables_cover_every_supported_provider() -> None:
    hosted = set(PROVIDER_NAMES) - {"custom"}
    assert set(PROVIDER_BASE_URLS) == hosted
    assert set(PROVIDER_KEY_ENVS) == hosted


@pytest.mark.parametrize("name", sorted(PROVIDER_BASE_URLS))
def test_build_client_uses_hosted_provider_defaults(name: str) -> None:
    key_env = PROVIDER_KEY_ENVS[name]
    client = build_client({"provider": name, "model": "vendor/model-v1"}, {key_env: TEST_KEY})

    assert isinstance(client, OpenAICompatibleVisionClient)
    assert client.provider == name
    assert client.config.base_url == PROVIDER_BASE_URLS[name]
    assert client.config.api_key_env == key_env
    assert client.config.model == "vendor/model-v1"
    assert client.config.price_input_per_mtok == 0.0
    assert client.config.timeout_seconds == 120.0
    assert client.config.max_retries == 3


def test_build_client_reads_model_from_env_and_defaults_the_provider() -> None:
    client = build_client(None, {"OPENROUTER_API_KEY": TEST_KEY, MODEL_ENV_VAR: "vendor/model-v2"})

    assert isinstance(client, OpenAICompatibleVisionClient)
    assert client.provider == "openrouter"
    assert client.config.model == "vendor/model-v2"


def test_build_client_accepts_provider_and_headers_aliases() -> None:
    client = build_client(
        {"provider": "openai", "model": "vendor/model-v1", "headers": {"X-Title": "thai-spatial"}},
        {"OPENAI_API_KEY": TEST_KEY},
    )

    assert isinstance(client, OpenAICompatibleVisionClient)
    assert client.config.name == "openai"
    assert client.config.extra_headers == {"X-Title": "thai-spatial"}


def test_build_client_rejects_a_missing_model() -> None:
    with pytest.raises(VisionProviderConfigError, match=MODEL_ENV_VAR):
        build_client({"provider": "nebius"}, {"NEBIUS_API_KEY": TEST_KEY})


def test_build_client_rejects_a_missing_key() -> None:
    with pytest.raises(VisionProviderConfigError, match="OPENROUTER_API_KEY"):
        build_client({"provider": "openrouter", "model": "vendor/model-v1"}, {})


def test_build_client_rejects_unknown_or_conflicting_fields() -> None:
    with pytest.raises(VisionProviderConfigError, match="unknown VLM provider"):
        build_client({"provider": "elsewhere", "model": "vendor/model-v1"}, {})
    with pytest.raises(VisionProviderConfigError, match="unknown VLM provider config key"):
        build_client({"provider": "openai", "model": "m", "nonsense": 1}, {"OPENAI_API_KEY": TEST_KEY})
    with pytest.raises(VisionProviderConfigError, match="sets both 'provider' and 'name'"):
        build_client({"name": "openai", "provider": "openai", "model": "m"}, {"OPENAI_API_KEY": TEST_KEY})


def test_custom_provider_needs_base_url_and_key_env() -> None:
    with pytest.raises(VisionProviderConfigError, match="base_url"):
        build_client({"provider": "custom", "model": "m", "api_key_env": "CUSTOM_KEY"}, {"CUSTOM_KEY": TEST_KEY})
    with pytest.raises(VisionProviderConfigError, match="api_key_env"):
        build_client({"provider": "custom", "model": "m", "base_url": "http://127.0.0.1:9/v1"}, {})


def test_provider_config_accepts_the_provider_keyword_alias() -> None:
    config = ProviderConfig(
        provider="openrouter",
        model="z-ai/glm-5.3-flash",
        price_input_per_mtok=0.15,
        price_output_per_mtok=0.5,
        supports_json_schema=True,
    )
    client = build_client(config, {"OPENROUTER_API_KEY": TEST_KEY})

    assert isinstance(client, OpenAICompatibleVisionClient)
    assert config.name == config.provider == "openrouter"
    assert client.provider == "openrouter"
    assert client.config.base_url == PROVIDER_BASE_URLS["openrouter"]

    with pytest.raises(VisionProviderConfigError, match="sets both"):
        ProviderConfig(name="openrouter", provider="nebius", model="m")
    with pytest.raises(VisionProviderConfigError, match="VLM provider is empty"):
        ProviderConfig(model="m")


def test_provider_config_validates_its_fields() -> None:
    config = ProviderConfig(name="nebius", model="vendor/model-v1")
    assert config.base_url == PROVIDER_BASE_URLS["nebius"]
    assert config.api_key_env == PROVIDER_KEY_ENVS["nebius"]

    with pytest.raises(VisionProviderConfigError, match="timeout_seconds"):
        ProviderConfig(name="openai", model="m", timeout_seconds=0.0)
    with pytest.raises(VisionProviderConfigError, match="prices"):
        ProviderConfig(name="openai", model="m", price_output_per_mtok=-1.0)
    with pytest.raises(VisionProviderConfigError, match="max_retries"):
        ProviderConfig(name="openai", model="m", max_retries=-1)
