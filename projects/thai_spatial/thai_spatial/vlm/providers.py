"""OpenAI-compatible multimodal clients for the VLM generation, solver and critic stages.

`complete()` posts one system prompt, user prompt and base64 image data URL, then returns
the parsed JSON payload with token, cost and latency accounting. Keys come from the
environment variables `ProviderConfig` names; no secret or paid model is ever defaulted.
"""

from __future__ import annotations

import base64
import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Literal, get_args

from PIL import Image, UnidentifiedImageError

from .contracts import (
    StructuredVisionClient,
    VisionProviderError,
    VisionRequest,
    VisionResponse,
    VlmOutputError,
    loads_provider_json,
)

ProviderName = Literal["openrouter", "nebius", "baseten", "deepseek", "mistral", "openai", "custom"]
#: Every provider name `ProviderConfig` accepts, derived from the `ProviderName` literal.
PROVIDER_NAMES: tuple[str, ...] = get_args(ProviderName)

#: Default OpenAI-compatible API roots; `custom` always needs an explicit base_url.
PROVIDER_BASE_URLS: dict[str, str] = {
    "openrouter": "https://openrouter.ai/api/v1",
    "nebius": "https://api.tokenfactory.nebius.com/v1",
    "baseten": "https://inference.baseten.co/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "mistral": "https://api.mistral.ai/v1",
    "openai": "https://api.openai.com/v1",
}
#: Environment variable each hosted provider's key is read from.
PROVIDER_KEY_ENVS: dict[str, str] = {
    "openrouter": "OPENROUTER_API_KEY",
    "nebius": "NEBIUS_API_KEY",
    "baseten": "BASETEN_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "openai": "OPENAI_API_KEY",
}
#: Exact model id per client; there is deliberately no model default.
MODEL_ENV_VAR = "VLM_MODEL"
#: Provider chosen when a config mapping omits one.
PROVIDER_ENV_VAR = "VLM_PROVIDER"
DEFAULT_PROVIDER = "openrouter"
USER_AGENT = "thai-spatial-vlm/0.1"
#: HTTP statuses retried with backoff; every other 4xx fails immediately.
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
#: Image formats accepted as a data URL, keyed by the format Pillow reads from the bytes.
_IMAGE_MIME_BY_FORMAT: dict[str, str] = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
    "GIF": "image/gif",
}
#: A provider config key may use these aliases for the dataclass field of the same meaning.
_CONFIG_ALIASES: dict[str, str] = {"provider": "name", "headers": "extra_headers"}
_HTTP_REMEDIES: dict[int, str] = {
    400: "fix the request body; this status is not retried",
    401: "check that environment variable {api_key_env} holds a valid provider key",
    403: "the key in {api_key_env} is not allowed to use this model; request access from the provider",
    404: "check base_url {base_url} and the model id",
    422: "fix the request body; this status is not retried",
}
_IMAGE_CACHE_MAX_ENTRIES = 64
_BACKOFF_BASE_SECONDS = 1.0
_MAX_RETRY_AFTER_SECONDS = 30.0
_ERROR_DETAIL_LIMIT = 400


class VisionProviderConfigError(VisionProviderError, ValueError):
    """A client cannot be built: unknown provider, missing key or missing model."""


@dataclass(frozen=True, kw_only=True)
class ProviderConfig:
    """One OpenAI-compatible endpoint and the exact model it serves; never holds the secret."""

    name: str = ""
    #: Alias for `name`: task configs and the generation CLI spell the choice `provider`.
    provider: str = field(default="", repr=False, compare=False)
    model: str = ""
    base_url: str = ""
    api_key_env: str = ""
    price_input_per_mtok: float = 0.0
    price_output_per_mtok: float = 0.0
    timeout_seconds: float = 120.0
    max_retries: int = 3
    extra_headers: Mapping[str, str] = field(default_factory=dict)
    supports_json_schema: bool = False
    #: OpenRouter/Nebius-compatible reasoning toggle; None leaves the model default.
    reasoning_enabled: bool | None = None

    def __post_init__(self) -> None:
        if self.name and self.provider and self.name.strip().lower() != self.provider.strip().lower():
            raise VisionProviderConfigError(
                f"provider config sets both name={self.name!r} and provider={self.provider!r}; keep one"
            )
        name = (self.name or self.provider).strip().lower()
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "provider", name)
        if not name:
            raise VisionProviderConfigError(
                f"VLM provider is empty; set name (or provider) to one of: {', '.join(sorted(PROVIDER_NAMES))}"
            )
        if name not in PROVIDER_NAMES:
            raise VisionProviderConfigError(
                f"unknown VLM provider {name!r}; choose one of: {', '.join(sorted(PROVIDER_NAMES))}"
            )
        model = self.model.strip()
        object.__setattr__(self, "model", model)
        if not model:
            raise VisionProviderConfigError(
                f"VLM model is empty for provider {name!r}; set {MODEL_ENV_VAR} or the config's 'model' to the "
                "provider's exact model id (no paid model is chosen by default)"
            )
        base_url = self.base_url.strip().rstrip("/") or PROVIDER_BASE_URLS.get(name, "")
        if not base_url:
            raise VisionProviderConfigError(
                f"provider {name!r} needs an explicit base_url, for example http://localhost:8000/v1"
            )
        object.__setattr__(self, "base_url", base_url)
        api_key_env = self.api_key_env.strip() or PROVIDER_KEY_ENVS.get(name, "")
        if not api_key_env:
            raise VisionProviderConfigError(
                f"provider {name!r} needs api_key_env naming the environment variable that holds its key"
            )
        object.__setattr__(self, "api_key_env", api_key_env)
        if self.price_input_per_mtok < 0.0 or self.price_output_per_mtok < 0.0:
            raise VisionProviderConfigError("provider token prices must be non-negative")
        if self.timeout_seconds <= 0.0:
            raise VisionProviderConfigError(f"timeout_seconds must be positive, got {self.timeout_seconds}")
        if self.max_retries < 0:
            raise VisionProviderConfigError(f"max_retries must be non-negative, got {self.max_retries}")
        object.__setattr__(self, "extra_headers", {str(key): str(value) for key, value in self.extra_headers.items()})


def _require_api_key(config: ProviderConfig, env: Mapping[str, str]) -> str:
    """Return the configured key from the environment, naming the variable when it is absent."""
    key = env.get(config.api_key_env, "").strip()
    if not key:
        raise VisionProviderConfigError(
            f"provider {config.name!r} names environment variable {config.api_key_env} but it is not set; "
            f"export {config.api_key_env} (or point api_key_env at the variable that holds the key)"
        )
    return key


def _setting(values: Mapping[str, Any], key: str, default: Any) -> Any:
    value = values.get(key)
    return default if value is None else value


def _headers_mapping(raw: Any) -> dict[str, str]:
    """Normalize an extra_headers mapping or a YAML list of pairs into a dict."""
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return {str(name): str(value) for name, value in raw.items()}
    if isinstance(raw, Sequence) and not isinstance(raw, str | bytes):
        try:
            return {str(name): str(value) for name, value in raw}
        except (TypeError, ValueError) as error:
            raise VisionProviderConfigError(
                "extra_headers must be a mapping or a list of [name, value] pairs"
            ) from error
    raise VisionProviderConfigError("extra_headers must be a mapping or a list of [name, value] pairs")


def _config_from_mapping(mapping: Mapping[str, Any], env: Mapping[str, str]) -> ProviderConfig:
    """Build one config from a mapping whose keys mirror `ProviderConfig` fields."""
    known = set(ProviderConfig.__dataclass_fields__) | set(_CONFIG_ALIASES)
    unknown = sorted(set(mapping) - known)
    if unknown:
        raise VisionProviderConfigError(
            f"unknown VLM provider config key(s) {unknown}; known keys are: {', '.join(sorted(known))}"
        )
    values = dict(mapping)
    for alias, field_name in _CONFIG_ALIASES.items():
        if alias in values:
            if field_name in values:
                raise VisionProviderConfigError(f"config sets both {alias!r} and {field_name!r}; keep one")
            values[field_name] = values.pop(alias)
    try:
        return ProviderConfig(
            name=str(values.get("name") or env.get(PROVIDER_ENV_VAR) or DEFAULT_PROVIDER),
            model=str(values.get("model") or env.get(MODEL_ENV_VAR) or ""),
            base_url=str(_setting(values, "base_url", "")),
            api_key_env=str(_setting(values, "api_key_env", "")),
            price_input_per_mtok=float(_setting(values, "price_input_per_mtok", 0.0)),
            price_output_per_mtok=float(_setting(values, "price_output_per_mtok", 0.0)),
            timeout_seconds=float(_setting(values, "timeout_seconds", 120.0)),
            max_retries=int(_setting(values, "max_retries", 3)),
            extra_headers=_headers_mapping(values.get("extra_headers")),
            supports_json_schema=bool(_setting(values, "supports_json_schema", False)),
        )
    except VisionProviderConfigError:
        raise
    except (TypeError, ValueError) as error:
        raise VisionProviderConfigError(f"invalid VLM provider config: {error}") from error


def _retry_after_seconds(header: str | None) -> float | None:
    """Parse a Retry-After value in seconds or as an HTTP date, capped at the backoff ceiling."""
    if not header:
        return None
    try:
        seconds = float(header)
    except ValueError:
        try:
            target = parsedate_to_datetime(header)
        except (TypeError, ValueError):
            return None
        if target.tzinfo is None:
            target = target.replace(tzinfo=UTC)
        seconds = (target - datetime.now(UTC)).total_seconds()
    return min(max(seconds, 0.0), _MAX_RETRY_AFTER_SECONDS)


def _token_count(usage: Mapping[str, Any], *names: str) -> int:
    """Read the first present token count; providers differ on the field name."""
    for name in names:
        value = usage.get(name)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0
    return 0


def _encode_image_data_url(path: Path) -> str:
    """Return a base64 data URL for one image file; the format comes from the bytes, not the suffix."""
    try:
        with Image.open(path) as image:
            image_format = (image.format or "").upper()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise VisionProviderError(
            f"image {path} cannot be decoded: {error}; remedy: check the file or re-download the source image"
        ) from error
    mime_type = _IMAGE_MIME_BY_FORMAT.get(image_format)
    if mime_type is None:
        supported = ", ".join(sorted(_IMAGE_MIME_BY_FORMAT))
        raise VisionProviderError(
            f"image {path} has unsupported format {image_format or 'unknown'}; supported formats are {supported}; "
            "remedy: convert the image to JPEG or PNG"
        )
    try:
        data = path.read_bytes()
    except OSError as error:
        raise VisionProviderError(
            f"image {path} cannot be read: {error}; remedy: check the file permissions"
        ) from error
    return f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"


class OpenAICompatibleVisionClient:
    """A minimal multimodal chat-completions client behind `StructuredVisionClient`.

    Instances are safe to share across threads: the only mutable state is the
    encoded-image cache, guarded by a lock.
    """

    provider: str

    def __init__(self, config: ProviderConfig, *, api_key: str | None = None) -> None:
        self.config = config
        self.provider = config.name
        self._api_key = api_key or _require_api_key(config, os.environ)
        self._request_headers = dict(config.extra_headers)
        self._image_cache: OrderedDict[tuple[str, int, int], str] = OrderedDict()
        self._cache_lock = threading.Lock()

    def complete(self, request: VisionRequest) -> VisionResponse:
        """Run one multimodal completion and return the parsed JSON with usage accounting.

        The body model is `request.model`, falling back to the configured model when the
        request leaves it empty. Raises `VisionProviderError` for image, transport, HTTP,
        envelope and contract failures; prices are those of the configured model.
        """
        if not request.image_path.strip():
            raise VisionProviderError(
                "VisionRequest.image_path is empty; remedy: pass the image file the stage grounds on"
            )
        model = request.model.strip() or self.config.model
        image_url = self._image_data_url(request.image_path)
        http_request = self._build_http_request(request, model, image_url)
        started = time.perf_counter()
        raw = self._post(http_request)
        latency = time.perf_counter() - started
        content, response_model, tokens_in, tokens_out = self._parse_completion(raw, model)
        try:
            payload = loads_provider_json(content)
        except VlmOutputError as error:
            raise VisionProviderError(
                f"{self.provider} model {response_model!r} returned content outside the JSON contract: {error}; "
                "remedy: retry, or check the prompt and response_schema"
            ) from error
        cost = (
            tokens_in / 1_000_000 * self.config.price_input_per_mtok
            + tokens_out / 1_000_000 * self.config.price_output_per_mtok
        )
        return VisionResponse(
            text=content,
            payload=payload,
            provider=self.provider,
            model=response_model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=cost,
            latency_seconds=latency,
        )

    def _build_http_request(self, request: VisionRequest, model: str, image_url: str) -> urllib.request.Request:
        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": request.user_prompt},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                },
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        }
        response_format = self._response_format(request)
        if response_format is not None:
            body["response_format"] = response_format
        if self.config.reasoning_enabled is not None and self.provider != "mistral":
            # Mistral rejects the OpenAI-style `reasoning` field.
            body["reasoning"] = {"enabled": bool(self.config.reasoning_enabled)}
        if self.provider == "deepseek":
            # Direct DeepSeek always reasons; the lowest effort keeps room for the
            # JSON answer and avoids returning only reasoning at the token cap.
            body["reasoning_effort"] = "low"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }
        headers.update(self._request_headers)
        return urllib.request.Request(
            f"{self.config.base_url}/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )

    def _response_format(self, request: VisionRequest) -> dict[str, Any] | None:
        # DeepSeek's chat endpoint returns an empty assistant message when a
        # json_object response format accompanies an image; the prompt contract
        # already requests JSON, so leave the field off for this provider.
        if self.provider == "deepseek":
            return None
        if self.provider == "mistral":
            # Mistral's strict schema mode was truncating/contradicting long generator
            # payloads; JSON mode kept the response parseable in probes.
            return {"type": "json_object"}
        if request.response_schema is not None and self.config.supports_json_schema:
            return {
                "type": "json_schema",
                "json_schema": {"name": "vlm_output", "schema": request.response_schema, "strict": True},
            }
        return {"type": "json_object"}

    def _image_data_url(self, image_path: str) -> str:
        path = Path(image_path)
        try:
            stat = path.stat()
        except OSError as error:
            raise VisionProviderError(f"image {path} cannot be read: {error}; remedy: check the image path") from error
        key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
        with self._cache_lock:
            cached = self._image_cache.get(key)
            if cached is not None:
                self._image_cache.move_to_end(key)
                return cached
        data_url = _encode_image_data_url(path)
        with self._cache_lock:
            self._image_cache[key] = data_url
            while len(self._image_cache) > _IMAGE_CACHE_MAX_ENTRIES:
                self._image_cache.popitem(last=False)
        return data_url

    def _post(self, request: urllib.request.Request) -> bytes:
        attempts = self.config.max_retries + 1
        last_error = "no attempt was made"
        for attempt in range(attempts):
            try:
                with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                    return response.read()
            except urllib.error.HTTPError as error:
                detail = self._error_detail(error)
                if error.code not in RETRYABLE_STATUS:
                    raise self._http_error(error.code, detail) from error
                last_error = f"HTTP {error.code}: {detail}" if detail else f"HTTP {error.code}"
                delay = self._retry_delay(error, attempt)
            except OSError as error:
                last_error = f"{type(error).__name__}: {error}"
                delay = min(_BACKOFF_BASE_SECONDS * (2**attempt), _MAX_RETRY_AFTER_SECONDS)
            if attempt + 1 < attempts:
                time.sleep(delay)
        raise VisionProviderError(
            f"{self.provider} chat-completions at {self.config.base_url} failed after {attempts} attempt(s): "
            f"{last_error}; remedy: check the endpoint and network, then retry or raise max_retries"
        )

    def _http_error(self, status: int, detail: str) -> VisionProviderError:
        template = _HTTP_REMEDIES.get(status)
        if template is None:
            remedy = "fix the request; 4xx responses other than 429 are never retried"
        else:
            remedy = template.format(api_key_env=self.config.api_key_env, base_url=self.config.base_url)
        suffix = f": {detail}" if detail else ""
        return VisionProviderError(
            f"{self.provider} chat-completions at {self.config.base_url} returned HTTP {status}{suffix}; "
            f"remedy: {remedy}"
        )

    @staticmethod
    def _retry_delay(error: urllib.error.HTTPError, attempt: int) -> float:
        retry_after = _retry_after_seconds(error.headers.get("Retry-After") if error.headers else None)
        if retry_after is not None:
            return retry_after
        return min(_BACKOFF_BASE_SECONDS * (2**attempt), _MAX_RETRY_AFTER_SECONDS)

    @staticmethod
    def _error_detail(error: urllib.error.HTTPError) -> str:
        try:
            return error.read().decode("utf-8", "replace").strip()[:_ERROR_DETAIL_LIMIT]
        except (OSError, AttributeError):
            return ""
        finally:
            error.close()

    def _parse_completion(self, raw: bytes, model: str) -> tuple[str, str, int, int]:
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise VisionProviderError(
                f"{self.provider} returned a non-JSON chat-completions body of {len(raw)} bytes; "
                "remedy: retry the request"
            ) from error
        if not isinstance(payload, Mapping):
            raise VisionProviderError(f"{self.provider} returned {type(payload).__name__} instead of a JSON object")
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise VisionProviderError(
                f"{self.provider} response for model {model!r} has no choices; remedy: retry or check the model id"
            )
        choice = choices[0]
        message = choice.get("message") if isinstance(choice, Mapping) else None
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, str) or not content.strip():
            raise VisionProviderError(
                f"{self.provider} response for model {model!r} carries no assistant text; remedy: retry the request"
            )
        usage = payload.get("usage")
        usage = usage if isinstance(usage, Mapping) else {}
        reported_model = payload.get("model")
        response_model = reported_model if isinstance(reported_model, str) and reported_model else model
        return (
            content,
            response_model,
            _token_count(usage, "prompt_tokens", "input_tokens"),
            _token_count(usage, "completion_tokens", "output_tokens"),
        )


def build_client(
    config: Mapping[str, Any] | ProviderConfig | None = None,
    env: Mapping[str, str] = os.environ,
) -> StructuredVisionClient:
    """Build the multimodal client from a config mapping, a ProviderConfig or the environment.

    A mapping's keys mirror `ProviderConfig` fields, with `provider` and `headers` accepted
    as aliases. With no config the provider comes from `VLM_PROVIDER` (default openrouter)
    and the model from `VLM_MODEL`; the key is read from the named environment variable.
    A missing key or model raises `VisionProviderConfigError`, never a silently chosen
    paid model. A `ProviderConfig` is used as given and its key is resolved from `env`.
    """
    provider_config = config if isinstance(config, ProviderConfig) else _config_from_mapping(config or {}, env)
    return OpenAICompatibleVisionClient(provider_config, api_key=_require_api_key(provider_config, env))
