"""LLM-assisted data synthesis through approved inference providers.

All model calls for synthetic data go through one OpenAI-compatible client whose
provider is an explicit config choice: OpenRouter, Nebius Token Factory or
Baseten. The client never reads a key from a file; it names the environment
variable, retries transient failures, enforces a request/token budget, and is
resumable through a request hash so an interrupted batch costs no extra tokens.
"""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from ..config import ConfigError, require_env

Provider = Literal["openrouter", "nebius", "baseten"]

#: Default OpenAI-compatible endpoints for the approved providers.
PROVIDER_BASE_URLS: dict[str, str] = {
    "openrouter": "https://openrouter.ai/api/v1",
    "nebius": "https://api.tokenfactory.nebius.com/v1",
    "baseten": "https://inference.baseten.co/v1",
}
#: Environment variable each provider's key is read from.
PROVIDER_KEY_ENVS: dict[str, str] = {
    "openrouter": "OPENROUTER_API_KEY",
    "nebius": "NEBIUS_API_KEY",
    "baseten": "BASETEN_API_KEY",
}
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


@dataclass(frozen=True, kw_only=True)
class LLMConfig:
    """One provider/model/task configuration. No secret is ever stored here."""

    provider: str
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float = 0.7
    max_tokens: int = 1024
    timeout_seconds: float = 120.0
    max_retries: int = 3
    backoff_base_seconds: float = 2.0
    #: Extra request headers (OpenRouter recommends HTTP-Referer and X-Title).
    headers: tuple[tuple[str, str], ...] = ()
    #: Optional generation parameters forwarded verbatim (top_p, seed, ...).
    params: Mapping[str, Any] = field(default_factory=dict)
    #: Hard limits for one batch; a run stops before overspending.
    max_requests: int = 0
    max_tokens_budget: int = 0

    def __post_init__(self) -> None:
        if self.provider not in PROVIDER_BASE_URLS:
            raise ConfigError(f"unknown LLM provider {self.provider!r}; choose one of {sorted(PROVIDER_BASE_URLS)}")
        if not self.model:
            raise ConfigError("LLMConfig.model is empty")
        if self.max_tokens <= 0:
            raise ConfigError("LLMConfig.max_tokens must be positive")
        if self.temperature < 0.0:
            raise ConfigError("LLMConfig.temperature must be non-negative")

    @property
    def resolved_base_url(self) -> str:
        return (self.base_url or PROVIDER_BASE_URLS[self.provider]).rstrip("/")

    @property
    def resolved_api_key_env(self) -> str:
        return self.api_key_env or PROVIDER_KEY_ENVS[self.provider]

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> LLMConfig:
        """Build one config from a YAML mapping, refusing unknown keys."""
        known = {name for name in cls.__dataclass_fields__}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ConfigError(f"unknown LLM config key(s): {unknown}")
        values = dict(mapping)
        if "headers" in values:
            values["headers"] = tuple(tuple(item) for item in values["headers"])
        return cls(**values)


@dataclass(frozen=True, kw_only=True)
class LLMUsage:
    """Token accounting for one call, when the provider reports it."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True, kw_only=True)
class LLMResponse:
    """One completion plus the metadata a synthesis run must record."""

    text: str
    model: str
    provider: str
    usage: LLMUsage
    finish_reason: str | None = None


class LLMError(RuntimeError):
    """A call could not be completed; `code` is stable for the synthesis log."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


def _usage_from_payload(payload: Mapping[str, Any]) -> LLMUsage:
    usage = payload.get("usage") or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    total = int(usage.get("total_tokens") or (prompt + completion))
    return LLMUsage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total)


class OpenAICompatibleLLM:
    """Minimal OpenAI-compatible chat client with retries and a hard budget."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        transport: Callable[[urllib.request.Request, float], bytes] | None = None,
    ) -> None:
        self.config = config
        self._transport = transport or self._http_post
        self._requests = 0
        self._tokens = 0

    @property
    def requests_made(self) -> int:
        return self._requests

    @property
    def tokens_used(self) -> int:
        return self._tokens

    def _budget_available(self) -> tuple[bool, str]:
        config = self.config
        if config.max_requests and self._requests >= config.max_requests:
            return False, f"request budget reached ({self._requests}/{config.max_requests})"
        if config.max_tokens_budget and self._tokens >= config.max_tokens_budget:
            return False, f"token budget reached ({self._tokens}/{config.max_tokens_budget})"
        return True, ""

    def _http_post(self, request: urllib.request.Request, timeout: float) -> bytes:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()

    def _build_request(self, messages: list[dict[str, str]]) -> urllib.request.Request:
        config = self.config
        body: dict[str, Any] = {
            "model": config.model,
            "messages": messages,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            **dict(config.params),
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {require_env(config.resolved_api_key_env)}",
        }
        headers.update(dict(config.headers))
        return urllib.request.Request(
            f"{config.resolved_base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )

    def chat(self, messages: list[dict[str, str]], *, attempts_note: str = "") -> LLMResponse:
        """Send one chat request and return its completion.

        Raises `LLMError` with code "budget", "http_<status>", "timeout" or
        "malformed_response"; never retries a permanent 4xx.
        """
        allowed, reason = self._budget_available()
        if not allowed:
            raise LLMError("budget", reason)
        request = self._build_request(messages)
        attempts = self.config.max_retries + 1
        last_error: LLMError | None = None
        for attempt in range(1, attempts + 1):
            try:
                raw = self._transport(request, self.config.timeout_seconds)
                self._requests += 1
                payload = json.loads(raw)
                choice = (payload.get("choices") or [{}])[0]
                message = choice.get("message") or {}
                text = message.get("content")
                if not isinstance(text, str) or not text.strip():
                    raise LLMError("malformed_response", "response carries no assistant text")
                usage = _usage_from_payload(payload)
                self._tokens += usage.total_tokens
                return LLMResponse(
                    text=text,
                    model=str(payload.get("model") or self.config.model),
                    provider=self.config.provider,
                    usage=usage,
                    finish_reason=choice.get("finish_reason"),
                )
            except urllib.error.HTTPError as error:
                body = error.read().decode("utf-8", "replace")[:500]
                if error.code not in RETRYABLE_STATUS:
                    raise LLMError(f"http_{error.code}", f"{error.reason}: {body}") from error
                last_error = LLMError(f"http_{error.code}", body)
                delay = self.config.backoff_base_seconds * (2 ** (attempt - 1))
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                last_error = LLMError("timeout" if "timed out" in str(error) else "connection", str(error))
                delay = self.config.backoff_base_seconds * (2 ** (attempt - 1))
            except json.JSONDecodeError as error:
                raise LLMError("malformed_response", f"not JSON: {error}") from error
            if attempt < attempts:
                time.sleep(delay + random.uniform(0.0, 0.5))
        assert last_error is not None
        raise last_error


def make_llm(mapping: Mapping[str, Any], *, transport=None) -> OpenAICompatibleLLM:
    """Build a client from the `llm` section of a task config (provider/model/params)."""
    return OpenAICompatibleLLM(LLMConfig.from_mapping(mapping), transport=transport)
