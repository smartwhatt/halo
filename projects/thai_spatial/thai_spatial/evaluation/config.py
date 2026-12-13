"""Typed evaluation settings loaded from `configs/eval/eval.yaml`.

The YAML is the single source of decoding defaults, request retries/timeouts,
extraction leniency, grouping switches and bootstrap settings. The strict answer
extraction policy is fixed in code (`ExtractionConfig()`); only the lenient
evaluation policy is configured here, because the training reward must stay
strict. Loading is strict (unknown keys and wrong scalar types raise), so a typo
cannot silently change the scoring configuration a run record claims.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from thai_spatial.config import ConfigError, content_hash, load_yaml
from thai_spatial.rewards.extraction import ExtractionConfig

#: Slices the CLI table can print; metrics.json always carries all of them.
GROUP_BY_CHOICES: tuple[str, ...] = (
    "domain",
    "difficulty",
    "task_type",
    "relation_family",
    "language",
    "answer_type",
)

_TOP_KEYS = frozenset(
    {
        "system_prompt",
        "prompt_version",
        "generation",
        "server",
        "extraction",
        "metrics",
        "text_only",
        "text_only_baseline",
    }
)
_GENERATION_KEYS = frozenset({"temperature", "top_p", "max_tokens"})
_SERVER_KEYS = frozenset(
    {"timeout_seconds", "max_retries", "backoff_initial_seconds", "backoff_max_seconds", "api_key_env", "concurrency"}
)
_METRICS_KEYS = frozenset({"bootstrap_samples", "ci_alpha", "group_by"})
_EXTRACTION_KEYS = frozenset({"mode", "lenient"})

#: Which accuracy columns a run records. `both` is the base-vs-trained comparison mode.
EXTRACTION_MODE_CHOICES: tuple[str, ...] = ("strict", "lenient", "both")
_ACCURACY_MODES_BY_EXTRACTION: dict[str, tuple[str, ...]] = {
    "strict": ("strict",),
    "lenient": ("lenient",),
    "both": ("strict", "lenient"),
}

#: The lenient policy's defaults when the YAML omits them; strict stays in code.
_LENIENT_EXTRACTION_DEFAULTS: dict[str, Any] = {
    "delimiters": ["<answer>", "</answer>"],
    "require_single": False,
    "allow_fallbacks": True,
    "fallbacks_compliant": True,
}


def _section(data: dict[str, Any], name: str, allowed: frozenset[str]) -> dict[str, Any]:
    value = data.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"eval config section {name!r} must be a mapping, got {type(value).__name__}")
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ConfigError(f"eval config section {name!r} has unknown key(s) {unknown}")
    return value


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"eval config {name} must be a non-empty string")
    return value


def _optional_text(name: str, value: Any) -> str | None:
    if value is None:
        return None
    return _text(name, value)


def _number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"eval config {name} must be a number, got {type(value).__name__}")
    return float(value)


def _integer(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"eval config {name} must be an integer, got {type(value).__name__}")
    return value


def _boolean(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"eval config {name} must be a boolean, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class EvalConfig:
    """One immutable evaluation configuration plus the hash that identifies it."""

    system_prompt: str
    prompt_version: str
    temperature: float
    top_p: float
    max_tokens: int
    timeout_seconds: float
    max_retries: int
    backoff_initial_seconds: float
    backoff_max_seconds: float
    api_key_env: str | None
    concurrency: int
    extraction_mode: str
    extraction_lenient: dict[str, Any]
    bootstrap_samples: int
    ci_alpha: float
    group_by: tuple[str, ...]
    text_only: bool
    text_only_baseline: bool
    source: str = ""
    sha256: str = ""

    @property
    def accuracy_modes(self) -> tuple[str, ...]:
        """Return the accuracy columns this mode records: `("strict",)`, `("lenient",)` or both."""
        return _ACCURACY_MODES_BY_EXTRACTION[self.extraction_mode]

    def payload(self) -> dict[str, Any]:
        """Return the effective settings, without the file identity, for hashing and reporting."""
        return {
            "system_prompt": self.system_prompt,
            "prompt_version": self.prompt_version,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "backoff_initial_seconds": self.backoff_initial_seconds,
            "backoff_max_seconds": self.backoff_max_seconds,
            "api_key_env": self.api_key_env,
            "concurrency": self.concurrency,
            "extraction_mode": self.extraction_mode,
            "extraction_lenient": self.extraction_lenient,
            "bootstrap_samples": self.bootstrap_samples,
            "ci_alpha": self.ci_alpha,
            "group_by": list(self.group_by),
            "text_only": self.text_only,
            "text_only_baseline": self.text_only_baseline,
        }


def load_eval_config(path: str | Path) -> EvalConfig:
    """Load and validate an evaluation YAML; unknown keys and wrong types raise `ConfigError`."""
    data = load_yaml(path)
    unknown = sorted(set(data) - _TOP_KEYS)
    if unknown:
        raise ConfigError(f"eval config {path} has unknown key(s) {unknown}")
    generation = _section(data, "generation", _GENERATION_KEYS)
    server = _section(data, "server", _SERVER_KEYS)
    extraction = _section(data, "extraction", _EXTRACTION_KEYS)
    extraction_mode = _text("extraction.mode", extraction.get("mode", "both"))
    if extraction_mode not in EXTRACTION_MODE_CHOICES:
        raise ConfigError(
            f"eval config extraction.mode must be one of {EXTRACTION_MODE_CHOICES}, got {extraction_mode!r}"
        )
    lenient_raw = extraction.get("lenient", {})
    if not isinstance(lenient_raw, dict):
        raise ConfigError("eval config extraction.lenient must be a mapping")
    lenient_config = ExtractionConfig.from_mapping({**_LENIENT_EXTRACTION_DEFAULTS, **lenient_raw})
    extraction_lenient = dict(asdict(lenient_config))
    metrics = _section(data, "metrics", _METRICS_KEYS)

    temperature = _number("generation.temperature", generation.get("temperature", 0.0))
    if not 0.0 <= temperature <= 2.0:
        raise ConfigError(f"eval config generation.temperature is outside [0, 2]: {temperature}")
    top_p = _number("generation.top_p", generation.get("top_p", 1.0))
    if not 0.0 < top_p <= 1.0:
        raise ConfigError(f"eval config generation.top_p is outside (0, 1]: {top_p}")
    max_tokens = _integer("generation.max_tokens", generation.get("max_tokens", 1024))
    if max_tokens < 1:
        raise ConfigError(f"eval config generation.max_tokens must be positive, got {max_tokens}")
    timeout = _number("server.timeout_seconds", server.get("timeout_seconds", 120.0))
    if timeout <= 0.0:
        raise ConfigError(f"eval config server.timeout_seconds must be positive, got {timeout}")
    max_retries = _integer("server.max_retries", server.get("max_retries", 4))
    if max_retries < 0:
        raise ConfigError(f"eval config server.max_retries must be non-negative, got {max_retries}")
    backoff_initial = _number("server.backoff_initial_seconds", server.get("backoff_initial_seconds", 1.0))
    if backoff_initial <= 0.0:
        raise ConfigError(f"eval config server.backoff_initial_seconds must be positive, got {backoff_initial}")
    backoff_max = _number("server.backoff_max_seconds", server.get("backoff_max_seconds", 30.0))
    if backoff_max < backoff_initial:
        raise ConfigError("eval config server.backoff_max_seconds must be at least backoff_initial_seconds")
    api_key_env = _optional_text("server.api_key_env", server.get("api_key_env", "OPENAI_API_KEY"))
    concurrency = _integer("server.concurrency", server.get("concurrency", 1))
    if concurrency < 1:
        raise ConfigError(f"eval config server.concurrency must be positive, got {concurrency}")

    bootstrap_samples = _integer("metrics.bootstrap_samples", metrics.get("bootstrap_samples", 2000))
    if bootstrap_samples < 1:
        raise ConfigError(f"eval config metrics.bootstrap_samples must be positive, got {bootstrap_samples}")
    ci_alpha = _number("metrics.ci_alpha", metrics.get("ci_alpha", 0.05))
    if not 0.0 < ci_alpha < 1.0:
        raise ConfigError(f"eval config metrics.ci_alpha must be in (0, 1), got {ci_alpha}")
    group_by = metrics.get("group_by", list(GROUP_BY_CHOICES))
    if not isinstance(group_by, list) or not group_by:
        raise ConfigError("eval config metrics.group_by must be a non-empty list")
    unknown_groups = sorted(set(group_by) - set(GROUP_BY_CHOICES))
    if unknown_groups:
        raise ConfigError(f"eval config metrics.group_by names unknown slice(s) {unknown_groups}")

    payload: dict[str, Any] = {
        "system_prompt": _text("system_prompt", data.get("system_prompt")),
        "prompt_version": _text("prompt_version", data.get("prompt_version")),
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "timeout_seconds": timeout,
        "max_retries": max_retries,
        "backoff_initial_seconds": backoff_initial,
        "backoff_max_seconds": backoff_max,
        "api_key_env": api_key_env,
        "concurrency": concurrency,
        "extraction_mode": extraction_mode,
        "extraction_lenient": extraction_lenient,
        "bootstrap_samples": bootstrap_samples,
        "ci_alpha": ci_alpha,
        "group_by": tuple(group_by),
        "text_only": _boolean("text_only", data.get("text_only", False)),
        "text_only_baseline": _boolean("text_only_baseline", data.get("text_only_baseline", False)),
    }
    return EvalConfig(**payload, source=str(path), sha256=content_hash(payload))


def with_overrides(config: EvalConfig, **overrides: Any) -> EvalConfig:
    """Return a copy of `config` with the named effective settings replaced and a fresh hash."""
    unknown = sorted(set(overrides) - set(config.payload()))
    if unknown:
        raise ConfigError(f"eval config has no setting(s) {unknown} to override")
    payload = config.payload()
    payload.update(overrides)
    return EvalConfig(**payload, source=config.source, sha256=content_hash(payload))
