"""Typed, reproducible YAML configuration.

A config file is plain YAML; `load_config` resolves the project defaults, applies
`--key=value` CLI overrides (values parsed as YAML scalars) and returns an
immutable snapshot with a content hash. Every generated artifact records that
hash, so a dataset version can be traced back to one config state. Secrets are
never stored in config files: a field names the environment variable holding the
key, and `require_env` reads it at use time.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """A configuration file is missing, malformed or names an undeclared key."""


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping; a non-mapping document raises `ConfigError`."""
    resolved = Path(path)
    if not resolved.is_file():
        raise ConfigError(f"config file not found: {resolved}")
    try:
        data = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{resolved} is not valid YAML: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{resolved} must hold a mapping at the top level, got {type(data).__name__}")
    return data


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Merge `override` into `base` recursively; scalars and lists are replaced."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def parse_override(text: str) -> tuple[list[str], Any]:
    """Parse one `a.b=c` CLI override into its key path and YAML-decoded value."""
    if "=" not in text:
        raise ConfigError(f"override {text!r} is not in key=value form")
    dotted, raw = text.split("=", 1)
    path = [part for part in dotted.split(".") if part]
    if not path:
        raise ConfigError(f"override {text!r} names no key")
    try:
        value = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise ConfigError(f"override {text!r} has an unparseable value: {exc}") from exc
    return path, value


def apply_overrides(config: Mapping[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply CLI overrides; each one must name an existing key."""
    updated = dict(config)
    for text in overrides:
        path, value = parse_override(text)
        node: dict[str, Any] = updated
        for key in path[:-1]:
            child = node.get(key)
            if not isinstance(child, dict):
                raise ConfigError(f"override {text!r} passes through non-mapping key {key!r}")
            node = child
        if path[-1] not in node:
            raise ConfigError(f"override {text!r} sets undeclared key {'.'.join(path)!r}")
        node[path[-1]] = value
    return updated


def canonical_json(data: Any) -> str:
    """Serialize for hashing: sorted keys, no insignificant whitespace."""
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def content_hash(data: Any) -> str:
    """Return the first 16 hex characters of the canonical content hash."""
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()[:16]


def resolve_env(value: str) -> str:
    """Expand `${VAR}` references in a path-like string; an unset var raises."""
    import re

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        resolved = os.environ.get(name)
        if resolved is None:
            raise ConfigError(f"environment variable {name} referenced by {value!r} is not set")
        return resolved

    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", replace, value)


def require_env(name: str) -> str:
    """Return a required environment variable; a missing one names the variable."""
    value = os.environ.get(name)
    if not value:
        raise ConfigError(f"environment variable {name} is not set; export it before this command")
    return value


def get_path(config: Mapping[str, Any], dotted: str, default: Any = None) -> Any:
    """Read a nested value by dotted key; a missing leaf returns `default`."""
    node: Any = config
    for key in dotted.split("."):
        if not isinstance(node, Mapping) or key not in node:
            return default
        node = node[key]
    return node


@dataclass(frozen=True)
class ResolvedConfig:
    """An immutable config snapshot plus its source path and content hash."""

    data: dict[str, Any]
    source: str
    sha256: str

    def get(self, dotted: str, default: Any = None) -> Any:
        return get_path(self.data, dotted, default)

    def section(self, name: str) -> dict[str, Any]:
        """Return a required sub-mapping."""
        value = self.get(name)
        if not isinstance(value, dict):
            raise ConfigError(f"config section {name!r} is missing or not a mapping")
        return value

    def write_snapshot(self, directory: str | Path, stem: str = "config") -> Path:
        """Write the resolved config beside an artifact, for reproducibility."""
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / f"{stem}.resolved.yaml"
        target.write_text(yaml.safe_dump(self.data, sort_keys=True, allow_unicode=True), encoding="utf-8")
        (out_dir / f"{stem}.sha256").write_text(self.sha256 + "\n", encoding="utf-8")
        return target


def load_config(path: str | Path, overrides: list[str] | None = None) -> ResolvedConfig:
    """Load a config file, apply overrides, and return the hashed snapshot."""
    data = load_yaml(path)
    if overrides:
        data = apply_overrides(data, overrides)
    return ResolvedConfig(data=data, source=str(path), sha256=content_hash(data))
