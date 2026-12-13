"""Reproducibility record for one evaluation run, plus Halo training-metric extraction.

An evaluation number is only evidence when the run it came from can be replayed:
this module writes the dataset version, split, seed, model identity, prompt
version, config hash and code version beside the metrics, and lifts the loss
curve out of a Halo `trainer_state.json` when a trained artifact ships one.
Environment facts come from environment variables only, so recording a run never
shells out and never captures a credential.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

RUN_RECORD_SCHEMA_VERSION = "eval_run/1.0"

#: Environment variables copied into a run record when set; never a secret.
_ENV_KEYS: tuple[str, ...] = (
    "HOSTNAME",
    "SLURM_JOB_ID",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "GPU_MODEL",
    "NCCL_SOCKET_IFNAME",
)


class RunRecordError(ValueError):
    """A run record field or a trainer-state file is missing or malformed."""


def _require_text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RunRecordError(f"run record field {name!r} must be a non-empty string")
    return value


def _require_timestamp(name: str, value: Any) -> str:
    text = _require_text(name, value)
    try:
        datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise RunRecordError(f"run record field {name!r} is not ISO-8601: {text!r}") from exc
    return text


def environment_info() -> dict[str, str]:
    """Return the selected environment variables that identify the host and GPU assignment."""
    return {key: value for key in _ENV_KEYS if (value := os.environ.get(key))}


def write_run_record(
    out_path: str | Path,
    *,
    dataset_version: str,
    dataset_manifest_path: str | Path | None,
    eval_data_version: str,
    split: str,
    seed: int,
    model_id: str,
    model_revision: str | None,
    served_model_name: str,
    base_url: str | None,
    prompt_version: str,
    config_hash: str,
    code_version: str,
    started_at: str,
    finished_at: str,
    metrics: Mapping[str, Any],
    notes: Sequence[str],
    training_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write one run record as sorted JSON and return the record that was written."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise RunRecordError(f"run record seed must be an integer, got {seed!r}")
    record: dict[str, Any] = {
        "schema_version": RUN_RECORD_SCHEMA_VERSION,
        "dataset_version": _require_text("dataset_version", dataset_version),
        "dataset_manifest_path": None if dataset_manifest_path is None else str(dataset_manifest_path),
        "eval_data_version": _require_text("eval_data_version", eval_data_version),
        "split": _require_text("split", split),
        "seed": seed,
        "model": {
            "id": _require_text("model_id", model_id),
            "revision": model_revision,
            "served_model_name": _require_text("served_model_name", served_model_name),
        },
        "server": {"base_url": base_url, "api_style": "openai-compatible/chat/completions"},
        "prompt_version": _require_text("prompt_version", prompt_version),
        "config_hash": _require_text("config_hash", config_hash),
        "code_version": _require_text("code_version", code_version),
        "started_at": _require_timestamp("started_at", started_at),
        "finished_at": _require_timestamp("finished_at", finished_at),
        "metrics": dict(metrics),
        "training_metrics": None if training_metrics is None else dict(training_metrics),
        "environment": environment_info(),
        "notes": [str(note) for note in notes],
    }
    try:
        payload = json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2)
    except TypeError as exc:
        raise RunRecordError(f"run record is not JSON-serializable: {exc}") from exc
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(payload + "\n", encoding="utf-8")
    return record


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _log_entries(path: Path, state: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    history = state.get("log_history", [])
    if not isinstance(history, list):
        raise RunRecordError(f"{path}: log_history must be a list, got {type(history).__name__}")
    entries: list[Mapping[str, Any]] = []
    for index, entry in enumerate(history):
        if not isinstance(entry, Mapping):
            raise RunRecordError(f"{path}: log_history[{index}] must be a mapping, got {type(entry).__name__}")
        entries.append(entry)
    return entries


def read_training_metrics(trainer_state_path: str | Path) -> dict[str, Any]:
    """Parse a Halo `trainer_state.json` into a compact, JSON-safe training summary.

    `log_history` entries are HF Trainer's own records: a training entry carries
    `loss` and `learning_rate`, an evaluation entry carries `eval_*` metrics.
    """
    path = Path(trainer_state_path)
    if not path.is_file():
        raise RunRecordError(f"trainer state not found: {path}")
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RunRecordError(f"{path} is not valid JSON: {exc}") from exc
    except OSError as exc:
        raise RunRecordError(f"cannot read trainer state {path}: {exc}") from exc
    if not isinstance(state, Mapping):
        raise RunRecordError(f"{path} must hold a JSON object, got {type(state).__name__}")
    entries = _log_entries(path, state)

    losses = [loss for entry in entries if (loss := _number(entry.get("loss"))) is not None]
    eval_losses = [loss for entry in entries if (loss := _number(entry.get("eval_loss"))) is not None]
    learning_rates = [rate for entry in entries if (rate := _number(entry.get("learning_rate"))) is not None]
    eval_metrics = [{key: entry[key] for key in entry if key.startswith("eval_")} for entry in entries]
    eval_metrics = [metrics for metrics in eval_metrics if metrics]

    global_step = state.get("global_step")
    if global_step is not None and (isinstance(global_step, bool) or not isinstance(global_step, int)):
        raise RunRecordError(f"{path}: global_step must be an integer, got {global_step!r}")
    return {
        "global_step": global_step,
        "epoch": _number(state.get("epoch")),
        "max_steps": state.get("max_steps"),
        "log_entries": len(entries),
        "loss": losses[-1] if losses else None,
        "eval_loss": eval_losses[-1] if eval_losses else None,
        "best_eval_loss": min(eval_losses) if eval_losses else None,
        "learning_rate": learning_rates[-1] if learning_rates else None,
        "eval_metrics": eval_metrics[-1] if eval_metrics else {},
    }
