"""Submit the combined real+rendered Thai spatial post-training stages to the shared Modal app.

The heavy infrastructure is the already-deployed app ``thai-spatial-posttrain`` (built from
``scripts/posttrain_modal.py``): every function mounts the ``halo-runs`` volume at ``${HALO_DATA_ROOT}``, takes
the ``huggingface-secret`` and runs project code from a pinned ``${HALO_DATA_ROOT}/code/<git-sha>``. This
module only describes, validates and submits jobs to that app: it never deploys, redeploys or deletes
anything. The Modal SDK is imported only by the subcommands that need it, so the builders, ``plan``
and ``functions`` run on a CPU host without it.

    python -m scripts.combined_modal plan                     # review the exact job JSONs, no Modal
    python -m scripts.combined_modal sync                     # upload HEAD's project tree
    python -m scripts.combined_modal submit --stage prepare --job /tmp/prepare.json
    python -m scripts.combined_modal submit --stage train --gpu H100 --stdin < /tmp/train.json
    python -m scripts.combined_modal wait <call-id>
    python -m scripts.combined_modal functions
"""

from __future__ import annotations

import argparse
import fnmatch
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

APP_NAME = "thai-spatial-posttrain"
VOLUME_NAME = "halo-runs"
VOLUME_MOUNT = "${HALO_DATA_ROOT}"
CODE_ROOT = f"{VOLUME_MOUNT}/code"

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_DIR.parents[1]

RUNS_DIR = f"{VOLUME_MOUNT}/runs"
CHECKPOINTS_DIR = f"{VOLUME_MOUNT}/checkpoints"
ROLLOUTS_DIR = f"{VOLUME_MOUNT}/rollouts"
EVALUATION_DIR = f"{VOLUME_MOUNT}/evaluation"

#: Top-level scratch roots and cache directories the code sync never uploads. ``data`` and
#: ``data_store`` are ignored only at the project root: ``thai_spatial/data`` is package code the
#: pinned snapshot must ship, so a blanket recursive ignore would break every job on import.
SYNC_IGNORES = (
    "data_store",
    "data",
    ".venv",
    ".uv-cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "*.egg-info",
    ".mypy_cache",
)
SYNC_ROOT_IGNORES = frozenset({"data_store", "data"})
SYNC_ANYWHERE_IGNORES = tuple(pattern for pattern in SYNC_IGNORES if pattern not in SYNC_ROOT_IGNORES)

#: The vLLM image cannot import the repository's templates, so the sync stages the Qwen3.5 chat
#: template inside the project tree and the serve function points vLLM at that copy.
CHAT_TEMPLATE_SOURCE = REPO_ROOT / "jinja-templates" / "qwen3" / "qwen3.5-native.jinja"
CHAT_TEMPLATE_ASSET = "_assets/qwen3.5-native.jinja"

#: The Halo checkout inside the trainer image, the scripts the deployed trainer launches.
REMOTE_HALO = "/workspace"
TRAINING_SCRIPTS = {
    "sft": f"{REMOTE_HALO}/scripts/training/sft.py",
    "grpo": f"{REMOTE_HALO}/scripts/training/grpo/offline.py",
}

#: Deployed stages and the GPU architectures the app registers. B200/B300 are not deployed.
CPU_STAGE_FUNCTIONS = {"prepare": "prepare", "analyze": "analyze", "probe": "probe", "merge": "merge"}
GPU_STAGES = {"train": "train", "serve": "serve"}
GPU_TYPES = ("H100", "H200")
CPU_FUNCTION_DESCRIPTIONS = {
    "prepare": "CPU: run one project argv in the light image (combined dataset preparation/export)",
    "analyze": "CPU: run one project argv in the light image (reward scoring/analysis)",
    "probe": "CPU: run one project argv in the Halo image (torch available)",
    "merge": "CPU: merge a LoRA adapter into a servable checkpoint",
}

#: The combined 75/25 pipeline's paths and entry points. The combined data root is separate from the
#: real-only ``posttrain-v1`` tree so no combined artifact can overwrite a real-only one; the
#: preparation script (owned by the combined data workstream) writes the records, pools and manifests
#: under it, and this launcher only names them.
COMBINED_DATA_ROOT = f"{VOLUME_MOUNT}/data/thai-spatial"
COMBINED_EXPORT_DIR = f"{COMBINED_DATA_ROOT}/combined-v1"
COMBINED_DATASET_VERSION = "combined-v1"
COMBINED_RL_POOL = f"{COMBINED_EXPORT_DIR}/rl/pool_combined_2000.jsonl"
COMBINED_RECORD_IMAGES = f"{COMBINED_EXPORT_DIR}/records/images.jsonl"
COMBINED_EVAL_QA = f"{COMBINED_EXPORT_DIR}/eval/combined_val/qa.jsonl"
COMBINED_EVAL_IMAGES = f"{COMBINED_EXPORT_DIR}/eval/combined_val/images.jsonl"
COMBINED_EVAL_MANIFEST = f"{COMBINED_EXPORT_DIR}/eval/combined_val/manifest.json"
COMBINED_TEST_QA = f"{COMBINED_EXPORT_DIR}/eval/combined_test/qa.jsonl"
COMBINED_TEST_IMAGES = f"{COMBINED_EXPORT_DIR}/eval/combined_test/images.jsonl"
COMBINED_TEST_MANIFEST = f"{COMBINED_EXPORT_DIR}/eval/combined_test/manifest.json"
COMBINED_GRPO_DATASET = f"{COMBINED_EXPORT_DIR}/rl/offline_grpo/train.jsonl"
COMBINED_PREPARE_MODULE = "scripts.prepare_combined_posttrain"
COMBINED_PREPARE_CONFIG = "configs/posttrain/unified_dataset.yaml"
COMBINED_TRAIN_CONFIG = "configs/rl/offline_grpo-qwen3.5-4b-combined.yaml"
COMBINED_TRAIN_OUTPUT = "combined-75-25-grpo"
COMBINED_REWARD_CONFIG = "configs/rl/rewards.yaml"
COMBINED_SCORE_MODULE = "scripts.score_combined_completions"
COMBINED_METRICS_MODULE = "scripts.evaluate_combined"
COMBINED_GRPO_BUILD_MODULE = "scripts.build_combined_grpo_rows"
COMBINED_BRIDGE_MODULE = "scripts.convert_combined_predictions"
COMBINED_EVAL_CONFIG = "configs/eval/combined.yaml"
COMBINED_MODEL_HUB_ID = "Qwen/Qwen3.5-4B"
COMBINED_SERVED_MODEL_NAME = "combined-qwen3.5-4b-base"
COMBINED_ROLLOUT_NUM_SAMPLES = 8
COMBINED_ROLLOUT_MAX_TOKENS = 512
COMBINED_ROLLOUT_TEMPERATURE = 1.0
COMBINED_ROLLOUT_TOP_P = 1.0
COMBINED_ROLLOUT_SEED = 42
COMBINED_ROLLOUT_CONCURRENCY = 8
COMBINED_ROLLOUT_REQUEST_TIMEOUT = 600.0
COMBINED_ROLLOUT_MAX_RETRIES = 5
COMBINED_EVAL_SPLIT = "val"
COMBINED_EVAL_SEED = 0
COMBINED_EVAL_CONCURRENCY = 4
COMBINED_EVAL_PROMPT_VERSION = "combined_system_th/2"

#: The Thai system prompt a rollout generation run would read, when the combined workstream adds one.
#: Absent, ``scripts.generate_rollouts`` uses its built-in prompt (the same text as configs/eval/eval.yaml).
COMBINED_PROMPT_FILE = f"{COMBINED_EXPORT_DIR}/prompts/system_th.txt"

DEFAULT_MAX_MODEL_LEN = 16384
DEFAULT_STARTUP_TIMEOUT_SECONDS = 1800
DEFAULT_ROLLOUT_SEED = 42
DEFAULT_EVAL_SEED = 0
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 1.0
DEFAULT_ROLLOUT_CONCURRENCY = 8
DEFAULT_REQUEST_TIMEOUT_SECONDS = 600.0
DEFAULT_MAX_RETRIES = 5
DEFAULT_EVAL_CONCURRENCY = 4

_COMMIT_PATTERN = re.compile(r"[0-9a-f]{7,64}")
_STAGE_PATTERN = re.compile(r"[a-z][a-z0-9_-]*")
_SLUG_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_EXPERIMENT_PATTERN = re.compile(r"combined-[0-9]{8}-[a-z][a-z0-9_-]*-[A-Za-z0-9][A-Za-z0-9._-]*-[0-9a-f]{7,64}")
_HUB_ID_PATTERN = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*(?:@[^\s/@]+)?")
_OUTPUT_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_RESERVED_OVERRIDES = frozenset({"dataset", "output_dir"})
_VOLUME_PARTS = PurePosixPath(VOLUME_MOUNT).parts


# --- Pinning: git version and the code directory ---------------------------------------------------


def _require_commit(value: Any, *, field: str = "code version") -> str:
    """Raise unless ``value`` is a git commit sha; return it unchanged."""
    if not isinstance(value, str) or not _COMMIT_PATTERN.fullmatch(value):
        raise ValueError(f"{field} must be a full lowercase git commit sha (7-64 hex characters), got {value!r}")
    return value


def git_version(directory: Path = PROJECT_DIR) -> str:
    """Return the HEAD commit of the checkout the launcher runs from; raise outside a git checkout."""
    command = ["git", "-C", str(directory), "rev-parse", "HEAD"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as error:
        raise RuntimeError(f"cannot run git to read the version of {directory}: {error}") from error
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "git rev-parse HEAD failed"
        raise RuntimeError(
            f"cannot read the git version of {directory}: {detail}; run the launcher from inside the "
            "project's git checkout"
        )
    return _require_commit(result.stdout.strip())


def code_directory(version: str) -> str:
    """The container path of the synced project tree for one commit."""
    return f"{CODE_ROOT}/{_require_commit(version)}"


def code_upload_path(version: str) -> str:
    """The volume-relative path a sync uploads a commit's project tree to."""
    return f"/code/{_require_commit(version)}"


def _require_volume_path(value: Any, *, field: str, suffix: str | None = None) -> str:
    """Raise unless ``value`` is an absolute path strictly inside ``${HALO_DATA_ROOT}``; return it unchanged."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string, got {value!r}")
    path = PurePosixPath(value)
    if not path.is_absolute():
        raise ValueError(f"{field} must be an absolute container path under {VOLUME_MOUNT}/, got {value!r}")
    if path.parts[: len(_VOLUME_PARTS)] != _VOLUME_PARTS or len(path.parts) <= len(_VOLUME_PARTS):
        raise ValueError(f"{field} must name a path inside {VOLUME_MOUNT}/, got {value!r}")
    if ".." in path.parts or "." in path.parts:
        raise ValueError(f"{field} must not contain '.' or '..' segments, got {value!r}")
    if suffix is not None and not value.endswith(suffix):
        raise ValueError(f"{field} must end with {suffix!r}, got {value!r}")
    return value


def _require_code_directory(value: Any) -> str:
    """Raise unless ``value`` is a pinned per-commit directory under ``${HALO_DATA_ROOT}/code``."""
    path = _require_volume_path(value, field="code_dir")
    code_parts = PurePosixPath(CODE_ROOT).parts
    if PurePosixPath(path).parts[: len(code_parts)] != code_parts or len(PurePosixPath(path).parts) <= len(code_parts):
        raise ValueError(f"code_dir must be a pinned directory under {CODE_ROOT}/, got {value!r}")
    return path


def _sync_ignore(source: Path) -> Callable[[str, list[str]], set[str]]:
    """The ``copytree`` ignore callback applying ``SYNC_IGNORES`` with its root-only entries scoped."""

    root = source.resolve()

    def ignore(directory: str, names: list[str]) -> set[str]:
        ignored = {name for name in names if any(fnmatch.fnmatch(name, pattern) for pattern in SYNC_ANYWHERE_IGNORES)}
        if Path(directory).resolve() == root:
            ignored.update(name for name in names if name in SYNC_ROOT_IGNORES)
        return ignored

    return ignore


def stage_code(source: Path, destination: Path, *, chat_template: Path = CHAT_TEMPLATE_SOURCE) -> Path:
    """Copy ``source`` to ``destination`` filtered by ``SYNC_IGNORES`` and add the chat-template asset.

    Raises `FileNotFoundError` for a missing source or template, and lets ``copytree`` refuse an
    existing destination. Returns ``destination``.
    """
    if not source.is_dir():
        raise FileNotFoundError(f"project directory not found: {source}")
    if not chat_template.is_file():
        raise FileNotFoundError(f"chat template not found: {chat_template}")
    shutil.copytree(source, destination, ignore=_sync_ignore(source))
    asset = destination / CHAT_TEMPLATE_ASSET
    asset.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(chat_template, asset)
    return destination


def sync_code(source: Path = PROJECT_DIR, *, modal_config: str | None = None) -> dict[str, str]:
    """Upload the project tree for ``source``'s HEAD to the volume and return its pinned code directory.

    The upload goes to a staged copy so a file changing mid-copy cannot split the snapshot, and it is
    refused unless the destination maps under ``${HALO_DATA_ROOT}/code/``. Runs the Modal CLI as a subprocess
    (the SDK is not needed) and raises `RuntimeError` on a failed upload.
    """
    version = git_version(source)
    remote = code_upload_path(version)
    _require_code_directory(f"{VOLUME_MOUNT}{remote}")
    with tempfile.TemporaryDirectory(prefix="combined-code-sync-") as staging:
        staged = stage_code(source, Path(staging) / "thai_spatial")
        command = [
            sys.executable,
            "-m",
            "modal",
            "volume",
            "put",
            VOLUME_NAME,
            str(staged),
            remote,
            "--force",
        ]
        environment = dict(os.environ)
        if modal_config is not None:
            environment["MODAL_CONFIG_PATH"] = str(modal_config)
        print(f"uploading code {version} to {VOLUME_MOUNT}{remote}", flush=True)
        result = subprocess.run(command, capture_output=True, text=True, check=False, env=environment)
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "modal volume put failed"
            raise RuntimeError(f"code sync failed ({' '.join(command)}): {detail}")
    return {"code_dir": code_directory(version), "code_version": version}


# --- Run identity and the deployed function for a stage -------------------------------------------


def experiment_id(stage: str, slug: str, code_version: str) -> str:
    """``combined-<UTC date>-<stage>-<slug>-<7hex>``: unique per launch and traceable to its commit."""
    if not isinstance(stage, str) or not _STAGE_PATTERN.fullmatch(stage):
        raise ValueError(f"experiment stage must be a single lowercase token, got {stage!r}")
    if not isinstance(slug, str) or not _SLUG_PATTERN.fullmatch(slug) or slug in {".", ".."}:
        raise ValueError(f"experiment slug must be a single token, got {slug!r}")
    version = _require_commit(code_version)
    return f"combined-{datetime.now(UTC).strftime('%Y%m%d')}-{stage}-{slug}-{version[:7]}"


def _require_experiment_id(value: Any) -> str:
    """Raise unless ``value`` is a ``combined-`` experiment id this launcher would generate."""
    if not isinstance(value, str) or not _EXPERIMENT_PATTERN.fullmatch(value):
        raise ValueError(
            f"experiment_id must match combined-<YYYYMMDD>-<stage>-<slug>-<7hex>, got {value!r}; the "
            "combined experiment only ever creates its own combined- ids"
        )
    return value


def _require_gpu_type(value: Any) -> str:
    """The normalized GPU architecture a GPU stage runs on; refuses an unregistered one."""
    if not isinstance(value, str) or value.upper() not in GPU_TYPES:
        raise ValueError(f"unsupported GPU type {value!r}; the deployed app registers {list(GPU_TYPES)}")
    return value.upper()


def resolve_function_name(stage: str, gpu_type: str) -> str:
    """The deployed function a submit call targets; refuses an unknown stage or GPU type."""
    _require_gpu_type(gpu_type)
    if stage in CPU_STAGE_FUNCTIONS:
        return CPU_STAGE_FUNCTIONS[stage]
    if stage in GPU_STAGES:
        return f"{GPU_STAGES[stage]}_{_require_gpu_type(gpu_type).lower()}"
    raise ValueError(f"unknown stage {stage!r}; choose one of {sorted({**CPU_STAGE_FUNCTIONS, **GPU_STAGES})}")


def describe_functions() -> dict[str, str]:
    """Every deployed function name and what it runs, without touching Modal."""
    described = dict(CPU_FUNCTION_DESCRIPTIONS)
    for gpu_type in GPU_TYPES:
        suffix = gpu_type.lower()
        described[f"train_{suffix}"] = f"{gpu_type}: one Halo SFT or offline-GRPO training run"
        described[f"serve_{suffix}"] = f"{gpu_type}: vLLM serve one model and run rollout/eval tasks"
    return dict(sorted(described.items()))


# --- Job builders: pure, validated job JSON in the deployed schemas --------------------------------


def _require_argv(value: Any) -> list[str]:
    """A non-empty argv list of non-empty strings."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ValueError(f"argv must be a non-empty list of strings, got {value!r}")
    argv = list(value)
    for item in argv:
        if not isinstance(item, str) or not item:
            raise ValueError(f"argv entries must be non-empty strings, got {item!r}")
    return argv


def _require_text(value: Any, *, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string, got {value!r}")
    return value


def _require_int(value: Any, *, field: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    if value < minimum:
        raise ValueError(f"{field} must be at least {minimum}, got {value}")
    return value


def _require_number(
    value: Any,
    *,
    field: str,
    low: float | None = None,
    high: float | None = None,
    low_open: bool = False,
    high_open: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite, got {value!r}")
    if low is not None and (number <= low if low_open else number < low):
        raise ValueError(f"{field} must be {'>' if low_open else '>='} {low:g}, got {number:g}")
    if high is not None and (number >= high if high_open else number > high):
        raise ValueError(f"{field} must be {'<' if high_open else '<='} {high:g}, got {number:g}")
    return number


def _format_number(value: float) -> str:
    """A stable CLI spelling for a validated number (``600.0`` prints as ``600``)."""
    return f"{value:g}"


def _require_model_reference(value: Any) -> str:
    """A Hub id (``org/name`` with an optional revision) or an absolute checkpoint path on the volume."""
    if isinstance(value, str) and value.startswith("/"):
        return _require_volume_path(value, field="model")
    if isinstance(value, str) and _HUB_ID_PATTERN.fullmatch(value):
        return value
    raise ValueError(
        f"model must be a Hub id such as 'Qwen/Qwen3.5-4B' or an absolute checkpoint path under "
        f"{VOLUME_MOUNT}/, got {value!r}"
    )


def _require_relative_config(value: Any) -> str:
    """A code-directory-relative YAML path, as the deployed trainer resolves it."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"config must be a non-empty relative YAML path, got {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not value.endswith((".yaml", ".yml")):
        raise ValueError(f"config must be a relative YAML path inside the code dir, got {value!r}")
    return value


def _require_output_name(value: Any) -> str:
    """A checkpoint directory name safe for ``${HALO_DATA_ROOT}/checkpoints/<experiment>/<name>``."""
    if not isinstance(value, str) or not _OUTPUT_NAME_PATTERN.fullmatch(value) or value in {".", ".."}:
        raise ValueError(f"output_name must be a single path-token, got {value!r}")
    return value


def _require_datasets(value: Any) -> list[str]:
    """A non-empty list of JSONL dataset paths on the mounted volume."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or not value:
        raise ValueError(f"datasets must be a non-empty list of volume JSONL paths, got {value!r}")
    return [_require_volume_path(item, field="datasets", suffix=".jsonl") for item in value]


def _require_overrides(value: Any) -> dict[str, Any]:
    """Plain Halo config overrides; ``dataset``/``output_dir`` stay owned by the job fields."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"overrides must be a mapping, got {value!r}")
    overrides: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"override keys must be non-empty strings, got {key!r}")
        if key in _RESERVED_OVERRIDES:
            raise ValueError(
                f"override {key!r} is refused: the Modal trainer rewrites it from the job fields "
                "(experiment_id/output_name), so a value here would be silently discarded"
            )
        overrides[key] = item
    return overrides


def _extra_args(value: Any, *, managed: frozenset[str]) -> list[str]:
    """Validate caller-supplied extra flags: strings only, and none of the flags this builder owns."""
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"extra_args must be a sequence of strings, got {value!r}")
    extra = list(value)
    for item in extra:
        if not isinstance(item, str) or not item:
            raise ValueError(f"extra_args entries must be non-empty strings, got {item!r}")
        if item in managed:
            raise ValueError(f"extra_args must not repeat the managed flag {item!r}")
    return extra


def _cpu_stage_job(stage: str, code_dir: str, experiment_id: str, argv: Any) -> dict[str, Any]:
    if stage not in CPU_STAGE_FUNCTIONS:
        raise ValueError(f"not a CPU stage: {stage!r}")
    return {
        "experiment_id": _require_experiment_id(experiment_id),
        "stage": stage,
        "code_dir": _require_code_directory(code_dir),
        "argv": _require_argv(argv),
    }


def prepare_job(code_dir: str, experiment_id: str, argv: Any) -> dict[str, Any]:
    """A deployment-safe CPU preparation/export job (the app replaces a ``python``/``python3`` argv[0])."""
    return _cpu_stage_job("prepare", code_dir, experiment_id, argv)


def analyze_job(code_dir: str, experiment_id: str, argv: Any) -> dict[str, Any]:
    """A CPU scoring/analysis job: one project script argv, same schema as ``prepare``."""
    return _cpu_stage_job("analyze", code_dir, experiment_id, argv)


def _serve_job(
    *,
    code_dir: str,
    experiment_id: str,
    model: str,
    served_model_name: str,
    gpu_type: str,
    tasks: list[dict[str, Any]],
    max_model_len: int,
    startup_timeout_seconds: int,
) -> dict[str, Any]:
    return {
        "experiment_id": _require_experiment_id(experiment_id),
        "stage": "serve",
        "code_dir": _require_code_directory(code_dir),
        "model": _require_model_reference(model),
        "served_model_name": _require_text(served_model_name, field="served_model_name"),
        "gpu_type": _require_gpu_type(gpu_type),
        "gpus": 1,
        "max_model_len": _require_int(max_model_len, field="max_model_len"),
        "startup_timeout_seconds": _require_int(startup_timeout_seconds, field="startup_timeout_seconds"),
        "tasks": tasks,
    }


def _rollout_argv(
    *,
    code_dir: str,
    qa_path: str,
    images_path: str,
    output_dir: str,
    num_samples: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    concurrency: int,
    data_root: str,
    request_timeout: float,
    max_retries: int,
    resume: bool,
    extra_args: Any,
) -> list[str]:
    managed = frozenset(
        {
            "--qa",
            "--images",
            "--output",
            "--num-samples",
            "--temperature",
            "--top-p",
            "--max-tokens",
            "--seed",
            "--concurrency",
            "--data-root",
            "--request-timeout",
            "--max-retries",
            "--system-prompt-file",
            "--resume",
        }
    )
    argv = [
        "--qa",
        _require_volume_path(qa_path, field="qa_path", suffix=".jsonl"),
        "--images",
        _require_volume_path(images_path, field="images_path", suffix=".jsonl"),
        "--output",
        str(PurePosixPath(_require_volume_path(output_dir, field="output_dir")) / "completions.jsonl"),
        "--num-samples",
        str(_require_int(num_samples, field="num_samples")),
        "--temperature",
        _format_number(_require_number(temperature, field="temperature", low=0.0, low_open=True)),
        "--top-p",
        _format_number(_require_number(top_p, field="top_p", low=0.0, low_open=True, high=1.0)),
        "--max-tokens",
        str(_require_int(max_tokens, field="max_tokens")),
        "--seed",
        str(_require_int(seed, field="seed", minimum=0)),
        "--concurrency",
        str(_require_int(concurrency, field="concurrency")),
        "--data-root",
        _require_volume_path(data_root, field="data_root"),
        "--request-timeout",
        _format_number(_require_number(request_timeout, field="request_timeout", low=0.0, low_open=True)),
        "--max-retries",
        str(_require_int(max_retries, field="max_retries", minimum=0)),
    ]
    argv.extend(["--system-prompt-file", _require_volume_path(COMBINED_PROMPT_FILE, field="system prompt file")])
    if resume:
        argv.append("--resume")
    argv.extend(_extra_args(extra_args, managed=managed))
    return argv


def _optional_code_asset(code_dir: str, relative_path: str) -> str | None:
    """The container path of a project-relative file the synced tree carries, or ``None`` when it is absent.

    The file's existence is judged on this checkout (the same tree the sync uploads), so a flag the
    project script does not support is never emitted for a file the code directory would not hold.
    """
    if not (PROJECT_DIR / relative_path).is_file():
        return None
    return str(PurePosixPath(_require_code_directory(code_dir)) / relative_path)


def rollout_job(
    code_dir: str,
    experiment_id: str,
    model: str,
    served_model_name: str,
    gpu_type: str,
    qa_path: str,
    images_path: str,
    output_dir: str,
    num_samples: int,
    max_tokens: int,
    data_root: str,
    extra_args: Sequence[str] | None = None,
    *,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
    seed: int = DEFAULT_ROLLOUT_SEED,
    concurrency: int = DEFAULT_ROLLOUT_CONCURRENCY,
    request_timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    max_retries: int = DEFAULT_MAX_RETRIES,
    resume: bool = False,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    startup_timeout_seconds: int = DEFAULT_STARTUP_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """A serve job whose rollout task generates offline-GRPO completions from the combined QA pool.

    ``tasks[].argv`` is exactly what the deployed serve function passes to
    ``python3 -m scripts.generate_rollouts``; the function appends ``--base-url`` and
    ``--model <served_model_name>`` itself, so neither appears here.
    """
    argv = _rollout_argv(
        code_dir=code_dir,
        qa_path=qa_path,
        images_path=images_path,
        output_dir=output_dir,
        num_samples=num_samples,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=seed,
        concurrency=concurrency,
        data_root=data_root,
        request_timeout=request_timeout,
        max_retries=max_retries,
        resume=resume,
        extra_args=extra_args,
    )
    return _serve_job(
        code_dir=code_dir,
        experiment_id=experiment_id,
        model=model,
        served_model_name=served_model_name,
        gpu_type=gpu_type,
        tasks=[{"kind": "rollout", "argv": argv}],
        max_model_len=max_model_len,
        startup_timeout_seconds=startup_timeout_seconds,
    )


def eval_job(
    code_dir: str,
    experiment_id: str,
    model: str,
    served_model_name: str,
    gpu_type: str,
    qa_path: str,
    images_path: str,
    output_dir: str,
    *,
    data_root: str,
    split: str = "test",
    seed: int = DEFAULT_EVAL_SEED,
    limit: int | None = None,
    concurrency: int = DEFAULT_EVAL_CONCURRENCY,
    dataset_version: str | None = None,
    prompt_version: str | None = None,
    config_path: str | None = None,
    extra_args: Sequence[str] | None = None,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    startup_timeout_seconds: int = DEFAULT_STARTUP_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """A serve job whose eval task scores one model on the combined evaluation manifest.

    ``--model`` records the artifact in the run record and ``--served-model-name`` makes the request
    body name the vLLM server's model; the deployed serve function appends ``--base-url`` itself.
    """
    managed = frozenset(
        {
            "--model",
            "--served-model-name",
            "--qa",
            "--images",
            "--split",
            "--seed",
            "--output-dir",
            "--data-root",
            "--dataset-version",
            "--prompt-version",
            "--config",
            "--limit",
            "--concurrency",
        }
    )
    argv = [
        "--model",
        _require_model_reference(model),
        "--served-model-name",
        _require_text(served_model_name, field="served_model_name"),
        "--qa",
        _require_volume_path(qa_path, field="qa_path", suffix=".jsonl"),
        "--images",
        _require_volume_path(images_path, field="images_path", suffix=".jsonl"),
        "--split",
        _require_text(split, field="split"),
        "--seed",
        str(_require_int(seed, field="seed", minimum=0)),
        "--output-dir",
        _require_volume_path(output_dir, field="output_dir"),
        "--data-root",
        _require_volume_path(data_root, field="data_root"),
    ]
    if dataset_version is not None:
        argv.extend(["--dataset-version", _require_text(dataset_version, field="dataset_version")])
    if prompt_version is not None:
        argv.extend(["--prompt-version", _require_text(prompt_version, field="prompt_version")])
    if config_path is not None:
        argv.extend(["--config", _require_relative_config(config_path)])
    if limit is not None:
        argv.extend(["--limit", str(_require_int(limit, field="limit"))])
    argv.extend(["--concurrency", str(_require_int(concurrency, field="concurrency"))])
    argv.extend(_extra_args(extra_args, managed=managed))
    return _serve_job(
        code_dir=code_dir,
        experiment_id=experiment_id,
        model=model,
        served_model_name=served_model_name,
        gpu_type=gpu_type,
        tasks=[{"kind": "eval", "argv": argv}],
        max_model_len=max_model_len,
        startup_timeout_seconds=startup_timeout_seconds,
    )


def train_job(
    code_dir: str,
    experiment_id: str,
    method: str,
    gpu_type: str,
    config: str,
    datasets: Any,
    output_name: str,
    overrides: Mapping[str, Any] | None = None,
    *,
    gpus: int = 1,
) -> dict[str, Any]:
    """A one-GPU Halo SFT/offline-GRPO job; the app rewrites ``dataset``/``output_dir`` from these fields."""
    if method not in TRAINING_SCRIPTS:
        raise ValueError(f"unknown training method {method!r}; choose one of {sorted(TRAINING_SCRIPTS)}")
    if _require_int(gpus, field="gpus") != 1:
        raise ValueError(f"the deployed train functions run exactly one GPU, got gpus={gpus}")
    return {
        "experiment_id": _require_experiment_id(experiment_id),
        "stage": "train",
        "code_dir": _require_code_directory(code_dir),
        "method": method,
        "gpu_type": _require_gpu_type(gpu_type),
        "gpus": 1,
        "config": _require_relative_config(config),
        "datasets": _require_datasets(datasets),
        "output_name": _require_output_name(output_name),
        "overrides": _require_overrides(overrides),
    }


def build_training_command(method: str, config_path: str, gpus: int = 1) -> list[str]:
    """The command the deployed trainer runs: ``python`` for one GPU, ``torchrun`` above it.

    Documentation/CLI output only: the app builds the same line from its own ``/workspace`` checkout.
    """
    if method not in TRAINING_SCRIPTS:
        raise ValueError(f"unknown training method {method!r}; choose one of {sorted(TRAINING_SCRIPTS)}")
    if _require_int(gpus, field="gpus") < 1:  # pragma: no cover - _require_int refuses below 1 already
        raise ValueError(f"gpus must be at least 1, got {gpus}")
    script = TRAINING_SCRIPTS[method]
    if gpus == 1:
        return ["python", script, config_path]
    return ["torchrun", f"--nproc_per_node={gpus}", script, config_path]


# --- The combined pipeline plan (no Modal, no network) ---------------------------------------------


def build_combined_plan(*, code_version: str | None = None, gpu_type: str = "H100") -> dict[str, Any]:
    """The exact job JSONs the combined pipeline submits, built without Modal or any network call.

    Stages: combined preparation (records, fixed eval sets, RL prompt pool), the base-model baseline
    evaluation, behaviour-policy rollouts and the reward scoring that feeds the combined offline-GRPO
    export, then the one-GPU GRPO run. Scoring the trained adapter is a follow-up: merge it with the
    app's ``merge`` function, then call :func:`eval_job` with the merged checkpoint as ``model``;
    ``scripts.evaluate_combined`` then turns the predictions into the combined metrics.
    """
    gpu = _require_gpu_type(gpu_type)
    version = _require_commit(code_version) if code_version is not None else git_version()
    code_dir = code_directory(version)
    combined_root = _require_volume_path(COMBINED_EXPORT_DIR, field="combined export dir")
    rollout_qa = _require_volume_path(COMBINED_RL_POOL, field="combined RL pool", suffix=".jsonl")
    rollout_images = _require_volume_path(COMBINED_RECORD_IMAGES, field="combined images", suffix=".jsonl")

    preparation = prepare_job(
        code_dir,
        experiment_id("prepare", "prepare-data", version),
        [
            "python",
            "-m",
            COMBINED_PREPARE_MODULE,
            "--data-root",
            COMBINED_DATA_ROOT,
            "--export-dir",
            COMBINED_EXPORT_DIR,
            "--config",
            _require_relative_config(COMBINED_PREPARE_CONFIG),
            "--download",
        ],
    )
    evaluation = eval_job(
        code_dir,
        experiment_id("serve", "eval-base", version),
        COMBINED_MODEL_HUB_ID,
        COMBINED_SERVED_MODEL_NAME,
        gpu,
        _require_volume_path(COMBINED_EVAL_QA, field="combined eval qa", suffix=".jsonl"),
        _require_volume_path(COMBINED_EVAL_IMAGES, field="combined eval images", suffix=".jsonl"),
        f"{EVALUATION_DIR}/{experiment_id('serve', 'eval-base', version)}",
        data_root=combined_root,
        split=COMBINED_EVAL_SPLIT,
        seed=COMBINED_EVAL_SEED,
        concurrency=COMBINED_EVAL_CONCURRENCY,
        dataset_version=COMBINED_DATASET_VERSION,
        prompt_version=COMBINED_EVAL_PROMPT_VERSION,
        config_path=COMBINED_EVAL_CONFIG,
    )
    rollout_id = experiment_id("serve", "rollout-base", version)
    rollout_output = f"{ROLLOUTS_DIR}/{rollout_id}"
    rollout = rollout_job(
        code_dir,
        rollout_id,
        COMBINED_MODEL_HUB_ID,
        COMBINED_SERVED_MODEL_NAME,
        gpu,
        rollout_qa,
        rollout_images,
        rollout_output,
        COMBINED_ROLLOUT_NUM_SAMPLES,
        COMBINED_ROLLOUT_MAX_TOKENS,
        combined_root,
        temperature=COMBINED_ROLLOUT_TEMPERATURE,
        top_p=COMBINED_ROLLOUT_TOP_P,
        seed=COMBINED_ROLLOUT_SEED,
        concurrency=COMBINED_ROLLOUT_CONCURRENCY,
        request_timeout=COMBINED_ROLLOUT_REQUEST_TIMEOUT,
        max_retries=COMBINED_ROLLOUT_MAX_RETRIES,
    )
    native_predictions = f"{EVALUATION_DIR}/{evaluation['experiment_id']}/predictions.jsonl"
    unified_predictions = f"{EVALUATION_DIR}/{evaluation['experiment_id']}/predictions_unified.jsonl"
    bridge = analyze_job(
        code_dir,
        experiment_id("analyze", "bridge-base", version),
        [
            "python",
            "-m",
            COMBINED_BRIDGE_MODULE,
            "--manifest",
            _require_volume_path(COMBINED_EVAL_MANIFEST, field="combined eval manifest", suffix=".json"),
            "--predictions",
            native_predictions,
            "--output",
            unified_predictions,
        ],
    )
    completions = f"{rollout_output}/completions.jsonl"
    rewards = f"{rollout_output}/rewards.jsonl"
    metrics = analyze_job(
        code_dir,
        experiment_id("analyze", "metrics-base", version),
        [
            "python",
            "-m",
            COMBINED_METRICS_MODULE,
            "--manifest",
            _require_volume_path(COMBINED_EVAL_MANIFEST, field="combined eval manifest", suffix=".json"),
            "--predictions",
            unified_predictions,
            "--output-dir",
            f"{EVALUATION_DIR}/{experiment_id('analyze', 'metrics-base', version)}",
            "--model",
            COMBINED_MODEL_HUB_ID,
            "--prompt-version",
            COMBINED_EVAL_PROMPT_VERSION,
            "--seed",
            str(COMBINED_EVAL_SEED),
            "--split",
            COMBINED_EVAL_SPLIT,
        ],
    )
    scoring = analyze_job(
        code_dir,
        experiment_id("analyze", "score", version),
        [
            "python",
            "-m",
            COMBINED_SCORE_MODULE,
            "--qa",
            rollout_qa,
            "--completions",
            completions,
            "--config",
            _require_relative_config(COMBINED_REWARD_CONFIG),
            "--output",
            rewards,
            "--summary",
            f"{rollout_output}/rewards_summary.json",
        ],
    )
    grpo_build = analyze_job(
        code_dir,
        experiment_id("analyze", "grpo-rows", version),
        [
            "python",
            "-m",
            COMBINED_GRPO_BUILD_MODULE,
            "--qa",
            rollout_qa,
            "--images",
            rollout_images,
            "--completions",
            completions,
            "--rewards",
            rewards,
            "--data-root",
            combined_root,
            "--output",
            _require_volume_path(COMBINED_GRPO_DATASET, field="combined GRPO dataset", suffix=".jsonl"),
            "--seed",
            str(COMBINED_ROLLOUT_SEED),
            "--group-size",
            str(COMBINED_ROLLOUT_NUM_SAMPLES),
            "--system-prompt-file",
            _require_volume_path(COMBINED_PROMPT_FILE, field="system prompt file"),
        ],
    )
    training = train_job(
        code_dir,
        experiment_id("train", "grpo-75-25", version),
        "grpo",
        gpu,
        _require_relative_config(COMBINED_TRAIN_CONFIG),
        [_require_volume_path(COMBINED_GRPO_DATASET, field="combined GRPO dataset", suffix=".jsonl")],
        COMBINED_TRAIN_OUTPUT,
    )
    return {
        "app": APP_NAME,
        "code_dir": code_dir,
        "gpu_type": gpu,
        "jobs": [
            {"function": resolve_function_name("prepare", gpu), "job": preparation},
            {"function": resolve_function_name("serve", gpu), "job": evaluation},
            {"function": resolve_function_name("analyze", gpu), "job": bridge},
            {"function": resolve_function_name("analyze", gpu), "job": metrics},
            {"function": resolve_function_name("serve", gpu), "job": rollout},
            {"function": resolve_function_name("analyze", gpu), "job": scoring},
            {"function": resolve_function_name("analyze", gpu), "job": grpo_build},
            {"function": resolve_function_name("train", gpu), "job": training},
        ],
        "notes": [
            f"prepare writes the combined records/pools under {COMBINED_EXPORT_DIR}",
            f"score writes rewards beside the rollout set; the combined GRPO export is {COMBINED_GRPO_DATASET}",
            f"checkpoints land under {CHECKPOINTS_DIR}/<train experiment_id>/{COMBINED_TRAIN_OUTPUT}",
            "a trained-adapter evaluation is a follow-up: merge the adapter with the app's merge "
            "function, then call eval_job with the merged checkpoint as model; scripts.evaluate_combined "
            "then scores the combined metrics from the predictions",
        ],
    }


# --- Submitting to the deployed app ---------------------------------------------------------------


def _require_modal() -> Any:
    """Import the Modal SDK on first use, naming the install remedy when it is absent."""
    try:
        return importlib.import_module("modal")
    except ImportError as error:
        raise RuntimeError(
            "the Modal SDK is not installed; run `uv tool install modal` and `modal setup` first"
        ) from error


def _read_job(job_path: str | None, *, stdin: bool) -> dict[str, Any]:
    """Read one job JSON from a path (``-`` reads stdin) or stdin; refuse anything but an object."""
    if stdin or job_path == "-":
        text = sys.stdin.read()
        source = "stdin"
    elif job_path:
        text = Path(job_path).read_text(encoding="utf-8")
        source = job_path
    else:
        raise SystemExit("submit needs --job FILE (or `--job -`) or --stdin")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise SystemExit(f"job JSON from {source} is not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise SystemExit(f"job JSON from {source} must be an object, got {type(payload).__name__}")
    return payload


def _submit(stage: str, gpu_type: str, payload: dict[str, Any], *, no_sync: bool) -> dict[str, Any]:
    """Fill in the pinned code directory and spawn the stage, returning its function and call id."""
    if no_sync:
        _require_code_directory(payload.get("code_dir"))
    else:
        payload = {**payload, **sync_code()}
    function_name = resolve_function_name(stage, gpu_type)
    modal = _require_modal()
    call = modal.Function.from_name(APP_NAME, function_name).spawn(payload)
    return {"function": function_name, "call_id": call.object_id, "code_dir": payload["code_dir"]}


# --- CLI ------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.combined_modal",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    sync = subcommands.add_parser("sync", help="upload the current commit's project tree to the volume")
    sync.add_argument("--modal-config", default=None, help="MODAL_CONFIG_PATH for the modal CLI")

    submit = subcommands.add_parser("submit", help="spawn one job on the deployed app")
    submit.add_argument("--stage", required=True, choices=["prepare", "analyze", "probe", "train", "serve"])
    submit.add_argument("--gpu", default="H100", choices=list(GPU_TYPES))
    submit.add_argument("--job", default=None, help="path to a JSON job description, or - for stdin")
    submit.add_argument("--stdin", action="store_true", help="read the job JSON from stdin")
    submit.add_argument("--no-sync", action="store_true", help="use the job's code_dir without re-uploading")

    wait = subcommands.add_parser("wait", help="block on a spawned call and print its result")
    wait.add_argument("call_id")
    cancel = subcommands.add_parser("cancel", help="cancel a spawned call")
    cancel.add_argument("call_id")

    plan = subcommands.add_parser("plan", help="print the combined pipeline's job JSONs without Modal")
    plan.add_argument("--gpu", default="H100", choices=list(GPU_TYPES))
    plan.add_argument("--code-version", default=None, help="commit to pin the plan to (default: HEAD)")

    subcommands.add_parser("functions", help="list the deployed function names and what each runs")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "functions":
        print(json.dumps(describe_functions(), indent=2, sort_keys=True))
        return 0
    if args.command == "plan":
        plan = build_combined_plan(code_version=args.code_version, gpu_type=args.gpu)
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    if args.command == "sync":
        print(json.dumps(sync_code(modal_config=args.modal_config), indent=2, sort_keys=True))
        return 0
    if args.command == "submit":
        header = _submit(args.stage, args.gpu, _read_job(args.job, stdin=args.stdin), no_sync=args.no_sync)
        print(json.dumps(header, indent=2, sort_keys=True))
        return 0
    if args.command == "wait":
        result = _require_modal().FunctionCall.from_id(args.call_id).get()
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, default=str))
        return int(result.get("returncode", 0)) if isinstance(result, dict) else 0
    if args.command == "cancel":
        _require_modal().FunctionCall.from_id(args.call_id).cancel()
        print(json.dumps({"cancelled": args.call_id}, indent=2, sort_keys=True))
        return 0
    raise AssertionError(f"unhandled command {args.command!r}")  # pragma: no cover - required subparser


if __name__ == "__main__":
    raise SystemExit(main())
