"""Modal driver for the Thai spatial-reasoning real-image post-training experiments.

Every stage runs in a pinned Halo 1.3.1 release image from ECR Public and keeps its inputs, checkpoints,
rollouts and evaluation on one Modal Volume (``halo-runs``, mounted at ``${HALO_DATA_ROOT}``).  The project code is
uploaded once per commit to ``${HALO_DATA_ROOT}/code/<git-sha>`` and each job names that directory, so a run never
executes code that changed under it after submission.  A stage reads a JSON job description, writes its own
run directory under ``${HALO_DATA_ROOT}/runs/<experiment_id>``, and records its wall-clock, GPU samples, artifacts
and estimated cost there and in ``${HALO_DATA_ROOT}/runs/registry.jsonl``.

Deploy once, then submit stages by name (each ``submit`` re-syncs the code directory first):

    modal deploy projects/thai_spatial/scripts/posttrain_modal.py
    python -m scripts.posttrain_modal sync
    python -m scripts.posttrain_modal submit --stage prepare --job /tmp/prepare.json
    python -m scripts.posttrain_modal wait <call-id>

The image holds Halo 1.3.1, not the checkout, so Halo code in the repository never reaches a run; only the
project's own scripts and configs do, through the code directory.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

try:  # The Modal SDK is needed only to deploy/run the app, never by the pure builders below.
    import modal
except ImportError:  # pragma: no cover - exercised on a host without the Modal SDK
    modal = None  # type: ignore[assignment]

REMOTE_HALO = "/workspace"


def _find_checkout(module_file: str = __file__) -> Path | None:
    """The checkout root this module sits in, or ``None`` when Modal loaded the module in a container."""
    here = Path(module_file).resolve()
    for parent in here.parents:
        if (parent / "halo").is_dir() and (parent / "CLAUDE.md").is_file():
            return parent
    return None


_CHECKOUT_ROOT = _find_checkout()
REPO_ROOT = _CHECKOUT_ROOT if _CHECKOUT_ROOT is not None else Path(__file__).resolve().parent
PROJECT_DIR = REPO_ROOT / "projects" / "thai_spatial"
LOCAL_CHAT_TEMPLATE = REPO_ROOT / "jinja-templates" / "qwen3" / "qwen3.5-native.jinja"

#: The deployed app name. A handoff phase or a second agent must set ``THAI_SPATIAL_MODAL_APP`` so the
#: two deployments never share functions, volumes-churn or job histories.
APP_NAME = os.environ.get("THAI_SPATIAL_MODAL_APP", "thai-spatial-posttrain")
VOLUME_NAME = "halo-runs"
VOLUME_MOUNT = "${HALO_DATA_ROOT}"
HALO_RELEASE = "1.3.1"
VLLM_RELEASE = "vllm-0.32.0"

#: Every writable artifact of one phase lives under this prefix, so two experiments or two agents never
#: write the same run, checkpoint, rollout or evaluation path. The dataset and the HF weight cache are
#: shared read-mostly inputs directly under the volume mount.
SCRATCH_ROOT = os.environ.get("THAI_SPATIAL_MODAL_ROOT", VOLUME_MOUNT).rstrip("/")
CACHE_DIR = f"{VOLUME_MOUNT}/cache/huggingface"
DATA_DIR = f"{VOLUME_MOUNT}/data/thai-spatial"
RUNS_DIR = f"{SCRATCH_ROOT}/runs"
CHECKPOINTS_DIR = f"{SCRATCH_ROOT}/checkpoints"
ROLLOUTS_DIR = f"{SCRATCH_ROOT}/rollouts"
EVALUATION_DIR = f"{SCRATCH_ROOT}/evaluation"
CODE_ROOT = f"{SCRATCH_ROOT}/code"

#: Where the synced project tree keeps the chat template the vLLM server must be given.
CHAT_TEMPLATE_ASSET = "_assets/qwen3.5-native.jinja"

TRAINER_IMAGE_BY_GPU: dict[str, str] = {
    "H100": f"public.ecr.aws/whitecircle/halo:hopper-{HALO_RELEASE}",
    "H200": f"public.ecr.aws/whitecircle/halo:hopper-{HALO_RELEASE}",
    "B200": f"public.ecr.aws/whitecircle/halo:blackwell-{HALO_RELEASE}",
    "B300": f"public.ecr.aws/whitecircle/halo:blackwell-{HALO_RELEASE}",
}
#: The stages registered on deploy. B200/B300 are added after a Hopper smoke test passes, because their
#: image is a separate 45 GB Blackwell pull and no run has needed Blackwell memory yet.
REGISTERED_GPUS = ("H100", "H200")
VLLM_IMAGE = f"public.ecr.aws/whitecircle/halo:{VLLM_RELEASE}-{HALO_RELEASE}"

#: Halo entry scripts per training method, relative to the image's own checkout.
TRAINING_SCRIPTS = {
    "sft": f"{REMOTE_HALO}/scripts/training/sft.py",
    "grpo": f"{REMOTE_HALO}/scripts/training/grpo/offline.py",
}
MERGE_SCRIPT = f"{REMOTE_HALO}/scripts/after_training/merge_peft_adapters.py"

PRICE_FILE = PROJECT_DIR / "configs" / "posttrain" / "pricing.yaml"

#: The container's price table: Modal USD per GPU-second, the same values ``PRICE_FILE`` holds on the
#: launcher's machine, so a container without the checkout can still record an estimated cost.
DEFAULT_PRICES = {
    "H100": 0.001192,
    "H200": 0.001386,
    "B200": 0.002081,
    "B300": 0.002497,
}

SCRATCH_ENV = {
    "HF_HOME": CACHE_DIR,
    "HF_DATASETS_CACHE": f"{CACHE_DIR}/datasets",
    "HUGGINGFACE_HUB_CACHE": f"{CACHE_DIR}/hub",
    "TMPDIR": f"{SCRATCH_ROOT}/tmp",
    "HALO_DATA_ROOT": SCRATCH_ROOT,
    # The container recomputes the same app name and scratch root from its own environment.
    "THAI_SPATIAL_MODAL_APP": APP_NAME,
    "THAI_SPATIAL_MODAL_ROOT": SCRATCH_ROOT,
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "TOKENIZERS_PARALLELISM": "false",
    # Compiled kernels and vLLM's compile cache live on the volume so every serve job does not recompile.
    "TORCHINDUCTOR_CACHE_DIR": f"{SCRATCH_ROOT}/cache/torchinductor",
    "TRITON_CACHE_DIR": f"{SCRATCH_ROOT}/cache/triton",
    "VLLM_CACHE_ROOT": f"{SCRATCH_ROOT}/cache/vllm",
}

#: Top-level directories the code sync never uploads: scratch data and local environments.
SYNC_IGNORED_ROOTS = ("data", "data_store")
#: Directory and file names the code sync never uploads at any depth.
SYNC_IGNORED_NAMES = ("__pycache__", ".venv", ".uv-cache", ".pytest_cache", ".ruff_cache", ".mypy_cache")


def sync_ignore(source: Path) -> Any:
    """The ``copytree`` ignore callback: scratch roots at the top level, caches anywhere, no data packages."""

    def ignore(directory: str, names: list[str]) -> set[str]:
        current = Path(directory).resolve()
        ignored = {name for name in names if name in SYNC_IGNORED_NAMES or name.endswith(".egg-info")}
        if current == source.resolve():
            ignored.update(name for name in names if name in SYNC_IGNORED_ROOTS)
        return ignored

    return ignore


def load_prices(path: Path | None = None) -> dict[str, float]:
    """Modal USD per GPU-second by GPU type; the checkout's pricing config wins, a container falls back."""
    candidate = PRICE_FILE if path is None else path
    if not candidate.is_file():
        if path is not None:
            raise FileNotFoundError(f"pricing config not found: {candidate}")
        return dict(DEFAULT_PRICES)
    payload = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
    prices = payload.get("usd_per_second")
    if not isinstance(prices, dict) or not prices:
        raise ValueError(f"{candidate} must hold a non-empty usd_per_second mapping")
    return {str(name): float(value) for name, value in prices.items()}


def estimate_cost(gpu_type: str, gpu_count: int, seconds: float, prices: dict[str, float] | None = None) -> float:
    """Modal cost estimate in USD for one container's billed lifetime."""
    table = load_prices() if prices is None else prices
    if gpu_type not in table:
        raise ValueError(f"no Modal price for GPU type {gpu_type!r}; known: {sorted(table)}")
    if gpu_count < 1:
        raise ValueError(f"gpu_count must be at least 1, got {gpu_count}")
    return round(table[gpu_type] * gpu_count * max(seconds, 0.0), 6)


def utc_now() -> str:
    """The ISO-8601 UTC timestamp run manifests record."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_stamp() -> str:
    """A filesystem-safe UTC stamp, unique to the second, for one stage attempt."""
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def new_experiment_id(stage: str, slug: str, code_version: str) -> str:
    """``<date>-<stage>-<slug>-<7-hex-prefix>``: unique per launch and traceable to the submitted code."""
    if not slug or any(character.isspace() for character in slug):
        raise ValueError(f"experiment slug must be a non-empty single token, got {slug!r}")
    return f"{datetime.now(UTC).strftime('%Y%m%d')}-{stage}-{slug}-{(code_version or 'unknown')[:7]}"


def gpu_function_name(stage: str, gpu_type: str) -> str:
    """The deployed Modal function for one GPU stage on one GPU type."""
    normalized = gpu_type.upper()
    if normalized not in TRAINER_IMAGE_BY_GPU:
        raise ValueError(f"unsupported GPU type {gpu_type!r}; Halo trains on {sorted(TRAINER_IMAGE_BY_GPU)}")
    if normalized not in REGISTERED_GPUS:
        raise ValueError(f"GPU type {normalized} is not registered yet; registered: {list(REGISTERED_GPUS)}")
    architecture = "b200" if normalized in {"B200", "B300"} else "h100"
    if stage not in {"train", "serve"}:
        raise ValueError(f"no GPU function for stage {stage!r}; only train and serve run on a GPU")
    return f"{stage}_{architecture}"


def build_training_command(method: str, config_path: str, gpus: int = 1) -> list[str]:
    """The Halo command for one training method; one GPU uses ``python``, more use ``torchrun``."""
    if method not in TRAINING_SCRIPTS:
        raise ValueError(f"unknown training method {method!r}; choose one of {sorted(TRAINING_SCRIPTS)}")
    if gpus < 1:
        raise ValueError(f"gpus must be at least 1, got {gpus}")
    script = TRAINING_SCRIPTS[method]
    if gpus == 1:
        return ["python", script, config_path]
    return ["torchrun", f"--nproc_per_node={gpus}", script, config_path]


def build_serve_command(
    model: str,
    served_model_name: str,
    chat_template: str,
    *,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.90,
    port: int = 8000,
) -> list[str]:
    """The vLLM command that serves one model for rollout generation and evaluation.

    It carries none of the trainer's weight-sync flags: offline rollout and evaluation never push weights.
    """
    if not model:
        raise ValueError("serve needs a model id or checkpoint path")
    if not chat_template:
        raise ValueError("serve needs the chat template path")
    if not 0.0 < gpu_memory_utilization < 1.0:
        raise ValueError(f"gpu_memory_utilization must be inside (0, 1), got {gpu_memory_utilization}")
    return [
        "vllm",
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        served_model_name,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--limit-mm-per-prompt",
        '{"image": 1, "video": 0}',
        "--chat-template",
        chat_template,
    ]


def build_merge_command(adapter_dir: str, output_dir: str) -> list[str]:
    """The Halo command that folds a LoRA adapter into its base for serving."""
    if not adapter_dir or not output_dir:
        raise ValueError("merge needs both an adapter_dir and an output_dir")
    return ["python", MERGE_SCRIPT, "--adapter_dir", adapter_dir, "--output_dir", output_dir, "--streaming"]


def build_serve_task(name: str, argv: Sequence[str]) -> list[str]:
    """The project CLI command for one serve-stage task, run with the vLLM image's own interpreter."""
    modules = {"rollout": "scripts.generate_rollouts", "eval": "scripts.evaluate"}
    if name not in modules:
        raise ValueError(f"unknown serve task {name!r}; choose one of {sorted(modules)}")
    return ["python3", "-m", modules[name], *(str(item) for item in argv)]


def write_runtime_config(
    template_path: Path,
    run_dir: Path,
    *,
    datasets: Sequence[str],
    output_dir: str,
    overrides: dict[str, Any],
) -> Path:
    """Write the run's YAML: the project template with the volume dataset paths, output dir and overrides."""
    if not template_path.is_file():
        raise FileNotFoundError(f"training config not found: {template_path}")
    payload = yaml.safe_load(template_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"{template_path} must hold a YAML mapping")
    payload["dataset"] = [str(item) for item in datasets]
    payload["output_dir"] = output_dir
    payload.update(overrides)
    target = run_dir / "config.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return target


def code_directory(version: str) -> str:
    """The container path of the synced project tree for one commit (inside the mounted volume)."""
    if not version or len(version) < 7:
        raise ValueError(f"code version must be a full git commit; got {version!r}")
    return f"{CODE_ROOT}/{version}"


def code_upload_path(version: str) -> str:
    """The volume-relative path a sync uploads a commit's project tree to (inside its scratch root)."""
    if not version or len(version) < 7:
        raise ValueError(f"code version must be a full git commit; got {version!r}")
    if CODE_ROOT.startswith(VOLUME_MOUNT):
        return f"{CODE_ROOT[len(VOLUME_MOUNT):]}/{version}"
    return f"{CODE_ROOT}/{version}"


def git_version(directory: Path = PROJECT_DIR) -> str:
    """The HEAD commit of the checkout the launcher runs from."""
    result = subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(f"cannot read the git version of {directory}: {result.stderr.strip()}")
    return result.stdout.strip()


def describe_app() -> dict[str, str]:
    """The deployed function names and the stage each runs."""
    described = {
        "prepare": "CPU frozen-package import, record validation, Halo-row sample and fixed eval sets",
        "analyze": "CPU scoring/analysis stage for one project script argv",
        "merge": "CPU LoRA adapter merge (Halo image, no GPU) for a servable checkpoint",
        "probe": "CPU inspection inside the Halo image (torch available) for one project script argv",
    }
    for gpu_type in REGISTERED_GPUS:
        suffix = "b200" if gpu_type in {"B200", "B300"} else "h100"
        described[f"train_{suffix}"] = f"Halo SFT / offline GRPO on one {gpu_type}"
        described[f"serve_{suffix}"] = f"vLLM serve one model and run rollout/eval tasks on one {gpu_type}"
    return described


def resolve_function_name(stage: str, gpu_type: str) -> str:
    """The deployed function a submit call targets, refusing an unknown stage."""
    if stage in {"prepare", "analyze", "merge", "probe"}:
        return stage
    return gpu_function_name(stage, gpu_type)


def sync_code(source: Path = PROJECT_DIR) -> dict[str, str]:
    """Upload the project tree for the current commit to the volume and return its code directory.

    The upload goes to a staged copy so no file the running agents change mid-copy can split the snapshot,
    and the asset directory carries the chat template the vLLM image cannot import from its own tree.
    """
    version = git_version(source)
    remote = code_upload_path(version)
    with tempfile.TemporaryDirectory(prefix="thai-spatial-sync-") as staging:
        staged = Path(staging) / "project"
        shutil.copytree(source, staged, ignore=sync_ignore(source))
        assets = staged / "_assets"
        assets.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(LOCAL_CHAT_TEMPLATE, staged / CHAT_TEMPLATE_ASSET)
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
        print(f"uploading code {version} to {remote}", flush=True)
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"code sync failed: {result.stderr.strip() or result.stdout.strip()}")
    return {"code_dir": code_directory(version), "code_version": version}


def _require_modal() -> Any:
    if modal is None:
        raise RuntimeError("the Modal SDK is not installed; `uv tool install modal && modal setup` first")
    return modal


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _seconds_between(started: str, finished: str) -> float:
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return (datetime.strptime(finished, fmt) - datetime.strptime(started, fmt)).total_seconds()


def _tee(command: Sequence[str], log_path: Path, *, cwd: str | None = None, env: dict[str, str] | None = None) -> int:
    """Run ``command``, copying its merged output to ``log_path`` and to the container log."""
    print(f"running: {shlex.join(command)}", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            list(command),
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        return process.wait()


@contextmanager
def _gpu_sampler(path: Path) -> Iterator[list[int]]:
    """Record each GPU's ``memory.used`` every 15 s while the body runs; the list keeps the samples in MiB."""
    samples: list[int] = []
    stop = threading.Event()

    def sample() -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            while not stop.is_set():
                try:
                    output = subprocess.run(
                        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                        capture_output=True,
                        text=True,
                        timeout=20,
                        check=False,
                    ).stdout
                    used = [int(value) for value in output.split() if value.strip().isdigit()]
                    if used:
                        samples.append(max(used))
                        handle.write(",".join(str(value) for value in used) + "\n")
                        handle.flush()
                except (OSError, subprocess.SubprocessError):
                    pass
                stop.wait(15)

    thread = threading.Thread(target=sample, name="gpu-sampler", daemon=True)
    thread.start()
    try:
        yield samples
    finally:
        stop.set()
        thread.join(timeout=30)


@contextmanager
def _periodic_commit(volume: Any, interval_seconds: int = 600) -> Iterator[None]:
    """Commit the volume every ``interval_seconds`` so a preempted stage keeps what it already wrote."""
    stop = threading.Event()

    def commit() -> None:
        while not stop.wait(interval_seconds):
            try:
                volume.commit()
            except Exception as error:  # a failed periodic commit must not end the stage
                print(f"periodic volume commit failed: {error}", flush=True)

    thread = threading.Thread(target=commit, name="volume-committer", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=60)


def _refresh_volume() -> None:
    """Reload the mount before a stage reads it; a container's volume view starts frozen at container start.

    A reload is best-effort: Modal refuses one while this container holds open files on the volume, and the
    mount already carries everything committed before the container started.
    """
    try:
        _volume().reload()
    except Exception as error:  # a refresh failure must not refuse a stage whose inputs are already mounted
        print(f"volume reload refused (using the mount's current view): {error}", flush=True)


def _job_code_directory(job: dict[str, Any]) -> str:
    """The job's pinned project-code directory on the volume; a job without one is refused."""
    directory = str(job.get("code_dir", ""))
    if not directory.startswith(f"{CODE_ROOT}/"):
        raise ValueError(f"job needs code_dir under {CODE_ROOT}; got {directory!r}")
    return directory


def _stage_environment(job: dict[str, Any]) -> dict[str, str]:
    """The container environment for a project script: the volume caches, pinned code, and the job's vars."""
    directory = _job_code_directory(job)
    environment = dict(os.environ)
    environment.update(SCRATCH_ENV)
    inherited = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = f"{directory}:{inherited}" if inherited else directory
    for key, value in job.get("env", {}).items():
        environment[str(key)] = str(value)
    return environment


def _record_registry(entry: dict[str, Any]) -> None:
    """Append one finished stage to the shared registry (one small line, append-only)."""
    path = Path(RUNS_DIR) / "registry.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")


def _run_directory(experiment_id: str, stage: str) -> Path:
    run_dir = Path(RUNS_DIR) / experiment_id / f"{stage}-{run_stamp()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _commit_volume() -> None:
    """Persist this container's writes; a stage's artifacts must survive its container."""
    try:
        _volume().commit()
    except Exception as error:  # a failed commit is reported, the stage's result is kept
        print(f"volume commit failed: {error}", flush=True)


def _finish_stage(run_dir: Path, result: dict[str, Any], returncode: int, log_name: str) -> None:
    _write_json(run_dir / "result.json", result)
    _record_registry(result)
    _commit_volume()
    if returncode != 0:
        raise RuntimeError(f"{result['stage']} failed with exit code {returncode}; see {run_dir / log_name}")


def _cpu_stage(job: dict[str, Any]) -> dict[str, Any]:
    """Run one project CLI command on a CPU worker and record its run directory."""
    _refresh_volume()
    experiment_id = job["experiment_id"]
    run_dir = _run_directory(experiment_id, job["stage"])
    argv = [str(item) for item in job.get("argv", [])]
    if not argv:
        raise ValueError("a CPU job needs a non-empty argv list")
    if argv[0] in {"python", "python3"}:
        # The CPU image needs no particular interpreter name; use the one running this function.
        argv[0] = sys.executable
    _write_json(run_dir / "job.json", {**job, "run_dir": str(run_dir)})
    started = utc_now()
    returncode = _tee(
        argv, run_dir / "run.log", cwd=_job_code_directory(job), env=_stage_environment(job)
    )
    finished = utc_now()
    result = {
        "stage": job["stage"],
        "experiment_id": experiment_id,
        "code_dir": job["code_dir"],
        "started_at": started,
        "finished_at": finished,
        "gpu_type": "cpu",
        "gpu_count": 0,
        "peak_gpu_memory_mib": None,
        "estimated_cost_usd": 0.0,
        "returncode": returncode,
        "argv": argv,
        "run_dir": str(run_dir),
    }
    _finish_stage(run_dir, result, returncode, "run.log")
    return result


def _training_stage(job: dict[str, Any]) -> dict[str, Any]:
    """Run one Halo SFT or offline-GRPO job against a volume-held dataset, on one GPU."""
    _refresh_volume()
    experiment_id = job["experiment_id"]
    method = job["method"]
    gpu_type = job.get("gpu_type", "H100").upper()
    gpus = int(job.get("gpus", 1))
    code_dir = _job_code_directory(job)
    run_dir = _run_directory(experiment_id, job["stage"])
    output_dir = f"{CHECKPOINTS_DIR}/{experiment_id}/{job['output_name']}"
    overrides = dict(job.get("overrides", {}))
    if Path(output_dir).glob("checkpoint-*"):
        overrides.setdefault("resume_from_checkpoint", True)
        print(f"resuming from the checkpoints already under {output_dir}", flush=True)
    config_path = write_runtime_config(
        Path(code_dir) / job["config"],
        run_dir,
        datasets=list(job["datasets"]),
        output_dir=output_dir,
        overrides=overrides,
    )
    _write_json(run_dir / "job.json", {**job, "run_dir": str(run_dir), "output_dir": output_dir})
    _write_json(
        run_dir / "environment.json",
        {
            "halo_release": HALO_RELEASE,
            "trainer_image": TRAINER_IMAGE_BY_GPU[gpu_type],
            "gpu_type": gpu_type,
            "gpus": gpus,
            "python": sys.version,
            "hostname": os.uname().nodename,
        },
    )
    started = utc_now()
    with _gpu_sampler(run_dir / "gpu.csv") as samples, _periodic_commit(_volume()):
        returncode = _tee(
            build_training_command(method, str(config_path), gpus),
            run_dir / "train.log",
            cwd=code_dir,
            env=_stage_environment(job),
        )
        for state in sorted(Path(output_dir).glob("checkpoint-*/trainer_state.json")):
            target = run_dir / "trainer_state" / state.parent.name
            target.mkdir(parents=True, exist_ok=True)
            target.joinpath("trainer_state.json").write_text(state.read_text(encoding="utf-8"), encoding="utf-8")
    finished = utc_now()
    duration = _seconds_between(started, finished)
    result = {
        "stage": job["stage"],
        "experiment_id": experiment_id,
        "code_dir": code_dir,
        "started_at": started,
        "finished_at": finished,
        "gpu_type": gpu_type,
        "gpu_count": gpus,
        "peak_gpu_memory_mib": max(samples) if samples else None,
        "estimated_cost_usd": estimate_cost(gpu_type, gpus, duration),
        "returncode": returncode,
        "method": method,
        "config": str(config_path),
        "output_dir": output_dir,
        "datasets": list(job["datasets"]),
        "overrides": overrides,
        "run_dir": str(run_dir),
    }
    _finish_stage(run_dir, result, returncode, "train.log")
    return result


def _wait_for_server(process: subprocess.Popen, url: str, timeout_seconds: float) -> None:
    """Block until the vLLM health route answers, or raise naming the server's exit."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {process.returncode} before it became ready")
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            time.sleep(5)
    raise TimeoutError(f"vLLM did not answer {url} within {timeout_seconds:.0f}s")


def _serve_stage(job: dict[str, Any]) -> dict[str, Any]:
    """Serve one model with vLLM and run rollout-generation and/or evaluation tasks against it."""
    _refresh_volume()
    experiment_id = job["experiment_id"]
    gpu_type = job.get("gpu_type", "H100").upper()
    gpus = int(job.get("gpus", 1))
    code_dir = _job_code_directory(job)
    run_dir = _run_directory(experiment_id, job["stage"])
    model = job["model"]
    served_model_name = job.get("served_model_name", "thai-spatial")
    environment = _stage_environment(job)
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(str(index) for index in range(gpus))
    _write_json(run_dir / "job.json", {**job, "run_dir": str(run_dir)})
    _write_json(
        run_dir / "environment.json",
        {"halo_release": HALO_RELEASE, "vllm_image": VLLM_IMAGE, "gpu_type": gpu_type, "python": sys.version},
    )
    command = build_serve_command(
        model,
        served_model_name,
        f"{code_dir}/{CHAT_TEMPLATE_ASSET}",
        max_model_len=int(job.get("max_model_len", 8192)),
        gpu_memory_utilization=float(job.get("gpu_memory_utilization", 0.90)),
    )
    started = utc_now()
    task_results: list[dict[str, Any]] = []
    samples: list[int] = []
    server_log = (run_dir / "vllm.log").open("w", encoding="utf-8")
    server = subprocess.Popen(command, stdout=server_log, stderr=subprocess.STDOUT, env=environment, cwd="/")
    try:
        _wait_for_server(server, "http://127.0.0.1:8000/health", float(job.get("startup_timeout_seconds", 900)))
        with _gpu_sampler(run_dir / "gpu.csv") as samples, _periodic_commit(_volume()):
            for index, task in enumerate(job["tasks"]):
                argv = build_serve_task(task["kind"], task["argv"])
                if "--base-url" not in task["argv"]:
                    argv.extend(["--base-url", "http://127.0.0.1:8000/v1"])
                if task["kind"] == "rollout" and "--model" not in task["argv"]:
                    argv.extend(["--model", served_model_name])
                task_log = run_dir / f"task-{index}-{task['kind']}.log"
                returncode = _tee(argv, task_log, cwd=code_dir, env=environment)
                task_results.append(
                    {"kind": task["kind"], "argv": argv, "returncode": returncode, "log": str(task_log)}
                )
                if returncode != 0:
                    raise RuntimeError(f"serve task {task['kind']} failed with exit code {returncode}; see {task_log}")
    finally:
        server.terminate()
        try:
            server.wait(timeout=120)
        except subprocess.TimeoutExpired:
            server.kill()
        server_log.close()
    finished = utc_now()
    duration = _seconds_between(started, finished)
    result = {
        "stage": job["stage"],
        "experiment_id": experiment_id,
        "code_dir": code_dir,
        "started_at": started,
        "finished_at": finished,
        "gpu_type": gpu_type,
        "gpu_count": gpus,
        "peak_gpu_memory_mib": max(samples) if samples else None,
        "estimated_cost_usd": estimate_cost(gpu_type, gpus, duration),
        "returncode": 0,
        "model": model,
        "served_model_name": served_model_name,
        "tasks": task_results,
        "run_dir": str(run_dir),
    }
    _finish_stage(run_dir, result, 0, "vllm.log")
    return result


def _merge_stage(job: dict[str, Any]) -> dict[str, Any]:
    """Fold a LoRA adapter into its base checkpoint on a CPU worker, for vLLM serving."""
    _refresh_volume()
    experiment_id = job["experiment_id"]
    run_dir = _run_directory(experiment_id, job["stage"])
    _write_json(run_dir / "job.json", {**job, "run_dir": str(run_dir)})
    started = utc_now()
    # The Halo merge script imports Halo's own `scripts` package. The project's `scripts` is a regular
    # package and would shadow it, so this stage's path is Halo's checkout only.
    environment = _stage_environment(job)
    inherited = os.environ.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = f"{REMOTE_HALO}:{inherited}".rstrip(":")
    returncode = _tee(
        build_merge_command(job["adapter_dir"], job["output_dir"]),
        run_dir / "merge.log",
        cwd=REMOTE_HALO,
        env=environment,
    )
    finished = utc_now()
    result = {
        "stage": job["stage"],
        "experiment_id": experiment_id,
        "code_dir": job["code_dir"],
        "started_at": started,
        "finished_at": finished,
        "gpu_type": "cpu",
        "gpu_count": 0,
        "peak_gpu_memory_mib": None,
        "estimated_cost_usd": 0.0,
        "returncode": returncode,
        "adapter_dir": job["adapter_dir"],
        "output_dir": job["output_dir"],
        "run_dir": str(run_dir),
    }
    _finish_stage(run_dir, result, returncode, "merge.log")
    return result


_VOLUME_SINGLETON: Any = None


def _volume() -> Any:
    """The process-wide ``halo-runs`` volume handle (one per container)."""
    global _VOLUME_SINGLETON
    if _VOLUME_SINGLETON is None:
        _VOLUME_SINGLETON = _require_modal().Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
    return _VOLUME_SINGLETON


def _pinned_volume() -> Any:
    return _require_modal().Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def _cpu_image() -> Any:
    """A dependency-light CPU image for dataset preparation and analysis."""
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("huggingface_hub[hf_transfer]", "numpy", "pyarrow", "pillow", "pyyaml", "safetensors")
        .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", **SCRATCH_ENV})
    )


def _trainer_image(gpu_type: str) -> Any:
    """The pinned Halo trainer image for one architecture."""
    return modal.Image.from_registry(TRAINER_IMAGE_BY_GPU[gpu_type.upper()]).entrypoint([]).env(dict(SCRATCH_ENV))


def _vllm_image() -> Any:
    """The pinned Halo vLLM image; its own PYTHONPATH carries the Halo vLLM patches and stays untouched."""
    return (
        modal.Image.from_registry(VLLM_IMAGE)
        .entrypoint([])
        .env({"VLLM_SERVER_DEV_MODE": "0", **SCRATCH_ENV})
    )


if modal is not None:
    app = modal.App(APP_NAME)
    _VOLUMES = {VOLUME_MOUNT: _pinned_volume()}
    _SECRETS = [modal.Secret.from_name("huggingface-secret")]
    _RETRIES = modal.Retries(max_retries=1, initial_delay=30, backoff_coefficient=2.0)

    @app.function(
        image=_cpu_image(),
        cpu=8,
        memory=32768,
        volumes=_VOLUMES,
        secrets=_SECRETS,
        timeout=3 * 3600,
        retries=modal.Retries(max_retries=2, initial_delay=10, backoff_coefficient=2.0),
    )
    def prepare(job: dict[str, Any]) -> dict[str, Any]:
        return _cpu_stage(job)

    @app.function(
        image=_cpu_image(),
        cpu=8,
        memory=32768,
        volumes=_VOLUMES,
        secrets=_SECRETS,
        timeout=2 * 3600,
        retries=_RETRIES,
    )
    def analyze(job: dict[str, Any]) -> dict[str, Any]:
        return _cpu_stage(job)

    @app.function(
        image=_trainer_image("H100"),
        cpu=8,
        memory=32768,
        volumes=_VOLUMES,
        secrets=_SECRETS,
        timeout=2 * 3600,
        retries=_RETRIES,
    )
    def merge(job: dict[str, Any]) -> dict[str, Any]:
        return _merge_stage(job)

    @app.function(
        image=_trainer_image("H100"),
        cpu=8,
        memory=32768,
        volumes=_VOLUMES,
        secrets=_SECRETS,
        timeout=2 * 3600,
        retries=_RETRIES,
    )
    def probe(job: dict[str, Any]) -> dict[str, Any]:
        return _cpu_stage(job)

    @app.function(
        name="train_h100",
        image=_trainer_image("H100"),
        gpu="H100",
        cpu=16,
        memory=65536,
        volumes=_VOLUMES,
        secrets=_SECRETS,
        timeout=6 * 3600,
        retries=_RETRIES,
    )
    def train_h100(job: dict[str, Any]) -> dict[str, Any]:
        return _training_stage(job)

    @app.function(
        name="train_h200",
        image=_trainer_image("H200"),
        gpu="H200",
        cpu=16,
        memory=65536,
        volumes=_VOLUMES,
        secrets=_SECRETS,
        timeout=6 * 3600,
        retries=_RETRIES,
    )
    def train_h200(job: dict[str, Any]) -> dict[str, Any]:
        return _training_stage(job)

    @app.function(
        name="serve_h100",
        image=_vllm_image(),
        gpu="H100",
        cpu=16,
        memory=65536,
        volumes=_VOLUMES,
        secrets=_SECRETS,
        timeout=4 * 3600,
        retries=_RETRIES,
    )
    def serve_h100(job: dict[str, Any]) -> dict[str, Any]:
        return _serve_stage(job)

    @app.function(
        name="serve_h200",
        image=_vllm_image(),
        gpu="H200",
        cpu=16,
        memory=65536,
        volumes=_VOLUMES,
        secrets=_SECRETS,
        timeout=4 * 3600,
        retries=_RETRIES,
    )
    def serve_h200(job: dict[str, Any]) -> dict[str, Any]:
        return _serve_stage(job)

else:
    app = None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("sync", help="upload the current checkout as the pinned code directory")
    submit = sub.add_parser("submit", help="spawn one stage on the deployed app")
    submit.add_argument(
        "--stage", required=True, choices=["prepare", "analyze", "merge", "probe", "train", "serve"]
    )
    submit.add_argument("--gpu", default="H100", choices=sorted(TRAINER_IMAGE_BY_GPU))
    submit.add_argument("--job", required=True, help="path to a JSON job description, or - for stdin")
    submit.add_argument("--no-sync", action="store_true", help="use the job's code_dir without re-uploading")
    wait = sub.add_parser("wait", help="block on a spawned call and print its result")
    wait.add_argument("call_id")
    cancel = sub.add_parser("cancel", help="cancel a spawned call")
    cancel.add_argument("call_id")
    sub.add_parser("functions", help="print the deployed function names and what each runs")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "functions":
        print(json.dumps(describe_app(), indent=2, sort_keys=True))
        return 0
    _require_modal()
    if args.command == "sync":
        print(json.dumps(sync_code(), indent=2, sort_keys=True))
        return 0
    if args.command == "submit":
        payload = json.loads(sys.stdin.read() if args.job == "-" else Path(args.job).read_text(encoding="utf-8"))
        if not args.no_sync:
            payload.update(sync_code())
        elif "code_dir" not in payload:
            raise SystemExit("--no-sync needs a job that already names its code_dir")
        function_name = resolve_function_name(args.stage, args.gpu)
        call = modal.Function.from_name(APP_NAME, function_name).spawn(payload)
        print(
            json.dumps(
                {"function": function_name, "call_id": call.object_id, "code_dir": payload["code_dir"]}, indent=2
            )
        )
        return 0
    call = modal.FunctionCall.from_id(args.call_id)
    if args.command == "cancel":
        call.cancel()
        print(json.dumps({"cancelled": args.call_id}))
        return 0
    result = call.get()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return int(result.get("returncode", 0)) if isinstance(result, dict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
