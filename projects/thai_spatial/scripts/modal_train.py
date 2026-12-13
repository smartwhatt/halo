"""Modal deployment for the Thai spatial-reasoning curriculum (most training runs).

Modal runs Halo on datacenter GPUs from Halo's public ECR image; this script adds
our project code to that image, mounts one Modal Volume for data and checkpoints,
and runs the export/SFT/offline-GRPO commands there. The NVIDIA Brev hero run
uses the same commands from the repository checkout instead; see README.

Nothing here runs without `modal setup` and a Modal account. The module-level
imports stay importable without the `modal` package so the command builders can be
unit-tested on a CPU-only host.

Examples (after `uv tool install modal`, `modal setup`, and a `halo-runs` volume):
    modal volume put halo-runs data_store/thai_spatial /data/thai_spatial
    modal run scripts/modal_train.py --stage export \
        --data-root ${HALO_DATA_ROOT}/data/thai_spatial \
        --out-dir ${HALO_DATA_ROOT}/exports/v1 --dataset-version thai_spatial-v1
    modal run scripts/modal_train.py --stage sft --config configs/sft/qwen3.5-4b-vl-thai-spatial.yaml \
        --dataset ${HALO_DATA_ROOT}/exports/v1/halo/sft/train.jsonl --run-name qwen35-4b-sft --gpus 1
    modal run scripts/modal_train.py --stage grpo \
        --config configs/rl/offline_grpo-nemotron-3.5-super-vl-ep8.yaml \
        --dataset ${HALO_DATA_ROOT}/exports/v1/halo/offline_grpo/train.jsonl --run-name nemotron-grpo --gpus 8
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import yaml

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROJECT_REMOTE_PATH = "/workspace/projects/thai_spatial"
SCRATCH = "${HALO_DATA_ROOT}"

#: Halo image tag per GPU type; pinned release tags so Modal caches the image.
HALO_IMAGE_BY_GPU: dict[str, str] = {
    "B200": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
    "B300": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
    "H200": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "H100": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
}

#: Training method -> Halo entry script.
TRAINING_SCRIPTS: dict[str, str] = {
    "sft": "scripts/training/sft.py",
    "grpo": "scripts/training/grpo/offline.py",
}

try:  # Modal is only needed to run the deployment, not to import the builders.
    import modal
except ImportError:  # pragma: no cover - exercised by the absence of the package on CPU hosts
    modal = None  # type: ignore[assignment]


def halo_image_tag(gpu_type: str) -> str:
    """Return the pinned Halo image for a GPU type, refusing an unknown one."""
    try:
        return HALO_IMAGE_BY_GPU[gpu_type]
    except KeyError as error:
        raise ValueError(
            f"unsupported Modal GPU type {gpu_type!r}; choose one of {sorted(HALO_IMAGE_BY_GPU)}"
        ) from error


def image_environment(scratch: str = SCRATCH) -> dict[str, str]:
    """Environment variables every Modal job sets, pointing caches at the volume."""
    return {
        "PYTHONPATH": "/workspace",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": f"{scratch}/hf",
        "HF_DATASETS_CACHE": f"{scratch}/hf/datasets",
        "TMPDIR": f"{scratch}/tmp",
        "HALO_DATA_ROOT": scratch,
    }


def training_command(method: str, config_path: str, workers: int) -> list[str]:
    """Return the torchrun command for one training method and worker count."""
    if method not in TRAINING_SCRIPTS:
        raise ValueError(f"unknown training method {method!r}; choose one of {sorted(TRAINING_SCRIPTS)}")
    if workers < 1:
        raise ValueError("workers must be at least 1")
    script = TRAINING_SCRIPTS[method]
    if workers == 1:
        return ["python", script, config_path]
    return ["torchrun", f"--nproc_per_node={workers}", script, config_path]


def prepare_config(
    source_config: Path,
    *,
    dataset: str,
    output_dir: str,
    work_dir: str,
) -> Path:
    """Write a run-time YAML copy with the volume dataset and output paths.

    Halo refuses a container field on the CLI (`dataset` stays in the YAML), so the
    deployment writes the pointed-at config into the run directory instead of
    overriding it later.
    """
    if not source_config.is_file():
        raise FileNotFoundError(f"training config not found: {source_config}")
    payload = yaml.safe_load(source_config.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"{source_config} must hold a YAML mapping")
    payload["dataset"] = [dataset]
    payload["output_dir"] = output_dir
    target = Path(work_dir) / "config.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return target


def _run(command: list[str], *, cwd: str = "/workspace") -> None:
    """Run a training/export command in the remote image, failing loud on non-zero."""
    print("running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def _export_job(
    stage: str, *, data_root: str, out_dir: str, dataset_version: str, config_snapshot: str | None
) -> None:
    """Stage the dataset inside the volume: images/QA JSONL -> Halo + HF exports."""
    command = [
        "python",
        "-m",
        "scripts.export_halo",
        "--images",
        f"{data_root}/images.jsonl",
        "--qa",
        f"{data_root}/qa.jsonl",
        "--out-dir",
        out_dir,
        "--dataset-version",
        dataset_version,
        "--data-root",
        data_root,
        "--overwrite",
    ]
    if config_snapshot:
        command += ["--config-snapshot", config_snapshot]
    _run(command, cwd=PROJECT_REMOTE_PATH)
    print(f"export written to {out_dir}")


def _train_job(method: str, config_name: str, dataset: str, run_name: str, workers: int) -> None:
    """Prepare a run-time config and launch Halo training inside the Modal worker."""
    run_dir = f"{SCRATCH}/runs/{run_name}"
    config_path = prepare_config(
        PROJECT_DIR / config_name,
        dataset=dataset,
        output_dir=f"{run_dir}/checkpoints",
        work_dir=run_dir,
    )
    # The config was written locally into the image; rerun the same logic on the
    # volume so the remote path exists even when the local copy is not mounted.
    remote_config = Path(run_dir) / "config.yaml"
    if not remote_config.is_file():
        remote_config = config_path
    _run(training_command(method, str(remote_config), workers))
    print(f"checkpoints written to {run_dir}/checkpoints")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=["export", "sft", "grpo"])
    parser.add_argument("--gpu-type", default="B200", choices=sorted(HALO_IMAGE_BY_GPU))
    parser.add_argument("--gpus", type=int, default=8)
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--data-root", default=f"{SCRATCH}/data/thai_spatial")
    parser.add_argument("--out-dir", default=f"{SCRATCH}/exports/v1")
    parser.add_argument("--dataset-version", default="thai_spatial-v1")
    parser.add_argument("--config-snapshot", default=None)
    parser.add_argument("--config", default=None, help="project-relative training config path")
    parser.add_argument("--dataset", default=f"{SCRATCH}/exports/v1/halo/sft/train.jsonl")
    parser.add_argument("--run-name", default=None)
    return parser


if modal is not None:  # pragma: no cover - requires a Modal account
    _app = modal.App("thai-spatial-curriculum")
    _volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

    def _image(gpu_type: str) -> Any:
        return (
            modal.Image.from_registry(halo_image_tag(gpu_type))
            .entrypoint([])
            .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
            .add_local_dir(str(PROJECT_DIR), remote_path=PROJECT_REMOTE_PATH)
            .env(image_environment())
        )

    @_app.function(image=_image("B200"), gpu="B200:8", volumes={SCRATCH: _volume}, timeout=60 * 60 * 24)
    def run_8gpu(job: dict[str, Any]) -> None:
        _dispatch(job)

    @_app.function(image=_image("B200"), gpu="B200", volumes={SCRATCH: _volume}, timeout=60 * 60 * 8)
    def run_1gpu(job: dict[str, Any]) -> None:
        _dispatch(job)

    @_app.function(image=_image("H100"), gpu="H100:8", volumes={SCRATCH: _volume}, timeout=60 * 60 * 24)
    def run_8gpu_h100(job: dict[str, Any]) -> None:
        _dispatch(job)

    def _dispatch(job: dict[str, Any]) -> None:
        if job["stage"] == "export":
            _export_job(
                "export",
                data_root=job["data_root"],
                out_dir=job["out_dir"],
                dataset_version=job["dataset_version"],
                config_snapshot=job.get("config_snapshot"),
            )
        else:
            _train_job(job["stage"], job["config"], job["dataset"], job["run_name"], job["gpus"])
        _volume.commit()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    job = {
        "stage": args.stage,
        "data_root": args.data_root,
        "out_dir": args.out_dir,
        "dataset_version": args.dataset_version,
        "config_snapshot": args.config_snapshot,
        "config": args.config,
        "dataset": args.dataset,
        "run_name": args.run_name
        or (args.stage + "-" + (args.config or "export").split("/")[-1].removesuffix(".yaml")),
        "gpus": args.gpus,
    }
    if args.stage != "export" and not args.config:
        raise SystemExit("--config is required for a training stage")
    if modal is None:
        print("modal is not installed; run `uv tool install modal` and `modal setup` first")
        print(json.dumps(job, indent=2))
        return 2
    if args.stage == "export" or args.gpus == 1:
        run_1gpu.remote(job)
    elif args.gpu_type == "H100":
        run_8gpu_h100.remote(job)
    else:
        run_8gpu.remote(job)
    return 0


if __name__ == "__main__":  # pragma: no cover - the Modal CLI imports the module instead
    raise SystemExit(main())
