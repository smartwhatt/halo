"""The combined Modal launcher's pure builders, staging filters and CLI: no network, no Modal SDK.

The launcher submits to the already-deployed ``thai-spatial-posttrain`` app; a wrong job schema, a
code directory outside ``${HALO_DATA_ROOT}/code``, a job that could overwrite a real-only ``posttrain-*`` path,
or a plan whose argv differs from the intended pipeline would cost a failed GPU run, so each is pinned
here. ``modal`` is absent on the CPU host and every test here must pass without it.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import combined_modal as launcher
from tests.test_configs import load_config_data, undeclared_keys

VERSION = "0123456789abcdef0123456789abcdef01234567"
CODE_DIR = launcher.code_directory(VERSION)
EXPERIMENT = launcher.experiment_id("train", "grpo-75-25", VERSION)
COMBINED_CONFIG = launcher.PROJECT_DIR / "configs" / "rl" / "offline_grpo-qwen3.5-4b-combined.yaml"
LORA_SFT_CONFIG = launcher.PROJECT_DIR / "configs" / "sft" / "qwen3.5-4b-vl-thai-spatial-lora.yaml"


# --- Constants and code pinning -------------------------------------------------------------------


def test_constants_name_the_deployed_app() -> None:
    assert launcher.APP_NAME == "thai-spatial-posttrain"
    assert launcher.VOLUME_NAME == "halo-runs"
    assert launcher.VOLUME_MOUNT == "${HALO_DATA_ROOT}"
    assert launcher.CODE_ROOT == "${HALO_DATA_ROOT}/code"
    assert launcher.PROJECT_DIR.name == "thai_spatial"
    assert launcher.PROJECT_DIR.parent.name == "projects"
    assert launcher.CHAT_TEMPLATE_ASSET == "_assets/qwen3.5-native.jinja"
    assert launcher.CHAT_TEMPLATE_SOURCE.is_file()
    assert launcher.SYNC_IGNORES == (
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


def test_git_version_reads_the_checkout_head() -> None:
    expected = subprocess.run(
        ["git", "-C", str(launcher.PROJECT_DIR), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert launcher.git_version() == expected


def test_git_version_refuses_a_non_git_directory(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="git"):
        launcher.git_version(tmp_path)


def test_code_directory_and_upload_path_pin_the_commit() -> None:
    assert launcher.code_directory(VERSION) == f"${HALO_DATA_ROOT}/code/{VERSION}"
    assert launcher.code_upload_path(VERSION) == f"/code/{VERSION}"
    for bad in ("", "abc", "XYZ0123", VERSION.upper(), "../code/" + VERSION):
        with pytest.raises(ValueError, match="git commit"):
            launcher.code_directory(bad)


def test_job_builders_accept_only_a_pinned_code_dir() -> None:
    bad_dirs = (
        "${HALO_DATA_ROOT}/data/thai-spatial",
        "${HALO_DATA_ROOT}/code",
        "${HALO_DATA_ROOT}/code/../data",
        "code/" + VERSION,
        "/tmp/code/" + VERSION,
    )
    for bad in bad_dirs:
        with pytest.raises(ValueError, match="code_dir"):
            launcher.prepare_job(bad, EXPERIMENT, ["python", "-c", "pass"])


# --- Run identity and function routing ------------------------------------------------------------


def test_experiment_id_is_combined_date_stage_slug_and_commit_prefix() -> None:
    identifier = launcher.experiment_id("train", "grpo-75-25", VERSION)
    assert identifier == EXPERIMENT
    assert re.fullmatch(r"combined-\d{8}-train-grpo-75-25-0123456", identifier)
    assert launcher.experiment_id("train", "grpo-75-25", VERSION) == identifier, "deterministic for one day"
    assert launcher.experiment_id("serve", "rollout-base", VERSION) != identifier


def test_experiment_id_refuses_a_multi_token_slug() -> None:
    for slug in ("", "two words", "a/b", ".", ".."):
        with pytest.raises(ValueError, match="slug"):
            launcher.experiment_id("train", slug, VERSION)
    with pytest.raises(ValueError, match="stage"):
        launcher.experiment_id("Two Words", "slug", VERSION)


@pytest.mark.parametrize(
    ("stage", "gpu", "function"),
    (
        ("prepare", "H100", "prepare"),
        ("prepare", "H200", "prepare"),
        ("analyze", "H100", "analyze"),
        ("probe", "H200", "probe"),
        ("merge", "H100", "merge"),
        ("train", "H100", "train_h100"),
        ("train", "H200", "train_h200"),
        ("serve", "H100", "serve_h100"),
        ("serve", "H200", "serve_h200"),
    ),
)
def test_resolve_function_name_table(stage: str, gpu: str, function: str) -> None:
    assert launcher.resolve_function_name(stage, gpu) == function


def test_resolve_function_name_refuses_unknown_stage_or_gpu() -> None:
    with pytest.raises(ValueError, match="unknown stage"):
        launcher.resolve_function_name("deploy", "H100")
    for gpu in ("B200", "A100", "h200-lol"):
        with pytest.raises(ValueError, match="GPU type"):
            launcher.resolve_function_name("train", gpu)


def test_describe_functions_lists_every_deployed_function() -> None:
    described = launcher.describe_functions()
    assert set(described) == {
        "prepare",
        "analyze",
        "probe",
        "merge",
        "train_h100",
        "train_h200",
        "serve_h100",
        "serve_h200",
    }
    assert set(launcher.CPU_FUNCTION_DESCRIPTIONS) <= set(described)
    for gpu in launcher.GPU_TYPES:
        assert {f"train_{gpu.lower()}", f"serve_{gpu.lower()}"} <= set(described)


def test_build_training_command_mirrors_the_deployed_trainer() -> None:
    single = launcher.build_training_command("sft", "checkpoints/x/config.yaml")
    assert single == ["python", "/workspace/scripts/training/sft.py", "checkpoints/x/config.yaml"]
    multi = launcher.build_training_command("grpo", "/runs/x/config.yaml", 8)
    assert multi == [
        "torchrun",
        "--nproc_per_node=8",
        "/workspace/scripts/training/grpo/offline.py",
        "/runs/x/config.yaml",
    ]
    with pytest.raises(ValueError, match="unknown training method"):
        launcher.build_training_command("dpo", "x.yaml")
    with pytest.raises(ValueError, match="gpus"):
        launcher.build_training_command("grpo", "x.yaml", 0)


# --- CPU job builders -----------------------------------------------------------------------------


def test_prepare_and_analyze_jobs_have_the_deployed_cpu_schema() -> None:
    prepare = launcher.prepare_job(CODE_DIR, EXPERIMENT, ["python", "-m", "scripts.prepare_combined_posttrain"])
    assert prepare == {
        "experiment_id": EXPERIMENT,
        "stage": "prepare",
        "code_dir": CODE_DIR,
        "argv": ["python", "-m", "scripts.prepare_combined_posttrain"],
    }
    analyze = launcher.analyze_job(CODE_DIR, EXPERIMENT, ["python", "-m", "scripts.score_combined_completions"])
    assert analyze["stage"] == "analyze"
    assert set(analyze) == {"experiment_id", "stage", "code_dir", "argv"}


def test_cpu_jobs_refuse_a_foreign_experiment_id() -> None:
    for bad in ("smoke-20261212-prepare-x-0123456", "prep-20261212-prepare-x-0123456", "combined-x"):
        with pytest.raises(ValueError, match="combined"):
            launcher.prepare_job(CODE_DIR, bad, ["python", "-c", "pass"])


def test_cpu_jobs_refuse_an_empty_or_malformed_argv() -> None:
    for argv in ([], "python -m x", ["python", ""], ["python", 7]):
        with pytest.raises(ValueError, match="argv"):
            launcher.analyze_job(CODE_DIR, EXPERIMENT, argv)


def test_train_job_has_the_deployed_train_schema() -> None:
    job = launcher.train_job(
        CODE_DIR,
        EXPERIMENT,
        "grpo",
        "H100",
        "configs/rl/offline_grpo-qwen3.5-4b-combined.yaml",
        ["${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/rl/offline_grpo/train.jsonl"],
        "combined-75-25-grpo",
        {"save_steps": 100},
    )
    assert job == {
        "experiment_id": EXPERIMENT,
        "stage": "train",
        "code_dir": CODE_DIR,
        "method": "grpo",
        "gpu_type": "H100",
        "gpus": 1,
        "config": "configs/rl/offline_grpo-qwen3.5-4b-combined.yaml",
        "datasets": ["${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/rl/offline_grpo/train.jsonl"],
        "output_name": "combined-75-25-grpo",
        "overrides": {"save_steps": 100},
    }


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("method", "dpo", "training method"),
        ("gpu_type", "B200", "GPU type"),
        ("config", "${HALO_DATA_ROOT}/code/x/config.yaml", "relative YAML path"),
        ("config", "configs/run.txt", "relative YAML path"),
        ("datasets", [], "datasets"),
        ("datasets", ["${HALO_DATA_ROOT}/data/thai-spatial/exports/x.json"], "datasets"),
        ("datasets", ["/data/x/train.jsonl"], "datasets"),
        ("output_name", "two/parts", "output_name"),
        ("gpus", 2, "one GPU"),
    ),
)
def test_train_job_refuses_malformed_fields(field: str, value: object, message: str) -> None:
    kwargs = {
        "code_dir": CODE_DIR,
        "experiment_id": EXPERIMENT,
        "method": "grpo",
        "gpu_type": "H100",
        "config": "configs/rl/offline_grpo-qwen3.5-4b-combined.yaml",
        "datasets": ["${HALO_DATA_ROOT}/data/thai-spatial/exports/rl/train.jsonl"],
        "output_name": "combined-75-25-grpo",
    }
    kwargs[field] = value
    with pytest.raises(ValueError, match=message):
        launcher.train_job(**kwargs)


def test_train_job_refuses_overrides_the_driver_owns() -> None:
    for reserved in ("dataset", "output_dir"):
        with pytest.raises(ValueError, match="refused"):
            launcher.train_job(
                CODE_DIR,
                EXPERIMENT,
                "grpo",
                "H100",
                "configs/rl/offline_grpo-qwen3.5-4b-combined.yaml",
                ["${HALO_DATA_ROOT}/data/thai-spatial/exports/rl/train.jsonl"],
                "combined-75-25-grpo",
                {reserved: "x"},
            )
    with pytest.raises(ValueError, match="mapping"):
        launcher.train_job(
            CODE_DIR,
            EXPERIMENT,
            "grpo",
            "H100",
            "configs/rl/offline_grpo-qwen3.5-4b-combined.yaml",
            ["${HALO_DATA_ROOT}/data/thai-spatial/exports/rl/train.jsonl"],
            "combined-75-25-grpo",
            ["not", "a", "mapping"],
        )


# --- Serve job builders ---------------------------------------------------------------------------


ROLLOUT_ARGV = [
    "--qa",
    "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/rl/pool_combined_2000.jsonl",
    "--images",
    "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/records/images.jsonl",
    "--output",
    "${HALO_DATA_ROOT}/rollouts/combined-20261212-serve-rollout-base-0123456/completions.jsonl",
    "--num-samples",
    "8",
    "--temperature",
    "1",
    "--top-p",
    "1",
    "--max-tokens",
    "512",
    "--seed",
    "42",
    "--concurrency",
    "8",
    "--data-root",
    "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1",
    "--request-timeout",
    "600",
    "--max-retries",
    "5",
    "--system-prompt-file",
    "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/prompts/system_th.txt",
]

ROLLOUT_EXPERIMENT = launcher.experiment_id("serve", "rollout-base", VERSION)


def rollout(**overrides: object) -> dict:
    kwargs = {
        "code_dir": CODE_DIR,
        "experiment_id": ROLLOUT_EXPERIMENT,
        "model": "Qwen/Qwen3.5-4B",
        "served_model_name": "combined-qwen3.5-4b-base",
        "gpu_type": "H100",
        "qa_path": "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/rl/pool_combined_2000.jsonl",
        "images_path": "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/records/images.jsonl",
        "output_dir": f"${HALO_DATA_ROOT}/rollouts/{ROLLOUT_EXPERIMENT}",
        "num_samples": 8,
        "max_tokens": 512,
        "data_root": "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1",
    }
    kwargs.update(overrides)
    return launcher.rollout_job(**kwargs)


def test_rollout_job_has_the_deployed_serve_schema() -> None:
    job = rollout()
    assert set(job) == {
        "experiment_id",
        "stage",
        "code_dir",
        "model",
        "served_model_name",
        "gpu_type",
        "gpus",
        "max_model_len",
        "startup_timeout_seconds",
        "tasks",
    }
    assert job["stage"] == "serve"
    assert job["gpus"] == 1
    assert job["served_model_name"] == "combined-qwen3.5-4b-base"
    assert job["tasks"] == [{"kind": "rollout", "argv": ROLLOUT_ARGV}]


def test_rollout_argv_uses_only_declared_generate_rollouts_flags() -> None:
    flags = [item for item in ROLLOUT_ARGV if item.startswith("--")]
    assert set(flags) == {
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
    }
    # The deployed serve function appends --base-url and --model itself.
    assert "--base-url" not in ROLLOUT_ARGV
    assert "--model" not in ROLLOUT_ARGV


def test_rollout_job_resume_and_extra_args_append_at_the_end() -> None:
    job = launcher.rollout_job(
        CODE_DIR,
        ROLLOUT_EXPERIMENT,
        "Qwen/Qwen3.5-4B",
        "combined-qwen3.5-4b-base",
        "H200",
        "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/rl/pool_combined_2000.jsonl",
        "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/records/images.jsonl",
        f"${HALO_DATA_ROOT}/rollouts/{ROLLOUT_EXPERIMENT}",
        8,
        512,
        "${HALO_DATA_ROOT}/data/thai-spatial",
        ["--limit", "16"],
        resume=True,
    )
    argv = job["tasks"][0]["argv"]
    assert argv[-3:] == ["--resume", "--limit", "16"]
    with pytest.raises(ValueError, match="managed flag"):
        launcher.rollout_job(
            CODE_DIR,
            ROLLOUT_EXPERIMENT,
            "Qwen/Qwen3.5-4B",
            "combined-qwen3.5-4b-base",
            "H100",
            "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/rl/pool_combined_2000.jsonl",
            "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/records/images.jsonl",
            f"${HALO_DATA_ROOT}/rollouts/{ROLLOUT_EXPERIMENT}",
            8,
            512,
            "${HALO_DATA_ROOT}/data/thai-spatial",
            ["--seed", "1"],
        )


def test_rollout_always_passes_the_prepared_combined_system_prompt() -> None:
    argv = ROLLOUT_ARGV
    position = argv.index("--system-prompt-file")
    assert argv[position + 1] == f"{launcher.COMBINED_EXPORT_DIR}/prompts/system_th.txt"
    assert argv[position + 1].startswith("${HALO_DATA_ROOT}/"), "the prepared prompt lives on the shared volume"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("model", "not a hub id", "model"),
        ("model", "/tmp/model", "inside ${HALO_DATA_ROOT}"),
        ("qa_path", "qa.jsonl", "qa_path"),
        ("images_path", "${HALO_DATA_ROOT}/x/images.json", "images_path"),
        ("output_dir", "/tmp/rollouts/x", "output_dir"),
        ("num_samples", 0, "num_samples"),
        ("max_tokens", -1, "max_tokens"),
        ("temperature", 0.0, "temperature"),
        ("top_p", 1.5, "top_p"),
        ("gpu_type", "B200", "GPU type"),
        ("data_root", "/data/thai-spatial", "data_root"),
    ),
)
def test_rollout_job_refuses_malformed_fields(field: str, value: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        rollout(**{field: value})


EVAL_ARGV_PREFIX = [
    "--model",
    "Qwen/Qwen3.5-4B",
    "--served-model-name",
    "combined-qwen3.5-4b-base",
    "--qa",
    "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/eval/combined_val/qa.jsonl",
    "--images",
    "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/eval/combined_val/images.jsonl",
    "--split",
    "val",
    "--seed",
    "0",
    "--output-dir",
    "${HALO_DATA_ROOT}/evaluation/combined-20261212-serve-eval-base-0123456",
    "--data-root",
    "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1",
    "--dataset-version",
    "combined-v1",
    "--prompt-version",
    "combined_system_th/2",
    "--config",
    "configs/eval/combined.yaml",
    "--concurrency",
    "4",
]


def test_eval_job_has_the_deployed_serve_schema_and_declared_flags() -> None:
    experiment = launcher.experiment_id("serve", "eval-base", VERSION)
    job = launcher.eval_job(
        CODE_DIR,
        experiment,
        "Qwen/Qwen3.5-4B",
        "combined-qwen3.5-4b-base",
        "H100",
        "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/eval/combined_val/qa.jsonl",
        "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/eval/combined_val/images.jsonl",
        f"${HALO_DATA_ROOT}/evaluation/{experiment}",
        data_root="${HALO_DATA_ROOT}/data/thai-spatial/combined-v1",
        split="val",
        dataset_version="combined-v1",
        prompt_version="combined_system_th/2",
        config_path="configs/eval/combined.yaml",
        concurrency=4,
    )
    assert experiment.endswith(f"-serve-eval-base-{VERSION[:7]}")
    assert job["tasks"] == [{"kind": "eval", "argv": EVAL_ARGV_PREFIX}]
    assert "--base-url" not in EVAL_ARGV_PREFIX, "the deployed serve function appends it"


def test_eval_job_refuses_a_malformed_eval_set() -> None:
    with pytest.raises(ValueError, match="qa_path"):
        launcher.eval_job(
            CODE_DIR,
            launcher.experiment_id("serve", "eval-base", VERSION),
            "Qwen/Qwen3.5-4B",
            "combined-qwen3.5-4b-base",
            "H100",
            "${HALO_DATA_ROOT}/eval/qa.txt",
            "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/eval/combined_val/images.jsonl",
            "${HALO_DATA_ROOT}/evaluation/x",
            data_root="${HALO_DATA_ROOT}/data/thai-spatial",
        )


# --- Code staging and upload ----------------------------------------------------------------------


def build_project_tree(root: Path) -> Path:
    """A miniature project with one of each entry the sync must keep or filter."""
    (root / "thai_spatial" / "data").mkdir(parents=True)
    (root / "thai_spatial" / "data" / "keep.py").write_text("KEEP = True\n", encoding="utf-8")
    (root / "thai_spatial" / "__init__.py").write_text("", encoding="utf-8")
    (root / "scripts").mkdir()
    (root / "scripts" / "run.py").write_text("print('run')\n", encoding="utf-8")
    (root / "scripts" / "__pycache__").mkdir()
    (root / "scripts" / "__pycache__" / "run.cpython-312.pyc").write_text("cached", encoding="utf-8")
    (root / "data_store").mkdir()
    (root / "data_store" / "images.jsonl").write_text("{}\n", encoding="utf-8")
    (root / "data").mkdir()
    (root / "data" / "qa.jsonl").write_text("{}\n", encoding="utf-8")
    (root / "thai_spatial.egg-info").mkdir()
    (root / "thai_spatial.egg-info" / "PKG-INFO").write_text("name: thai-spatial\n", encoding="utf-8")
    (root / ".venv").mkdir()
    (root / ".venv" / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (root / ".pytest_cache").mkdir()
    (root / "pyproject.toml").write_text("[project]\nname = 'thai-spatial'\n", encoding="utf-8")
    return root


def test_stage_code_filters_scratch_and_adds_the_chat_template(tmp_path: Path) -> None:
    source = build_project_tree(tmp_path / "project")
    template = tmp_path / "qwen3.5-native.jinja"
    template.write_text("{{ chat template }}", encoding="utf-8")
    staged = launcher.stage_code(source, tmp_path / "staged", chat_template=template)
    assert staged == tmp_path / "staged"
    assert (staged / "thai_spatial" / "data" / "keep.py").is_file(), "the package's data module must ship"
    assert (staged / "pyproject.toml").is_file()
    for absent in ("data_store", "data", "thai_spatial.egg-info", ".venv", ".pytest_cache"):
        assert not (staged / absent).exists()
    assert not (staged / "scripts" / "__pycache__").exists()
    assert (staged / launcher.CHAT_TEMPLATE_ASSET).read_text(encoding="utf-8") == "{{ chat template }}"


def test_stage_code_refuses_a_missing_source_or_template(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="project directory"):
        launcher.stage_code(tmp_path / "absent", tmp_path / "staged")
    source = build_project_tree(tmp_path / "project")
    with pytest.raises(FileNotFoundError, match="chat template"):
        launcher.stage_code(source, tmp_path / "staged", chat_template=tmp_path / "absent.jinja")


def test_sync_code_uploads_the_staged_tree(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source = build_project_tree(tmp_path / "project")
    template = tmp_path / "qwen3.5-native.jinja"
    template.write_text("{{ chat template }}", encoding="utf-8")
    monkeypatch.setattr(launcher, "git_version", lambda directory=launcher.PROJECT_DIR: VERSION)
    monkeypatch.setattr(launcher, "CHAT_TEMPLATE_SOURCE", template)
    recorded: dict[str, object] = {}

    def fake_run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        recorded["command"] = command
        recorded["env"] = kwargs.get("env")
        staged = Path(command[6])
        recorded["staged"] = staged
        assert (staged / launcher.CHAT_TEMPLATE_ASSET).is_file()
        assert not (staged / ".venv").exists()
        return subprocess.CompletedProcess(command, 0, stdout="uploaded", stderr="")

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)
    assert launcher.sync_code(source, modal_config="/tmp/modal.toml") == {
        "code_dir": f"${HALO_DATA_ROOT}/code/{VERSION}",
        "code_version": VERSION,
    }
    command = recorded["command"]
    assert command[:6] == [sys.executable, "-m", "modal", "volume", "put", launcher.VOLUME_NAME]
    assert Path(command[6]).name == "thai_spatial"
    assert command[7] == launcher.code_upload_path(VERSION) == f"/code/{VERSION}"
    assert command[8] == "--force"
    assert recorded["env"]["MODAL_CONFIG_PATH"] == "/tmp/modal.toml"
    assert not Path(command[5]).exists(), "the staging directory is temporary"


def test_sync_code_fails_loud_on_a_failed_upload(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    source = build_project_tree(tmp_path / "project")
    monkeypatch.setattr(launcher, "git_version", lambda directory=launcher.PROJECT_DIR: VERSION)
    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 1, stdout="", stderr="permission denied"),
    )
    with pytest.raises(RuntimeError, match="code sync failed"):
        launcher.sync_code(source)


# --- CLI: plan, functions, submit -----------------------------------------------------------------


def test_cli_plan_prints_parseable_job_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert launcher.main(["plan", "--code-version", VERSION]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["app"] == launcher.APP_NAME
    assert plan["code_dir"] == CODE_DIR
    assert plan["gpu_type"] == "H100"
    functions = [entry["function"] for entry in plan["jobs"]]
    assert functions == [
        "prepare",
        "serve_h100",
        "analyze",
        "analyze",
        "serve_h100",
        "analyze",
        "analyze",
        "train_h100",
    ]
    for entry in plan["jobs"]:
        experiment = entry["job"]["experiment_id"]
        assert experiment.startswith("combined-"), "the combined pipeline never reuses a real-only path"
        assert entry["function"] == launcher.resolve_function_name(
            entry["job"]["stage"], entry["job"].get("gpu_type", "H100")
        )
        assert entry["job"]["code_dir"] == CODE_DIR


def test_cli_plan_prepare_argv_is_the_combined_preparation_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert launcher.main(["plan", "--code-version", VERSION]) == 0
    plan = json.loads(capsys.readouterr().out)
    prepare = next(entry["job"] for entry in plan["jobs"] if entry["job"]["stage"] == "prepare")
    assert prepare["argv"] == [
        "python",
        "-m",
        "scripts.prepare_combined_posttrain",
        "--data-root",
        "${HALO_DATA_ROOT}/data/thai-spatial",
        "--export-dir",
        "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1",
        "--config",
        "configs/posttrain/unified_dataset.yaml",
        "--download",
    ]


def test_cli_plan_train_job_is_the_combined_grpo_run(capsys: pytest.CaptureFixture[str]) -> None:
    assert launcher.main(["plan", "--code-version", VERSION]) == 0
    plan = json.loads(capsys.readouterr().out)
    train = next(entry["job"] for entry in plan["jobs"] if entry["job"]["stage"] == "train")
    assert train["method"] == "grpo"
    assert train["gpus"] == 1
    assert train["gpu_type"] == "H100"
    assert train["config"] == "configs/rl/offline_grpo-qwen3.5-4b-combined.yaml"
    assert train["datasets"] == ["${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/rl/offline_grpo/train.jsonl"]
    assert train["output_name"] == "combined-75-25-grpo"
    assert train["overrides"] == {}


def test_cli_plan_rollout_job_uses_the_combined_pool(capsys: pytest.CaptureFixture[str]) -> None:
    assert launcher.main(["plan", "--code-version", VERSION]) == 0
    plan = json.loads(capsys.readouterr().out)
    rollout = next(
        entry["job"]
        for entry in plan["jobs"]
        if entry["job"]["stage"] == "serve" and entry["job"]["tasks"][0]["kind"] == "rollout"
    )
    assert rollout["model"] == "Qwen/Qwen3.5-4B"
    assert rollout["served_model_name"] == "combined-qwen3.5-4b-base"
    argv = rollout["tasks"][0]["argv"]
    assert argv[argv.index("--qa") + 1] == "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/rl/pool_combined_2000.jsonl"
    assert argv[argv.index("--images") + 1] == "${HALO_DATA_ROOT}/data/thai-spatial/combined-v1/records/images.jsonl"
    assert rollout["experiment_id"].endswith(f"-serve-rollout-base-{VERSION[:7]}")


def test_cli_plan_analyze_jobs_use_the_combined_scripts(capsys: pytest.CaptureFixture[str]) -> None:
    assert launcher.main(["plan", "--code-version", VERSION]) == 0
    plan = json.loads(capsys.readouterr().out)
    modules = {entry["job"]["argv"][2] for entry in plan["jobs"] if entry["job"]["stage"] == "analyze"}
    assert modules == {
        "scripts.score_combined_completions",
        "scripts.evaluate_combined",
        "scripts.build_combined_grpo_rows",
        "scripts.convert_combined_predictions",
    }


def test_cli_functions_lists_the_deployed_functions(capsys: pytest.CaptureFixture[str]) -> None:
    assert launcher.main(["functions"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert set(listed) == set(launcher.describe_functions())
    assert "train_h100" in listed and "serve_h200" in listed


def test_submit_raises_the_modal_install_remedy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "modal", None)
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps({"code_dir": CODE_DIR, "argv": ["python", "-c", "pass"]}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="uv tool install modal"):
        launcher.main(["submit", "--stage", "prepare", "--no-sync", "--job", str(job_path)])


def test_submit_requires_a_code_dir_without_sync(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "modal", None)
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps({"argv": ["python", "-c", "pass"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="code_dir"):
        launcher.main(["submit", "--stage", "prepare", "--no-sync", "--job", str(job_path)])


# --- The combined offline-GRPO recipe -------------------------------------------------------------


def test_combined_recipe_is_in_the_offline_grpo_family() -> None:
    assert COMBINED_CONFIG.is_file()
    assert COMBINED_CONFIG in sorted((launcher.PROJECT_DIR / "configs" / "rl").glob("offline_grpo*.yaml"))


def test_combined_recipe_keys_are_all_halo_declared() -> None:
    data = load_config_data(COMBINED_CONFIG)
    assert undeclared_keys(data, "offline_grpo") == [], (
        "every key must be declared by OfflineGRPOScriptArguments/OfflineGRPOConfig/ModelArguments/"
        "ParallelismArguments or a documented TrainingArguments/ModelConfig field"
    )


def test_combined_recipe_declares_the_combined_hyperparameters() -> None:
    data = load_config_data(COMBINED_CONFIG)
    assert data["model_name_or_path"] == "Qwen/Qwen3.5-4B"
    assert data["attn_implementation"] == "flash_attention_2"
    assert data["bf16"] is True
    assert data["max_pixels"] == 1003520
    assert data["images_field"] == "images"
    assert data["max_prompt_length"] == 8192
    assert data["max_completion_length"] == 512
    assert data["per_device_train_batch_size"] == 1
    assert data["per_device_eval_batch_size"] == 1
    assert data["gradient_accumulation_steps"] == 8
    assert data["num_train_epochs"] == 1.0
    assert data["learning_rate"] == 1.0e-06
    assert data["lr_scheduler_type"] == "cosine"
    assert data["warmup_steps"] == 60
    assert data["save_steps"] == 100
    assert data["eval_strategy"] == "no"
    assert data["save_only_model"] is True
    assert data["save_total_limit"] == 2
    assert data["report_to"] == "none"
    assert data["loss_type"] == "grpo"
    assert data["advantage_method"] == "quantile_norm"
    assert data["policy_gradient_formulation"] == "prob_weighted"
    assert data["use_chunked_grpo_logprobs"] is True
    assert data["min_log_prob"] == -3.0
    assert data["generate_eval_examples"] is False
    assert data["gradient_checkpointing"] is True
    assert data["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert data["remove_unused_columns"] is False
    assert data["dataloader_drop_last"] is True
    assert data["use_peft"] is True


def test_combined_recipe_keeps_the_project_lora_configuration() -> None:
    combined = load_config_data(COMBINED_CONFIG)
    lora_sft = load_config_data(LORA_SFT_CONFIG)
    # The adapter shape follows the validated real-image RL adapter (r32/alpha64, no dropout);
    # the target-module regex stays the project's text-tower LoRA configuration.
    assert combined["lora_r"] == 32
    assert combined["lora_alpha"] == 64
    assert combined["lora_dropout"] == 0.0
    assert combined["lora_target_modules"] == lora_sft["lora_target_modules"]
    assert "language_model" in combined["lora_target_modules"]
    assert "visual" not in combined["lora_target_modules"]


def test_combined_recipe_records_the_warmup_arithmetic() -> None:
    text = COMBINED_CONFIG.read_text(encoding="utf-8")
    assert "first candidate" in text or "initial candidates" in text
    assert "2,000 group rows" in text
    assert "16,000" in text
    assert "60" in text
    assert "Recipe basis:" in text


def test_combined_recipe_header_states_the_combined_contract() -> None:
    text = COMBINED_CONFIG.read_text(encoding="utf-8")
    first_lines = "\n".join(text.splitlines()[:20])
    assert first_lines.lstrip().startswith("#")
    for phrase in ("75/25", "combined preparation script", "prompt", "completions", "rewards", "images"):
        assert phrase in first_lines, f"the recipe header must state {phrase!r}"
