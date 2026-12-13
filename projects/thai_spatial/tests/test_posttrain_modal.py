"""The Modal launcher's pure builders: pinning, command shape, cost and run identity.

No test here needs the Modal SDK or a GPU. A wrong image pin, a stray weight-sync flag on the offline
serve command, or an experiment id that cannot be traced back to a commit fails the corresponding test.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from scripts import posttrain_modal as launcher


def test_every_gpu_pin_is_a_published_hopper_or_blackwell_release() -> None:
    for gpu_type, image in launcher.TRAINER_IMAGE_BY_GPU.items():
        assert launcher.HALO_RELEASE in image
        expected = "blackwell" if gpu_type in {"B200", "B300"} else "hopper"
        assert image.endswith(f":{expected}-{launcher.HALO_RELEASE}")
    assert launcher.VLLM_IMAGE.endswith(f":{launcher.VLLM_RELEASE}-{launcher.HALO_RELEASE}")


def test_unsupported_gpu_architectures_are_refused() -> None:
    for gpu_type in ("A100", "A10", "L40S", "RTX 4090", "H800"):
        with pytest.raises(ValueError, match="unsupported GPU type"):
            launcher.gpu_function_name("train", gpu_type)


def test_gpu_function_names_match_the_architecture() -> None:
    assert launcher.gpu_function_name("train", "H100") == "train_h100"
    assert launcher.gpu_function_name("train", "H200") == "train_h100"
    assert launcher.gpu_function_name("serve", "H200") == "serve_h100"
    with pytest.raises(ValueError, match="not registered"):
        launcher.gpu_function_name("train", "B200")
    with pytest.raises(ValueError, match="no GPU function"):
        launcher.gpu_function_name("prepare", "H100")


def test_resolve_function_name_routes_cpu_and_gpu_stages() -> None:
    assert launcher.resolve_function_name("prepare", "H100") == "prepare"
    assert launcher.resolve_function_name("merge", "H100") == "merge"
    assert launcher.resolve_function_name("train", "H200") == "train_h100"
    assert launcher.resolve_function_name("serve", "H100") == "serve_h100"


def test_training_command_uses_python_for_one_gpu_and_torchrun_above() -> None:
    single = launcher.build_training_command("sft", "/runs/x/config.yaml")
    assert single[:2] == ["python", f"{launcher.REMOTE_HALO}/scripts/training/sft.py"]
    assert single[2].endswith("config.yaml")
    multi = launcher.build_training_command("grpo", "/runs/x/config.yaml", gpus=4)
    assert multi[0] == "torchrun"
    assert multi[1] == "--nproc_per_node=4"
    with pytest.raises(ValueError, match="unknown training method"):
        launcher.build_training_command("dpo", "/runs/x/config.yaml")


def test_serve_command_carries_offline_flags_and_no_weight_sync() -> None:
    command = launcher.build_serve_command(
        "Qwen/Qwen3.5-4B", "thai-spatial", "${HALO_DATA_ROOT}/code/abc/_assets/qwen3.5-native.jinja", max_model_len=4096
    )
    joined = " ".join(command)
    assert command[:2] == ["vllm", "serve"]
    assert "Qwen/Qwen3.5-4B" in command
    assert "--served-model-name thai-spatial" in joined
    assert "--limit-mm-per-prompt" in command
    assert '{"image": 1, "video": 0}' in command
    assert "--chat-template" in command
    assert any(part.endswith("qwen3.5-native.jinja") for part in command)
    assert "--max-model-len 4096" in joined
    for forbidden in ("weight-transfer", "weight_sync", "enable-auto-tool-choice", "moe-backend"):
        assert forbidden not in joined
    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        launcher.build_serve_command("m", "n", "template.jinja", gpu_memory_utilization=1.5)
    with pytest.raises(ValueError, match="chat template"):
        launcher.build_serve_command("m", "n", "")


def test_serve_tasks_use_the_project_modules() -> None:
    assert launcher.build_serve_task("rollout", ["--qa", "q.jsonl"])[:3] == [
        "python3",
        "-m",
        "scripts.generate_rollouts",
    ]
    assert launcher.build_serve_task("eval", ["--model", "m"])[:3] == ["python3", "-m", "scripts.evaluate"]
    with pytest.raises(ValueError, match="unknown serve task"):
        launcher.build_serve_task("train", [])


def test_merge_command_is_the_streaming_halo_merge() -> None:
    command = launcher.build_merge_command("/adapter", "/merged")
    assert command[:2] == ["python", launcher.MERGE_SCRIPT]
    assert command[2:] == ["--adapter_dir", "/adapter", "--output_dir", "/merged", "--streaming"]


def test_cost_uses_the_pinned_per_second_price() -> None:
    prices = launcher.load_prices()
    assert prices["H100"] == pytest.approx(0.001192)
    assert launcher.estimate_cost("H100", 1, 3600) == pytest.approx(4.2912)
    assert launcher.estimate_cost("B200", 2, 1800) == pytest.approx(7.4916)
    assert launcher.estimate_cost("H100", 1, 0) == 0.0
    with pytest.raises(ValueError, match="no Modal price"):
        launcher.estimate_cost("A100", 1, 3600)


def test_pricing_config_is_complete_and_dated(tmp_path: Path) -> None:
    payload = yaml.safe_load(launcher.PRICE_FILE.read_text(encoding="utf-8"))
    assert payload["source_url"].startswith("https://modal.com/pricing")
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", payload["observed_at"])
    assert set(payload["usd_per_second"]) == set(launcher.TRAINER_IMAGE_BY_GPU)
    assert all(float(price) > 0 for price in payload["usd_per_second"].values())
    with pytest.raises(FileNotFoundError):
        launcher.load_prices(tmp_path / "missing.yaml")
    assert launcher.load_prices() == launcher.DEFAULT_PRICES
    malformed = tmp_path / "bad.yaml"
    malformed.write_text("usd_per_second: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty usd_per_second"):
        launcher.load_prices(malformed)


def test_experiment_id_is_date_stage_slug_and_commit_prefix() -> None:
    identifier = launcher.new_experiment_id("sft", "mixed", "2b73092a1234")
    assert re.fullmatch(r"\d{8}-sft-mixed-2b73092", identifier)
    with pytest.raises(ValueError, match="single token"):
        launcher.new_experiment_id("sft", "two words", "2b73092a")


def test_runtime_config_replaces_dataset_output_and_keeps_the_template(tmp_path: Path) -> None:
    template = tmp_path / "template.yaml"
    template.write_text(
        "model_name_or_path: Qwen/Qwen3.5-4B\ndataset:\n- /old/train.jsonl\noutput_dir: /old/checkpoints\n"
        "learning_rate: 0.0001\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "run"
    config = launcher.write_runtime_config(
        template,
        run_dir,
        datasets=["${HALO_DATA_ROOT}/data/a.jsonl", "${HALO_DATA_ROOT}/data/b.jsonl"],
        output_dir="${HALO_DATA_ROOT}/checkpoints/exp/sft",
        overrides={"learning_rate": 2.0e-5, "warmup_steps": 0.03},
    )
    payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert payload["dataset"] == ["${HALO_DATA_ROOT}/data/a.jsonl", "${HALO_DATA_ROOT}/data/b.jsonl"]
    assert payload["output_dir"] == "${HALO_DATA_ROOT}/checkpoints/exp/sft"
    assert payload["learning_rate"] == pytest.approx(2.0e-5)
    assert payload["warmup_steps"] == pytest.approx(0.03)
    assert payload["model_name_or_path"] == "Qwen/Qwen3.5-4B"
    with pytest.raises(FileNotFoundError):
        launcher.write_runtime_config(tmp_path / "nope.yaml", run_dir, datasets=[], output_dir="/x", overrides={})


def test_code_upload_path_follows_a_scoped_scratch_root(monkeypatch) -> None:
    import importlib

    from scripts import posttrain_modal as launcher

    monkeypatch.setenv("THAI_SPATIAL_MODAL_ROOT", "${HALO_DATA_ROOT}/r2")
    reloaded = importlib.reload(launcher)
    try:
        assert reloaded.CODE_ROOT == "${HALO_DATA_ROOT}/r2/code"
        assert reloaded.code_upload_path("2b73092a1234") == "/r2/code/2b73092a1234"
        assert reloaded.code_directory("2b73092a1234") == "${HALO_DATA_ROOT}/r2/code/2b73092a1234"
    finally:
        monkeypatch.delenv("THAI_SPATIAL_MODAL_ROOT", raising=False)
        importlib.reload(launcher)


def test_app_name_and_scratch_root_come_from_the_environment(monkeypatch) -> None:
    import importlib

    from scripts import posttrain_modal as launcher

    monkeypatch.setenv("THAI_SPATIAL_MODAL_APP", "thai-spatial-posttrain-r2")
    monkeypatch.setenv("THAI_SPATIAL_MODAL_ROOT", "${HALO_DATA_ROOT}/r2")
    reloaded = importlib.reload(launcher)
    try:
        assert reloaded.APP_NAME == "thai-spatial-posttrain-r2"
        assert reloaded.SCRATCH_ROOT == "${HALO_DATA_ROOT}/r2"
        assert reloaded.RUNS_DIR == "${HALO_DATA_ROOT}/r2/runs"
        assert reloaded.CHECKPOINTS_DIR == "${HALO_DATA_ROOT}/r2/checkpoints"
        assert reloaded.ROLLOUTS_DIR == "${HALO_DATA_ROOT}/r2/rollouts"
        assert reloaded.EVALUATION_DIR == "${HALO_DATA_ROOT}/r2/evaluation"
        assert reloaded.CODE_ROOT == "${HALO_DATA_ROOT}/r2/code"
        assert reloaded.SCRATCH_ENV["THAI_SPATIAL_MODAL_ROOT"] == "${HALO_DATA_ROOT}/r2"
        assert reloaded.SCRATCH_ENV["THAI_SPATIAL_MODAL_APP"] == "thai-spatial-posttrain-r2"
        # The weight cache stays shared so a phase never re-downloads the base model.
        assert reloaded.CACHE_DIR == "${HALO_DATA_ROOT}/cache/huggingface"
    finally:
        monkeypatch.delenv("THAI_SPATIAL_MODAL_APP", raising=False)
        monkeypatch.delenv("THAI_SPATIAL_MODAL_ROOT", raising=False)
        importlib.reload(launcher)


def test_describe_app_covers_the_registered_stages() -> None:
    described = launcher.describe_app()
    assert set(described) == {"prepare", "analyze", "merge", "probe", "train_h100", "serve_h100"}
    for gpu_type in launcher.REGISTERED_GPUS:
        suffix = "b200" if gpu_type in {"B200", "B300"} else "h100"
        assert f"train_{suffix}" in described
        assert f"serve_{suffix}" in described


def test_code_directory_is_pinned_to_a_full_commit() -> None:
    assert launcher.code_directory("2b73092a1234") == f"{launcher.CODE_ROOT}/2b73092a1234"
    assert launcher.code_upload_path("2b73092a1234") == "/code/2b73092a1234"
    with pytest.raises(ValueError, match="full git commit"):
        launcher.code_directory("abc")
    with pytest.raises(ValueError, match="full git commit"):
        launcher.code_upload_path("abc")
