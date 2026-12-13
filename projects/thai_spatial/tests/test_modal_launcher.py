"""Modal launcher builder tests: commands, environment and run-time config patching.

`modal` itself is not installed on the CPU host; the module is importable without it
and these tests pin the pure builders the deployment relies on.
"""

from __future__ import annotations

import pytest

from scripts.modal_train import (
    PROJECT_REMOTE_PATH,
    halo_image_tag,
    image_environment,
    prepare_config,
    training_command,
)


def test_halo_image_mapping() -> None:
    assert halo_image_tag("B200").endswith("blackwell-1.3.0")
    assert halo_image_tag("H100").endswith("hopper-1.3.0")
    with pytest.raises(ValueError, match="unsupported Modal GPU type"):
        halo_image_tag("A100")


def test_image_environment_points_caches_at_the_volume() -> None:
    env = image_environment("${HALO_DATA_ROOT}")
    assert env["HALO_DATA_ROOT"] == "${HALO_DATA_ROOT}"
    assert env["HF_HOME"] == "${HALO_DATA_ROOT}/hf"
    assert env["HF_DATASETS_CACHE"] == "${HALO_DATA_ROOT}/hf/datasets"
    assert env["TMPDIR"] == "${HALO_DATA_ROOT}/tmp"
    assert env["PYTHONPATH"] == "/workspace"
    assert PROJECT_REMOTE_PATH == "/workspace/projects/thai_spatial"


def test_training_commands() -> None:
    assert training_command("sft", "run/config.yaml", 1) == ["python", "scripts/training/sft.py", "run/config.yaml"]
    grpo = training_command("grpo", "run/config.yaml", 8)
    assert grpo[0] == "torchrun" and grpo[1] == "--nproc_per_node=8"
    assert grpo[2] == "scripts/training/grpo/offline.py"
    with pytest.raises(ValueError, match="unknown training method"):
        training_command("dpo", "x.yaml", 1)
    with pytest.raises(ValueError, match="at least 1"):
        training_command("sft", "x.yaml", 0)


def test_prepare_config_rebinds_dataset_and_output_dir(tmp_path) -> None:
    source = tmp_path / "sft.yaml"
    source.write_text(
        "model_name_or_path: Qwen/Qwen3.5-4B\ndataset:\n- /old/path/train.jsonl\noutput_dir: /old/ckpt\n",
        encoding="utf-8",
    )
    target = prepare_config(
        source,
        dataset="${HALO_DATA_ROOT}/exports/v1/halo/sft/train.jsonl",
        output_dir="${HALO_DATA_ROOT}/runs/qwen/checkpoints",
        work_dir=tmp_path / "run",
    )
    text = target.read_text(encoding="utf-8")
    assert "${HALO_DATA_ROOT}/exports/v1/halo/sft/train.jsonl" in text
    assert "${HALO_DATA_ROOT}/runs/qwen/checkpoints" in text
    assert "/old/path/train.jsonl" not in text
    assert target.name == "config.yaml"


def test_prepare_config_refuses_missing_or_non_mapping(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        prepare_config(tmp_path / "absent.yaml", dataset="d", output_dir="o", work_dir=tmp_path)
    bad = tmp_path / "bad.yaml"
    bad.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML mapping"):
        prepare_config(bad, dataset="d", output_dir="o", work_dir=tmp_path)
