"""Staging rules for the combined checkpoint publication (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.publish_combined_checkpoint import (
    REQUIRED_MERGED_FILES,
    main,
    sha256_file,
    stage_repository,
)


def write_merged(directory: Path, *, include_config: bool = True) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_MERGED_FILES:
        if name == "config.json" and not include_config:
            continue
        (directory / name).write_text(f"{name}\n", encoding="utf-8")
    (directory / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    (directory / "README.md").write_text("base card", encoding="utf-8")
    (directory / "LICENSE").write_text("license", encoding="utf-8")


def write_adapter(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "adapter_model.safetensors").write_bytes(b"adapter")
    (directory / "adapter_config.json").write_text('{"r": 32}\n', encoding="utf-8")
    (directory / "scheduler.pt").write_bytes(b"not published")


def publish_job(tmp_path: Path, merged: Path, adapter: Path) -> Path:
    training_manifest = tmp_path / "final-manifest.json"
    training_manifest.write_text('{"selected_step": 1100}\n', encoding="utf-8")
    job = {
        "kind": "publish",
        "merged_dir": str(merged),
        "adapter_dir": str(adapter),
        "staging_dir": str(tmp_path / "staging"),
        "record_path": str(tmp_path / "publication.json"),
        "base_repo": "Qwen/Qwen3.5-4B",
        "base_revision": "851bf6e8",
        "dataset_repo": "SmartWhatt/thai-spatial-unified",
        "dataset_revision": "6c696f3c",
        "training_manifest": str(training_manifest),
    }
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job), encoding="utf-8")
    return path


def test_stage_copies_the_servable_checkpoint_and_records_ancestry(tmp_path: Path) -> None:
    merged = tmp_path / "merged"
    adapter = tmp_path / "adapter"
    write_merged(merged)
    write_adapter(adapter)
    staged = stage_repository(json.loads(publish_job(tmp_path, merged, adapter).read_text(encoding="utf-8")))
    staging = Path(staged["staging"])
    assert (staging / "model-00001-of-00001.safetensors").read_bytes() == b"weights"
    assert (staging / "LICENSE").read_bytes() == b"license"
    assert not (staging / "scheduler.pt").exists()
    assert (staging / "adapter" / "adapter_config.json").read_text(encoding="utf-8") == '{"r": 32}\n'
    ancestry = json.loads((staging / "ancestry.json").read_text(encoding="utf-8"))
    assert ancestry["base_revision"] == "851bf6e8"
    assert ancestry["adapter"]["adapter_model_sha256"] == sha256_file(adapter / "adapter_model.safetensors")
    card = (staging / "README.md").read_text(encoding="utf-8")
    assert "SmartWhatt/thai-spatial-unified" in card and "0.591" in card and "private: true" in card
    paths = {entry["path"] for entry in staged["files"]}
    assert "advisor" not in paths and "training_manifest.json" in paths
    assert "model-00001-of-00001.safetensors" in staged["weights"]


def test_missing_merged_requirement_is_refused(tmp_path: Path) -> None:
    merged = tmp_path / "merged"
    adapter = tmp_path / "adapter"
    write_merged(merged, include_config=False)
    write_adapter(adapter)
    job = json.loads(publish_job(tmp_path, merged, adapter).read_text(encoding="utf-8"))
    with pytest.raises(RuntimeError, match=r"config\.json"):
        stage_repository(job)


def test_non_empty_staging_is_refused(tmp_path: Path) -> None:
    merged = tmp_path / "merged"
    adapter = tmp_path / "adapter"
    write_merged(merged)
    write_adapter(adapter)
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "stale").write_text("keep", encoding="utf-8")
    job = json.loads(publish_job(tmp_path, merged, adapter).read_text(encoding="utf-8"))
    with pytest.raises(RuntimeError, match="not empty"):
        stage_repository(job)


def test_main_refuses_a_non_publish_job(tmp_path: Path) -> None:
    job = tmp_path / "job.json"
    job.write_text('{"kind": "train"}', encoding="utf-8")
    assert main(["--job", str(job)]) == 2
