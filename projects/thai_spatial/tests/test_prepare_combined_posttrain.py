"""End-to-end tests for the combined preparation CLI and the offline-GRPO row builder.

The full-size synthetic package (2,000 train questions, 800 val and 800 test) is prepared once
through the real repo configs, then the CLI tree, counts, sealed flags and the GRPO export are
asserted against it. Determinism and the refusal paths run on a small package with debug flags.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from scripts.build_combined_grpo_rows import (
    GrpoRowsError,
    build_grpo_rows,
)
from scripts.build_combined_grpo_rows import build_parser as build_grpo_parser
from scripts.build_combined_grpo_rows import main as grpo_main
from scripts.prepare_combined_posttrain import build_parser, main, prepare
from tests.test_combined_sets import (
    PUBLISHED_REVISION,
    build_synthetic_package,
    load_combined_config,
    place_package,
    recover_synthetic_package,
)
from thai_spatial.data.export.halo_offline_grpo import validate_offline_grpo_row
from thai_spatial.data.ingest.combined_sets import (
    DEFAULT_COMBINED_CONFIG,
    sha256_file,
    sha256_text,
)
from thai_spatial.data.ingest.unified_package import DEFAULT_CONFIG_PATH
from thai_spatial.evaluation.combined import load_eval_manifest
from thai_spatial.schemas import ImageRecord, QARecord, read_jsonl, write_jsonl

#: The exact non-image file tree the preparation must produce under the export root.
EXPECTED_FILES = {
    "prompts/system_th.txt",
    "records/images.jsonl",
    "records/qa.jsonl",
    "records/recovery.manifest.json",
    "rl/pool_combined_2000.jsonl",
    "rl/pool_combined_2000.manifest.json",
    "eval/combined_val/qa.jsonl",
    "eval/combined_val/images.jsonl",
    "eval/combined_val/manifest.json",
    "eval/combined_test/qa.jsonl",
    "eval/combined_test/images.jsonl",
    "eval/combined_test/manifest.json",
    "preparation.manifest.json",
}

#: The full-size synthetic package: 75/25 train rows plus 400 questions per source in each split.
FULL_COUNTS: dict[str, int] = {
    "real_train": 500,
    "real_val": 400,
    "real_test": 400,
    "rendered_train": 1500,
    "rendered_val": 400,
    "rendered_test": 400,
}


def prepare_arguments(
    data_root: Path,
    export: Path,
    *,
    pool_rows: int | None = None,
    eval_per_source: int | None = None,
    download: bool = False,
    config: Path = DEFAULT_CONFIG_PATH,
    combined_config: Path = DEFAULT_COMBINED_CONFIG,
) -> Any:
    """Parse the preparation flags the launcher passes, plus the debug overrides."""
    argv = [
        "--data-root",
        str(data_root),
        "--export-dir",
        str(export),
        "--config",
        str(config),
        "--combined-config",
        str(combined_config),
    ]
    if pool_rows is not None:
        argv.extend(["--pool-rows", str(pool_rows)])
    if eval_per_source is not None:
        argv.extend(["--eval-per-source", str(eval_per_source)])
    if download:
        argv.append("--download")
    return build_parser().parse_args(argv)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Prepare the full-size synthetic package once through the real CLI path."""
    root = tmp_path_factory.mktemp("combined-full")
    package = build_synthetic_package(root / "package", **FULL_COUNTS)
    data_root = root / "data"
    package_dir = place_package(data_root / "raw" / "unified-v1", package)
    export = data_root / "combined-v1"
    summary = prepare(prepare_arguments(data_root, export))
    images = list(read_jsonl(export / "records" / "images.jsonl", ImageRecord))
    return {
        "root": root,
        "package": package,
        "package_dir": package_dir,
        "data_root": data_root,
        "export": export,
        "summary": summary,
        "images": images,
        "image_index": {image.image_id: image for image in images},
    }


def tree_hashes(export: Path) -> dict[str, str]:
    """The export-relative path and SHA-256 of every output file."""
    return {
        path.relative_to(export).as_posix(): sha256_file(path)
        for path in sorted(export.rglob("*"))
        if path.is_file()
    }


def write_jsonl_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def make_rollouts(
    qa: list[QARecord], *, samples: int = 8
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """One completion and one finite reward for every completion of every pool question."""
    rewards = [1.0, 0.5, 0.0, 1.0, 0.5, 0.0, 1.0, 0.5][:samples]
    completions = [
        {
            "qa_id": record.qa_id,
            "sample_index": index,
            "completion": f"คำอธิบาย: วัตถุอยู่ทางซ้าย\n\n<answer>{record.answer_th}</answer>",
        }
        for record in qa
        for index in range(samples)
    ]
    # Extra diagnostic keys are tolerated: the exporter reads qa_id/sample_index/reward only.
    scored = [
        {
            "qa_id": row["qa_id"],
            "sample_index": row["sample_index"],
            "reward": rewards[row["sample_index"]],
            "correct": rewards[row["sample_index"]] > 0.0,
            "source": "combined",
        }
        for row in completions
    ]
    return completions, scored


def write_rollout_inputs(
    directory: Path, qa: list[QARecord], *, samples: int = 8
) -> tuple[Path, Path, Path]:
    """Write the QA subset, completions and rewards a GRPO export joins."""
    directory.mkdir(parents=True, exist_ok=True)
    qa_path = directory / "qa.jsonl"
    write_jsonl(qa_path, qa)
    completions, rewards = make_rollouts(qa, samples=samples)
    completions_path = directory / "completions.jsonl"
    rewards_path = directory / "rewards.jsonl"
    write_jsonl_rows(completions_path, completions)
    write_jsonl_rows(rewards_path, rewards)
    return qa_path, completions_path, rewards_path


def grpo_arguments(
    prepared: dict[str, Any],
    *,
    qa_path: Path,
    completions_path: Path,
    rewards_path: Path,
    images_path: Path,
    output: Path,
    group_size: int = 8,
    val_output: Path | None = None,
    test_output: Path | None = None,
    val_ratio: float = 0.0,
    test_ratio: float = 0.0,
    system_prompt_file: Path | None = None,
) -> list[str]:
    """The GRPO export argv for a prepared export."""
    argv = [
        "--qa",
        str(qa_path),
        "--images",
        str(images_path),
        "--completions",
        str(completions_path),
        "--rewards",
        str(rewards_path),
        "--data-root",
        str(prepared["export"]),
        "--output",
        str(output),
        "--seed",
        "42",
        "--group-size",
        str(group_size),
        "--combined-config",
        str(DEFAULT_COMBINED_CONFIG),
    ]
    if val_output is not None:
        argv.extend(["--val-output", str(val_output)])
    if test_output is not None:
        argv.extend(["--test-output", str(test_output)])
    if val_ratio:
        argv.extend(["--val-ratio", str(val_ratio)])
    if test_ratio:
        argv.extend(["--test-ratio", str(test_ratio)])
    if system_prompt_file is not None:
        argv.extend(["--system-prompt-file", str(system_prompt_file)])
    return argv


# --- The full-size preparation ---------------------------------------------------------------------


def test_summary_shape_and_counts(prepared: dict[str, Any]) -> None:
    summary = prepared["summary"]
    assert set(summary) == {
        "dataset",
        "config",
        "data_root",
        "export_dir",
        "raw_cache",
        "package_dir",
        "download",
        "system_prompt",
        "ingest",
        "counts",
        "ids_sha256",
        "paths",
        "manifests",
    }
    assert summary["dataset"]["revision"] == PUBLISHED_REVISION
    assert summary["dataset"]["revision_source"] == "config"
    assert summary["download"] is False
    assert summary["ingest"]["images"] == 3600
    assert summary["ingest"]["qa"] == 3600
    assert summary["ingest"]["images_by_source"] == {"real": 1300, "rendered": 2300}
    assert summary["ingest"]["qa_by_split"] == {"test": 800, "train": 2000, "val": 800}
    assert summary["counts"]["pool"] == {
        "rows": 2000,
        "rows_by_source": {"real": 500, "rendered": 1500},
        "rows_by_split": {"train": 2000},
    }
    assert summary["counts"]["eval"]["combined_val"]["rows"] == 800
    assert summary["counts"]["eval"]["combined_val"]["rows_by_source"] == {"real": 400, "rendered": 400}
    assert summary["counts"]["eval"]["combined_test"]["rows"] == 800
    assert summary["counts"]["eval"]["combined_test"]["sealed"] is True
    assert set(summary["paths"]) == {
        "system_prompt",
        "records_images",
        "records_qa",
        "rl_pool",
        "eval_val",
        "eval_val_images",
        "eval_val_manifest",
        "eval_test",
        "eval_test_images",
        "eval_test_manifest",
        "data_root",
    }
    assert summary["paths"]["rl_pool"] == "rl/pool_combined_2000.jsonl"
    assert summary["paths"]["system_prompt"] == "prompts/system_th.txt"
    assert summary["manifests"] == [
        "preparation.manifest.json",
        "rl/pool_combined_2000.manifest.json",
        "eval/combined_val/manifest.json",
        "eval/combined_test/manifest.json",
    ]


def test_export_tree_is_exactly_the_launcher_contract(prepared: dict[str, Any]) -> None:
    export = prepared["export"]
    files = {
        path.relative_to(export).as_posix()
        for path in export.rglob("*")
        if path.is_file() and not path.relative_to(export).as_posix().startswith("images/")
    }
    assert files == EXPECTED_FILES
    images = prepared["images"]
    assert len(images) == 3600
    for image in images:
        assert image.content.storage_path.startswith("images/")
        assert (export / image.content.storage_path).is_file()
    assert len({path.name for path in (export / "images").iterdir()}) == 3600


def test_pool_is_the_75_25_curriculum_and_a_record_subset(prepared: dict[str, Any]) -> None:
    export = prepared["export"]
    pool = list(read_jsonl(export / "rl" / "pool_combined_2000.jsonl", QARecord))
    assert len(pool) == 2000
    records = {record.qa_id for record in read_jsonl(export / "records" / "qa.jsonl", QARecord)}
    assert {record.qa_id for record in pool} <= records
    manifest = json.loads((export / "rl" / "pool_combined_2000.manifest.json").read_text(encoding="utf-8"))
    realized = manifest["sampler"]["rows_by_source"]
    assert abs(realized["real"] - 500) <= 1
    assert abs(realized["rendered"] - 1500) <= 1
    assert manifest["request"]["curriculum"] == "main"
    assert manifest["request"]["source_ratios"] == {"real": 0.25, "rendered": 0.75}
    prompt = load_combined_config(DEFAULT_COMBINED_CONFIG)
    prompt_sha = sha256_text(prompt.system_prompt)
    assert manifest["system_prompt"] == {
        "path": "prompts/system_th.txt",
        "sha256": prompt_sha,
        "file_sha256": prompt_sha,
        "prompt_version": "combined_system_th/2",
    }
    for name in ("images", "qa", "manifest"):
        entry = manifest["records"][name]
        assert entry["sha256"] == sha256_file(export / entry["path"])


def test_eval_sets_are_fixed_disjoint_and_sealed(prepared: dict[str, Any]) -> None:
    export = prepared["export"]
    scenes: dict[str, set[str]] = {}
    for name, split, sealed in (("combined_val", "val", False), ("combined_test", "test", True)):
        directory = export / "eval" / name
        qa = list(read_jsonl(directory / "qa.jsonl", QARecord))
        images = list(read_jsonl(directory / "images.jsonl", ImageRecord))
        document = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        assert len(qa) == 800
        assert len(images) == 800
        assert len({record.image_id for record in qa}) == 800
        assert document["split"] == split
        assert document["sealed"] is sealed
        assert document["final_only"] is sealed
        assert document["name"] == name
        assert document["manifest"]["realized"] == {"real": 400, "rendered": 400}
        assert document["manifest"]["sealed"] is sealed
        assert len(document["rows"]) == 800
        assert set(document["native_qa_ids"].values()) == {record.qa_id for record in qa}
        scenes[name] = {row["scene_group_id"] for row in document["rows"]}
        loaded = load_eval_manifest(directory / "manifest.json")
        assert loaded["manifest"]["sealed"] is sealed
        assert len(loaded["rows"]) == 800
    assert not scenes["combined_val"] & scenes["combined_test"]


def test_preparation_manifest_seals_every_artifact(prepared: dict[str, Any]) -> None:
    export = prepared["export"]
    preparation = json.loads((export / "preparation.manifest.json").read_text(encoding="utf-8"))
    prompt = load_combined_config(DEFAULT_COMBINED_CONFIG)
    prompt_sha = sha256_text(prompt.system_prompt)
    assert preparation["system_prompt"] == {
        "path": "prompts/system_th.txt",
        "sha256": prompt_sha,
        "file_sha256": prompt_sha,
        "prompt_version": "combined_system_th/2",
    }
    prompt_file = export / "prompts" / "system_th.txt"
    assert prompt_file.read_text(encoding="utf-8") == prompt.system_prompt
    assert sha256_file(prompt_file) == prompt_sha
    assert preparation["dataset"]["revision"] == PUBLISHED_REVISION
    assert preparation["config"]["sha256"] == sha256_file(DEFAULT_CONFIG_PATH)
    assert preparation["combined_config"]["sha256"] == sha256_file(DEFAULT_COMBINED_CONFIG)
    assert preparation["rollout"]["num_samples"] == 8
    assert preparation["rollout"]["concurrency"] == 32
    assert preparation["counts"]["records"]["qa_by_split"] == {"test": 800, "train": 2000, "val": 800}
    assert preparation["images"]["count"] == 3600
    assert "prompts/system_th.txt" in {artifact["path"] for artifact in preparation["artifacts"]}
    for artifact in preparation["artifacts"]:
        target = export / artifact["path"]
        assert target.is_file()
        assert artifact["sha256"] == sha256_file(target)
        assert artifact["bytes"] == target.stat().st_size
    images = prepared["images"]
    expected = sha256_text(
        "\n".join(sorted(f"{image.content.sha256}:{image.content.bytes}" for image in images))
    )
    assert preparation["images"]["hashes_sha256"] == expected


# --- Determinism and the CLI -----------------------------------------------------------------------


def test_preparation_is_deterministic_across_two_runs(tmp_path: Path) -> None:
    package = build_synthetic_package(
        tmp_path / "package",
        real_train=4,
        real_val=2,
        real_test=2,
        rendered_train=8,
        rendered_val=2,
        rendered_test=2,
    )
    data_root = tmp_path / "data"
    place_package(data_root / "raw" / "unified-v1", package)
    exports = [tmp_path / "export_a", tmp_path / "export_b"]
    for export in exports:
        prepare(prepare_arguments(data_root, export, pool_rows=8, eval_per_source=2))
    first, second = (tree_hashes(export) for export in exports)
    assert first == second
    assert (exports[0] / "preparation.manifest.json").read_bytes() == (
        exports[1] / "preparation.manifest.json"
    ).read_bytes()
    assert (exports[0] / "rl" / "pool_combined_8.jsonl").read_bytes() == (
        exports[1] / "rl" / "pool_combined_8.jsonl"
    ).read_bytes()


def test_cli_prints_the_summary_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    package = build_synthetic_package(
        tmp_path / "package",
        real_train=2,
        real_val=2,
        real_test=2,
        rendered_train=3,
        rendered_val=2,
        rendered_test=2,
    )
    data_root = tmp_path / "data"
    place_package(data_root / "raw" / "unified-v1", package)
    export = data_root / "combined-v1"
    code = main(
        [
            "--data-root",
            str(data_root),
            "--export-dir",
            str(export),
            "--config",
            str(DEFAULT_CONFIG_PATH),
            "--combined-config",
            str(DEFAULT_COMBINED_CONFIG),
            "--pool-rows",
            "4",
            "--eval-per-source",
            "2",
        ]
    )
    assert code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["export_dir"] == str(export.resolve())
    assert printed["ingest"]["qa"] == 13
    assert (export / "preparation.manifest.json").is_file()


def _dataset_config_with_revision(tmp_path: Path, revision: str) -> Path:
    document = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    document["dataset"]["revision"] = revision
    path = tmp_path / "unified_dataset.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def test_cli_refuses_a_missing_snapshot(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data_root = tmp_path / "data"
    config = _dataset_config_with_revision(tmp_path, "abcdef0123456789abcdef0123456789abcdef01")
    code = main(
        [
            "--data-root",
            str(data_root),
            "--export-dir",
            str(data_root / "combined-v1"),
            "--config",
            str(config),
        ]
    )
    assert code == 2
    assert "no unified package snapshot" in capsys.readouterr().err


def test_cli_refuses_an_unpinned_revision(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    package = build_synthetic_package(tmp_path / "package", publication_revision=None)
    data_root = tmp_path / "data"
    place_package(data_root / "raw" / "unified-v1", package)
    unpinned = _dataset_config_with_revision(tmp_path, "")
    code = main(
        [
            "--data-root",
            str(data_root),
            "--export-dir",
            str(data_root / "combined-v1"),
            "--config",
            str(unpinned),
        ]
    )
    assert code == 2
    assert "dataset.revision is empty" in capsys.readouterr().err


def test_cli_refuses_download_without_a_pin(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    unpinned = _dataset_config_with_revision(tmp_path, "")
    code = main(["--data-root", str(tmp_path / "data"), "--download", "--config", str(unpinned)])
    assert code == 2
    assert "dataset.revision is empty" in capsys.readouterr().err


def test_cli_refuses_a_tampered_snapshot(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    package = build_synthetic_package(tmp_path / "package")
    data_root = tmp_path / "data"
    package_dir = place_package(data_root / "raw" / "unified-v1", package)
    with (package_dir / "qa" / "train-00000.parquet").open("ab") as handle:
        handle.write(b"tampered")
    code = main(["--data-root", str(data_root), "--export-dir", str(data_root / "combined-v1")])
    assert code == 2
    assert "checksum failures" in capsys.readouterr().err


# --- The offline-GRPO export -----------------------------------------------------------------------


def _pool_subset(prepared: dict[str, Any], count: int) -> list[QARecord]:
    pool = list(read_jsonl(prepared["export"] / "rl" / "pool_combined_2000.jsonl", QARecord))
    return pool[:count]


def _subset_inputs(
    prepared: dict[str, Any], directory: Path, qa: list[QARecord], *, samples: int = 8
) -> tuple[Path, Path, Path, Path]:
    """Write the QA subset, its image records, completions and rewards for one GRPO export."""
    images_path = directory / "images.jsonl"
    write_jsonl(images_path, [prepared["image_index"][record.image_id] for record in qa])
    qa_path, completions_path, rewards_path = write_rollout_inputs(directory, qa, samples=samples)
    return images_path, qa_path, completions_path, rewards_path


def test_grpo_export_end_to_end(prepared: dict[str, Any], tmp_path: Path) -> None:
    qa = _pool_subset(prepared, 40)
    images_path, qa_path, completions_path, rewards_path = _subset_inputs(prepared, tmp_path, qa)
    output = tmp_path / "rl" / "offline_grpo" / "train.jsonl"
    prompt_file = prepared["export"] / "prompts" / "system_th.txt"
    summary = build_grpo_rows(
        qa_path=qa_path,
        images_path=images_path,
        completions_path=completions_path,
        rewards_path=rewards_path,
        data_root=prepared["export"],
        output=output,
        seed=42,
        group_size=8,
        system_prompt_file=prompt_file,
    )
    assert summary["group_size"] == 8
    assert summary["groups"] == 40
    assert summary["rows_per_split"] == {"train": 40, "val": 0, "test": 0}
    assert summary["outputs"] == {
        "train": str(output.resolve()),
        "val": str(output.with_name("val.jsonl").resolve()),
        "test": str(output.with_name("test.jsonl").resolve()),
    }
    assert output.with_name("val.jsonl").read_text(encoding="utf-8") == ""
    assert output.with_name("test.jsonl").read_text(encoding="utf-8") == ""
    assert summary["dropped_degenerate"] == 0
    assert summary["groups_without_completions"] == 0
    assert summary["rewards"]["count"] == 320
    assert summary["rewards"]["distribution"] == {"0": 80, "0.5": 120, "1": 120}
    prompt = load_combined_config(DEFAULT_COMBINED_CONFIG)
    assert summary["system_prompt"] == {
        "sha256": sha256_text(prompt.system_prompt),
        "prompt_version": "combined_system_th/2",
    }
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 40
    assert {row["qa_id"] for row in rows} == {record.qa_id for record in qa}
    for row in rows:
        validate_offline_grpo_row(row)
        assert len(row["completions"]) == 8
        assert len(row["rewards"]) == 8
        assert Path(row["images"][0]).is_file()
    manifest = json.loads((output.with_name("build.manifest.json")).read_text(encoding="utf-8"))
    assert manifest["groups"] == 40
    assert manifest["group_size"] == 8
    assert manifest["system_prompt"]["sha256"] == summary["system_prompt"]["sha256"]
    assert manifest["system_prompt_file"] == {
        "path": str(prompt_file.resolve()),
        "sha256": sha256_file(prompt_file),
    }
    for entry in manifest["outputs"].values():
        assert entry["sha256"] == sha256_file(Path(entry["path"]))
    for entry in manifest["inputs"].values():
        assert entry["sha256"] == sha256_file(Path(entry["path"]))


def test_grpo_split_assignment_is_a_deterministic_partition(
    prepared: dict[str, Any], tmp_path: Path
) -> None:
    qa = _pool_subset(prepared, 40)
    images_path, qa_path, completions_path, rewards_path = _subset_inputs(prepared, tmp_path, qa)
    group_by_qa = {
        record.qa_id: (
            prepared["image_index"][record.image_id].near_duplicate_group or record.image_id
        )
        for record in qa
    }
    summaries: list[dict[str, Any]] = []
    for run in ("first", "second"):
        summary = build_grpo_rows(
            qa_path=qa_path,
            images_path=images_path,
            completions_path=completions_path,
            rewards_path=rewards_path,
            data_root=prepared["export"],
            output=tmp_path / run / "train.jsonl",
            seed=42,
            group_size=8,
            val_ratio=0.25,
            test_ratio=0.25,
        )
        summaries.append(summary)
    assert summaries[0]["rows_per_split"] == summaries[1]["rows_per_split"]
    assert sum(summaries[0]["rows_per_split"].values()) == 40
    assert summaries[0]["rows_per_split"]["train"] > 0
    assert (tmp_path / "first" / "build.manifest.json").is_file()
    groups_by_split: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        rows = [
            json.loads(line)
            for line in (tmp_path / "first" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert len(rows) == summaries[0]["rows_per_split"][split]
        for row in rows:
            validate_offline_grpo_row(row)
        groups_by_split[split] = {group_by_qa[row["qa_id"]] for row in rows}
    assert sum(len(groups) for groups in groups_by_split.values()) == 40
    assert not groups_by_split["train"] & groups_by_split["val"]
    assert not groups_by_split["train"] & groups_by_split["test"]
    assert not groups_by_split["val"] & groups_by_split["test"]


def test_grpo_export_refuses_a_non_uniform_group(tmp_path: Path) -> None:
    fixture = recover_synthetic_package(tmp_path)
    qa = fixture["qa"]
    qa_path, completions_path, _ = write_rollout_inputs(tmp_path / "inputs", qa)
    completions = [json.loads(line) for line in completions_path.read_text(encoding="utf-8").splitlines()]
    completions = [
        row for row in completions if not (row["qa_id"] == qa[0].qa_id and row["sample_index"] == 7)
    ]
    write_jsonl_rows(completions_path, completions)
    rewards_path = tmp_path / "inputs" / "rewards.jsonl"
    write_jsonl_rows(
        rewards_path,
        [{"qa_id": row["qa_id"], "sample_index": row["sample_index"], "reward": 1.0} for row in completions],
    )
    with pytest.raises(GrpoRowsError, match="differ in size"):
        build_grpo_rows(
            qa_path=qa_path,
            images_path=fixture["export"] / "records" / "images.jsonl",
            completions_path=completions_path,
            rewards_path=rewards_path,
            data_root=fixture["export"],
            output=tmp_path / "train.jsonl",
        )


def test_grpo_export_refuses_a_mismatched_prompt_file(
    prepared: dict[str, Any], tmp_path: Path
) -> None:
    qa = _pool_subset(prepared, 4)
    images_path, qa_path, completions_path, rewards_path = _subset_inputs(prepared, tmp_path, qa)
    wrong_prompt = tmp_path / "wrong_prompt.txt"
    wrong_prompt.write_text("ตอบเป็นภาษาไทย <answer>ก</answer>\n", encoding="utf-8")
    with pytest.raises(GrpoRowsError, match="does not match the configured combined prompt"):
        build_grpo_rows(
            qa_path=qa_path,
            images_path=images_path,
            completions_path=completions_path,
            rewards_path=rewards_path,
            data_root=prepared["export"],
            output=tmp_path / "train.jsonl",
            system_prompt_file=wrong_prompt,
        )


def test_grpo_export_refuses_unjoined_rewards(prepared: dict[str, Any], tmp_path: Path) -> None:
    qa = _pool_subset(prepared, 4)
    images_path, qa_path, completions_path, _ = _subset_inputs(prepared, tmp_path, qa)
    rewards_path = tmp_path / "empty_rewards.jsonl"
    rewards_path.write_text("", encoding="utf-8")
    with pytest.raises(GrpoRowsError, match="holds no rows"):
        build_grpo_rows(
            qa_path=qa_path,
            images_path=images_path,
            completions_path=completions_path,
            rewards_path=rewards_path,
            data_root=prepared["export"],
            output=tmp_path / "train.jsonl",
        )


def test_grpo_export_refuses_rewards_for_absent_samples(
    prepared: dict[str, Any], tmp_path: Path
) -> None:
    qa = _pool_subset(prepared, 4)
    images_path, qa_path, completions_path, rewards_path = _subset_inputs(prepared, tmp_path, qa)
    rewards = [json.loads(line) for line in rewards_path.read_text(encoding="utf-8").splitlines()]
    for row in rewards:
        row["sample_index"] += 100
    write_jsonl_rows(rewards_path, rewards)
    with pytest.raises(GrpoRowsError, match="join none"):
        build_grpo_rows(
            qa_path=qa_path,
            images_path=images_path,
            completions_path=completions_path,
            rewards_path=rewards_path,
            data_root=prepared["export"],
            output=tmp_path / "train.jsonl",
        )


def test_grpo_export_refuses_a_wrong_group_size(prepared: dict[str, Any], tmp_path: Path) -> None:
    qa = _pool_subset(prepared, 4)
    images_path, qa_path, completions_path, rewards_path = _subset_inputs(
        prepared, tmp_path, qa, samples=4
    )
    with pytest.raises(GrpoRowsError, match="not the requested group size"):
        build_grpo_rows(
            qa_path=qa_path,
            images_path=images_path,
            completions_path=completions_path,
            rewards_path=rewards_path,
            data_root=prepared["export"],
            output=tmp_path / "train.jsonl",
        )


def test_grpo_export_refuses_duplicate_rollout_ids(prepared: dict[str, Any], tmp_path: Path) -> None:
    qa = _pool_subset(prepared, 4)
    images_path, qa_path, completions_path, rewards_path = _subset_inputs(prepared, tmp_path, qa)
    completions = [json.loads(line) for line in completions_path.read_text(encoding="utf-8").splitlines()]
    write_jsonl_rows(completions_path, [*completions, completions[0]])
    with pytest.raises(GrpoRowsError, match="repeat"):
        build_grpo_rows(
            qa_path=qa_path,
            images_path=images_path,
            completions_path=completions_path,
            rewards_path=rewards_path,
            data_root=prepared["export"],
            output=tmp_path / "train.jsonl",
        )


def test_grpo_export_refuses_unknown_completion_ids(prepared: dict[str, Any], tmp_path: Path) -> None:
    qa = _pool_subset(prepared, 4)
    images_path, qa_path, completions_path, rewards_path = _subset_inputs(prepared, tmp_path, qa)
    completions = [json.loads(line) for line in completions_path.read_text(encoding="utf-8").splitlines()]
    completions[0]["qa_id"] = "qa_unknown"
    write_jsonl_rows(completions_path, completions)
    with pytest.raises(GrpoRowsError, match="outside the QA pool"):
        build_grpo_rows(
            qa_path=qa_path,
            images_path=images_path,
            completions_path=completions_path,
            rewards_path=rewards_path,
            data_root=prepared["export"],
            output=tmp_path / "train.jsonl",
        )


def test_grpo_export_writes_the_fixed_split_files(prepared: dict[str, Any], tmp_path: Path) -> None:
    qa = _pool_subset(prepared, 40)
    images_path, qa_path, completions_path, rewards_path = _subset_inputs(prepared, tmp_path, qa)
    directory = tmp_path / "rl" / "offline_grpo"
    summary = build_grpo_rows(
        qa_path=qa_path,
        images_path=images_path,
        completions_path=completions_path,
        rewards_path=rewards_path,
        data_root=prepared["export"],
        output=directory / "train.jsonl",
        val_ratio=0.5,
    )
    for split in ("train", "val", "test"):
        path = directory / f"{split}.jsonl"
        assert path.is_file()
        assert len([line for line in path.read_text(encoding="utf-8").splitlines() if line]) == (
            summary["rows_per_split"][split]
        )
    manifest = json.loads((directory / "build.manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["outputs"]) == {"train", "val", "test"}
    assert manifest["splits"] == summary["rows_per_split"]


def test_grpo_cli_prints_the_summary_json(
    prepared: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    qa = _pool_subset(prepared, 8)
    images_path, qa_path, completions_path, rewards_path = _subset_inputs(prepared, tmp_path, qa)
    output = tmp_path / "rl" / "offline_grpo" / "train.jsonl"
    argv = grpo_arguments(
        prepared,
        qa_path=qa_path,
        completions_path=completions_path,
        rewards_path=rewards_path,
        images_path=images_path,
        output=output,
        system_prompt_file=prepared["export"] / "prompts" / "system_th.txt",
    )
    code = grpo_main(argv)
    assert code == 0
    printed = json.loads(capsys.readouterr().out)
    assert set(printed) == {
        "group_size",
        "groups",
        "rows_per_split",
        "rewards",
        "dropped_degenerate",
        "groups_without_completions",
        "system_prompt",
        "inputs",
        "outputs",
        "manifest",
    }
    assert printed["groups"] == 8
    assert printed["rows_per_split"] == {"train": 8, "val": 0, "test": 0}
    assert printed["outputs"] == {
        "train": str(output.resolve()),
        "val": str(output.with_name("val.jsonl").resolve()),
        "test": str(output.with_name("test.jsonl").resolve()),
    }
    assert printed["manifest"] == str(output.with_name("build.manifest.json").resolve())
    assert output.is_file()
    assert build_grpo_parser().parse_args(argv)
