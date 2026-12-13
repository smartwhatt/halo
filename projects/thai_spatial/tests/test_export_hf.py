"""HuggingFace dataset-repo export tests: Parquet layout, dataset card, manifest and determinism.

The fixtures come from ``tests/test_export_halo.py`` (local builders that write real image files under
a temporary data root) so both exports are tested against the same records.
"""

from __future__ import annotations

import builtins
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from scripts.publish_hf import PublishError, publish, validate_dataset_repo
from scripts.publish_hf import main as publish_main
from tests.test_export_halo import make_data_root, make_image, make_qa
from thai_spatial.data.export.halo_rows import ExportError
from thai_spatial.data.export.hf_dataset import (
    COMPETITION_STATEMENT,
    DATASET_CARD_FILE,
    DATASET_MANIFEST_FILE,
    PARQUET_FIELDS,
    export_dataset,
)
from thai_spatial.schemas import DatasetManifest, DifficultyBand, load_record

CREATED_AT = "2026-12-09T00:00:00Z"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def collection(tmp_path: Path):
    """Seven images; six QA records over the first three: four train, one val, one test, four unreferenced images."""
    images = [make_image(index) for index in range(7)]
    root = make_data_root(tmp_path / "root", images)
    records = []
    splits = ["train", "train", "train", "train", "val", "test"]
    for index, split in enumerate(splits):
        image = images[index // 2]
        band = (DifficultyBand.EASY, DifficultyBand.MEDIUM, DifficultyBand.HARD)[index % 3]
        records.append(make_qa(index + 1, image, split=split, band=band))
    return root, images, records


def test_parquet_layout_rows_and_schema(tmp_path: Path, collection) -> None:
    """The repo layout is HF's data/<split>-00000-of-00001.parquet with the pinned columns."""
    root, images, records = collection
    out = tmp_path / "dataset"
    export_dataset(images, records, out, "v1", seed=3, data_root=root, created_at=CREATED_AT)
    files = sorted(path.relative_to(out).as_posix() for path in (out / "data").glob("*.parquet"))
    assert files == [
        "data/test-00000-of-00001.parquet",
        "data/train-00000-of-00001.parquet",
        "data/val-00000-of-00001.parquet",
    ]
    train = pq.read_table(out / "data" / "train-00000-of-00001.parquet")
    assert train.num_rows == 4
    assert train.column_names == [name for name, _ in PARQUET_FIELDS]
    assert train.schema.field("reasoning_th").type == "string", "an all-null train trace keeps the string type"
    rows = train.to_pylist()
    assert [row["qa_id"] for row in rows] == sorted(row["qa_id"] for row in rows)
    assert all(row["split"] == "train" for row in rows)
    assert all(Path(row["image_path"]).is_absolute() for row in rows)
    val = pq.read_table(out / "data" / "val-00000-of-00001.parquet").to_pylist()
    assert len(val) == 1 and val[0]["reasoning_th"], "val rows carry their reasoning trace"
    assert json.loads(rows[0]["answer_symbolic"])["type"] == "boolean"


def test_manifest_counts_hashes_and_validation(tmp_path: Path, collection) -> None:
    """The frozen manifest records counts, split rule, hashes and the caller's config/source hashes."""
    root, images, records = collection
    out = tmp_path / "dataset"
    manifest = export_dataset(
        images,
        records,
        out,
        "v2",
        seed=11,
        data_root=root,
        created_at=CREATED_AT,
        config_hashes={"train": "abcd1234", "rewards": "deadbeef"},
        source_manifest_hashes=["f" * 64],
    )
    assert isinstance(manifest, DatasetManifest)
    assert manifest.dataset_version == "v2" and manifest.created_at == CREATED_AT and manifest.seed == 11
    assert manifest.total_qa == 6
    assert manifest.total_images == 3, "only the three referenced images are part of the dataset"
    assert manifest.qa_by_split == {"test": 1, "train": 4, "val": 1}
    assert sum(manifest.qa_by_split.values()) == manifest.total_qa
    assert manifest.qa_by_task_type == {"relative_position": 6}
    assert manifest.qa_by_difficulty == {"easy": 2, "hard": 2, "medium": 2}
    assert manifest.images_by_domain == {"thai_real": 3}
    assert manifest.config_hashes == {"rewards": "deadbeef", "train": "abcd1234"}
    assert manifest.source_manifest_hashes == ["f" * 64]
    assert "qa_record.split" in manifest.split_rule
    for file in manifest.files:
        target = out / file.path
        assert target.is_file()
        assert file.sha256 == sha256_file(target)
        assert file.bytes == target.stat().st_size
        assert file.rows == pq.read_table(target).num_rows
    written = out / DATASET_MANIFEST_FILE
    decoded = load_record(DatasetManifest, json.loads(written.read_text(encoding="utf-8")))
    assert decoded == manifest
    assert (out / "README.md").is_file()


def test_dataset_card_carries_provenance_and_every_attribution(tmp_path: Path, collection) -> None:
    """The generated card has the competition statement, schema versions, split rule, counts and attribution."""
    root, images, records = collection
    out = tmp_path / "dataset"
    manifest = export_dataset(images, records, out, "v3", seed=1, data_root=root, created_at=CREATED_AT)
    card = (out / DATASET_CARD_FILE).read_text(encoding="utf-8")
    assert card.startswith("---\n")
    assert COMPETITION_STATEMENT in card
    assert "White Circle Halo Competition" in card
    assert manifest.split_rule in card
    for name, version in manifest.schema_versions.items():
        assert f"`{name}` `{version}`" in card
    for split, count in manifest.qa_by_split.items():
        assert f"| {split} | {count} |" in card
    for image in images[:3]:
        assert image.attribution.attribution_text in card, "every published image's attribution must be on the card"
        assert image.license.name in card
        assert image.attribution.source_page_url in card
    assert "absolute source path" in card, "the default export documents that images are referenced, not copied"
    for file in manifest.files:
        assert f"| `{file.path}` |" in card


def test_export_is_deterministic(tmp_path: Path, collection) -> None:
    """The same inputs write byte-identical Parquet files, card and manifest."""
    root, images, records = collection

    def build(out: Path) -> tuple[str, str, tuple[tuple[str, str], ...]]:
        manifest = export_dataset(images, records, out, "v4", seed=2, data_root=root, created_at=CREATED_AT)
        card = (out / DATASET_CARD_FILE).read_text(encoding="utf-8")
        return (
            card,
            json.dumps(manifest.to_dict(), sort_keys=True),
            tuple((file.path, file.sha256) for file in manifest.files),
        )

    first = build(tmp_path / "a")
    second = build(tmp_path / "b")
    assert first == second


def test_copy_images_copies_only_referenced_files(tmp_path: Path, collection) -> None:
    """--copy-images writes only the referenced files under images/ and relative paths in the rows."""
    root, images, records = collection
    out = tmp_path / "dataset"
    manifest = export_dataset(
        images,
        records,
        out,
        "v5",
        seed=1,
        data_root=root,
        copy_images=True,
        created_at=CREATED_AT,
        overwrite=True,
    )
    assert not (out / "images" / f"{images[6].image_id}.jpg").exists(), "the unreferenced image must not be copied"
    referenced = {record.image_id for record in records}
    copied = {path.stem for path in (out / "images").glob("*")}
    assert copied == referenced
    assert manifest.total_images == len(referenced)
    rows = pq.read_table(out / "data" / "train-00000-of-00001.parquet").to_pylist()
    assert all(row["image_path"].startswith("images/") for row in rows)
    assert all((out / row["image_path"]).is_file() for row in rows)
    card = (out / DATASET_CARD_FILE).read_text(encoding="utf-8")
    assert "`image_path` is relative to this dataset root" in card


def test_non_empty_target_needs_overwrite_and_replaces_stale_splits(tmp_path: Path, collection) -> None:
    """An existing export is refused without overwrite; overwrite replaces data/ instead of mixing old splits."""
    root, images, records = collection
    out = tmp_path / "dataset"
    export_dataset(images, records, out, "v6", seed=1, data_root=root, created_at=CREATED_AT)
    with pytest.raises(ExportError, match="not empty"):
        export_dataset(images, records, out, "v6", seed=1, data_root=root, created_at=CREATED_AT)
    train_only = [record for record in records if record.split == "train"]
    export_dataset(images, train_only, out, "v7", seed=1, data_root=root, created_at=CREATED_AT, overwrite=True)
    assert not (out / "data" / "val-00000-of-00001.parquet").exists()
    assert (out / "data" / "train-00000-of-00001.parquet").is_file()


def test_missing_image_and_empty_qa_raise(tmp_path: Path) -> None:
    """A referenced image that does not exist, or no QA at all, fails before anything is written."""
    image = make_image()
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(ExportError, match="missing"):
        export_dataset([image], [make_qa(1, image)], tmp_path / "a", "v1", data_root=root)
    with pytest.raises(ExportError, match="empty"):
        export_dataset([image], [], tmp_path / "b", "v1", data_root=root)
    manifest = export_dataset(
        [image],
        [make_qa(1, image)],
        tmp_path / "c",
        "v1",
        data_root=root,
        check_image_paths=False,
        created_at=CREATED_AT,
    )
    assert manifest.total_qa == 1


def test_missing_pyarrow_is_an_actionable_error(tmp_path: Path, monkeypatch) -> None:
    """Without pyarrow the export names the extra to install instead of a bare ModuleNotFoundError."""
    image = make_image()
    root = make_data_root(tmp_path / "root", [image])
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pyarrow" or name.startswith("pyarrow."):
            raise ImportError("simulated absence")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ExportError, match="pip install 'thai-spatial\\[data\\]'"):
        export_dataset([image], [make_qa(1, image)], tmp_path / "out", "v1", data_root=root)


# --- Publish tool (dry run by default; never uploads in tests) -------------------------------------------


def test_publish_is_a_dry_run_by_default(tmp_path: Path, capsys) -> None:
    """Without --confirm-publish the tool validates, prints the plan and uploads nothing."""
    image = make_image()
    root = make_data_root(tmp_path / "root", [image])
    out = tmp_path / "dataset"
    export_dataset([image], [make_qa(1, image)], out, "v1", data_root=root, created_at=CREATED_AT)
    assert publish_main(["--dataset-dir", str(out), "--repo-id", "org/thai-spatial"]) == 0
    printed = capsys.readouterr().out
    assert "publish plan: v1 -> org/thai-spatial" in printed
    assert DATASET_MANIFEST_FILE in printed and DATASET_CARD_FILE in printed
    assert "dry run: nothing uploaded" in printed


def test_publish_confirmation_needs_a_token(tmp_path: Path, monkeypatch, capsys) -> None:
    """--confirm-publish without HF_TOKEN refuses before any Hub import or network use."""
    image = make_image()
    root = make_data_root(tmp_path / "root", [image])
    out = tmp_path / "dataset"
    export_dataset([image], [make_qa(1, image)], out, "v1", data_root=root, created_at=CREATED_AT)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert publish_main(["--dataset-dir", str(out), "--repo-id", "org/x", "--confirm-publish"]) == 2
    assert "HF_TOKEN" in capsys.readouterr().err


def test_publish_validates_the_export_and_uses_the_injected_uploader(tmp_path: Path) -> None:
    """A valid export publishes through the injected uploader; a tampered data file is refused."""
    image = make_image()
    root = make_data_root(tmp_path / "root", [image])
    out = tmp_path / "dataset"
    manifest = export_dataset([image], [make_qa(1, image)], out, "v1", data_root=root, created_at=CREATED_AT)
    calls: list[tuple] = []

    def fake_uploader(root_dir: Path, repo_id: str, token: str, private: bool, message: str) -> str:
        calls.append((root_dir, repo_id, token, private, message))
        return f"https://huggingface.co/datasets/{repo_id}"

    result = publish(
        out, repo_id="org/thai-spatial", token="hf-test", private=True, message="m", uploader=fake_uploader
    )
    assert result["repo_id"] == "org/thai-spatial" and result["rows"] == manifest.total_qa
    assert calls == [(out.resolve(), "org/thai-spatial", "hf-test", True, "m")]
    target = out / manifest.files[0].path
    target.write_bytes(target.read_bytes() + b"tampered")
    with pytest.raises(PublishError, match="does not match its recorded sha256"):
        validate_dataset_repo(out)
