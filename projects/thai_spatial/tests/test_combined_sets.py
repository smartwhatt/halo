"""Tests for the combined preparation configs and its deterministic set builder.

The synthetic unified package carries tiny Pillow images and contract-valid rows for both source
partitions, so every selection, id-mapping and refusal test runs without network or the real
100k-question package. `tests.test_prepare_combined_posttrain` reuses the package builder for the
full CLI pipeline.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from thai_spatial.config import load_yaml
from thai_spatial.data.ingest import combined_sets
from thai_spatial.data.ingest.combined_sets import (
    DEFAULT_COMBINED_CONFIG,
    CombinedConfig,
    CombinedPreparationError,
    build_combined_sets,
    configuration_hash,
    load_combined_config,
    native_qa_id,
    read_package_qa_rows,
    read_snapshot_revision,
    resolve_pinned_revision,
    sha256_file,
    sha256_text,
    snapshot_package,
    snapshot_record_path,
    write_snapshot_record,
)
from thai_spatial.data.ingest.unified_package import (
    DEFAULT_CONFIG_PATH,
    dataset_config,
    load_config_document,
)
from thai_spatial.data.ingest.unified_recovery import recover_unified_records
from thai_spatial.data.unified import contract
from thai_spatial.evaluation.combined import load_eval_manifest
from thai_spatial.schemas import ImageRecord, QARecord, read_jsonl

#: The source repositories the synthetic package's manifest pins.
REAL_REPO = "SmartWhatt/thai-spatial-real-frozen"
REAL_REVISION = "0262f5c14eed9ffda4d4656513187aa7a73d41f9"
RENDERED_REPO = "Gal1leo2425/Thai-Spatial-3D"
RENDERED_REVISION = "c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4"

#: The synthetic package mirrors the repo's pinned dataset identity, so a repin keeps these tests honest.
_PINNED_DATASET = load_config_document(DEFAULT_CONFIG_PATH)["dataset"]
PUBLISHED_REVISION = str(_PINNED_DATASET.get("revision") or "1234567890abcdef1234567890abcdef12345678")
DATASET_VERSION = str(_PINNED_DATASET["dataset_version"])
SCHEMA_VERSION = str(_PINNED_DATASET["schema_version"])


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _png(index: int) -> bytes:
    """An 8x8 PNG whose distinct colour gives every fixture image distinct bytes."""
    buffer = io.BytesIO()
    color = (index % 256, (index // 256) % 256, (index // 65536) % 256)
    Image.new("RGB", (8, 8), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _image_row(
    payload: bytes,
    *,
    source: str,
    source_image_id: str,
    scene_group: str,
    split: str,
    domain: str,
    provenance: dict[str, Any],
    source_metadata: dict[str, Any],
) -> dict[str, Any]:
    """One unified image row in exactly the contract's image columns."""
    with Image.open(io.BytesIO(payload)) as image:
        width, height = image.size
    rendered = source == contract.SOURCE_RENDERED
    row = {
        "image_id": contract.namespaced_image_id(source, source_image_id),
        "source": source,
        "source_image_id": source_image_id,
        "domain": domain,
        "scene_group_id": contract.namespaced_scene_group_id(source, scene_group),
        "split": split,
        "source_split": split,
        "sha256": _sha256(payload),
        "width": width,
        "height": height,
        "image_format": "png",
        "dhash": "0123456789abcdef",
        "license_id": "cc0-1.0" if rendered else "cc-by-4.0",
        "license_name": "Creative Commons Zero v1.0 Universal" if rendered else "Creative Commons Attribution 4.0",
        "license_url": (
            "https://creativecommons.org/publicdomain/zero/1.0/"
            if rendered
            else "https://creativecommons.org/licenses/by/4.0/"
        ),
        "license_decision": "allow",
        "attribution_text": "Rendered from CC0 assets." if rendered else "Example Author, CC BY 4.0, via Example",
        "author": None if rendered else "Example Author",
        "credit": RENDERED_REPO if rendered else "Example Author",
        "source_page_url": (
            f"https://huggingface.co/datasets/{RENDERED_REPO}"
            if rendered
            else "https://example.org/photo"
        ),
        "image": {"bytes": payload, "path": ""},
        "provenance_json": _json(provenance),
        "source_metadata_json": _json(source_metadata),
    }
    contract.validate_image_row(row)
    return row


def _real_image_row(payload: bytes, *, source_image_id: str, scene_group: str, split: str) -> dict[str, Any]:
    """One real-partition image row with the frozen-style source metadata block recovery reads."""
    return _image_row(
        payload,
        source=contract.SOURCE_REAL,
        source_image_id=source_image_id,
        scene_group=scene_group,
        split=split,
        domain="thai_real",
        provenance={
            "source_repo": REAL_REPO,
            "source_revision": REAL_REVISION,
            "source_image_id": source_image_id,
            "source": "wikimedia_commons",
            "retrieved_at": "2026-12-10T00:00:00Z",
        },
        source_metadata={
            "source": "wikimedia_commons",
            "source_key": f"File:{source_image_id}.png",
            "source_url": "https://example.org/photo",
            "file_url": "https://example.org/photo.png",
            "thai_label": "thai",
            "thai_evidence": ["Thai temple in the categories"],
            "categories": ["Temples in Thailand"],
            "near_duplicate_group": scene_group,
        },
    )


def _rendered_image_row(
    payload: bytes, *, source_image_id: str, scene_group: str, split: str
) -> dict[str, Any]:
    """One rendered-partition image row with the CC0 licence and rendered provenance."""
    return _image_row(
        payload,
        source=contract.SOURCE_RENDERED,
        source_image_id=source_image_id,
        scene_group=scene_group,
        split=split,
        domain="rendered",
        provenance={
            "source_repo": RENDERED_REPO,
            "source_revision": RENDERED_REVISION,
            "source_dataset": "Thai-Spatial-3D",
            "source_image_id": source_image_id,
            "unified_schema_version": SCHEMA_VERSION,
        },
        source_metadata={"level": "easy", "n_objects": 4, "question_type": "pair_lr"},
    )


def _qa_row(
    image_row: dict[str, Any],
    *,
    question_id: str,
    split: str,
    band: str = "elementary",
    scene_group: str | None = None,
) -> dict[str, Any]:
    """One unified QA row in exactly the contract's QA columns, bound to its image row."""
    rendered = image_row["source"] == contract.SOURCE_RENDERED
    row = {
        "question_id": question_id,
        "image_id": image_row["image_id"],
        "source": image_row["source"],
        "domain": image_row["domain"],
        "scene_group_id": image_row["scene_group_id"] if scene_group is None else scene_group,
        "split": split,
        "source_split": split,
        "task_type": "relative_position",
        "answer_type": "direction",
        "reference_frame": "image_plane",
        "question_th": "วัตถุนั้นอยู่ทางซ้ายหรือทางขวาของวัตถุอ้างอิง",
        "answer_th": "ทางซ้าย",
        "instruction_th": None,
        "answer_symbolic": contract.answer_json(
            contract.direction_answer("left", frame="image_plane", axis="x")
        ),
        "answer_entities_json": None,
        "reasoning_trace_th": "ตำแหน่งแนวนอนของวัตถุอยู่ทางซ้ายของวัตถุอ้างอิง" if rendered else None,
        "reasoning_program": None,
        "reasoning_program_text": "relation (left o1 o2)",
        "reasoning_operations_json": _json(["locate", "compare_x"]),
        "spatial_skills_json": _json(["relative_position"]),
        "structural_difficulty": band,
        "structural_constraints": 1,
        "structural_score": 0.25 if band == "elementary" else 0.5,
        "empirical_difficulty": None,
        "ground_truth_method": (
            "deterministic_scene_geometry" if rendered else "automated_vlm_verification_tier_b"
        ),
        "confidence_tier": "exact" if rendered else "high",
        "quality_tags_json": _json([]),
        "provenance_json": _json(
            {
                "source_repo": RENDERED_REPO if rendered else REAL_REPO,
                "source_revision": RENDERED_REVISION if rendered else REAL_REVISION,
                "source_qa_id": question_id,
            }
        ),
        "source_metadata_json": _json({}),
    }
    contract.validate_qa_row(row)
    return row


def build_synthetic_package(
    root: Path,
    *,
    real_train: int = 2,
    real_val: int = 2,
    real_test: int = 2,
    rendered_train: int = 3,
    rendered_val: int = 2,
    rendered_test: int = 2,
    publication_revision: str | None = PUBLISHED_REVISION,
    shared_validation_scene: bool = False,
) -> Path:
    """Write one synthetic unified package with contract Parquet tables, manifest and checksums.

    ``shared_validation_scene`` puts every val and test row of a source in one scene group, which
    makes the two evaluation selections overlap so the builder's leak refusal can be tested.
    """
    for directory in ("images", "qa", "scenes", "quarantine", "metadata"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    image_rows: list[dict[str, Any]] = []
    qa_rows: list[dict[str, Any]] = []
    total = 0
    for source, counts in (
        (contract.SOURCE_REAL, {"train": real_train, "val": real_val, "test": real_test}),
        (contract.SOURCE_RENDERED, {"train": rendered_train, "val": rendered_val, "test": rendered_test}),
    ):
        for split in contract.SPLITS:
            for _ in range(counts[split]):
                total += 1
                payload = _png(total)
                if shared_validation_scene and split in ("val", "test"):
                    scene_group = f"shared_{source}"
                else:
                    scene_group = f"scene{total:06d}"
                if source == contract.SOURCE_REAL:
                    image = _real_image_row(
                        payload,
                        source_image_id="img_" + _sha256(payload)[:16],
                        scene_group=scene_group,
                        split=split,
                    )
                else:
                    image = _rendered_image_row(
                        payload,
                        source_image_id=f"sp3d_{total:06d}",
                        scene_group=scene_group,
                        split=split,
                    )
                image_rows.append(image)
                qa_rows.append(
                    _qa_row(
                        image,
                        question_id=contract.namespaced_question_id(source, f"q{total:06d}"),
                        split=split,
                        band="elementary" if total % 2 else "intermediate",
                    )
                )
    pq.write_table(
        pa.Table.from_pylist(image_rows, schema=contract.image_table_schema()),
        root / "images" / "images-00000.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(qa_rows, schema=contract.qa_table_schema()),
        root / "qa" / "train-00000.parquet",
    )
    splits = {
        split: {
            "qa": sum(1 for row in qa_rows if row["split"] == split),
            "images": sum(1 for row in image_rows if row["split"] == split),
        }
        for split in contract.SPLITS
    }
    manifest = {
        "dataset_version": DATASET_VERSION,
        "schema_version": SCHEMA_VERSION,
        "sources": {
            contract.SOURCE_REAL: {"repo": REAL_REPO, "revision": REAL_REVISION},
            contract.SOURCE_RENDERED: {"repo": RENDERED_REPO, "revision": RENDERED_REVISION},
        },
        "counts": {"images": len(image_rows), "qa": len(qa_rows)},
        "splits": splits,
    }
    (root / "metadata" / "manifest.json").write_text(_json(manifest) + "\n", encoding="utf-8")
    if publication_revision is not None:
        publication = {
            "repo_id": "SmartWhatt/thai-spatial-unified",
            "revision": publication_revision,
            "verified": True,
        }
        (root / "metadata" / "publication.json").write_text(_json(publication) + "\n", encoding="utf-8")
    files = {
        path.relative_to(root).as_posix(): _sha256(path.read_bytes())
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and path.relative_to(root).as_posix() not in ("metadata/checksums.json", "metadata/publication.json")
    }
    (root / "metadata" / "checksums.json").write_text(_json({"files": files}) + "\n", encoding="utf-8")
    return root


def place_package(cache_root: Path, package: Path, *, dataset_version: str = DATASET_VERSION) -> Path:
    """Copy a synthetic package into a raw-cache layout and return its package directory."""
    target = cache_root / dataset_version
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(package, target)
    return target


def recover_synthetic_package(tmp_path: Path, **counts: Any) -> dict[str, Any]:
    """Build, recover and load one synthetic package into a fresh export directory."""
    package = build_synthetic_package(tmp_path / "package", **counts)
    export = tmp_path / "export"
    export.mkdir()
    recovered = recover_unified_records(package, export)
    return {
        "package": package,
        "export": export,
        "recovered": recovered,
        "images": list(read_jsonl(export / "records" / "images.jsonl", ImageRecord)),
        "qa": list(read_jsonl(export / "records" / "qa.jsonl", QARecord)),
        "unified": read_package_qa_rows(package),
    }


def dataset_block(package: Path, *, revision: str = PUBLISHED_REVISION) -> dict[str, Any]:
    """The dataset identity block the preparation manifest records for one package."""
    return {
        "repo_id": "SmartWhatt/thai-spatial-unified",
        "revision": revision,
        "revision_source": "publication_record",
        "dataset_version": DATASET_VERSION,
        "schema_version": SCHEMA_VERSION,
        "private": True,
        "package": {
            "manifest_sha256": _sha256((package / "metadata" / "manifest.json").read_bytes()),
            "checksums_sha256": _sha256((package / "metadata" / "checksums.json").read_bytes()),
        },
    }


def build_sets(
    fixture: dict[str, Any],
    *,
    pool_rows: int | None = 4,
    eval_per_source: int | None = 2,
    combined: CombinedConfig | None = None,
    revision: str = PUBLISHED_REVISION,
) -> dict[str, Any]:
    """Call the builder on a recovered fixture with the real repo configs."""
    config = dataset_config(load_config_document(DEFAULT_CONFIG_PATH))
    combined_config = load_combined_config(DEFAULT_COMBINED_CONFIG) if combined is None else combined
    return build_combined_sets(
        fixture["images"],
        fixture["qa"],
        fixture["unified"],
        recovered=fixture["recovered"],
        export_dir=fixture["export"],
        dataset=dataset_block(fixture["package"], revision=revision),
        combined=combined_config,
        config_path=str(DEFAULT_CONFIG_PATH),
        config_sha256=sha256_file(DEFAULT_CONFIG_PATH),
        combined_config_path=str(DEFAULT_COMBINED_CONFIG),
        combined_config_sha256=sha256_file(DEFAULT_COMBINED_CONFIG),
        config_hash=configuration_hash(config, combined_config),
        pool_rows=pool_rows,
        eval_per_source=eval_per_source,
    )


# --- Configs ---------------------------------------------------------------------------------------


def test_dataset_config_is_the_pinned_private_package() -> None:
    config = dataset_config(load_config_document(DEFAULT_CONFIG_PATH), config_path=DEFAULT_CONFIG_PATH)
    assert config.repo_id == "SmartWhatt/thai-spatial-unified"
    assert config.dataset_version == DATASET_VERSION
    assert config.schema_version == SCHEMA_VERSION
    assert config.private is True
    assert config.raw_cache == "raw/unified-v1"
    assert config.records == "records"
    assert config.images_dir == "images"
    assert config.manifests == "manifests"
    assert config.endpoint == "https://huggingface.co"
    assert config.request_timeout_seconds == 120
    assert config.download_retries == 3
    assert config.revision == "" or len(config.revision) >= 7
    text = Path(DEFAULT_CONFIG_PATH).read_text(encoding="utf-8")
    assert "metadata/publication.json" in text
    assert "MUST stay pinned" in text


def test_combined_config_prompt_and_run_settings() -> None:
    combined = load_combined_config(DEFAULT_COMBINED_CONFIG)
    assert combined.prompt_version == "combined_system_th/2"
    prompt = combined.system_prompt
    assert "ภาษาไทย" in prompt
    assert prompt.count("<answer>") == 1
    assert prompt.count("</answer>") == 1
    assert "->" in prompt
    assert "ห้ามเขียนคำตอบสุดท้ายซ้ำ" in prompt
    assert combined.rollout.num_samples == 8
    assert combined.rollout.temperature == 1.0
    assert combined.rollout.top_p == 1.0
    assert combined.rollout.max_tokens == 512
    assert combined.rollout.concurrency == 32
    assert combined.rl_pool.rows == 2000
    assert combined.rl_pool.curriculum == "main"
    assert combined.rl_pool.seed == 42
    assert combined.eval.name == "combined_val"
    assert combined.eval.split == "val"
    assert combined.eval.per_source == 400
    assert combined.eval.seed == 42
    assert combined.eval.sealed is False
    assert combined.test.name == "combined_test"
    assert combined.test.split == "test"
    assert combined.test.per_source == 400
    assert combined.test.seed == 42
    assert combined.test.sealed is True
    assert CombinedConfig.from_mapping(load_yaml(DEFAULT_COMBINED_CONFIG)) == combined
    assert combined.to_mapping()["system_prompt"] == prompt


def _combined_document() -> dict[str, Any]:
    return json.loads(json.dumps(load_yaml(DEFAULT_COMBINED_CONFIG)))


_COMBINED_REFUSALS = [
    ("unknown-top-key", lambda document: document.__setitem__("extra", 1)),
    ("missing-rollout", lambda document: document.pop("rollout")),
    ("null-prompt", lambda document: document.__setitem__("system_prompt", None)),
    ("english-prompt", lambda document: document.__setitem__("system_prompt", "Answer in Thai.")),
    (
        "no-answer-block",
        lambda document: document.__setitem__("system_prompt", "ตอบเป็นภาษาไทยโดยไม่ต้องมีบล็อกคำตอบ"),
    ),
    (
        "two-answer-blocks",
        lambda document: document.__setitem__(
            "system_prompt", "ตอบเป็นภาษาไทย <answer>ก</answer> และ <answer>ข</answer>"
        ),
    ),
    ("empty-prompt-version", lambda document: document.__setitem__("prompt_version", "")),
    ("bad-prompt-version", lambda document: document.__setitem__("prompt_version", "system-th")),
    ("temperature-zero", lambda document: document["rollout"].__setitem__("temperature", 0.0)),
    ("top-p-above-one", lambda document: document["rollout"].__setitem__("top_p", 1.5)),
    ("one-sample", lambda document: document["rollout"].__setitem__("num_samples", 1)),
    ("zero-max-tokens", lambda document: document["rollout"].__setitem__("max_tokens", 0)),
    ("zero-concurrency", lambda document: document["rollout"].__setitem__("concurrency", 0)),
    ("unknown-rollout-key", lambda document: document["rollout"].__setitem__("seed", 1)),
    ("zero-pool-rows", lambda document: document["rl_pool"].__setitem__("rows", 0)),
    ("unknown-curriculum", lambda document: document["rl_pool"].__setitem__("curriculum", "final")),
    ("bad-eval-name", lambda document: document["eval"].__setitem__("name", "combined/val")),
    ("eval-test-split", lambda document: document["eval"].__setitem__("split", "test")),
    ("eval-zero-per-source", lambda document: document["eval"].__setitem__("per_source", 0)),
    ("eval-unknown-key", lambda document: document["eval"].__setitem__("rows", 1)),
    ("test-unsealed", lambda document: document["test"].__setitem__("sealed", False)),
    ("test-val-split", lambda document: document["test"].__setitem__("split", "val")),
    ("same-selection-name", lambda document: document["eval"].__setitem__("name", "combined_test")),
]


@pytest.mark.parametrize(
    "mutate", [mutation for _, mutation in _COMBINED_REFUSALS], ids=[name for name, _ in _COMBINED_REFUSALS]
)
def test_combined_config_refusals(mutate: Any) -> None:
    document = _combined_document()
    mutate(document)
    with pytest.raises(CombinedPreparationError):
        CombinedConfig.from_mapping(document)


def test_combined_config_missing_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(CombinedPreparationError, match="not found"):
        load_combined_config(tmp_path / "absent.yaml")


# --- Pinned package snapshot -----------------------------------------------------------------------


def test_publication_record_pins_the_package_revision(tmp_path: Path) -> None:
    package = build_synthetic_package(tmp_path / "package")
    unpinned = replace(dataset_config(load_config_document(DEFAULT_CONFIG_PATH)), revision="")
    assert resolve_pinned_revision(unpinned, package) == (PUBLISHED_REVISION, "publication_record")
    revision, source, manifest = snapshot_package(unpinned, package, download=False)
    assert (revision, source) == (PUBLISHED_REVISION, "publication_record")
    assert manifest["dataset_version"] == DATASET_VERSION
    # An explicitly pinned config always wins over the publication record.
    pinned = replace(unpinned, revision="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
    assert resolve_pinned_revision(pinned, package) == (pinned.revision, "config")


def test_unpinned_package_revision_is_refused(tmp_path: Path) -> None:
    package = build_synthetic_package(tmp_path / "package", publication_revision=None)
    config = replace(dataset_config(load_config_document(DEFAULT_CONFIG_PATH)), revision="")
    with pytest.raises(CombinedPreparationError, match=r"dataset\.revision is empty"):
        resolve_pinned_revision(config, package)
    with pytest.raises(CombinedPreparationError, match=r"dataset\.revision is empty"):
        snapshot_package(config, package, download=True)


def test_download_verifies_and_records_the_pinned_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = build_synthetic_package(tmp_path / "source")
    target = tmp_path / "cache" / DATASET_VERSION
    config = replace(
        dataset_config(load_config_document(DEFAULT_CONFIG_PATH)), revision=PUBLISHED_REVISION
    )

    def fake_snapshot_download(**kwargs: Any) -> str:
        assert kwargs["repo_id"] == "SmartWhatt/thai-spatial-unified"
        assert kwargs["repo_type"] == "dataset"
        assert kwargs["revision"] == PUBLISHED_REVISION
        shutil.copytree(source, kwargs["local_dir"], dirs_exist_ok=True)
        return str(kwargs["local_dir"])

    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)
    revision, origin, manifest = snapshot_package(config, target, download=True)
    assert (revision, origin) == (PUBLISHED_REVISION, "config")
    assert manifest["dataset_version"] == DATASET_VERSION
    assert read_snapshot_revision(target) == PUBLISHED_REVISION
    assert snapshot_record_path(target).is_file()


def test_snapshot_record_pins_the_downloaded_revision(tmp_path: Path) -> None:
    package = build_synthetic_package(tmp_path / "package", publication_revision=None)
    config = replace(dataset_config(load_config_document(DEFAULT_CONFIG_PATH)), revision="")
    assert snapshot_record_path(package).name == f"{package.name}.snapshot.json"
    write_snapshot_record(
        package, dataset_version=DATASET_VERSION, repo_id=config.repo_id, revision=PUBLISHED_REVISION
    )
    assert resolve_pinned_revision(config, package) == (PUBLISHED_REVISION, "snapshot_record")


def test_config_pin_wins_and_rejects_a_branch(tmp_path: Path) -> None:
    package = build_synthetic_package(tmp_path / "package")
    config = dataset_config(load_config_document(DEFAULT_CONFIG_PATH))
    pinned = replace(config, revision="abcdef0123456789abcdef0123456789abcdef01")
    assert resolve_pinned_revision(pinned, package) == (pinned.revision, "config")
    branch = replace(config, revision="release-1.0")
    with pytest.raises(CombinedPreparationError, match="not a commit hash"):
        resolve_pinned_revision(branch, package)


def test_stale_snapshot_revision_is_refused(tmp_path: Path) -> None:
    package = build_synthetic_package(tmp_path / "package")
    config = dataset_config(load_config_document(DEFAULT_CONFIG_PATH))
    write_snapshot_record(
        package,
        dataset_version=DATASET_VERSION,
        repo_id=config.repo_id,
        revision="abcdef0123456789abcdef0123456789abcdef01",
    )
    with pytest.raises(CombinedPreparationError, match="was downloaded at revision"):
        snapshot_package(config, package, download=False)


# --- The deterministic set builder -----------------------------------------------------------------


def test_pool_and_eval_sets_are_fixed_and_sealed(tmp_path: Path) -> None:
    fixture = recover_synthetic_package(tmp_path)
    summary = build_sets(fixture, pool_rows=4, eval_per_source=2)
    export = fixture["export"]
    pool_path = export / "rl" / "pool_combined_4.jsonl"
    assert pool_path.is_file()
    assert summary["manifests"] == [
        "preparation.manifest.json",
        "rl/pool_combined_4.manifest.json",
        "eval/combined_val/manifest.json",
        "eval/combined_test/manifest.json",
    ]
    pool = list(read_jsonl(pool_path, QARecord))
    assert len(pool) == 4
    assert summary["counts"]["pool"]["rows"] == 4
    assert summary["counts"]["pool"]["rows_by_source"] == {
        contract.SOURCE_REAL: 1,
        contract.SOURCE_RENDERED: 3,
    }
    recovered_ids = {record.qa_id for record in fixture["qa"]}
    assert {record.qa_id for record in pool} <= recovered_ids
    pool_manifest = json.loads((export / "rl" / "pool_combined_4.manifest.json").read_text(encoding="utf-8"))
    assert pool_manifest["request"]["curriculum"] == "main"
    assert pool_manifest["qa_ids"] == [record.qa_id for record in pool]
    assert pool_manifest["qa_ids_sha256"] == summary["ids_sha256"]["pool_qa"]
    for name in ("images", "qa", "manifest"):
        entry = pool_manifest["records"][name]
        assert entry["sha256"] == sha256_file(export / entry["path"])
    prompt = load_combined_config(DEFAULT_COMBINED_CONFIG)
    prompt_sha = sha256_text(prompt.system_prompt)
    assert pool_manifest["system_prompt"] == {
        "path": "prompts/system_th.txt",
        "sha256": prompt_sha,
        "file_sha256": prompt_sha,
        "prompt_version": "combined_system_th/2",
    }
    prompt_file = export / "prompts" / "system_th.txt"
    assert prompt_file.read_text(encoding="utf-8") == prompt.system_prompt
    assert sha256_file(prompt_file) == pool_manifest["system_prompt"]["file_sha256"]
    for name, expected_rows in (("combined_val", 4), ("combined_test", 4)):
        directory = export / "eval" / name
        qa = list(read_jsonl(directory / "qa.jsonl", QARecord))
        images = list(read_jsonl(directory / "images.jsonl", ImageRecord))
        assert len(qa) == expected_rows
        assert len(images) == len({record.image_id for record in qa})
        document = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        assert document["name"] == name
        assert document["split"] == ("val" if name == "combined_val" else "test")
        assert document["sealed"] is (name == "combined_test")
        assert document["final_only"] is (name == "combined_test")
        assert document["manifest"]["realized"] == {contract.SOURCE_REAL: 2, contract.SOURCE_RENDERED: 2}
        assert len(document["rows"]) == expected_rows
        assert document["system_prompt"]["sha256"] == prompt_sha
        assert document["native_qa_ids"] == {
            row["question_id"]: native_qa_id(row["question_id"]) for row in document["rows"]
        }
        assert {native_qa_id(row["question_id"]) for row in document["rows"]} == {record.qa_id for record in qa}
        assert load_eval_manifest(directory / "manifest.json")["manifest"]["sealed"] is document["sealed"]
        for entry in document["outputs"].values():
            assert entry["sha256"] == sha256_file(export / entry["path"])
    val_groups = {row["scene_group_id"] for row in _eval_rows(export, "combined_val")}
    test_groups = {row["scene_group_id"] for row in _eval_rows(export, "combined_test")}
    assert val_groups and test_groups
    assert not val_groups & test_groups


def _eval_rows(export: Path, name: str) -> list[dict[str, Any]]:
    document = json.loads((export / "eval" / name / "manifest.json").read_text(encoding="utf-8"))
    return document["rows"]


def test_preparation_manifest_hashes_every_artifact(tmp_path: Path) -> None:
    fixture = recover_synthetic_package(tmp_path)
    build_sets(fixture, pool_rows=4, eval_per_source=2)
    export = fixture["export"]
    preparation = json.loads((export / "preparation.manifest.json").read_text(encoding="utf-8"))
    config = dataset_config(load_config_document(DEFAULT_CONFIG_PATH))
    combined = load_combined_config(DEFAULT_COMBINED_CONFIG)
    assert preparation["manifest_version"] == combined_sets.MANIFEST_VERSION
    assert preparation["preparation_version"] == combined_sets.PREPARATION_VERSION
    assert preparation["config_hash"] == configuration_hash(config, combined)
    assert preparation["limit_qa"] is None
    assert preparation["overrides"] == {"pool_rows": 4, "eval_per_source": 2}
    assert preparation["dataset"]["revision"] == PUBLISHED_REVISION
    assert preparation["dataset"]["revision_source"] == "publication_record"
    assert preparation["system_prompt"]["sha256"] == sha256_text(
        load_combined_config(DEFAULT_COMBINED_CONFIG).system_prompt
    )
    assert preparation["config"]["sha256"] == sha256_file(DEFAULT_CONFIG_PATH)
    for artifact in preparation["artifacts"]:
        target = export / artifact["path"]
        assert target.is_file()
        assert artifact["sha256"] == sha256_file(target)
        assert artifact["bytes"] == target.stat().st_size
    assert preparation["images"]["count"] == fixture["recovered"].images
    assert preparation["counts"]["eval"]["combined_val"]["rows"] == 4
    assert preparation["counts"]["eval"]["combined_test"]["sealed"] is True
    assert preparation["counts"]["qa_by_source_split"][contract.SOURCE_REAL] == {
        "train": 2,
        "val": 2,
        "test": 2,
    }
    assert preparation["ids_sha256"]["records_qa"] == fixture["recovered"].manifest["qa_ids_sha256"]


def test_builder_refuses_a_short_pool(tmp_path: Path) -> None:
    fixture = recover_synthetic_package(tmp_path)
    with pytest.raises(CombinedPreparationError, match=r"selected .* requested prompts"):
        build_sets(fixture, pool_rows=10, eval_per_source=2)
    assert not (fixture["export"] / "rl").exists()


def test_builder_refuses_validation_and_test_scene_overlap(tmp_path: Path) -> None:
    fixture = recover_synthetic_package(tmp_path, shared_validation_scene=True)
    with pytest.raises(CombinedPreparationError, match="scene group"):
        build_sets(fixture, pool_rows=1, eval_per_source=2)


def test_read_package_qa_rows_and_native_ids(tmp_path: Path) -> None:
    fixture = recover_synthetic_package(tmp_path)
    assert len(fixture["unified"]) == len(fixture["qa"])
    recovered_ids = {record.qa_id for record in fixture["qa"]}
    for row in fixture["unified"]:
        assert native_qa_id(row["question_id"]) in recovered_ids
