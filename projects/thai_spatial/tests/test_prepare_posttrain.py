"""Preparation-pipeline tests: synthetic frozen package, record recovery, frozen sets and manifests.

The fixtures write a tiny Hub-shaped package to disk (real PNG/JPEG bytes, Parquet tables, a checksum
seal and a committed-shape config), so the whole preparation path runs without the network and proves
the contracts it must keep: schema-valid records, deterministic samples, split isolation, Halo row
validity, and a sealed manifest that names the dataset, config, seed, code revision and exact ids.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from scripts.generate_rollouts import SamplingConfig, policy_stamp
from scripts.prepare_posttrain import main as prepare_main
from thai_spatial.data.export.frozen_qa import derive_qa_id
from thai_spatial.data.export.frozen_selection import (
    allocate_proportional,
    select_main_pool,
    select_stratified,
    stable_rank,
)
from thai_spatial.data.export.halo_offline_grpo import (
    OFFLINE_GRPO_ROW_KEYS,
    validate_offline_grpo_row,
)
from thai_spatial.data.export.halo_rows import ExportError
from thai_spatial.data.export.halo_sft import SFT_ROW_KEYS, build_sft_rows, validate_halo_sft_row
from thai_spatial.data.ingest.errors import IngestError
from thai_spatial.data.ingest.frozen_package import (
    FrozenDatasetConfig,
    load_config_document,
    verify_package,
)
from thai_spatial.data.ingest.posttrain_sets import (
    GRPO_GROUP_SIZE,
    GRPO_OUTPUT,
    HALO_COMPATIBILITY,
    MAIN_POOL_RULE,
    YESNO_LABEL_RE,
    PosttrainTargets,
    build_posttrain_sets,
    is_ill_posed_label,
    natural_type_weights,
    read_text_sft_rows,
    select_answer_set,
    validate_text_sft_row,
)
from thai_spatial.data.ingest.record_recovery import (
    RECONSTRUCTION,
    image_record_from_row,
    qa_record_from_row,
    recover_records,
)
from thai_spatial.evaluation.config import load_eval_config
from thai_spatial.paths import CONFIG_DIR
from thai_spatial.schemas import (
    DifficultyBand,
    Domain,
    ImageRecord,
    QARecord,
    read_jsonl,
)

REVISION = "0123456789abcdef0123456789abcdef01234567"
TIMESTAMP = "2026-12-12T00:00:00Z"
CONFIG_HASH = "deadbeefdeadbeef"
DATASET_VERSION = "test-v1.0.0"
SCHEMA_VERSION = "hero_frozen/1.0"


# --- synthetic frozen package ----------------------------------------------------------------------------


def _image_bytes(index: int, image_format: str) -> bytes:
    """Deterministic image bytes that decode, so each fixture image has a unique content hash."""
    width, height = 8 + index % 4, 6 + index % 3
    color = ((index * 37) % 256, (index * 71) % 256, (index * 113) % 256)
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format=image_format)
    return buffer.getvalue()


def _image_row(
    index: int,
    *,
    domain: Domain,
    source: ImageSourceLike,
    license_id: str,
    decision: str,
    image_format: str = "PNG",
) -> dict:
    """One flat `images` table row shaped exactly like the frozen package's archived columns."""
    data = _image_bytes(index, image_format)
    sha256 = hashlib.sha256(data).hexdigest()
    image_id = "img_" + sha256[:16]
    suffix = "jpg" if image_format == "JPEG" else image_format.lower()
    thai = domain is Domain.THAI_REAL
    license_url = f"https://creativecommons.org/licenses/{license_id}/"
    geo = (
        {
            "schema_version": "image/1.0",
            "country_code": "TH",
            "country": "Thailand",
            "region": None,
            "place_name": None,
            "latitude": 13.75 + index * 0.01,
            "longitude": 100.5,
            "precision_m": None,
            "evidence": ["GPS inside Thailand"],
        }
        if thai
        else {}
    )
    provenance = {
        "schema_version": "image/1.0",
        "retrieved_at": TIMESTAMP,
        "pipeline_version": "test-collector/1.0",
        "config_hash": CONFIG_HASH,
        "source_query": "fixture",
        "modifications": [],
        "source_metadata": {"collector": source.value},
    }
    return {
        "image_id": image_id,
        "sha256": sha256,
        "width": Image.open(io.BytesIO(data)).size[0],
        "height": Image.open(io.BytesIO(data)).size[1],
        "source": source.value,
        "domain": domain.value,
        "source_key": f"{source.value}:{index}",
        "source_url": f"https://example.org/{index}",
        "file_url": f"https://example.org/{index}.{suffix}",
        "license_id": license_id,
        "license_name": f"Test license {license_id}",
        "license_url": license_url,
        "license_decision": decision,
        "attribution_text": f"Test Author {index}, {license_id}, via fixture",
        "author": f"Test Author {index}",
        "credit": None,
        "source_page_url": f"https://example.org/{index}",
        "geo_json": json.dumps(geo, ensure_ascii=False),
        "provenance_json": json.dumps(provenance, ensure_ascii=False),
        "thai_label": "thai" if thai else "not_thai",
        "thai_evidence_json": json.dumps(["GPS inside Thailand"] if thai else []),
        "near_duplicate_group": f"nd_{index:06d}",
        "categories_json": json.dumps(["fixture"]),
        "image": {"bytes": data, "path": f"{image_id}.{suffix}"},
    }


class ImageSourceLike:
    """A stand-in for the schema enum whose `.value` names a collector source."""

    def __init__(self, value: str) -> None:
        self.value = value


def _objects() -> list[dict]:
    """The scene objects every fixture question is built from."""
    return [
        {"id": "o1", "label_th": "ถ้วย", "bbox": [0.1, 0.1, 0.2, 0.2]},
        {"id": "o2", "label_th": "แก้ว", "bbox": [0.3, 0.3, 0.4, 0.4]},
        {"id": "o3", "label_th": "ตะกร้า", "bbox": [0.5, 0.5, 0.6, 0.6]},
    ]


#: Program kind -> the symbolic answer columns a fixture question of that kind carries.
_KIND_ANSWER = {
    "relation": ("direction", json.dumps("left"), None, {}, "ด้านซ้าย"),
    "between": ("label", json.dumps("o3"), "ตะกร้า", {"o3": ["ตะกร้า"]}, "ตะกร้า"),
    "ordering": ("ordered", json.dumps(["o2", "o1"]), None, {"o2": ["แก้ว"], "o1": ["ถ้วย"]}, "แก้ว → ถ้วย"),
    "size": ("boolean", json.dumps(True), None, {}, "ใช่"),
}


def _program(kind: str) -> dict:
    """A deterministic functional program of the requested kind."""
    if kind == "relation":
        return {
            "kind": "relation",
            "axis": "x",
            "subject": "o1",
            "reference": "o2",
            "predicate": "left_of",
            "answer": "left",
        }
    if kind == "between":
        return {"kind": "between", "axis": "x", "anchor_a": "o1", "subject": "o3", "anchor_b": "o2", "answer": "ตะกร้า"}
    if kind == "ordering":
        return {"kind": "ordering", "axis": "y", "objects": ["o2", "o1"], "answer": ["แก้ว", "ถ้วย"]}
    return {"kind": "size", "subject": "o1", "reference": "o2", "answer": "yes"}


def _qa_row(
    image: dict,
    *,
    index: int,
    split: str,
    kind: str,
    band: str,
    eligible: bool = True,
    verification: dict | None = None,
) -> dict:
    """One flat `qa` table row for a fixture image, with a content-derived stable qa_id."""
    symbolic_type, symbolic_value, label_th, surfaces, answer_th = _KIND_ANSWER[kind]
    question_th = f"คำถามข้อ {index}: วัตถุนี้อยู่ที่ใด?"
    verdict = verification or {
        "status": "llm_verified",
        "valid": True,
        "answer_consistent": True,
        "reason": "fixture verdict",
        "verifier": "mistral-large-2512",
    }
    return {
        "qa_id": derive_qa_id(image["image_id"], question_th),
        "image_id": image["image_id"],
        "split": split,
        "question_th": question_th,
        "answer_th": answer_th,
        "symbolic_type": symbolic_type,
        "symbolic_value_json": symbolic_value,
        "symbolic_label_th": label_th,
        "symbolic_legacy": json.dumps(answer_th, ensure_ascii=False),
        "symbolic_surfaces_json": json.dumps(surfaces, ensure_ascii=False),
        "program_json": json.dumps(_program(kind), ensure_ascii=False),
        "program_text": f"{kind} program {index}",
        "objects_json": json.dumps(_objects(), ensure_ascii=False),
        "verification_json": json.dumps(verdict, ensure_ascii=False),
        "structural_difficulty_json": json.dumps(
            {
                "band": band,
                "score": 0.4,
                "object_count": 3,
                "spatial_constraint_count": 1,
                "reference_count": 1,
                "reasoning_operations": ["locate", "compare_x"],
                "axis_count": 1,
            },
            ensure_ascii=False,
        ),
        "reasoning_operations_json": json.dumps(["locate", "compare_x"]),
        "grounding_confidence_mean": 0.9,
        "grounding_confidence_min": 0.8,
        "heuristic_confidence": 0.9,
        "heuristic_confidence_tier": "high",
        "empirical_difficulty": None,
        "contract_status": "ok",
        "contract_reason": "",
        "eligible_for_training": eligible,
        "heuristic_high_confidence": True,
        "elementary_balanced": False,
        "compositional": False,
        "tier_b_ablation": True,
    }


#: (split, kind, band, domain, source, license id, decision) for every fixture question.
_QUESTION_PLAN: tuple[tuple[str, str, str, Domain, str, str, str], ...] = (
    ("train", "relation", "elementary", Domain.THAI_REAL, "wikimedia_commons", "cc-by-4.0", "allow"),
    ("train", "relation", "intermediate", Domain.THAI_REAL, "inaturalist", "cc0-1.0", "allow"),
    ("train", "relation", "intermediate", Domain.THAI_REAL, "wikimedia_commons", "cc-by-sa-4.0", "allow"),
    ("train", "relation", "compositional", Domain.THAI_REAL, "wikimedia_commons", "cc-by-4.0", "allow"),
    ("train", "relation", "elementary", Domain.GENERAL_REAL, "open_images", "cc-by-4.0", "allow"),
    ("train", "relation", "intermediate", Domain.GENERAL_REAL, "open_images", "cc-by-4.0", "allow"),
    ("train", "relation", "intermediate", Domain.GENERAL_REAL, "openverse", "cc-by-4.0", "opt_in"),
    ("train", "relation", "compositional", Domain.GENERAL_REAL, "open_images", "cc-by-4.0", "allow"),
    ("train", "between", "intermediate", Domain.THAI_REAL, "wikimedia_commons", "cc-by-4.0", "allow"),
    ("train", "between", "compositional", Domain.GENERAL_REAL, "open_images", "cc-by-4.0", "allow"),
    ("train", "size", "elementary", Domain.THAI_REAL, "wikimedia_commons", "cc-by-4.0", "allow"),
    ("train", "ordering", "intermediate", Domain.GENERAL_REAL, "open_images", "cc-by-4.0", "allow"),
    ("val", "relation", "intermediate", Domain.THAI_REAL, "wikimedia_commons", "cc-by-4.0", "allow"),
    ("val", "relation", "intermediate", Domain.THAI_REAL, "inaturalist", "cc0-1.0", "allow"),
    ("val", "relation", "elementary", Domain.GENERAL_REAL, "open_images", "cc-by-4.0", "allow"),
    ("val", "between", "compositional", Domain.THAI_REAL, "wikimedia_commons", "cc-by-4.0", "allow"),
    ("val", "ordering", "intermediate", Domain.GENERAL_REAL, "open_images", "cc-by-4.0", "allow"),
    ("val", "size", "elementary", Domain.THAI_REAL, "wikimedia_commons", "cc-by-4.0", "allow"),
    ("test", "relation", "intermediate", Domain.THAI_REAL, "wikimedia_commons", "cc-by-4.0", "allow"),
    ("test", "relation", "intermediate", Domain.GENERAL_REAL, "open_images", "cc-by-4.0", "allow"),
    ("test", "between", "elementary", Domain.THAI_REAL, "wikimedia_commons", "cc-by-4.0", "allow"),
)


#: The system prompt the fixture evaluation config carries; one home, read by training and inference.
FIXTURE_SYSTEM_PROMPT = "คุณเป็นผู้ช่วยวิเคราะห์ภาพและตอบคำถามเชิงพื้นที่เป็นภาษาไทย\n"
FIXTURE_PROMPT_VERSION = "fixture_eval_system_th/1"
DEFAULT_SYSTEM_PROMPT_CONFIG = CONFIG_DIR / "eval" / "eval.yaml"


@dataclass(frozen=True)
class FrozenFixture:
    """A tiny frozen package, its configs and the data/export roots a run uses."""

    package: Path
    config_path: Path
    system_prompt_config: Path
    data_root: Path
    export_dir: Path
    image_rows: list[dict]
    qa_rows: list[dict]
    audit_rows: list[dict]

    @property
    def train_qa_ids(self) -> list[str]:
        return [row["qa_id"] for row in self.qa_rows if row["split"] == "train"]

    @property
    def test_qa_ids(self) -> set[str]:
        return {row["qa_id"] for row in self.qa_rows if row["split"] == "test"}

    @property
    def config(self) -> FrozenDatasetConfig:
        return FrozenDatasetConfig.from_mapping(load_config_document(self.config_path)["dataset"])


def _copy_package(source: Path, target: Path) -> None:
    """Copy the repository files of a package, leaving the local seal and Hub record to be rewritten."""
    for path in source.rglob("*"):
        if not path.is_file() or path.name in ("checksums.json", "hf_api.json"):
            continue
        destination = target / path.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())


def _write_parquet(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path, compression="zstd")


def _write_checksums(package: Path, extra_siblings: list[str]) -> None:
    """Seal every written package file the way the freeze did, and record the Hub file listing."""
    files = []
    (package / "metadata").mkdir(parents=True, exist_ok=True)
    for path in sorted(package.rglob("*")):
        if not path.is_file() or path.name == "checksums.json" or path.name == "hf_api.json":
            continue
        files.append(
            {
                "path": path.relative_to(package).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    (package / "metadata" / "checksums.json").write_text(json.dumps({"files": files}), encoding="utf-8")
    siblings = sorted([entry["path"] for entry in files] + extra_siblings + ["metadata/checksums.json"])
    (package / "metadata" / "hf_api.json").write_text(
        json.dumps(
            {
                "repo_id": "SmartWhatt/test-frozen",
                "revision": REVISION,
                "sha": REVISION,
                "private": True,
                "last_modified": "2026-12-12T00:00:00Z",
                "siblings": siblings,
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture
def frozen(tmp_path: Path) -> FrozenFixture:
    """Build the synthetic frozen package at the cache path the CLI resolves, and the config describing it."""
    package = tmp_path / "data" / "cache" / "hf" / f"SmartWhatt--test-frozen@{REVISION}"
    image_rows: list[dict] = []
    qa_rows: list[dict] = []
    for index, (split, kind, band, domain, source_name, license_id, decision) in enumerate(_QUESTION_PLAN):
        image_format = "JPEG" if index % 7 == 6 else "PNG"
        image = _image_row(
            index,
            domain=domain,
            source=ImageSourceLike(source_name),
            license_id=license_id,
            decision=decision,
            image_format=image_format,
        )
        image_rows.append(image)
        qa_rows.append(_qa_row(image, index=index, split=split, kind=kind, band=band))
    extra = _image_row(
        len(_QUESTION_PLAN),
        domain=Domain.THAI_REAL,
        source=ImageSourceLike("wikimedia_commons"),
        license_id="cc-by-4.0",
        decision="allow",
    )
    image_rows.append(extra)
    audit_rows = [{"qa_id": "qa_" + "0" * 16, "image_id": extra["image_id"], "split": "train"}]
    shards = 2
    shard_count = (len(image_rows) + shards - 1) // shards
    for shard in range(shard_count):
        _write_parquet(
            package / "images" / f"train-{shard:05d}-of-{shard_count:05d}.parquet",
            image_rows[shard * shards : (shard + 1) * shards],
        )
    _write_parquet(package / "qa" / "train-00000-of-00001.parquet", qa_rows)
    _write_parquet(package / "audit" / "excluded_symbolic_invalid.parquet", audit_rows)
    _write_checksums(package, extra_siblings=[".gitattributes"])
    splits = {"train": 0, "val": 0, "test": 0}
    for row in qa_rows:
        splits[row["split"]] += 1
    config = {
        "dataset": {
            "repo_id": "SmartWhatt/test-frozen",
            "revision": REVISION,
            "dataset_version": DATASET_VERSION,
            "schema_version": SCHEMA_VERSION,
            "private": True,
            "endpoint": "https://huggingface.co",
            "request_timeout_seconds": 30.0,
            "download_retries": 1,
            "images": len(image_rows),
            "qa": len(qa_rows),
            "audit": len(audit_rows),
            "image_shards": shard_count,
            "splits": splits,
            "raw_cache": "cache/hf",
            "records": "records",
            "images_dir": "images",
            "manifests": "manifests",
        },
        "posttrain": {
            "seed": 7,
            "exclude_yesno_label": True,
            "sft": {"rows": 10, "include_all_types": ["ordered", "boolean", "label"], "fill_type": "direction"},
            "eval": {
                "name": "valtest",
                "rows": 5,
                "include_all_types": ["label", "ordered", "boolean"],
                "fill_type": "direction",
            },
            "rl_pool": {"rows": 10, "main_rows": 4},
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    eval_config = tmp_path / "eval.yaml"
    eval_config.write_text(
        json.dumps({"system_prompt": FIXTURE_SYSTEM_PROMPT, "prompt_version": FIXTURE_PROMPT_VERSION}),
        encoding="utf-8",
    )
    return FrozenFixture(
        package=package,
        config_path=config_path,
        system_prompt_config=eval_config,
        data_root=tmp_path / "data",
        export_dir=tmp_path / "data" / "exports" / "posttrain-v1",
        image_rows=image_rows,
        qa_rows=qa_rows,
        audit_rows=audit_rows,
    )


def _dataset_block(fixture: FrozenFixture) -> dict:
    verified = verify_package(fixture.config, fixture.package)
    return {
        "repo_id": fixture.config.repo_id,
        "revision": fixture.config.revision,
        "dataset_version": fixture.config.dataset_version,
        "schema_version": fixture.config.schema_version,
        "private": fixture.config.private,
        "api": verified["api"],
        "files": verified["files"],
    }


def _recover(fixture: FrozenFixture):
    fixture.data_root.mkdir(parents=True, exist_ok=True)
    return recover_records(
        fixture.config,
        fixture.package,
        fixture.data_root,
        dataset=_dataset_block(fixture),
        config_hash=CONFIG_HASH,
    )


def _targets(fixture: FrozenFixture) -> PosttrainTargets:
    return PosttrainTargets.from_mapping(load_config_document(fixture.config_path)["posttrain"])


def _jsonl_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _tree(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


# --- image record recovery -------------------------------------------------------------------------------


def test_image_record_recovery_preserves_every_archived_field(frozen: FrozenFixture) -> None:
    """A flat image row becomes a schema-valid ImageRecord with license, attribution, geo and provenance."""
    row = next(item for item in frozen.image_rows if item["license_decision"] == "opt_in")
    record = image_record_from_row(row, data_root=frozen.data_root, images_dir="images")
    assert isinstance(record, ImageRecord)
    assert record.license.decision.value == "opt_in"
    assert record.license.verified is True
    assert record.license.verification_method.value == "aggregator"
    assert record.license.verified_at == TIMESTAMP, "the retrieved_at time is the documented reconstruction"
    assert "aggregator metadata" in record.license.decision_reason
    assert record.attribution.source_page_url == row["source_page_url"]
    assert record.geo is None, "an all-null geo block stays an absent geo record"
    assert record.provenance.retrieved_at == TIMESTAMP
    assert record.content.format == "JPEG"
    assert record.content.storage_path == f"images/{record.content.sha256}.jpg"
    assert (frozen.data_root / record.content.storage_path).read_bytes() == row["image"]["bytes"]
    assert record.status.value == "accepted"
    assert record.near_duplicate_group == row["near_duplicate_group"]
    assert record.to_dict() == ImageRecord.from_dict(record.to_dict()).to_dict()


def test_image_record_recovery_accepts_a_share_alike_claim_and_a_general_image(frozen: FrozenFixture) -> None:
    """A trusted CC BY-SA claim reconstructs as allowed, and an all-null geo block stays absent."""
    share_alike = next(item for item in frozen.image_rows if item["license_id"] == "cc-by-sa-4.0")
    record = image_record_from_row(share_alike, data_root=frozen.data_root, images_dir="images")
    assert record.license.share_alike is True
    assert record.license.commercial_ok is True
    assert "share-alike opt-in" in record.license.decision_reason
    thai = next(item for item in frozen.image_rows if item["domain"] == "thai_real")
    thai_record = image_record_from_row(thai, data_root=frozen.data_root, images_dir="images")
    assert thai_record.geo is not None and thai_record.geo.country_code == "TH"
    assert thai_record.thai_relevance is not None and thai_record.thai_relevance.label == "thai"
    general = next(item for item in frozen.image_rows if item["domain"] == "general_real")
    general_record = image_record_from_row(general, data_root=frozen.data_root, images_dir="images")
    assert general_record.geo is None
    assert general_record.thai_relevance is not None and general_record.thai_relevance.label == "not_thai"


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("sha256", "f" * 64, "hash to"),
        ("width", 999, "records 999x"),
        ("image", {"bytes": b"not-an-image", "path": "img_x.png"}, "do not decode"),
        ("license_decision", "deny", "committed policy"),
    ],
)
def test_image_record_recovery_refuses_rows_that_disagree_with_the_bytes(
    frozen: FrozenFixture, column: str, value: object, message: str
) -> None:
    """A recorded hash, dimension, payload or license decision the bytes cannot back stops the ingest."""
    row = dict(frozen.image_rows[0])
    if column == "image":
        row["image"] = {"bytes": value["bytes"], "path": "img_" + row["image_id"] + ".png"}
    else:
        row[column] = value
    with pytest.raises(IngestError, match=message):
        image_record_from_row(row, data_root=frozen.data_root, images_dir="images")


def test_image_record_recovery_repairs_a_mislabelled_original_name(frozen: FrozenFixture) -> None:
    """The bytes are authoritative for the format: a stale stored suffix is repaired and reported."""
    row = json.loads(json.dumps({key: value for key, value in frozen.image_rows[0].items() if key != "image"}))
    row["image"] = {"bytes": frozen.image_rows[0]["image"]["bytes"], "path": frozen.image_rows[0]["image_id"] + ".jpg"}
    repairs: list[dict] = []
    record = image_record_from_row(row, data_root=frozen.data_root, images_dir="images", repairs=repairs)
    assert record.content.format == "PNG"
    assert record.content.storage_path.endswith(".png")
    assert repairs == [
        {
            "image_id": record.image_id,
            "original_name": row["image"]["path"],
            "recorded_format": "JPEG",
            "decoded_format": "PNG",
        }
    ]


def test_image_record_recovery_refuses_an_id_that_is_not_the_content_id(frozen: FrozenFixture) -> None:
    """The image id is content-addressed; a mismatched id means the package's ids and bytes disagree."""
    row = dict(frozen.image_rows[0])
    row["image_id"] = "img_" + "1" * 16
    with pytest.raises(IngestError, match="content-addressed"):
        image_record_from_row(row, data_root=frozen.data_root, images_dir="images")


# --- QA record recovery ----------------------------------------------------------------------------------


def _recovered_image(frozen: FrozenFixture, row: dict) -> ImageRecord:
    return image_record_from_row(row, data_root=frozen.data_root, images_dir="images")


def test_qa_record_recovery_maps_task_type_difficulty_and_verification(frozen: FrozenFixture) -> None:
    """A flat QA row becomes a schema-valid QARecord with the derived task type and three-axis difficulty."""
    image_row = frozen.image_rows[0]
    qa_row = next(row for row in frozen.qa_rows if row["image_id"] == image_row["image_id"])
    record = qa_record_from_row(qa_row, image=_recovered_image(frozen, image_row))
    assert isinstance(record, QARecord)
    assert record.task_type.value == "relative_position"
    assert record.difficulty.band is DifficultyBand.EASY
    assert record.difficulty.overall == pytest.approx(0.4)
    assert record.verification.status.value == "verified"
    assert record.verification.verifier.value == "llm"
    assert [check.name for check in record.verification.checks] == ["llm_valid", "llm_answer_consistent"]
    assert record.generation.method == "vlm_first"
    assert record.generation.generator_version == "hybrid-mistral-batch-frozen/1"
    assert record.reasoning_th is None, "train rows are answer-only"
    assert record.reference_frame.value == "image"
    assert record.required_objects == ["o1", "o2", "o3"]
    assert record.qa_id == derive_qa_id(record.image_id, record.question_th)


@pytest.mark.parametrize(
    ("kind", "task_type", "answer_type"),
    [
        ("relation", "relative_position", "direction"),
        ("between", "multi_hop", "label"),
        ("ordering", "depth_order", "ordered"),
        ("size", "comparison", "boolean"),
    ],
)
def test_qa_record_recovery_derives_the_task_type_from_the_program(
    frozen: FrozenFixture, kind: str, task_type: str, answer_type: str
) -> None:
    """Every program kind maps to its schema task type, and the symbolic answer survives the rebuild."""
    image_row = frozen.image_rows[0]
    row = _qa_row(image_row, index=99, split="train", kind=kind, band="intermediate")
    record = qa_record_from_row(row, image=_recovered_image(frozen, image_row))
    assert record.task_type.value == task_type
    assert record.answer_symbolic.type.value == answer_type
    assert record.program
    surface_keys = set(record.symbolic_surfaces)
    if answer_type == "label":
        assert record.answer_symbolic.label_th == "ตะกร้า"
        assert surface_keys == {"o3"}
    if answer_type == "ordered":
        assert record.answer_symbolic.value == ["o2", "o1"]
        assert surface_keys == {"o2", "o1"}


def test_qa_record_recovery_gives_a_val_row_the_recorded_template_trace(frozen: FrozenFixture) -> None:
    """Val/test records need a non-null trace; the rebuilt one is the freeze's program template, not invented."""
    image_row = frozen.image_rows[0]
    row = _qa_row(image_row, index=98, split="val", kind="ordering", band="compositional")
    record = qa_record_from_row(row, image=_recovered_image(frozen, image_row))
    assert record.reasoning_th
    assert "เรียงตามตำแหน่งในภาพได้" in record.reasoning_th
    assert record.difficulty.band is DifficultyBand.HARD


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"qa_id": "qa_" + "9" * 16}, "content-derived id"),
        ({"symbolic_type": "mystery"}, "answer type"),
        ({"program_json": json.dumps({"kind": "mystery"})}, "program kind"),
        ({"verification_json": json.dumps({"status": "human"})}, "verification status"),
    ],
)
def test_qa_record_recovery_refuses_a_row_it_cannot_rebuild(
    frozen: FrozenFixture, mutation: dict, message: str
) -> None:
    """An unknown id, answer type, program kind or verifier status stops the ingest instead of being guessed."""
    image_row = frozen.image_rows[0]
    row = _qa_row(image_row, index=97, split="train", kind="relation", band="elementary")
    row.update(mutation)
    with pytest.raises(IngestError, match=message):
        qa_record_from_row(row, image=_recovered_image(frozen, image_row))


# --- ingest driver ---------------------------------------------------------------------------------------


def test_recover_records_writes_validated_jsonl_and_the_ingest_manifest(frozen: FrozenFixture) -> None:
    """The ingest writes one round-trippable record file per type, extracts every image and seals a manifest."""
    recovered = _recover(frozen)
    assert len(recovered.images) == len(frozen.image_rows)
    assert len(recovered.qa) == len(frozen.qa_rows)
    records_dir = frozen.data_root / "records"
    images = list(read_jsonl(records_dir / "images.jsonl", ImageRecord))
    qa = list(read_jsonl(records_dir / "qa.jsonl", QARecord))
    assert len(images) == len(frozen.image_rows)
    assert len(qa) == len(frozen.qa_rows)
    assert all((frozen.data_root / image.content.storage_path).is_file() for image in images)
    manifest = json.loads((frozen.data_root / "manifests" / "ingest_manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"]["revision"] == REVISION
    assert manifest["dataset"]["files"] and all(entry["verified"] for entry in manifest["dataset"]["files"])
    assert manifest["counts"]["images"] == len(frozen.image_rows)
    assert manifest["counts"]["qa"] == len(frozen.qa_rows)
    assert manifest["counts"]["images_without_qa"] == 1
    assert manifest["counts"]["qa_by_split"] == {"test": 3, "train": 12, "val": 6}
    assert manifest["qa"]["by_task_type"] == {
        "comparison": 2,
        "depth_order": 2,
        "multi_hop": 4,
        "relative_position": 13,
    }
    assert manifest["excluded"]["audit"]["count"] == 1
    assert manifest["repairs"]["image_format"] == {"count": 0, "entries": []}
    assert manifest["reconstruction"] == RECONSTRUCTION
    assert manifest["code"]["git_sha"] is None or len(manifest["code"]["git_sha"]) == 40


def test_recover_records_refuses_a_group_that_straddles_splits(frozen: FrozenFixture, tmp_path: Path) -> None:
    """A near-duplicate group in two splits would leak training into validation, so the ingest refuses it."""
    leaky_rows = [dict(row) for row in frozen.qa_rows]
    train_row = next(row for row in leaky_rows if row["split"] == "train")
    val_row = next(row for row in leaky_rows if row["split"] == "val")
    image_rows = [dict(row) for row in frozen.image_rows]
    leaked_group = image_rows[0]["near_duplicate_group"]
    image_id = val_row["image_id"]
    for image in image_rows:
        if image["image_id"] == image_id:
            image["near_duplicate_group"] = leaked_group
    del train_row
    package = tmp_path / "leaky"
    _copy_package(frozen.package, package)
    shutil.rmtree(package / "images")
    _write_parquet(package / "images" / "train-00000-of-00001.parquet", image_rows)
    _write_checksums(package, extra_siblings=[".gitattributes"])
    config_path = tmp_path / "leaky.yaml"
    document = json.loads(frozen.config_path.read_text(encoding="utf-8"))
    document["dataset"]["image_shards"] = 1
    config_path.write_text(json.dumps(document), encoding="utf-8")
    fixture = FrozenFixture(
        package=package,
        config_path=config_path,
        system_prompt_config=frozen.system_prompt_config,
        data_root=tmp_path / "data",
        export_dir=tmp_path / "export",
        image_rows=image_rows,
        qa_rows=leaky_rows,
        audit_rows=frozen.audit_rows,
    )
    with pytest.raises(IngestError, match="more than one split"):
        _recover(fixture)


def test_recover_records_excludes_ineligible_and_verifier_rejected_rows(
    frozen: FrozenFixture, tmp_path: Path
) -> None:
    """Rows that may not train are excluded and counted, while the table's split counts still verify."""
    package = tmp_path / "filtered"
    qa_rows = [dict(row) for row in frozen.qa_rows]
    ineligible = next(row for row in qa_rows if row["split"] == "train")
    ineligible["eligible_for_training"] = False
    rejected = next(row for row in qa_rows if row["split"] == "val")
    rejected["verification_json"] = json.dumps(
        {"status": "llm_verified", "valid": False, "answer_consistent": False, "reason": "no", "verifier": "x"}
    )
    _copy_package(frozen.package, package)
    _write_parquet(package / "qa" / "train-00000-of-00001.parquet", qa_rows)
    _write_checksums(package, extra_siblings=[".gitattributes"])
    fixture = FrozenFixture(
        package=package,
        config_path=frozen.config_path,
        system_prompt_config=frozen.system_prompt_config,
        data_root=tmp_path / "data",
        export_dir=tmp_path / "export",
        image_rows=frozen.image_rows,
        qa_rows=qa_rows,
        audit_rows=frozen.audit_rows,
    )
    recovered = _recover(fixture)
    assert len(recovered.qa) == len(frozen.qa_rows) - 2
    assert recovered.manifest["excluded"]["ineligible"]["qa_ids"] == [ineligible["qa_id"]]
    assert recovered.manifest["excluded"]["verifier_rejected"]["qa_ids"] == [rejected["qa_id"]]
    assert recovered.manifest["counts"]["qa_excluded"] == 2


# --- deterministic selection -----------------------------------------------------------------------------


def test_allocate_proportional_is_exact_and_deterministic() -> None:
    """The allocation sums to the target, never exceeds a stratum, and represents every non-empty one."""
    allocation = allocate_proportional({"c": 2, "a": 5, "b": 3}, 6)
    assert allocation == {"a": 3, "b": 2, "c": 1}
    assert sum(allocation.values()) == 6
    assert allocate_proportional({"a": 4, "b": 4}, 0) == {"a": 0, "b": 0}
    with pytest.raises(ValueError, match="cannot allocate"):
        allocate_proportional({"a": 1}, 2)
    with pytest.raises(ValueError, match="negative"):
        allocate_proportional({"a": 1}, -1)


def test_select_stratified_is_independent_of_input_order() -> None:
    """Ranking is a hash of the row id, so a shuffled candidate list selects the same rows."""
    rows = [{"id": f"row-{index:03d}", "stratum": "a" if index % 2 else "b"} for index in range(40)]
    allocation = {"a": 4, "b": 3}
    first = select_stratified(
        rows, stratum=lambda row: row["stratum"], allocation=allocation, seed=11, key=lambda row: row["id"]
    )
    second = select_stratified(
        list(reversed(rows)),
        stratum=lambda row: row["stratum"],
        allocation=allocation,
        seed=11,
        key=lambda row: row["id"],
    )
    assert [row["id"] for row in first] == [row["id"] for row in second]
    assert len(first) == 7
    assert [row["id"] for row in first] == sorted(row["id"] for row in first)
    assert stable_rank(11, "row-000") == stable_rank(11, "row-000") != stable_rank(12, "row-000")
    with pytest.raises(ValueError, match="holds only"):
        select_stratified(
            rows, stratum=lambda row: row["stratum"], allocation={"a": 99}, seed=0, key=lambda row: row["id"]
        )


def test_select_main_pool_needs_every_measured_rate_and_prefers_learning_signal() -> None:
    """The documented hook takes the rows closest to a 50% empirical success rate and refuses gaps."""
    pool = [{"qa_id": f"qa_{index:016x}"} for index in range(6)]
    rates = {f"qa_{index:016x}": rate for index, rate in zip(range(6), (0.0, 0.9, 0.5, 0.4, 1.0, 0.55), strict=True)}
    selected = select_main_pool(pool, rates, rows=3, seed=3, key=lambda row: row["qa_id"])
    assert {row["qa_id"] for row in selected} == {f"qa_{2:016x}", f"qa_{3:016x}", f"qa_{5:016x}"}
    del rates[f"qa_{5:016x}"]
    with pytest.raises(ValueError, match="missing"):
        select_main_pool(pool, rates, rows=3, seed=3, key=lambda row: row["qa_id"])


def test_targets_refuse_unknown_keys_and_double_counted_types() -> None:
    """The frozen targets are a closed contract; a typo or a duplicated type would silently change the mix."""
    mapping = {
        "seed": 1,
        "sft": {"rows": 10, "include_all_types": ["label"], "fill_type": "direction"},
        "eval": {"name": "val500", "rows": 5, "include_all_types": ["label"], "fill_type": "direction"},
        "rl_pool": {"rows": 10, "main_rows": 4},
    }
    assert PosttrainTargets.from_mapping(mapping).sft_rows == 10
    with pytest.raises(IngestError, match="unknown key"):
        PosttrainTargets.from_mapping({**mapping, "extra": 1})
    with pytest.raises(IngestError, match="double counted"):
        PosttrainTargets.from_mapping(
            {
                **mapping,
                "sft": {"rows": 10, "include_all_types": ["label", "direction"], "fill_type": "direction"},
            }
        )


def test_select_answer_set_takes_all_rare_types_then_fills_by_stratum(frozen: FrozenFixture) -> None:
    """The frozen mix is all rare-type questions plus a band-by-domain stratified direction fill."""
    recovered = _recover(frozen)
    selected = select_answer_set(
        recovered.qa,
        split="train",
        rows=10,
        include_all_types=("ordered", "boolean", "label"),
        fill_type="direction",
        seed=7,
    )
    assert len(selected.qa) == 10
    assert selected.actual_by_type == {"boolean": 1, "direction": 6, "label": 2, "ordered": 1}
    assert selected.targets_met is True
    assert set(selected.fill_strata) == {
        "easy/general_real",
        "easy/thai_real",
        "hard/general_real",
        "hard/thai_real",
        "medium/general_real",
        "medium/thai_real",
    }
    assert all(count == 1 for count in selected.fill_strata.values())


# --- frozen post-training sets ---------------------------------------------------------------------------


def _prompt(fixture: FrozenFixture) -> tuple[str, str, str]:
    config = load_eval_config(fixture.system_prompt_config)
    return config.system_prompt, config.prompt_version, str(fixture.system_prompt_config)


def _build(fixture: FrozenFixture, **kwargs) -> dict:
    recovered = _recover(fixture)
    system_prompt, prompt_version, prompt_source = _prompt(fixture)
    return build_posttrain_sets(
        recovered.images,
        recovered.qa,
        data_root=fixture.data_root,
        export_dir=fixture.export_dir,
        targets=_targets(fixture),
        dataset=_dataset_block(fixture),
        config_hash=CONFIG_HASH,
        system_prompt=system_prompt,
        prompt_version=prompt_version,
        prompt_source=prompt_source,
        **kwargs,
    )


def test_build_sets_writes_exact_frozen_counts_and_valid_halo_rows(frozen: FrozenFixture) -> None:
    """Every frozen set holds its requested size, and every emitted Halo row passes the project validator."""
    summary = _build(frozen)
    assert summary["counts"]["sft_train"] == 10
    assert summary["counts"]["eval"] == 5
    assert summary["counts"]["rl_pool"] == 10
    rows = _jsonl_rows(frozen.export_dir / "sft" / "train.jsonl")
    assert len(rows) == 10
    for row in rows:
        validate_halo_sft_row(row)
        assert set(row) == SFT_ROW_KEYS
        assert Path(row["images"][0]).is_file()
        assert row["messages"][0] == {"role": "system", "content": FIXTURE_SYSTEM_PROMPT}
    assert {row["domain"] for row in rows} <= {"thai_real", "general_real"}
    evaluation = list(read_jsonl(frozen.export_dir / "eval" / "valtest" / "qa.jsonl", QARecord))
    images = list(read_jsonl(frozen.export_dir / "eval" / "valtest" / "images.jsonl", ImageRecord))
    assert len(evaluation) == 5
    assert {record.image_id for record in evaluation} == {image.image_id for image in images}
    assert all(record.split == "val" for record in evaluation)
    assert {record.qa_id for record in evaluation} <= {row["qa_id"] for row in frozen.qa_rows if row["split"] == "val"}
    pool = list(read_jsonl(frozen.export_dir / "rl" / "pool_10.jsonl", QARecord))
    assert len(pool) == 10
    assert all(record.split == "train" for record in pool)
    assert {record.answer_symbolic.type.value for record in pool} == {"direction", "label", "ordered", "boolean"}
    assert {record.difficulty.band.value for record in pool} == {"easy", "medium", "hard"}


def test_build_sets_opens_every_row_with_the_evaluation_prompt(frozen: FrozenFixture) -> None:
    """Training and inference share one prompt: every row opens with the eval config's system turn."""
    _build(frozen)
    train = _jsonl_rows(frozen.export_dir / "sft" / "train.jsonl")
    assert all(row["messages"][0] == {"role": "system", "content": FIXTURE_SYSTEM_PROMPT} for row in train)
    assert all(row["messages"][1]["role"] == "user" for row in train)
    assert all(row["messages"][2]["role"] == "assistant" for row in train)
    manifest = json.loads((frozen.export_dir / "sft" / "train.manifest.json").read_text(encoding="utf-8"))
    expected_hash = hashlib.sha256(FIXTURE_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    assert manifest["system_prompt"] == {
        "sha256": expected_hash,
        "prompt_version": FIXTURE_PROMPT_VERSION,
        "source": str(frozen.system_prompt_config),
    }


def test_halo_sft_validator_accepts_a_system_turn_and_refuses_an_empty_one(frozen: FrozenFixture) -> None:
    """A row may open with one non-empty system turn; a blank one would train an empty instruction."""
    image = _recovered_image(frozen, frozen.image_rows[0])
    qa_row = next(row for row in frozen.qa_rows if row["image_id"] == frozen.image_rows[0]["image_id"])
    record = qa_record_from_row(qa_row, image=image)
    rows = build_sft_rows([image], [record], data_root=frozen.data_root, system_prompt="คำสั่งระบบ")
    assert [message["role"] for message in rows[0]["messages"]] == ["system", "user", "assistant"]
    validate_halo_sft_row(rows[0])
    with pytest.raises(ExportError, match="system"):
        build_sft_rows([image], [record], data_root=frozen.data_root, system_prompt="  ")
    broken = json.loads(json.dumps(rows[0]))
    broken["messages"][0]["content"] = ""
    with pytest.raises(ExportError, match="system"):
        validate_halo_sft_row(broken)


def test_prepare_manifest_lists_the_halo_input_paths(frozen: FrozenFixture) -> None:
    """The prepare manifest names the exact export-relative paths the training and eval runs read."""
    _build(frozen)
    prepare = json.loads((frozen.export_dir / "manifests" / "prepare_manifest.json").read_text(encoding="utf-8"))
    assert prepare["halo_inputs"]["sft_train"] == "sft/train.jsonl"
    assert prepare["halo_inputs"]["sft_mixed_train"] == "sft/mixed_train.jsonl"
    assert prepare["halo_inputs"]["eval_qa"] == "eval/valtest/qa.jsonl"
    assert prepare["halo_inputs"]["eval_images"] == "eval/valtest/images.jsonl"
    assert prepare["halo_inputs"]["rl_pool"] == "rl/pool_10.jsonl"
    assert prepare["halo_inputs"]["records_images"] == "records/images.jsonl"
    assert prepare["halo_inputs"]["records_qa"] == "records/qa.jsonl"
    assert "data-root-relative" in prepare["halo_inputs"]["records_image_storage_paths"]
    assert prepare["halo_compatibility"] == HALO_COMPATIBILITY
    for source, path in (
        ("sft", prepare["halo_inputs"]["sft_train"]),
        ("eval", prepare["halo_inputs"]["eval_qa"]),
        ("rl", prepare["halo_inputs"]["rl_pool"]),
    ):
        assert (frozen.export_dir / path).is_file(), (source, path)


def test_records_keep_data_root_relative_image_paths(frozen: FrozenFixture) -> None:
    """Records store data-root-relative storage paths, so one record tree serves every --data-root mount."""
    recovered = _recover(frozen)
    for image in recovered.images:
        assert not Path(image.content.storage_path).is_absolute()
        assert (frozen.data_root / image.content.storage_path).is_file()


def test_build_sets_never_leak_test_questions_or_groups(frozen: FrozenFixture) -> None:
    """No test-split question reaches train or the validation set, and no group is shared by both."""
    _build(frozen)
    train_ids = {row["qa_id"] for row in _jsonl_rows(frozen.export_dir / "sft" / "train.jsonl")}
    eval_ids = {record.qa_id for record in read_jsonl(frozen.export_dir / "eval" / "valtest" / "qa.jsonl", QARecord)}
    pool_ids = {record.qa_id for record in read_jsonl(frozen.export_dir / "rl" / "pool_10.jsonl", QARecord)}
    assert not (train_ids & frozen.test_qa_ids)
    assert not (eval_ids & frozen.test_qa_ids)
    assert not (pool_ids & frozen.test_qa_ids)
    images = {
        image.image_id: image for image in read_jsonl(frozen.data_root / "records" / "images.jsonl", ImageRecord)
    }
    train_groups = {
        images[row["image_id"]].near_duplicate_group
        for row in _jsonl_rows(frozen.export_dir / "sft" / "train.jsonl")
    }
    evaluation = list(read_jsonl(frozen.export_dir / "eval" / "valtest" / "qa.jsonl", QARecord))
    eval_groups = {images[record.image_id].near_duplicate_group for record in evaluation}
    assert not (train_groups & eval_groups)


def test_build_sets_is_byte_deterministic(frozen: FrozenFixture, tmp_path: Path) -> None:
    """Two builds over the same records produce byte-identical artifacts, manifests included."""
    first = _build(frozen)
    second_export = tmp_path / "data" / "exports" / "second"
    recovered = _recover(frozen)
    system_prompt, prompt_version, prompt_source = _prompt(frozen)
    second = build_posttrain_sets(
        recovered.images,
        recovered.qa,
        data_root=frozen.data_root,
        export_dir=second_export,
        targets=_targets(frozen),
        dataset=_dataset_block(frozen),
        config_hash=CONFIG_HASH,
        system_prompt=system_prompt,
        prompt_version=prompt_version,
        prompt_source=prompt_source,
    )
    assert first["counts"] == second["counts"]
    assert _tree(frozen.export_dir) == _tree(second_export)


def test_eval_manifest_records_natural_type_weights_and_population(frozen: FrozenFixture) -> None:
    """The validation manifest carries the weights that turn the balanced sample back into the val mix."""
    _build(frozen)
    manifest = json.loads((frozen.export_dir / "eval" / "valtest" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["population"]["split"] == "val"
    assert manifest["population"]["qa"] == 6
    assert manifest["population"]["by_type"] == {"boolean": 1, "direction": 3, "label": 1, "ordered": 1}
    weights = manifest["natural_type_weights"]
    assert weights["direction"]["population"] == 3 and weights["direction"]["sample"] == 2
    assert weights["direction"]["weight"] == pytest.approx(round((3 / 6) / (2 / 5), 6))
    assert weights["label"]["weight"] == pytest.approx(round((1 / 6) / (1 / 5), 6))
    assert sum(entry["sample"] for entry in weights.values()) == 5
    assert manifest["qa_ids"] == [record.qa_id for record in read_jsonl(
        frozen.export_dir / "eval" / "valtest" / "qa.jsonl", QARecord
    )]


def test_natural_type_weights_refuse_an_empty_side() -> None:
    """A weight table without a population or a sample has no meaning and is refused."""
    with pytest.raises(IngestError, match="non-empty"):
        natural_type_weights([], [])


def test_rl_pool_manifest_documents_the_not_frozen_main_pool_hook(frozen: FrozenFixture) -> None:
    """The pool manifest records the strata, ids and the documented empirical-difficulty selection hook."""
    _build(frozen)
    manifest = json.loads((frozen.export_dir / "rl" / "pool_10.manifest.json").read_text(encoding="utf-8"))
    assert manifest["main_pool"]["status"] == "not_frozen"
    assert manifest["main_pool"]["rows"] == 4
    assert manifest["main_pool"]["rule"] == MAIN_POOL_RULE
    assert manifest["main_pool"]["hook"] == "thai_spatial.data.export.frozen_selection.select_main_pool"
    assert manifest["ordering"] == "qa_id ascending"
    assert sum(manifest["selection"]["strata"].values()) == 10
    assert len(manifest["qa_ids"]) == 10
    assert manifest["qa_ids"] == sorted(manifest["qa_ids"])


def test_every_output_manifest_names_the_dataset_config_seed_code_and_ids(frozen: FrozenFixture) -> None:
    """Each manifest is sealed: dataset revision and file hashes, config hash, seed, code revision and ids."""
    _build(frozen)
    manifests = [
        "sft/train.manifest.json",
        "eval/valtest/manifest.json",
        "rl/pool_10.manifest.json",
        "sft/mixed_train.manifest.json",
        "manifests/prepare_manifest.json",
    ]
    for relative in manifests:
        manifest = json.loads((frozen.export_dir / relative).read_text(encoding="utf-8"))
        assert manifest["manifest_version"] == 1
        assert manifest["dataset"]["repo_id"] == "SmartWhatt/test-frozen"
        assert manifest["dataset"]["revision"] == REVISION
        assert manifest["dataset"]["files"]
        assert all({"path", "sha256", "bytes"} <= set(entry) for entry in manifest["dataset"]["files"])
        assert manifest["config_hash"] == CONFIG_HASH
        assert manifest["seed"] == 7
        assert manifest["code"]["git_sha"] is None or len(manifest["code"]["git_sha"]) == 40
        assert manifest["system_prompt"]["prompt_version"] == FIXTURE_PROMPT_VERSION
        assert manifest["system_prompt"]["sha256"] == hashlib.sha256(FIXTURE_SYSTEM_PROMPT.encode()).hexdigest()
    prepare = json.loads((frozen.export_dir / "manifests" / "prepare_manifest.json").read_text(encoding="utf-8"))
    artifacts = {entry["path"] for entry in prepare["artifacts"]}
    assert {
        "sft/train.jsonl",
        "eval/valtest/qa.jsonl",
        "eval/valtest/images.jsonl",
        "rl/pool_10.jsonl",
        "sft/mixed_train.jsonl",
        "sft/train.manifest.json",
        "eval/valtest/manifest.json",
        "rl/pool_10.manifest.json",
        "sft/mixed_train.manifest.json",
    } <= artifacts


# --- mixed training file ---------------------------------------------------------------------------------


def _reasoning_row(index: int) -> dict:
    return {
        "messages": [
            {"role": "user", "content": f"จงตอบคำถามข้อ {index}"},
            {
                "role": "assistant",
                "content": f"คำอธิบาย: คิดทีละขั้นตอนแล้ว\n\n<answer>คำตอบที่ {index}</answer>",
            },
        ]
    }


def _replay_row(index: int) -> dict:
    return {
        "messages": [
            {"role": "user", "content": f"ช่วยอธิบายสั้น ๆ ข้อ {index}"},
            {"role": "assistant", "content": f"คำอธิบายทั่วไปข้อ {index}"},
        ]
    }


def _write_text_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def test_mixed_train_concatenates_the_curated_sources(frozen: FrozenFixture, tmp_path: Path) -> None:
    """The mixed file is the image rows plus the optional Thai reasoning and replay rows, with per-source ids."""
    reasoning = tmp_path / "thai_reasoning.jsonl"
    replay = tmp_path / "thai_replay.jsonl"
    _write_text_rows(reasoning, [_reasoning_row(0), _reasoning_row(1)])
    _write_text_rows(replay, [_replay_row(0)])
    _build(frozen, thai_reasoning=reasoning, thai_replay=replay)
    rows = _jsonl_rows(frozen.export_dir / "sft" / "mixed_train.jsonl")
    assert len(rows) == 13
    assert sum(1 for row in rows if row["images"]) == 10
    assert [row["messages"][0] for row in rows] == [
        {"role": "system", "content": FIXTURE_SYSTEM_PROMPT}
    ] * 13
    assert all(row["images"] == [] for row in rows[10:])
    assert [row["messages"][2]["content"] for row in rows[10:]] == [
        _reasoning_row(0)["messages"][1]["content"],
        _reasoning_row(1)["messages"][1]["content"],
        _replay_row(0)["messages"][1]["content"],
    ]
    manifest = json.loads((frozen.export_dir / "sft" / "mixed_train.manifest.json").read_text(encoding="utf-8"))
    assert manifest["by_source"] == {"image_sft": 10, "thai_reasoning": 2, "thai_replay": 1}
    assert manifest["rows"] == 13
    assert len(manifest["sources"]["image_sft"]["qa_ids"]) == 10
    assert len(manifest["sources"]["thai_reasoning"]["row_ids"]) == 2
    assert manifest["sources"]["thai_replay"]["present"] is True
    assert manifest["thai_text_train"] == {"path": "sft/thai_text_train.jsonl", "present": True, "rows": 3}
    prepare = json.loads((frozen.export_dir / "manifests" / "prepare_manifest.json").read_text(encoding="utf-8"))
    assert prepare["counts"]["mixed_train"] == 13


def test_mixed_train_without_the_optional_sources_still_builds(frozen: FrozenFixture) -> None:
    """The build runs before the curated Thai file exists and records the absent components."""
    _build(frozen)
    rows = _jsonl_rows(frozen.export_dir / "sft" / "mixed_train.jsonl")
    assert len(rows) == 10
    assert all(row["images"] for row in rows)
    manifest = json.loads((frozen.export_dir / "sft" / "mixed_train.manifest.json").read_text(encoding="utf-8"))
    assert manifest["sources"]["thai_reasoning"] == {"present": False, "count": 0, "row_ids": []}
    assert manifest["halo_compatibility"] == HALO_COMPATIBILITY
    assert manifest["sources"]["thai_replay"]["present"] is False


def test_mixed_train_refuses_a_malformed_reasoning_row(frozen: FrozenFixture, tmp_path: Path) -> None:
    """A curated reasoning row without the delimited answer block would train the wrong contract."""
    path = tmp_path / "broken.jsonl"
    _write_text_rows(path, [{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}])
    with pytest.raises(IngestError, match="answer"):
        _build(frozen, thai_reasoning=path)


def test_mixed_train_refuses_a_duplicated_row(frozen: FrozenFixture, tmp_path: Path) -> None:
    """The same row twice in the mix would double its weight; the build refuses it."""
    path = tmp_path / "dup.jsonl"
    _write_text_rows(path, [_reasoning_row(0), _reasoning_row(0)])
    with pytest.raises(IngestError, match="repeats"):
        _build(frozen, thai_reasoning=path)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"messages": []}, "at least two turns"),
        (
            {"messages": [{"role": "assistant", "content": "a"}, {"role": "user", "content": "b"}]},
            "alternation",
        ),
        ({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": ""}]}, "non-empty"),
        (
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "[\"ก\", \"ข\"]"}]},
            "content_decodes_as_json",
        ),
        (
            {"messages": [{"role": "user", "content": "{\"count\": 3}"}, {"role": "assistant", "content": "a"}]},
            "content_decodes_as_json",
        ),
        (
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "42"}]},
            "content_decodes_as_json",
        ),
    ],
)
def test_validate_text_sft_row_refuses_contract_breaks(row: dict, message: str) -> None:
    """A text-only row must alternate user/assistant turns with non-empty string content."""
    with pytest.raises(IngestError, match=message):
        validate_text_sft_row(row, require_answer_block=False, where="row")


def test_read_text_sft_rows_strips_metadata_and_ids_by_content(tmp_path: Path) -> None:
    """Curated rows are normalized to messages, given a content id, and de-duplicated inside one file."""
    path = tmp_path / "rows.jsonl"
    _write_text_rows(path, [{"messages": _reasoning_row(0)["messages"], "source": "fixture"}])
    read = read_text_sft_rows(path, source="thai_reasoning")
    assert len(read.rows) == 1 and read.rejected == {}
    assert set(read.rows[0]) == {"row_id", "messages"}
    assert read.rows[0]["row_id"].startswith("row_")
    assert len(read.rows[0]["row_id"]) == 20


def test_thai_text_arm_is_a_separate_text_only_file(frozen: FrozenFixture, tmp_path: Path) -> None:
    """The Experiment B arm is exactly the curated Thai rows, system-prompted, with no images column content."""
    reasoning = tmp_path / "thai_reasoning.jsonl"
    replay = tmp_path / "thai_replay.jsonl"
    _write_text_rows(reasoning, [_reasoning_row(0), _reasoning_row(1)])
    _write_text_rows(replay, [_replay_row(0)])
    _build(frozen, thai_reasoning=reasoning, thai_replay=replay)
    target = frozen.export_dir / "sft" / "thai_text_train.jsonl"
    assert target.is_file()
    rows = _jsonl_rows(target)
    assert len(rows) == 3
    assert all(row["images"] == [] for row in rows)
    assert all(row["messages"][0] == {"role": "system", "content": FIXTURE_SYSTEM_PROMPT} for row in rows)
    assert [row["messages"][2]["content"] for row in rows] == [
        _reasoning_row(0)["messages"][1]["content"],
        _reasoning_row(1)["messages"][1]["content"],
        _replay_row(0)["messages"][1]["content"],
    ]
    manifest = json.loads((frozen.export_dir / "sft" / "thai_text_train.manifest.json").read_text())
    assert manifest["rows"] == 3
    assert manifest["output"]["path"] == "sft/thai_text_train.jsonl"
    assert manifest["sources"]["thai_reasoning"]["rows"] == 2
    assert manifest["sources"]["thai_reasoning"]["sha256"] == hashlib.sha256(reasoning.read_bytes()).hexdigest()
    assert manifest["sources"]["thai_replay"]["sha256"] == hashlib.sha256(replay.read_bytes()).hexdigest()
    assert manifest["frozen_qa_exclusion"]["applied"] is False
    assert manifest["system_prompt"]["prompt_version"] == FIXTURE_PROMPT_VERSION
    prepare = json.loads((frozen.export_dir / "manifests" / "prepare_manifest.json").read_text())
    assert prepare["counts"]["thai_text_train"] == 3
    assert "sft/thai_text_train.jsonl" in {entry["path"] for entry in prepare["artifacts"]}
    assert prepare["halo_inputs"]["sft_thai_text_train"] == "sft/thai_text_train.jsonl"


@pytest.mark.parametrize(
    "question",
    [
        "พริกแห้งนี้อยู่ระหว่างกระเทียมกับถุงหรือไม่?",
        "พริกแห้งนี้อยู่ระหว่างกระเทียมกับถุงไหม",
        "พริกแห้งนี้อยู่ระหว่างกระเทียมกับถุงหรือเปล่า",
        "พริกแห้งนี้อยู่ระหว่างกระเทียมกับถุงใช่หรือไม่",
    ],
)
def test_ill_posed_label_rule_matches_the_yes_no_markers(frozen: FrozenFixture, question: str) -> None:
    """A label-answer question asked as yes/no cannot be scored against its object label."""
    records = _recover(frozen).qa
    label = next(record for record in records if record.answer_symbolic.type.value == "label")
    assert is_ill_posed_label(replace(label, question_th=question)) is True


def test_ill_posed_label_rule_keeps_well_posed_and_non_label_questions(frozen: FrozenFixture) -> None:
    """An ordinary 'which object lies between X and Y' label question and every non-label question stay."""
    records = _recover(frozen).qa
    label = next(record for record in records if record.answer_symbolic.type.value == "label")
    assert is_ill_posed_label(replace(label, question_th="วัตถุใดอยู่ระหว่าง X กับ Y?")) is False
    assert is_ill_posed_label(replace(label, question_th="อะไรอยู่ระหว่างผ้าไหมกับเสื้อ?")) is False
    assert (
        is_ill_posed_label(
            replace(label, question_th="สัตว์นี้อยู่ระหว่างกิ่งไม้กับก้อนหินหรือไม่ จงระบุชื่อสัตว์นั้นด้วย")
        )
        is False
    )
    direction = next(record for record in records if record.answer_symbolic.type.value == "direction")
    assert is_ill_posed_label(replace(direction, question_th="วัตถุนี้อยู่ด้านซ้ายหรือไม่?")) is False


def test_build_sets_excludes_ill_posed_label_questions(frozen: FrozenFixture) -> None:
    """The filter drops the yes/no label rows from train, val and pool, rebalances the fills and is sealed."""
    recovered = _recover(frozen)
    train_label = next(r for r in recovered.qa if r.split == "train" and r.answer_symbolic.type.value == "label")
    val_label = next(r for r in recovered.qa if r.split == "val" and r.answer_symbolic.type.value == "label")
    bad_question = "วัตถุนี้อยู่ระหว่างสองสิ่งหรือไม่?"
    qa = [
        replace(record, question_th=bad_question)
        if record.qa_id in {train_label.qa_id, val_label.qa_id}
        else record
        for record in recovered.qa
    ]
    targets = _targets(frozen)
    assert targets.exclude_yesno_label is True
    system_prompt, prompt_version, prompt_source = _prompt(frozen)
    summary = build_posttrain_sets(
        recovered.images,
        qa,
        data_root=frozen.data_root,
        export_dir=frozen.export_dir,
        targets=targets,
        dataset=_dataset_block(frozen),
        config_hash=CONFIG_HASH,
        system_prompt=system_prompt,
        prompt_version=prompt_version,
        prompt_source=prompt_source,
    )
    assert summary["exclusion"]["applied"] is True
    assert summary["exclusion"]["by_split"] == {"train": 1, "val": 1}
    assert summary["counts"]["sft_train"] == 10 and summary["counts"]["eval"] == 5
    assert summary["counts"]["sft_train_by_type"]["label"] == 1
    assert summary["counts"]["eval_by_type"].get("label") is None
    assert summary["counts"]["eval_by_type"]["direction"] == 3
    expected_exclusions = {
        "sft/train.manifest.json": [train_label.qa_id],
        "eval/valtest/manifest.json": [val_label.qa_id],
        "rl/pool_10.manifest.json": [train_label.qa_id],
    }
    for name, expected_ids in expected_exclusions.items():
        manifest = json.loads((frozen.export_dir / name).read_text())
        assert manifest["exclusion"]["rule"] == "yesno_label_question"
        assert manifest["exclusion"]["applied"] is True
        assert manifest["exclusion"]["qa_ids"] == expected_ids
        assert manifest["exclusion"]["excluded"] == len(expected_ids)
        assert not (set(expected_ids) & set(manifest["qa_ids"]))
    val_manifest = json.loads((frozen.export_dir / "eval" / "valtest" / "manifest.json").read_text())
    assert val_manifest["exclusion"]["qa_ids"] == [val_label.qa_id]
    assert val_label.qa_id not in val_manifest["qa_ids"]
    assert val_manifest["population"]["by_type"].get("label") is None
    train_ids = {row["qa_id"] for row in _jsonl_rows(frozen.export_dir / "sft" / "train.jsonl")}
    pool_ids = {record.qa_id for record in read_jsonl(frozen.export_dir / "rl" / "pool_10.jsonl", QARecord)}
    assert train_label.qa_id not in train_ids and train_label.qa_id not in pool_ids
    mixed = json.loads((frozen.export_dir / "sft" / "mixed_train.manifest.json").read_text())
    assert mixed["exclusion"]["excluded"] == 1
    prepare = json.loads((frozen.export_dir / "manifests" / "prepare_manifest.json").read_text())
    assert prepare["exclusion"]["rule"] == "yesno_label_question"
    assert prepare["exclusion"]["applied"] is True
    assert prepare["exclusion"]["by_split"] == {"train": 1, "val": 1}


def test_exclusion_switch_can_be_disabled(frozen: FrozenFixture) -> None:
    """With the option off, the ill-posed rows stay selectable and every manifest says the rule did not run."""
    recovered = _recover(frozen)
    label = next(r for r in recovered.qa if r.split == "train" and r.answer_symbolic.type.value == "label")
    qa = [replace(record, question_th="หรือไม่") if record.qa_id == label.qa_id else record for record in recovered.qa]
    system_prompt, prompt_version, prompt_source = _prompt(frozen)
    summary = build_posttrain_sets(
        recovered.images,
        qa,
        data_root=frozen.data_root,
        export_dir=frozen.export_dir,
        targets=replace(_targets(frozen), exclude_yesno_label=False),
        dataset=_dataset_block(frozen),
        config_hash=CONFIG_HASH,
        system_prompt=system_prompt,
        prompt_version=prompt_version,
        prompt_source=prompt_source,
    )
    assert summary["exclusion"]["applied"] is False and summary["exclusion"]["by_split"] == {}
    manifest = json.loads((frozen.export_dir / "sft" / "train.manifest.json").read_text())
    assert manifest["exclusion"] == {
        "rule": "yesno_label_question",
        "regex": YESNO_LABEL_RE.pattern,
        "applied": False,
        "excluded": 0,
        "qa_ids": [],
    }


def test_read_text_sft_rows_drops_and_counts_json_decodable_content(tmp_path: Path) -> None:
    """A content string that is itself JSON cannot pass Halo's Json messages column, so it is counted out."""
    path = tmp_path / "rows.jsonl"
    _write_text_rows(
        path,
        [
            _reasoning_row(0),
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "[\"ก\", \"ข\"]"}]},
            {"messages": [{"role": "user", "content": "{\"a\": 1}"}, {"role": "assistant", "content": "ok"}]},
        ],
    )
    read = read_text_sft_rows(path, source="thai_reasoning")
    assert len(read.rows) == 1
    assert read.rejected == {"content_decodes_as_json": [f"{path}:2", f"{path}:3"]}


def test_mixed_train_counts_json_content_rejections(frozen: FrozenFixture, tmp_path: Path) -> None:
    """The rejected curated rows never reach the mix, and both the mixed and text-arm manifests count them."""
    path = tmp_path / "thai_reasoning.jsonl"
    _write_text_rows(
        path,
        [
            _reasoning_row(0),
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "[\"ก\"]"}]},
        ],
    )
    _build(frozen, thai_reasoning=path)
    rows = _jsonl_rows(frozen.export_dir / "sft" / "mixed_train.jsonl")
    assert len(rows) == 11
    assert all(len(row["messages"]) == 3 for row in rows)
    mixed = json.loads((frozen.export_dir / "sft" / "mixed_train.manifest.json").read_text())
    assert mixed["sources"]["thai_reasoning"]["count"] == 1
    assert mixed["sources"]["thai_reasoning"]["rejected"] == {"content_decodes_as_json": 1}
    text = json.loads((frozen.export_dir / "sft" / "thai_text_train.manifest.json").read_text())
    assert text["sources"]["thai_reasoning"]["rejected"] == {"content_decodes_as_json": 1}
    arm = _jsonl_rows(frozen.export_dir / "sft" / "thai_text_train.jsonl")
    assert len(arm) == 1
    assert arm[0]["images"] == []


# --- preparation CLI -------------------------------------------------------------------------------------


def _run_cli(fixture: FrozenFixture, capsys, export_dir: Path | None = None, extra: list[str] | None = None) -> dict:
    argv = [
        "--config",
        str(fixture.config_path),
        "--system-prompt-config",
        str(fixture.system_prompt_config),
        "--data-root",
        str(fixture.data_root),
        "--export-dir",
        str(export_dir or fixture.export_dir),
    ]
    assert prepare_main([*argv, *(extra or [])]) == 0, capsys.readouterr().err
    return json.loads(capsys.readouterr().out)


def test_prepare_cli_runs_offline_and_reports_every_count(frozen: FrozenFixture, capsys) -> None:
    """The CLI verifies the local package, writes both record files and every frozen set, and reports counts."""
    summary = _run_cli(frozen, capsys)
    assert summary["dataset"]["revision"] == REVISION
    assert summary["dataset"]["api_verified"] is True
    assert summary["dataset"]["files_verified"] == 11 + 1 + 1, "11 image shards, the QA table and the audit table"
    assert summary["ingest"]["images"] == 22
    assert summary["ingest"]["qa"] == 21
    assert summary["ingest"]["audit_rows"] == 1
    assert summary["ingest"]["image_format_repairs"] == 0
    assert summary["sets"]["sft_train"] == 10
    assert summary["sets"]["eval"] == 5
    assert summary["sets"]["rl_pool"] == 10
    assert summary["targets_met"] == {"sft": True, "eval": True}
    assert summary["system_prompt"]["prompt_version"] == FIXTURE_PROMPT_VERSION
    assert summary["paths"]["sft_train"] == "sft/train.jsonl"
    assert summary["paths"]["rl_pool"] == "rl/pool_10.jsonl"
    assert summary["halo_compatibility"] == HALO_COMPATIBILITY
    assert summary["exclusion"]["rule"] == "yesno_label_question"
    assert summary["exclusion"]["applied"] is True
    for relative in (
        "records/images.jsonl",
        "records/qa.jsonl",
        "manifests/ingest_manifest.json",
        "exports/posttrain-v1/sft/train.jsonl",
        "exports/posttrain-v1/eval/valtest/manifest.json",
        "exports/posttrain-v1/rl/pool_10.manifest.json",
        "exports/posttrain-v1/sft/mixed_train.jsonl",
    ):
        assert (frozen.data_root / relative).is_file(), relative


def test_prepare_cli_is_byte_deterministic_across_export_roots(frozen: FrozenFixture, capsys, tmp_path: Path) -> None:
    """Two CLI runs over one data root produce byte-identical records, sets and manifests."""
    first = _run_cli(frozen, capsys)
    second_export = tmp_path / "data" / "exports" / "second"
    second = _run_cli(frozen, capsys, export_dir=second_export)
    assert first["sets"] == second["sets"]
    assert _tree(frozen.data_root / "records") == _tree(frozen.data_root / "records")
    assert _tree(frozen.export_dir) == _tree(second_export)


def test_prepare_cli_refuses_a_corrupt_package(frozen: FrozenFixture, capsys) -> None:
    """A package file that no longer matches the seal is refused instead of being ingested."""
    shard = next((frozen.package / "images").glob("*.parquet"))
    shard.write_bytes(shard.read_bytes() + b"corrupt")
    assert prepare_main(["--config", str(frozen.config_path), "--data-root", str(frozen.data_root)]) == 2
    captured = capsys.readouterr()
    assert "sealed sha256" in captured.err


def test_prepare_cli_refuses_a_missing_package(frozen: FrozenFixture, capsys, tmp_path: Path) -> None:
    """Without --download the CLI needs a verified local cache and says how to get one."""
    root = tmp_path / "empty-root"
    assert prepare_main(["--config", str(frozen.config_path), "--data-root", str(root)]) == 2
    assert "--download" in capsys.readouterr().err


def test_prepare_cli_seed_override_changes_the_sample_but_keeps_the_config_hash(frozen: FrozenFixture, capsys) -> None:
    """A seed override re-samples deterministically and is recorded in every manifest it touches."""
    summary = _run_cli(frozen, capsys, extra=["--seed", "99"])
    assert summary["config"]["seed"] == 99
    manifest = json.loads((frozen.export_dir / "sft" / "train.manifest.json").read_text(encoding="utf-8"))
    assert manifest["seed"] == 99
    assert len(_jsonl_rows(frozen.export_dir / "sft" / "train.jsonl")) == 10


def test_prepare_cli_defaults_to_the_eval_system_prompt_config(frozen: FrozenFixture, capsys) -> None:
    """Without the flag the CLI reads the evaluation config, whose prompt_version matches the eval run."""
    expected = load_eval_config(DEFAULT_SYSTEM_PROMPT_CONFIG)
    argv = [
        "--config",
        str(frozen.config_path),
        "--data-root",
        str(frozen.data_root),
        "--export-dir",
        str(frozen.export_dir),
    ]
    assert prepare_main(argv) == 0, capsys.readouterr().err
    summary = json.loads(capsys.readouterr().out)
    assert summary["system_prompt"]["prompt_version"] == expected.prompt_version
    manifest = json.loads((frozen.export_dir / "sft" / "train.manifest.json").read_text(encoding="utf-8"))
    assert manifest["system_prompt"]["source"] == str(DEFAULT_SYSTEM_PROMPT_CONFIG)


def test_prepare_cli_refuses_a_prompt_config_without_a_system_prompt(
    frozen: FrozenFixture, capsys, tmp_path: Path
) -> None:
    """A missing system prompt would silently train without the evaluation instruction."""
    broken = tmp_path / "broken_eval.yaml"
    broken.write_text(json.dumps({"prompt_version": "v1"}), encoding="utf-8")
    assert (
        prepare_main(
            [
                "--config",
                str(frozen.config_path),
                "--system-prompt-config",
                str(broken),
                "--data-root",
                str(frozen.data_root),
            ]
        )
        == 2
    )
    assert "system_prompt" in capsys.readouterr().err


# --- offline-GRPO build mode -----------------------------------------------------------------------------


def _grpo_policy() -> dict:
    """The behaviour-policy stamp one rollout file carries, matching the fixture prompt and sampling."""
    sampling = SamplingConfig(model="mock-vl", temperature=1.0, top_p=1.0, max_tokens=1024, seed=0, num_samples=8)
    return policy_stamp(sampling, FIXTURE_SYSTEM_PROMPT, FIXTURE_PROMPT_VERSION)


def _grpo_files(
    tmp_path: Path,
    qa_ids: list[str],
    *,
    samples: int = GRPO_GROUP_SIZE,
    policy: dict | None = None,
) -> tuple[Path, Path, Path]:
    """Completions, rewards and a calibration manifest for the selected questions."""
    stamp = policy or _grpo_policy()
    completions: list[dict] = []
    rewards: list[dict] = []
    for qa_id in qa_ids:
        for sample_index in range(samples):
            completions.append(
                {
                    "qa_id": qa_id,
                    "sample_index": sample_index,
                    "completion": f"คำอธิบาย: ตรวจภาพแล้ว\n\n<answer>ใช่</answer> #{sample_index}",
                    "policy": dict(stamp),
                }
            )
            rewards.append({"qa_id": qa_id, "sample_index": sample_index, "reward": float(sample_index % 2)})
    completions_path = tmp_path / "completions.jsonl"
    rewards_path = tmp_path / "rewards.jsonl"
    selection_path = tmp_path / "pool_manifest.json"
    completions_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in completions), encoding="utf-8"
    )
    rewards_path.write_text("".join(json.dumps(row) + "\n" for row in rewards), encoding="utf-8")
    selection_path.write_text(json.dumps({"qa_ids": qa_ids}), encoding="utf-8")
    return completions_path, rewards_path, selection_path


def _grpo_argv(completions: Path, rewards: Path, selection: Path) -> list[str]:
    return [
        "--grpo",
        "--completions",
        str(completions),
        "--rewards",
        str(rewards),
        "--qa-selection",
        str(selection),
    ]


def test_grpo_mode_writes_halo_image_groups_and_manifest(frozen: FrozenFixture, capsys) -> None:
    """--grpo joins a calibration rollout set into uniform 8-sample groups Halo's recipe reads."""
    selected = frozen.train_qa_ids[:2]
    completions, rewards, selection = _grpo_files(frozen.data_root, selected)
    summary = _run_cli(
        frozen,
        capsys,
        extra=_grpo_argv(completions, rewards, selection),
    )
    assert summary["offline_grpo"]["rows"] == 2
    assert summary["offline_grpo"]["splits"] == {"train": 2, "val": 0, "test": 0}
    assert summary["offline_grpo"]["policy"] == _grpo_policy()
    assert summary["sets"]["offline_grpo"] == 2
    output = frozen.export_dir / GRPO_OUTPUT
    rows = _jsonl_rows(output)
    assert len(rows) == 2
    for row in rows:
        assert set(row) == OFFLINE_GRPO_ROW_KEYS
        validate_offline_grpo_row(row)
        assert row["qa_id"] in selected
        assert len(row["completions"]) == len(row["rewards"]) == GRPO_GROUP_SIZE
        assert all(Path(row["images"][0]).is_file() for _ in [0])
        for completion in row["completions"]:
            assert completion[0]["role"] == "assistant"
            content = completion[0]["content"]
            assert isinstance(content, list) and len(content) == 1
            assert content[0]["type"] == "text" and content[0]["text"].strip()
    manifest = json.loads((frozen.export_dir / "rl" / "offline_grpo" / "train.manifest.json").read_text())
    assert manifest["qa_ids"] == selected
    assert manifest["policy"] == _grpo_policy()
    assert manifest["group_size"] == GRPO_GROUP_SIZE
    assert manifest["splits"] == {"train": 2, "val": 0, "test": 0}
    assert manifest["groups"] == 2
    assert manifest["dataset"]["revision"] == REVISION
    assert manifest["system_prompt"]["prompt_version"] == FIXTURE_PROMPT_VERSION
    assert manifest["inputs"]["completions"]["sha256"] == hashlib.sha256(completions.read_bytes()).hexdigest()
    assert manifest["halo_recipe"]["conversation_field"] == "prompt"
    assert manifest["halo_recipe"]["images_field"] == "images"
    assert manifest["halo_recipe"]["uniform_group_size"] == GRPO_GROUP_SIZE
    prepare = json.loads((frozen.export_dir / "manifests" / "prepare_manifest.json").read_text())
    assert prepare["counts"]["offline_grpo"] == 2
    assert "rl/offline_grpo/train.jsonl" in {entry["path"] for entry in prepare["artifacts"]}


def test_grpo_mode_accepts_a_qa_jsonl_selection(frozen: FrozenFixture, capsys) -> None:
    """The selection may be the calibration manifest or the QA records themselves, never a guess."""
    recovered = _recover(frozen)
    selected = frozen.train_qa_ids[:1]
    completions, rewards, _manifest = _grpo_files(frozen.data_root, selected)
    by_id = {record.qa_id: record for record in recovered.qa}
    qa_jsonl = frozen.data_root / "selected_qa.jsonl"
    qa_jsonl.write_text(
        "".join(json.dumps(by_id[qa_id].to_dict(), ensure_ascii=False) + "\n" for qa_id in selected),
        encoding="utf-8",
    )
    summary = _run_cli(frozen, capsys, extra=_grpo_argv(completions, rewards, qa_jsonl))
    assert summary["offline_grpo"]["rows"] == 1
    manifest = json.loads((frozen.export_dir / "rl" / "offline_grpo" / "train.manifest.json").read_text())
    assert manifest["qa_ids"] == selected


def test_grpo_mode_refuses_a_mixed_policy_stamp(frozen: FrozenFixture, capsys) -> None:
    """Completions from two behaviour policies cannot become one offline-GRPO file."""
    selected = frozen.train_qa_ids[:1]
    completions, rewards, selection = _grpo_files(frozen.data_root, selected)
    rows = _jsonl_rows(completions)
    rows[-1]["policy"] = {**rows[-1]["policy"], "temperature": 0.7}
    completions.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    assert prepare_main(_grpo_cli_argv(frozen, completions, rewards, selection)) == 2
    assert "policy stamp" in capsys.readouterr().err


def test_grpo_mode_refuses_missing_or_unknown_completions(frozen: FrozenFixture, capsys) -> None:
    """Every selected question needs completions and no completion may name a question outside the selection."""
    selected = frozen.train_qa_ids[:2]
    completions, rewards, selection = _grpo_files(frozen.data_root, selected)
    rows = _jsonl_rows(completions)
    dropped = [row for row in rows if row["qa_id"] != selected[1]]
    completions.write_text("".join(json.dumps(row) + "\n" for row in dropped), encoding="utf-8")
    assert prepare_main(_grpo_cli_argv(frozen, completions, rewards, selection)) == 2
    assert "no completions" in capsys.readouterr().err
    completions, rewards, selection = _grpo_files(frozen.data_root, selected)
    unknown = frozen.train_qa_ids[2]
    extra = [
        {"qa_id": unknown, "sample_index": index, "completion": "x", "policy": _grpo_policy()}
        for index in range(GRPO_GROUP_SIZE)
    ]
    completions.write_text(
        "".join(json.dumps(row) + "\n" for row in [*_jsonl_rows(completions), *extra]), encoding="utf-8"
    )
    assert prepare_main(_grpo_cli_argv(frozen, completions, rewards, selection)) == 2
    assert "outside the selection" in capsys.readouterr().err


def test_grpo_mode_refuses_a_group_that_is_not_uniform(frozen: FrozenFixture, capsys) -> None:
    """Halo's offline image-GRPO recipe needs eight completions per group; seven is refused."""
    selected = frozen.train_qa_ids[:1]
    completions, rewards, selection = _grpo_files(frozen.data_root, selected, samples=7)
    assert prepare_main(_grpo_cli_argv(frozen, completions, rewards, selection)) == 2
    assert "completions" in capsys.readouterr().err


def test_grpo_options_without_the_flag_are_refused(frozen: FrozenFixture, capsys) -> None:
    """A path supplied without --grpo would be silently ignored, so the CLI names the missing mode."""
    selected = frozen.train_qa_ids[:1]
    completions, rewards, _selection = _grpo_files(frozen.data_root, selected)
    argv = [*_prepare_argv(frozen), "--completions", str(completions), "--rewards", str(rewards)]
    assert prepare_main(argv) == 2
    assert "--grpo" in capsys.readouterr().err


def test_grpo_mode_refuses_an_unknown_selected_question(frozen: FrozenFixture, capsys) -> None:
    """A calibration id the frozen records do not hold is a wrong-pool error, not an empty group."""
    selected = ["qa_" + "a" * 16]
    completions, rewards, selection = _grpo_files(frozen.data_root, selected)
    assert prepare_main(_grpo_cli_argv(frozen, completions, rewards, selection)) == 2
    assert "unknown question" in capsys.readouterr().err


def _grpo_cli_argv(
    fixture: FrozenFixture, completions: Path, rewards: Path, selection: Path
) -> list[str]:
    """The preparation CLI arguments of a --grpo run over the fixture config."""
    return [*_prepare_argv(fixture), *_grpo_argv(completions, rewards, selection)]


def _prepare_argv(fixture: FrozenFixture) -> list[str]:
    return [
        "--config",
        str(fixture.config_path),
        "--system-prompt-config",
        str(fixture.system_prompt_config),
        "--data-root",
        str(fixture.data_root),
        "--export-dir",
        str(fixture.export_dir),
    ]
