"""Recovery tests: rebuild the native records from a synthetic unified package and the built one.

The synthetic package carries two real images (Thai and general, one geo block, one without) and two
rendered images, with a direction, an ordered, a label and a set question, a quarantine row and the
metadata manifest a real build writes. The integration test reuses the package under ``data_store``
when it exists and never fails on its source mix.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from thai_spatial.data.ingest import unified_recovery
from thai_spatial.data.ingest.unified_recovery import RecoveryError, recover_unified_records
from thai_spatial.data.unified import contract
from thai_spatial.schemas import (
    AnswerType,
    DifficultyBand,
    Direction,
    Domain,
    ImageRecord,
    ImageSource,
    QARecord,
    ReferenceFrame,
    TaskType,
    VerificationMethod,
    VerifierKind,
    read_jsonl,
)

#: The pinned sources the synthetic package manifest declares.
REAL_REPO = "SmartWhatt/thai-spatial-real-frozen"
REAL_REVISION = "0262f5c14eed9ffda4d4656513187aa7a73d41f9"
RENDERED_REPO = "Gal1leo2425/Thai-Spatial-3D"
RENDERED_REVISION = "c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4"

#: The retrieval timestamp a real image row carries and the rendered partition's page URL.
RETRIEVED_AT = "2026-12-08T20:36:13Z"
RENDERED_PAGE_URL = f"https://huggingface.co/datasets/{RENDERED_REPO}"

#: The unified question ids of the synthetic package, in contract namespaced form.
QID_REAL_DIRECTION = "real:qa_direction"
QID_REAL_LABEL = "real:qa_label"
QID_REAL_ORDERED = "real:qa_ordered"
QID_RENDERED_DIRECTION = "rendered:sp3d_medium_016252:easy"
QID_RENDERED_ORDERED = "rendered:sp3d_medium_016252:hard"
QID_RENDERED_SET = "rendered:sp3d_easy_000123:easy"

#: The built package the integration test recovers from; skipped when it is absent.
BUILT_PACKAGE = Path(__file__).resolve().parents[1] / "data_store" / "unified_v1"


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _png(color: tuple[int, int, int]) -> bytes:
    """An 8x8 PNG whose distinct colour gives it distinct bytes and a distinct content hash."""
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _native_qa_id(question_id: str) -> str:
    """The native qa id the recovery derives: 'qa_' plus the unified question id's hash prefix."""
    return "qa_" + hashlib.sha256(question_id.encode("utf-8")).hexdigest()[:16]


def _image_row(
    payload: bytes,
    *,
    source: str,
    source_image_id: str,
    domain: str,
    scene_group: str,
    split: str,
    license_id: str,
    license_name: str,
    license_url: str,
    license_decision: str,
    attribution_text: str,
    author: str | None,
    credit: str | None,
    source_page_url: str,
    provenance: dict[str, Any],
    source_metadata: dict[str, Any],
) -> dict[str, Any]:
    """One unified image row in exactly the contract's image columns."""
    with Image.open(io.BytesIO(payload)) as image:
        width, height = image.size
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
        "license_id": license_id,
        "license_name": license_name,
        "license_url": license_url,
        "license_decision": license_decision,
        "attribution_text": attribution_text,
        "author": author,
        "credit": credit,
        "source_page_url": source_page_url,
        "image": {"bytes": payload, "path": ""},
        "provenance_json": _json(provenance),
        "source_metadata_json": _json(source_metadata),
    }
    contract.validate_image_row(row)
    return row


def _real_image_row(
    payload: bytes,
    *,
    source_image_id: str,
    domain: str = "thai_real",
    scene_group: str = "nd_0",
    split: str = "train",
    thai_label: str | None = "thai",
    thai_evidence: list[str] | None = None,
    geo: dict[str, Any] | None = None,
    categories: list[str] | None = None,
) -> dict[str, Any]:
    """One real image row with a complete frozen-style source metadata block."""
    evidence = (
        thai_evidence
        if thai_evidence is not None
        else ["GPS 13.5, 100.6 inside the Thailand bounding box", "Thai cultural context in the categories"]
    )
    geo_block = (
        geo
        if geo is not None
        else {
            "country_code": "TH",
            "country": None,
            "region": None,
            "place_name": None,
            "latitude": 13.5,
            "longitude": 100.6,
            "precision_m": 10.0,
            "evidence": ["GPS 13.5, 100.6 from Commons extmetadata"],
        }
    )
    return _image_row(
        payload,
        source=contract.SOURCE_REAL,
        source_image_id=source_image_id,
        domain=domain,
        scene_group=scene_group,
        split=split,
        license_id="cc-by-4.0",
        license_name="Creative Commons Attribution 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        license_decision="allow",
        attribution_text="Example Author, CC BY 4.0, via Example",
        author="Example Author",
        credit="Example Author",
        source_page_url="https://example.org/photo",
        provenance={
            "source_repo": REAL_REPO,
            "source_revision": REAL_REVISION,
            "source_image_id": source_image_id,
            "source": "wikimedia_commons",
            "retrieved_at": RETRIEVED_AT,
        },
        source_metadata={
            "source": "wikimedia_commons",
            "source_key": f"File:{source_image_id}.png",
            "source_url": "https://example.org/photo",
            "file_url": "https://example.org/photo.png",
            "geo": geo_block,
            "provenance": {"retrieved_at": RETRIEVED_AT},
            "thai_label": thai_label,
            "thai_evidence": evidence,
            "categories": categories if categories is not None else ["Temples in Thailand"],
            "near_duplicate_group": scene_group,
            "license_decision": "allow",
        },
    )


def _rendered_image_row(
    payload: bytes,
    *,
    source_image_id: str,
    level: str = "medium",
    n_objects: int = 4,
    scene_index: int = 16252,
    split: str = "train",
) -> dict[str, Any]:
    """One rendered image row with the CC0 licence and rendered provenance the build writes."""
    return _image_row(
        payload,
        source=contract.SOURCE_RENDERED,
        source_image_id=source_image_id,
        domain="rendered",
        scene_group=source_image_id,
        split=split,
        license_id="cc0-1.0",
        license_name="Creative Commons Zero v1.0 Universal",
        license_url="https://creativecommons.org/publicdomain/zero/1.0/",
        license_decision="allow",
        attribution_text="Rendered with Blender/Cycles from CC0 assets by Poly Haven; generated scene geometry.",
        author=None,
        credit=RENDERED_REPO,
        source_page_url=RENDERED_PAGE_URL,
        provenance={
            "source_repo": RENDERED_REPO,
            "source_revision": RENDERED_REVISION,
            "source_dataset": "Thai-Spatial-3D",
            "source_image_id": source_image_id,
            "unified_schema_version": contract.UNIFIED_SCHEMA_VERSION,
        },
        source_metadata={"level": level, "n_objects": n_objects, "scene_index": scene_index},
    )


def _qa_row(
    image_row: dict[str, Any],
    *,
    question_id: str,
    task_type: str,
    answer_type: str,
    reference_frame: str,
    question_th: str,
    answer_th: str,
    answer: dict[str, Any],
    split: str,
    answer_entities: dict[str, Any] | None = None,
    reasoning_trace_th: str | None = None,
    reasoning_program_text: str | None = None,
    reasoning_program: dict[str, Any] | None = None,
    structural_difficulty: str = "elementary",
    structural_score: float | None = 0.25,
    structural_constraints: int | None = 1,
    source_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One unified QA row in exactly the contract's QA columns, bound to its image row."""
    is_rendered = image_row["source"] == contract.SOURCE_RENDERED
    row = {
        "question_id": question_id,
        "image_id": image_row["image_id"],
        "source": image_row["source"],
        "domain": image_row["domain"],
        "scene_group_id": image_row["scene_group_id"],
        "split": split,
        "source_split": split,
        "task_type": task_type,
        "answer_type": answer_type,
        "reference_frame": reference_frame,
        "question_th": question_th,
        "answer_th": answer_th,
        "instruction_th": None,
        "answer_symbolic": contract.answer_json(answer),
        "answer_entities_json": _json(answer_entities) if answer_entities is not None else None,
        "reasoning_trace_th": reasoning_trace_th,
        "reasoning_program": _json(reasoning_program) if reasoning_program is not None else None,
        "reasoning_program_text": reasoning_program_text,
        "reasoning_operations_json": _json(["locate", "compare_x"]),
        "spatial_skills_json": _json(["direction_left_right"]),
        "structural_difficulty": structural_difficulty,
        "structural_constraints": structural_constraints,
        "structural_score": structural_score,
        "empirical_difficulty": None,
        "ground_truth_method": (
            "deterministic_scene_geometry" if is_rendered else "automated_vlm_verification_tier_b"
        ),
        "confidence_tier": "exact" if is_rendered else "high",
        "quality_tags_json": _json(["not_human_verified"]),
        "provenance_json": _json(
            {
                "source_repo": RENDERED_REPO if is_rendered else REAL_REPO,
                "source_revision": RENDERED_REVISION if is_rendered else REAL_REVISION,
                "source_qa_id": question_id,
                "source_image_id": image_row["source_image_id"],
            }
        ),
        "source_metadata_json": _json(source_metadata or {}),
    }
    contract.validate_qa_row(row)
    return row


def _fixture_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The four synthetic image rows and six QA rows every recovery test builds on."""
    thai_payload = _png((10, 20, 30))
    general_payload = _png((40, 50, 60))
    rendered_payload = _png((70, 80, 90))
    second_rendered_payload = _png((100, 110, 120))
    thai_image = _real_image_row(
        thai_payload,
        source_image_id="img_" + _sha256(thai_payload)[:16],
        domain="thai_real",
        scene_group="nd_0",
    )
    general_image = _real_image_row(
        general_payload,
        source_image_id="img_" + _sha256(general_payload)[:16],
        domain="general_real",
        scene_group="nd_1",
        thai_label=None,
        thai_evidence=[],
        geo={},
        categories=[],
    )
    rendered_image = _rendered_image_row(rendered_payload, source_image_id="sp3d_medium_016252")
    second_rendered_image = _rendered_image_row(
        second_rendered_payload, source_image_id="sp3d_easy_000123", level="easy"
    )
    images = [thai_image, general_image, rendered_image, second_rendered_image]
    qa_rows = [
        _qa_row(
            thai_image,
            question_id=QID_REAL_DIRECTION,
            task_type="relative_position",
            answer_type="direction",
            reference_frame="image_plane",
            question_th="วัตถุอยู่ทางซ้ายของวัตถุอ้างอิงหรือไม่",
            answer_th="ใช่ อยู่ทางซ้าย",
            answer=contract.direction_answer("left", frame="image_plane", axis="x"),
            split="train",
            reasoning_program_text="relation (left o1 o2)",
            structural_difficulty="elementary",
            structural_score=0.25,
            structural_constraints=1,
        ),
        _qa_row(
            thai_image,
            question_id=QID_REAL_LABEL,
            task_type="logical_composition",
            answer_type="label",
            reference_frame="image_plane",
            question_th="วัตถุใดอยู่ระหว่างวัตถุสองชิ้น",
            answer_th="ถ้วย",
            answer=contract.label_answer("o2", "ถ้วย"),
            split="train",
            reasoning_program={"kind": "between", "axis": "x", "subject": "o2", "anchor_a": "o1", "anchor_b": "o3"},
            structural_difficulty="compositional",
            structural_score=0.75,
            structural_constraints=2,
            source_metadata={"symbolic_surfaces": {"o2": ["ถ้วย"]}},
        ),
        _qa_row(
            general_image,
            question_id=QID_REAL_ORDERED,
            task_type="ordering",
            answer_type="ordered",
            reference_frame="image_plane",
            question_th="จงเรียงลำดับวัตถุจากซ้ายไปขวา",
            answer_th="ต้นไม้ -> เก้าอี้ (เรียงจากซ้ายไปขวา)",
            answer=contract.ordered_answer(
                [contract.entity("o1", "ต้นไม้"), contract.entity("o2", "เก้าอี้")],
                frame="image_plane",
                axis="x",
            ),
            split="val",
            reasoning_program_text="order ['o1', 'o2'] along x",
            structural_difficulty="intermediate",
            structural_score=0.5,
            structural_constraints=2,
            source_metadata={"symbolic_surfaces": {"o1": ["ไม้ยืนต้น"], "o2": ["เก้าอี้"]}},
        ),
        _qa_row(
            rendered_image,
            question_id=QID_RENDERED_DIRECTION,
            task_type="relative_position",
            answer_type="direction",
            reference_frame="image_plane",
            question_th="เมื่อเทียบกับ เค้ก แล้ว โดนัท อยู่ทางซ้ายหรือทางขวา",
            answer_th="โดนัท -> เค้ก (โดนัท อยู่ทางขวาของ เค้ก)",
            answer=contract.direction_answer("right", frame="image_plane", axis="x"),
            split="train",
            answer_entities={
                "subject": {"symbolic": "obj:2", "label_th": "โดนัท"},
                "reference": {"symbolic": "obj:0", "label_th": "เค้ก"},
            },
            reasoning_trace_th="ตำแหน่งแนวนอนของ โดนัท อยู่ทางขวา ของ เค้ก",
            reasoning_program_text="pair_lr chain=[2, 0]: image x 84 > 29 -> right",
            structural_difficulty="elementary",
            structural_score=0.25,
            structural_constraints=1,
            source_metadata={"level": "medium", "n_objects": 4, "question_type": "pair_lr"},
        ),
        _qa_row(
            rendered_image,
            question_id=QID_RENDERED_ORDERED,
            task_type="ordering",
            answer_type="ordered",
            reference_frame="scene_depth",
            question_th="จงเรียงลำดับ เค้ก และ โดนัท จากใกล้กล้องไปไกลกล้อง",
            answer_th="เค้ก -> โดนัท (เรียงจากใกล้กล้องไปไกลกล้อง)",
            answer=contract.ordered_answer(
                [contract.entity("obj:2", "เค้ก"), contract.entity("obj:0", "โดนัท")],
                frame="scene_depth",
                axis="depth",
                direction="near_to_far",
            ),
            split="test",
            reasoning_trace_th="วัตถุที่ขอบล่างต่ำกว่าจะอยู่ใกล้กล้องกว่า",
            reasoning_program_text="order_all chain=[2, 0]: depth ascending -> near_to_far",
            structural_difficulty="compositional",
            structural_score=0.75,
            structural_constraints=2,
            source_metadata={"level": "medium", "n_objects": 4, "question_type": "order_all"},
        ),
        _qa_row(
            second_rendered_image,
            question_id=QID_RENDERED_SET,
            task_type="logical_composition",
            answer_type="set",
            reference_frame="mixed",
            question_th="จงระบุตำแหน่งของวัตถุทั้งสองตามแกนที่กำหนด",
            answer_th="ซ้าย -> หน้า",
            answer=contract.set_answer(
                [
                    contract.entity("image_plane:left", "ซ้าย"),
                    contract.entity("scene_depth:front", "หน้า"),
                ],
                frame="mixed",
            ),
            split="train",
            reasoning_trace_th="แต่ละส่วนของคำถามมีกรอบอ้างอิงของตนเอง",
            reasoning_program_text="both_axes pair=[2, 0]: image x and depth comparison",
            structural_difficulty="intermediate",
            structural_score=0.5,
            structural_constraints=2,
            source_metadata={"level": "easy", "n_objects": 4, "question_type": "both_axes"},
        ),
    ]
    return images, qa_rows


def _quarantine_row() -> dict[str, Any]:
    """One excluded record the package published; a recovery must never publish it."""
    return {
        "source": contract.SOURCE_REAL,
        "source_record_id": "img_deadbeefdeadbeef",
        "record_kind": "image",
        "reason": "sha256_mismatch",
        "detail_json": _json({"detail": "synthetic quarantine row"}),
        "provenance_json": _json({"source_repo": REAL_REPO}),
    }


def _write_package(
    root: Path,
    images: list[dict[str, Any]],
    qa_rows: list[dict[str, Any]],
    *,
    quarantine_rows: list[dict[str, Any]] | None = None,
) -> Path:
    """Write one synthetic unified package with the contract's Parquet schemas and metadata manifest."""
    for directory in ("images", "qa", "scenes", "quarantine", "metadata"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(images, schema=contract.image_table_schema()),
        root / "images" / "images-00000.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(qa_rows, schema=contract.qa_table_schema()),
        root / "qa" / "train-00000.parquet",
    )
    if quarantine_rows:
        pq.write_table(
            pa.Table.from_pylist(quarantine_rows, schema=contract.exclusion_table_schema()),
            root / "quarantine" / "excluded-00000.parquet",
        )
    manifest = {
        "dataset_version": "unified-v1.0.0",
        "schema_version": contract.UNIFIED_SCHEMA_VERSION,
        "sources": {
            contract.SOURCE_REAL: {"repo": REAL_REPO, "revision": REAL_REVISION},
            contract.SOURCE_RENDERED: {"repo": RENDERED_REPO, "revision": RENDERED_REVISION},
        },
    }
    (root / "metadata" / "manifest.json").write_text(_json(manifest) + "\n", encoding="utf-8")
    return root


def _recover_fixture(tmp_path: Path, *, extract_images: bool = True) -> tuple[Any, dict[str, Any]]:
    """Build the shared fixture package, recover it, and return the result with the raw rows."""
    images, qa_rows = _fixture_rows()
    package = _write_package(tmp_path / "unified", images, qa_rows, quarantine_rows=[_quarantine_row()])
    data_root = tmp_path / "data"
    data_root.mkdir()
    result = recover_unified_records(package, data_root, extract_images=extract_images)
    return result, {"images": images, "qa": qa_rows}


def _records_by_question(result: Any) -> dict[str, QARecord]:
    """The recovered QA records keyed by their unified question id."""
    records = list(read_jsonl(result.records_dir / "qa.jsonl", QARecord))
    return {record.qa_id: record for record in records}


def test_recovery_counts_namespacing_and_validation(tmp_path: Path) -> None:
    result, _ = _recover_fixture(tmp_path)
    assert result.images == 4
    assert result.qa == 6
    assert result.images_by_source == {contract.SOURCE_REAL: 2, contract.SOURCE_RENDERED: 2}
    assert result.qa_by_source == {contract.SOURCE_REAL: 3, contract.SOURCE_RENDERED: 3}
    assert result.qa_by_split == {"test": 1, "train": 4, "val": 1}
    assert result.records_dir == tmp_path / "data" / "records"
    assert result.images_dir == tmp_path / "data" / "images"
    images = list(read_jsonl(result.records_dir / "images.jsonl", ImageRecord))
    qa = list(read_jsonl(result.records_dir / "qa.jsonl", QARecord))
    assert len(images) == 4
    assert len(qa) == 6
    for image in images:
        image.validate()
        assert image.image_id == "img_" + image.content.sha256[:16]
        assert image.status.value == "accepted"
        assert image.rejections == []
    real_images = [image for image in images if image.source is not ImageSource.RENDERED]
    rendered_images = [image for image in images if image.source is ImageSource.RENDERED]
    assert {image.domain for image in real_images} == {Domain.THAI_REAL, Domain.GENERAL_REAL}
    for image in rendered_images:
        assert image.domain is Domain.RENDERED
        assert image.source_key.startswith("sp3d:")
        assert image.source_url == RENDERED_PAGE_URL
        assert image.file_url == RENDERED_PAGE_URL
        assert image.license.verification_method is VerificationMethod.MANUAL
        assert image.license.share_alike is False
        assert image.thai_relevance is None
    with_geo = [image for image in real_images if image.geo is not None]
    assert len(with_geo) == 1
    assert with_geo[0].geo is not None
    assert with_geo[0].geo.country_code == "TH"
    assert with_geo[0].thai_relevance is not None
    assert with_geo[0].thai_relevance.label == "thai"
    assert with_geo[0].thai_relevance.cultural_relevance is True
    general_image = next(image for image in real_images if image.domain is Domain.GENERAL_REAL)
    assert general_image.geo is None
    assert general_image.thai_relevance is not None
    assert general_image.thai_relevance.label == "unknown"
    assert general_image.categories == []
    for image in real_images:
        assert image.license.verification_method is VerificationMethod.SOURCE_API
    expected_image_ids = {"img_" + _sha256(row["image"]["bytes"])[:16] for row in _fixture_rows()[0]}
    assert {image.image_id for image in images} == expected_image_ids
    assert {record.qa_id for record in qa} == {
        _native_qa_id(question_id)
        for question_id in (
            QID_REAL_DIRECTION,
            QID_REAL_LABEL,
            QID_REAL_ORDERED,
            QID_RENDERED_DIRECTION,
            QID_RENDERED_ORDERED,
            QID_RENDERED_SET,
        )
    }
    assert "img_deadbeefdeadbeef" not in {image.image_id for image in images}
    assert result.manifest["counts"]["images"] == result.images
    assert result.manifest["counts"]["qa"] == result.qa
    assert result.manifest["counts"]["qa_by_split"] == result.qa_by_split
    assert result.manifest["package"] == {
        "dataset_version": "unified-v1.0.0",
        "schema_version": contract.UNIFIED_SCHEMA_VERSION,
    }
    assert result.manifest["sources"][contract.SOURCE_REAL]["revision"] == REAL_REVISION


def test_extract_images_writes_content_addressed_files(tmp_path: Path) -> None:
    result, _ = _recover_fixture(tmp_path, extract_images=True)
    images = list(read_jsonl(result.records_dir / "images.jsonl", ImageRecord))
    suffixes = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
    stored = 0
    for image in images:
        target = tmp_path / "data" / image.content.storage_path
        assert image.content.storage_path == f"images/{image.content.sha256}{suffixes[image.content.format]}"
        assert target.is_file()
        payload = target.read_bytes()
        assert hashlib.sha256(payload).hexdigest() == image.content.sha256
        assert len(payload) == image.content.bytes
        assert image.content.format == "PNG"
        stored += 1
    assert stored == 4
    assert len(list((tmp_path / "data" / "images").iterdir())) == 4
    second = recover_unified_records(
        tmp_path / "unified", tmp_path / "data", extract_images=True
    )
    assert second.images == result.images
    assert len(list((tmp_path / "data" / "images").iterdir())) == 4
    tampered = sorted((tmp_path / "data" / "images").iterdir())[0]
    tampered.write_bytes(b"not the image the row recorded")
    with pytest.raises(RecoveryError, match="already holds sha256"):
        recover_unified_records(tmp_path / "unified", tmp_path / "data", extract_images=True)


def test_corrupted_sha_in_row_is_refused(tmp_path: Path) -> None:
    images, qa_rows = _fixture_rows()
    images[0] = {**images[0], "sha256": "f" * 64}
    package = _write_package(tmp_path / "unified", images, qa_rows)
    data_root = tmp_path / "data"
    data_root.mkdir()
    with pytest.raises(RecoveryError, match="bytes hash to"):
        recover_unified_records(package, data_root)


def test_symbolic_answer_task_type_and_difficulty_mapping(tmp_path: Path) -> None:
    result, _ = _recover_fixture(tmp_path)
    records = _records_by_question(result)
    direction = records[_native_qa_id(QID_REAL_DIRECTION)]
    assert direction.answer_symbolic.type is AnswerType.DIRECTION
    assert direction.answer_symbolic.value == Direction.LEFT
    assert direction.symbolic_surfaces == {}
    assert direction.task_type is TaskType.RELATIVE_POSITION
    assert direction.reference_frame is ReferenceFrame.IMAGE
    assert direction.verification.verifier is VerifierKind.LLM
    assert direction.verification.checks[0].name == "source_accept"
    assert direction.verification.checks[0].detail == "automated_vlm_verification_tier_b"
    assert direction.generation.method == "program_first"
    assert direction.generation.generator_version == unified_recovery.RECOVERY_VERSION
    assert direction.generation.created_at == unified_recovery.RECOVERY_TIMESTAMP
    assert direction.difficulty.band is DifficultyBand.EASY
    assert direction.difficulty.overall == 0.25
    assert direction.difficulty.compositional == 0.125
    assert direction.difficulty.perceptual == 0.0
    assert direction.difficulty.linguistic == 0.0
    assert direction.template_id is None
    assert direction.required_objects == []
    label = records[_native_qa_id(QID_REAL_LABEL)]
    assert label.answer_symbolic.type is AnswerType.LABEL
    assert label.answer_symbolic.value == "o2"
    assert label.answer_symbolic.label_th == "ถ้วย"
    assert label.symbolic_surfaces == {"o2": ["ถ้วย"]}
    assert label.task_type is TaskType.LOGICAL_COMPOSITION
    ordered = records[_native_qa_id(QID_REAL_ORDERED)]
    assert ordered.answer_symbolic.type is AnswerType.ORDERED
    assert ordered.answer_symbolic.value == ["o1", "o2"]
    assert ordered.symbolic_surfaces == {"o1": ["ไม้ยืนต้น", "ต้นไม้"], "o2": ["เก้าอี้"]}
    assert ordered.task_type is TaskType.ORDERING
    assert ordered.difficulty.band is DifficultyBand.MEDIUM
    assert ordered.difficulty.overall == 0.5
    assert ordered.difficulty.compositional == 0.25
    rendered_direction = records[_native_qa_id(QID_RENDERED_DIRECTION)]
    assert rendered_direction.answer_symbolic.type is AnswerType.DIRECTION
    assert rendered_direction.answer_symbolic.value == Direction.RIGHT
    assert rendered_direction.symbolic_surfaces == {}
    assert rendered_direction.verification.verifier is VerifierKind.DETERMINISTIC
    assert rendered_direction.verification.checks[0].detail == "deterministic_scene_geometry"
    assert rendered_direction.template_id == "pair_lr"
    assert rendered_direction.required_objects == ["โดนัท", "เค้ก"]
    rendered_ordered = records[_native_qa_id(QID_RENDERED_ORDERED)]
    assert rendered_ordered.answer_symbolic.type is AnswerType.ORDERED
    assert rendered_ordered.answer_symbolic.value == ["obj:2", "obj:0"]
    assert rendered_ordered.symbolic_surfaces == {"obj:2": ["เค้ก"], "obj:0": ["โดนัท"]}
    assert rendered_ordered.task_type is TaskType.ORDERING
    assert rendered_ordered.reference_frame is ReferenceFrame.SCENE
    assert rendered_ordered.difficulty.band is DifficultyBand.HARD
    assert rendered_ordered.difficulty.overall == 0.75
    assert rendered_ordered.difficulty.compositional == 0.75
    assert rendered_ordered.template_id == "order_all"
    rendered_set = records[_native_qa_id(QID_RENDERED_SET)]
    assert rendered_set.answer_symbolic.type is AnswerType.SET
    assert rendered_set.answer_symbolic.value == ["image_plane:left", "scene_depth:front"]
    assert rendered_set.symbolic_surfaces == {"image_plane:left": ["ซ้าย"], "scene_depth:front": ["หน้า"]}
    assert rendered_set.task_type is TaskType.LOGICAL_COMPOSITION
    assert rendered_set.reference_frame is ReferenceFrame.IMAGE
    assert rendered_set.template_id == "both_axes"


def test_reasoning_and_program_reconstruction(tmp_path: Path) -> None:
    result, raw = _recover_fixture(tmp_path)
    raw_qa = {row["question_id"]: row for row in raw["qa"]}
    records = _records_by_question(result)
    train_direction = records[_native_qa_id(QID_REAL_DIRECTION)]
    assert raw_qa[QID_REAL_DIRECTION]["reasoning_trace_th"] is None
    assert train_direction.reasoning_th is None
    assert train_direction.program == raw_qa[QID_REAL_DIRECTION]["reasoning_program_text"]
    label = records[_native_qa_id(QID_REAL_LABEL)]
    assert label.reasoning_th is None
    assert label.program == raw_qa[QID_REAL_LABEL]["reasoning_program"]
    val_ordered = records[_native_qa_id(QID_REAL_ORDERED)]
    assert raw_qa[QID_REAL_ORDERED]["reasoning_trace_th"] is None
    assert val_ordered.reasoning_th == raw_qa[QID_REAL_ORDERED]["reasoning_program_text"]
    assert val_ordered.program == val_ordered.reasoning_th
    for question_id in (QID_RENDERED_DIRECTION, QID_RENDERED_ORDERED, QID_RENDERED_SET):
        rendered = records[_native_qa_id(question_id)]
        assert rendered.reasoning_th == raw_qa[question_id]["reasoning_trace_th"]
        assert rendered.program == raw_qa[question_id]["reasoning_program_text"]


def test_duplicate_native_image_ids_are_refused(tmp_path: Path) -> None:
    colliding_payload = _png((1, 2, 3))
    other_payload = _png((4, 5, 6))
    rows = [
        _real_image_row(colliding_payload, source_image_id="sp3d_duplicate_probe"),
        _real_image_row(other_payload, source_image_id="img_" + _sha256(colliding_payload)[:16]),
    ]
    package = _write_package(tmp_path / "unified", rows, [])
    data_root = tmp_path / "data"
    data_root.mkdir()
    with pytest.raises(RecoveryError, match="both map to native image id"):
        recover_unified_records(package, data_root)


def test_unknown_real_source_enum_is_refused(tmp_path: Path) -> None:
    payload = _png((7, 8, 9))
    row = _real_image_row(payload, source_image_id="img_" + _sha256(payload)[:16])
    metadata = json.loads(row["source_metadata_json"])
    metadata["source"] = "flickr_v2"
    row = {**row, "source_metadata_json": _json(metadata)}
    package = _write_package(tmp_path / "unified", [row], [])
    data_root = tmp_path / "data"
    data_root.mkdir()
    with pytest.raises(RecoveryError, match="flickr_v2"):
        recover_unified_records(package, data_root)


def test_manifest_is_deterministic_across_two_runs(tmp_path: Path) -> None:
    images, qa_rows = _fixture_rows()
    package = _write_package(tmp_path / "unified", images, qa_rows, quarantine_rows=[_quarantine_row()])
    first_root = tmp_path / "first"
    second_root = tmp_path / "second"
    first_root.mkdir()
    second_root.mkdir()
    first = recover_unified_records(package, first_root, extract_images=False)
    second = recover_unified_records(package, second_root, extract_images=False)
    first_manifest = (first.records_dir / "recovery.manifest.json").read_bytes()
    second_manifest = (second.records_dir / "recovery.manifest.json").read_bytes()
    assert first_manifest == second_manifest
    assert (first.records_dir / "images.jsonl").read_bytes() == (second.records_dir / "images.jsonl").read_bytes()
    assert (first.records_dir / "qa.jsonl").read_bytes() == (second.records_dir / "qa.jsonl").read_bytes()
    manifest = first.manifest
    assert manifest["image_ids_sha256"] == second.manifest["image_ids_sha256"]
    assert manifest["qa_ids_sha256"] == second.manifest["qa_ids_sha256"]
    assert manifest["counts"] == second.manifest["counts"]
    assert manifest["records"] == second.manifest["records"]
    assert manifest["recovery_version"] == unified_recovery.RECOVERY_VERSION
    assert manifest["reconstruction"] == list(unified_recovery.RECONSTRUCTION)
    assert manifest["extract_images"] is False
    for entry, name, rows in (
        (manifest["records"][0], "images.jsonl", first.images),
        (manifest["records"][1], "qa.jsonl", first.qa),
    ):
        target = first.records_dir / name
        assert entry["path"] == f"records/{name}"
        assert entry["rows"] == rows
        assert entry["bytes"] == target.stat().st_size
        assert entry["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()


def test_structural_mappings_cover_the_unified_contract() -> None:
    assert set(unified_recovery._TASK_TYPES) == set(contract.TASK_TYPES)
    assert set(unified_recovery._ANSWER_TYPES) == set(contract.ANSWER_TYPES)
    assert set(unified_recovery._DIFFICULTY_BANDS) == set(contract.STRUCTURAL_BANDS)
    assert set(unified_recovery._STRUCTURAL_SCORES) == set(contract.STRUCTURAL_BANDS)
    assert set(unified_recovery._REFERENCE_FRAMES) == set(contract.REFERENCE_FRAMES) - {"none"}


@pytest.mark.skipif(
    not (BUILT_PACKAGE / "metadata" / "manifest.json").is_file(),
    reason="the built unified package is not present under data_store/unified_v1",
)
def test_recovery_from_the_built_unified_package(tmp_path: Path) -> None:
    result = recover_unified_records(
        BUILT_PACKAGE,
        tmp_path,
        extract_images=False,
        limit_qa=200,
    )
    assert result.images > 0
    assert result.qa <= 200
    images = list(read_jsonl(result.records_dir / "images.jsonl", ImageRecord))
    qa = list(read_jsonl(result.records_dir / "qa.jsonl", QARecord))
    assert len(images) == result.images
    assert len(qa) == result.qa
    for record in qa:
        record.validate()
    print(f"images_by_source={result.images_by_source}")
    print(f"qa_by_source={result.qa_by_source}")
    print(f"qa_by_split={result.qa_by_split}")
