"""Corrected-package tests: a tiny synthetic v1.0.0 package, the v1.1.0 build, refusals and determinism.

The fixture is a complete v1.0.0 package (tables, metadata, card and checksums) written by the
package writer itself, so the corrected builder reads the same document shapes it will read from
the published volume. Three questions cover the three outcomes: a repairable yes/no direction
question, an unrepairable yes/no label question that must be quarantined, and an already
well-posed rendered ordering question that must be left untouched.
"""

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

corrections = pytest.importorskip("thai_spatial.data.unified.corrections")
contract = pytest.importorskip("thai_spatial.data.unified.contract")
corrected_package = pytest.importorskip("thai_spatial.data.unified.corrected_package")
dataset_card = pytest.importorskip("thai_spatial.data.unified.dataset_card")
package = pytest.importorskip("thai_spatial.data.unified.package")
build_module = pytest.importorskip("thai_spatial.data.unified.build")
build_corrected_cli = pytest.importorskip("scripts.build_corrected_dataset")

REAL_REPO = "SmartWhatt/thai-spatial-real-frozen"
REAL_REVISION = "0262f5c14eed9ffda4d4656513187aa7a73d41f9"
RENDERED_REPO = "Gal1leo2425/Thai-Spatial-3D"
RENDERED_REVISION = "c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4"

RENDERED_INSTRUCTION = (
    "ตอบโดยเขียนชื่อวัตถุเรียงกันคั่นด้วย -> แล้วตามด้วยความสัมพันธ์ในวงเล็บ "
    "ลูกศรเรียงจากซ้ายไปขวา หรือจากใกล้กล้องไปไกลกล้อง"
)


def _json(value: Any) -> str:
    """A canonical JSON cell, exactly as the unified builder writes it."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _entity(symbolic: str, label_th: str) -> dict[str, str]:
    """One answer entity."""
    return {"symbolic": symbolic, "label_th": label_th}


def _image_row(*, source: str, source_image_id: str, split: str, image_bytes: bytes) -> dict[str, Any]:
    """One unified image row; the bytes are tiny because nothing here decodes them."""
    rendered = source == contract.SOURCE_RENDERED
    return {
        "image_id": f"{source}:{source_image_id}",
        "source": source,
        "source_image_id": source_image_id,
        "domain": "rendered" if rendered else "thai_real",
        "scene_group_id": f"{source}:{source_image_id}",
        "split": split,
        "source_split": split,
        "sha256": hashlib.sha256(image_bytes).hexdigest(),
        "width": 8,
        "height": 8,
        "image_format": "png",
        "dhash": None,
        "license_id": "cc0",
        "license_name": "CC0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "license_decision": "allow",
        "attribution_text": None,
        "author": None,
        "credit": None,
        "source_page_url": None,
        "image": {"bytes": image_bytes, "path": None},
        "provenance_json": _json(
            {
                "source_repo": RENDERED_REPO if rendered else REAL_REPO,
                "source_revision": RENDERED_REVISION if rendered else REAL_REVISION,
                "source_image_id": source_image_id,
            }
        ),
        "source_metadata_json": _json({"dataset": "fixture"}),
    }


def _scene_row(*, image_id: str) -> dict[str, Any]:
    """One unified rendered scene row."""
    return {
        "scene_id": "rendered:scene_000001",
        "image_id": image_id,
        "source": contract.SOURCE_RENDERED,
        "scene_group_id": image_id,
        "camera_json": _json({"location": [0.0, 1.5, 4.0]}),
        "environment_json": _json({"background": "hdri"}),
        "objects_json": _json([{"id": "obj:0"}, {"id": "obj:1"}]),
        "geometry_calibrated": True,
        "scene_json": _json({"camera": {"location": [0.0, 1.5, 4.0]}, "objects": [{"id": "obj:0"}]}),
        "provenance_json": _json({"source_repo": RENDERED_REPO, "source_revision": RENDERED_REVISION}),
    }


def _qa_row(
    *,
    question_id: str,
    image_id: str,
    source: str,
    split: str,
    question_th: str,
    answer_th: str,
    answer: dict[str, Any],
    answer_type: str,
    task_type: str = "relative_position",
    reference_frame: str = "image_plane",
    program: dict[str, Any] | None = None,
    structural_difficulty: str = "elementary",
) -> dict[str, Any]:
    """One unified v1.0.0 QA row in exactly the contract's columns."""
    rendered = source == contract.SOURCE_RENDERED
    if rendered:
        metadata: dict[str, Any] = {
            "answer_parts": [],
            "instruction": RENDERED_INSTRUCTION,
            "level": "medium",
            "n_objects": 3,
            "question_type": "ordering_x",
        }
    else:
        metadata = {"contract_status": "ok", "objects": [], "program": program if program is not None else {}}
    row: dict[str, Any] = {
        "question_id": question_id,
        "image_id": image_id,
        "source": source,
        "domain": "rendered" if rendered else "thai_real",
        "scene_group_id": image_id,
        "split": split,
        "source_split": split,
        "task_type": task_type,
        "answer_type": answer_type,
        "reference_frame": reference_frame,
        "question_th": question_th,
        "answer_th": answer_th,
        "instruction_th": RENDERED_INSTRUCTION if rendered else None,
        "answer_symbolic": _json(answer),
        "answer_entities_json": None,
        "reasoning_trace_th": "จากภาพเห็นได้ชัดว่าวัตถุทั้งสองวางเรียงกันตามที่เฉลยระบุ" if rendered else None,
        "reasoning_program": _json(program) if program is not None else None,
        "reasoning_program_text": "relation(subject, reference)" if program is not None else None,
        "reasoning_operations_json": _json(["locate", "compare"]),
        "spatial_skills_json": _json(["relative_position"]),
        "structural_difficulty": structural_difficulty,
        "structural_constraints": 1,
        "structural_score": 0.25,
        "empirical_difficulty": None,
        "ground_truth_method": (
            "deterministic_scene_geometry" if rendered else "automated_vlm_verification_tier_b"
        ),
        "confidence_tier": "exact" if rendered else "high",
        "quality_tags_json": _json(["not_human_verified"]),
        "provenance_json": _json(
            {
                "source_repo": RENDERED_REPO if rendered else REAL_REPO,
                "source_revision": RENDERED_REVISION if rendered else REAL_REVISION,
                "source_qa_id": question_id.split(":", 1)[-1],
                "source_image_id": image_id.split(":", 1)[-1],
            }
        ),
        "source_metadata_json": _json(metadata),
    }
    contract.validate_qa_row(row)
    return row


def _repairable_direction_row() -> dict[str, Any]:
    """A real yes/no direction question the deterministic template can rebuild."""
    return _qa_row(
        question_id="real:qa_direction_0001",
        image_id="real:img_0001",
        source=contract.SOURCE_REAL,
        split="val",
        question_th="แก้วน้ำอยู่ด้านบนของจานหรือไม่?",
        answer_th="ด้านบน",
        answer_type="direction",
        answer={
            "kind": "direction",
            "value": "above",
            "frame": "image_plane",
            "axis": "y",
            "subject": _entity("o1", "แก้วน้ำ"),
            "reference": _entity("o2", "จาน"),
        },
        program={"kind": "relation", "answer": "above", "axis": "y"},
    )


def _quarantined_label_row() -> dict[str, Any]:
    """A real yes/no label question whose recorded answer carries no between-anchors."""
    return _qa_row(
        question_id="real:qa_label_0001",
        image_id="real:img_0001",
        source=contract.SOURCE_REAL,
        split="val",
        question_th="พริกแห้งอยู่ระหว่างกระเทียมกับถุงพลาสติกหรือไม่?",
        answer_th="พริกแห้ง",
        answer_type="label",
        answer={"kind": "label", "value": "obj:2", "label_th": "พริกแห้ง"},
        task_type="logical_composition",
        program={"kind": "between", "answer": "พริกแห้ง", "subject": "obj:2", "axis": "x"},
    )


def _well_posed_rendered_row() -> dict[str, Any]:
    """A rendered ordering question whose wording already matches its answer type."""
    return _qa_row(
        question_id="rendered:sp3d_000001:hard",
        image_id="rendered:sp3d_000001",
        source=contract.SOURCE_RENDERED,
        split="test",
        question_th="จงเรียงลำดับ เค้ก, ทรงกลมสีฟ้า และ โดนัทสีส้ม จากซ้ายไปขวา",
        answer_th="ทรงกลมสีฟ้า -> โดนัทสีส้ม -> เค้ก",
        answer_type="ordered",
        answer={
            "kind": "ordered",
            "frame": "image_plane",
            "axis": "x",
            "items": [_entity("obj:3", "ทรงกลมสีฟ้า"), _entity("obj:0", "โดนัทสีส้ม"), _entity("obj:2", "เค้ก")],
        },
        task_type="ordering",
    )


def _old_quarantine_row() -> dict[str, Any]:
    """One pre-existing exclusion row, copied verbatim into the corrected package."""
    return {
        "source": "real",
        "source_record_id": "img_0000",
        "record_kind": "image",
        "reason": "image_missing",
        "detail_json": _json({"detail": "no eligible question"}),
        "provenance_json": _json({"source": "real", "source_repo": REAL_REPO, "source_revision": REAL_REVISION}),
    }


def _write_table(path: Path, rows: list[dict[str, Any]], schema: pa.Schema) -> Path:
    """Write one Parquet shard."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="snappy")
    return path


def _count(rows: list[dict[str, Any]], column: str) -> dict[str, int]:
    """Sorted value counts of one column."""
    return dict(sorted(Counter(str(row[column]) for row in rows).items()))


def _nested_count(rows: list[dict[str, Any]], outer: str, inner: str) -> dict[str, dict[str, int]]:
    """Sorted nested value counts of two columns."""
    counts: dict[str, Counter[str]] = {}
    for row in rows:
        counts.setdefault(str(row[outer]), Counter())[str(row[inner])] += 1
    return {key: dict(sorted(counter.items())) for key, counter in sorted(counts.items())}


def _fixture_stats(
    *,
    images: list[dict[str, Any]],
    qa_rows: list[dict[str, Any]],
    scene_count: int,
    quarantine_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """The v1.0.0 statistics block the package writer and card read."""
    image_ids = {row["image_id"] for row in images}
    qa_image_ids = {row["image_id"] for row in qa_rows}
    skill_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    tag_by_source: dict[str, Counter[str]] = {}
    for row in qa_rows:
        skill_counts.update(json.loads(row["spatial_skills_json"]))
        tags = json.loads(row["quality_tags_json"])
        tag_counts.update(tags)
        tag_by_source.setdefault(row["source"], Counter()).update(tags)
    images_by_source = _count(images, "source")
    return {
        "seed": 42,
        "images": len(images),
        "qa": len(qa_rows),
        "scenes": scene_count,
        "quarantined": len(quarantine_rows),
        "image_bytes": sum(len(row["image"]["bytes"]) for row in images),
        "images_by_source": images_by_source,
        "qa_by_source": _count(qa_rows, "source"),
        "images_by_split": _count(images, "split"),
        "qa_by_split": _count(qa_rows, "split"),
        "images_by_domain": _count(images, "domain"),
        "qa_by_domain": _count(qa_rows, "domain"),
        "qa_by_task_type": _count(qa_rows, "task_type"),
        "qa_by_answer_type": _count(qa_rows, "answer_type"),
        "qa_by_reference_frame": _count(qa_rows, "reference_frame"),
        "qa_by_structural_difficulty": _count(qa_rows, "structural_difficulty"),
        "qa_by_structural_difficulty_by_source": _nested_count(qa_rows, "source", "structural_difficulty"),
        "qa_by_source_and_split": _nested_count(qa_rows, "source", "split"),
        "qa_by_confidence_tier": _count(qa_rows, "confidence_tier"),
        "qa_by_ground_truth_method": _count(qa_rows, "ground_truth_method"),
        "qa_by_skill": dict(sorted(skill_counts.items())),
        "qa_by_quality_tag": dict(sorted(tag_counts.items())),
        "qa_by_quality_tag_by_source": {
            source: dict(sorted(counter.items())) for source, counter in sorted(tag_by_source.items())
        },
        "qa_with_reasoning_trace": sum(1 for row in qa_rows if row["reasoning_trace_th"]),
        "qa_with_program": sum(1 for row in qa_rows if row["reasoning_program"]),
        "qa_with_empirical_difficulty": 0,
        "images_by_format": _count(images, "image_format"),
        "images_by_license": _count(images, "license_id"),
        "image_dimensions": {
            f"{row['width']}x{row['height']}": sum(
                1 for other in images if (other["width"], other["height"]) == (row["width"], row["height"])
            )
            for row in images
        },
        "images_without_qa": len(image_ids - qa_image_ids),
        "program_agreement": {
            "total": 0,
            "executed": 0,
            "agreed": 0,
            "disagreement": 0,
            "not_executable": 0,
            "symbolic_invalid": 0,
        },
        "quarantine_reasons": {
            f"{row['source']}:{row['reason']}": sum(
                1 for other in quarantine_rows if (other["source"], other["reason"]) == (row["source"], row["reason"])
            )
            for row in quarantine_rows
        },
        "duplicate_sha_across_sources": [],
        "duplicate_sha_within_source": [],
        "near_duplicate_pairs": [],
        "near_duplicate_pair_count": 0,
        "group_isolation_violations": [],
        "images_by_source_and_split": _nested_count(images, "source", "split"),
    }


def _build_source_package(root: Path) -> Path:
    """Write a complete, checksum-verified synthetic v1.0.0 package and return its directory."""
    images = [
        _image_row(source=contract.SOURCE_REAL, source_image_id="img_0001", split="val", image_bytes=b"real-image"),
        _image_row(
            source=contract.SOURCE_RENDERED,
            source_image_id="sp3d_000001",
            split="test",
            image_bytes=b"rendered-image",
        ),
    ]
    qa_rows = [_repairable_direction_row(), _quarantined_label_row(), _well_posed_rendered_row()]
    scenes = [_scene_row(image_id="rendered:sp3d_000001")]
    quarantine_rows = [_old_quarantine_row()]
    image_files = [_write_table(root / "images" / "images-00000.parquet", images, contract.image_table_schema())]
    qa_files = [
        _write_table(root / "qa" / "val-00000.parquet", qa_rows[:2], contract.qa_table_schema()),
        _write_table(root / "qa" / "test-00000.parquet", qa_rows[2:], contract.qa_table_schema()),
    ]
    scene_files = [_write_table(root / "scenes" / "scenes-00000.parquet", scenes, contract.scene_table_schema())]
    quarantine_files = [
        _write_table(
            root / "quarantine" / "excluded-00000.parquet", quarantine_rows, contract.exclusion_table_schema()
        )
    ]
    stats = _fixture_stats(images=images, qa_rows=qa_rows, scene_count=len(scenes), quarantine_rows=quarantine_rows)
    result = build_module.BuildResult(
        out_dir=root,
        dataset_version=contract.UNIFIED_SCHEMA_VERSION.replace("unified/", "unified-v"),
        counts={"images": 2, "qa": 3, "scenes": 1, "quarantined": 1},
        splits={
            "train": {"images": 0, "qa": 0},
            "val": {"images": 1, "qa": 2},
            "test": {"images": 1, "qa": 1},
        },
        quarantined={"real:image_missing": 1},
        table_files={"images": image_files, "qa": qa_files, "scenes": scene_files, "quarantine": quarantine_files},
        stats=stats,
        exclusions_file=quarantine_files[0],
        sources={
            "real": {"repo": REAL_REPO, "revision": REAL_REVISION},
            "rendered": {"repo": RENDERED_REPO, "revision": RENDERED_REVISION},
        },
    )
    metadata = package.write_package_metadata(result)
    dataset_card.write_dataset_card(
        root,
        manifest=metadata.manifest,
        stats=metadata.stats,
        membership=metadata.membership,
        licenses=metadata.licenses,
    )
    package.write_package_checksums(root)
    package.verify_package_files(root)
    return root


def _read_qa_rows(out_dir: Path) -> list[dict[str, Any]]:
    """Every published corrected QA row, in shard order."""
    return [
        row
        for path in sorted((out_dir / "qa").glob("*.parquet"))
        for row in pq.read_table(path).to_pylist()
    ]


def _read_exclusion_rows(out_dir: Path) -> list[dict[str, Any]]:
    """Every quarantine row, in shard order."""
    return [
        row
        for path in sorted((out_dir / "quarantine").glob("*.parquet"))
        for row in pq.read_table(path).to_pylist()
    ]


def _source_qa_rows(source: Path) -> list[dict[str, Any]]:
    """Every v1.0.0 QA row, in shard order."""
    return [
        row
        for path in sorted((source / "qa").glob("*.parquet"))
        for row in pq.read_table(path).to_pylist()
    ]


def test_builds_corrected_package_from_v1_0_0(tmp_path: Path) -> None:
    """The build repairs, quarantines and copies as specified, then verifies its own metadata."""
    source = _build_source_package(tmp_path / "source")
    out = tmp_path / "corrected"
    result = corrected_package.build_corrected_package(source, out, copy_images=False)

    for name in (*corrected_package.TABLE_DIRS, package.METADATA_DIR):
        assert (out / name).is_dir()
    for name in ("manifest.json", "checksums.json", "corrections.manifest.json", "stats.json", "schema.json"):
        assert (out / "metadata" / name).is_file()
    assert (out / "README.md").is_file()
    assert (out / "metadata" / "images_not_copied.json").is_file()

    expected_schema = corrections.corrected_table_schema(contract.qa_table_schema()).names
    rows = _read_qa_rows(out)
    for path in sorted((out / "qa").glob("*.parquet")):
        assert pq.ParquetFile(path).schema_arrow.names == expected_schema
    by_id = {row["question_id"]: row for row in rows}
    assert sorted(by_id) == ["real:qa_direction_0001", "rendered:sp3d_000001:hard"]
    repaired = by_id["real:qa_direction_0001"]
    assert repaired["question_th"] == "เมื่อเทียบกับ จาน แล้ว แก้วน้ำ อยู่ด้านบนหรือด้านล่าง?"
    assert repaired["question_th_original"] == "แก้วน้ำอยู่ด้านบนของจานหรือไม่?"
    assert repaired["question_correction_method"] == "program_direction_seeking_template"
    assert repaired["question_correction_reason"] == "yes_no_phrasing_with_direction_answer"
    assert repaired["question_contract"] == "direction_seeking"
    assert repaired["question_semantics_consistent"] is True
    assert repaired["well_posed_original"] is False
    untouched = by_id["rendered:sp3d_000001:hard"]
    assert untouched["question_th"] == "จงเรียงลำดับ เค้ก, ทรงกลมสีฟ้า และ โดนัทสีส้ม จากซ้ายไปขวา"
    assert untouched["question_th_original"] is None
    assert untouched["well_posed_original"] is True

    exclusion_rows = _read_exclusion_rows(out)
    new_exclusions = [row for row in exclusion_rows if row["reason"].startswith("question_semantics:")]
    assert len(new_exclusions) == 1
    assert new_exclusions[0]["reason"] == "question_semantics:missing_anchors"
    assert new_exclusions[0]["source"] == "real"
    assert new_exclusions[0]["source_record_id"] == "real:qa_label_0001"
    detail = json.loads(new_exclusions[0]["detail_json"])
    assert detail["question_th"] == "พริกแห้งอยู่ระหว่างกระเทียมกับถุงพลาสติกหรือไม่?"
    assert "anchor" in detail["detail"]
    assert json.loads(new_exclusions[0]["provenance_json"])["source_revision"] == REAL_REVISION
    assert any(row["reason"] == "image_missing" for row in exclusion_rows)

    assert result.counts == {"images": 2, "qa": 2, "scenes": 1, "quarantined": 2}
    assert result.corrected["total"] == 1
    assert result.corrected["direction"] == 1
    assert result.quarantined == {"total": 1, "missing_anchors": 1}

    manifest = json.loads((out / "metadata" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset_version"] == "unified-v1.1.0"
    assert manifest["schema_version"] == "unified/1.1.0"
    assert manifest["counts"] == {"images": 2, "qa": 2, "scenes": 1, "quarantined": 2}
    assert manifest["splits"]["val"] == {"images": 1, "qa": 1}
    assert manifest["splits"]["test"] == {"images": 1, "qa": 1}
    assert manifest["supersedes"]["dataset_version"] == "unified-v1.0.0"
    assert manifest["quarantined"] == {
        "real:image_missing": 1,
        "real:question_semantics:missing_anchors": 1,
    }
    assert manifest["question_corrections"]["summary"] == corrections.correct_rows(_source_qa_rows(source))[2]
    assert manifest["question_corrections"]["columns"] == list(corrections.CORRECTION_COLUMNS)
    assert manifest["totals"]["files"] == len(manifest["files"])
    assert manifest["totals"]["rows"] == sum(entry["rows"] for entry in manifest["files"])

    stats = json.loads((out / "metadata" / "stats.json").read_text(encoding="utf-8"))
    assert stats["qa"] == 2
    assert stats["qa_by_source"] == {"real": 1, "rendered": 1}
    assert stats["quarantine_reasons"] == manifest["quarantined"]
    assert stats["package"]["dataset_version"] == "unified-v1.1.0"
    assert stats["question_corrections"]["summary"]["corrected"]["total"] == 1
    for preserved in ("program_agreement", "duplicate_sha_across_sources", "images_by_license", "image_bytes"):
        assert preserved in stats

    membership = json.loads((out / "metadata" / "source_membership.json").read_text(encoding="utf-8"))
    assert membership["schema_version"] == "unified/1.1.0"
    assert membership["dataset_version"] == "unified-v1.1.0"
    assert membership["sources"]["real"]["qa"] == 1
    assert membership["sources"]["rendered"]["qa"] == 1
    assert membership["sources"]["real"]["question_id_set_sha256"] == hashlib.sha256(
        b"real:qa_direction_0001"
    ).hexdigest()

    schema_document = json.loads((out / "metadata" / "schema.json").read_text(encoding="utf-8"))
    assert schema_document["schema_version"] == "unified/1.1.0"
    assert schema_document["tables"]["qa"]["columns"][-6:] == list(corrections.CORRECTION_COLUMNS)
    schema_markdown = (out / "metadata" / "schema.md").read_text(encoding="utf-8")
    assert "## Question-semantics correction (v1.1.0)" in schema_markdown
    for column in corrections.CORRECTION_COLUMNS:
        assert f"`{column}`" in schema_markdown
    quality_report = (out / "metadata" / "quality_report.md").read_text(encoding="utf-8")
    assert "## Question-semantics correction" in quality_report
    assert "missing_anchors" in quality_report
    assert "well_posed_original" in quality_report
    assert "yes/no-phrased" in quality_report
    assert "program_direction_seeking_template" in quality_report
    halo_adapter = (out / "metadata" / "halo_adapter.md").read_text(encoding="utf-8")
    assert "question_th_original" in halo_adapter

    card = (out / "README.md").read_text(encoding="utf-8")
    assert card.startswith("---\n")
    assert "## Version 1.1.0 — question-semantics correction" in card
    assert "- Dataset version: `unified-v1.1.0`" in card
    assert "- Schema version: `unified/1.1.0`" in card
    assert "question_th_original" in card
    assert "1 question(s)" in card

    checksums = json.loads((out / "metadata" / "checksums.json").read_text(encoding="utf-8"))
    assert package.verify_package_files(out) == checksums["files"]
    assert (out / "metadata" / "licenses.json").read_bytes() == (source / "metadata" / "licenses.json").read_bytes()
    assert (out / "metadata" / "loading_example.py").read_bytes() == (
        source / "metadata" / "loading_example.py"
    ).read_bytes()

    corrections_manifest = json.loads((out / "metadata" / "corrections.manifest.json").read_text(encoding="utf-8"))
    assert corrections_manifest["dataset_version"] == "unified-v1.1.0"
    assert corrections_manifest["source_revisions"] == {"real": REAL_REVISION, "rendered": RENDERED_REVISION}
    assert corrections_manifest["summary"]["quarantined"] == {"missing_anchors": 1, "total": 1}

    second = corrected_package.build_corrected_package(source, tmp_path / "corrected-again", copy_images=False)
    assert second.counts == result.counts
    first_files = sorted(path.relative_to(out) for path in out.rglob("*") if path.is_file())
    second_files = sorted(path.relative_to(second.out_dir) for path in second.out_dir.rglob("*") if path.is_file())
    assert first_files == second_files
    for relative in first_files:
        assert (out / relative).read_bytes() == (second.out_dir / relative).read_bytes()


def test_copies_image_and_scene_shards_verbatim(tmp_path: Path) -> None:
    """A normal build copies the payload shards byte-for-byte and records them in the manifest."""
    source = _build_source_package(tmp_path / "source")
    out = tmp_path / "copied"
    result = corrected_package.build_corrected_package(source, out)
    for table in ("images", "scenes"):
        for path in sorted((source / table).glob("*.parquet")):
            copied = out / table / path.name
            assert copied.read_bytes() == path.read_bytes()
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    recorded = {entry["path"]: entry for entry in manifest["files"]}
    assert "images/images-00000.parquet" in recorded
    assert "scenes/scenes-00000.parquet" in recorded
    assert manifest["totals"]["rows"] == 2 + 2 + 1 + 2
    package.verify_package_files(out)


def test_refuses_invalid_sources_and_targets(tmp_path: Path) -> None:
    """A missing source piece, a checksum mismatch and a non-empty target are all refused."""
    source = _build_source_package(tmp_path / "source")
    valid_out = tmp_path / "fine"
    corrected_package.build_corrected_package(source, valid_out, copy_images=False)

    broken = tmp_path / "broken-manifest"
    broken.mkdir()
    (broken / "metadata").mkdir()
    for name in corrected_package.TABLE_DIRS:
        (broken / name).mkdir()
    with pytest.raises(FileNotFoundError, match=r"manifest\.json"):
        corrected_package.build_corrected_package(broken, tmp_path / "out-a", copy_images=False)

    missing_qa = tmp_path / "missing-qa"
    missing_qa.mkdir()
    (missing_qa / "metadata").mkdir()
    (missing_qa / "images").mkdir()
    (missing_qa / "scenes").mkdir()
    (missing_qa / "quarantine").mkdir()
    with pytest.raises(FileNotFoundError, match="qa/"):
        corrected_package.build_corrected_package(missing_qa, tmp_path / "out-b", copy_images=False)

    tampered = tmp_path / "tampered"
    tampered.mkdir()
    for name in ("images", "qa", "scenes", "quarantine", "metadata"):
        (tampered / name).mkdir()
    for path in source.rglob("*"):
        if path.is_file():
            target = tampered / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    with (tampered / "qa" / "val-00000.parquet").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="checksum mismatch"):
        corrected_package.build_corrected_package(tampered, tmp_path / "out-c", copy_images=False)

    occupied = tmp_path / "occupied"
    occupied.mkdir()
    (occupied / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not empty"):
        corrected_package.build_corrected_package(source, occupied, copy_images=False)


def test_cli_builds_metadata_without_images(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The CLI exposes the metadata-only build and returns a machine-readable summary."""
    source = _build_source_package(tmp_path / "source")
    out = tmp_path / "cli-out"
    exit_code = build_corrected_cli.main(
        ["--source-package", str(source), "--out-dir", str(out), "--skip-images"]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    printed = json.loads(stdout[stdout.index("{\n") :])
    assert printed["counts"] == {"images": 2, "qa": 2, "scenes": 1, "quarantined": 2}
    assert printed["copied_images"] is False
    package.verify_package_files(out)
    assert (out / "metadata" / "images_not_copied.json").is_file()

    exit_code = build_corrected_cli.main(
        ["--source-package", str(source), "--out-dir", str(out), "--skip-images"]
    )
    assert exit_code == 2
    assert "not empty" in capsys.readouterr().err


def test_qa_shard_writer_bounds_and_names_shards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Corrected QA rows are written in split order as `<split>-<index:05d>.parquet` of bounded size."""
    schema = corrections.corrected_table_schema(contract.qa_table_schema())
    plain = [_repairable_direction_row() for _ in range(7)]
    for index, row in enumerate(plain):
        row["question_id"] = f"real:qa_direction_{index:04d}"
    corrected, quarantine, _ = corrections.correct_rows(plain)
    assert quarantine == []
    monkeypatch.setattr(corrected_package, "QA_SHARD_ROWS", 3)
    writer = corrected_package._QaShardWriter(tmp_path / "qa", "val", schema)
    for row in corrected:
        writer.add([row])
    paths = writer.close()
    assert [path.name for path in paths] == ["val-00000.parquet", "val-00001.parquet", "val-00002.parquet"]
    assert [pq.ParquetFile(path).metadata.num_rows for path in paths] == [3, 3, 1]
    written = [row["question_id"] for path in paths for row in pq.read_table(path).to_pylist()]
    assert written == [row["question_id"] for row in corrected]


def test_builds_from_a_source_without_checksums(tmp_path: Path) -> None:
    """An older package is verified by its recorded sizes and row counts, so it can still be upgraded."""
    source = _build_source_package(tmp_path / "source")
    (source / "metadata" / "checksums.json").unlink()
    out = tmp_path / "legacy-out"
    result = corrected_package.build_corrected_package(source, out, copy_images=False)
    assert result.counts == {"images": 2, "qa": 2, "scenes": 1, "quarantined": 2}
    package.verify_package_files(out)

    stale = tmp_path / "stale"
    shutil.copytree(source, stale)
    manifest_path = stale / "metadata" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][0]["bytes"] += 1
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    manifest_path.write_text(manifest_text, encoding="utf-8")
    with pytest.raises(ValueError, match="bytes"):
        corrected_package.build_corrected_package(stale, tmp_path / "out-stale", copy_images=False)


def test_refuses_a_source_on_another_release(tmp_path: Path) -> None:
    """The builder only upgrades the release it was told to expect."""
    source = _build_source_package(tmp_path / "source")
    with pytest.raises(ValueError, match="dataset_version"):
        corrected_package.build_corrected_package(
            source, tmp_path / "wrong-base", source_dataset_version="unified-v0.9.0", copy_images=False
        )
