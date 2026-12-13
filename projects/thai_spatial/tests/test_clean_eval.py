"""Clean-evaluation tests: repaired rows excluded, sealed test document, native-id bridge and CLI.

The fixture is a set of corrected v1.1.0 QA rows in both splits: one repaired yes/no direction
question per split (which the clean sets must exclude) and one already well-posed real boolean
question plus one rendered ordering question per split (the eligible pool).
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

corrections = pytest.importorskip("thai_spatial.data.unified.corrections")
contract = pytest.importorskip("thai_spatial.data.unified.contract")
clean_eval = pytest.importorskip("thai_spatial.data.unified.clean_eval")
combined = pytest.importorskip("thai_spatial.evaluation.combined")
build_clean_cli = pytest.importorskip("scripts.build_clean_eval")

REAL_REPO = "SmartWhatt/thai-spatial-real-frozen"
REAL_REVISION = "0262f5c14eed9ffda4d4656513187aa7a73d41f9"
RENDERED_REPO = "Gal1leo2425/Thai-Spatial-3D"
RENDERED_REVISION = "c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4"

RENDERED_INSTRUCTION = (
    "ตอบโดยเขียนชื่อวัตถุเรียงกันคั่นด้วย -> แล้วตามด้วยความสัมพันธ์ในวงเล็บ "
    "ลูกศรเรียงจากซ้ายไปขวา หรือจากใกล้กล้องไปไกลกล้อง"
)


def _json(value: Any) -> str:
    """A canonical JSON cell."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _entity(symbolic: str, label_th: str) -> dict[str, str]:
    """One answer entity."""
    return {"symbolic": symbolic, "label_th": label_th}


def _contract_row(
    *,
    question_id: str,
    image_id: str,
    source: str,
    split: str,
    answer_type: str,
    question_th: str,
    answer_th: str,
    answer: dict[str, Any],
    program: dict[str, Any],
    task_type: str = "relative_position",
    reference_frame: str = "image_plane",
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
        metadata = {"contract_status": "ok", "objects": [], "program": program}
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
        "reasoning_program": _json(program),
        "reasoning_program_text": "relation(subject, reference)",
        "reasoning_operations_json": _json(["locate", "compare"]),
        "spatial_skills_json": _json(["relative_position"]),
        "structural_difficulty": "elementary",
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


def _repaired_direction_row(split: str) -> dict[str, Any]:
    """A malformed yes/no direction question the corrections must repair and clean eval excludes."""
    image_id = f"real:img_{split}_direction"
    return _contract_row(
        question_id=f"real:qa_{split}_direction_bad",
        image_id=image_id,
        source=contract.SOURCE_REAL,
        split=split,
        answer_type="direction",
        question_th="แก้วน้ำอยู่ด้านบนของจานหรือไม่?",
        answer_th="ด้านบน",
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


def _well_posed_boolean_row(split: str) -> dict[str, Any]:
    """A real yes/no question whose gold really is boolean: already well posed."""
    image_id = f"real:img_{split}_boolean"
    return _contract_row(
        question_id=f"real:qa_{split}_boolean_ok",
        image_id=image_id,
        source=contract.SOURCE_REAL,
        split=split,
        answer_type="boolean",
        question_th="แก้วน้ำนี้มีขนาดใหญ่กว่าจานหรือไม่?",
        answer_th="ใช่",
        answer={"kind": "boolean", "value": True},
        program={"kind": "size", "answer": True},
        task_type="comparison",
    )


def _well_posed_rendered_row(split: str) -> dict[str, Any]:
    """A rendered ordering question whose wording already matches its answer type."""
    image_id = f"rendered:sp3d_{split}_ordered"
    return _contract_row(
        question_id=f"rendered:sp3d_{split}_ordered_ok",
        image_id=image_id,
        source=contract.SOURCE_RENDERED,
        split=split,
        answer_type="ordered",
        question_th="จงเรียงลำดับ เค้ก, ทรงกลมสีฟ้า และ โดนัทสีส้ม จากซ้ายไปขวา",
        answer_th="ทรงกลมสีฟ้า -> โดนัทสีส้ม -> เค้ก",
        answer={
            "kind": "ordered",
            "frame": "image_plane",
            "axis": "x",
            "items": [_entity("obj:3", "ทรงกลมสีฟ้า"), _entity("obj:0", "โดนัทสีส้ม"), _entity("obj:2", "เค้ก")],
        },
        program={"kind": "ordering", "answer": ["ทรงกลมสีฟ้า", "โดนัทสีส้ม", "เค้ก"]},
        task_type="ordering",
    )


def _corrected_rows() -> list[dict[str, Any]]:
    """The corrected fixture rows: two repaired (excluded) and four eligible questions."""
    plain = [
        _repaired_direction_row("val"),
        _repaired_direction_row("test"),
        _well_posed_boolean_row("val"),
        _well_posed_boolean_row("test"),
        _well_posed_rendered_row("val"),
        _well_posed_rendered_row("test"),
    ]
    corrected, quarantine, _ = corrections.correct_rows(plain)
    assert quarantine == []
    return corrected


def _native_id(question_id: str) -> str:
    """The native QA id, derived exactly as the unified recovery derives it."""
    return f"qa_{hashlib.sha256(question_id.encode('utf-8')).hexdigest()[:16]}"


def _ids_sha256(ids: list[str]) -> str:
    """A stable hash over sorted ids, matching the clean-evaluation summary."""
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def test_builds_clean_val_and_sealed_test_documents() -> None:
    """Both documents hold the well-posed questions only, with the native-id bridge attached."""
    rows = _corrected_rows()
    clean = clean_eval.build_clean_eval_manifests(rows, per_source=1, seed=42)

    assert list(clean.documents) == ["clean_combined_val", "clean_combined_test"]
    for name, split, sealed in (
        ("clean_combined_val", "val", False),
        ("clean_combined_test", "test", True),
    ):
        document = clean.documents[name]
        assert document["file_schema_version"] == "combined-eval-manifest/1.0"
        assert document["name"] == name
        assert document["purpose"] == "clean_well_posed_evaluation"
        assert document["split"] == split
        assert document["sealed"] is sealed
        assert document["final_only"] is sealed
        assert document["manifest"]["split"] == split
        assert document["manifest"]["sealed"] is sealed
        assert document["manifest"]["realized"] == {"real": 1, "rendered": 1}
        assert len(document["rows"]) == 2
        question_ids = [row["question_id"] for row in document["rows"]]
        assert question_ids == [f"real:qa_{split}_boolean_ok", f"rendered:sp3d_{split}_ordered_ok"]
        assert all(row["split"] == split for row in document["rows"])
        assert all(row["well_posed_original"] is True for row in document["rows"])
        assert not any("_bad" in question_id for question_id in question_ids)
        assert document["native_qa_ids"] == {
            row["question_id"]: _native_id(row["question_id"]) for row in document["rows"]
        }
        native_ids = list(document["native_qa_ids"].values())
        assert all(native_id.startswith("qa_") and len(native_id) == 19 for native_id in native_ids)
        assert document["rows"] == sorted(document["rows"], key=lambda row: (row["source"], row["question_id"]))

    summary = clean.summary
    assert summary["schema_version"] == "clean-eval/1.0.0"
    assert summary["per_source"] == 1
    assert summary["seed"] == 42
    assert summary["rows_by_split_and_source"]["val"] == {"real": 2, "rendered": 1}
    assert summary["answered_by_split_and_source"]["test"] == {"real": 2, "rendered": 1}
    assert summary["well_posed_by_split_and_source"]["val"] == {"real": 1, "rendered": 1}
    assert summary["repaired_excluded_by_split_and_source"]["test"] == {"real": 1, "rendered": 0}
    for name, document in clean.documents.items():
        block = summary["documents"][name]
        assert block["total"] == 2
        assert block["sealed"] is document["sealed"]
        assert block["question_ids_sha256"] == _ids_sha256([row["question_id"] for row in document["rows"]])
        assert block["native_ids_sha256"] == _ids_sha256(list(document["native_qa_ids"].values()))
        assert block["selection_sha256"] == document["manifest"]["selection_sha256"]
        assert set(block["distributions"]) == {"task_type", "answer_type", "structural_band", "spatial_skill"}
        assert block["scene_group_unique"] is True
        assert block["scene_counts"]["real"]["relaxation_level"] == 0


def test_documents_load_with_evaluate_combined(tmp_path: Path) -> None:
    """`load_eval_manifest` accepts and re-verifies both documents, so scoring can consume them."""
    clean = clean_eval.build_clean_eval_manifests(_corrected_rows(), per_source=1, seed=7)
    for name, document in clean.documents.items():
        path = tmp_path / name / "manifest.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(document, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        loaded = combined.load_eval_manifest(path)
        assert loaded["rows"] == document["rows"]
        assert loaded["native_qa_ids"] == document["native_qa_ids"]
        assert loaded["name"] == name
        assert loaded["manifest"]["selection_sha256"] == document["manifest"]["selection_sha256"]


def test_refuses_short_pools_and_uncorrected_rows() -> None:
    """A pool that cannot supply per_source, or rows without the audit columns, fail loud."""
    rows = _corrected_rows()
    with pytest.raises(ValueError, match="per_source=2"):
        clean_eval.build_clean_eval_manifests(rows, per_source=2)
    with pytest.raises(ValueError, match="corrected"):
        clean_eval.build_clean_eval_manifests([_well_posed_boolean_row("val")], per_source=1)
    only_repaired = [row for row in rows if row["well_posed_original"] is False]
    with pytest.raises(ValueError, match="per_source=1"):
        clean_eval.build_clean_eval_manifests(only_repaired, per_source=1)


def _write_clean_package(root: Path, rows: list[dict[str, Any]]) -> Path:
    """Write a minimal corrected package (QA tables plus metadata) for the CLI test."""
    schema = corrections.corrected_table_schema(contract.qa_table_schema())
    for split in contract.SPLITS:
        split_rows = [row for row in rows if row["split"] == split]
        if not split_rows:
            continue
        path = root / "qa" / f"{split}-00000.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(split_rows, schema=schema), path, compression="snappy")
    metadata_dir = root / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    (metadata_dir / "manifest.json").write_text(
        json.dumps(
            {"dataset_version": "unified-v1.1.0", "schema_version": corrections.SCHEMA_VERSION},
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return root


def test_cli_writes_documents_and_native_record_slices(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI writes the two documents alone, then cuts qa/images JSONL from a recovery root."""
    rows = _corrected_rows()
    package_dir = _write_clean_package(tmp_path / "package", rows)
    out = tmp_path / "out"
    exit_code = build_clean_cli.main(
        ["--corrected-package", str(package_dir), "--out-dir", str(out), "--per-source", "1"]
    )
    assert exit_code == 0
    assert "manifest documents only" in capsys.readouterr().err
    for name in ("clean_combined_val", "clean_combined_test"):
        document = json.loads((out / name / "manifest.json").read_text(encoding="utf-8"))
        assert len(document["rows"]) == 2
        assert not (out / name / "qa.jsonl").exists()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["records_written"] is False

    records_dir = tmp_path / "records"
    records_dir.mkdir()
    qa_lines = [_json({"qa_id": _native_id(row["question_id"]), "image_id": row["image_id"]}) for row in rows]
    image_ids = sorted({row["image_id"] for row in rows})
    (records_dir / "qa.jsonl").write_text("\n".join(qa_lines) + "\n", encoding="utf-8")
    (records_dir / "images.jsonl").write_text(
        "\n".join(_json({"image_id": image_id}) for image_id in image_ids) + "\n", encoding="utf-8"
    )
    out_with_records = tmp_path / "out-records"
    exit_code = build_clean_cli.main(
        [
            "--corrected-package",
            str(package_dir),
            "--out-dir",
            str(out_with_records),
            "--per-source",
            "1",
            "--records-dir",
            str(records_dir),
        ]
    )
    assert exit_code == 0
    for name in ("clean_combined_val", "clean_combined_test"):
        document = json.loads((out_with_records / name / "manifest.json").read_text(encoding="utf-8"))
        qa_records = [json.loads(line) for line in (out_with_records / name / "qa.jsonl").read_text().splitlines()]
        image_records = [
            json.loads(line) for line in (out_with_records / name / "images.jsonl").read_text().splitlines()
        ]
        assert {record["qa_id"] for record in qa_records} == set(document["native_qa_ids"].values())
        assert len(qa_records) == 2
        assert {record["image_id"] for record in image_records} == {row["image_id"] for row in document["rows"]}
        assert len(image_records) == 2
    summary = json.loads((out_with_records / "summary.json").read_text(encoding="utf-8"))
    assert summary["records_written"] is True
    assert summary["records"]["clean_combined_val"] == {"qa": 2, "images": 2}
