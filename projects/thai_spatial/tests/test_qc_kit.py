"""QC kit builder: comparison bundles and the unchanged single-variant bundle."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from scripts.build_qc_kit import build_kit, main
from tests.support import make_image_record, make_qa_record
from thai_spatial.schemas import write_jsonl


def _jpeg(path: Path, *, color: tuple[int, int, int] = (210, 120, 80), size: tuple[int, int] = (64, 48)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, "JPEG")
    return path


def _qa(image_id: str, question: str) -> dict[str, object]:
    return {
        "qa_id": "qa_" + "1" * 16,
        "image_id": image_id,
        "domain": "thai_real",
        "task_type": "existence",
        "difficulty": {"band": "easy"},
        "split": "train",
        "question_th": question,
        "answer_th": "ใช่",
        "reasoning_th": "เห็นวัตถุในภาพ",
    }


def _candidate_metadata() -> dict[str, object]:
    """One candidate's evidence exactly as the revised VLM pipeline records it."""
    return {
        "config": "candidates_6",
        "generator_model": "openai/gpt-4o",
        "solver_model": "qwen/qwen3-vl-8b-instruct",
        "critic_model": "anthropic/claude-sonnet-4",
        "domain": "thai_real",
        "task_type": "relation",
        "difficulty_band": "medium",
        "reasoning_primitives": ["LOCATE", "RELATE"],
        "operation_steps": [
            {"step": 1, "primitive": "LOCATE", "target": "ต้นไม้", "depends_on": [], "detail": "find the tree"},
            {
                "step": 2,
                "primitive": "RELATE",
                "target": "บ้าน",
                "depends_on": [1],
                "detail": "tree left of the house <script>x</script>",
            },
        ],
        "generator_reasoning": "Locate the tree, then relate it to the house.",
        "answer_symbolic": {"type": "label", "value": "left"},
        "solver_answer": {
            "answer_th": "ซ้าย",
            "answer_symbolic": {"type": "label", "value": "left"},
            "confidence": 0.82,
            "reasoning_th": "ต้นไม้อยู่ทางซ้ายของบ้าน",
        },
        "critic": {
            "overall_pass": False,
            "dimensions": {"grounding": {"passed": False, "score": 0.4, "reason": "tree not visible"}},
            "rejection_codes": ["grounding"],
        },
        "deterministic_checks": {"passed": True},
        "candidate_rank": 2,
        "candidates_generated": 6,
        "cost_usd": 0.0231,
        "image_path": "data/images/thai/abc.jpg",
        "source_url": "https://example.org/candidate/pair_001",
    }


def _comparison_record(
    pair_id: str,
    image_id: str,
    *,
    old_question: str,
    new_question: str,
    status: str | None = None,
    metadata: dict[str, object] | None = None,
) -> dict[str, object]:
    image = {
        "image_id": image_id,
        "source": "wikimedia_commons",
        "source_url": f"https://example.org/{pair_id}",
        "license": {"id": "cc-by-4.0", "url": "https://creativecommons.org/licenses/by/4.0/"},
        "attribution": {"author": "Example Author"},
        "content": {"width": 64, "height": 48, "bytes": 100, "sha256": "a" * 64},
    }
    new_variant: dict[str, object] = {"qa": _qa(image_id, new_question), "label": "new"}
    if status is not None:
        new_variant["status"] = status
    if metadata is not None:
        new_variant["metadata"] = metadata
    return {
        "pair_id": pair_id,
        "image_id": image_id,
        "image": image,
        "thumb": f"previews/{pair_id}_thumb.jpg",
        "full": f"previews/{pair_id}_full.jpg",
        "variant_a": {"qa": _qa(image_id, old_question), "label": "old"},
        "variant_b": new_variant,
    }


def _write_comparison_input(source: Path, records: list[dict[str, object]]) -> Path:
    for record in records:
        _jpeg(source / str(record["thumb"]), color=(90, 140, 190))
        _jpeg(source / str(record["full"]), color=(90, 140, 190))
    path = source / "pairs.jsonl"
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
    return path


def test_comparison_bundle_writes_pairs_without_qa_id(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "input"
    source.mkdir()
    old_question = "เมื่อมองจากภาพ มีต้นไม้หรือไม่"
    new_question = "ในภาพมีต้นไม้อยู่หรือเปล่า <script>x</script>"
    records = [
        _comparison_record("pair_001", "img_" + "c" * 16, old_question=old_question, new_question=new_question),
        _comparison_record("pair_002", "img_" + "d" * 16, old_question="มีหรือไม่", new_question="มีไหม"),
    ]
    pairs_path = _write_comparison_input(source, records)
    out = tmp_path / "bundle"

    assert main(["--comparison", str(pairs_path), "--out", str(out)]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats == {"pairs": 2, "full_previews": True, "out_dir": str(out)}

    bundle = json.loads((out / "records.json").read_text(encoding="utf-8"))
    assert set(bundle) == {"generated_at", "source_comparison_files", "items"}
    assert bundle["source_comparison_files"] == [str(pairs_path.resolve())]
    assert [item["pair_id"] for item in bundle["items"]] == ["pair_001", "pair_002"]
    first = bundle["items"][0]
    assert set(first) == {"pair_id", "image_id", "image", "thumb", "full", "variants"}
    assert "qa_id" not in first
    assert first["image_id"] == records[0]["image_id"]
    assert first["image"] == records[0]["image"]
    pairs = [(variant["variant"], variant["label"]) for variant in first["variants"]]
    assert pairs == [("old", "old"), ("new", "new")]
    assert first["variants"][0]["qa"]["question_th"] == old_question
    assert first["variants"][1]["qa"]["question_th"] == new_question
    assert (out / first["thumb"]).read_bytes() == (source / str(records[0]["thumb"])).read_bytes()
    assert (out / first["full"]).read_bytes() == (source / str(records[0]["full"])).read_bytes()

    page = (out / "index.html").read_text(encoding="utf-8")
    assert old_question in page
    assert "&lt;script&gt;x&lt;/script&gt;" in page
    assert "<script>x</script>" not in page
    assert "pair_001" in page and "pair_002" in page
    assert 'class="versus"' in page
    assert not (out / "sample.jsonl").exists()


def test_comparison_accepts_json_array_and_skips_full_previews(tmp_path: Path) -> None:
    source = tmp_path / "input"
    source.mkdir()
    record = _comparison_record("pair_001", "img_" + "c" * 16, old_question="เก่า", new_question="ใหม่")
    _jpeg(source / str(record["thumb"]))
    path = source / "pairs.json"
    path.write_text(json.dumps([record], ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "bundle"

    stats = build_kit(None, [], out, comparison_paths=[path], full_previews=False)

    assert stats["pairs"] == 1
    item = json.loads((out / "records.json").read_text(encoding="utf-8"))["items"][0]
    assert "full" not in item
    assert (out / item["thumb"]).is_file()


def test_comparison_previews_resolve_against_data_root(tmp_path: Path) -> None:
    source = tmp_path / "input"
    source.mkdir()
    data_root = tmp_path / "data"
    data_root.mkdir()
    record = _comparison_record("pair_001", "img_" + "c" * 16, old_question="เก่า", new_question="ใหม่")
    _jpeg(data_root / str(record["thumb"]))
    _jpeg(data_root / str(record["full"]))
    path = source / "pairs.jsonl"
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

    stats = build_kit(data_root, [], tmp_path / "bundle", comparison_paths=[path])

    item = json.loads((tmp_path / "bundle" / "records.json").read_text(encoding="utf-8"))["items"][0]
    assert stats["pairs"] == 1
    assert (tmp_path / "bundle" / item["full"]).is_file()


def test_missing_comparison_preview_fails_loud(tmp_path: Path) -> None:
    source = tmp_path / "input"
    source.mkdir()
    record = _comparison_record("pair_001", "img_" + "c" * 16, old_question="เก่า", new_question="ใหม่")
    path = source / "pairs.jsonl"
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="thumb"):
        build_kit(None, [], tmp_path / "bundle", comparison_paths=[path])


def test_duplicate_pair_id_fails_loud(tmp_path: Path) -> None:
    source = tmp_path / "input"
    source.mkdir()
    record = _comparison_record("pair_001", "img_" + "c" * 16, old_question="เก่า", new_question="ใหม่")
    path = _write_comparison_input(source, [record, record])

    with pytest.raises(ValueError, match="duplicate pair_id"):
        build_kit(None, [], tmp_path / "bundle", comparison_paths=[path])


def test_invalid_comparison_variant_fails_loud(tmp_path: Path) -> None:
    source = tmp_path / "input"
    source.mkdir()
    record = _comparison_record("pair_001", "img_" + "c" * 16, old_question="เก่า", new_question="ใหม่")
    del record["variant_b"]
    _jpeg(source / str(record["thumb"]))
    path = source / "pairs.jsonl"
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="variant_b"):
        build_kit(None, [], tmp_path / "bundle", comparison_paths=[path])


def test_single_variant_bundle_unchanged(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data_root = tmp_path / "data"
    image = make_image_record()
    _jpeg(data_root / image.content.storage_path)
    qa = make_qa_record()
    write_jsonl(data_root / "images.jsonl", [image])
    qa_path = data_root / "all_qa.jsonl"
    write_jsonl(qa_path, [qa])
    out = tmp_path / "bundle"

    assert main(["--data-root", str(data_root), "--qa", str(qa_path), "--out", str(out), "--samples", "1"]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert set(stats) == {"cards", "qa_records", "images", "full_previews", "out_dir"}
    assert stats["cards"] == 1 and stats["qa_records"] == 1 and stats["images"] == 1
    assert stats["full_previews"] is True and stats["out_dir"] == str(out)

    bundle = json.loads((out / "records.json").read_text(encoding="utf-8"))
    assert set(bundle) == {"generated_at", "source_qa_files", "items"}
    assert bundle["source_qa_files"] == [str(qa_path.resolve())]
    item = bundle["items"][0]
    assert set(item) == {"qa_id", "qa", "image", "thumb", "full"}
    assert item["qa_id"] == qa.qa_id
    assert item["qa"] == qa.to_dict()
    assert item["image"] == image.to_dict()
    assert (out / item["thumb"]).is_file()
    assert (out / item["full"]).is_file()
    sample = (out / "sample.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(sample) == 1 and json.loads(sample[0]) == qa.to_dict()

    page = (out / "index.html").read_text(encoding="utf-8")
    assert qa.question_th in page
    assert "Thai spatial QA - review sample (1 of 1 records)" in page
    assert ".compare{" not in page


def test_mixed_bundle_holds_both_kinds(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    image = make_image_record()
    _jpeg(data_root / image.content.storage_path)
    qa = make_qa_record()
    write_jsonl(data_root / "images.jsonl", [image])
    qa_path = data_root / "all_qa.jsonl"
    write_jsonl(qa_path, [qa])
    source = tmp_path / "input"
    source.mkdir()
    pairs_path = _write_comparison_input(
        source, [_comparison_record("pair_001", image.image_id, old_question="เก่า", new_question="ใหม่")]
    )

    stats = build_kit(
        data_root,
        [qa_path],
        tmp_path / "bundle",
        comparison_paths=[pairs_path],
        samples=1,
        per_cell=1,
    )

    assert stats["cards"] == 1 and stats["pairs"] == 1
    items = json.loads((tmp_path / "bundle" / "records.json").read_text(encoding="utf-8"))["items"]
    assert [item.get("qa_id") or item.get("pair_id") for item in items] == [qa.qa_id, "pair_001"]
    page = (tmp_path / "bundle" / "index.html").read_text(encoding="utf-8")
    assert "Single-variant items" in page and "Old / new comparison pairs" in page


def test_cli_requires_an_input_and_data_root_for_qa(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--out", str(tmp_path / "bundle")])
    with pytest.raises(SystemExit):
        main(["--qa", str(tmp_path / "qa.jsonl"), "--out", str(tmp_path / "bundle")])


def test_comparison_bundle_consumes_producer_layout(tmp_path: Path) -> None:
    """The producer (`scripts.vlm_build_comparison`) writes one pair per new question.

    Pairs sit in the same directory as their `thumb/` and `full/` previews, carry extra
    record keys (`stratum`) and a pair id built from image id + position.
    """
    image_id = "img_" + "f" * 16
    source = tmp_path / "compare"
    source.mkdir()
    record = _comparison_record(f"{image_id}::0", image_id, old_question="คำถามเก่า", new_question="คำถามใหม่")
    record["thumb"] = f"thumb/{image_id}.jpg"
    record["full"] = f"full/{image_id}.jpg"
    record["stratum"] = "thai_real"
    record["variant_a"]["label"] = "old (deterministic)"
    record["variant_b"]["label"] = "new (VLM-first)"
    _jpeg(source / str(record["thumb"]))
    _jpeg(source / str(record["full"]))
    path = source / "comparison.jsonl"
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

    out = tmp_path / "bundle"
    stats = build_kit(None, [], out, comparison_paths=[path])

    assert stats["pairs"] == 1
    item = json.loads((out / "records.json").read_text(encoding="utf-8"))["items"][0]
    assert item["pair_id"] == f"{image_id}::0"
    assert item["image_id"] == image_id
    assert [variant["label"] for variant in item["variants"]] == ["old (deterministic)", "new (VLM-first)"]
    assert (out / item["thumb"]).is_file()
    assert (out / item["full"]).is_file()
    assert "old (deterministic)" in (out / "index.html").read_text(encoding="utf-8")


def test_comparison_bundle_passes_candidate_status_and_metadata(tmp_path: Path) -> None:
    source = tmp_path / "input"
    source.mkdir()
    metadata = _candidate_metadata()
    record = _comparison_record(
        "pair_001",
        "img_" + "c" * 16,
        old_question="เก่า",
        new_question="ใหม่",
        status="selected",
        metadata=metadata,
    )
    pairs_path = _write_comparison_input(source, [record])
    out = tmp_path / "bundle"

    stats = build_kit(None, [], out, comparison_paths=[pairs_path])

    assert stats["pairs"] == 1
    item = json.loads((out / "records.json").read_text(encoding="utf-8"))["items"][0]
    old_variant, new_variant = item["variants"]
    assert set(old_variant) == {"variant", "label", "qa"}
    assert new_variant["status"] == "selected"
    assert new_variant["metadata"] == metadata

    page = (out / "index.html").read_text(encoding="utf-8")
    assert "status-selected" in page and ">selected<" in page
    assert "candidates_6" in page
    assert "LOCATE" in page and "RELATE" in page and "ต้นไม้" in page and "บ้าน" in page
    assert "← 1" in page
    assert "&quot;value&quot;:&quot;left&quot;" in page
    assert "ซ้าย" in page and "0.82" in page
    assert "grounding" in page and "failed grounding" in page
    assert "openai/gpt-4o" in page
    assert "qwen/qwen3-vl-8b-instruct" in page and "anthropic/claude-sonnet-4" in page
    assert 'href="https://example.org/candidate/pair_001"' in page
    assert "data/images/thai/abc.jpg" in page
    assert "&lt;script&gt;x&lt;/script&gt;" in page
    assert "<script>x</script>" not in page


def test_comparison_bundle_without_metadata_stays_plain(tmp_path: Path) -> None:
    source = tmp_path / "input"
    source.mkdir()
    records = [
        _comparison_record("pair_001", "img_" + "c" * 16, old_question="เก่า", new_question="ใหม่"),
        _comparison_record("pair_002", "img_" + "d" * 16, old_question="one", new_question="two", metadata={}),
    ]
    pairs_path = _write_comparison_input(source, records)
    out = tmp_path / "bundle"

    stats = build_kit(None, [], out, comparison_paths=[pairs_path])

    assert stats["pairs"] == 2
    items = json.loads((out / "records.json").read_text(encoding="utf-8"))["items"]
    for item in items:
        for variant in item["variants"]:
            assert set(variant) == {"variant", "label", "qa"}
    page = (out / "index.html").read_text(encoding="utf-8")
    assert '<div class="evidence">' not in page
    assert "None" not in page


def test_comparison_metadata_with_missing_fields_is_safe(tmp_path: Path) -> None:
    source = tmp_path / "input"
    source.mkdir()
    record = _comparison_record(
        "pair_001",
        "img_" + "c" * 16,
        old_question="เก่า",
        new_question="ใหม่",
        status="image_rejected",
        metadata={
            "config": "baseline",
            "reasoning_primitives": None,
            "operation_steps": None,
            "solver_answer": None,
            "critic": None,
        },
    )
    pairs_path = _write_comparison_input(source, [record])
    out = tmp_path / "bundle"

    stats = build_kit(None, [], out, comparison_paths=[pairs_path])

    assert stats["pairs"] == 1
    item = json.loads((out / "records.json").read_text(encoding="utf-8"))["items"][0]
    assert item["variants"][1]["status"] == "image_rejected"
    assert item["variants"][1]["metadata"]["config"] == "baseline"
    page = (out / "index.html").read_text(encoding="utf-8")
    assert "status-image_rejected" in page and "baseline" in page
    assert '<div class="evidence">' not in page
    assert "None" not in page


def test_invalid_comparison_metadata_fails_loud(tmp_path: Path) -> None:
    source = tmp_path / "input"
    source.mkdir()
    bad_metadata = _comparison_record("pair_001", "img_" + "c" * 16, old_question="เก่า", new_question="ใหม่")
    bad_metadata["variant_b"]["metadata"] = "not-an-object"  # type: ignore[assignment]
    pairs_path = _write_comparison_input(source, [bad_metadata])

    with pytest.raises(ValueError, match="metadata must be an object"):
        build_kit(None, [], tmp_path / "bundle", comparison_paths=[pairs_path])


def test_invalid_comparison_status_fails_loud(tmp_path: Path) -> None:
    source = tmp_path / "input"
    source.mkdir()
    bad_status = _comparison_record("pair_001", "img_" + "c" * 16, old_question="เก่า", new_question="ใหม่")
    bad_status["variant_b"]["status"] = 3  # type: ignore[assignment]
    pairs_path = _write_comparison_input(source, [bad_status])

    with pytest.raises(ValueError, match="status must be a string"):
        build_kit(None, [], tmp_path / "bundle", comparison_paths=[pairs_path])
