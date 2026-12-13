"""Package assembly refuses missing or partial evaluation artifacts."""

from pathlib import Path

import pytest

from scripts.build_hf_real_dataset import EVAL_ARTIFACTS, copy_eval_artifacts


def test_missing_eval_directory_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="evaluation artifacts missing"):
        copy_eval_artifacts(tmp_path / "missing", tmp_path / "out")


def test_partial_eval_directory_fails(tmp_path: Path) -> None:
    source = tmp_path / "eval"
    source.mkdir()
    for name in EVAL_ARTIFACTS[:-1]:
        (source / name).write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="evaluation artifacts missing"):
        copy_eval_artifacts(source, tmp_path / "out")


def test_complete_eval_directory_copies_only_three(tmp_path: Path) -> None:
    source = tmp_path / "eval"
    source.mkdir()
    for name in EVAL_ARTIFACTS:
        (source / name).write_bytes(name.encode())
    (source / "medium_hard_200.manifest.json").write_bytes(b"selector-only")
    out = tmp_path / "out"
    copy_eval_artifacts(source, out)
    assert sorted(path.name for path in (out / "eval").iterdir()) == sorted(EVAL_ARTIFACTS)


def test_builder_writes_a_fresh_package(tmp_path: Path) -> None:
    import json
    import subprocess
    import sys

    from scripts.build_hf_real_dataset import EVAL_ARTIFACTS

    image_id = "img_0000000000000001"
    qa = {
        "image_id": image_id,
        "question_th": "วัตถุนี้อยู่ด้านซ้ายหรือไม่?",
        "answer_th": "ด้านซ้าย",
        "typed_answer": {"type": "direction", "value": "left"},
        "contract_status": "ok",
        "legacy_symbolic": "left",
        "program": {"kind": "relation"},
        "program_text": "o1 left_of o2",
        "objects": [{"id": "o1", "label_th": "วัตถุ", "bbox": [0.1, 0.1, 0.2, 0.2]}],
        "verification": {"valid": True, "answer_consistent": True},
        "structural_difficulty": {"band": "elementary", "score": 0.3},
        "reasoning_operations": ["locate"],
    }
    frozen = {
        "image_id": image_id,
        "content": {"storage_path": "img.jpg"},
        "domain": "thai_real",
        "license": {"id": "cc0-1.0"},
        "attribution": {},
        "geo": {},
        "thai_relevance": {"label": "thai"},
        "categories": [],
        "provenance": {},
        "source": "yfcc",
    }
    (tmp_path / "img.jpg").write_bytes(b"not-an-image")
    (tmp_path / "questions.jsonl").write_text(json.dumps(qa) + "\n", encoding="utf-8")
    (tmp_path / "images.jsonl").write_text(json.dumps(frozen) + "\n", encoding="utf-8")
    for name in ("heuristic_high_confidence", "tier_b_ablation", "elementary_balanced", "compositional"):
        directory = tmp_path / "training" / name
        directory.mkdir(parents=True)
        (directory / "qa.jsonl").write_text(
            json.dumps({"image_id": image_id, "question_th": qa["question_th"]}) + "\n", encoding="utf-8"
        )
    groups = tmp_path / "groups.json"
    groups.write_text(json.dumps({"groups": {image_id: "nd_1"}}), encoding="utf-8")
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    for name in EVAL_ARTIFACTS:
        (eval_dir / name).write_bytes(b"placeholder")
    card = tmp_path / "card.md"
    card.write_text("# fixture\n", encoding="utf-8")
    loading = tmp_path / "loading.py"
    loading.write_text("print('fixture')\n", encoding="utf-8")
    out = tmp_path / "fresh-out"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.build_hf_real_dataset",
            "--questions",
            str(tmp_path / "questions.jsonl"),
            "--images",
            str(tmp_path / "images.jsonl"),
            "--data-root",
            str(tmp_path),
            "--training-dir",
            str(tmp_path / "training"),
            "--groups",
            str(groups),
            "--eval-dir",
            str(eval_dir),
            "--card",
            str(card),
            "--loading-example",
            str(loading),
            "--out",
            str(out),
            "--image-shard-size",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert (out / "README.md").is_file()
    assert (out / "metadata" / "loading_example.py").is_file()
    assert all((out / "eval" / name).is_file() for name in EVAL_ARTIFACTS)
