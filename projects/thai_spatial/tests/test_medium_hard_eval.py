"""The medium/hard selector must be deterministic and path-independent."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def _fixture(root: Path) -> Path:
    package = root / "package"
    (package / "qa").mkdir(parents=True)
    (package / "images").mkdir()
    groups = {}
    qa = []
    images = []
    index = 0
    for band, split, source, answer_type in (
        ("intermediate", "val", "thai", "direction"),
        ("intermediate", "val", "general", "boolean"),
        ("intermediate", "test", "thai", "label"),
        ("intermediate", "test", "general", "ordered"),
        ("compositional", "val", "thai", "direction"),
        ("compositional", "val", "general", "label"),
        ("compositional", "test", "thai", "ordered"),
        ("compositional", "test", "general", "boolean"),
    ):
        for _ in range(40):
            image_id = f"img_{index:016x}"
            groups[image_id] = f"nd_{index}"
            images.append(
                {
                    "image_id": image_id,
                    "domain": "thai_real" if source == "thai" else "general_real",
                    "thai_label": "thai" if source == "thai" else None,
                }
            )
            qa.append(
                {
                    "qa_id": f"qa_{index:016x}",
                    "image_id": image_id,
                    "split": split,
                    "question_th": f"question {index}",
                    "eligible_for_training": True,
                    "contract_status": "ok",
                    "verification_json": json.dumps({"valid": True, "answer_consistent": True}),
                    "structural_difficulty_json": json.dumps({"band": band}),
                    "symbolic_type": answer_type,
                }
            )
            index += 1
    pq.write_table(pa.Table.from_pylist(qa), package / "qa" / "train-00000-of-00001.parquet")
    pq.write_table(pa.Table.from_pylist(images), package / "images" / "train-00000-of-00001.parquet")
    group_path = root / "groups.json"
    group_path.write_text(json.dumps({"groups": groups}), encoding="utf-8")
    return group_path


def test_medium_hard_selection_is_hash_seed_independent(tmp_path: Path) -> None:
    groups = _fixture(tmp_path)
    selected = []
    for seed in ("0", "1", "2"):
        out = tmp_path / f"out-{seed}"
        environment = {**os.environ, "PYTHONHASHSEED": seed, "HF_HOME": str(tmp_path / "hf")}
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.build_medium_hard_eval",
                "--package-root",
                str(tmp_path / "package"),
                "--groups",
                str(groups),
                "--out-dir",
                str(out),
            ],
            check=True,
            env=environment,
            capture_output=True,
            text=True,
        )
        rows = [json.loads(line) for line in (out / "medium_hard_200.jsonl").read_text().splitlines()]
        selected.append([row["qa_id"] for row in rows])
    assert selected[0] == selected[1] == selected[2]
