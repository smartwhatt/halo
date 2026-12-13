"""Converting native-QARecord predictions onto the unified question ids."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from scripts import convert_combined_predictions as converter  # noqa: E402


def write_manifest(path: Path, bridge: dict[str, str]) -> Path:
    path.write_text(
        json.dumps({"file_schema_version": "combined-eval-manifest/1.0", "native_qa_ids": bridge}),
        encoding="utf-8",
    )
    return path


def test_conversion_renames_every_row_and_keeps_extra_fields(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path / "manifest.json", {"real:q1": "qa_aaaa", "rendered:q2": "qa_bbbb"})
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        "\n".join(
            [
                json.dumps({"qa_id": "qa_aaaa", "image_id": "img_1", "completion": "one"}),
                json.dumps({"qa_id": "qa_bbbb", "image_id": "img_2", "completion": "two", "seed": 3}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    inverse, _ = converter.load_bridge(manifest)
    rows = converter.convert_predictions(predictions, inverse)
    assert [row["question_id"] for row in rows] == ["real:q1", "rendered:q2"]
    assert rows[1]["seed"] == 3
    assert "qa_id" not in rows[0]


def test_unknown_and_duplicate_ids_are_refused(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path / "manifest.json", {"real:q1": "qa_aaaa"})
    inverse, _ = converter.load_bridge(manifest)
    unknown = tmp_path / "unknown.jsonl"
    unknown.write_text(json.dumps({"qa_id": "qa_zzzz", "completion": "x"}) + "\n", encoding="utf-8")
    with pytest.raises(converter.ConversionError, match="not in the manifest"):
        converter.convert_predictions(unknown, inverse)
    duplicate = tmp_path / "duplicate.jsonl"
    duplicate.write_text(
        "\n".join(
            [json.dumps({"qa_id": "qa_aaaa", "completion": "x"}), json.dumps({"qa_id": "qa_aaaa", "completion": "y"})]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(converter.ConversionError, match="second prediction"):
        converter.convert_predictions(duplicate, inverse)


def test_missing_bridge_or_malformed_manifest_is_refused(tmp_path: Path) -> None:
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"manifest": {}}), encoding="utf-8")
    with pytest.raises(converter.ConversionError, match="native_qa_ids"):
        converter.load_bridge(empty)


def test_cli_writes_the_converted_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = write_manifest(tmp_path / "manifest.json", {"real:q1": "qa_aaaa"})
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(json.dumps({"qa_id": "qa_aaaa", "completion": "one"}) + "\n", encoding="utf-8")
    output = tmp_path / "out.jsonl"
    assert (
        converter.main(["--manifest", str(manifest), "--predictions", str(predictions), "--output", str(output)]) == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["rows"] == 1
    assert json.loads(output.read_text(encoding="utf-8").splitlines()[0])["question_id"] == "real:q1"
