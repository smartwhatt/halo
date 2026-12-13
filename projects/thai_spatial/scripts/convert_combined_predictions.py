"""Rename a native-QARecord predictions file onto the unified question ids.

`scripts/evaluate.py` samples and scores the native `QARecord` evaluation subset, so
its predictions are keyed by native `qa_id`; `scripts/evaluate_combined` joins fixed
manifests on the unified `question_id`. The combined evaluation manifest carries the
``native_qa_ids`` bridge (unified question id -> native qa id); this command applies
its inverse once, so the metrics stage reads one id space.

    python -m scripts.convert_combined_predictions \\
        --manifest eval/combined_val/manifest.json \\
        --predictions evaluation/eval-base/predictions.jsonl \\
        --output evaluation/eval-base/predictions_unified.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any


class ConversionError(ValueError):
    """A predictions file cannot be renamed onto the manifest's unified ids."""


def load_bridge(manifest_path: str | Path) -> tuple[dict[str, str], dict[str, Any]]:
    """The native-qa-id -> unified-question-id inverse and the manifest document."""
    document = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    bridge = document.get("native_qa_ids")
    if not isinstance(bridge, dict) or not bridge:
        raise ConversionError(f"{manifest_path} carries no native_qa_ids bridge")
    inverse: dict[str, str] = {}
    for question_id, native_id in bridge.items():
        if not isinstance(question_id, str) or not isinstance(native_id, str):
            raise ConversionError(f"{manifest_path}: android bridge entry {question_id!r} is not a string pair")
        if native_id in inverse:
            raise ConversionError(f"{manifest_path}: native qa id {native_id} maps to two unified ids")
        inverse[native_id] = question_id
    return inverse, document


def convert_predictions(
    predictions_path: str | Path,
    inverse: dict[str, str],
    *,
    allow_missing: bool = False,
) -> list[dict[str, Any]]:
    """Convert every predictions row; refuse an unknown id or a duplicate unified question."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    unknown: list[str] = []
    for line_number, line in enumerate(Path(predictions_path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ConversionError(f"{predictions_path}:{line_number}: not JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ConversionError(f"{predictions_path}:{line_number}: prediction row is not an object")
        native_id = payload.get("qa_id")
        completion = payload.get("completion")
        if not isinstance(native_id, str) or not isinstance(completion, str):
            raise ConversionError(f"{predictions_path}:{line_number}: a prediction needs string qa_id and completion")
        question_id = inverse.get(native_id)
        if question_id is None:
            unknown.append(native_id)
            continue
        if question_id in seen:
            raise ConversionError(f"{predictions_path}:{line_number}: a second prediction for {question_id}")
        seen.add(question_id)
        row: dict[str, Any] = {"question_id": question_id, "completion": completion}
        for key, value in payload.items():
            if key in ("qa_id", "image_id", "completion"):
                continue
            row.setdefault(key, value)
        rows.append(row)
    if unknown and not allow_missing:
        raise ConversionError(f"{predictions_path}: {len(unknown)} prediction ids are not in the manifest's bridge")
    return rows


def write_predictions(path: str | Path, rows: Sequence[dict[str, Any]]) -> int:
    """Write the converted rows as JSONL; returns the row count."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return len(rows)


def build_parser() -> argparse.ArgumentParser:
    """The converter's argument parser."""
    parser = argparse.ArgumentParser(
        prog="convert_combined_predictions",
        description="Rename native-QARecord predictions onto the unified question ids a combined manifest uses.",
    )
    parser.add_argument("--manifest", required=True, type=Path, help="combined evaluation manifest JSON")
    parser.add_argument("--predictions", required=True, type=Path, help="native predictions JSONL (qa_id keyed)")
    parser.add_argument("--output", required=True, type=Path, help="converted predictions JSONL (question_id keyed)")
    parser.add_argument("--allow-missing", action="store_true", help="drop unknown ids instead of refusing")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the conversion; returns 0 on success and 2 on an invalid input."""
    args = build_parser().parse_args(argv)
    try:
        inverse, document = load_bridge(args.manifest)
        rows = convert_predictions(args.predictions, inverse, allow_missing=args.allow_missing)
        written = write_predictions(args.output, rows)
    except (ConversionError, FileNotFoundError) as exc:
        print(f"convert_combined_predictions: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "manifest": str(args.manifest),
                "predictions": str(args.predictions),
                "output": str(args.output),
                "rows": written,
                "available_ids": len(inverse),
                "unified_question_ids": document.get("ids_sha256", {}).get("qa"),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
