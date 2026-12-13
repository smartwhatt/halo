"""Build the clean, well-posed evaluation documents from a corrected unified package.

    python -m scripts.build_clean_eval \\
        --corrected-package data_store/unified_v1_1 \\
        --out-dir data_store/eval_clean

Reads the fixed QA tables of a built unified-v1.1.0 package, selects the stratification with
`thai_spatial.data.unified.clean_eval`, and writes one self-contained document per split:

    <out-dir>/clean_combined_val/manifest.json
    <out-dir>/clean_combined_test/manifest.json
    <out-dir>/summary.json

Pass `--records-dir` (the recovery output root, holding `records/qa.jsonl` and
`records/images.jsonl` or the two files directly) to also materialize the selected native
records as `<name>/qa.jsonl` and `<name>/images.jsonl`. Without it the command writes the
manifest documents only; run the unified recovery separately and pass its root here.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from thai_spatial.data.unified import corrections
from thai_spatial.data.unified.clean_eval import CleanEval, build_clean_eval_manifests
from thai_spatial.data.unified.package import METADATA_DIR

#: The project directory that owns the built packages and evaluation outputs.
PROJECT_DIR = Path(__file__).resolve().parents[1]

#: Default package and output directories, relative to the project directory.
DEFAULT_CORRECTED_PACKAGE = PROJECT_DIR / "data_store" / "unified_v1_1"
DEFAULT_OUT_DIR = PROJECT_DIR / "data_store" / "eval_clean"

#: Source QA rows read per batch.
QA_BATCH_ROWS = 8_192


def build_parser() -> argparse.ArgumentParser:
    """The clean-evaluation command's argument parser."""
    parser = argparse.ArgumentParser(
        prog="build_clean_eval",
        description="Build the clean well-posed validation and sealed test manifests from a corrected package.",
    )
    parser.add_argument("--corrected-package", type=Path, default=DEFAULT_CORRECTED_PACKAGE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--per-source", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--records-dir",
        type=Path,
        default=None,
        help="unified-recovery output root; when given, materialize qa.jsonl and images.jsonl per document",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the clean-evaluation build; returns 0 on success and 2 on a refused package or records set."""
    args = build_parser().parse_args(argv)
    package_dir = args.corrected_package.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    records_dir = None if args.records_dir is None else args.records_dir.expanduser().resolve()
    try:
        _verify_corrected_package(package_dir)
        clean = build_clean_eval_manifests(
            _iter_qa_rows(package_dir), per_source=args.per_source, seed=args.seed
        )
        summary = dict(clean.summary)
        written: dict[str, dict[str, int]] = {}
        for name, document in clean.documents.items():
            target = out_dir / name
            _write_json(target / "manifest.json", document)
            if records_dir is not None:
                written[name] = _write_native_records(target, document, records_dir)
        summary["records_written"] = records_dir is not None
        if written:
            summary["records"] = written
        _write_json(out_dir / "summary.json", summary)
    except (FileNotFoundError, ValueError) as exc:
        print(f"build_clean_eval: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(_report(clean, out_dir, records_dir is not None), ensure_ascii=False, indent=2, sort_keys=True))
    if records_dir is None:
        print(
            "build_clean_eval: wrote the manifest documents only; pass --records-dir with the unified-recovery "
            "output root to materialize qa.jsonl and images.jsonl",
            file=sys.stderr,
        )
    return 0


def _verify_corrected_package(package_dir: Path) -> None:
    """Refuse a directory that is not a built corrected package with QA tables."""
    if not package_dir.is_dir():
        raise FileNotFoundError(f"corrected package {package_dir} is not a directory")
    manifest_path = package_dir / METADATA_DIR / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} is missing; build the corrected package first")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{manifest_path} is not valid JSON: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path} must hold a JSON object")
    schema_version = manifest.get("schema_version")
    if schema_version != corrections.SCHEMA_VERSION:
        raise ValueError(
            f"package schema_version {schema_version!r} is not {corrections.SCHEMA_VERSION!r}; "
            "build the corrected package before the clean evaluation"
        )
    if not (package_dir / "qa").is_dir():
        raise FileNotFoundError(f"corrected package {package_dir} is missing its qa/ directory")


def _iter_qa_rows(package_dir: Path) -> Iterator[dict[str, Any]]:
    """Stream every packaged QA row in sorted shard order."""
    shard_paths = sorted((package_dir / "qa").glob("*.parquet"))
    if not shard_paths:
        raise FileNotFoundError(f"{package_dir / 'qa'} holds no QA Parquet shards")
    for path in shard_paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=QA_BATCH_ROWS):
            yield from batch.to_pylist()


def _write_native_records(target: Path, document: dict[str, Any], records_dir: Path) -> dict[str, int]:
    """Slice the recovered native records to one document's questions and images."""
    native_ids = {str(native_id) for native_id in document["native_qa_ids"].values()}
    qa_path = _records_file(records_dir, "qa.jsonl")
    qa_lines: list[str] = []
    found_ids: set[str] = set()
    image_ids: set[str] = set()
    for line_number, line, record in _iter_json_lines(qa_path):
        if record.get("qa_id") not in native_ids:
            continue
        image_id = record.get("image_id")
        if not isinstance(image_id, str) or not image_id:
            raise ValueError(f"{qa_path}:{line_number} is a selected QA record without an image_id")
        qa_lines.append(line)
        found_ids.add(record["qa_id"])
        image_ids.add(image_id)
    missing_ids = sorted(native_ids - found_ids)
    if missing_ids:
        raise ValueError(
            f"{qa_path} is missing {len(missing_ids)} selected question(s) (e.g. {missing_ids[:3]}); "
            "recover the native records from this corrected package first"
        )
    if len(qa_lines) != len(native_ids):
        raise ValueError(f"{qa_path} repeats a selected qa_id; the recovery output is not one record per question")
    images_path = _records_file(records_dir, "images.jsonl")
    image_lines: list[str] = []
    found_images: set[str] = set()
    for _line_number, line, record in _iter_json_lines(images_path):
        image_id = record.get("image_id")
        if image_id in image_ids:
            image_lines.append(line)
            found_images.add(image_id)
    missing_images = sorted(image_ids - found_images)
    if missing_images:
        raise ValueError(
            f"{images_path} is missing {len(missing_images)} selected image(s) (e.g. {missing_images[:3]}); "
            "recover the native records from this corrected package first"
        )
    _write_lines(target / "qa.jsonl", qa_lines)
    _write_lines(target / "images.jsonl", image_lines)
    return {"qa": len(qa_lines), "images": len(image_lines)}


def _records_file(records_dir: Path, filename: str) -> Path:
    """Resolve one native records file, accepting the recovery root or its `records/` directory."""
    for candidate in (records_dir / filename, records_dir / "records" / filename):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"{records_dir} holds no {filename}; run the unified recovery first")


def _iter_json_lines(path: Path) -> Iterator[tuple[int, str, dict[str, Any]]]:
    """Stream one JSONL file as (line number, stripped line, object), refusing malformed lines."""
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} is not valid JSON: {exc}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            yield line_number, line, payload


def _write_lines(path: Path, lines: list[str]) -> None:
    """Write non-empty JSON lines deterministically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + ("\n" if lines else "")
    path.write_text(text, encoding="utf-8")


def _write_json(path: Path, payload: Any) -> None:
    """Write deterministic UTF-8 JSON with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _report(clean: CleanEval, out_dir: Path, records_written: bool) -> dict[str, Any]:
    """The CLI's machine-readable report."""
    return {
        "out_dir": str(out_dir),
        "documents": {
            name: {
                "split": document["split"],
                "sealed": document["sealed"],
                "total": len(document["rows"]),
                "realized": document["manifest"]["realized"],
            }
            for name, document in clean.documents.items()
        },
        "records_written": records_written,
    }


if __name__ == "__main__":
    raise SystemExit(main())
