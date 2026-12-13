"""Audit Thai provenance evidence in a collected `images.jsonl` set.

The audit is separate from the collector's Thai-relevance label: a `thai_real`
record is supported only by in-Thailand GPS, Thai-script text or a Thai place
name in its stored metadata, so a broad category claim, a foreign GPS fix or a
general-real record carrying Thai evidence stands out. Writes a JSON report, an
optional Markdown report and an optional annotated copy of the input records
with a `provenance_audit` object added. The annotated copy is for inspection,
not a canonical `images.jsonl` (its extra key would fail record decoding), and
the source `images.jsonl` is never rewritten.

    python -m scripts.audit_thai_provenance --images data/images.jsonl \
        --output data/reports/thai_provenance.json --markdown data/reports/thai_provenance.md
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from thai_spatial.data.provenance import assess_image, audit_images, render_markdown
from thai_spatial.schemas import ImageRecord, SchemaError, load_record, read_jsonl


def _write_annotated(images_path: Path, target: Path) -> int:
    """Copy records to `target` with each one's assessment under `provenance_audit`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with images_path.open("r", encoding="utf-8") as source, target.open("w", encoding="utf-8") as sink:
        for line_number, line in enumerate(source, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
                record = load_record(ImageRecord, raw)
            except (json.JSONDecodeError, SchemaError) as exc:
                raise SchemaError(f"{images_path}:{line_number}: {exc}") from exc
            annotated = {**raw, "provenance_audit": asdict(assess_image(record))}
            sink.write(json.dumps(annotated, ensure_ascii=False, sort_keys=True) + "\n")
            rows += 1
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", type=Path, help="canonical images.jsonl to audit")
    source.add_argument("--data-root", type=Path, help="collection root containing images.jsonl")
    parser.add_argument("--output", type=Path, required=True, help="audit report JSON path")
    parser.add_argument("--markdown", type=Path, default=None, help="Markdown report path")
    parser.add_argument(
        "--annotated-jsonl",
        type=Path,
        default=None,
        help="separate inspection copy of the input records with a provenance_audit object added",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    images_path = args.images.resolve() if args.images is not None else (args.data_root / "images.jsonl").resolve()
    if not images_path.is_file():
        raise SystemExit(f"images file not found: {images_path}")
    targets = [path for path in (args.output, args.markdown, args.annotated_jsonl) if path is not None]
    if any(target.resolve() == images_path for target in targets):
        raise SystemExit(f"refusing to overwrite the source images file: {images_path}")

    records = list(read_jsonl(images_path, ImageRecord))
    report = audit_images(records)
    report["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    report["images_path"] = str(images_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report), encoding="utf-8")
    annotated_rows = 0
    if args.annotated_jsonl is not None:
        annotated_rows = _write_annotated(images_path, args.annotated_jsonl)

    thai_real = report["provenance"]["thai_real"]
    print(
        f"{report['images']['total']} images; thai_real provenance ok "
        f"{thai_real['provenance_ok']}/{thai_real['total']}; flagged {report['provenance']['flagged_total']}; "
        f"general_real with Thai evidence {report['general_real_with_thai_evidence']['count']}"
    )
    if args.annotated_jsonl is not None:
        print(f"annotated records: {annotated_rows} -> {args.annotated_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
