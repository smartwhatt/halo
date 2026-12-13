"""Summarise a collected dataset root: images, licenses, rejections and QA coverage.

Reads `images.jsonl`, `rejections.jsonl` and any QA JSONL under the data root and
writes one JSON report plus an optional Markdown table. Pure standard library, so it
runs on a transfer node or a laptop.

    python -m scripts.dataset_stats --data-root data_store/pilot \
        --qa data_store/pilot/qa.jsonl --output reports/dataset_stats.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from thai_spatial.schemas import CollectionRejection, ImageRecord, QARecord, read_jsonl


def _counter(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def _surface(value: Any) -> str:
    """Return a string for an enum member or a plain string field."""
    return value.value if hasattr(value, "value") else str(value)


def summarise(
    images: Sequence[ImageRecord],
    rejections: Sequence[CollectionRejection],
    qa: Sequence[QARecord],
) -> dict[str, Any]:
    """Build the report payload from already-loaded records."""
    thai_labels = Counter(record.thai_relevance.label for record in images if record.thai_relevance is not None)
    geocoded = sum(
        1
        for record in images
        if record.geo is not None and record.geo.latitude is not None and record.geo.longitude is not None
    )
    in_thailand = sum(
        1
        for record in images
        if record.geo is not None
        and record.geo.latitude is not None
        and record.geo.longitude is not None
        and 5.6 <= record.geo.latitude <= 20.5
        and 97.3 <= record.geo.longitude <= 105.7
    )
    return {
        "images": {
            "total": len(images),
            "bytes": sum(record.content.bytes for record in images),
            "by_domain": _counter(record.domain.value for record in images),
            "by_source": _counter(record.source.value for record in images),
            "by_license": _counter(record.license.id for record in images),
            "by_license_decision": _counter(record.license.decision.value for record in images),
            "near_duplicate_groups": len({record.near_duplicate_group for record in images}),
            "thai_relevance": dict(sorted(thai_labels.items())),
            "geocoded": geocoded,
            "geocoded_in_thailand": in_thailand,
            "with_caption": sum(1 for record in images if record.caption),
            "with_description": sum(1 for record in images if record.description),
        },
        "rejections": {
            "total": len(rejections),
            "by_code": _counter(rejection.code for rejection in rejections),
            "by_stage": _counter(rejection.stage for rejection in rejections),
            "by_source": _counter(rejection.source for rejection in rejections),
        },
        "qa": {
            "total": len(qa),
            "images_with_qa": len({record.image_id for record in qa}),
            "by_domain": _counter(record.domain.value for record in qa),
            "by_split": _counter(record.split for record in qa),
            "by_task_type": _counter(record.task_type.value for record in qa),
            "by_difficulty": _counter(record.difficulty.band.value for record in qa),
            "by_answer_type": _counter(_surface(record.answer_symbolic.type) for record in qa),
            "with_reasoning": sum(1 for record in qa if record.reasoning_th),
            "verified": sum(1 for record in qa if record.verification.status.value == "verified"),
        },
    }


def render_markdown(stats: dict[str, Any]) -> str:
    """Render a compact Markdown summary table for a README or writeup."""
    images = stats["images"]
    qa = stats["qa"]
    lines = [
        "| metric | value |",
        "|---|---|",
        f"| images | {images['total']} |",
        f"| image bytes | {images['bytes'] / 1024**3:.2f} GiB |",
        f"| images by domain | {images['by_domain']} |",
        f"| images by license | {images['by_license']} |",
        f"| near-duplicate groups | {images['near_duplicate_groups']} |",
        f"| QA records | {qa['total']} |",
        f"| QA by domain | {qa['by_domain']} |",
        f"| QA by task type | {qa['by_task_type']} |",
        f"| QA by difficulty | {qa['by_difficulty']} |",
    ]
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--qa", type=Path, action="append", default=[], help="QA JSONL (repeatable)")
    parser.add_argument("--output", type=Path, required=True, help="stats JSON path")
    parser.add_argument("--markdown", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root: Path = args.data_root
    images_path = root / "images.jsonl"
    if not images_path.exists():
        print(f"error: {images_path} does not exist", file=sys.stderr)
        return 1
    images = list(read_jsonl(images_path, ImageRecord))
    rejections_path = root / "rejections.jsonl"
    rejections = list(read_jsonl(rejections_path, CollectionRejection)) if rejections_path.exists() else []
    qa: list[QARecord] = []
    for path in args.qa:
        qa.extend(read_jsonl(path, QARecord))
    stats = summarise(images, rejections, qa)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(stats), encoding="utf-8")
    print(json.dumps(stats["images"], ensure_ascii=False, sort_keys=True))
    print(json.dumps(stats["qa"], ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
