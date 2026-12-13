"""Split a collected dataset into strict-license and CC BY-SA opt-in partitions.

The strict partition holds records whose license decision was `allow` (CC0, public
domain, CC BY); the opt-in partition holds share-alike (`cc-by-sa`) records that were
collected with `--accept-opt-in`. Both keep every provenance field, so the opt-in
partition can be trained on separately (and released under CC BY-SA 4.0) without
touching the strict corpus. QA files are filtered by image id.

    python -m scripts.partition_by_license --data-root data \\
        --qa data/all_qa.jsonl --out-dir data/partitions
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from thai_spatial.schemas import ImageRecord, QARecord, read_jsonl, write_jsonl

PARTITIONS = {False: "strict", True: "optin"}


def is_optin(record: ImageRecord) -> bool:
    """Whether an image needed the share-alike opt-in."""
    return record.license.decision.value == "opt_in" or record.license.id.startswith("cc-by-sa")


def partition(images: Sequence[ImageRecord], qa: Sequence[QARecord], out_dir: Path) -> dict[str, Any]:
    """Write `{images,qa}.jsonl` per partition and return the summary."""
    image_partitions: dict[str, list[ImageRecord]] = {"strict": [], "optin": []}
    for record in images:
        image_partitions["optin" if is_optin(record) else "strict"].append(record)
    image_ids = {name: {record.image_id for record in rows} for name, rows in image_partitions.items()}
    qa_partitions: dict[str, list[QARecord]] = {"strict": [], "optin": []}
    for record in qa:
        for name, ids in image_ids.items():
            if record.image_id in ids:
                qa_partitions[name].append(record)
                break
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for name in ("strict", "optin"):
        write_jsonl(out_dir / f"images_{name}.jsonl", image_partitions[name])
        write_jsonl(out_dir / f"qa_{name}.jsonl", qa_partitions[name])
        summary[name] = {
            "images": len(image_partitions[name]),
            "qa": len(qa_partitions[name]),
            "bytes": sum(record.content.bytes for record in image_partitions[name]),
            "by_source": dict(sorted(Counter(record.source.value for record in image_partitions[name]).items())),
            "by_license": dict(sorted(Counter(record.license.id for record in image_partitions[name]).items())),
            "by_domain": dict(sorted(Counter(record.domain.value for record in image_partitions[name]).items())),
        }
    summary["note"] = (
        "optin records were collected under the participant-approved share-alike opt-in; "
        "any external release of that partition must be CC BY-SA 4.0 with attribution."
    )
    (out_dir / "partition_stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--qa", type=Path, action="append", default=[])
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    images = list(read_jsonl(args.data_root / "images.jsonl", ImageRecord))
    qa: list[QARecord] = []
    for path in args.qa:
        qa.extend(read_jsonl(path, QARecord))
    summary = partition(images, qa, args.out_dir.resolve())
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
