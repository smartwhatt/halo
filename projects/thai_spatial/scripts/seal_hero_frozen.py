"""Seal the frozen real-image partition and its training subsets with checksums."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_lines(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def jsonl_ids(path: Path) -> set[str]:
    return {
        str(json.loads(line)["image_id"]) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-dir", type=Path, default=Path("data/hero_frozen"))
    parser.add_argument("--training-dir", type=Path, default=Path("data/hero_training"))
    parser.add_argument("--out", type=Path, default=Path("data/hero_frozen/manifest.json"))
    parser.add_argument("--inventory", type=Path, default=Path("data/images.jsonl"))
    parser.add_argument("--force", action="store_true", help="replace an existing sealed manifest")
    args = parser.parse_args()
    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} is already sealed; pass --force to reseal")
    entries: list[dict[str, Any]] = []
    for path in sorted(
        [
            args.frozen_dir / "questions.jsonl",
            args.frozen_dir / "near_duplicate_groups.json",
            args.training_dir / "image.jsonl",
            args.training_dir / "curriculum.json",
            *args.training_dir.glob("*/qa.jsonl"),
            *args.training_dir.glob("*/train.jsonl"),
            *args.training_dir.glob("*/val.jsonl"),
            *args.training_dir.glob("*/test.jsonl"),
        ]
    ):
        if not path.is_file():
            continue
        entries.append(
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "lines": count_lines(path) if path.suffix == ".jsonl" else None,
                "sha256": sha256(path),
            }
        )
    audit = json.loads((args.frozen_dir / "audit.json").read_text())
    question_ids = jsonl_ids(args.frozen_dir / "questions.jsonl")
    inventory_images = count_lines(args.inventory) if args.inventory.is_file() else None
    contract_failures = sum(
        1 for row in read_jsonl(args.frozen_dir / "questions.jsonl") if row.get("contract_status") != "ok"
    )
    manifest = {
        "schema_version": "thai_spatial_hero_frozen/1.0",
        "frozen_at": datetime.now(UTC).isoformat(),
        "status": "frozen",
        "paid_generation": "stopped; no further image grounding or bulk generation authorized",
        "source_questions": count_lines(args.frozen_dir / "questions.jsonl"),
        "images_with_qa": len(question_ids),
        "inventory_images": inventory_images,
        "audit": audit,
        "files": entries,
        "limitations": [
            "all QA accepted by an automated Mistral verifier; not human-verified",
            "Tier B is an accepted verifier partition, not a guarantee of correctness",
            "difficulty is structural only; empirical policy difficulty is unavailable",
            "real-image partition is Thai-heavy; see the audit and QA table for source counts",
            f"{contract_failures} questions fail the typed symbolic round-trip and are excluded from training subsets",
        ],
    }
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.out)
    print(
        json.dumps(
            {
                "questions": manifest["source_questions"],
                "images": manifest["images_with_qa"],
                "files": len(entries),
                "out": str(args.out),
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
