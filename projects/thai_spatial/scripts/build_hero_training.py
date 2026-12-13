"""Build frozen real-image training subsets and a Halo-compatible shared-schema export."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scripts.hero_groups import group_for, load_groups
from thai_spatial.data.export import frozen_qa
from thai_spatial.data.export.halo_sft import build_sft_rows, write_halo_sft_jsonl
from thai_spatial.schemas import Domain, ImageRecord, QARecord


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def group_split(group: str) -> str:
    digest = hashlib.sha256(group.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 10
    return "train" if bucket < 8 else "val" if bucket == 8 else "test"


def qa_record(record: dict[str, Any], image: dict[str, Any], groups: dict[str, str]) -> QARecord:
    """The shared frozen-question mapping, with the split resolved from the image's near-duplicate group."""
    split = group_split(group_for(record["image_id"], groups))
    label = (image.get("thai_relevance") or {}).get("label") or "unknown"
    return frozen_qa.qa_record(
        frozen_qa.question_view(record),
        image_domain=Domain(image.get("domain", "general_real")),
        image_thai_label=str(label),
        split=split,
    )


def balanced_elementary(records: list[dict[str, Any]], seed: int = 42) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("contract_status") != "ok":
            continue
        if record["structural_difficulty"]["band"] != "elementary":
            continue
        buckets[str(record.get("symbolic"))].append(record)
    random.Random(seed).shuffle(records)
    target = min((len(v) for v in buckets.values()), default=0)
    chosen = []
    for answer in sorted(buckets):
        chosen.extend(sorted(buckets[answer], key=lambda r: (r["image_id"], r["question_th"]))[:target])
    return chosen


def write_subset(
    name: str,
    records: list[dict[str, Any]],
    images: list[ImageRecord],
    image_by_id: dict[str, dict[str, Any]],
    out: Path,
) -> dict[str, Any]:
    groups = load_groups()
    qa = [qa_record(record, image_by_id[record["image_id"]], groups) for record in records]
    rows = build_sft_rows(images, qa, data_root=Path("data"), check_image_paths=False)
    subset = out / name
    subset.mkdir(parents=True, exist_ok=True)
    (subset / "qa.jsonl").write_text(
        "".join(json.dumps(q.to_dict(), ensure_ascii=False) + "\n" for q in qa), encoding="utf-8"
    )
    (subset / "manifest.json").write_text(
        json.dumps(
            {
                "name": name,
                "qa": len(qa),
                "images": len({q.image_id for q in qa}),
                "splits": dict(Counter(q.split for q in qa)),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    for split in ("train", "val", "test"):
        write_halo_sft_jsonl(
            subset / f"{split}.jsonl",
            [row for row in rows if row["qa_id"] in {q.qa_id for q in qa if q.split == split}],
            check_image_paths=False,
        )
    return {"qa": len(qa), "images": len({q.image_id for q in qa}), "splits": dict(Counter(q.split for q in qa))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=Path("data/hero_frozen/questions.jsonl"))
    parser.add_argument("--images", type=Path, default=Path("data/images.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/hero_training"))
    args = parser.parse_args()
    records = read_jsonl(args.questions)
    used_ids = {str(r["image_id"]) for r in records}
    image_rows = [row for row in read_jsonl(args.images) if str(row["image_id"]) in used_ids]
    images = [ImageRecord.from_dict(row) for row in image_rows]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "image.jsonl").write_text(
        "".join(json.dumps(image.to_dict(), ensure_ascii=False) + "\n" for image in images), encoding="utf-8"
    )
    all_ok = [
        r
        for r in records
        if r.get("contract_status") == "ok"
        and (r.get("verification") or {}).get("valid")
        and (r.get("verification") or {}).get("answer_consistent")
    ]
    high = [r for r in all_ok if r.get("confidence_tier") == "high"]
    compositional = [
        r
        for r in all_ok
        if r["structural_difficulty"]["band"] == "compositional"
        and str((r.get("program") or {}).get("kind")) in {"between", "ordering"}
    ]
    subsets = {
        "heuristic_high_confidence": high,
        "elementary_balanced": balanced_elementary(high),
        "compositional": compositional,
        "tier_b_ablation": all_ok,
    }
    report = {"source_questions": len(records), "contract_ok": len(all_ok), "images": len(images), "subsets": {}}
    for name, subset_records in subsets.items():
        report["subsets"][name] = write_subset(
            name, subset_records, images, {str(row["image_id"]): row for row in image_rows}, args.out
        )
    curriculum = {
        "version": 1,
        "seed": 42,
        "source": "data/hero_frozen/questions.jsonl",
        "domains": {"thai_real": 0.5, "general_real": 0.5},
        "structural_bands": {"elementary": 0.6, "intermediate": 0.3, "compositional": 0.1},
        "confidence": {"high": 1.0, "medium": 0.25, "low": 0.0},
        "skills": {"relative_position": 0.6, "comparison": 0.1, "ordering": 0.2, "between": 0.1},
        "empirical_difficulty": "unavailable; refresh from policy rollout success in RL",
        "sampling": "sample by image group, not question, to avoid leakage; cap 1 elementary question per image",
    }
    (args.out / "curriculum.json").write_text(
        json.dumps(curriculum, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.out / "build_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
