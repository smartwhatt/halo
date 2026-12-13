"""Build a self-contained Parquet package for the frozen real-image dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.hero_groups import DEFAULT_GROUPS, group_for, load_groups
from scripts.seal_hf_package import write_checksums

BATCH = 400
IMAGE_FIELDS = [
    "image_id",
    "sha256",
    "width",
    "height",
    "source",
    "domain",
    "source_key",
    "source_url",
    "file_url",
    "license_id",
    "license_name",
    "license_url",
    "license_decision",
    "attribution_text",
    "author",
    "credit",
    "source_page_url",
    "geo_json",
    "provenance_json",
    "thai_label",
    "thai_evidence_json",
    "near_duplicate_group",
    "categories_json",
    "image",
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def split_for(group: str) -> str:
    bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 10
    return "train" if bucket < 8 else "val" if bucket == 8 else "test"


def qa_row(
    record: dict[str, Any],
    image: dict[str, Any],
    groups: dict[str, str],
    high: set[str],
    tierb: set[str],
    elementary: set[str],
    compositional: set[str],
) -> dict[str, Any]:
    typed = record.get("typed_answer") or {}
    contract_ok = record.get("contract_status") == "ok"
    group = group_for(record["image_id"], groups)
    split = "audit" if not contract_ok else split_for(group)
    return {
        "qa_id": "qa_" + hashlib.sha256(f"{record['image_id']}::{record['question_th']}".encode()).hexdigest()[:16],
        "image_id": record["image_id"],
        "split": split,
        "question_th": record["question_th"],
        "answer_th": record["answer_th"],
        "symbolic_type": typed.get("type"),
        "symbolic_value_json": json.dumps(typed.get("value"), ensure_ascii=False),
        "symbolic_label_th": typed.get("label_th"),
        "symbolic_legacy": json.dumps(record.get("legacy_symbolic"), ensure_ascii=False),
        "symbolic_surfaces_json": json.dumps(record.get("symbolic_surfaces") or {}, ensure_ascii=False),
        "program_json": json.dumps(record.get("program") or {}, ensure_ascii=False),
        "program_text": record.get("program_text"),
        "objects_json": json.dumps(record.get("objects") or [], ensure_ascii=False),
        "verification_json": json.dumps(record.get("verification") or {}, ensure_ascii=False),
        "structural_difficulty_json": json.dumps(record.get("structural_difficulty") or {}, ensure_ascii=False),
        "reasoning_operations_json": json.dumps(record.get("reasoning_operations") or [], ensure_ascii=False),
        "grounding_confidence_mean": (record.get("grounding") or {}).get("grounding_confidence_mean"),
        "grounding_confidence_min": (record.get("grounding") or {}).get("grounding_confidence_min"),
        "heuristic_confidence": record.get("heuristic_confidence"),
        "heuristic_confidence_tier": record.get("confidence_tier"),
        "empirical_difficulty": None,
        "contract_status": record.get("contract_status"),
        "contract_reason": record.get("contract_reason"),
        "eligible_for_training": contract_ok,
        "heuristic_high_confidence": record["image_id"] + "::" + record["question_th"] in high,
        "elementary_balanced": record["image_id"] + "::" + record["question_th"] in elementary,
        "compositional": record["image_id"] + "::" + record["question_th"] in compositional,
        "tier_b_ablation": record["image_id"] + "::" + record["question_th"] in tierb,
    }


def image_row(image: dict[str, Any], root: Path, groups: dict[str, str]) -> dict[str, Any]:
    content = image.get("content") or {}
    license_info = image.get("license") or {}
    attribution = image.get("attribution") or {}
    geo = image.get("geo") or {}
    thai = image.get("thai_relevance") or {}
    path = root / str(content.get("storage_path"))
    return {
        "image_id": image["image_id"],
        "sha256": content.get("sha256"),
        "width": content.get("width"),
        "height": content.get("height"),
        "source": image.get("source"),
        "domain": image.get("domain"),
        "source_key": image.get("source_key"),
        "source_url": image.get("source_url"),
        "file_url": image.get("file_url"),
        "license_id": license_info.get("id"),
        "license_name": license_info.get("name"),
        "license_url": license_info.get("url"),
        "license_decision": license_info.get("decision"),
        "attribution_text": attribution.get("attribution_text"),
        "author": attribution.get("author"),
        "credit": attribution.get("credit"),
        "source_page_url": attribution.get("source_page_url"),
        "geo_json": json.dumps(geo, ensure_ascii=False),
        "provenance_json": json.dumps(image.get("provenance") or {}, ensure_ascii=False),
        "thai_label": thai.get("label"),
        "thai_evidence_json": json.dumps(thai.get("evidence") or [], ensure_ascii=False),
        "near_duplicate_group": group_for(image["image_id"], groups),
        "categories_json": json.dumps(image.get("categories") or [], ensure_ascii=False),
        "image": {"bytes": path.read_bytes(), "path": path.name},
    }


def read_member_set(path: Path) -> set[str]:
    if not path.is_file():
        raise FileNotFoundError(f"training subset is missing: {path}")
    result = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            result.add(f"{row['image_id']}::{row['question_th']}")
    if not result:
        raise ValueError(f"training subset is empty: {path}")
    return result


EVAL_ARTIFACTS = (
    "medium_hard_train.parquet",
    "medium_hard_test.parquet",
    "medium_hard_splits.manifest.json",
)


def copy_eval_artifacts(eval_dir: Path, out: Path) -> None:
    """Copy exactly the three committed evaluation artifacts; refuse a partial set."""
    missing = [name for name in EVAL_ARTIFACTS if not (eval_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"evaluation artifacts missing from {eval_dir}: {missing}")
    (out / "eval").mkdir(parents=True, exist_ok=True)
    for name in EVAL_ARTIFACTS:
        (out / "eval" / name).write_bytes((eval_dir / name).read_bytes())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=Path("data/hero_frozen/questions.jsonl"))
    parser.add_argument("--images", type=Path, default=Path("data/images.jsonl"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--training-dir", type=Path, default=Path("data/hero_training"))
    parser.add_argument("--out", type=Path, default=Path("data/hf_upload_v2"))
    parser.add_argument("--image-shard-size", type=int, default=500)
    parser.add_argument("--card", type=Path, default=Path("configs/data/hf_dataset_card.md"))
    parser.add_argument("--eval-dir", type=Path, default=Path("data/hero_eval"))
    parser.add_argument("--groups", type=Path, default=DEFAULT_GROUPS)
    parser.add_argument("--loading-example", type=Path, default=Path("configs/data/hf_loading_example.py"))
    args = parser.parse_args()
    questions = read_jsonl(args.questions)
    image_ids = {str(row["image_id"]) for row in questions}
    images = [row for row in read_jsonl(args.images) if str(row["image_id"]) in image_ids]
    image_by_id = {str(row["image_id"]): row for row in images}

    high, tierb, elementary, compositional = (
        read_member_set(args.training_dir / name / "qa.jsonl")
        for name in ("heuristic_high_confidence", "tier_b_ablation", "elementary_balanced", "compositional")
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "images").mkdir(exist_ok=True)
    (args.out / "qa").mkdir(exist_ok=True)
    (args.out / "audit").mkdir(exist_ok=True)
    (args.out / "metadata").mkdir(parents=True, exist_ok=True)
    if args.card.is_file():
        (args.out / "README.md").write_text(args.card.read_text(encoding="utf-8"), encoding="utf-8")
    if args.loading_example.is_file():
        (args.out / "metadata" / "loading_example.py").write_text(
            args.loading_example.read_text(encoding="utf-8"), encoding="utf-8"
        )

    # QA: one row per question; excluded contract failures stay in the audit table, not train.
    groups = load_groups(args.groups)
    qa_rows = [
        qa_row(record, image_by_id[record["image_id"]], groups, high, tierb, elementary, compositional)
        for record in questions
    ]
    invalid = [row for row in qa_rows if not row["eligible_for_training"]]
    valid = [row for row in qa_rows if row["eligible_for_training"]]
    pq.write_table(pa.Table.from_pylist(valid), args.out / "qa" / "train-00000-of-00001.parquet", compression="zstd")
    pq.write_table(
        pa.Table.from_pylist(invalid), args.out / "audit" / "excluded_symbolic_invalid.parquet", compression="zstd"
    )

    for index, start in enumerate(range(0, len(images), args.image_shard_size)):
        batch_rows = [
            image_row(image, args.data_root, groups) for image in images[start : start + args.image_shard_size]
        ]
        table = pa.Table.from_pylist(batch_rows)
        pq.write_table(
            table,
            args.out
            / "images"
            / f"train-{index:05d}-of-{((len(images) - 1) // args.image_shard_size) + 1:05d}.parquet",
            compression="zstd",
        )
        print(f"images {start + len(batch_rows)}/{len(images)}", flush=True)

    license_counts: dict[str, int] = {}
    for image in images:
        license_id = str((image.get("license") or {}).get("id") or "unknown")
        license_counts[license_id] = license_counts.get(license_id, 0) + 1
    manifest = {
        "dataset_version": "real-v1.0.0",
        "schema_version": "hero_frozen/1.0",
        "images": len(images),
        "qa": len(valid),
        "audit_excluded": len(invalid),
        "splits": {split: sum(row["split"] == split for row in valid) for split in ("train", "val", "test")},
        "subsets": {
            name: sum(bool(row[name]) for row in valid)
            for name in ("heuristic_high_confidence", "elementary_balanced", "compositional", "tier_b_ablation")
        },
        "image_shards": len(list((args.out / "images").glob("*.parquet"))),
        "source": "data/hero_frozen/questions.jsonl",
        "generation": "frozen hybrid Mistral Batch; no further paid generation",
        "licenses": dict(sorted(license_counts.items())),
    }
    (args.out / "metadata" / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.out / "metadata" / "subset_membership.json").write_text(
        json.dumps(
            {
                "heuristic_high_confidence": len(high),
                "elementary_balanced": len(elementary),
                "compositional": len(compositional),
                "tier_b_ablation": len(tierb),
                "high_is_subset_of_tier_b": len(high - tierb) == 0,
                "tier_b_only_count": len(tierb - high),
                "tier_b_only": sorted(tierb - high),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    copy_eval_artifacts(args.eval_dir, args.out)
    write_checksums(args.out)
    print(json.dumps(manifest, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
