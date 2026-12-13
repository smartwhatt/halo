"""Build decontaminated medium/hard train and test manifests and Parquet files."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.hero_groups import DEFAULT_GROUPS, DEFAULT_PACKAGE, group_for, load_groups


def recorded_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return path.name


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def image_info(pattern: str, groups: dict[str, str]) -> dict[str, dict]:
    result = {}
    for path in sorted(glob.glob(str(pattern))):
        table = pq.read_table(path, columns=["image_id", "domain", "thai_label"])
        for row in table.to_pylist():
            row["near_duplicate_group"] = group_for(row["image_id"], groups)
            result[row["image_id"]] = row
    return result


def enrich(row: dict, images: dict[str, dict]) -> dict:
    image = images[row["image_id"]]
    return {
        **row,
        "qa_split": row["split"],
        "band": json.loads(row["structural_difficulty_json"])["band"],
        "domain": image["domain"],
        "source_group": "thai" if image["thai_label"] in ("thai", "thai_context") else "general",
        "near_duplicate_group": image["near_duplicate_group"],
    }


def pick(
    candidates: list[dict], *, band: str, group: str, count: int, seen: set[str], rng: random.Random
) -> list[dict]:
    pool = [
        row
        for row in candidates
        if row["band"] == band and row["source_group"] == group and row["image_id"] not in seen
    ]
    rng.shuffle(pool)
    chosen = []
    for row in pool:
        if len(chosen) >= count:
            break
        chosen.append(row)
        seen.add(row["image_id"])
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--qa", type=Path, default=None)
    parser.add_argument("--images-glob", default=None)
    parser.add_argument("--test", type=Path, default=Path("data/hero_eval/medium_hard_200.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/hero_eval"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--groups", type=Path, default=DEFAULT_GROUPS)
    args = parser.parse_args()
    if args.qa is None:
        args.qa = args.package_root / "qa" / "train-00000-of-00001.parquet"
    if args.images_glob is None:
        args.images_glob = str(args.package_root / "images" / "*.parquet")
    if not args.qa.is_file():
        raise SystemExit(f"QA table is missing: {args.qa}")
    groups = load_groups(args.groups)

    images = image_info(args.images_glob, groups)
    rows = pq.read_table(args.qa).to_pylist()
    test = [enrich(row, images) for row in read_rows(args.test)]
    test_groups = {row["near_duplicate_group"] for row in test}
    test_images = {row["image_id"] for row in test}
    train_candidates = []
    for row in rows:
        if row["split"] != "train" or not row["eligible_for_training"] or row["contract_status"] != "ok":
            continue
        verdict = json.loads(row["verification_json"])
        if not (verdict.get("valid") and verdict.get("answer_consistent")):
            continue
        enriched = enrich(row, images)
        if enriched["band"] not in ("intermediate", "compositional"):
            continue
        if enriched["near_duplicate_group"] in test_groups or enriched["image_id"] in test_images:
            continue
        train_candidates.append(enriched)
    rng = random.Random(args.seed)
    seen: set[str] = set()
    train = []
    # Mirror the test band/source mix: 170 intermediate / 30 compositional, 160 Thai / 40 general.
    for band, group, count in (
        ("intermediate", "thai", 136),
        ("intermediate", "general", 34),
        ("compositional", "thai", 24),
        ("compositional", "general", 6),
    ):
        train.extend(pick(train_candidates, band=band, group=group, count=count, seen=seen, rng=rng))
    for row, split in [(row, "train") for row in train] + [(row, "test") for row in test]:
        row["eval_split"] = split
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "medium_hard_train_200.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in train), encoding="utf-8"
    )
    (args.out_dir / "medium_hard_test_200.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in test), encoding="utf-8"
    )
    columns = [
        "qa_id",
        "image_id",
        "eval_split",
        "band",
        "domain",
        "source_group",
        "near_duplicate_group",
        "question_th",
        "answer_th",
        "symbolic_type",
        "symbolic_value_json",
        "symbolic_label_th",
        "symbolic_surfaces_json",
        "program_json",
        "program_text",
        "objects_json",
        "verification_json",
        "structural_difficulty_json",
        "reasoning_operations_json",
        "heuristic_confidence",
        "heuristic_confidence_tier",
    ]
    for name, subset in (("medium_hard_train", train), ("medium_hard_test", test)):
        table = pa.Table.from_pylist([{key: row.get(key) for key in columns} for row in subset])
        pq.write_table(table, args.out_dir / f"{name}.parquet", compression="zstd")
    manifest = {
        "name": "medium_hard_200_decontaminated",
        "train": len(train),
        "test": len(test),
        "train_images": len({row["image_id"] for row in train}),
        "test_images": len({row["image_id"] for row in test}),
        "train_bands": dict(Counter(row["band"] for row in train)),
        "test_bands": dict(Counter(row["band"] for row in test)),
        "train_source_groups": dict(Counter(row["source_group"] for row in train)),
        "test_source_groups": dict(Counter(row["source_group"] for row in test)),
        "image_overlap": len({row["image_id"] for row in train} & {row["image_id"] for row in test}),
        "near_duplicate_group_overlap": len({row["near_duplicate_group"] for row in train} & test_groups),
        "seed": args.seed,
        "test_input": recorded_path(args.test),
        "test_input_sha256": hashlib.sha256(args.test.read_bytes()).hexdigest(),
        "qa_input": recorded_path(args.qa),
        "images_input": recorded_path(Path(args.images_glob)),
        "train_uses_actual_train_split": all(row.get("qa_split") == "train" for row in train),
        "test_uses_validation_or_test_split": all(row.get("qa_split") in ("val", "test") for row in test),
        "human_verified": False,
        "note": "Held-out automated Tier B questions; medium/hard is structural, not empirical difficulty.",
    }
    (args.out_dir / "medium_hard_splits.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
