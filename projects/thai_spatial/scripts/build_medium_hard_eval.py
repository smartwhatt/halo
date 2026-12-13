"""Build a 200-question held-out medium/hard evaluation manifest from the frozen dataset."""

from __future__ import annotations

import argparse
import glob
import json
import random
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from scripts.hero_groups import DEFAULT_GROUPS, DEFAULT_PACKAGE, group_for, load_groups


def recorded_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return path.name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--qa", type=Path, default=None)
    parser.add_argument("--images-glob", default=None)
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
    domains = {}

    for path in sorted(glob.glob(str(args.images_glob))):
        table = pq.read_table(path, columns=["image_id", "domain", "thai_label"])
        for image_id, domain, thai_label in zip(
            table["image_id"].to_pylist(),
            table["domain"].to_pylist(),
            table["thai_label"].to_pylist(),
            strict=True,
        ):
            domains[image_id] = (domain, thai_label)
    rows = pq.read_table(args.qa).to_pylist()
    groups = load_groups(args.groups)
    candidates = []
    for row in rows:
        band = json.loads(row["structural_difficulty_json"]).get("band")
        if row["split"] not in ("val", "test") or band not in ("intermediate", "compositional"):
            continue
        if not row["eligible_for_training"] or row["contract_status"] != "ok":
            continue
        verdict = json.loads(row["verification_json"])
        if not (verdict.get("valid") and verdict.get("answer_consistent")):
            continue
        domain, thai_label = domains[row["image_id"]]
        candidates.append(
            {
                **row,
                "near_duplicate_group": group_for(row["image_id"], groups),
                "band": band,
                "domain": domain,
                "thai_label": thai_label,
                "source_group": "thai" if thai_label in ("thai", "thai_context") else "general",
            }
        )
    rng = random.Random(args.seed)
    selected = []
    seen_images = set()

    # Stratify by band / split / source group / answer type and take unique images.
    def pick(band: str, split: str, group: str, answer_type: str, count: int) -> None:
        pool = [
            row
            for row in candidates
            if row["band"] == band
            and row["split"] == split
            and row["source_group"] == group
            and row["symbolic_type"] == answer_type
            and row["image_id"] not in seen_images
        ]
        rng.shuffle(pool)
        for row in pool[:count]:
            selected.append(row)
            seen_images.add(row["image_id"])

    quotas = (
        ("compositional", "val", "thai", 12),
        ("compositional", "val", "general", 3),
        ("compositional", "test", "thai", 12),
        ("compositional", "test", "general", 3),
        ("intermediate", "val", "thai", 68),
        ("intermediate", "val", "general", 17),
        ("intermediate", "test", "thai", 68),
        ("intermediate", "test", "general", 17),
    )
    # Fill each quota using the available answer types in a stable order.
    for band, split, group, quota in quotas:
        answer_types = sorted(
            {
                row["symbolic_type"]
                for row in candidates
                if row["band"] == band and row["split"] == split and row["source_group"] == group
            }
        )
        remaining = quota
        for index, answer_type in enumerate(answer_types):
            share = remaining if index == len(answer_types) - 1 else max(1, quota // max(1, len(answer_types)))
            take = min(share, remaining)
            before = len(selected)
            pick(band, split, group, answer_type, take)
            remaining -= len(selected) - before
        if remaining:
            for row in candidates:
                if remaining <= 0:
                    break
                if (
                    row["band"] == band
                    and row["split"] == split
                    and row["source_group"] == group
                    and row["image_id"] not in seen_images
                ):
                    selected.append(row)
                    seen_images.add(row["image_id"])
                    remaining -= 1
    selected.sort(key=lambda row: (row["band"], row["split"], row["source_group"], row["qa_id"]))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "medium_hard_200.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected), encoding="utf-8"
    )
    manifest = {
        "name": "medium_hard_200",
        "questions": len(selected),
        "images": len({row["image_id"] for row in selected}),
        "bands": dict(Counter(row["band"] for row in selected)),
        "splits": dict(Counter(row["split"] for row in selected)),
        "source_groups": dict(Counter(row["source_group"] for row in selected)),
        "answer_types": dict(Counter(row["symbolic_type"] for row in selected)),
        "train_overlap": 0,
        "human_verified": False,
        "seed": args.seed,
        "qa_input": recorded_path(args.qa),
        "images_input": recorded_path(Path(args.images_glob)),
        "note": (
            "Held-out automated Tier B questions; not a human-verified benchmark. "
            "Medium/hard is structural only, not empirical difficulty."
        ),
    }
    (args.out_dir / "medium_hard_200.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
