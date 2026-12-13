"""Build dhash near-duplicate groups for the annotated real-image partition."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("data/images.jsonl"))
    parser.add_argument("--questions", type=Path, default=Path("data/hero_frozen/questions.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/hero_frozen/near_duplicate_groups.json"))
    parser.add_argument("--threshold", type=int, default=12)
    args = parser.parse_args()
    question_ids = {str(row["image_id"]) for row in read_jsonl(args.questions)}
    rows = [row for row in read_jsonl(args.images) if str(row["image_id"]) in question_ids]
    values = []
    for row in rows:
        dhash = (row.get("content") or {}).get("dhash")
        values.append((str(row["image_id"]), int(dhash, 16) if dhash else None))
    parent = list(range(len(values)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    pairs = 0
    for index, (_, left_hash) in enumerate(values):
        if left_hash is None:
            continue
        for other in range(index + 1, len(values)):
            right_hash = values[other][1]
            if right_hash is not None and (left_hash ^ right_hash).bit_count() <= args.threshold:
                union(index, other)
                pairs += 1
    groups = defaultdict(list)
    for index, (image_id, _) in enumerate(values):
        groups[find(index)].append(image_id)
    mapping = {image_id: f"nd_{root}" for root, ids in groups.items() for image_id in ids}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "threshold_hamming": args.threshold,
                "source": "content.dhash union-find over annotated images",
                "images": len(values),
                "pairs": pairs,
                "clusters": len(groups),
                "groups": mapping,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "images": len(values),
                "pairs": pairs,
                "clusters": len(groups),
                "max_cluster": max(map(len, groups.values())) if groups else 0,
            },
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
