"""Bounded pilot for extra compositional programs derived from existing grounding.

No provider is called. This measures how many deterministic programs the frozen object
inventories can support, and records why counting-style programs remain unsupported.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

MARGIN = 0.14
OVERLAP = 0.15


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def overlap(a1: float, a2: float, b1: float, b2: float) -> float:
    return max(0.0, min(a2, b2) - max(a1, b1))


def compare(a: dict[str, Any], b: dict[str, Any], axis: int) -> str | None:
    ca, cb = center(a["bbox"]), center(b["bbox"])
    vertical = overlap(a["bbox"][1], a["bbox"][3], b["bbox"][1], b["bbox"][3]) > OVERLAP
    horizontal = overlap(a["bbox"][0], a["bbox"][2], b["bbox"][0], b["bbox"][2]) > OVERLAP
    if abs(ca[axis] - cb[axis]) <= MARGIN:
        return None
    if axis == 0 and vertical:
        return "left" if ca[0] < cb[0] else "right"
    if axis == 1 and horizontal:
        return "above" if ca[1] < cb[1] else "below"
    return None


def label(obj: dict[str, Any]) -> str:
    return str(obj.get("label_th") or obj.get("id"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=Path("data/hero_frozen/questions.jsonl"))
    parser.add_argument("--limit-images", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("data/hero_frozen/compositional_pilot.json"))
    args = parser.parse_args()
    rows = read_jsonl(args.questions)
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_image[row["image_id"]].append(row)
    counts = Counter()
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    images = 0
    for image_id, records in list(by_image.items())[: args.limit_images]:
        objects = records[0].get("objects") or []
        if len(objects) < 4:
            continue
        images += 1
        seen_relations = {
            (r["program"].get("subject"), r["program"].get("reference"), r["program"].get("axis"))
            for r in records
            if (r.get("program") or {}).get("kind") == "relation"
        }
        multi_hop = 0
        for a in objects:
            for b in objects:
                if a["id"] == b["id"]:
                    continue
                for c in objects:
                    if c["id"] in {a["id"], b["id"]}:
                        continue
                    for axis in (0, 1):
                        ab, bc, ac = compare(a, b, axis), compare(b, c, axis), compare(a, c, axis)
                        if ab and bc and ac and (a["id"], b["id"], axis) not in seen_relations:
                            multi_hop += 1
                            if len(examples["multi_hop"]) < 5:
                                examples["multi_hop"].append(
                                    {
                                        "image_id": image_id,
                                        "path": [label(a), label(b), label(c)],
                                        "axis": "x" if axis == 0 else "y",
                                        "answer": ac,
                                        "question_th": f"{label(a)}อยู่ทาง{ac}ของ{label(c)}ใช่หรือไม่?",
                                    }
                                )
        counts["multi_hop"] += multi_hop
        # multiple constraints: one object left of anchor A and above anchor B
        multi_constraint = 0
        for obj in objects:
            for anchor in objects:
                for second in objects:
                    if len({obj["id"], anchor["id"], second["id"]}) < 3:
                        continue
                    if compare(obj, anchor, 0) and compare(obj, second, 1):
                        multi_constraint += 1
                        if len(examples["multi_constraint"]) < 5:
                            examples["multi_constraint"].append(
                                {
                                    "image_id": image_id,
                                    "subject": label(obj),
                                    "left_of": label(anchor),
                                    "above": label(second),
                                    "question_th": (
                                        f"{label(obj)}อยู่ทางซ้ายของ{label(anchor)}และอยู่ด้านบนของ{label(second)}ใช่หรือไม่?"
                                    ),
                                }
                            )
        counts["multi_constraint"] += multi_constraint
        # longer ordering and extra between anchors
        for axis, name in ((0, "x"), (1, "y")):
            ordered = sorted(objects, key=lambda o: center(o["bbox"])[axis])
            if len(ordered) >= 4 and all(
                abs(center(ordered[i]["bbox"])[axis] - center(ordered[i + 1]["bbox"])[axis]) > 0.08 for i in range(3)
            ):
                counts["ordering4"] += 1
                if len(examples["ordering4"]) < 5:
                    examples["ordering4"].append(
                        {
                            "image_id": image_id,
                            "axis": name,
                            "labels": [label(o) for o in ordered[:4]],
                            "question_th": f"เรียงลำดับวัตถุ 4 ชิ้นจาก{'ซ้ายไปขวา' if axis == 0 else 'บนลงล่าง'}อย่างไร?",
                        }
                    )
            for k in range(1, len(ordered) - 1):
                if (
                    abs(center(ordered[k]["bbox"])[axis] - center(ordered[k - 1]["bbox"])[axis]) > 0.08
                    and abs(center(ordered[k + 1]["bbox"])[axis] - center(ordered[k]["bbox"])[axis]) > 0.08
                ):
                    counts["between_extra"] += 1
                    if len(examples["between_extra"]) < 5:
                        examples["between_extra"].append(
                            {
                                "image_id": image_id,
                                "axis": name,
                                "anchors": [label(ordered[k - 1]), label(ordered[k]), label(ordered[k + 1])],
                            }
                        )
    report = {
        "images_considered": images,
        "candidate_counts": dict(counts),
        "novel_candidates": int(sum(counts.values())),
        "examples": dict(examples),
        "unsupported": {
            "conditional_counting": "verified object inventory is not proven complete; do not count absent objects",
            "logical_exclusion": "requires a complete inventory or region segmentation",
            "multi_hop": (
                "only transitive same-axis relations are generated; "
                "cross-axis/task-specific hops need a signed program"
            ),
        },
        "paid_calls": 0,
        "decision": "pilot only; no new QA verbalized or added to training without visual verification",
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {"images": images, **report["candidate_counts"], "novel": report["novel_candidates"], "paid_calls": 0},
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
