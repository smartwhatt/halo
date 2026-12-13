"""Weighted, image-group-aware sampling for the frozen real-image curriculum."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def weight(record: dict[str, Any], config: dict[str, Any], empirical: dict[str, float]) -> float:
    band = str((record.get("structural_difficulty") or {}).get("band") or (record.get("difficulty") or {}).get("band"))
    confidence = str(record.get("confidence_tier") or "high")
    skill = str(record.get("task_type") or "relative_position")
    value = float(config["skills"].get(skill, 1.0))
    value *= float(config["structural_bands"].get(band, 1.0))
    value *= float(config["confidence"].get(confidence, 0.0))
    value *= float(config["domains"].get("thai_real" if record.get("domain") == "thai_real" else "general_real", 1.0))
    value *= float(empirical.get(record.get("image_id"), 1.0))
    return max(0.0, value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa", type=Path, default=Path("data/hero_training/heuristic_high_confidence/qa.jsonl"))
    parser.add_argument("--images", type=Path, default=Path("data/hero_training/image.jsonl"))
    parser.add_argument("--config", type=Path, default=Path("data/hero_training/curriculum.json"))
    parser.add_argument("--empirical", type=Path, default=None, help="optional image_id -> success-rate JSON")
    parser.add_argument("--target", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("data/hero_training/sampled_heuristic_high_confidence.jsonl"))
    args = parser.parse_args()
    records = read_jsonl(args.qa)
    config = json.loads(args.config.read_text())
    empirical = json.loads(args.empirical.read_text()) if args.empirical and args.empirical.is_file() else {}
    # One question per image keeps an elementary image from flooding a batch; keep both when
    # the image has a structural/compositional question.
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("split") == "train":
            by_image[record["image_id"]].append(record)
    chosen = []
    rng = random.Random(args.seed)
    for _image_id, candidates in by_image.items():
        candidates.sort(key=lambda record: (-weight(record, config, empirical), record["qa_id"]))
        chosen.append(candidates[0])
        for extra in candidates[1:]:
            if (
                str((extra.get("structural_difficulty") or extra.get("difficulty") or {}).get("band")) != "elementary"
                and rng.random() < 0.25
            ):
                chosen.append(extra)
    rng.shuffle(chosen)
    chosen = chosen[: args.target]
    args.out.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in chosen), encoding="utf-8")
    summary = {
        "requested": args.target,
        "sampled": len(chosen),
        "images": len({record["image_id"] for record in chosen}),
        "domains": dict(Counter(record["domain"] for record in chosen)),
        "bands": dict(
            Counter(
                str((record.get("structural_difficulty") or record.get("difficulty") or {}).get("band"))
                for record in chosen
            )
        ),
        "confidence": dict(Counter(record.get("confidence_tier", "high") for record in chosen)),
        "task_types": dict(Counter(record["task_type"] for record in chosen)),
        "empirical_images": len(empirical),
        "seed": args.seed,
    }
    (args.out.with_suffix(".summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
