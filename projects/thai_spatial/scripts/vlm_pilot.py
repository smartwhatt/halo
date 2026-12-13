"""Select and stage a stratified VLM pilot: reviewed images plus Thai/general strata.

The pilot covers (a) every image a human actually reviewed in `qc_ratings.csv`, so old
and new questions can be compared on exactly those images, and (b) a stratified sample
by scene complexity and domain, deliberately including likely-unsuitable images (no
objects, one object, human-detail close-ups) rather than only rich scenes.

    python -m scripts.vlm_pilot --data-root data --qc-ratings qc_ratings.csv \\
        --out-dir data/vlm_pilot --thai 100 --general 100 --copy-images
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from thai_spatial.schemas import ImageRecord, QARecord, read_jsonl

STRATA = ("reviewed", "unsuitable_candidate", "low", "medium", "high")


@dataclass(kw_only=True)
class ImageComplexity:
    image_id: str
    object_count: int = 0
    depth_layers: int = 0

    @property
    def stratum(self) -> str:
        if self.object_count == 0:
            return "unsuitable_candidate"
        if self.object_count <= 2:
            return "low"
        if self.object_count <= 6:
            return "medium"
        return "high"


def load_complexity(scene_paths: Sequence[Path]) -> dict[str, ImageComplexity]:
    """Object count and depth-layer count per image from scene graph files.

    Scene files can be several hundred MB; the pilot only needs two counts, so the
    lines are parsed as plain JSON rather than decoded into full SceneGraph records.
    """
    complexity: dict[str, ImageComplexity] = {}
    for path in scene_paths:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                graph = payload.get("scene_graph") if isinstance(payload.get("scene_graph"), dict) else payload
                image_id = graph.get("image_id")
                objects = graph.get("objects") or []
                if not isinstance(image_id, str) or not isinstance(objects, list):
                    continue
                layers = {
                    obj.get("depth", {}).get("layer")
                    for obj in objects
                    if isinstance(obj, dict) and isinstance(obj.get("depth"), dict)
                }
                count = len(objects)
                current = complexity.get(image_id)
                if current is None or count > current.object_count:
                    complexity[image_id] = ImageComplexity(
                        image_id=image_id, object_count=count, depth_layers=len(layers) or 1
                    )
    return complexity


def reviewed_image_ids(qc_ratings: Path) -> list[str]:
    """Image ids that carry any human rating/verdict/flag/comment in the QC CSV."""
    ids: list[str] = []
    with qc_ratings.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            reviewed = any(
                (row.get(field) or "").strip() for field in ("rating", "verdict", "flags", "comment", "updated_at")
            )
            image_id = (row.get("image_id") or "").strip()
            if reviewed and image_id and image_id not in ids:
                ids.append(image_id)
    return ids


def _select_domain(
    candidates: list[ImageRecord],
    complexity: dict[str, ImageComplexity],
    *,
    limit: int,
    reviewed: set[str],
    rng: random.Random,
) -> list[ImageRecord]:
    by_stratum: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in candidates:
        info = complexity.get(record.image_id)
        stratum = info.stratum if info is not None else "unsuitable_candidate"
        by_stratum[stratum].append(record)
    selected: list[ImageRecord] = []
    selected_ids: set[str] = set()
    for image_id in reviewed:
        match = next((record for record in candidates if record.image_id == image_id), None)
        if match is not None:
            selected.append(match)
            selected_ids.add(image_id)
    remaining = max(0, limit - len(selected))
    # Weight so every stratum is represented, with room for likely-unsuitable images.
    shares = {"reviewed": 0, "unsuitable_candidate": 0.18, "low": 0.27, "medium": 0.33, "high": 0.22}
    for stratum, share in shares.items():
        pool = [record for record in by_stratum[stratum] if record.image_id not in selected_ids]
        rng.shuffle(pool)
        take = max(0, round(remaining * share))
        for record in pool[:take]:
            selected.append(record)
            selected_ids.add(record.image_id)
    if len(selected) < limit:
        leftovers = [record for record in candidates if record.image_id not in selected_ids]
        rng.shuffle(leftovers)
        selected.extend(leftovers[: limit - len(selected)])
    return selected[:limit]


def _copy_previews(data_root: Path, record: ImageRecord, images_dir: Path, full_dir: Path) -> dict[str, str]:
    source = data_root / record.content.storage_path
    paths: dict[str, str] = {}
    if not source.is_file():
        return paths
    for target_dir, longest, name in ((images_dir, 420, "thumb"), (full_dir, 1400, "full")):
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"{record.image_id}.jpg"
        with Image.open(source) as picture:
            picture = ImageOps.exif_transpose(picture).convert("RGB")
            picture.thumbnail((longest, longest))
            picture.save(target, "JPEG", quality=82 if name == "thumb" else 86)
        paths[name] = f"{target_dir.name}/{target.name}"
    return paths


def build_pilot(
    *,
    data_root: Path,
    qc_ratings: Path,
    out_dir: Path,
    thai_limit: int,
    general_limit: int,
    seed: int,
    copy_images: bool,
) -> dict[str, Any]:
    images = list(read_jsonl(data_root / "images.jsonl", ImageRecord))
    by_domain: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in images:
        by_domain[record.domain.value].append(record)
    complexity: dict[str, ImageComplexity] = {}
    for name in ("thai_scenes.jsonl", "general_scenes.jsonl"):
        complexity.update(load_complexity([data_root / name]))
    reviewed = reviewed_image_ids(qc_ratings)
    rng = random.Random(seed)
    selected: list[ImageRecord] = []
    selected += _select_domain(
        by_domain.get("thai_real", []), complexity, limit=thai_limit, reviewed=set(reviewed), rng=rng
    )
    selected += _select_domain(
        by_domain.get("general_real", []), complexity, limit=general_limit, reviewed=set(reviewed), rng=rng
    )
    seen: set[str] = set()
    unique: list[ImageRecord] = []
    for record in selected:
        if record.image_id not in seen:
            seen.add(record.image_id)
            unique.append(record)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    full_dir = out_dir / "full"
    rows: list[dict[str, Any]] = []
    for record in unique:
        info = complexity.get(record.image_id)
        row: dict[str, Any] = {
            "image": record.to_dict(),
            "image_id": record.image_id,
            "domain": record.domain.value,
            "stratum": info.stratum if info is not None else "unknown",
            "object_count": info.object_count if info is not None else None,
            "depth_layers": info.depth_layers if info is not None else None,
            "reviewed": record.image_id in set(reviewed),
        }
        if copy_images:
            row.update(_copy_previews(data_root, record, images_dir, full_dir))
        rows.append(row)
    (out_dir / "pilot_images.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    # Old QA for the reviewed images, so the comparison bundle can pair them with new questions.
    all_qa = data_root / "all_qa.jsonl"
    qa_paths = [all_qa] if all_qa.exists() else [data_root / "thai_qa.jsonl", data_root / "general_qa.jsonl"]
    reviewed_set = set(reviewed)
    old_rows: list[dict[str, Any]] = []
    seen_qa: set[str] = set()
    for path in qa_paths:
        if not path.exists():
            continue
        for record in read_jsonl(path, QARecord):
            if record.image_id in reviewed_set and record.qa_id not in seen_qa:
                seen_qa.add(record.qa_id)
                old_rows.append(record.to_dict())
    (out_dir / "reviewed_old_qa.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in old_rows), encoding="utf-8"
    )
    stats = {
        "selected": len(unique),
        "thai": sum(1 for row in rows if row["domain"] == "thai_real"),
        "general": sum(1 for row in rows if row["domain"] == "general_real"),
        "reviewed_images": reviewed,
        "reviewed_selected": sum(1 for row in rows if row["reviewed"]),
        "strata": dict(Counter(row["stratum"] for row in rows)),
        "domains": dict(Counter(row["domain"] for row in rows)),
        "old_reviewed_qa": len(old_rows),
        "images_copied": copy_images,
    }
    (out_dir / "pilot_meta.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--qc-ratings", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--thai", type=int, default=100)
    parser.add_argument("--general", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--copy-images", action="store_true")
    parser.add_argument("--copy-destination", type=Path, default=None, help="alternative preview destination")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = args.copy_destination or args.out_dir
    stats = build_pilot(
        data_root=args.data_root.resolve(),
        qc_ratings=args.qc_ratings.resolve(),
        out_dir=out_dir.resolve(),
        thai_limit=args.thai,
        general_limit=args.general,
        seed=args.seed,
        copy_images=args.copy_images,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
