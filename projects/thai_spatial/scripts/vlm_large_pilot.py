"""Frozen 200-image stratified VLM pilot: sample, three variants, dry-run plan and sharded execution.

The sample is built once from `data/images.jsonl`, stratified by domain and scene-graph
complexity, then reused by every variant so a variant difference is never a sample
difference. The reviewed regression images live in their own manifest and never enter
the 200. A dry run (the default) writes the sample manifests and a plan with the exact
generation commands plus a call/cost estimate; `--execute` runs sharded generation,
merges the shards, freezes every candidate pool for solver comparisons, builds the
comparison/QC kits and writes the report JSON + Markdown. The image-conditioned and
bounded-repair variants depend on flags that are being integrated into
`scripts/vlm_generate.py`; the dry run reports them as PENDING_INTEGRATION and
`--execute` refuses to run them, naming the missing flags.

    # freeze the sample + write the plan (no API calls)
    python -m scripts.vlm_large_pilot --data-root data --out-dir data/vlm_large_pilot

    # run all three variants, then merge, freeze, compare and report
    python -m scripts.vlm_large_pilot --data-root data --out-dir data/vlm_large_pilot \
        --execute --shards 4 --concurrency 3
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scripts.vlm_merge_shards import merge_shards
from thai_spatial.config import ResolvedConfig, load_config
from thai_spatial.schemas import ImageRecord

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SCHEMA_VERSION = "vlm_large_pilot/1.0"

_DEFAULT_SAMPLE_SIZE = 200
_DEFAULT_SEED = 20261209
_DEFAULT_SHARDS = 1

_DOMAINS = ("thai_real", "general_real")
_COMPLEXITY_TIERS = ("unknown", "empty", "simple", "moderate", "rich")
#: Expected share of each scene-complexity tier inside one domain's quota. Sums to 1.
_TIER_WEIGHTS: dict[str, float] = {
    "unknown": 0.15,
    "empty": 0.05,
    "simple": 0.25,
    "moderate": 0.30,
    "rich": 0.25,
}
_SCENE_GRAPH_FILES = ("thai_scenes.jsonl", "general_scenes.jsonl")
_OLD_QA_FILES = ("all_qa.jsonl", "thai_qa.jsonl", "general_qa.jsonl")
_REVIEWED_MANIFEST = Path("vlm_pilot") / "reviewed_images.jsonl"
_IMAGE_INDEX = "images.jsonl"
_PILOT_FILE = "pilot_images.jsonl"

#: Candidate quota per difficulty band mirrored from the VLM pipeline (easy/medium/hard).
_DIFFICULTY_BANDS = 3
#: Token assumptions of `scripts/vlm_generate.py --dry-run`; kept in sync by `--dry-run` parity tests.
_ESTIMATED_INPUT_TOKENS = 1200
_ESTIMATED_OUTPUT_TOKENS = 400
#: Share of generated candidates expected to take one reversible repair attempt (estimate only).
_REPAIR_CANDIDATE_RATE = 0.25
#: One repair generation call plus a re-solve and re-criticise.
_REPAIR_CALLS_PER_ATTEMPT = 3

_PREVIEW_SIZES = (("images", 420, 82), ("full", 1400, 86))

_FUNNEL_STAGES = (
    "structure",
    "answer_contract",
    "difficulty",
    "spatial_skill",
    "solver",
    "critic",
    "selection",
    "other",
)


class PilotError(RuntimeError):
    """A precondition is missing: sample input, reviewed manifest, or a variant integration flag."""


# --------------------------------------------------------------------------------------
# Small file helpers
# --------------------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    """Path relative to the project root when inside it, absolute otherwise."""
    try:
        return path.resolve().relative_to(_PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PilotError(f"{_display_path(path)} does not hold a JSON object")
    return payload


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(_iter_jsonl(path))


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def _count_jsonl(path: Path) -> int:
    return sum(1 for _ in _iter_jsonl(path))


# --------------------------------------------------------------------------------------
# Scene complexity and image scanning
# --------------------------------------------------------------------------------------


def complexity_tier(object_count: int, relation_count: int, depth_layers: int) -> str:
    """Classify one scene graph into a complexity tier from object, relation and depth counts."""
    if object_count <= 0:
        return "empty"
    if object_count >= 8 or relation_count >= 7 or depth_layers >= 4:
        return "rich"
    if object_count <= 3 and relation_count <= 2:
        return "simple"
    return "moderate"


@dataclass(frozen=True, kw_only=True)
class SceneComplexity:
    object_count: int
    relation_count: int = 0
    depth_layers: int = 0

    @property
    def tier(self) -> str:
        return complexity_tier(self.object_count, self.relation_count, self.depth_layers)


@dataclass(frozen=True, kw_only=True)
class ImageMeta:
    image_id: str
    domain: str
    source: str


def scan_image_index(path: Path) -> tuple[dict[str, ImageMeta], dict[str, Any]]:
    """Stream `images.jsonl` once: per-image domain/source metadata plus a source fingerprint."""
    if not path.is_file():
        raise PilotError(f"image index not found at {_display_path(path)}; pass --data-root")
    index: dict[str, ImageMeta] = {}
    digest = hashlib.sha256()
    rows = 0
    with path.open("rb") as handle:
        for number, line in enumerate(handle, start=1):
            digest.update(line)
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as error:
                raise PilotError(f"{_display_path(path)} line {number} is not JSON: {error}") from error
            if not isinstance(payload, dict):
                raise PilotError(f"{_display_path(path)} line {number} is not a JSON object")
            image_id = payload.get("image_id")
            domain = payload.get("domain")
            source = payload.get("source")
            if not isinstance(image_id, str) or not isinstance(domain, str) or not isinstance(source, str):
                raise PilotError(
                    f"{_display_path(path)} line {number} needs string image_id/domain/source; "
                    "rebuild the image index before sampling"
                )
            index[image_id] = ImageMeta(image_id=image_id, domain=domain, source=source)
            rows += 1
    if not index:
        raise PilotError(f"{_display_path(path)} holds no image records; collect images before sampling")
    return index, {
        "path": _display_path(path),
        "rows": len(index),
        "non_empty_lines": rows,
        "sha256": digest.hexdigest(),
    }


def scan_scene_graphs(
    paths: Sequence[Path],
    known_image_ids: set[str],
) -> tuple[dict[str, SceneComplexity], dict[str, Any]]:
    """Stream scene-graph JSONL files into per-image object/relation/depth counts.

    Scene files reach several hundred MB, so only the three counts are decoded, not full
    `SceneGraph` records. A malformed line is counted and skipped; an absent file is
    recorded as missing rather than failing, so the caller can fall back to source strata.
    """
    complexity: dict[str, SceneComplexity] = {}
    files: list[dict[str, Any]] = []
    skipped = 0
    for path in paths:
        entry: dict[str, Any] = {"path": _display_path(path), "present": path.is_file(), "decoded": 0}
        if path.is_file():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        skipped += 1
                        continue
                    graph = payload.get("scene_graph") if isinstance(payload.get("scene_graph"), dict) else payload
                    image_id = graph.get("image_id")
                    if not isinstance(image_id, str) or image_id not in known_image_ids:
                        skipped += 1
                        continue
                    objects = graph.get("objects")
                    relations = graph.get("relations")
                    layers = graph.get("depth_layers")
                    object_count = len(objects) if isinstance(objects, list) else 0
                    relation_count = len(relations) if isinstance(relations, list) else 0
                    depth_layers = (
                        len(layers)
                        if isinstance(layers, list)
                        else len(
                            {
                                obj["depth"]["layer"]
                                for obj in objects or []
                                if isinstance(obj, dict)
                                and isinstance(obj.get("depth"), dict)
                                and isinstance(obj["depth"].get("layer"), int)
                            }
                        )
                    )
                    complexity[image_id] = SceneComplexity(
                        object_count=object_count,
                        relation_count=relation_count,
                        depth_layers=depth_layers,
                    )
                    entry["decoded"] += 1
        files.append(entry)
    return complexity, {"files": files, "skipped_lines": skipped, "images_with_scene_graph": len(complexity)}


# --------------------------------------------------------------------------------------
# Reviewed regression manifest
# --------------------------------------------------------------------------------------


def load_reviewed_manifest(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load the human-reviewed regression rows and fingerprint them; never modify the source."""
    if not path.is_file():
        raise PilotError(
            f"reviewed regression manifest not found at {_display_path(path)}; "
            "pass --reviewed-images pointing at the reviewed_images.jsonl export"
        )
    rows = _load_jsonl(path)
    if not rows:
        raise PilotError(f"{_display_path(path)} holds no reviewed images; expected the reviewed regression set")
    image_ids: list[str] = []
    for number, row in enumerate(rows, start=1):
        image_id = row.get("image_id")
        if not isinstance(image_id, str) or not isinstance(row.get("image"), dict):
            raise PilotError(
                f"{_display_path(path)} row {number} needs an image_id and an image mapping; "
                "regenerate it with scripts.vlm_pilot"
            )
        image_ids.append(image_id)
    if len(set(image_ids)) != len(image_ids):
        raise PilotError(f"{_display_path(path)} repeats an image_id; the regression set must stay unique")
    return rows, {
        "source": _display_path(path),
        "count": len(image_ids),
        "sha256": _sha256_file(path),
        "image_ids": image_ids,
    }


# --------------------------------------------------------------------------------------
# Stratified selection
# --------------------------------------------------------------------------------------


def _split_quota(total: int, keys: Sequence[str]) -> dict[str, int]:
    """Split a quota evenly, giving the remainder to the first keys in order."""
    base, remainder = divmod(total, len(keys))
    return {key: base + (1 if index < remainder else 0) for index, key in enumerate(keys)}


def _weighted_quotas(total: int, weights: Mapping[str, float], order: Sequence[str]) -> dict[str, int]:
    """Largest-remainder quota allocation; ties break by `order` so the result is deterministic."""
    positions = {key: index for index, key in enumerate(order)}
    weight_sum = sum(max(0.0, float(weights.get(key, 0.0))) for key in order)
    if total <= 0 or weight_sum <= 0:
        return {key: 0 for key in order}
    exact = {key: total * max(0.0, float(weights.get(key, 0.0))) / weight_sum for key in order}
    quotas = {key: int(value) for key, value in exact.items()}
    remainder = total - sum(quotas.values())
    ranked = sorted(order, key=lambda key: (-(exact[key] - quotas[key]), positions[key]))
    for key in ranked[:remainder]:
        quotas[key] += 1
    return quotas


def _choose_ids(pool: Sequence[str], take: int, *, seed: int, stratum: str) -> list[str]:
    """Pick `take` ids from a stratum with a seeded shuffle over the sorted pool."""
    ordered = sorted(pool)
    random.Random(f"{seed}:{stratum}").shuffle(ordered)
    return ordered[:take]


def _proportional_fill(deficit: int, capacity: Mapping[str, int], order: Sequence[str]) -> dict[str, int]:
    """Distribute `deficit` seats over leftover capacity, proportionally with a deterministic top-up."""
    if deficit <= 0:
        return {key: 0 for key in order}
    quotas = _weighted_quotas(deficit, {key: max(0, capacity[key]) for key in order}, order)
    allocation = {key: min(quotas[key], max(0, capacity[key])) for key in order}
    remaining = deficit - sum(allocation.values())
    positions = {key: index for index, key in enumerate(order)}
    while remaining > 0:
        key = max(order, key=lambda item: (capacity[item] - allocation[item], -positions[item]))
        if capacity[key] - allocation[key] <= 0:
            break
        allocation[key] += 1
        remaining -= 1
    return allocation


@dataclass(frozen=True, kw_only=True)
class StratumPlan:
    key: str
    domain: str
    tier: str | None
    available: int
    quota: int
    selected: int
    filled: int

    @property
    def shortfall(self) -> int:
        return max(0, self.quota - self.selected)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "domain": self.domain,
            "tier": self.tier,
            "available": self.available,
            "quota": self.quota,
            "selected": self.selected,
            "shortfall": self.shortfall,
            "filled_from_other_strata": self.filled,
        }


def select_stratified(
    *,
    image_index: Mapping[str, ImageMeta],
    complexity: Mapping[str, SceneComplexity],
    reviewed_ids: set[str],
    sample_size: int,
    seed: int,
) -> dict[str, Any]:
    """Choose a deterministic domain x complexity sample, excluding every reviewed image.

    Scene-graph strata are `(domain, tier)`; when no scene graph exists the strata fall
    back to `(domain, source)`. Tiers with fewer images than their quota are backfilled
    proportionally from the leftovers, so small or absent tiers (for example no `unknown`
    general images) never strand sample seats.
    """
    mode = "scene_graph" if complexity else "source_proxy"
    pools: dict[str, list[str]] = defaultdict(list)
    stratum_of: dict[str, str] = {}
    domain_order: list[str] = []
    for domain in _DOMAINS:
        if any(meta.domain == domain for meta in image_index.values()):
            domain_order.append(domain)
    if not domain_order:
        raise PilotError(f"image index holds no images in {_DOMAINS}; rebuild it before sampling")
    for image_id in sorted(image_index):
        if image_id in reviewed_ids:
            continue
        meta = image_index[image_id]
        domain = meta.domain if meta.domain in domain_order else None
        if domain is None:
            continue
        if mode == "scene_graph":
            tier = complexity[image_id].tier if image_id in complexity else "unknown"
            stratum = f"{domain}:{tier}"
        else:
            stratum = f"{domain}:{meta.source}"
        pools[stratum].append(image_id)
        stratum_of[image_id] = stratum
    strata_order: dict[str, list[str]] = {}
    for domain in domain_order:
        if mode == "scene_graph":
            strata_order[domain] = [f"{domain}:{tier}" for tier in _COMPLEXITY_TIERS]
        else:
            sources = sorted(
                {image_index[image_id].source for image_id in stratum_of if image_index[image_id].domain == domain}
            )
            strata_order[domain] = [f"{domain}:{source}" for source in sources]
    domain_quotas = _split_quota(sample_size, domain_order)
    quotas: dict[str, int] = {}
    tier_of: dict[str, str | None] = {}
    for domain in domain_order:
        strata = strata_order[domain]
        if mode == "scene_graph":
            per_tier = _weighted_quotas(domain_quotas[domain], _TIER_WEIGHTS, _COMPLEXITY_TIERS)
            for tier in _COMPLEXITY_TIERS:
                quotas[f"{domain}:{tier}"] = per_tier[tier]
                tier_of[f"{domain}:{tier}"] = tier
        else:
            available_by_source = {stratum: len(pools.get(stratum, [])) for stratum in strata}
            per_source = _weighted_quotas(domain_quotas[domain], available_by_source, strata)
            for stratum in strata:
                quotas[stratum] = per_source[stratum]
                tier_of[stratum] = None
    taken: dict[str, int] = {}
    taken_ids: dict[str, set[str]] = defaultdict(set)
    chosen: list[str] = []

    def take_from(stratum: str, count: int) -> None:
        if count <= 0:
            return
        remaining = [image_id for image_id in pools.get(stratum, []) if image_id not in taken_ids[stratum]]
        picked = _choose_ids(remaining, count, seed=seed, stratum=stratum)
        taken_ids[stratum].update(picked)
        taken[stratum] = taken.get(stratum, 0) + len(picked)
        chosen.extend(picked)

    for domain in domain_order:
        for stratum in strata_order[domain]:
            take_from(stratum, min(quotas.get(stratum, 0), len(pools.get(stratum, []))))
    # Backfill each domain's shortfall from that domain's leftover capacity, then across domains.
    for domain in domain_order:
        deficit = domain_quotas[domain] - sum(taken.get(stratum, 0) for stratum in strata_order[domain])
        if deficit <= 0:
            continue
        capacity = {stratum: len(pools.get(stratum, [])) - taken.get(stratum, 0) for stratum in strata_order[domain]}
        allocation = _proportional_fill(deficit, capacity, strata_order[domain])
        for stratum, extra in allocation.items():
            take_from(stratum, extra)
    total_taken = sum(taken.values())
    if total_taken < sample_size:
        all_strata = [stratum for domain in domain_order for stratum in strata_order[domain]]
        leftover_capacity = {stratum: len(pools.get(stratum, [])) - taken.get(stratum, 0) for stratum in all_strata}
        allocation = _proportional_fill(sample_size - total_taken, leftover_capacity, all_strata)
        for stratum, extra in allocation.items():
            take_from(stratum, extra)
    if len(chosen) < sample_size:
        available = sum(len(pool) for pool in pools.values())
        raise PilotError(
            f"cannot draw {sample_size} images from a pool of {available} (after excluding "
            f"{len(reviewed_ids)} reviewed images); lower --sample-size"
        )
    plans = [
        StratumPlan(
            key=stratum,
            domain=stratum.split(":", 1)[0],
            tier=tier_of.get(stratum),
            available=len(pools.get(stratum, [])),
            quota=quotas.get(stratum, 0),
            selected=taken.get(stratum, 0),
            filled=max(0, taken.get(stratum, 0) - min(quotas.get(stratum, 0), len(pools.get(stratum, [])))),
        )
        for domain in domain_order
        for stratum in strata_order[domain]
    ]
    counts_by_domain = Counter(image_index[image_id].domain for image_id in chosen)
    counts_by_tier = Counter(
        (complexity[image_id].tier if image_id in complexity else "unknown") for image_id in chosen
    )
    return {
        "mode": mode,
        "image_ids": sorted(chosen, key=lambda image_id: (image_index[image_id].domain, image_id)),
        "stratum_of": {image_id: stratum_of[image_id] for image_id in chosen},
        "strata": [plan.to_dict() for plan in plans],
        "counts_by_domain": dict(sorted(counts_by_domain.items())),
        "counts_by_tier": dict(sorted(counts_by_tier.items())) if mode == "scene_graph" else {},
    }


def sample_fingerprint(image_ids: Sequence[str], *, seed: int, target: int) -> str:
    """Stable fingerprint of the frozen sample; drift from these ids invalidates the pilot."""
    payload = json.dumps(
        {"seed": seed, "target": target, "image_ids": sorted(image_ids)},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------------------
# Preview images and pilot file
# --------------------------------------------------------------------------------------


def _load_image_payloads(path: Path, wanted: set[str]) -> dict[str, dict[str, Any]]:
    """Second streaming pass: keep only the raw image rows for the selected ids."""
    payloads: dict[str, dict[str, Any]] = {}
    if not wanted:
        return payloads
    for row in _iter_jsonl(path):
        image_id = row.get("image_id")
        if isinstance(image_id, str) and image_id in wanted:
            payloads[image_id] = row
        if len(payloads) == len(wanted):
            break
    return payloads


def _copy_previews(data_root: Path, payloads: Mapping[str, dict[str, Any]], out_dir: Path) -> dict[str, int]:
    """Copy thumb/full previews beside the pilot file; missing sources are counted, not fatal."""
    from PIL import Image, ImageOps

    copied = 0
    missing = 0
    for image_id, payload in payloads.items():
        content = payload.get("content")
        storage_path = content.get("storage_path") if isinstance(content, dict) else None
        source = data_root / storage_path if isinstance(storage_path, str) and storage_path else None
        if source is None or not source.is_file():
            missing += 1
            continue
        for name, longest, quality in _PREVIEW_SIZES:
            target = out_dir / name / f"{image_id}.jpg"
            if target.is_file():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(source) as picture:
                picture = ImageOps.exif_transpose(picture).convert("RGB")
                picture.thumbnail((longest, longest))
                picture.save(target, "JPEG", quality=quality)
        copied += 1
    return {"copied": copied, "missing": missing}


def _pilot_row(
    *,
    payload: dict[str, Any],
    stratum: str,
    complexity: SceneComplexity | None,
    copy_images: bool,
) -> dict[str, Any]:
    record = ImageRecord.from_dict(payload)
    row: dict[str, Any] = {
        "image": record.to_dict(),
        "image_id": record.image_id,
        "domain": record.domain.value,
        "stratum": stratum,
        "object_count": complexity.object_count if complexity else None,
        "relation_count": complexity.relation_count if complexity else None,
        "depth_layers": complexity.depth_layers if complexity else None,
        "reviewed": False,
    }
    if copy_images:
        row["thumb"] = f"images/{record.image_id}.jpg"
        row["full"] = f"full/{record.image_id}.jpg"
    return row


# --------------------------------------------------------------------------------------
# Sample build and reuse
# --------------------------------------------------------------------------------------


def build_sample(
    *,
    data_root: Path,
    out_dir: Path,
    reviewed_rows: Sequence[dict[str, Any]],
    reviewed_meta: dict[str, Any],
    sample_size: int,
    seed: int,
    copy_images: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build the frozen stratified sample, its manifest and the separate regression copy."""
    image_index, source_meta = scan_image_index(data_root / _IMAGE_INDEX)
    reviewed_ids = set(reviewed_meta["image_ids"])
    overlap = reviewed_ids & set(image_index)
    complexity, scene_stats = scan_scene_graphs([data_root / name for name in _SCENE_GRAPH_FILES], set(image_index))
    selection = select_stratified(
        image_index=image_index,
        complexity=complexity,
        reviewed_ids=reviewed_ids,
        sample_size=sample_size,
        seed=seed,
    )
    selected_ids = set(selection["image_ids"])
    payloads = _load_image_payloads(data_root / _IMAGE_INDEX, selected_ids)
    missing = sorted(selected_ids - set(payloads))
    if missing:
        raise PilotError(
            f"{len(missing)} selected images vanished from {_display_path(data_root / _IMAGE_INDEX)} "
            f"(for example {missing[0]}); rebuild the image index and pass --resample"
        )
    preview_stats = _copy_previews(data_root, payloads, out_dir) if copy_images else {"copied": 0, "missing": 0}
    rows = [
        _pilot_row(
            payload=payloads[image_id],
            stratum=selection["stratum_of"][image_id],
            complexity=complexity.get(image_id),
            copy_images=copy_images,
        )
        for image_id in selection["image_ids"]
    ]
    fingerprint = sample_fingerprint(selection["image_ids"], seed=seed, target=sample_size)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / _PILOT_FILE, rows)
    _write_jsonl(out_dir / "regression_images.jsonl", reviewed_rows)
    manifest: dict[str, Any] = {
        "schema_version": _SCHEMA_VERSION,
        "created_at": _utc_now(),
        "purpose": (
            "Frozen stratified sample for the controlled three-variant VLM pilot; reused unchanged by every variant."
        ),
        "sample": {
            "seed": seed,
            "target": sample_size,
            "selected": len(rows),
            "sample_fingerprint": fingerprint,
            "source": source_meta,
            "scene_graphs": {
                "mode": selection["mode"],
                **scene_stats,
                "coverage": {
                    "images": len(image_index),
                    "with_scene_graph": len(complexity),
                    "reviewed_images_present": len(overlap),
                },
            },
            "tier_weights": dict(_TIER_WEIGHTS) if selection["mode"] == "scene_graph" else None,
            "strata": selection["strata"],
            "counts_by_domain": selection["counts_by_domain"],
            "counts_by_tier": selection["counts_by_tier"],
            "previews": preview_stats,
            "paths": {
                "pilot_images": _display_path(out_dir / _PILOT_FILE),
                "images_dir": _display_path(out_dir / "images"),
                "full_dir": _display_path(out_dir / "full"),
            },
        },
        "regression": {
            **reviewed_meta,
            "path": _display_path(out_dir / "regression_images.jsonl"),
            "excluded_from_pilot": True,
            "note": (
                "Human-reviewed regression images; kept in this separate manifest and never mixed into the "
                "200-image pilot. Evaluate them in their own run so the pilot sample stays untouched."
            ),
        },
        "variants": [variant.to_dict() for variant in VARIANTS],
    }
    _write_json(out_dir / "manifest.json", manifest)
    return manifest, rows


def _ensure_previews(
    *,
    data_root: Path,
    out_dir: Path,
    rows: Sequence[dict[str, Any]],
) -> dict[str, int]:
    """Copy any missing preview for an already frozen pilot file."""
    missing_ids = {row["image_id"] for row in rows if not (out_dir / "images" / f"{row['image_id']}.jpg").is_file()}
    if not missing_ids:
        return {"copied": 0, "missing": 0}
    payloads = _load_image_payloads(data_root / _IMAGE_INDEX, missing_ids)
    return _copy_previews(data_root, payloads, out_dir)


def load_or_build_sample(
    *,
    data_root: Path,
    out_dir: Path,
    reviewed_rows: Sequence[dict[str, Any]],
    reviewed_meta: dict[str, Any],
    sample_size: int,
    seed: int,
    copy_images: bool,
    resample: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Reuse the frozen sample unless `resample`; refuse a sample that drifted from the 200 contract."""
    manifest_path = out_dir / "manifest.json"
    pilot_path = out_dir / _PILOT_FILE
    if not resample and manifest_path.is_file():
        manifest = _read_json(manifest_path)
        sample = manifest.get("sample")
        if not isinstance(sample, dict):
            raise PilotError(f"{_display_path(manifest_path)} has no sample block; pass --resample")
        if int(sample.get("target", -1)) != sample_size or int(sample.get("seed", -1)) != seed:
            raise PilotError(
                f"frozen sample at {_display_path(manifest_path)} was built with "
                f"target={sample.get('target')} seed={sample.get('seed')}; pass --resample to rebuild "
                f"for target={sample_size} seed={seed}"
            )
        if not pilot_path.is_file():
            raise PilotError(f"{_display_path(pilot_path)} is missing; pass --resample to rebuild the sample")
        rows = _load_jsonl(pilot_path)
        image_ids = [row.get("image_id") for row in rows if isinstance(row.get("image_id"), str)]
        if len(image_ids) != int(sample.get("selected", -1)):
            raise PilotError(
                f"{_display_path(pilot_path)} holds {len(image_ids)} rows but the manifest froze "
                f"{sample.get('selected')}; pass --resample"
            )
        fingerprint = sample_fingerprint(image_ids, seed=seed, target=sample_size)
        if fingerprint != sample.get("sample_fingerprint"):
            raise PilotError(
                f"{_display_path(pilot_path)} does not match the frozen sample fingerprint "
                f"({fingerprint} != {sample.get('sample_fingerprint')}); pass --resample"
            )
        mixed = set(image_ids) & set(reviewed_meta["image_ids"])
        if mixed:
            raise PilotError(
                f"frozen pilot mixes {len(mixed)} reviewed regression image(s) "
                f"(for example {sorted(mixed)[0]}); the regression set must stay separate, pass --resample"
            )
        warnings = [
            f"source image index changed since the sample was frozen "
            f"({sample.get('source', {}).get('sha256')} -> {_sha256_file(data_root / _IMAGE_INDEX)}); "
            "the sample stays frozen, pass --resample to rebuild"
        ]
        current_source = _sha256_file(data_root / _IMAGE_INDEX)
        if current_source == sample.get("source", {}).get("sha256"):
            warnings = []
        if copy_images:
            restored = _ensure_previews(data_root=data_root, out_dir=out_dir, rows=rows)
            if restored["copied"] or restored["missing"]:
                sample["previews"] = restored
                _write_json(manifest_path, manifest)
        if warnings:
            manifest["warnings"] = warnings
        return manifest, rows
    manifest, rows = build_sample(
        data_root=data_root,
        out_dir=out_dir,
        reviewed_rows=reviewed_rows,
        reviewed_meta=reviewed_meta,
        sample_size=sample_size,
        seed=seed,
        copy_images=copy_images,
    )
    return manifest, rows


# --------------------------------------------------------------------------------------
# Old deterministic QA (comparison reference)
# --------------------------------------------------------------------------------------


def build_old_qa(*, data_root: Path, image_ids: Sequence[str], out_path: Path) -> dict[str, Any]:
    """Collect deterministic QA rows for the sampled images so the comparison kit has a reference side."""
    wanted = set(image_ids)
    all_qa = data_root / "all_qa.jsonl"
    if all_qa.is_file():
        paths = [all_qa]
    else:
        paths = [path for path in (data_root / name for name in _OLD_QA_FILES[1:]) if path.is_file()]
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in paths:
        for row in _iter_jsonl(path):
            image_id = row.get("image_id")
            qa_id = row.get("qa_id")
            if image_id in wanted and isinstance(qa_id, str) and qa_id not in seen:
                seen.add(qa_id)
                rows.append(row)
    _write_jsonl(out_path, rows)
    return {
        "path": _display_path(out_path),
        "rows": len(rows),
        "images_covered": len({row.get("image_id") for row in rows}),
        "sources": [_display_path(path) for path in paths],
    }


# --------------------------------------------------------------------------------------
# Variants and their integration availability
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class Variant:
    key: str
    label: str
    description: str
    generate_flags: tuple[str, ...] = ()
    config_fields: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "description": self.description,
            "generate_flags": list(self.generate_flags),
            "config_fields": dict(self.config_fields),
        }


VARIANTS: tuple[Variant, ...] = (
    Variant(
        key="revised",
        label="revised_pipeline",
        description=(
            "Current revised pipeline: answer contract, three-axis difficulty policy, "
            "skill-conditioned generation and role-separated verification."
        ),
    ),
    Variant(
        key="image_conditioned",
        label="image_conditioned",
        description=(
            "Image-conditioned affordance assessment gates the supported skills and difficulty "
            "bands before question generation."
        ),
        generate_flags=("--affordance-conditioning",),
        config_fields={"affordance_conditioning_enabled": True},
    ),
    Variant(
        key="image_conditioned_repair",
        label="image_conditioned_repair",
        description=(
            "Affordance conditioning plus one bounded repair attempt for recoverable Thai wording "
            "and answer-contract failures."
        ),
        generate_flags=("--affordance-conditioning", "--bounded-repair"),
        config_fields={
            "affordance_conditioning_enabled": True,
            "bounded_repair_enabled": True,
            "max_repair_attempts": 1,
        },
    ),
)


@dataclass(frozen=True, kw_only=True)
class GenerateInterface:
    """The generation surface the harness probes before promising a variant can run."""

    flags: frozenset[str]
    config_fields: frozenset[str]


@dataclass(frozen=True, kw_only=True)
class VariantAvailability:
    key: str
    status: str
    missing_flags: tuple[str, ...]
    missing_config_fields: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "status": self.status,
            "missing_flags": list(self.missing_flags),
            "missing_config_fields": list(self.missing_config_fields),
        }


def probe_generate_interface() -> GenerateInterface:
    """Read the flags and config fields the generation script currently accepts."""
    try:
        from scripts.vlm_generate import build_parser
        from thai_spatial.vlm.pipeline import VlmPipelineConfig
    except ImportError as error:
        raise PilotError(
            f"cannot import the generation interface ({error}); run from the project root with "
            "scripts.vlm_generate importable"
        ) from error
    parser = build_parser()
    flags = frozenset(option for action in parser._actions for option in action.option_strings)
    config_fields = frozenset(item.name for item in dataclasses.fields(VlmPipelineConfig))
    return GenerateInterface(flags=flags, config_fields=config_fields)


def resolve_variant_availability(
    interface: GenerateInterface,
    variants: Sequence[Variant],
) -> tuple[VariantAvailability, ...]:
    """Mark each variant available only when every flag and config field it needs exists."""
    results: list[VariantAvailability] = []
    for variant in variants:
        missing_flags = tuple(flag for flag in variant.generate_flags if flag not in interface.flags)
        missing_fields = tuple(name for name in variant.config_fields if name not in interface.config_fields)
        status = "available" if not missing_flags and not missing_fields else "pending_integration"
        results.append(
            VariantAvailability(
                key=variant.key,
                status=status,
                missing_flags=missing_flags,
                missing_config_fields=missing_fields,
            )
        )
    return tuple(results)


def require_variants_available(availability: Sequence[VariantAvailability]) -> None:
    """Refuse `--execute` while a selected variant's integration is incomplete; name every gap."""
    pending = [item for item in availability if item.status != "available"]
    if not pending:
        return
    details: list[str] = []
    for item in pending:
        needs: list[str] = []
        if item.missing_flags:
            needs.append("scripts/vlm_generate.py flags " + ", ".join(item.missing_flags))
        if item.missing_config_fields:
            needs.append("VlmPipelineConfig fields " + ", ".join(item.missing_config_fields))
        details.append(f"variant {item.key!r} requires " + " and ".join(needs))
    raise PilotError(
        "cannot --execute: "
        + "; ".join(details)
        + ". Image-conditioned generation and bounded repair are still being integrated into "
        "scripts/vlm_generate.py and thai_spatial/vlm/pipeline.py; run without --execute to keep "
        "planning, or rerun after the integration lands."
    )


# --------------------------------------------------------------------------------------
# Cost/call estimate (dry run)
# --------------------------------------------------------------------------------------


def _config_vlm(config: ResolvedConfig) -> dict[str, Any]:
    section = config.get("vlm", {})
    if not isinstance(section, dict):
        raise PilotError(f"{config.source} must hold a 'vlm' mapping")
    return section


def estimate_variant(
    *,
    variant: Variant,
    images: int,
    candidates_per_tier: int,
    price_input_per_mtok: float,
    price_output_per_mtok: float,
    max_cost_usd: float | None,
) -> dict[str, Any]:
    """Estimate calls and dollars for one variant, mirroring `vlm_generate --dry-run` token counts.

    The repair variant adds one regeneration plus a re-solve and re-criticise for the assumed
    share of candidates that need repair; it is an upper-bound planning number, not a promise.
    """
    candidates_per_image = candidates_per_tier * _DIFFICULTY_BANDS
    candidates_total = images * candidates_per_image
    generation_calls = images
    solver_calls = candidates_total
    critic_calls = candidates_total
    repair_candidates = 0
    repair_calls = 0
    attempts = int(variant.config_fields.get("max_repair_attempts", 0))
    if variant.config_fields.get("bounded_repair_enabled"):
        repair_candidates = round(candidates_total * _REPAIR_CANDIDATE_RATE)
        repair_calls = repair_candidates * max(1, attempts) * _REPAIR_CALLS_PER_ATTEMPT
    total_calls = generation_calls + solver_calls + critic_calls + repair_calls
    input_tokens = total_calls * _ESTIMATED_INPUT_TOKENS
    output_tokens = total_calls * _ESTIMATED_OUTPUT_TOKENS
    estimated_cost = input_tokens / 1e6 * price_input_per_mtok + output_tokens / 1e6 * price_output_per_mtok
    return {
        "variant": variant.key,
        "images": images,
        "candidates_per_tier": candidates_per_tier,
        "candidates_per_image": candidates_per_image,
        "candidates_total": candidates_total,
        "calls": {
            "generation": generation_calls,
            "solver": solver_calls,
            "critic": critic_calls,
            "repair": repair_calls,
            "total": total_calls,
        },
        "repair_candidates": repair_candidates,
        "estimated_input_tokens": input_tokens,
        "estimated_output_tokens": output_tokens,
        "estimated_cost_usd": round(estimated_cost, 6),
        "max_cost_usd": max_cost_usd,
        "assumptions": {
            "estimated_input_tokens_per_call": _ESTIMATED_INPUT_TOKENS,
            "estimated_output_tokens_per_call": _ESTIMATED_OUTPUT_TOKENS,
            "price_input_per_mtok": price_input_per_mtok,
            "price_output_per_mtok": price_output_per_mtok,
            "repair_candidate_rate": _REPAIR_CANDIDATE_RATE if repair_calls else None,
            "repair_attempts": attempts if repair_calls else None,
        },
    }


# --------------------------------------------------------------------------------------
# Commands and run layout
# --------------------------------------------------------------------------------------


def build_generate_command(
    *,
    variant: Variant,
    pilot_file: Path,
    data_root: Path,
    config_path: Path,
    out_dir: Path,
    shard_index: int,
    shard_count: int,
    preview_dir: Path | None,
    concurrency: int,
    seed: int,
    max_cost_usd: float | None,
) -> list[str]:
    """One `scripts.vlm_generate` invocation for a variant shard."""
    command = [
        sys.executable,
        "-u",
        "-m",
        "scripts.vlm_generate",
        "--pilot-file",
        str(pilot_file),
        "--data-root",
        str(data_root),
        "--config",
        str(config_path),
        "--out-dir",
        str(out_dir),
        "--shard-index",
        str(shard_index),
        "--shard-count",
        str(shard_count),
        "--concurrency",
        str(concurrency),
        "--seed",
        str(seed),
    ]
    if preview_dir is not None:
        command.extend(["--preview-dir", str(preview_dir)])
    if max_cost_usd is not None:
        command.extend(["--max-cost-usd", f"{max_cost_usd:.6f}"])
    command.extend(variant.generate_flags)
    return command


def build_comparison_command(
    *,
    variant: Variant,
    pilot_dir: Path,
    old_qa: Path,
    new_qa: Path,
    outputs_dir: Path,
    candidates: Path,
    out_dir: Path,
) -> list[str]:
    """One `scripts.vlm_build_comparison` invocation pairing old deterministic QA with the run."""
    return [
        sys.executable,
        "-m",
        "scripts.vlm_build_comparison",
        "--pilot-dir",
        str(pilot_dir),
        "--old-qa",
        str(old_qa),
        "--new-qa",
        str(new_qa),
        "--outputs-dir",
        str(outputs_dir),
        "--candidates",
        str(candidates),
        "--config-label",
        variant.label,
        "--all-pilot-images",
        "--out-dir",
        str(out_dir),
    ]


def build_qc_kit_command(*, comparison: Path, out_dir: Path) -> list[str]:
    """One `scripts.build_qc_kit` invocation over the combined multi-variant comparison file."""
    return [
        sys.executable,
        "-m",
        "scripts.build_qc_kit",
        "--comparison",
        str(comparison),
        "--out",
        str(out_dir),
    ]


def build_regression_command(
    *,
    variant: Variant,
    reviewed_manifest: Path,
    data_root: Path,
    preview_dir: Path | None,
    config_path: Path,
    out_dir: Path,
    concurrency: int,
    seed: int,
    max_cost_usd: float | None,
) -> list[str]:
    """The separate run that keeps the human-reviewed regression images out of the 200-image pilot."""
    return build_generate_command(
        variant=variant,
        pilot_file=reviewed_manifest,
        data_root=data_root,
        config_path=config_path,
        out_dir=out_dir,
        shard_index=0,
        shard_count=1,
        preview_dir=preview_dir,
        concurrency=concurrency,
        seed=seed,
        max_cost_usd=max_cost_usd,
    )


@dataclass(frozen=True, kw_only=True)
class RunLayout:
    root: Path
    variant: Variant

    @property
    def run_dir(self) -> Path:
        return self.root / "runs" / self.variant.key

    @property
    def merged_dir(self) -> Path:
        return self.run_dir / "merged"

    @property
    def frozen_dir(self) -> Path:
        return self.root / "frozen" / self.variant.key

    @property
    def comparison_dir(self) -> Path:
        return self.root / "comparison" / self.variant.key

    @property
    def regression_dir(self) -> Path:
        return self.root / "regression" / self.variant.key

    def shard_dir(self, index: int) -> Path:
        return self.run_dir / f"shard-{index:02d}"

    def shard_log(self, index: int) -> Path:
        return self.run_dir / f"shard-{index:02d}.log"


def _run_command(command: Sequence[str], log_path: Path) -> None:
    """Run one harness command, streaming its output to a log; a non-zero exit fails loud."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            list(command),
            cwd=_PROJECT_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode != 0:
        raise PilotError(
            f"command failed with exit code {result.returncode}: {' '.join(str(part) for part in command)}\n"
            f"  log: {_display_path(log_path)}"
        )


# --------------------------------------------------------------------------------------
# Freezing and summarising one variant
# --------------------------------------------------------------------------------------


def freeze_candidate_pool(
    *,
    variant: Variant,
    merged_dir: Path,
    frozen_dir: Path,
    sample_fingerprint: str,
    config_sha256: str,
    run_note: str,
) -> dict[str, Any]:
    """Copy a variant's merged artifacts to an immutable pool for later solver comparisons."""
    if not (merged_dir / "vlm_candidates.jsonl").is_file():
        raise PilotError(
            f"cannot freeze {variant.key}: {_display_path(merged_dir / 'vlm_candidates.jsonl')} is missing"
        )
    frozen_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    for name in ("vlm_qa.jsonl", "vlm_candidates.jsonl", "vlm_stats.json"):
        source = merged_dir / name
        if not source.is_file():
            continue
        target = frozen_dir / name
        shutil.copyfile(source, target)
        entry: dict[str, Any] = {"path": _display_path(target), "sha256": _sha256_file(target)}
        if name.endswith(".jsonl"):
            entry["rows"] = _count_jsonl(target)
        files[name] = entry
    index = {
        "variant": variant.key,
        "label": variant.label,
        "flags": list(variant.generate_flags),
        "config_fields": dict(variant.config_fields),
        "run_note": run_note,
        "sample_fingerprint": sample_fingerprint,
        "config_sha256": config_sha256,
        "created_at": _utc_now(),
        "purpose": (
            "Frozen candidate pool for controlled solver comparisons: generated once in the pilot and "
            "never regenerated, so a solver difference is never a generation difference."
        ),
        "files": files,
    }
    _write_json(frozen_dir / "frozen_manifest.json", index)
    return index


def _rejection_stage(code: str) -> str:
    """Group one rejection code into its pipeline-stage placeholder bucket."""
    prefix = code.split(":", 1)[0]
    if prefix == "answer_contract":
        return "answer_contract"
    if prefix == "difficulty":
        return "difficulty"
    if prefix == "skill":
        return "spatial_skill"
    if code.startswith(("solver", "secondary_solver")):
        return "solver"
    if code.startswith("critic"):
        return "critic"
    if code in {"not_selected", "selection", "selection_diversity"}:
        return "selection"
    if code in {"missing_operation_steps", "existence_question", "recognition_only", "answer_leakage", "tautological"}:
        return "structure"
    return "other"


def build_rejection_funnel(
    *,
    question_rejection_codes: Mapping[str, int],
    candidate_rejection_codes: Mapping[str, int],
) -> dict[str, Any]:
    """Provisional rejection funnel: stages grouped from the codes the run recorded.

    The ordered attempted/survived funnel from `thai_spatial.vlm.funnel` replaces this once
    that module is integrated; until then the report labels the block a placeholder.
    """
    stages: dict[str, dict[str, int]] = {
        stage: {"candidate_rejections": 0, "question_rejections": 0} for stage in _FUNNEL_STAGES
    }
    for code, count in candidate_rejection_codes.items():
        stages[_rejection_stage(str(code))]["candidate_rejections"] += int(count)
    for code, count in question_rejection_codes.items():
        stages[_rejection_stage(str(code))]["question_rejections"] += int(count)
    return {
        "status": "placeholder_derived_from_rejection_codes",
        "note": (
            "Ordered attempted/survived counts arrive with thai_spatial.vlm.funnel from the funnel "
            "instrumentation task; these stage totals are grouped from this run's rejection codes."
        ),
        "stages": [
            {"stage": stage, **counts}
            for stage, counts in stages.items()
            if counts["candidate_rejections"] or counts["question_rejections"]
        ],
    }


def _qa_task_type(row: Mapping[str, Any]) -> str:
    value = row.get("task_type")
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("value"), str):
        return str(value["value"])
    return "unknown"


def _qa_difficulty_band(row: Mapping[str, Any]) -> str:
    value = row.get("difficulty")
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("band"), str):
        return str(value["band"])
    return "unknown"


def summarize_run_dir(
    *,
    variant: Variant,
    run: Mapping[str, Any],
    pilot_rows: Sequence[Mapping[str, Any]],
    configured_skills: Sequence[str],
    layout: RunLayout,
    old_qa_path: Path,
) -> dict[str, Any]:
    """Aggregate one variant's merged artifacts into the report metrics (placeholders included)."""
    merged_dir = Path(run["merged_dir"])
    qa_rows = _load_jsonl(merged_dir / "vlm_qa.jsonl")
    candidates = _load_jsonl(merged_dir / "vlm_candidates.jsonl")
    question_rejections = _load_jsonl(merged_dir / "vlm_question_rejections.jsonl")
    image_rejections = _load_jsonl(merged_dir / "vlm_image_rejections.jsonl")
    shard_stats: list[dict[str, Any]] = list(run.get("shard_stats", []))
    stats = run.get("merged_stats") if isinstance(run.get("merged_stats"), dict) else {}
    stratum_of = {str(row["image_id"]): str(row.get("stratum", "unknown")) for row in pilot_rows}
    processed_by_stratum = Counter(stratum_of.values())
    images = int(stats.get("images_processed") or sum(processed_by_stratum.values()))
    accepted_by_image = Counter(str(row.get("image_id")) for row in qa_rows)
    accepted_questions = len(qa_rows)
    accepted_images = len(accepted_by_image)
    selected_candidates = [candidate for candidate in candidates if candidate.get("status") == "selected"]
    selected_skills = Counter(str(candidate.get("requested_skill") or "untagged") for candidate in selected_candidates)
    primitives = Counter(
        str(primitive)
        for candidate in selected_candidates
        for primitive in candidate.get("reasoning_primitives") or []
    )
    task_types = Counter(_qa_task_type(row) for row in qa_rows)
    difficulty = Counter(_qa_difficulty_band(row) for row in qa_rows)
    question_codes = Counter(str(row.get("code") or "unknown") for row in question_rejections)
    candidate_codes = Counter(str(code) for candidate in candidates for code in candidate.get("rejection_codes") or [])
    image_codes = Counter(str(row.get("code") or "unknown") for row in image_rejections)
    cost_usd = round(sum(float(stat.get("cost_usd") or 0.0) for stat in shard_stats), 6)
    calls = sum(int(stat.get("calls") or 0) for stat in shard_stats)
    tokens_in = sum(int(stat.get("tokens_in") or 0) for stat in shard_stats)
    tokens_out = sum(int(stat.get("tokens_out") or 0) for stat in shard_stats)
    cache_hits = sum(int(stat.get("cache_hits") or 0) for stat in shard_stats)
    accepted_by_stratum = Counter(stratum_of.get(str(image_id), "unknown") for image_id in accepted_by_image)
    yield_by_stratum = {
        stratum: {
            "processed": processed,
            "accepted_images": accepted_by_stratum.get(stratum, 0),
            "image_acceptance_rate": round(accepted_by_stratum.get(stratum, 0) / processed, 4),
        }
        for stratum, processed in sorted(processed_by_stratum.items())
    }
    configured = sorted({str(skill) for skill in configured_skills})
    covered = sorted(selected_skills)
    skills_available = [skill for skill in covered if skill in configured]
    warnings: list[str] = []
    stats_accepted = stats.get("accepted_questions")
    if isinstance(stats_accepted, int) and stats_accepted != accepted_questions:
        warnings.append(
            f"merged stats report {stats_accepted} accepted questions but the artifact holds "
            f"{accepted_questions}; the artifact is authoritative"
        )
    metrics = {
        "images": images,
        "accepted_images": accepted_images,
        "image_acceptance_rate": round(accepted_images / images, 4) if images else None,
        "acceptance_yield": {
            "accepted_questions": accepted_questions,
            "valid_questions_per_image": round(accepted_questions / images, 3) if images else None,
            "accepted_questions_per_image": round(accepted_questions / images, 3) if images else None,
            "accepted_images": accepted_images,
            "image_acceptance_rate": round(accepted_images / images, 4) if images else None,
        },
        "candidates_generated": len(candidates),
        "candidates_selected": len(selected_candidates),
        "candidate_selection_rate": round(len(selected_candidates) / len(candidates), 4) if candidates else None,
        "selected_skills": dict(sorted(selected_skills.items())),
        "skill_coverage": {
            "configured_skills": configured,
            "covered_skills": covered,
            "distinct_skills_covered": len(selected_skills),
            "coverage_rate": round(len(skills_available) / len(configured), 4) if configured else None,
        },
        "selected_reasoning_primitives": dict(sorted(primitives.items())),
        "task_types": dict(sorted(task_types.items())),
        "difficulty": dict(sorted(difficulty.items())),
        "rejection_reasons": {
            "question_rejection_codes": dict(sorted(question_codes.items())),
            "candidate_rejection_codes": dict(sorted(candidate_codes.items())),
            "image_rejection_codes": dict(sorted(image_codes.items())),
            "image_rejections": len(image_rejections),
            "rejected_questions": len(question_rejections),
        },
        "rejection_funnel": build_rejection_funnel(
            question_rejection_codes=question_codes,
            candidate_rejection_codes=candidate_codes,
        ),
        "yield_by_stratum": yield_by_stratum,
        "cost_usd": cost_usd,
        "cost_per_accepted_qa": round(cost_usd / accepted_questions, 6) if accepted_questions else None,
        "calls": calls,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cache_hits": cache_hits,
        "valid_qa_per_image": round(accepted_questions / images, 3) if images else None,
        "warnings": warnings,
    }
    return {
        "key": variant.key,
        "label": variant.label,
        "flags": list(variant.generate_flags),
        "config_fields": dict(variant.config_fields),
        "status": "completed",
        "metrics": metrics,
        "artifacts": {
            "run_dir": _display_path(Path(run["run_dir"])),
            "merged_dir": _display_path(merged_dir),
            "frozen_pool": _display_path(layout.frozen_dir),
            "frozen_manifest": _display_path(layout.frozen_dir / "frozen_manifest.json"),
            "comparison": _display_path(layout.comparison_dir / "comparison.jsonl"),
            "comparison_meta": run.get("comparison_meta"),
            "old_qa": _display_path(old_qa_path),
        },
        "human_review": {
            "human_verified_accuracy": None,
            "thai_naturalness": None,
            "status": "pending manual QC review",
            "comparison_kit": _display_path(layout.comparison_dir),
        },
    }


# --------------------------------------------------------------------------------------
# Execution of one variant
# --------------------------------------------------------------------------------------


def execute_variant(
    *,
    variant: Variant,
    layout: RunLayout,
    pilot_file: Path,
    data_root: Path,
    config_path: Path,
    preview_dir: Path | None,
    shard_count: int,
    concurrency: int,
    seed: int,
    max_cost_usd: float | None,
    old_qa_path: Path,
    sample_fingerprint: str,
    config_sha256: str,
    run_note: str,
) -> dict[str, Any]:
    """Run one variant's shards, merge them, freeze the pool and build its comparison bundle."""
    commands: list[list[str]] = []
    shard_dirs: list[Path] = []
    per_shard_cap = None if max_cost_usd is None else max_cost_usd / shard_count
    for index in range(shard_count):
        shard_dir = layout.shard_dir(index)
        command = build_generate_command(
            variant=variant,
            pilot_file=pilot_file,
            data_root=data_root,
            config_path=config_path,
            out_dir=shard_dir,
            shard_index=index,
            shard_count=shard_count,
            preview_dir=preview_dir,
            concurrency=concurrency,
            seed=seed,
            max_cost_usd=per_shard_cap,
        )
        _run_command(command, layout.shard_log(index))
        commands.append(command)
        shard_dirs.append(shard_dir)
    merged_stats = merge_shards(shard_dirs, layout.merged_dir)
    shard_stats = [
        _read_json(shard / "vlm_stats.json") for shard in shard_dirs if (shard / "vlm_stats.json").is_file()
    ]
    frozen = freeze_candidate_pool(
        variant=variant,
        merged_dir=layout.merged_dir,
        frozen_dir=layout.frozen_dir,
        sample_fingerprint=sample_fingerprint,
        config_sha256=config_sha256,
        run_note=run_note,
    )
    comparison_command = build_comparison_command(
        variant=variant,
        pilot_dir=layout.root,
        old_qa=old_qa_path,
        new_qa=layout.merged_dir / "vlm_qa.jsonl",
        outputs_dir=layout.merged_dir,
        candidates=layout.merged_dir / "vlm_candidates.jsonl",
        out_dir=layout.comparison_dir,
    )
    _run_command(comparison_command, layout.run_dir / "comparison.log")
    comparison_meta_path = layout.comparison_dir / "comparison_meta.json"
    comparison_meta = _read_json(comparison_meta_path) if comparison_meta_path.is_file() else None
    return {
        "variant": variant.to_dict(),
        "run_dir": layout.run_dir,
        "merged_dir": layout.merged_dir,
        "frozen_index": frozen,
        "frozen_dir": layout.frozen_dir,
        "comparison_dir": layout.comparison_dir,
        "comparison_meta": comparison_meta,
        "commands": commands,
        "merged_stats": merged_stats,
        "shard_stats": shard_stats,
    }


# --------------------------------------------------------------------------------------
# Combined comparison kit
# --------------------------------------------------------------------------------------


def combine_comparison_kits(*, variant_runs: Sequence[Mapping[str, Any]], out_dir: Path) -> dict[str, Any]:
    """Merge per-variant comparison files into one multi-variant bundle for `build_qc_kit`."""
    rows: list[dict[str, Any]] = []
    covered: list[str] = []
    for run in variant_runs:
        comparison_dir = Path(run["comparison_dir"])
        comparison_path = comparison_dir / "comparison.jsonl"
        if not comparison_path.is_file():
            continue
        label = str(run["variant"]["key"])
        for row in _iter_jsonl(comparison_path):
            row["pair_id"] = f"{label}::{row['pair_id']}"
            rows.append(row)
        for name in ("thumb", "full"):
            source = comparison_dir / name
            if source.is_dir():
                shutil.copytree(source, out_dir / name, dirs_exist_ok=True)
        covered.append(label)
    out_dir.mkdir(parents=True, exist_ok=True)
    combined_path = out_dir / "comparison.jsonl"
    _write_jsonl(combined_path, rows)
    return {"comparison": combined_path, "pairs": len(rows), "variants": covered}


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------


def build_report(
    *,
    manifest: Mapping[str, Any],
    variant_results: Sequence[Mapping[str, Any]],
    comparison: Mapping[str, Any],
    qc_kit: Path,
    old_qa: Mapping[str, Any],
    execute_command: Sequence[str],
    config: ResolvedConfig,
    variants: Sequence[Variant],
    data_root: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Assemble the pilot report: yield, rejection funnel, skill coverage, cost, frozen pools, QC placeholders."""
    sample = dict(manifest.get("sample", {}))
    totals_calls = sum(int(result["metrics"]["calls"]) for result in variant_results)
    totals_cost = round(sum(float(result["metrics"]["cost_usd"]) for result in variant_results), 6)
    totals_accepted = sum(
        int(result["metrics"]["acceptance_yield"]["accepted_questions"]) for result in variant_results
    )
    report = {
        "schema_version": _SCHEMA_VERSION,
        "status": "executed",
        "created_at": _utc_now(),
        "execute_command": list(execute_command),
        "config": {
            "source": _display_path(Path(config.source)),
            "sha256": config.sha256,
            "variants": [variant.to_dict() for variant in variants],
        },
        "sample": {
            "selected": sample.get("selected"),
            "target": sample.get("target"),
            "seed": sample.get("seed"),
            "sample_fingerprint": sample.get("sample_fingerprint"),
            "source": sample.get("source"),
            "scene_graphs": {
                "mode": sample.get("scene_graphs", {}).get("mode"),
                "coverage": sample.get("scene_graphs", {}).get("coverage"),
            },
            "counts_by_domain": sample.get("counts_by_domain"),
            "counts_by_tier": sample.get("counts_by_tier"),
            "strata": sample.get("strata"),
            "pilot_images": sample.get("paths", {}).get("pilot_images"),
        },
        "regression": {
            **dict(manifest.get("regression", {})),
            "evaluation_commands": [
                {
                    "variant": variant.key,
                    "flags": list(variant.generate_flags),
                    "command": list(
                        build_regression_command(
                            variant=variant,
                            reviewed_manifest=data_root / _REVIEWED_MANIFEST,
                            data_root=data_root,
                            preview_dir=data_root / "vlm_pilot" / "images",
                            config_path=Path(config.source),
                            out_dir=out_dir / "regression" / variant.key,
                            concurrency=3,
                            seed=int(sample.get("seed") or _DEFAULT_SEED),
                            max_cost_usd=2.0,
                        )
                    ),
                }
                for variant in variants
            ],
            "note": (
                "Separate manifest, never mixed into the pilot. Run these commands to regenerate the "
                "reviewed regression images for each variant once the pipeline integration lands."
            ),
        },
        "variants": [dict(result) for result in variant_results],
        "comparison": {
            "pairs": comparison.get("pairs"),
            "variants_covered": comparison.get("variants"),
            "combined": _display_path(Path(comparison["comparison"])),
            "qc_kit": _display_path(qc_kit),
            "old_qa": old_qa,
        },
        "frozen_candidate_pools": {
            "index": _display_path(out_dir / "frozen" / "index.json"),
            "pools": {
                result["key"]: {
                    "manifest": result["artifacts"]["frozen_manifest"],
                    "candidates": result["artifacts"]["frozen_pool"] + "/vlm_candidates.jsonl",
                    "flags": result["flags"],
                }
                for result in variant_results
            },
            "purpose": "Solver comparisons load these pools; never regenerate questions for a solver run.",
        },
        "totals": {
            "images": sample.get("selected"),
            "variants": len(variant_results),
            "calls": totals_calls,
            "cost_usd": totals_cost,
            "accepted_questions": totals_accepted,
            "cost_per_accepted_qa": round(totals_cost / totals_accepted, 6) if totals_accepted else None,
        },
        "pending_human_qc": {
            "human_verified_accuracy": None,
            "thai_naturalness": None,
            "status": "pending manual QC review of the comparison/QC kit",
            "qc_kit": _display_path(qc_kit),
            "note": (
                "Machine acceptance is not human correctness: these two fields are filled from the QC "
                "review export after the kit is rated; the dataset stays unverified until then."
            ),
        },
        "warnings": list(manifest.get("warnings", [])),
    }
    return report


def render_report(report: Mapping[str, Any]) -> str:
    """Render the report as Markdown: variant table, funnel, skill coverage, placeholders and paths."""
    sample = report.get("sample", {})
    regression = report.get("regression", {})
    lines = [
        "# VLM large pilot: 200-image stratified sample, three variants",
        "",
        (
            f"Sample: {sample.get('selected')} images (target {sample.get('target')}, "
            f"seed {sample.get('seed')}, fingerprint `{sample.get('sample_fingerprint')}`), "
            f"strata by {sample.get('scene_graphs', {}).get('mode')}; "
            f"domains {sample.get('counts_by_domain')}; tiers {sample.get('counts_by_tier')}."
        ),
        (
            f"Reviewed regression set kept separate: {regression.get('count')} images "
            f"(`{regression.get('path')}`), never mixed into the pilot."
        ),
        "",
        "| variant | flags | images | accepted Q | Q/image | candidates | selected | cost | "
        "cost/accepted Q | skills |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for result in report.get("variants", []):
        metrics = result["metrics"]
        yield_info = metrics["acceptance_yield"]
        flags = " ".join(result.get("flags") or []) or "(none)"
        lines.append(
            f"| {result['label']} | {flags} | {metrics['images']} | {yield_info['accepted_questions']} | "
            f"{yield_info['accepted_questions_per_image']} | {metrics['candidates_generated']} | "
            f"{metrics['candidates_selected']} | ${metrics['cost_usd']} | "
            f"${metrics['cost_per_accepted_qa']} | "
            f"{metrics['skill_coverage']['distinct_skills_covered']} |"
        )
    lines.extend(["", "## Rejection funnel (placeholder)", ""])
    lines.append(
        "Stages are grouped from this run's rejection codes; ordered attempted/survived counts land "
        "with the funnel instrumentation module."
    )
    for result in report.get("variants", []):
        funnel = result["metrics"]["rejection_funnel"]
        stages = ", ".join(
            f"{stage['stage']}: {stage['candidate_rejections'] + stage['question_rejections']}"
            for stage in funnel["stages"]
        )
        lines.append(f"- **{result['label']}**: {stages or 'no rejections recorded'}")
    lines.extend(["", "## Skill coverage", ""])
    for result in report.get("variants", []):
        coverage = result["metrics"]["skill_coverage"]
        lines.append(
            f"- **{result['label']}**: {coverage['distinct_skills_covered']} skills covered"
            + (f" / {len(coverage['configured_skills'])} configured" if coverage["configured_skills"] else "")
            + f"; selected: {result['metrics']['selected_skills']}"
        )
    lines.extend(["", "## Cost", ""])
    totals = report.get("totals", {})
    lines.append(
        f"{totals.get('variants')} variants, {totals.get('calls')} calls, ${totals.get('cost_usd')} total, "
        f"${totals.get('cost_per_accepted_qa')} per accepted QA."
    )
    lines.extend(["", "## Pending human QC", ""])
    pending = report.get("pending_human_qc", {})
    lines.append(
        f"Human-verified accuracy: `{pending.get('human_verified_accuracy')}`, Thai naturalness: "
        f"`{pending.get('thai_naturalness')}` - {pending.get('status')}. Kit: `{pending.get('qc_kit')}`."
    )
    lines.extend(["", "## Artifacts", ""])
    comparison = report.get("comparison", {})
    lines.append(f"- Comparison bundles: `{comparison.get('combined')}`")
    lines.append(f"- QC kit: `{comparison.get('qc_kit')}`")
    frozen = report.get("frozen_candidate_pools", {})
    lines.append(f"- Frozen candidate pools index: `{frozen.get('index')}`")
    for key, pool in frozen.get("pools", {}).items():
        lines.append(f"  - {key}: `{pool.get('candidates')}` (flags: {' '.join(pool.get('flags') or []) or 'none'})")
    for warning in report.get("warnings", []):
        lines.append(f"- warning: {warning}")
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------------------
# Plan (dry run)
# --------------------------------------------------------------------------------------


def build_plan(
    *,
    manifest: Mapping[str, Any],
    variants: Sequence[Variant],
    availability: Sequence[VariantAvailability],
    estimates: Sequence[Mapping[str, Any]],
    data_root: Path,
    out_dir: Path,
    reviewed_manifest: Path,
    config: ResolvedConfig,
    shards: int,
    concurrency: int,
    seed: int,
    max_cost_usd: float | None,
    preview_dir: Path | None,
    execute_command: Sequence[str],
) -> dict[str, Any]:
    """Describe what `--execute` would run: per-variant availability, commands and cost estimates."""
    availability_by_key = {item.key: item for item in availability}
    estimate_by_key = {str(item["variant"]): item for item in estimates}
    variants_plan: list[dict[str, Any]] = []
    for variant in variants:
        status = availability_by_key[variant.key]
        layout = RunLayout(root=out_dir, variant=variant)
        commands = [
            build_generate_command(
                variant=variant,
                pilot_file=out_dir / _PILOT_FILE,
                data_root=data_root,
                config_path=Path(config.source),
                out_dir=layout.shard_dir(index),
                shard_index=index,
                shard_count=shards,
                preview_dir=preview_dir,
                concurrency=concurrency,
                seed=seed,
                max_cost_usd=None if max_cost_usd is None else max_cost_usd / shards,
            )
            for index in range(shards)
        ]
        variants_plan.append(
            {
                **variant.to_dict(),
                "availability": status.to_dict(),
                "estimate": estimate_by_key.get(variant.key),
                "commands": commands,
                "comparison_command": build_comparison_command(
                    variant=variant,
                    pilot_dir=out_dir,
                    old_qa=out_dir / "old_qa.jsonl",
                    new_qa=layout.merged_dir / "vlm_qa.jsonl",
                    outputs_dir=layout.merged_dir,
                    candidates=layout.merged_dir / "vlm_candidates.jsonl",
                    out_dir=layout.comparison_dir,
                ),
                "regression_command": build_regression_command(
                    variant=variant,
                    reviewed_manifest=reviewed_manifest,
                    data_root=data_root,
                    preview_dir=preview_dir,
                    config_path=Path(config.source),
                    out_dir=layout.regression_dir,
                    concurrency=min(3, concurrency),
                    seed=seed,
                    max_cost_usd=2.0,
                ),
                "frozen_pool": _display_path(layout.frozen_dir),
                "merged_dir": _display_path(layout.merged_dir),
            }
        )
    pending = [item.to_dict() for item in availability if item.status != "available"]
    return {
        "schema_version": _SCHEMA_VERSION,
        "mode": "dry_run",
        "created_at": _utc_now(),
        "execute_command": list(execute_command),
        "sample": {
            "selected": manifest.get("sample", {}).get("selected"),
            "target": manifest.get("sample", {}).get("target"),
            "seed": manifest.get("sample", {}).get("seed"),
            "sample_fingerprint": manifest.get("sample", {}).get("sample_fingerprint"),
            "counts_by_domain": manifest.get("sample", {}).get("counts_by_domain"),
            "counts_by_tier": manifest.get("sample", {}).get("counts_by_tier"),
            "scene_graph_mode": manifest.get("sample", {}).get("scene_graphs", {}).get("mode"),
            "pilot_images": _display_path(out_dir / _PILOT_FILE),
        },
        "regression": {
            "count": manifest.get("regression", {}).get("count"),
            "path": manifest.get("regression", {}).get("path"),
            "source": manifest.get("regression", {}).get("source"),
            "excluded_from_pilot": True,
        },
        "variants": variants_plan,
        "pending_integration": pending,
        "totals": {
            "images": manifest.get("sample", {}).get("selected"),
            "variants": len(variants),
            "expected_calls": sum(int(item["calls"]["total"]) for item in estimates),
            "estimated_cost_usd": round(sum(float(item["estimated_cost_usd"]) for item in estimates), 6),
        },
        "paths": {
            "manifest": _display_path(out_dir / "manifest.json"),
            "plan": _display_path(out_dir / "plan.json"),
            "runs": _display_path(out_dir / "runs"),
            "frozen": _display_path(out_dir / "frozen"),
            "comparison": _display_path(out_dir / "comparison"),
            "qc_kit": _display_path(out_dir / "qc_kit"),
            "report_json": _display_path(out_dir / "report.json"),
            "report_markdown": _display_path(out_dir / "report.md"),
        },
        "notes": [
            "Dry run: no generation API call is made; --execute runs the commands above.",
            (
                "The image-conditioned and repair variants are marked pending_integration until "
                "scripts/vlm_generate.py accepts their flags; --execute refuses them by name."
            ),
        ],
    }


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------


def _selected_variants(keys: Sequence[str] | str | None) -> tuple[Variant, ...]:
    by_key = {variant.key: variant for variant in VARIANTS}
    if isinstance(keys, str):
        keys = [key.strip() for key in keys.split(",") if key.strip()]
    if not keys:
        return VARIANTS
    unknown = [key for key in keys if key not in by_key]
    if unknown:
        raise PilotError(f"unknown variant(s) {unknown}; choose from {sorted(by_key)}")
    return tuple(by_key[key] for key in keys)


def _execute_command(args: argparse.Namespace, *, variant_keys: Sequence[str], concurrency: int) -> list[str]:
    command = [
        sys.executable,
        "-u",
        "-m",
        "scripts.vlm_large_pilot",
        "--data-root",
        str(args.data_root),
        "--out-dir",
        str(args.out_dir),
        "--execute",
        "--shards",
        str(args.shards),
        "--concurrency",
        str(concurrency),
        "--seed",
        str(args.seed),
    ]
    if args.max_cost_usd is not None:
        command.extend(["--max-cost-usd", f"{args.max_cost_usd:.6f}"])
    command.extend(["--variants", ",".join(variant_keys)])
    return command


def _configured_skills(config: ResolvedConfig) -> list[str]:
    section = _config_vlm(config)
    weights = section.get("skill_weights")
    if isinstance(weights, dict):
        return sorted(str(key) for key in weights)
    return []


def _concurrency(args: argparse.Namespace, config: ResolvedConfig) -> int:
    if args.concurrency is not None:
        return int(args.concurrency)
    return int(_config_vlm(config).get("concurrency", 4))


def _max_cost_usd(args: argparse.Namespace, config: ResolvedConfig) -> float | None:
    if args.max_cost_usd is not None:
        return float(args.max_cost_usd)
    configured = _config_vlm(config).get("max_cost_usd")
    return float(configured) if configured is not None else None


def run_pilot(args: argparse.Namespace) -> dict[str, Any]:
    """Build/reuse the frozen sample, plan (and optionally execute) every selected variant."""
    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    config_path = Path(args.config).resolve()
    reviewed_path = Path(args.reviewed_images).resolve() if args.reviewed_images else data_root / _REVIEWED_MANIFEST
    out_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path)
    variants = _selected_variants(args.variants)
    concurrency = _concurrency(args, config)
    max_cost_usd = _max_cost_usd(args, config)
    reviewed_rows, reviewed_meta = load_reviewed_manifest(reviewed_path)
    manifest, pilot_rows = load_or_build_sample(
        data_root=data_root,
        out_dir=out_dir,
        reviewed_rows=reviewed_rows,
        reviewed_meta=reviewed_meta,
        sample_size=args.sample_size,
        seed=args.seed,
        copy_images=not args.no_copy_images,
        resample=args.resample,
    )
    _write_json(
        out_dir / "variants.json",
        {
            "base_config": _display_path(config_path),
            "config_sha256": config.sha256,
            "variants": [variant.to_dict() for variant in VARIANTS],
        },
    )
    preview_dir = out_dir / "images" if not args.no_copy_images else None
    interface = probe_generate_interface()
    availability = resolve_variant_availability(interface, variants)
    vlm_section = _config_vlm(config)
    estimates = [
        estimate_variant(
            variant=variant,
            images=int(manifest["sample"]["selected"]),
            candidates_per_tier=int(vlm_section.get("candidates_per_tier", 2)),
            price_input_per_mtok=float(vlm_section.get("price_input_per_mtok", 0.0)),
            price_output_per_mtok=float(vlm_section.get("price_output_per_mtok", 0.0)),
            max_cost_usd=max_cost_usd,
        )
        for variant in variants
    ]
    execute_command = _execute_command(
        args, variant_keys=[variant.key for variant in variants], concurrency=concurrency
    )
    plan = build_plan(
        manifest=manifest,
        variants=variants,
        availability=availability,
        estimates=estimates,
        data_root=data_root,
        out_dir=out_dir,
        reviewed_manifest=reviewed_path,
        config=config,
        shards=args.shards,
        concurrency=concurrency,
        seed=args.seed,
        max_cost_usd=max_cost_usd,
        preview_dir=preview_dir,
        execute_command=execute_command,
    )
    _write_json(out_dir / "plan.json", plan)
    if not args.execute:
        return {"mode": "dry_run", "plan": plan, "sample": manifest["sample"]}
    require_variants_available(availability)
    old_qa_path = Path(args.old_qa).resolve() if args.old_qa else out_dir / "old_qa.jsonl"
    old_qa = (
        build_old_qa(data_root=data_root, image_ids=[row["image_id"] for row in pilot_rows], out_path=old_qa_path)
        if not args.old_qa
        else {"path": _display_path(old_qa_path), "rows": _count_jsonl(old_qa_path), "sources": []}
    )
    sample = manifest["sample"]
    variant_results: list[dict[str, Any]] = []
    variant_runs: list[dict[str, Any]] = []
    for variant in variants:
        layout = RunLayout(root=out_dir, variant=variant)
        run = execute_variant(
            variant=variant,
            layout=layout,
            pilot_file=out_dir / _PILOT_FILE,
            data_root=data_root,
            config_path=config_path,
            preview_dir=preview_dir,
            shard_count=args.shards,
            concurrency=concurrency,
            seed=args.seed,
            max_cost_usd=max_cost_usd,
            old_qa_path=old_qa_path,
            sample_fingerprint=str(sample["sample_fingerprint"]),
            config_sha256=config.sha256,
            run_note=f"{variant.key} on {_display_path(out_dir / _PILOT_FILE)}",
        )
        variant_runs.append(run)
        variant_results.append(
            summarize_run_dir(
                variant=variant,
                run=run,
                pilot_rows=pilot_rows,
                configured_skills=_configured_skills(config),
                layout=layout,
                old_qa_path=old_qa_path,
            )
        )
    originals = [Path(run["merged_dir"]) for run in variant_runs]
    _write_json(
        out_dir / "frozen" / "index.json",
        {
            "created_at": _utc_now(),
            "sample_fingerprint": sample["sample_fingerprint"],
            "pools": {
                run["variant"]["key"]: {
                    "flags": run["variant"]["generate_flags"],
                    "merged_dir": _display_path(Path(run["merged_dir"])),
                    "manifest": _display_path(Path(run["frozen_dir"]) / "frozen_manifest.json"),
                }
                for run in variant_runs
            },
            "merged_dirs": [_display_path(path) for path in originals],
        },
    )
    comparison = combine_comparison_kits(variant_runs=variant_runs, out_dir=out_dir / "comparison")
    qc_kit = out_dir / "qc_kit"
    if comparison["pairs"]:
        _run_command(
            build_qc_kit_command(comparison=comparison["comparison"], out_dir=qc_kit),
            out_dir / "qc_kit.log",
        )
    report = build_report(
        manifest=manifest,
        variant_results=variant_results,
        comparison=comparison,
        qc_kit=qc_kit,
        old_qa=old_qa,
        execute_command=execute_command,
        config=config,
        variants=variants,
        data_root=data_root,
        out_dir=out_dir,
    )
    _write_json(out_dir / "report.json", report)
    (out_dir / "report.md").write_text(render_report(report), encoding="utf-8")
    return {"mode": "executed", "report": report}


def _plan_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    plan = result["plan"]
    return {
        "mode": result["mode"],
        "sample": {
            "selected": plan["sample"]["selected"],
            "target": plan["sample"]["target"],
            "sample_fingerprint": plan["sample"]["sample_fingerprint"],
            "counts_by_domain": plan["sample"]["counts_by_domain"],
            "counts_by_tier": plan["sample"]["counts_by_tier"],
            "scene_graph_mode": plan["sample"]["scene_graph_mode"],
            "pilot_images": plan["sample"]["pilot_images"],
        },
        "regression": plan["regression"],
        "variants": [
            {
                "key": variant["key"],
                "flags": variant["generate_flags"],
                "availability": variant["availability"]["status"],
                "estimate": variant.get("estimate", {}).get("calls"),
                "estimated_cost_usd": variant.get("estimate", {}).get("estimated_cost_usd"),
            }
            for variant in plan["variants"]
        ],
        "totals": plan["totals"],
        "paths": plan["paths"],
        "next_command": plan["execute_command"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="collection root holding images.jsonl (default: <project>/data)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="pilot root (default: <data-root>/vlm_large_pilot)",
    )
    parser.add_argument("--config", type=Path, default=_PROJECT_ROOT / "configs" / "data" / "vlm_generation.yaml")
    parser.add_argument(
        "--reviewed-images",
        type=Path,
        default=None,
        help="reviewed regression manifest (default: <data-root>/vlm_pilot/reviewed_images.jsonl)",
    )
    parser.add_argument("--sample-size", type=int, default=_DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=_DEFAULT_SEED)
    parser.add_argument("--no-copy-images", action="store_true", help="skip thumb/full preview copies")
    parser.add_argument("--resample", action="store_true", help="rebuild an existing frozen sample")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="run generation and build the report (default: dry run)",
    )
    parser.add_argument(
        "--shards",
        type=int,
        default=_DEFAULT_SHARDS,
        help="parallel generation subprocesses per variant",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="in-process provider concurrency (default: config)",
    )
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help="cost cap per variant (default: config)",
    )
    parser.add_argument(
        "--old-qa",
        type=Path,
        default=None,
        help="deterministic QA reference file (default: build from the data root)",
    )
    parser.add_argument("--variants", default=None, help="comma-separated variant keys (default: all)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.data_root = (args.data_root or _PROJECT_ROOT / "data").resolve()
    args.out_dir = (args.out_dir or args.data_root / "vlm_large_pilot").resolve()
    if args.variants:
        args.variants = [key.strip() for key in args.variants.split(",") if key.strip()]
    if args.shards < 1:
        print("error: --shards must be at least 1", file=sys.stderr)
        return 2
    try:
        result = run_pilot(args)
    except PilotError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if result["mode"] == "dry_run":
        print(json.dumps(_plan_summary(result), ensure_ascii=False, indent=1))
        return 0
    report = result["report"]
    print(
        json.dumps(
            {
                "mode": "executed",
                "sample": report["sample"],
                "totals": report["totals"],
                "variants": [
                    {
                        "key": variant["key"],
                        "flags": variant["flags"],
                        "accepted_questions": variant["metrics"]["acceptance_yield"]["accepted_questions"],
                        "cost_usd": variant["metrics"]["cost_usd"],
                    }
                    for variant in report["variants"]
                ],
                "report_json": _display_path(Path(args.out_dir) / "report.json"),
                "report_markdown": _display_path(Path(args.out_dir) / "report.md"),
            },
            ensure_ascii=False,
            indent=1,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
