"""Build confidence-aware scene graphs (and affordance scores) for collected images.

Reads accepted `ImageRecord`s, resolves each stored image file, asks the configured
vision backend for an annotation (exact sidecar boxes for the rendered/Open Images
path, or a detector/segmenter/depth composite for real photos), builds the scene
graph through the frozen spatial builder, scores its spatial-reasoning affordance,
and appends one `SceneGraph` per image. Resumable: a rerun skips image ids already
present in the output.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from thai_spatial.config import ConfigError, ResolvedConfig, load_config
from thai_spatial.data.annotation.vision_models import build_backend
from thai_spatial.paths import data_root as default_data_root
from thai_spatial.schemas import ImageRecord, SceneGraph, read_jsonl
from thai_spatial.spatial.affordance import AffordanceConfig, score_affordance
from thai_spatial.spatial.scene_graph import SceneGraphConfig, build_scene_graph

DEFAULT_MAX_ERRORS = 20


def resolve_image_path(image: ImageRecord, data_root: Path) -> Path:
    """Resolve a record's stored image file under the data root."""
    path = Path(image.content.storage_path)
    return path if path.is_absolute() else data_root / path


def load_completed(output_path: Path) -> set[str]:
    """Image ids already present in the scene-graph output (resume set)."""
    if not output_path.exists():
        return set()
    return {graph.image_id for graph in read_jsonl(output_path, SceneGraph)}


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()


def annotate_images(
    images: Iterable[ImageRecord],
    config: ResolvedConfig,
    *,
    backend_name: str | None = None,
    root: Path | None = None,
    output_path: Path,
    affordance_path: Path | None = None,
    limit: int | None = None,
    completed: set[str] | None = None,
    max_errors: int = DEFAULT_MAX_ERRORS,
) -> dict[str, Any]:
    """Annotate images and append scene graphs; return the run statistics.

    Per-image failures are collected and reported; the run aborts once
    `max_errors` accumulate, so a systematically broken backend fails loud instead
    of producing a silently empty scene set.
    """
    data_root = root or default_data_root()
    settings = dict(config.data)
    section = settings.get("backend")
    if not isinstance(section, dict):
        raise ConfigError("annotation config has no backend section")
    chosen = backend_name or str(section.get("kind") or "")
    if not chosen:
        raise ConfigError("annotation config sets neither backend.kind nor --backend")
    settings["backend"] = {**section, "kind": chosen}
    backend = build_backend(chosen, settings)
    graph_config = SceneGraphConfig.from_mapping(settings.get("scene_graph", {}))
    affordance_config = AffordanceConfig.from_mapping(settings.get("affordance", {}))
    seen = completed if completed is not None else load_completed(output_path)
    stats: dict[str, Any] = {
        "backend": chosen,
        "images_seen": 0,
        "images_annotated": 0,
        "images_skipped": 0,
        "errors": [],
        "flags": Counter(),
        "affordance_admitted": 0,
        "objects": 0,
        "relations": 0,
        "config_hash": config.sha256,
    }
    graphs: list[SceneGraph] = []
    for image in sorted(images, key=lambda record: record.image_id):
        if limit is not None and stats["images_annotated"] >= limit:
            break
        stats["images_seen"] += 1
        if image.image_id in seen:
            stats["images_skipped"] += 1
            continue
        image_path = resolve_image_path(image, data_root)
        try:
            annotation = backend.analyze(str(image_path), image, settings)
            graph = build_scene_graph(annotation, image, graph_config)
            affordance = score_affordance(graph, affordance_config)
        except Exception as error:  # a per-image failure must not abort the batch silently
            stats["errors"].append({"image_id": image.image_id, "error": f"{type(error).__name__}: {error}"})
            if len(stats["errors"]) >= max_errors:
                break
            continue
        graphs.append(graph)
        _append_jsonl(output_path, graph.to_dict())
        if affordance_path is not None:
            _append_jsonl(
                affordance_path,
                {
                    "image_id": graph.image_id,
                    "admit": affordance.admit,
                    "total": affordance.total,
                    "object_diversity": affordance.object_diversity,
                    "depth_diversity": affordance.depth_diversity,
                    "relation_diversity": affordance.relation_diversity,
                    "multi_hop_diversity": affordance.multi_hop_diversity,
                    "reference_uniqueness": affordance.reference_uniqueness,
                    "visual_clarity": affordance.visual_clarity,
                    "reasons": affordance.reasons,
                },
            )
        stats["images_annotated"] += 1
        stats["objects"] += len(graph.objects)
        stats["relations"] += len(graph.relations)
        stats["affordance_admitted"] += int(affordance.admit)
        stats["flags"].update(graph.flags)
        seen.add(image.image_id)
    stats["flags"] = dict(sorted(stats["flags"].items()))
    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, required=True, help="image.jsonl of accepted ImageRecords")
    parser.add_argument("--config", type=Path, default=Path("configs/data/annotation.yaml"))
    parser.add_argument("--output", type=Path, required=True, help="scene-graph JSONL to append")
    parser.add_argument("--affordance-output", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--backend", default=None, choices=["sidecar", "synthetic", "composite"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-errors", type=int, default=DEFAULT_MAX_ERRORS)
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="config override, for example --set sidecar.path=annotations/{source}/{image_id}.json",
    )
    parser.add_argument("--stats", type=Path, default=None, help="write run statistics JSON here")
    parser.add_argument("--no-resume", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config, args.set)
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.data_root is not None:
        # The sidecar backend resolves a relative annotation template against the
        # toolkit's data root, so a CLI data root must become the process data root.
        os.environ["THAI_SPATIAL_DATA_ROOT"] = str(args.data_root.resolve())
    image_path = args.data_root or default_data_root()
    aff_path = args.affordance_output or args.output.with_name(args.output.stem + ".affordance.jsonl")
    completed = set() if args.no_resume else load_completed(args.output)
    stats = annotate_images(
        read_jsonl(args.images, ImageRecord),
        config,
        backend_name=args.backend,
        root=image_path,
        output_path=args.output,
        affordance_path=aff_path,
        limit=args.limit,
        completed=completed,
        max_errors=args.max_errors,
    )
    if args.stats is not None:
        args.stats.parent.mkdir(parents=True, exist_ok=True)
        args.stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        config.write_snapshot(args.stats.parent, stem="annotation")
    print(
        f"annotated={stats['images_annotated']} skipped={stats['images_skipped']} "
        f"errors={len(stats['errors'])} objects={stats['objects']} relations={stats['relations']} "
        f"affordance_admitted={stats['affordance_admitted']} backend={stats['backend']}"
    )
    for error in stats["errors"][:5]:
        print(f"  {error['image_id']}: {error['error']}", file=sys.stderr)
    produced = 0
    if args.output.exists():
        with args.output.open("r", encoding="utf-8") as handle:
            produced = sum(1 for line in handle if line.strip())
    if stats["errors"] and produced == 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
