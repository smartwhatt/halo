"""Generate program-first Thai spatial QA records from annotated scene graphs.

Reads scene-graph JSONL (and optionally the matching image records for a domain),
runs the deterministic generator, and writes the verified QA records, a stats JSON
and the resolved config snapshot beside the output.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from thai_spatial.config import load_config
from thai_spatial.data.generation.generate import (
    GenerationSettings,
    build_stats,
    generate_scene,
)
from thai_spatial.schemas import (
    Domain,
    ImageRecord,
    SceneGraph,
    SchemaError,
    read_jsonl,
    write_jsonl,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="generate_qa",
        description="Generate verified programme-first Thai spatial QA records from scene graphs.",
    )
    parser.add_argument("--images", default=None, help="optional image-record JSONL joined by image_id")
    parser.add_argument("--scenes", required=True, help="scene-graph JSONL produced by the annotation stage")
    parser.add_argument("--output", required=True, help="QA JSONL to write")
    parser.add_argument("--config", required=True, help="generation YAML config")
    parser.add_argument("--limit", type=int, default=None, help="process at most this many scene graphs")
    parser.add_argument("--seed", type=int, default=None, help="override the config's generation seed")
    parser.add_argument(
        "--domain",
        choices=[domain.value for domain in Domain],
        default=None,
        help="domain for records when no image records are supplied",
    )
    parser.add_argument("--split", choices=["train", "val", "test"], default=None, help="split to declare")
    parser.add_argument(
        "--created-at",
        type=_timestamp_value,
        default=None,
        help="fixed ISO-8601 UTC timestamp for reproducible output (default: now)",
    )
    return parser


def _timestamp_value(text: str) -> str:
    """Validate an ISO-8601 UTC timestamp ending in Z."""
    try:
        datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{text!r} is not a YYYY-MM-DDTHH:MM:SSZ timestamp") from exc
    return text


def main(argv: list[str] | None = None) -> int:
    """Run one generation pass; a malformed input file propagates its schema error."""
    args = build_parser().parse_args(argv)
    resolved = load_config(args.config)
    settings = GenerationSettings.from_resolved(resolved)
    seed = settings.seed if args.seed is None else args.seed
    split = settings.split if args.split is None else args.split
    domain_override = None if args.domain is None else Domain(args.domain)
    created_at = args.created_at or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    scenes = list(read_jsonl(args.scenes, SceneGraph))
    if args.limit is not None:
        scenes = scenes[: args.limit]
    images: dict[str, ImageRecord] | None = None
    if args.images is not None:
        images = {record.image_id: record for record in read_jsonl(args.images, ImageRecord)}
    results = []
    for scene in scenes:
        domain = domain_override
        if images is not None:
            image = images.get(scene.image_id)
            if image is None:
                raise SchemaError(f"scene {scene.image_id} has no matching image record")
            domain = image.domain
        results.append(
            generate_scene(
                scene,
                settings=settings,
                created_at=created_at,
                domain=domain,
                split=split,
                seed=seed,
            )
        )
    records = [record for result in results for record in result.records]
    output = Path(args.output)
    written = write_jsonl(output, records)
    stats = build_stats(
        results,
        settings=settings,
        scenes_total=len(scenes),
        seed=seed,
        split=split,
    )
    stats["records_written"] = written
    stats["scenes_without_records"] = sum(1 for result in results if not result.records)
    stats_path = output.with_name(output.stem + ".stats.json")
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    resolved.write_snapshot(output.parent)
    print(f"wrote {written} verified QA records from {len(results)} scene graphs to {output}")
    print(f"stats: {stats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
