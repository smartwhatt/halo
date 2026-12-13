"""Prepare or run the end-to-end VLM-first QA dataset build.

The command is dry-run by default: it validates inputs, counts the image pool and
estimates candidate/call/cost volume from the generation config. `--execute` runs
sharded generation, merges the artifacts and exports the Halo SFT/offline-GRPO dataset
with `scripts.export_halo.py`. Nothing is published or trained.

    python -m scripts.vlm_build_e2e_dataset --images data/images.jsonl \
        --data-root data --config configs/data/vlm_generation.yaml \
        --out-dir data/vlm_e2e --dataset-version thai_spatial-vlm-v1
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from thai_spatial.config import load_config


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_pilot_rows(images: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Wrap ImageRecord rows in the pilot row shape vlm_generate consumes."""
    return [{"image_id": row["image_id"], "image": row} for row in images]


def estimate_plan(
    images: list[dict[str, Any]],
    *,
    candidates_per_tier: int,
    price_input_per_mtok: float,
    price_output_per_mtok: float,
    estimated_input_tokens: int,
    estimated_output_tokens: int,
) -> dict[str, Any]:
    """Deterministic dry-run volume and cost estimate for the full image pool."""
    max_candidates = candidates_per_tier * 3
    calls_per_image = 1 + 2 * max_candidates
    images_count = len(images)
    calls = images_count * calls_per_image
    cost = calls * (
        estimated_input_tokens / 1e6 * price_input_per_mtok + estimated_output_tokens / 1e6 * price_output_per_mtok
    )
    return {
        "images": images_count,
        "candidates_per_tier": candidates_per_tier,
        "max_candidates_per_image": max_candidates,
        "estimated_calls": calls,
        "estimated_cost_usd": round(cost, 2),
        "by_domain": dict(Counter(row.get("domain") for row in images)),
        "by_source": dict(Counter(row.get("source") for row in images)),
        "by_license": dict(Counter((row.get("license") or {}).get("id") for row in images)),
    }


def _subprocess(command: list[str]) -> None:
    subprocess.run(command, check=True)


def run_dataset(args: argparse.Namespace) -> dict[str, Any]:
    """Generate shards, merge artifacts and export the Halo dataset."""
    images = _load_jsonl(args.images.resolve())
    if args.max_images is not None:
        images = images[: args.max_images]
    out_dir = args.out_dir.resolve()
    inputs_dir = out_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    pilot_rows = build_pilot_rows(images)
    pilot_path = inputs_dir / "pilot_images.jsonl"
    pilot_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pilot_rows), encoding="utf-8")
    shard_dirs: list[Path] = []
    for index in range(args.shards):
        shard_dir = out_dir / "shards" / f"shard-{index}"
        shard_dirs.append(shard_dir)
        command = [
            sys.executable,
            "-m",
            "scripts.vlm_generate",
            "--pilot-file",
            str(pilot_path),
            "--data-root",
            str(args.data_root.resolve()),
            "--out-dir",
            str(shard_dir),
            "--config",
            str(args.config.resolve()),
            "--shard-index",
            str(index),
            "--shard-count",
            str(args.shards),
            "--candidates-per-tier",
            str(args.candidates_per_tier),
            "--concurrency",
            str(args.concurrency),
            "--max-cost-usd",
            str(args.max_cost_usd),
        ]
        _subprocess(command)
    merge_dir = out_dir / "merged"
    _subprocess(
        [
            sys.executable,
            "-m",
            "scripts.vlm_merge_shards",
            "--shards",
            *[str(path) for path in shard_dirs],
            "--out-dir",
            str(merge_dir),
        ]
    )
    generated_ids = {row["image_id"] for row in _load_jsonl(merge_dir / "vlm_qa.jsonl")}
    merged_images = [row for row in images if row["image_id"] in generated_ids]
    images_path = out_dir / "images.jsonl"
    images_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in merged_images), encoding="utf-8"
    )
    export_dir = out_dir / "export"
    if not args.skip_export and merged_images:
        _subprocess(
            [
                sys.executable,
                "-m",
                "scripts.export_halo",
                "--images",
                str(images_path),
                "--qa",
                str(merge_dir / "vlm_qa.jsonl"),
                "--out-dir",
                str(export_dir),
                "--dataset-version",
                args.dataset_version,
                "--data-root",
                str(args.data_root.resolve()),
                "--overwrite",
            ]
        )
    summary = {
        "images_generated": len(merged_images),
        "qa_records": len(_load_jsonl(merge_dir / "vlm_qa.jsonl")),
        "shards": args.shards,
        "merged_dir": str(merge_dir),
        "export_dir": str(export_dir) if not args.skip_export else None,
        "dataset_version": args.dataset_version,
    }
    (out_dir / "e2e_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, required=True, help="ImageRecord JSONL pool")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dataset-version", default="thai_spatial-vlm-v1")
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--candidates-per-tier", type=int, default=2)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--max-cost-usd", type=float, default=25.0)
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--execute", action="store_true", help="run generation and export (default: dry run)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    images = _load_jsonl(args.images.resolve())
    if args.max_images is not None:
        images = images[: args.max_images]
    settings = load_config(args.config).get("vlm", {})
    plan = estimate_plan(
        images,
        candidates_per_tier=args.candidates_per_tier,
        price_input_per_mtok=float(settings.get("price_input_per_mtok", 0.0)),
        price_output_per_mtok=float(settings.get("price_output_per_mtok", 0.0)),
        estimated_input_tokens=int(settings.get("estimated_input_tokens", 1600)),
        estimated_output_tokens=int(settings.get("estimated_output_tokens", 900)),
    )
    plan["mode"] = "execute" if args.execute else "dry_run"
    plan["config"] = str(args.config)
    plan["out_dir"] = str(args.out_dir)
    print(json.dumps(plan, ensure_ascii=False, indent=1))
    if not args.execute:
        return 0
    summary = run_dataset(args)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
