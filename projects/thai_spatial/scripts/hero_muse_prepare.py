"""Prepare one hero run's Thai spatial data from the pinned unified package.

Selects the RL prompt pool and the fixed evaluation selection from the published unified QA rows
through the project's own sampler and evaluation manifest, writes the run's system prompt, then
rebuilds native records and image files for exactly the selected rows: a mini package holding every
QA table and only the image rows the selection needs, so recovery decodes hundreds of images
instead of all 65,843. The output layout is the SFT/GRPO data root the exporter and evaluator read.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from thai_spatial.data.ingest.combined_sets import (
    DEFAULT_COMBINED_CONFIG,
    native_qa_id,
    read_package_qa_rows,
)
from thai_spatial.data.ingest.unified_package import MANIFEST_FILE
from thai_spatial.data.ingest.unified_recovery import recover_unified_records
from thai_spatial.data.unified import contract
from thai_spatial.data.unified.evaluation import build_eval_manifest, verify_manifest
from thai_spatial.data.unified.sampling import SamplingConfig, curriculum_ratios, sample_prompts
from thai_spatial.schemas import QARecord, read_jsonl

#: Where the run's prompt file, selection record and native records live under the data root.
PROMPT_DIR = "prompts"
PROMPT_FILE = "system_th.txt"
SELECTION_FILE = "selection.json"
RL_DIR = "rl/offline_grpo"


def build_parser() -> argparse.ArgumentParser:
    """The preparation command's argument parser."""
    parser = argparse.ArgumentParser(prog="hero_muse_prepare")
    parser.add_argument("--package", type=Path, required=True, help="directory holding the unified package tables")
    parser.add_argument("--data-root", type=Path, required=True, help="artifact root the run reads")
    parser.add_argument("--combined-config", type=Path, default=DEFAULT_COMBINED_CONFIG)
    parser.add_argument("--pool-rows", type=int, required=True, help="RL prompts to sample")
    parser.add_argument("--eval-per-source", type=int, required=True, help="validation questions per source")
    parser.add_argument("--eval-split", default="val", choices=list(contract.SPLITS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--image-shards",
        type=Path,
        nargs="*",
        default=None,
        help="only these image shards exist locally (gate); eligible rows need an image in them",
    )
    parser.add_argument(
        "--allow-shortfall",
        action="store_true",
        help="accept fewer rows than requested (a smoke run) instead of failing",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Build the run's data root; returns the process exit code."""
    args = build_parser().parse_args(argv)
    package = args.package.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    if not (package / MANIFEST_FILE).is_file():
        raise SystemExit(f"package {package} holds no {MANIFEST_FILE}; download the pinned revision first")

    combined = _load_combined(args.combined_config)
    system_prompt = combined["system_prompt"]
    prompt_version = combined["prompt_version"]
    qa_rows = read_package_qa_rows(package)
    eligible = _restrict_to_available_images(qa_rows, args.image_shards)
    print(f"qa rows {len(qa_rows)}, eligible {len(eligible)}", flush=True)

    pool = _sample_pool(eligible, args, combined)
    evaluation = _build_eval(eligible, args)
    selected = pool + evaluation
    needed_images = {row["image_id"] for row in selected}
    print(
        f"pool {len(pool)} rows {dict(Counter(row['source'] for row in pool))}; "
        f"eval {len(evaluation)} rows {dict(Counter(row['source'] for row in evaluation))}; "
        f"images {len(needed_images)}",
        flush=True,
    )
    if not pool:
        raise SystemExit("the selected pool is empty; the package or the local image shards hold no eligible row")

    data_root.mkdir(parents=True, exist_ok=True)
    _write_prompt(data_root, system_prompt, prompt_version)
    mini = _build_mini_package(package, data_root, needed_images)
    recovered = recover_unified_records(mini, data_root)
    print(f"recovered images {recovered.images}, qa {recovered.qa}", flush=True)
    _verify_selection_recovered(data_root, selected)
    _write_selection(data_root, args, pool, evaluation, recovered, prompt_version)
    print(f"selection written under {data_root}", flush=True)
    return 0


def _load_combined(path: Path) -> dict[str, Any]:
    """The combined config's prompt and run settings, as the plan script reads them."""
    from thai_spatial.data.ingest.combined_sets import load_combined_config

    config = load_combined_config(path)
    return {
        "system_prompt": config.system_prompt,
        "prompt_version": config.prompt_version,
        "rollout": config.rollout,
        "pool": config.rl_pool,
        "eval": config.eval,
    }


def _restrict_to_available_images(qa_rows: list[dict[str, Any]], shards: list[Path] | None) -> list[dict[str, Any]]:
    """QA rows whose image is in one of the local shards, or every row when no shard list is given."""
    if not shards:
        return qa_rows
    available: set[str] = set()
    for shard in sorted(shards):
        if not shard.is_file():
            raise SystemExit(f"image shard {shard} is missing")
        available.update(pq.read_table(shard, columns=["image_id"]).column("image_id").to_pylist())
    rows = [row for row in qa_rows if row["image_id"] in available]
    print(f"available images {len(available)}, eligible qa rows {len(rows)}", flush=True)
    return rows


def _sample_pool(
    eligible: list[dict[str, Any]], args: argparse.Namespace, combined: dict[str, Any]
) -> list[dict[str, Any]]:
    """The RL prompt pool from one curriculum stage; a smoke run may accept a shortfall."""
    ratios = curriculum_ratios(combined["pool"].curriculum)
    sampling = SamplingConfig(source_ratios=ratios, seed=args.seed, split="train")
    result = sample_prompts(eligible, args.pool_rows, sampling)
    if len(result.rows) != args.pool_rows:
        warnings = result.report["warnings"]
        message = f"the pool selected {len(result.rows)} of {args.pool_rows} requested prompts: {warnings}"
        if not args.allow_shortfall:
            raise SystemExit(message)
        print(f"WARNING: {message}", flush=True)
    print(f"pool sampler report: {json.dumps(result.report, ensure_ascii=False)[:800]}", flush=True)
    return result.rows


def _build_eval(eligible: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    """The fixed evaluation selection from the named split; a smoke run may accept a shortfall."""
    try:
        selection = build_eval_manifest(
            eligible,
            per_source=args.eval_per_source,
            seed=args.seed,
            split=args.eval_split,
        )
        verify_manifest(selection, eligible)
        rows = list(selection.rows)
    except ValueError as exc:
        if not args.allow_shortfall:
            raise SystemExit(f"the evaluation selection failed: {exc}") from exc
        print(
            f"WARNING: fixed per-source evaluation selection failed ({exc}); selecting what the split holds",
            flush=True,
        )
        rows = [row for row in eligible if row["split"] == args.eval_split]
        rows.sort(key=lambda row: (row["source"], row["question_id"]))
        rows = rows[: 2 * args.eval_per_source]
    requested = 2 * args.eval_per_source
    if args.allow_shortfall and len(rows) < requested:
        selected_ids = {row["question_id"] for row in rows}
        extras = [
            row
            for row in eligible
            if row["split"] == args.eval_split and row["question_id"] not in selected_ids
        ]
        extras.sort(key=lambda row: (row["source"], row["question_id"]))
        rows = rows + extras[: requested - len(rows)]
        print(f"WARNING: evaluation selection topped up to {len(rows)} of {requested} rows", flush=True)
    return rows


def _write_prompt(data_root: Path, system_prompt: str, prompt_version: str) -> None:
    directory = data_root / PROMPT_DIR
    directory.mkdir(parents=True, exist_ok=True)
    (directory / PROMPT_FILE).write_text(system_prompt.strip() + "\n", encoding="utf-8")
    (directory / "system_th.version").write_text(prompt_version + "\n", encoding="utf-8")


def _build_mini_package(package: Path, data_root: Path, needed_images: set[str]) -> Path:
    """Copy every QA table and only the selected image rows into a package recovery can read."""
    mini = data_root / "package-mini"
    if mini.exists():
        shutil.rmtree(mini)
    (mini / "qa").mkdir(parents=True)
    (mini / "images").mkdir(parents=True)
    (mini / "metadata").mkdir(parents=True)
    shutil.copy2(package / MANIFEST_FILE, mini / MANIFEST_FILE)
    for table in sorted((package / "qa").glob("*.parquet")):
        shutil.copy2(table, mini / "qa" / table.name)
    kept = 0
    for shard in sorted((package / "images").glob("*.parquet")):
        identifiers = pq.read_table(shard, columns=["image_id"]).column("image_id")
        if not _intersects(identifiers, needed_images):
            continue
        table = pq.read_table(shard)
        filtered = table.filter(pc.is_in(table.column("image_id"), value_set=pa.array(sorted(needed_images))))
        if filtered.num_rows:
            pq.write_table(filtered, mini / "images" / shard.name)
            kept += filtered.num_rows
    print(f"mini package: {kept} image rows needed of {len(needed_images)} selected", flush=True)
    if kept < len(needed_images):
        missing = len(needed_images) - kept
        print(f"WARNING: {missing} selected image(s) absent from the local package shards", flush=True)
    return mini


def _intersects(identifiers: Any, wanted: set[str]) -> bool:
    return bool(set(identifiers.to_pylist()) & wanted)


def _verify_selection_recovered(data_root: Path, selected: list[dict[str, Any]]) -> None:
    """Raise unless every selected question is in the recovered native QA records."""
    records = list(read_jsonl(data_root / "records" / "qa.jsonl", QARecord))
    recovered = {record.qa_id for record in records}
    missing = [row["question_id"] for row in selected if native_qa_id(row["question_id"]) not in recovered]
    if missing:
        raise SystemExit(f"{len(missing)} selected question(s) were not recovered, first {missing[0]}")
    image_ids = {record.image_id for record in records}
    print(f"selection recovered: {len(selected)} questions, {len(image_ids)} images", flush=True)


def _write_selection(
    data_root: Path,
    args: argparse.Namespace,
    pool: list[dict[str, Any]],
    evaluation: list[dict[str, Any]],
    recovered: Any,
    prompt_version: str,
) -> None:
    """The record every later stage reads: selected ids, sources, prompt version and counts."""
    payload = {
        "schema_version": "hero-muse-selection/1.0",
        "pool_rows": args.pool_rows,
        "eval_per_source": args.eval_per_source,
        "eval_split": args.eval_split,
        "seed": args.seed,
        "prompt_version": prompt_version,
        "prompt_path": f"{PROMPT_DIR}/{PROMPT_FILE}",
        "recovered": {
            "images": recovered.images,
            "qa": recovered.qa,
            "qa_by_split": recovered.qa_by_split,
        },
        "pool": [_row_entry(row) for row in pool],
        "eval": [_row_entry(row) for row in evaluation],
        "pool_by_source": dict(Counter(row["source"] for row in pool)),
        "eval_by_source": dict(Counter(row["source"] for row in evaluation)),
    }
    (data_root / SELECTION_FILE).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (data_root / RL_DIR).mkdir(parents=True, exist_ok=True)


def _row_entry(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "question_id": row["question_id"],
        "qa_id": native_qa_id(row["question_id"]),
        "image_id": row["image_id"],
        "source": row["source"],
        "split": row["split"],
        "task_type": row["task_type"],
        "answer_type": row["answer_type"],
    }


if __name__ == "__main__":
    sys.exit(main())
