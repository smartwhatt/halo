"""Score one model on the frozen clean-validation selection with the project's own evaluator.

This is the submission's reproduce path: it needs no vLLM, no Docker container and no server. It
loads the model repo with its own processor and chat template, greedily decodes each row inside
the public Halo image, rebuilds the native records from the pinned dataset package and scores the
predictions with `scripts/evaluate.py` (the same offline path the published clean-validation
numbers used).

    python competition/hero-20261213/repro/evaluate_clean.py \
        --model SmartWhatt/thai-spatial-4b-rl-combined \
        --model-revision cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511 \
        --limit 40 --output-dir /tmp/clean-eval

`--clean-doc` and `--image-dir` let a caller reuse a prepared selection and local image shards; with
neither, the script downloads only the pinned QA tables and the image shards the selection needs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import repro_common as common


def _combined_symbolic_accuracy(metrics: dict[str, Any]) -> dict[str, Any]:
    """Read the combined evaluator's strict block from its metrics document."""
    models = metrics.get("models") or []
    if not models:
        return {"available": False, "reason": "metrics document holds no models block"}
    overall = models[0].get("metrics", {}).get("overall", {})
    return {
        "available": True,
        "symbolic_accuracy": overall.get("symbolic_accuracy"),
        "manifest_count": overall.get("manifest_count"),
        "missing_count": overall.get("missing_count"),
    }


def _download_model(repo_id: str, revision: str | None, target: Path) -> Path:
    """Download one model repository into the work directory."""
    from huggingface_hub import snapshot_download

    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo_id, revision=revision, local_dir=str(target))
    return target


def _download_qa(dataset_dir: Path) -> Path:
    """Download the pinned QA tables the clean selection reads."""
    from huggingface_hub import snapshot_download

    dataset_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=common.DATASET_REPO,
        repo_type="dataset",
        revision=common.DATASET_REVISION,
        local_dir=str(dataset_dir),
        allow_patterns=["qa/val-00000.parquet", "qa/test-00000.parquet"],
    )
    return dataset_dir


def _download_dataset_shards(image_dir: Path, shards: list[str]) -> Path:
    """Download the image shards the selection needs."""
    from huggingface_hub import snapshot_download

    image_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=common.DATASET_REPO,
        repo_type="dataset",
        revision=common.DATASET_REVISION,
        local_dir=str(image_dir),
        allow_patterns=shards,
    )
    return image_dir


def _needed_shards(offsets: list[int]) -> list[str]:
    """Pair each caller-supplied shard index with the dataset path it names."""
    return [f"images/images-{offset:05d}.parquet" for offset in offsets]


def main(argv: list[str] | None = None) -> int:
    """Generate and score one model on the frozen selection; write and upload the result."""
    parser = argparse.ArgumentParser(prog="evaluate_clean", description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=common.MODEL_REPO, help="Hub id or local directory")
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--label", default=None, help="short name for the result files and the upload path")
    parser.add_argument("--clean-doc", type=Path, default=None)
    parser.add_argument("--qa-dir", type=Path, default=None, help="local QA table directory; downloaded when absent")
    parser.add_argument("--image-dir", type=Path, default=None, help="local image shard directory; downloaded when absent")
    parser.add_argument("--download-dir", type=Path, default=None, help="where absent model and dataset inputs are fetched; defaults outside the result directory")
    parser.add_argument(
        "--image-shards",
        default="auto",
        help="comma/range list of image shard indices, or `auto` (the real-photo shards, plus the rendered shards once the selection passes the 400 real rows)",
    )
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=common.DEFAULT_CONFIG)
    parser.add_argument("--per-source", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument(
        "--passes",
        type=int,
        default=1,
        help="independent generation-and-scoring passes over the same rows with the loaded model (a stability check)",
    )
    parser.add_argument("--stride", type=int, default=1, help="sample every Nth frozen row; 20 with --limit 40 mixes both sources")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--code-commit", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--no-combined-check", action="store_true")
    args = parser.parse_args(argv)

    started = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or "clean-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    label = args.label or "model"

    download_dir = args.download_dir or (args.out_dir.parent / "clean-eval-downloads")
    if args.clean_doc is None or not args.clean_doc.is_file():
        qa_dir = args.qa_dir or (download_dir / "qa")
        if not sorted(qa_dir.glob("*.parquet")):
            _download_qa(qa_dir)
        from build_clean_val import build_document

        clean, _summary = build_document(qa_dir, per_source=args.per_source, seed=args.seed)
        document = clean.documents["clean_combined_val"]
        clean_dir = args.out_dir / "clean"
        clean_dir.mkdir(parents=True, exist_ok=True)
        common.write_json(clean_dir / "clean_combined_val.json", document)
        args.clean_doc = clean_dir / "clean_combined_val.json"
    document = common.load_clean_document(args.clean_doc)
    rows = common.select_rows(document, args.limit, stride=args.stride)

    image_shards = args.image_shards
    if image_shards == "auto":
        # The frozen clean selection lists its 400 real-photo rows first; the rendered rows'
        # images live in the two last image shards of the pinned revision.
        image_shards = "0-10" if len(rows) <= 400 else "0-10,37-38"
    image_dir = args.image_dir
    if image_dir is None or not sorted(Path(image_dir).glob("*.parquet")):
        image_dir = _download_dataset_shards(download_dir / "images", _needed_shards(_parse_shards(image_shards)))
    images = common.resolve_images(image_dir, {row["image_id"] for row in rows})
    native_ids = common.build_native_qa(rows, images, args.out_dir / "native_qa.jsonl")
    expected_ids = {row["question_id"]: document["native_qa_ids"][row["question_id"]] for row in rows}
    if native_ids != expected_ids:
        raise SystemExit("the rebuilt native qa ids disagree with the frozen document's native_qa_ids")

    model_dir = Path(args.model)
    if not (model_dir / "config.json").is_file():
        model_dir = _download_model(args.model, args.model_revision, download_dir / "model")
    print(f"[eval] label={label} rows={len(rows)} model={args.model}@{args.model_revision} selection={document['manifest']['selection_sha256']}", flush=True)

    prompt = common.prompt_identity(args.config)
    processor, model = common.load_model(model_dir)
    conversations = common.build_conversations(processor, rows, images, prompt["system_prompt"])
    pass_records: list[dict[str, Any]] = []
    completions: list[str] = []
    generation_timings: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    evaluate_command = None
    combined_block: dict[str, Any] = {"available": False, "reason": "skipped"}
    combined_command = None
    per_row: list[dict[str, Any]] = []
    for pass_index in range(args.passes):
        pass_started = time.perf_counter()
        completions, generation_timings = common.generate_completions(
            processor,
            model,
            conversations,
            batch_size=args.batch_size,
            max_new_tokens=common.MAX_NEW_TOKENS,
        )
        pass_dir = args.out_dir if pass_index == 0 else args.out_dir / f"pass-{pass_index + 1}"
        pass_dir.mkdir(parents=True, exist_ok=True)
        native_predictions = pass_dir / "predictions_native.jsonl"
        combined_predictions = pass_dir / "predictions_combined.jsonl"
        common.write_predictions(rows, completions, native_ids, native_path=native_predictions, combined_path=combined_predictions)
        pass_evaluate_command, pass_metrics = common.run_evaluate(
            native_qa=args.out_dir / "native_qa.jsonl",
            native_predictions=native_predictions,
            config_path=args.config,
            output_dir=pass_dir / "evaluate",
            model_id=args.model,
            model_revision=args.model_revision,
        )
        summary = common.aggregate_summary(pass_metrics)
        pass_records.append(
            {
                "pass": pass_index + 1,
                "seconds": round(time.perf_counter() - pass_started, 1),
                "completions_sha256": common.sha256_file(native_predictions),
                "summary": summary,
                "evaluate_command": pass_evaluate_command,
                "timings": generation_timings,
            }
        )
        print(f"[eval] pass {pass_index + 1}/{args.passes} strict={summary['accuracy_strict']} seconds={pass_records[-1]['seconds']}", flush=True)
        if pass_index == 0:
            metrics = pass_metrics
            evaluate_command = pass_evaluate_command
            per_row = [json.loads(line) for line in (pass_dir / "evaluate" / "per_row.jsonl").read_text(encoding="utf-8").splitlines() if line]
            if not args.no_combined_check:
                combined_command, combined_metrics = common.run_evaluate_combined(
                    manifest=args.clean_doc,
                    combined_predictions=combined_predictions,
                    output_dir=pass_dir / "evaluate_combined",
                    model_id=args.model,
                    model_revision=args.model_revision,
                )
                combined_block = _combined_symbolic_accuracy(combined_metrics)
        native_predictions.unlink(missing_ok=True)
        combined_predictions.unlink(missing_ok=True)
    row_table: list[dict[str, Any]] = []
    for row, completion in zip(rows, completions, strict=True):
        native_qa_id = native_ids[row["question_id"]]
        scored = next(item for item in per_row if item["qa_id"] == native_qa_id)
        row_table.append(
            {
                "question_id": row["question_id"],
                "native_qa_id": native_qa_id,
                "image_id": row["image_id"],
                "source": row["source"],
                "domain": row["domain"],
                "answer_type": row["answer_type"],
                "structural_difficulty": row["structural_difficulty"],
                "gold_answer_th": row["answer_th"],
                "predicted_text": scored["predicted_text"],
                "compliant": scored["compliant"],
                "correct": scored["correct"],
                "correct_lenient": scored["correct_lenient"],
                "completion": completion,
            }
        )

    summary = common.aggregate_summary(metrics)
    result = {
        "schema": "repro-evaluate-clean/1.0",
        "run_id": run_id,
        "label": label,
        "code_commit": args.code_commit,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "duration_seconds": round(time.perf_counter() - started, 1),
        "image": "public.ecr.aws/whitecircle/halo:hopper",
        "gpu": "H200 (HF Jobs flavor h200)",
        "model": {"repo_id": args.model, "revision": args.model_revision, "local_dir": str(model_dir)},
        "dataset": {"repo_id": common.DATASET_REPO, "revision": common.DATASET_REVISION, "tag": "v1.1.0"},
        "image_shards": image_shards,
        "clean_selection": {
            "per_source": document["manifest"]["per_source"],
            "seed": document["manifest"]["seed"],
            "split": document["split"],
            "sealed": document["sealed"],
            "rows_in_document": len(document["rows"]),
            "selection_sha256": document["manifest"]["selection_sha256"],
        },
        "sample": {
            "definition": "first rows of the frozen clean-validation document, in document order (real-photo rows come first)",
            "n": len(rows),
            "question_ids": [row["question_id"] for row in rows],
            "source_counts": {source: sum(1 for row in rows if row["source"] == source) for source in ("real", "rendered")},
            "domain_counts": {domain: sum(1 for row in rows if row["domain"] == domain) for domain in sorted({row["domain"] for row in rows})},
        },
        "prompt": {key: value for key, value in prompt.items() if key != "system_prompt"},
        "prompt_text": prompt["system_prompt"],
        "generation": {
            "do_sample": False,
            "temperature": common.TEMPERATURE,
            "max_new_tokens": common.MAX_NEW_TOKENS,
            "batch_size": args.batch_size,
            "processor_class": type(processor).__name__,
            "model_class": type(model).__name__,
            "device": "cuda:0",
            "dtype": "bfloat16",
        },
        "commands": {"evaluation": evaluate_command, "combined_cross_check": combined_command},
        "aggregate": {
            **summary,
            "strict_accuracy": summary["accuracy_strict"],
            "evaluator": "scripts/evaluate.py (offline predictions, combined_system_th/2 config)",
            "combined_evaluator": combined_block,
        },
        "by_domain": {domain: common.aggregate_summary({"overall": block}) for domain, block in metrics.get("by_domain", {}).items()},
        "rows": row_table,
        "timings": {"generation_batches": generation_timings},
        "passes": pass_records,
    }
    result_path = args.out_dir / "eval_result.json"
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    if not args.no_upload:
        try:
            result["upload"] = common.upload_results(args.out_dir, f"{run_id}-{label}")
            result_path.write_text(json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        except Exception as exc:  # noqa: BLE001 - an upload failure must not hide the measured result
            print(f"[eval] upload failed: {type(exc).__name__}: {exc}", flush=True)
            result["upload"] = {"error": f"{type(exc).__name__}: {exc}"}

    print(
        "EVAL_RESULT "
        + json.dumps(
            {
                "run_id": run_id,
                "label": label,
                "aggregate": result["aggregate"],
                "sample_n": len(rows),
                "timings": result["timings"],
            },
            ensure_ascii=False,
        )
    )
    return 0


def _parse_shards(spec: str) -> list[int]:
    """Parse `0-10,37-38` into a sorted shard index list."""
    offsets: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            first, last = part.split("-", 1)
            offsets.extend(range(int(first), int(last) + 1))
        else:
            offsets.append(int(part))
    return sorted(set(offsets))


if __name__ == "__main__":
    raise SystemExit(main())
