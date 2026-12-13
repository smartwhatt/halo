"""Re-evaluate a backed-up Ministral 3 hero adapter on a fair mixed manifest and publish if it wins.

The hero run trained on the 75/25 rendered/real mix but its evaluation manifest came out real-only,
because the downloaded rendered image shards held no validation-split images. This driver downloads a
rendered validation shard set too, recovers the records, freezes a mixed validation manifest (100 real
+ 100 rendered where available), scores the untouched base and the backed-up adapter on it, and -
only when the adapter beats its own base on that contract - publishes the adapter, processor, config
and metrics privately and verifies a reload with one image inference. No training step happens here.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

from hfjobs.ministral_common import (
    BASE_MODEL,
    DATASET_REPO,
    DATASET_REVISION,
    MODEL_REPO,
    REAL_IMAGE_SHARDS,
    WORK_REPO,
    clamp_images,
    download_package,
    dump_qa_corpus,
    generate_texts,
    image_path,
    load_policy,
    load_processor,
    log,
    message_list,
    prepare_data,
    prepared_unified_qa,
    read_json,
    release_policy,
    save_processor_bundle,
    system_prompt,
    upload_directory,
    upload_evidence,
    write_eval_manifest,
    write_json,
)
from hfjobs.ministral_hero import (
    assemble_publication,
    decision,
    generate_predictions,
    score_predictions,
)

#: Rendered image shards that hold the non-train splits: shards 10-11 and 37-38 cover the 5,000
#: rendered val+test images, so a rendered validation row exists whichever block is the val one.
EVAL_RENDERED_SHARDS = (10, 11, 37, 38)

#: The backed-up hero artifacts inside the private work dataset.
BACKUP_PATH = "artifacts/ministral-hero-87ac465b/training"


def main(argv: list[str] | None = None) -> int:
    """Run the fair evaluation, and publish only a trained policy that beats its base."""
    parser = argparse.ArgumentParser(prog="ministral_eval_publish")
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--eval-per-source", type=int, default=100)
    parser.add_argument("--no-publish", action="store_true")
    args = parser.parse_args(argv)
    workdir = args.workdir.expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    evidence: dict[str, Any] = {
        "phase": "eval-publish",
        "model": BASE_MODEL,
        "dataset": {"repo": DATASET_REPO, "revision": DATASET_REVISION},
        "backup_path": BACKUP_PATH,
        "code_revision": __import__("os").environ.get("CODE_REV", "unknown"),
        "protocol": {
            "prompts": 320,
            "group_size": 8,
            "rollout": {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": 768, "seed": 42},
            "curriculum": {"rendered": 0.75, "real": 0.25},
            "lora": {"r": 32, "alpha": 64, "learning_rate": 1.0e-6},
        },
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    try:
        package = download_package(
            workdir / "package",
            image_shards=(*REAL_IMAGE_SHARDS, *EVAL_RENDERED_SHARDS),
        )
        prepared = prepare_data(package, workdir / "data")
        evidence["data"] = {"images": len(prepared.images), "qa": len(prepared.qa)}
        backup_dir = download_backup(workdir / "backup")
        evidence["backup"] = str(backup_dir)
        rows_path = backup_dir / "offline_grpo_train.jsonl"
        config_path = backup_dir / "offline_grpo_config.yaml"

        corpus_path = workdir / "eval" / "corpus_qa.jsonl"
        dump_qa_corpus(corpus_path, prepared.unified_rows)
        manifest_path = workdir / "eval" / "manifest.json"
        manifest = write_eval_manifest(manifest_path, prepared.unified_rows, per_source=args.eval_per_source)
        manifest_rows = list(manifest["rows"])
        realized: dict[str, int] = {}
        for row in manifest_rows:
            realized[str(row["source"])] = realized.get(str(row["source"]), 0) + 1
        evidence["manifest"] = {
            "rows": len(manifest_rows),
            "realized": realized,
            "per_source_requested": args.eval_per_source,
            "path": str(manifest_path),
        }
        if len(realized) < 2:
            raise RuntimeError(f"the mixed manifest realized only {realized}; both sources must be present")
        clamp_stats = clamp_images(
            image_path(prepared, prepared_unified_qa(prepared, row)) for row in manifest_rows
        )
        evidence["manifest"]["image_clamp"] = clamp_stats
        log(f"mixed manifest: realized={realized} rows={len(manifest_rows)}")

        base_model, base_processor, _ = load_policy()
        base_predictions = generate_predictions(
            base_model, base_processor, prepared, manifest_rows, workdir / "eval" / "base_predictions.jsonl"
        )
        evidence["base_predictions"] = len(base_predictions)
        release_policy(base_model)
        base_model = None
        mark(evidence, started, "base_predictions")

        trained_model, trained_processor, adapter_parameters = load_policy(adapter_dir=backup_dir / "adapter")
        evidence["adapter_parameters"] = adapter_parameters
        trained_predictions = generate_predictions(
            trained_model,
            trained_processor,
            prepared,
            manifest_rows,
            workdir / "eval" / "trained_predictions.jsonl",
        )
        evidence["trained_predictions"] = len(trained_predictions)
        release_policy(trained_model)
        trained_model = None
        mark(evidence, started, "trained_predictions")

        metrics = score_predictions(
            workdir,
            manifest_path=manifest_path,
            corpus_path=corpus_path,
            base_predictions=workdir / "eval" / "base_predictions.jsonl",
            trained_predictions=workdir / "eval" / "trained_predictions.jsonl",
        )
        evidence["metrics"] = metrics
        publish = decision(metrics)
        publish["no_publish_flag"] = args.no_publish
        evidence["publish_decision"] = publish
        mark(evidence, started, "score")
        if publish["publish"] and not args.no_publish:
            publish_dir = assemble_publication(
                workdir,
                metrics=metrics,
                manifest_path=manifest_path,
                corpus_path=corpus_path,
                rows_path=rows_path,
                config_path=config_path,
                adapter_dir=backup_dir / "adapter",
                processor_source=BASE_MODEL,
                evidence=evidence,
            )
            revision = upload_directory(MODEL_REPO, publish_dir)
            verification = verify_publication(MODEL_REPO, workdir / "published", prepared, manifest_rows[0])
            evidence["publication"] = {
                "repo": MODEL_REPO, "revision": revision, "verified": verification["ok"], "verification": verification
            }
            mark(evidence, started, "publish")
        else:
            log(f"NOT PUBLISHING: {publish['reason']}")
    except Exception as exc:  # noqa: BLE001 - a detached job must report the exact failure
        evidence["error"] = f"{type(exc).__name__}: {exc}"
        evidence["traceback"] = traceback.format_exc()
        log(f"EVAL-PUBLISH FAILED: {evidence['error']}")
    evidence["seconds"] = round(time.time() - started, 1)
    evidence_path = write_json(workdir / "eval_publish_evidence.json", evidence)
    try:
        evidence["evidence_url"] = upload_evidence(evidence_path, "ministral_eval_publish.json")
    except Exception as exc:  # noqa: BLE001
        evidence["evidence_url"] = f"upload failed: {type(exc).__name__}: {exc}"
    print_summary(evidence)
    write_json(workdir / "eval_publish_evidence.json", evidence)
    return 0 if evidence.get("error") is None else 1


def download_backup(target: Path) -> Path:
    """Download the backed-up hero training artifacts from the private work dataset."""
    from huggingface_hub import snapshot_download

    if target.exists():
        shutil.rmtree(target)
    snapshot_download(
        repo_id=WORK_REPO,
        repo_type="dataset",
        allow_patterns=[f"{BACKUP_PATH}/*"],
        local_dir=str(target),
    )
    backup = target / BACKUP_PATH
    if not (backup / "adapter" / "adapter_model.safetensors").is_file():
        raise RuntimeError(f"the backup at {backup} holds no adapter")
    if not (backup / "offline_grpo_config.yaml").is_file():
        raise RuntimeError(f"the backup at {backup} holds no training config")
    return backup


def mark(evidence: dict[str, Any], started: float, stage: str) -> None:
    """Record one stage's wall time."""
    evidence.setdefault("stages", {})[stage] = {"seconds": round(time.time() - started, 1)}


def verify_publication(repo_id: str, target: Path, prepared, row) -> dict[str, Any]:
    """Download the published adapter and processor, reload them and answer one held-out image."""
    from huggingface_hub import snapshot_download

    if target.exists():
        shutil.rmtree(target)
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        allow_patterns=["adapter/*", "processor/*"],
        local_dir=str(target),
    )
    adapter_dir = target / "adapter"
    model, processor, adapter_parameters = load_policy(adapter_dir=adapter_dir)
    qa = prepared_unified_qa(prepared, row)
    texts, gen = generate_texts(
        model,
        processor,
        message_list(qa.question_th, system_prompt()),
        [image_path(prepared, qa)],
        num_samples=1,
        max_new_tokens=256,
        temperature=0.0,
        top_p=1.0,
        seed=42,
    )
    release_policy(model)
    return {
        "ok": adapter_parameters > 0 and bool(texts[0]),
        "adapter_parameters": adapter_parameters,
        "question_id": row["question_id"],
        "question_th": qa.question_th,
        "answer": texts[0],
        "prompt_tokens": gen["prompt_tokens"],
    }


def print_summary(evidence: dict[str, Any]) -> None:
    """Print the run's result lines so a detached job's log carries the verdict."""
    print("\n===== MINISTRAL 3 EVAL-PUBLISH =====", flush=True)
    print(json.dumps({key: evidence.get(key) for key in ("error", "manifest", "publish_decision", "publication")},
                     indent=2, default=str), flush=True)
    metrics = evidence.get("metrics")
    if metrics:
        base = metrics["base"]["overall"]
        trained = metrics["trained"]["overall"]
        print(f"BASE    strict={base.get('symbolic_accuracy')} lenient={base.get('lenient_accuracy')} "
              f"compliance={base.get('compliance_rate')}", flush=True)
        print(f"TRAINED strict={trained.get('symbolic_accuracy')} lenient={trained.get('lenient_accuracy')} "
              f"compliance={trained.get('compliance_rate')}", flush=True)
    print(f"EVIDENCE: {evidence.get('evidence_url')}", flush=True)
    print(f"SECONDS: {evidence.get('seconds')}", flush=True)
    print("===================================", flush=True)


if __name__ == "__main__":
    sys.exit(main())
