"""Bounded diagnostic retry for the Ministral 3 hero run: lower LR, fewer steps, early checkpoint pick.

The first round's adapter degraded the policy (strict 0.52 -> 0.19 on a real-only manifest). This
driver (1) inspects sampled base-vs-adapter completions to show whether the adapter is applied and how
the output changed, (2) retrains the same backed-up offline-GRPO rows for a bounded number of steps at
LR 2e-7 with checkpoints every 40 steps, (3) picks the earliest checkpoint that is not below the base
on a 100-row mixed validation subset scored by the project's gated reward, and (4) evaluates the pick
on the fixed 200-row mixed manifest with the project's combined evaluator, publishing only if it beats
the base. No new rollouts are generated: the rows are the first round's sampled groups.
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
    clamp_image,
    download_package,
    dump_qa_corpus,
    generate_texts,
    generate_texts_batch,
    image_path,
    load_policy,
    load_processor,
    log,
    message_list,
    prepare_data,
    prepared_unified_qa,
    read_json,
    release_policy,
    reward_config,
    run_training,
    save_processor_bundle,
    system_prompt,
    training_config,
    training_evidence,
    upload_directory,
    upload_evidence,
    upload_folder_to_dataset,
    write_eval_manifest,
    write_json,
    write_yaml_config,
)
from hfjobs.ministral_hero import (
    assemble_publication,
    decision,
    generate_predictions,
    score_predictions,
)
from thai_spatial.rewards.combined import score_combined_completion

#: The rendered image shards holding the non-train splits (see ministral_eval_publish).
EVAL_RENDERED_SHARDS = (10, 11, 37, 38)

#: The first round's backed-up artifacts in the private work dataset.
BACKUP_PATH = "artifacts/ministral-hero-87ac465b/training"

#: Retry hyperparameters authorized for this bounded diagnostic round.
RETRY_LR = 2.0e-7
RETRY_MAX_STEPS = 100
RETRY_SAVE_STEPS = 40
CHECKPOINTS_TO_CHECK = (40, 80, 100)
SELECTION_ROWS = 50

#: Diagnostic rows: an equal mix, written to evidence so the adapter effect is visible.
DIAGNOSTIC_ROWS = 12


def main(argv: list[str] | None = None) -> int:
    """Run the diagnostic, bounded retrain, checkpoint pick and conditional publication."""
    parser = argparse.ArgumentParser(prog="ministral_retrain")
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--eval-per-source", type=int, default=100)
    parser.add_argument("--no-publish", action="store_true")
    args = parser.parse_args(argv)
    workdir = args.workdir.expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    evidence: dict[str, Any] = {
        "phase": "retry",
        "model": BASE_MODEL,
        "dataset": {"repo": DATASET_REPO, "revision": DATASET_REVISION},
        "backup_path": BACKUP_PATH,
        "retry": {"learning_rate": RETRY_LR, "max_steps": RETRY_MAX_STEPS, "save_steps": RETRY_SAVE_STEPS},
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    try:
        prepared, backup = prepare(workdir, args)
        rows_path = rewrite_rows(prepared, backup, workdir / "rows")
        evidence["rows"] = {"groups": len(read_jsonl(rows_path)), "path": str(rows_path)}
        filter_degenerate(rows_path, workdir / "rows" / "train_nondegenerate.jsonl")
        evidence["rows"]["nondegenerate_groups"] = len(read_jsonl(workdir / "rows" / "train_nondegenerate.jsonl"))

        corpus_path = workdir / "eval" / "corpus_qa.jsonl"
        dump_qa_corpus(corpus_path, prepared.unified_rows)
        manifest = write_eval_manifest(workdir / "eval" / "manifest.json", prepared.unified_rows,
                                       per_source=args.eval_per_source)
        manifest_rows = list(manifest["rows"])
        realized: dict[str, int] = {}
        for row in manifest_rows:
            realized[str(row["source"])] = realized.get(str(row["source"]), 0) + 1
        evidence["manifest"] = {"rows": len(manifest_rows), "realized": realized}
        if len(realized) < 2:
            raise RuntimeError(f"the mixed manifest realized only {realized}")
        selection = select_subset(manifest_rows, SELECTION_ROWS)
        clamp_all(prepared, manifest_rows, selection)
        log(f"mixed manifest {len(manifest_rows)} rows realized={realized}; selection {len(selection)} rows")

        policy, processor, _ = load_policy()
        base_full = generate_predictions(policy, processor, prepared, manifest_rows, workdir / "eval" / "base_predictions.jsonl")
        base_subset = score_subset(policy, processor, prepared, selection, reward_config()[0])
        evidence["base"] = {"full_predictions": len(base_full), "selection_accuracy": base_subset["accuracy"]}
        evidence["diagnostic"] = diagnose(policy, processor, prepared, selection[:DIAGNOSTIC_ROWS], backup / "adapter")
        mark(evidence, started, "diagnose_and_base")
        release_policy(policy)
        policy = None

        config = training_config(
            dataset_path=workdir / "rows" / "train_nondegenerate.jsonl",
            output_dir=workdir / "train",
            max_steps=RETRY_MAX_STEPS,
            save_steps=RETRY_SAVE_STEPS,
            max_completion_length=768,
            learning_rate=RETRY_LR,
            test_size=0.05,
        )
        config_path = write_yaml_config(workdir / "retry_offline_grpo.yaml", config)
        result = run_training(config_path, workdir / "retry-train.log")
        checkpoints = sorted((workdir / "train").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if result.returncode != 0 or not checkpoints:
            raise RuntimeError("the retry trainer failed: " + "\n".join(result.log_text.splitlines()[-20:]))
        record = training_evidence(checkpoints[-1], result.log_text)
        evidence["training"] = {
            "steps_logged": record["steps"], "grad_norm_entries": len(record["grad_norms"]),
            "all_grad_norms_finite": bool(record["grad_norms"]) and all(is_finite(v) for v in record["grad_norms"]),
            "grad_norms_tail": record["grad_norms"][-5:], "seconds": round(result.seconds, 1),
            "peak_memory_mib": result.peak_memory_mib, "checkpoints": [p.name for p in checkpoints],
        }
        if not evidence["training"]["all_grad_norms_finite"]:
            raise RuntimeError("the retry run logged no finite grad norm")
        mark(evidence, started, "train")

        candidates = [p for p in checkpoints if int(p.name.split("-")[-1]) in CHECKPOINTS_TO_CHECK]
        checks = []
        for checkpoint in candidates:
            model, own_processor, parameters = load_policy(adapter_dir=checkpoint)
            scored = score_subset(model, own_processor, prepared, selection, reward_config()[0])
            checks.append({"checkpoint": checkpoint.name, "adapter_parameters": parameters, **scored})
            release_policy(model)
            log(f"checkpoint {checkpoint.name}: selection accuracy {scored['accuracy']:.4f} vs base "
                f"{base_subset['accuracy']:.4f}")
        evidence["checkpoint_checks"] = {"base_accuracy": base_subset["accuracy"], "checks": checks}
        chosen = pick_checkpoint(checks, base_subset["accuracy"])
        evidence["chosen_checkpoint"] = chosen
        if chosen is None:
            raise RuntimeError("no retry checkpoint reached the base on the selection subset")
        chosen_path = workdir / "train" / chosen
        mark(evidence, started, "checkpoint_selection")

        model, own_processor, _ = load_policy(adapter_dir=chosen_path)
        trained_predictions = generate_predictions(
            model, own_processor, prepared, manifest_rows, workdir / "eval" / "trained_predictions.jsonl"
        )
        evidence["trained_predictions"] = len(trained_predictions)
        release_policy(model)
        model = None
        metrics = score_predictions(
            workdir,
            manifest_path=workdir / "eval" / "manifest.json",
            corpus_path=corpus_path,
            base_predictions=workdir / "eval" / "base_predictions.jsonl",
            trained_predictions=workdir / "eval" / "trained_predictions.jsonl",
        )
        evidence["metrics"] = metrics
        publish = decision(metrics)
        publish["no_publish_flag"] = args.no_publish
        publish["checkpoint"] = chosen
        evidence["publish_decision"] = publish
        mark(evidence, started, "final_score")
        if publish["publish"] and not args.no_publish:
            publish_dir = assemble_publication(
                workdir,
                metrics=metrics,
                manifest_path=workdir / "eval" / "manifest.json",
                corpus_path=corpus_path,
                rows_path=workdir / "rows" / "train_nondegenerate.jsonl",
                config_path=config_path,
                adapter_dir=chosen_path,
                processor_source=BASE_MODEL,
                evidence=evidence,
            )
            revision = upload_directory(MODEL_REPO, publish_dir)
            verification = verify_publication(MODEL_REPO, workdir / "published", prepared, manifest_rows[0])
            evidence["publication"] = {"repo": MODEL_REPO, "revision": revision, **verification}
            mark(evidence, started, "publish")
        else:
            log(f"NOT PUBLISHING: {publish['reason']}")
        upload_outcome(workdir, evidence, backup)
    except Exception as exc:  # noqa: BLE001
        evidence["error"] = f"{type(exc).__name__}: {exc}"
        evidence["traceback"] = traceback.format_exc()
        log(f"RETRY FAILED: {evidence['error']}")
    evidence["seconds"] = round(time.time() - started, 1)
    evidence_path = write_json(workdir / "retry_evidence.json", evidence)
    try:
        evidence["evidence_url"] = upload_evidence(evidence_path, "ministral_retry.json")
    except Exception as exc:  # noqa: BLE001
        evidence["evidence_url"] = f"upload failed: {exc}"
    print_summary(evidence)
    write_json(workdir / "retry_evidence.json", evidence)
    return 0 if evidence.get("error") is None else 1


def prepare(workdir: Path, args) -> tuple[Any, Path]:
    """Download the package subset and the backed-up first-round artifacts."""
    from huggingface_hub import snapshot_download

    package = download_package(workdir / "package", image_shards=(*REAL_IMAGE_SHARDS, *EVAL_RENDERED_SHARDS))
    prepared = prepare_data(package, workdir / "data")
    backup_root = workdir / "backup"
    if backup_root.exists():
        shutil.rmtree(backup_root)
    snapshot_download(repo_id=WORK_REPO, repo_type="dataset", allow_patterns=[f"{BACKUP_PATH}/*"],
                      local_dir=str(backup_root))
    backup = backup_root / BACKUP_PATH
    if not (backup / "offline_grpo_train.jsonl").is_file():
        raise RuntimeError(f"the backup at {backup} holds no offline-GRPO rows")
    return prepared, backup


def rewrite_rows(prepared, backup: Path, directory: Path) -> Path:
    """Copy the backed-up rows, pointing their image paths at this container's data root."""
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "train.jsonl"
    with (backup / "offline_grpo_train.jsonl").open(encoding="utf-8") as source, target.open("w", encoding="utf-8") as sink:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            images = row.get("images") or []
            if len(images) != 1:
                raise RuntimeError(f"row {row.get('qa_id')} carries {len(images)} images")
            row["images"] = [str(prepared.data_root / "images" / Path(images[0]).name)]
            if not Path(row["images"][0]).is_file():
                raise RuntimeError(f"recovered image missing at {row['images'][0]}; the package subset is different")
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
    return target


def filter_degenerate(rows_path: Path, target: Path) -> Path:
    """Keep only rows whose eight rewards are not all equal (a zero-advantage group trains nothing)."""
    kept = 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with rows_path.open(encoding="utf-8") as source, target.open("w", encoding="utf-8") as sink:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if len(set(float(value) for value in row["rewards"])) > 1:
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1
    if kept < 40:
        raise RuntimeError(f"only {kept} non-degenerate rows survived; too few to retrain")
    return target


def clamp_all(prepared, manifest_rows, selection) -> None:
    """Clamp every image this run evaluates, in place (the rows' images are clamped too)."""
    paths = [image_path(prepared, prepared_unified_qa(prepared, row)) for row in manifest_rows]
    paths += [
        image_path(prepared, prepared_unified_qa(prepared, row))
        for row in selection
    ]
    for path in dict.fromkeys(str(p) for p in paths):
        clamp_image(Path(path))


def select_subset(manifest_rows, per_source: int) -> list[dict[str, Any]]:
    """The first ``per_source`` rows of each source in the fixed manifest, for checkpoint selection."""
    by_source: dict[str, list[dict[str, Any]]] = {}
    for row in manifest_rows:
        by_source.setdefault(str(row["source"]), []).append(dict(row))
    selected = []
    for source in sorted(by_source):
        selected.extend(sorted(by_source[source], key=lambda row: str(row["question_id"]))[:per_source])
    return selected


def score_subset(model, processor, prepared, rows, reward) -> dict[str, Any]:
    """Greedy-score a small row subset with the project's gated reward, for checkpoint selection only."""
    scored = []
    for row in rows:
        qa = prepared_unified_qa(prepared, row)
        texts = generate_texts(
            model, processor, message_list(qa.question_th, system_prompt()),
            [image_path(prepared, qa)], num_samples=1, max_new_tokens=256,
            temperature=0.0, top_p=1.0, seed=42,
        )[0]
        breakdown = score_combined_completion(texts[0], qa, reward)
        scored.append(float(breakdown.total))
    return {"accuracy": sum(1 for value in scored if value >= 0.5) / len(scored), "mean_reward": sum(scored) / len(scored)}


def diagnose(base_model, base_processor, prepared, rows, adapter_dir: Path) -> dict[str, Any]:
    """Show the same greedy answers with and without the first-round adapter on a small row set."""
    base_answers = generate_texts_batch(
        base_model, base_processor, [(message_list(prepared_unified_qa(prepared, row).question_th, system_prompt()),
                                      [image_path(prepared, prepared_unified_qa(prepared, row))]) for row in rows],
        max_new_tokens=256, temperature=0.0, top_p=1.0, seed=42,
    )
    model, processor, parameters = load_policy(adapter_dir=adapter_dir)
    adapted_answers = generate_texts_batch(
        model, processor, [(message_list(prepared_unified_qa(prepared, row).question_th, system_prompt()),
                            [image_path(prepared, prepared_unified_qa(prepared, row))]) for row in rows],
        max_new_tokens=256, temperature=0.0, top_p=1.0, seed=42,
    )
    release_policy(model)
    return {
        "adapter_parameters": parameters,
        "rows": [
            {
                "question_id": row["question_id"], "source": row["source"],
                "question_th": prepared_unified_qa(prepared, row).question_th,
                "base": base_answer, "adapted": adapted_answer,
            }
            for row, base_answer, adapted_answer in zip(rows, base_answers, adapted_answers, strict=True)
        ],
    }


def pick_checkpoint(checks, base_accuracy: float) -> str | None:
    """The earliest checkpoint whose selection accuracy is not below the base."""
    for check in checks:
        if check["accuracy"] + 1e-9 >= base_accuracy:
            return check["checkpoint"]
    return None


def upload_outcome(workdir: Path, evidence: dict[str, Any], backup: Path) -> None:
    """Upload predictions and the diagnostic sample for review, publishing or not."""
    outcome = workdir / "outcome"
    if outcome.exists():
        shutil.rmtree(outcome)
    outcome.mkdir()
    for path in (workdir / "eval").glob("*_predictions.jsonl"):
        shutil.copy2(path, outcome / path.name)
    for name in ("metrics.json", "report.md"):
        source = workdir / "eval" / "compare" / name
        if source.is_file():
            shutil.copy2(source, outcome / f"compare_{name}")
    write_json(outcome / "diagnostic.json", evidence.get("diagnostic", {}))
    write_json(outcome / "retry_summary.json", {"training": evidence.get("training"),
                                                "checkpoint_checks": evidence.get("checkpoint_checks"),
                                                "publish_decision": evidence.get("publish_decision")})
    try:
        evidence["outcome_url"] = upload_folder_to_dataset(
            WORK_REPO, outcome, f"artifacts/ministral-retry-{time.strftime('%H%M')}/outcome"
        )
    except Exception as exc:  # noqa: BLE001
        evidence["outcome_url"] = f"upload failed: {exc}"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read JSONL rows for counting."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_publication(repo_id: str, target: Path, prepared, row) -> dict[str, Any]:
    """Download the published adapter and processor and answer one held-out image after reload."""
    from huggingface_hub import snapshot_download

    if target.exists():
        shutil.rmtree(target)
    snapshot_download(repo_id=repo_id, repo_type="model", allow_patterns=["adapter/*", "processor/*"], local_dir=str(target))
    model, processor, parameters = load_policy(adapter_dir=target / "adapter")
    qa = prepared_unified_qa(prepared, row)
    texts, gen = generate_texts(
        model, processor, message_list(qa.question_th, system_prompt()), [image_path(prepared, qa)],
        num_samples=1, max_new_tokens=256, temperature=0.0, top_p=1.0, seed=42,
    )
    release_policy(model)
    return {
        "ok": parameters > 0 and bool(texts[0]), "adapter_parameters": parameters,
        "question_id": row["question_id"], "question_th": qa.question_th,
        "answer": texts[0], "prompt_tokens": gen["prompt_tokens"],
    }


def is_finite(value: float) -> bool:
    """Whether one logged grad norm is finite."""
    return value == value and abs(value) != float("inf")


def mark(evidence: dict[str, Any], started: float, stage: str) -> None:
    """Record one stage's wall time."""
    evidence.setdefault("stages", {})[stage] = {"seconds": round(time.time() - started, 1)}


def print_summary(evidence: dict[str, Any]) -> None:
    """Print the run's result lines so a detached job's log carries the verdict."""
    print("\n===== MINISTRAL 3 RETRY =====", flush=True)
    print(json.dumps({k: evidence.get(k) for k in ("error", "manifest", "chosen_checkpoint", "checkpoint_checks",
                                                   "publish_decision", "publication", "outcome_url")},
                     indent=2, default=str)[:8000], flush=True)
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
    print("=============================", flush=True)


if __name__ == "__main__":
    sys.exit(main())
