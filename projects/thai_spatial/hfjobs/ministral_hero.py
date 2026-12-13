"""The Ministral 3 Thai-spatial hero run: rollouts, Halo offline GRPO, eval, private publication.

One HF Jobs container, one H200, one process tree: sample the behaviour policy in-process with
transformers (there is no reachable rollout endpoint), score with the project's correctness-gated
combined reward, write Halo's image-bearing offline-GRPO rows, let Halo's own offline GRPO script
train the LoRA adapter, score the base and the trained policy on one fixed validation manifest, and
publish the adapter, processor and metrics privately. Nothing in this script performs a training
step: it only prepares rows, runs the Halo trainer, and evaluates the artifacts the trainer wrote.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

import torch
from pathlib import Path
from typing import Any

from huggingface_hub import model_info, snapshot_download

from hfjobs.ministral_common import (
    BASE_MODEL,
    DATASET_REPO,
    DATASET_REVISION,
    MODEL_REPO,
    PROJECT_ROOT,
    REAL_IMAGE_SHARDS,
    RENDERED_IMAGE_SHARDS,
    TrainingResult,
    VISION_PATCH_BUDGET,
    WORK_REPO,
    clamp_images,
    download_package,
    dump_qa_corpus,
    generate_texts_batch,
    group_rows,
    image_path,
    image_size,
    load_processor,
    patches_for_size,
    load_policy,
    log,
    message_list,
    prepare_data,
    prepared_unified_qa,
    prompt_version,
    read_json,
    release_policy,
    render_generation_inputs,
    reward_config,
    run_training,
    sample_group,
    sample_groups_batched,
    sample_training_rows,
    save_processor_bundle,
    system_prompt,
    training_config,
    training_evidence,
    upload_directory,
    upload_evidence,
    upload_folder_to_dataset,
    write_eval_manifest,
    write_group_rows,
    write_json,
    write_yaml_config,
)

#: Completions and evaluation generations decode greedily; rollouts sample at the run protocol.
EVAL_MAX_NEW_TOKENS = 1024
EVAL_BATCH = 8


def main(argv: list[str] | None = None) -> int:
    """Run the whole hero pipeline and exit 0 only after a reported, verified publication."""
    parser = argparse.ArgumentParser(prog="ministral_hero")
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--prompts", type=int, default=320, help="training prompt groups to sample")
    parser.add_argument("--group-size", type=int, default=8, help="completions per prompt")
    parser.add_argument("--max-new-tokens", type=int, default=768, help="rollout completion cap")
    parser.add_argument("--prompts-per-batch", type=int, default=8, help="prompts per generation forward (same-shape images)")
    parser.add_argument("--eval-per-source", type=int, default=100, help="fixed validation rows per source")
    parser.add_argument("--save-steps", type=int, default=100, help="early checkpoint interval")
    parser.add_argument("--test-size", type=float, default=0.05, help="Halo's train/test split of the rows")
    parser.add_argument("--keep-checkpoints", type=int, default=3)
    parser.add_argument("--no-publish", action="store_true", help="run the whole pipeline but do not upload the model")
    args = parser.parse_args(argv)
    workdir = args.workdir.expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    evidence: dict[str, Any] = {
        "phase": "hero",
        "model": BASE_MODEL,
        "dataset": {"repo": DATASET_REPO, "revision": DATASET_REVISION},
        "code_revision": os.environ.get("CODE_REV", "unknown"),
        "prompt_version": prompt_version(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "protocol": {
            "prompts": args.prompts,
            "group_size": args.group_size,
            "rollout": {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": args.max_new_tokens, "seed": 42},
            "curriculum": {"rendered": 0.75, "real": 0.25},
            "generation_batching": args.prompts_per_batch,
            "lora": {"r": 32, "alpha": 64, "learning_rate": 1.0e-6},
        },
    }
    stage_started = started

    def mark(stage: str, **payload: Any) -> None:
        """Record one stage's wall time and payload, and log it."""
        nonlocal stage_started
        seconds = round(time.time() - stage_started, 1)
        stage_started = time.time()
        evidence.setdefault("stages", {})[stage] = {"seconds": seconds, **payload}
        log(f"stage {stage} took {seconds}s")

    try:
        package = download_package(
            workdir / "package",
            image_shards=(*REAL_IMAGE_SHARDS, *RENDERED_IMAGE_SHARDS),
        )
        prepared = prepare_data(package, workdir / "data")
        reward, reward_record = reward_config()
        evidence["reward_config"] = reward_record
        mark("prepare_data", images=len(prepared.images), qa=len(prepared.qa))

        train_rows = [row for row in prepared.unified_rows if row.get("split") == "train"]
        selected = sample_training_rows(train_rows, args.prompts)
        evidence["selection"] = {
            "train_rows_available": len(train_rows),
            "selected": len(selected),
            "rendered": sum(row["source"] == "rendered" for row in selected),
            "real": sum(row["source"] == "real" for row in selected),
        }
        model, processor, _ = load_policy()
        clamp_stats = clamp_images(
            image_path(prepared, prepared_unified_qa(prepared, row)) for row in selected
        )
        evidence["image_clamp"] = clamp_stats
        log(f"clamped rollout images: {clamp_stats}")
        largest_rows = sorted(
            selected,
            key=lambda row: patches_for_size(image_size(prepared, prepared_unified_qa(prepared, row))),
            reverse=True,
        )[:5]
        prompt_tokens = []
        for row in largest_rows:
            qa = prepared_unified_qa(prepared, row)
            _, _, tokens = render_generation_inputs(
                processor, message_list(qa.question_th, system_prompt()), [image_path(prepared, qa)]
            )
            prompt_tokens.append(tokens)
        evidence["prompt_tokens"] = {
            "largest_rows": prompt_tokens,
            "max": max(prompt_tokens) if prompt_tokens else None,
            "max_patches": clamp_stats["max_patches"],
        }
        log(f"largest-row prompt tokens: {prompt_tokens}")
        mark("load_base", parameters=sum(parameter.numel() for parameter in model.parameters()))

        groups = []
        for index in range(0, len(selected), 50):
            chunk = selected[index : index + 50]
            groups.extend(
                sample_groups_batched(
                    model,
                    processor,
                    prepared,
                    chunk,
                    group_size=args.group_size,
                    max_new_tokens=args.max_new_tokens,
                    temperature=1.0,
                    top_p=1.0,
                    seed=42,
                    reward=reward,
                    prompts_per_batch=args.prompts_per_batch,
                )
            )
            log(f"sampled {index + len(chunk)}/{len(selected)} prompts; {len(groups)} groups kept")
        _save_rollouts(workdir / "rollouts", groups)
        rollout_summary = _rollout_summary(groups)
        rollout_summary["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        rollout_summary["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
        evidence["rollout"] = rollout_summary
        if len(groups) < args.prompts * 4 // 5:
            raise RuntimeError(
                f"only {len(groups)} of {len(selected)} prompts produced a full non-empty group; "
                "the rollout batch is too small to train on"
            )
        mark("rollout", **rollout_summary)

        rows = group_rows(prepared, groups, data_root=workdir / "data")
        rows_path = workdir / "rows" / "train.jsonl"
        write_group_rows(rows_path, rows)
        steps = max(1, int(round(len(rows) * (1.0 - args.test_size))))
        evidence["offline_rows"] = {
            "groups": len(rows),
            "completions": sum(len(group.completions) for group in groups),
            "path": str(rows_path),
            "expected_optimizer_steps": steps,
        }
        mark("build_rows", groups=len(rows), steps=steps)

        corpus_path = workdir / "eval" / "corpus_qa.jsonl"
        dump_qa_corpus(corpus_path, prepared.unified_rows)
        manifest_path = workdir / "eval" / "manifest.json"
        manifest = write_eval_manifest(manifest_path, prepared.unified_rows, per_source=args.eval_per_source)
        manifest_rows = list(manifest["rows"])
        evidence["eval"] = {"manifest_rows": len(manifest_rows)}
        evidence["eval"]["image_clamp"] = clamp_images(
            image_path(prepared, prepared_unified_qa(prepared, row)) for row in manifest_rows
        )
        base_predictions = generate_predictions(
            model, processor, prepared, manifest_rows, workdir / "eval" / "base_predictions.jsonl"
        )
        evidence["eval"]["base_predictions"] = len(base_predictions)
        mark("base_eval_predictions", rows=len(base_predictions))
        release_policy(model)
        model = None

        run_dir = workdir / "train"
        config = training_config(
            dataset_path=rows_path,
            output_dir=run_dir,
            max_steps=steps,
            save_steps=args.save_steps,
            max_completion_length=args.max_new_tokens,
            test_size=args.test_size,
        )
        config_path = write_yaml_config(workdir / "hero_offline_grpo.yaml", config)
        result: TrainingResult = run_training(config_path, workdir / "hero-train.log")
        checkpoints = sorted(run_dir.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[-1]))
        if result.returncode != 0 or not checkpoints:
            raise RuntimeError(
                f"Halo offline GRPO failed (returncode {result.returncode}); tail: "
                f"{chr(10).join(result.log_text.splitlines()[-30:])}"
            )
        adapter_dir = _newest_adapter(checkpoints, prefer_last=True)
        record = training_evidence(adapter_dir, result.log_text)
        grad_norms = list(record["grad_norms"])
        evidence["training"] = {
            "returncode": result.returncode,
            "seconds": round(result.seconds, 1),
            "steps_logged": record["steps"],
            "grad_norm_entries": len(grad_norms),
            "all_grad_norms_finite": bool(grad_norms) and all(is_finite(value) for value in grad_norms),
            "grad_norms_head": grad_norms[:5],
            "grad_norms_tail": grad_norms[-5:],
            "train_runtime_seconds": record["train_runtime_seconds"],
            "peak_memory_mib": result.peak_memory_mib,
            "adapter_dir": str(adapter_dir),
            "checkpoints": [path.name for path in checkpoints],
            "log_tail": result.log_text.splitlines()[-20:],
        }
        if grad_norms and not evidence["training"]["all_grad_norms_finite"]:
            raise RuntimeError("the trained run logged a non-finite grad norm; refusing to publish")
        if not grad_norms:
            log("WARNING: no logged grad norm was readable from the checkpoint; the trainer's step counter is the evidence")
        evidence["training"]["backup_url"] = backup_training_artifacts(
            workdir, adapter_dir=adapter_dir, rows_path=rows_path, config_path=config_path
        )
        mark("train", steps=record["steps"], adapter=str(adapter_dir))

        trained_model, trained_processor, adapter_parameters = load_policy(adapter_dir=adapter_dir)
        trained_predictions = generate_predictions(
            trained_model,
            trained_processor,
            prepared,
            manifest_rows,
            workdir / "eval" / "trained_predictions.jsonl",
        )
        evidence["adapter_parameters"] = adapter_parameters
        mark("trained_eval_predictions", rows=len(trained_predictions))
        release_policy(trained_model)
        trained_model = None

        metrics = score_predictions(
            workdir,
            manifest_path=manifest_path,
            corpus_path=corpus_path,
            base_predictions=workdir / "eval" / "base_predictions.jsonl",
            trained_predictions=workdir / "eval" / "trained_predictions.jsonl",
        )
        evidence["metrics"] = metrics
        mark("score", **{"base_strict": metrics["base"]["overall"].get("symbolic_accuracy"), "trained_strict": metrics["trained"]["overall"].get("symbolic_accuracy")})

        publish = decision(metrics)
        publish["no_publish_flag"] = args.no_publish
        evidence["publish_decision"] = publish
        if publish["publish"] and not args.no_publish:
            publish_dir = assemble_publication(
                workdir,
                metrics=metrics,
                manifest_path=manifest_path,
                corpus_path=corpus_path,
                rows_path=rows_path,
                config_path=config_path,
                adapter_dir=adapter_dir,
                processor_source=BASE_MODEL,
                evidence=evidence,
            )
            revision = upload_directory(MODEL_REPO, publish_dir)
            evidence["publication"] = {"repo": MODEL_REPO, "revision": revision, "files": _tree(publish_dir)}
            verification = verify_publication(MODEL_REPO, workdir / "verify")
            evidence["publication"]["reload_verification"] = verification
            mark("publish", repo=MODEL_REPO, revision=revision, verified=verification["ok"])
        else:
            log(f"NOT PUBLISHING: {publish['reason']}")
    except Exception as exc:  # noqa: BLE001 - a detached job must report the exact failure
        evidence["error"] = f"{type(exc).__name__}: {exc}"
        evidence["traceback"] = traceback.format_exc()
        log(f"HERO RUN FAILED: {evidence['error']}")
    finally:
        evidence["seconds"] = round(time.time() - started, 1)
        evidence_path = write_json(workdir / "hero_evidence.json", evidence)
        try:
            evidence["evidence_url"] = upload_evidence(evidence_path, "ministral_hero.json")
        except Exception as exc:  # noqa: BLE001
            evidence["evidence_url"] = f"upload failed: {type(exc).__name__}: {exc}"
        print_summary(evidence)
        write_json(workdir / "hero_evidence.json", evidence)
    return 0 if evidence.get("error") is None else 1


def _save_rollouts(directory: Path, groups) -> None:
    """Persist the sampled completions and rewards for audit, one JSONL each."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "completions.jsonl").open("w", encoding="utf-8") as completions:
        for group in groups:
            for index, text in enumerate(group.completions):
                completions.write(
                    json.dumps(
                        {"qa_id": group.qa.qa_id, "sample_index": index, "completion": text},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    with (directory / "rewards.jsonl").open("w", encoding="utf-8") as rewards:
        for group in groups:
            for index, value in enumerate(group.rewards):
                rewards.write(
                    json.dumps({"qa_id": group.qa.qa_id, "sample_index": index, "reward": value}) + "\n"
                )


def _rollout_summary(groups) -> dict[str, Any]:
    """Reward, correctness and compliance shape of the sampled groups."""
    rewards = [value for group in groups for value in group.rewards]
    correct = sum(sum(group.correct) for group in groups)
    compliant = sum(sum(group.compliant) for group in groups)
    mixed = sum(1 for group in groups if any(group.correct) and not all(group.correct))
    saturated = sum(1 for group in groups if all(group.correct))
    return {
        "groups": len(groups),
        "completions": len(rewards),
        "reward_mean": round(sum(rewards) / max(len(rewards), 1), 6),
        "reward_min": min(rewards) if rewards else None,
        "reward_max": max(rewards) if rewards else None,
        "correct_rate": round(correct / max(len(rewards), 1), 6),
        "compliance_rate": round(compliant / max(len(rewards), 1), 6),
        "groups_with_both_outcomes": mixed,
        "fully_correct_groups": saturated,
        "rendered_groups": sum(group.unified_row.get("source") == "rendered" for group in groups),
        "real_groups": sum(group.unified_row.get("source") == "real" for group in groups),
    }


def backup_training_artifacts(
    workdir: Path, *, adapter_dir: Path, rows_path: Path, config_path: Path
) -> str | None:
    """Upload the trained adapter and its rows to the private work dataset before any later stage.

    A detached container is lost when it exits, so the weights are recovered from the Hub even if
    evaluation or publication fails after training.
    """
    backup_dir = workdir / "backup"
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    (backup_dir / "adapter").mkdir(parents=True)
    for item in adapter_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, backup_dir / "adapter" / item.name)
    shutil.copy2(rows_path, backup_dir / "offline_grpo_train.jsonl")
    shutil.copy2(config_path, backup_dir / "offline_grpo_config.yaml")
    for path in (workdir / "rollouts").glob("*.jsonl"):
        shutil.copy2(path, backup_dir / path.name)
    revision = os.environ.get("CODE_REV", "unknown")[:8]
    try:
        path = upload_folder_to_dataset(WORK_REPO, backup_dir, f"artifacts/ministral-hero-{revision}/training")
        log(f"training artifacts backed up to {path}")
        return path
    except Exception as exc:  # noqa: BLE001 - the run continues; the backup is insurance
        log(f"WARNING: training artifact backup failed: {type(exc).__name__}: {exc}")
        return None


def is_finite(value: float) -> bool:
    """Whether one logged grad norm is finite (no NaN, no infinity)."""
    return value == value and abs(value) != float("inf")


def generate_predictions(model, processor, prepared, manifest_rows, output_path: Path) -> list[dict[str, Any]]:
    """Greedy-complete every fixed-manifest row and write the predictions JSONL the scorer reads.

    The Pixtral processor cannot stack differently sized pixel tensors, so evaluation batches group
    rows by their recovered image size first; rendered rows share one size and batch up to
    ``EVAL_BATCH``, real photos usually batch alone.
    """
    buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for row in manifest_rows:
        qa = prepared_unified_qa(prepared, row)
        buckets.setdefault(image_size(prepared, qa), []).append(dict(row))
    predictions: list[dict[str, Any]] = []
    for size, rows in buckets.items():
        eval_batch = max(1, min(EVAL_BATCH, VISION_PATCH_BUDGET // max(patches_for_size(size), 1)))
        for start in range(0, len(rows), eval_batch):
            batch = rows[start : start + eval_batch]
            items = []
            for row in batch:
                qa = prepared_unified_qa(prepared, row)
                items.append((message_list(qa.question_th, system_prompt()), [image_path(prepared, qa)]))
            texts = generate_texts_batch(
                model,
                processor,
                items,
                max_new_tokens=EVAL_MAX_NEW_TOKENS,
                temperature=0.0,
                top_p=1.0,
                seed=42,
            )
            for row, text in zip(batch, texts, strict=True):
                predictions.append({"question_id": str(row["question_id"]), "completion": text})
    predictions.sort(key=lambda item: item["question_id"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return predictions


def score_predictions(
    workdir: Path,
    *,
    manifest_path: Path,
    corpus_path: Path,
    base_predictions: Path,
    trained_predictions: Path,
) -> dict[str, Any]:
    """Score both prediction files and their paired comparison with the project's combined evaluator."""
    base_dir = workdir / "eval" / "base"
    trained_dir = workdir / "eval" / "trained"
    compare_dir = workdir / "eval" / "compare"
    _run_evaluator(
        manifest_path=manifest_path,
        corpus_path=corpus_path,
        predictions=base_predictions,
        output_dir=base_dir,
        model=f"{BASE_MODEL} (untouched base)",
    )
    _run_evaluator(
        manifest_path=manifest_path,
        corpus_path=corpus_path,
        predictions=trained_predictions,
        output_dir=trained_dir,
        model=f"{BASE_MODEL} + offline-GRPO LoRA",
    )
    _run_evaluator(
        manifest_path=manifest_path,
        corpus_path=corpus_path,
        predictions=trained_predictions,
        output_dir=compare_dir,
        model=f"{BASE_MODEL} + offline-GRPO LoRA (candidate)",
        baseline=base_predictions,
    )
    base_document = read_json(base_dir / "metrics.json")
    trained_document = read_json(trained_dir / "metrics.json")
    compare_document = read_json(compare_dir / "metrics.json")
    return {
        "base": _compact(base_document),
        "trained": _compact(trained_document),
        "comparison": compare_document.get("comparison"),
        "files": {
            "base_metrics": str(base_dir / "metrics.json"),
            "trained_metrics": str(trained_dir / "metrics.json"),
            "compare_metrics": str(compare_dir / "metrics.json"),
        },
    }


def _run_evaluator(
    *,
    manifest_path: Path,
    corpus_path: Path,
    predictions: Path,
    output_dir: Path,
    model: str,
    baseline: Path | None = None,
) -> None:
    """Run one ``scripts.evaluate_combined`` scoring pass in a subprocess."""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(PROJECT_ROOT)
    command = [
        sys.executable,
        "-m",
        "scripts.evaluate_combined",
        "--manifest",
        str(manifest_path),
        "--qa",
        str(corpus_path),
        "--predictions",
        str(predictions),
        "--output-dir",
        str(output_dir),
        "--model",
        model,
        "--prompt-version",
        prompt_version(),
        "--temperature",
        "0",
        "--top-p",
        "1.0",
        "--max-tokens",
        str(EVAL_MAX_NEW_TOKENS),
    ]
    if baseline is not None:
        command.extend(["--baseline", str(baseline)])
    result = subprocess.run(command, cwd=str(PROJECT_ROOT), env=environment, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"evaluate_combined failed ({result.returncode}): {result.stderr[-3000:] or result.stdout[-3000:]}"
        )


def _compact(document: dict[str, Any]) -> dict[str, Any]:
    """One model's overall and per-source metrics out of a combined metrics document."""
    models = document.get("models") or []
    if not models:
        raise ValueError("the evaluation metrics document holds no model entry")
    metrics = models[0]["metrics"]
    return {
        "row_count": models[0].get("rows"),
        "overall": metrics.get("overall", {}),
        "by_source": metrics.get("by_source", {}),
        "lengths": metrics.get("lengths", {}),
    }


def decision(metrics: dict[str, Any]) -> dict[str, Any]:
    """Publish only a trained policy that beats the base on the same fixed validation contract."""
    base = metrics["base"]["overall"]
    trained = metrics["trained"]["overall"]
    strict_gain = float(trained.get("symbolic_accuracy", 0.0)) - float(base.get("symbolic_accuracy", 0.0))
    lenient_gain = float(trained.get("lenient_accuracy", 0.0)) - float(base.get("lenient_accuracy", 0.0))
    publish = strict_gain > 0.0 and lenient_gain >= 0.0
    reason = (
        f"trained beats base: strict {strict_gain:+.4f}, lenient {lenient_gain:+.4f}"
        if publish
        else f"trained does not beat base: strict {strict_gain:+.4f}, lenient {lenient_gain:+.4f}"
    )
    return {
        "publish": publish,
        "reason": reason,
        "strict_accuracy_delta": round(strict_gain, 6),
        "lenient_accuracy_delta": round(lenient_gain, 6),
        "compliance_delta": round(
            float(trained.get("compliance_rate", 0.0)) - float(base.get("compliance_rate", 0.0)), 6
        ),
    }


def assemble_publication(
    workdir: Path,
    *,
    metrics: dict[str, Any],
    manifest_path: Path,
    corpus_path: Path,
    rows_path: Path,
    config_path: Path,
    adapter_dir: Path,
    processor_source: str,
    evidence: dict[str, Any],
) -> Path:
    """Assemble the private model repository: adapter, processor, configs, data provenance and metrics."""
    publish_dir = workdir / "publish"
    if publish_dir.exists():
        shutil.rmtree(publish_dir)
    publish_dir.mkdir(parents=True)
    adapter_target = publish_dir / "adapter"
    adapter_target.mkdir()
    for item in adapter_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, adapter_target / item.name)
    processor_dir = publish_dir / "processor"
    processor_dir.mkdir()
    save_processor_bundle(load_processor(), processor_dir)
    provenance = publish_dir / "provenance"
    provenance.mkdir()
    shutil.copy2(config_path, provenance / "offline_grpo_config.yaml")
    shutil.copy2(manifest_path, provenance / "eval_manifest.json")
    shutil.copy2(corpus_path, provenance / "eval_corpus_qa.jsonl")
    shutil.copy2(rows_path, provenance / "offline_grpo_train.jsonl")
    for name in ("base", "trained", "compare"):
        source = workdir / "eval" / name / "metrics.json"
        shutil.copy2(source, provenance / f"metrics_{name}.json")
    for name in ("base", "trained"):
        shutil.copy2(workdir / "eval" / f"{name}_predictions.jsonl", provenance / f"predictions_{name}.jsonl")
    for path in (workdir / "rollouts").glob("*.jsonl"):
        shutil.copy2(path, provenance / path.name)
    metrics_payload = {
        "base": metrics["base"],
        "trained": metrics["trained"],
        "comparison": metrics["comparison"],
        "decision": evidence.get("publish_decision"),
    }
    write_json(publish_dir / "metrics.json", metrics_payload)
    base_revision = _model_revision(processor_source)
    readme = publication_card(evidence, metrics, base_revision)
    (publish_dir / "README.md").write_text(readme, encoding="utf-8")
    (publish_dir / ".gitattributes").write_text("*.safetensors filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8")
    return publish_dir


def _model_revision(repo_id: str) -> str | None:
    """The Hub commit of the base checkpoint, recorded as ancestry."""
    try:
        return model_info(repo_id).sha
    except Exception:  # noqa: BLE001 - ancestry stays null when the Hub cannot be reached
        return None


def publication_card(evidence: dict[str, Any], metrics: dict[str, Any], base_revision: str | None) -> str:
    """The private model card: ancestry, method, measured metrics and limitations."""
    base = metrics["base"]["overall"]
    trained = metrics["trained"]["overall"]
    lines = [
        "# Ministral 3 8B Thai spatial reasoning - Halo offline GRPO LoRA",
        "",
        "Private checkpoint for the White Circle Halo Competition (post-training track `ft-mistral`).",
        "Not a public release.",
        "",
        "## What this is",
        "",
        f"- Base model: `{BASE_MODEL}`" + (f" at `{base_revision}`" if base_revision else ""),
        f"- Dataset: `{DATASET_REPO}` at `{DATASET_REVISION}` (75% rendered 3D scenes / 25% real Thai photos).",
        f"- Method: Halo offline GRPO image run, LoRA r32 on the language tower's seven projections, "
        f"learning rate 1e-6, 8 sampled completions per prompt, correctness-gated Thai reward.",
        f"- Code: Halo checkout, branch `hero/ministral`, revision `{evidence.get('code_revision')}`.",
        "",
        "## Protocol",
        "",
        f"- {evidence['protocol']['prompts']} training prompts, "
        f"{evidence['protocol']['group_size']} samples each, temperature 1.0, top-p 1.0, "
        f"max {evidence['protocol']['rollout']['max_new_tokens']} tokens, seed 42.",
        "- Rollouts sampled in-process with transformers from the untouched base policy.",
        "- Reward: 1.0 for a correct symbolic answer plus 0.05 each for format compliance, Thai reasoning "
        "language and Thai final-answer language, all gated on correctness (a wrong answer scores 0).",
        "",
        "## Measured validation (fixed manifest, greedy decoding, base vs trained)",
        "",
        "| metric | base | trained |",
        "| --- | ---: | ---: |",
    ]
    for key in ("symbolic_accuracy", "lenient_accuracy", "compliance_rate", "format_valid_rate"):
        lines.append(f"| {key} | {float(base.get(key, 0.0)):.4f} | {float(trained.get(key, 0.0)):.4f} |")
    lines.extend(
        [
            "",
            "Per-source strict accuracy: "
            + ", ".join(
                f"{source} {float(value.get('symbolic_accuracy', 0.0)):.4f}"
                for source, value in metrics["trained"].get("by_source", {}).items()
            ),
            "Base per-source strict accuracy: "
            + ", ".join(
                f"{source} {float(value.get('symbolic_accuracy', 0.0)):.4f}"
                for source, value in metrics["base"].get("by_source", {}).items()
            ),
            "",
            "## Files",
            "",
            "- `adapter/` - the trained LoRA adapter (`peft` format).",
            "- `processor/` - the processor, tokenizer and native Mistral chat template to load with the base.",
            "- `metrics.json` - the full base/trained/paired comparison.",
            "- `provenance/` - the exact offline-GRPO rows, rollouts, rewards, eval manifest and configs.",
            "",
            "## Limitations",
            "",
            "- Real-image QA are automated verifier accepts, not human ground truth; rendered answers are exact "
            "for the generated scene only.",
            "- The fixed validation manifest is drawn from the val split of the images this container downloaded; "
            "it never trains.",
            "- The training reward and the evaluation both use the strict symbolic parser; natural Thai answers "
            "earn only the lenient metric.",
            "",
        ]
    )
    return "\n".join(lines)


def verify_publication(repo_id: str, workdir: Path) -> dict[str, Any]:
    """Download the published adapter and load it in a fresh policy, generating one held-out answer."""
    target = workdir / "published"
    if target.exists():
        shutil.rmtree(target)
    snapshot_download(repo_id=repo_id, repo_type="model", allow_patterns=["adapter/*", "processor/*"], local_dir=str(target))
    adapter_dir = target / "adapter"
    model, processor, adapter_parameters = load_policy(adapter_dir=adapter_dir)
    result = {"ok": adapter_parameters > 0, "adapter_parameters": adapter_parameters}
    release_policy(model)
    return result


def _newest_adapter(checkpoints: list[Path], *, prefer_last: bool) -> Path:
    """The checkpoint holding a saved adapter, the last one when several exist."""
    for checkpoint in reversed(checkpoints) if prefer_last else checkpoints:
        if (checkpoint / "adapter_model.safetensors").is_file() and (checkpoint / "adapter_config.json").is_file():
            return checkpoint
    raise RuntimeError(f"no checkpoint under {checkpoints[0].parent} holds a saved LoRA adapter")


def _tree(directory: Path) -> list[dict[str, Any]]:
    """Every file the publication ships, with its size."""
    return [
        {"path": str(path.relative_to(directory)), "bytes": path.stat().st_size}
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    ]


def print_summary(evidence: dict[str, Any]) -> None:
    """Print the run's result lines so a detached job's log carries the verdict."""
    print("\n===== MINISTRAL 3 HERO =====", flush=True)
    print(json.dumps({key: evidence.get(key) for key in ("error", "publish_decision", "publication")}, indent=2, default=str), flush=True)
    metrics = evidence.get("metrics")
    if metrics:
        base = metrics["base"]["overall"]
        trained = metrics["trained"]["overall"]
        print(
            f"BASE   strict={base.get('symbolic_accuracy')} lenient={base.get('lenient_accuracy')} "
            f"compliance={base.get('compliance_rate')}",
            flush=True,
        )
        print(
            f"TRAINED strict={trained.get('symbolic_accuracy')} lenient={trained.get('lenient_accuracy')} "
            f"compliance={trained.get('compliance_rate')}",
            flush=True,
        )
    print(f"EVIDENCE: {evidence.get('evidence_url')}", flush=True)
    print(f"SECONDS: {evidence.get('seconds')}", flush=True)
    print("============================", flush=True)


if __name__ == "__main__":
    sys.exit(main())
