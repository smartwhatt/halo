"""Bounded Ministral 3 recovery: real-heavy mix, filtered groups, low LR, KL anchor, early checkpoints.

The first hero round (one pass, 304 steps, LR 1e-6, no KL) collapsed the real-image slice
0.49 -> 0.16. The GRPO exposure audit traced the collapse to signal starvation and dilution: 42.5 %
of rows carried zero advantage, only 80/320 groups were real photos, and the rank advantage put a
lone success at +1.53 against -0.157 for the seven failures. This driver retrains the untouched base
on the same cached rollout rows under a conservative recipe: non-degenerate groups only, every kept
group having at least one compliant correct completion, a real-heavy 50/50-60/40 mix of real and
rendered relative-position groups, LR 2e-7, at most 120 steps, `kl_beta` 0.02 against the PEFT
adapters-off base, and checkpoints every 30 steps. It reuses the fixed 200-row mixed evaluation
manifest and the untouched base's predictions, picks the earliest checkpoint that is not below the
base on a 40-row clean subset, then evaluates that checkpoint on the full contract. Nothing is
published; every artifact goes to the private work dataset.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download

from hfjobs.ministral_common import (
    BASE_MODEL,
    DATASET_REPO,
    DATASET_REVISION,
    REAL_IMAGE_SHARDS,
    WORK_REPO,
    clamp_images,
    download_package,
    dump_qa_corpus,
    image_path,
    load_policy,
    log,
    prepare_data,
    read_json,
    release_policy,
    run_training,
    training_config,
    training_evidence,
    upload_evidence,
    upload_folder_to_dataset,
    write_eval_manifest,
    write_json,
    write_yaml_config,
)
from hfjobs.ministral_diagnose import (
    EVAL_RENDERED_SHARDS,
    TRAIN_RENDERED_SHARDS,
    compact_paired,
    completion_text,
    eval_manifest_corpus,
    paired_classification,
)
from hfjobs.ministral_hero import _compact, _run_evaluator, generate_predictions
from hfjobs.ministral_retrain import (
    RETRY_LR,
    clamp_all,
    is_finite,
    pick_checkpoint,
    read_jsonl,
    rewrite_rows,
    select_subset,
)
from thai_spatial.evaluation.combined import _correctness, _STRICT_EXTRACTION
from thai_spatial.rewards.extraction import extract_final_answer

#: The first round's backed-up artifacts in the private work dataset.
BACKUP_PATH = "artifacts/ministral-hero-87ac465b/training"

#: Optimizer budget for the bounded recovery: one pass over the kept groups, at most this many steps.
RECOVERY_STEPS = 120

#: Checkpoints are read at these steps; the earliest one not below the base is the candidate.
RECOVERY_SAVE_STEPS = 30

#: KL anchor to the PEFT adapters-off base, inside the lead's 0.02-0.05 band.
RECOVERY_KL_BETA = 0.02

#: Real groups always kept; rendered groups fill the rest up to ``REAL_GROUPS + RENDERED_GROUPS``.
REAL_GROUPS = 68
RENDERED_GROUPS = 52

#: Clean subset used to pick a checkpoint: this many rows per source off the fixed manifest.
SELECTION_PER_SOURCE = 30

#: Appended to every evidence record so a reader knows which code produced it.
STATE_NAME = "recover_evidence.json"


def main(argv: list[str] | None = None) -> int:
    """Run the filtered, KL-anchored recovery and upload its evidence; never publishes."""
    parser = argparse.ArgumentParser(prog="ministral_recover")
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--eval-per-source", type=int, default=100)
    parser.add_argument("--diagnose-rev", default=None, help="code revision of the diagnosis job's outcome")
    parser.add_argument("--steps", type=int, default=RECOVERY_STEPS)
    parser.add_argument("--learning-rate", type=float, default=RETRY_LR)
    parser.add_argument("--kl-beta", type=float, default=RECOVERY_KL_BETA)
    args = parser.parse_args(argv)
    workdir = args.workdir.expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    evidence: dict[str, Any] = {
        "phase": "recover",
        "model": BASE_MODEL,
        "dataset": {"repo": DATASET_REPO, "revision": DATASET_REVISION},
        "recipe": {
            "learning_rate": args.learning_rate,
            "max_steps": args.steps,
            "kl_beta": args.kl_beta,
            "save_steps": RECOVERY_SAVE_STEPS,
            "drop_degenerate_groups": True,
            "quality_filter": "at least one correct and compliant completion per group",
            "mix": {"real_groups": REAL_GROUPS, "rendered_groups": RENDERED_GROUPS},
            "test_size": 0.05,
            "gradient_accumulation_steps": 8,
        },
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }

    def mark(stage: str, **payload: Any) -> None:
        evidence.setdefault("stages", {})[stage] = {"seconds": round(time.time() - started, 1), **payload}
        log(f"stage {stage} took {evidence['stages'][stage]['seconds']}s")

    try:
        prepared, backup = prepare_run(workdir)
        rows_path = rewrite_rows(prepared, backup, workdir / "rows")
        rows = read_jsonl(rows_path)
        selected, selection_record = select_groups(prepared, rows, seed=42)
        qa_by_id = {record.qa_id: record for record in prepared.qa}
        clamp_stats = clamp_images(image_path(prepared, qa_by_id[row["qa_id"]]) for row in selected)
        selection_record["image_clamp"] = clamp_stats
        selected_path = write_selected_rows(workdir / "rows" / "train_selected.jsonl", selected)
        evidence["selection"] = selection_record
        evidence["selected_path"] = str(selected_path)
        mark("prepare", groups=len(selected))

        eval_rows = eval_manifest_corpus(prepared)
        evidence["eval_corpus_rows"] = len(eval_rows)
        corpus_path = workdir / "eval" / "corpus_qa.jsonl"
        dump_qa_corpus(corpus_path, eval_rows)
        manifest_path = workdir / "eval" / "manifest.json"
        manifest = write_eval_manifest(manifest_path, eval_rows, per_source=args.eval_per_source)
        manifest_rows = list(manifest["rows"])
        evidence["manifest"] = {
            "rows": len(manifest_rows),
            "realized": dict(Counter(str(row["source"]) for row in manifest_rows)),
        }
        selection = select_subset(manifest_rows, SELECTION_PER_SOURCE)
        clamp_all(prepared, manifest_rows, selection)
        evidence["selection_rows"] = len(selection)
        mark("manifest", rows=len(manifest_rows))

        # ---- the untouched base's predictions: reuse the diagnosis run's, else regenerate ----
        base_predictions_path = workdir / "eval" / "base_predictions.jsonl"
        base_metrics = download_diagnose_base(args.diagnose_rev, workdir, manifest_rows, evidence)
        if base_metrics is None:
            policy, processor, _ = load_policy()
            generate_predictions(policy, processor, prepared, manifest_rows, base_predictions_path)
            release_policy(policy)
            policy = None
            base_dir = workdir / "eval" / "base"
            _run_evaluator(
                manifest_path=manifest_path,
                corpus_path=corpus_path,
                predictions=base_predictions_path,
                output_dir=base_dir,
                model=f"{BASE_MODEL} (untouched base)",
            )
            base_metrics = _compact(read_json(base_dir / "metrics.json"))
            evidence["base_predictions"] = "regenerated"
        evidence["base_metrics"] = base_metrics
        mark("base_predictions", reused=base_metrics is not None)

        config = recovery_config(
            dataset_path=selected_path,
            output_dir=workdir / "train",
            max_steps=args.steps,
            save_steps=RECOVERY_SAVE_STEPS,
            learning_rate=args.learning_rate,
            kl_beta=args.kl_beta,
        )
        config_path = write_yaml_config(workdir / "recover_offline_grpo.yaml", config)

        # ---- 2-step gate: the KL reference path must load and score, at bounded memory ----
        gate_path = workdir / "gate" / "gate_offline_grpo.yaml"
        gate_config = dict(config)
        gate_config.update({"max_steps": 2, "save_steps": 2, "output_dir": str(workdir / "gate" / "train")})
        write_yaml_config(gate_path, gate_config)
        gate = run_gate(gate_path, workdir / "gate")
        evidence["gate"] = gate
        mark("gate", seconds=gate["seconds"], kl_reference=gate["kl_reference_seen"])
        if gate["returncode"] != 0:
            log(f"the KL gate failed; falling back to kl_beta=0: {gate['log_tail']}")
            config["kl_beta"] = 0.0
            config_path = write_yaml_config(workdir / "recover_offline_grpo.yaml", config)
            gate_config = dict(config)
            gate_config.update({"max_steps": 2, "save_steps": 2, "output_dir": str(workdir / "gate" / "train")})
            write_yaml_config(gate_path, gate_config)
            gate = run_gate(gate_path, workdir / "gate")
            evidence["gate_fallback"] = {"kl_beta": 0.0, **gate}
            mark("gate_fallback", seconds=gate["seconds"])
            if gate["returncode"] != 0:
                raise RuntimeError(
                    f"the no-KL fallback gate also failed (returncode {gate['returncode']}); "
                    f"tail: {gate['log_tail']}"
                )
        elif not gate["kl_reference_seen"]:
            log("WARNING: the gate did not log a KL/reference metric; the main run keeps kl_beta as configured")

        # ---- the bounded pass -------------------------------------------------------------
        result = run_training(config_path, workdir / "recover-train.log")
        checkpoints = sorted((workdir / "train").glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[-1]))
        if result.returncode != 0 or not checkpoints:
            raise RuntimeError(
                f"the recovery trainer failed (returncode {result.returncode}); tail: "
                f"{chr(10).join(result.log_text.splitlines()[-30:])}"
            )
        record = training_evidence(checkpoints[-1], result.log_text)
        grad_norms = record["grad_norms"]
        evidence["training"] = {
            "returncode": result.returncode,
            "seconds": round(result.seconds, 1),
            "steps_logged": record["steps"],
            "grad_norm_entries": len(grad_norms),
            "all_grad_norms_finite": bool(grad_norms) and all(is_finite(value) for value in grad_norms),
            "grad_norms_head": grad_norms[:5],
            "grad_norms_tail": grad_norms[-5:],
            "peak_memory_mib": result.peak_memory_mib,
            "checkpoints": [path.name for path in checkpoints],
            "train_loss_head": [entry.get("loss") for entry in training_evidence_entries(checkpoints[-1])][:5],
        }
        if not evidence["training"]["all_grad_norms_finite"]:
            raise RuntimeError("the recovery run logged a non-finite grad norm")
        evidence["training"]["checkpoint_logs"] = checkpoint_log_summary(checkpoints[-1])
        mark("train", steps=record["steps"], adapter=str(checkpoints[-1]))

        # ---- pick the earliest checkpoint not below the untouched base on the clean subset --
        base_matches = {item["question_id"]: item["completion"] for item in read_jsonl(base_predictions_path)}
        manifest_by_id = {str(row["question_id"]): row for row in manifest_rows}
        checks = []
        for checkpoint in checkpoints:
            if int(checkpoint.name.split("-")[-1]) not in CHECKPOINTS_TO_CHECK_hit(args.steps):
                continue
            model, own_processor, parameters = load_policy(adapter_dir=checkpoint)
            prediction_path = workdir / "eval" / f"selection_{checkpoint.name}.jsonl"
            generate_predictions(model, own_processor, prepared, selection, prediction_path)
            release_policy(model)
            check = score_selection(prediction_path, selection, manifest_by_id, base_matches)
            checks.append(
                {
                    "checkpoint": checkpoint.name,
                    "adapter_parameters": parameters,
                    "accuracy": check["overall_accuracy"],
                    **check,
                }
            )
            log(f"checkpoint {checkpoint.name}: {json.dumps(check)}")
        if not checks:
            raise RuntimeError("no checkpoint was read for selection")
        base_check = next(check for check in checks)
        evidence["checkpoint_checks"] = {"base": base_check["base"], "checks": checks}
        chosen = pick_checkpoint(checks, base_check["base"]["overall_accuracy"])
        evidence["chosen_checkpoint"] = chosen
        mark("checkpoint_selection")

        # ---- full contract: the chosen checkpoint on the fixed 200-row manifest -----------
        trained_predictions_path = workdir / "eval" / "trained_predictions.jsonl"
        if chosen is not None:
            model, own_processor, _ = load_policy(adapter_dir=workdir / "train" / chosen)
            generate_predictions(model, own_processor, prepared, manifest_rows, trained_predictions_path)
            release_policy(model)
            trained_dir = workdir / "eval" / "trained"
            _run_evaluator(
                manifest_path=manifest_path,
                corpus_path=corpus_path,
                predictions=trained_predictions_path,
                output_dir=trained_dir,
                model=f"{BASE_MODEL} + recovery adapter {chosen}",
            )
            trained_metrics = _compact(read_json(trained_dir / "metrics.json"))
            base_compact = evidence.get("base_metrics") or _compact(read_json(workdir / "eval" / "base" / "metrics.json"))
            evidence["metrics"] = {"base": base_compact, "trained": trained_metrics}
            evidence["paired"] = compact_paired(
                paired_classification(
                    manifest_path=manifest_path,
                    base_predictions=base_predictions_path,
                    trained_predictions=trained_predictions_path,
                )
            )
            evidence["semantic"] = semantic_rescore(
                manifest_rows, base_predictions_path, trained_predictions_path
            )
            mark("final_score")
        else:
            log("no checkpoint reached the untouched base on the selection subset; skipping the full evaluation")
            evidence["metrics"] = None

        # ---- upload every artifact under a private path ----------------------------------
        outcome = workdir / "outcome"
        if outcome.exists():
            shutil.rmtree(outcome)
        outcome.mkdir()
        for name in ("recover_offline_grpo.yaml", "recover-train.log"):
            source = workdir / name
            if source.is_file():
                shutil.copy2(source, outcome / name)
        for path in (workdir / "eval").glob("*.jsonl"):
            shutil.copy2(path, outcome / path.name)
        for name in ("parity.json", "paired.json"):
            source = workdir / name
            if source.is_file():
                shutil.copy2(source, outcome / name)
        if trained_predictions_path.is_file():
            shutil.copy2(trained_predictions_path, outcome / "trained_predictions.jsonl")
            source_metrics = workdir / "eval" / "trained" / "metrics.json"
            if source_metrics.is_file():
                shutil.copy2(source_metrics, outcome / "metrics_trained.json")
        write_json(outcome / "selection.json", selection_record)
        adapter_target = outcome / "chosen_adapter"
        chosen_dir = workdir / "train" / chosen if chosen is not None else None
        if chosen_dir is not None:
            adapter_target.mkdir()
            for item in chosen_dir.iterdir():
                if item.is_file():
                    shutil.copy2(item, adapter_target / item.name)
        revision = __import__("os").environ.get("CODE_REV", "unknown")[:8]
        evidence["outcome_url"] = upload_folder_to_dataset(
            WORK_REPO, outcome, f"artifacts/ministral-recover-{revision}/outcome"
        )
        mark("upload")
    except Exception as exc:  # noqa: BLE001 - a detached job must report the exact failure
        evidence["error"] = f"{type(exc).__name__}: {exc}"
        evidence["traceback"] = traceback.format_exc()
        log(f"RECOVERY FAILED: {evidence['error']}")
    finally:
        evidence["seconds"] = round(time.time() - started, 1)
        evidence_path = write_json(workdir / STATE_NAME, evidence)
        try:
            evidence["evidence_url"] = upload_evidence(evidence_path, "ministral_recover.json")
        except Exception as exc:  # noqa: BLE001
            evidence["evidence_url"] = f"upload failed: {type(exc).__name__}: {exc}"
        print_summary(evidence)
        write_json(workdir / STATE_NAME, evidence)
    return 0 if evidence.get("error") is None else 1


def semantic_rescore(manifest_rows, base_predictions: Path, trained_predictions: Path) -> dict[str, Any]:
    """Accuracy under the project's semantic answer policy beside the strict one.

    The first-round collapse is an answer-block format drift (a semantically right relation phrase
    instead of a bare direction), so the same predictions are scored once more with
    ``match_answer(matching="semantic")`` on the real rows; the rendered slice keeps its comparator.
    """
    from thai_spatial.evaluation.combined import _label_aliases, _real_gold, _rendered_matches, _symbolic_surfaces
    from thai_spatial.rewards.answer_matching import match_answer

    base = {item["question_id"]: item["completion"] for item in read_jsonl(base_predictions)}
    trained = {item["question_id"]: item["completion"] for item in read_jsonl(trained_predictions)}
    counts: dict[str, dict[str, list[int]]] = {
        "base": {"overall": [0, 0], "real": [0, 0], "rendered": [0, 0]},
        "trained": {"overall": [0, 0], "real": [0, 0], "rendered": [0, 0]},
    }
    styles = {"base": Counter(), "trained": Counter()}

    class _Question:
        pass

    for row in manifest_rows:
        question_id = str(row["question_id"])
        source = "rendered" if str(row["source"]) == "rendered" else "real"
        for name, predictions in (("base", base), ("trained", trained)):
            completion = predictions.get(question_id, "")
            strict = extract_final_answer(completion, _STRICT_EXTRACTION)
            if source == "rendered":
                correct = bool(_rendered_matches(row, completion))
            else:
                correct = False
                if strict.compliant and strict.text is not None:
                    gold = _real_gold(row)
                    surfaces = _symbolic_surfaces(row)
                    question = _Question()
                    question.answer_symbolic = gold
                    question.question_th = str(row.get("question_th") or "")
                    question.answer_aliases_th = []
                    question.answer_th = str(row.get("answer_th") or "")
                    match = match_answer(
                        strict.text,
                        question,
                        alias_lookup=_label_aliases(row, gold, surfaces),
                        symbolic_surfaces=surfaces,
                        matching="semantic",
                    )
                    correct = bool(match.correct)
            for key in ("overall", source):
                counts[name][key][1] += 1
                counts[name][key][0] += int(correct)
            block = strict.text if strict.text is not None else ""
            if source == "real":
                styles[name][answer_style(block)] += 1
    return {
        "accuracy": {
            name: {key: round(values[0] / max(values[1], 1), 4) for key, values in groups.items()}
            for name, groups in counts.items()
        },
        "real_answer_styles": {name: dict(counter) for name, counter in styles.items()},
    }


def answer_style(block: str) -> str:
    """A coarse classification of a real-row answer block: bare direction vs relation phrase."""
    if not block:
        return "no_block"
    if "->" in block:
        return "arrow"
    if "อยู่" in block or "ของ" in block or len(block) > 18:
        return "relation_phrase"
    return "bare_or_short"


def download_backup(target: Path) -> Path:
    """Download the first round's backed-up rows, config and adapter from the private work dataset."""
    if target.exists():
        shutil.rmtree(target)
    snapshot_download(
        repo_id=WORK_REPO,
        repo_type="dataset",
        allow_patterns=[f"{BACKUP_PATH}/*"],
        local_dir=str(target),
    )
    backup = target / BACKUP_PATH
    if not (backup / "offline_grpo_train.jsonl").is_file():
        raise RuntimeError(f"the backup at {backup} holds no offline-GRPO rows")
    return backup


def prepare_run(workdir: Path):
    """Download the package shards the recovery needs and recover the native records.

    The union covers the evaluation shards the first fair manifest froze and the training shards the
    cached rollout rows' images live in.
    """
    package = download_package(
        workdir / "package",
        image_shards=(*REAL_IMAGE_SHARDS, *EVAL_RENDERED_SHARDS, *TRAIN_RENDERED_SHARDS),
    )
    prepared = prepare_data(package, workdir / "data")
    backup = download_backup(workdir / "backup")
    return prepared, backup


def select_groups(
    prepared, rows: list[dict[str, Any]], *, seed: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep non-degenerate groups with a compliant correct completion, then a real-heavy mix.

    Real groups are all kept (the collapse is on the real slice); rendered groups are sampled with a
    fixed seed up to the recipe's count, proportionally by task type, dropping the rendered multi-hop
    groups whose recovered gold lost its required entities (their reward can never fire).
    """
    qa_by_id = {record.qa_id: record for record in prepared.qa}
    kept: list[tuple[dict[str, Any], Any]] = []
    rejected: Counter[str] = Counter()
    for row in rows:
        qa = qa_by_id.get(row["qa_id"])
        if qa is None:
            rejected["no_qa_record"] += 1
            continue
        rewards = [float(value) for value in row["rewards"]]
        if len(set(rewards)) <= 1:
            rejected["degenerate"] += 1
            continue
        correct = [index for index, reward in enumerate(rewards) if reward > 0.0]
        if not correct:
            rejected["no_correct"] += 1
            continue
        if not all(compliant(completion_text(row["completions"][index])) for index in correct):
            rejected["correct_but_noncompliant"] += 1
            continue
        if qa.domain.value == "rendered" and qa.task_type.value == "multi_hop":
            rejected["rendered_multi_hop_without_entities"] += 1
            continue
        kept.append((row, qa))
    real = [(row, qa) for row, qa in kept if qa.domain.value != "rendered"]
    rendered = [(row, qa) for row, qa in kept if qa.domain.value == "rendered"]
    real.sort(key=lambda pair: pair[1].qa_id)
    rendered.sort(key=lambda pair: (pair[1].task_type.value, pair[1].qa_id))
    real_selected = real[:REAL_GROUPS]
    rendered_selected = sample_rendered(rendered, RENDERED_GROUPS, seed=seed)
    selected = real_selected + rendered_selected
    selected.sort(key=lambda pair: pair[1].qa_id)
    record = {
        "rejected": dict(rejected),
        "real_available": len(real),
        "rendered_available": len(rendered),
        "real_selected": len(real_selected),
        "rendered_selected": len(rendered_selected),
        "groups": len(selected),
        "completion_rows": sum(len(row["completions"]) for row, _ in selected),
        "by_source": dict(Counter("real" if qa.domain.value != "rendered" else "rendered" for _, qa in selected)),
        "by_task": dict(
            Counter(f"{'real' if qa.domain.value != 'rendered' else 'rendered'}|{qa.task_type.value}" for _, qa in selected)
        ),
        "reward_mean": round(sum(float(v) for row, _ in selected for v in row["rewards"]) / max(
            sum(len(row["completions"]) for row, _ in selected), 1
        ), 4),
    }
    return [row for row, _ in selected], record


def sample_rendered(
    pool: list[tuple[dict[str, Any], Any]], count: int, *, seed: int
) -> list[tuple[dict[str, Any], Any]]:
    """Sample rendered groups proportionally by task type, deterministically under ``seed``."""
    if count >= len(pool):
        return list(pool)
    by_task: dict[str, list[tuple[dict[str, Any], Any]]] = {}
    for pair in pool:
        by_task.setdefault(pair[1].task_type.value, []).append(pair)
    rng = random.Random(seed)
    tasks = sorted(by_task)
    total = len(pool)
    quotas = {task: max(1, round(count * len(by_task[task]) / total)) for task in tasks}
    while sum(quotas.values()) > count:
        task = max(quotas, key=lambda name: quotas[name])
        if quotas[task] > 1:
            quotas[task] -= 1
        else:
            break
    while sum(quotas.values()) < count:
        task = max(tasks, key=lambda name: len(by_task[name]) - quotas[name])
        quotas[task] += 1
    selected: list[tuple[dict[str, Any], Any]] = []
    for task in tasks:
        candidates = by_task[task]
        take = min(quotas[task], len(candidates))
        selected.extend(rng.sample(candidates, take))
    selected.sort(key=lambda pair: pair[1].qa_id)
    return selected[:count]


def compliant(completion: str) -> bool:
    """Whether the completion carries exactly one well-formed final-answer block."""
    return extract_final_answer(completion, _STRICT_EXTRACTION).compliant


def write_selected_rows(path: Path, rows: list[dict[str, Any]]) -> Path:
    """Write the kept groups as a JSONL the trainer reads, with a stable key order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def recovery_config(
    *,
    dataset_path: Path,
    output_dir: Path,
    max_steps: int,
    save_steps: int,
    learning_rate: float,
    kl_beta: float,
) -> dict[str, Any]:
    """The recovery run's offline-GRPO configuration: the shared image recipe plus the bounded knobs."""
    config = training_config(
        dataset_path=dataset_path,
        output_dir=output_dir,
        max_steps=max_steps,
        save_steps=save_steps,
        max_completion_length=768,
        learning_rate=learning_rate,
        test_size=0.05,
    )
    config.update(
        {
            "kl_beta": kl_beta,
            "drop_degenerate_groups": True,
            "save_total_limit": 4,
            "learning_rate": learning_rate,
            "warmup_steps": max(1, max_steps // 10),
        }
    )
    return config


def run_gate(config_path: Path, gate_dir: Path) -> dict[str, Any]:
    """Run two optimizer steps and report whether the KL reference scored and memory stayed bounded."""
    result = run_training(config_path, gate_dir / "gate-train.log")
    checkpoints = sorted((gate_dir / "train").glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[-1]))
    record = training_evidence(checkpoints[-1], result.log_text) if checkpoints else {"grad_norms": [], "steps": 0}
    history = []
    if checkpoints:
        trainer_state = read_json(checkpoints[-1] / "trainer_state.json")
        history = trainer_state.get("log_history") or []
    kl_keys = sorted({key for entry in history for key in entry if "kl" in key or "ref_logps" in key})
    return {
        "returncode": result.returncode,
        "seconds": round(result.seconds, 1),
        "steps_logged": record["steps"],
        "grad_norms": record["grad_norms"],
        "all_grad_norms_finite": bool(record["grad_norms"]) and all(is_finite(v) for v in record["grad_norms"]),
        "kl_reference_seen": bool(kl_keys),
        "kl_keys": kl_keys,
        "lrs": [entry.get("learning_rate") for entry in history],
        "peak_memory_mib": result.peak_memory_mib,
        "log_tail": result.log_text.splitlines()[-8:],
    }


def score_selection(
    predictions: Path,
    selection: list[dict[str, Any]],
    manifest_by_id: dict[str, dict[str, Any]],
    base_matches: dict[str, str],
) -> dict[str, Any]:
    """Compare one checkpoint's selection predictions with the base's on the same rows."""
    predicted = {item["question_id"]: item["completion"] for item in read_jsonl(predictions)}
    counts = Counter()
    base_counts = Counter()
    for row in selection:
        question_id = str(row["question_id"])
        gold = manifest_by_id[question_id]
        source = str(row.get("source"))
        counts[source] += correct(gold, predicted.get(question_id, ""))
        counts["overall"] += correct(gold, predicted.get(question_id, ""))
        base_counts[source] += correct(gold, base_matches.get(question_id, ""))
        base_counts["overall"] += correct(gold, base_matches.get(question_id, ""))
    total = len(selection)
    real = sum(1 for row in selection if str(row.get("source")) == "real")
    rendered = total - real
    return {
        "overall_accuracy": round(counts["overall"] / total, 4),
        "real_accuracy": round(counts["real"] / max(real, 1), 4),
        "rendered_accuracy": round(counts["rendered"] / max(rendered, 1), 4),
        "base": {
            "overall_accuracy": round(base_counts["overall"] / total, 4),
            "real_accuracy": round(base_counts["real"] / max(real, 1), 4),
            "rendered_accuracy": round(base_counts["rendered"] / max(rendered, 1), 4),
        },
    }


def correct(manifest_row: dict[str, Any], completion: str) -> bool:
    """The project's strict correctness for one manifest row and one completion."""
    strict, _ = _correctness(manifest_row, completion, extract_final_answer(completion, _STRICT_EXTRACTION))
    return bool(strict)


def download_diagnose_base(
    diagnose_rev: str | None,
    workdir: Path,
    manifest_rows: list[dict[str, Any]],
    evidence: dict[str, Any],
) -> dict[str, Any] | None:
    """The diagnosis run's base predictions and metrics, when its manifest matches this run's.

    Returns the compact base metrics, or ``None`` when the outcome is absent or was scored on another
    manifest so the caller regenerates the base predictions instead.
    """
    revision = diagnose_rev
    if revision is None:
        revision = discover_diagnose_revision()
    if revision is None:
        log("no diagnosis outcome found; the base predictions will be regenerated")
        return None
    target = workdir / "diagnose"
    if target.exists():
        shutil.rmtree(target)
    try:
        snapshot_download(
            repo_id=WORK_REPO,
            repo_type="dataset",
            allow_patterns=[f"artifacts/ministral-diagnose-{revision}/outcome/*"],
            local_dir=str(target),
        )
    except Exception as exc:  # noqa: BLE001 - a missing outcome is not fatal
        log(f"diagnosis outcome unavailable ({type(exc).__name__}: {exc})")
        return None
    source = target / f"artifacts/ministral-diagnose-{revision}" / "outcome"
    downloaded_manifest = source / "manifest.json"
    predictions = source / "base_predictions.jsonl"
    metrics = source / "metrics_base.json"
    if not (downloaded_manifest.is_file() and predictions.is_file()):
        log("the diagnosis outcome is incomplete; regenerating the base predictions")
        return None
    theirs = {str(row["question_id"]) for row in read_json(downloaded_manifest)["rows"]}
    ours = {str(row["question_id"]) for row in manifest_rows}
    if theirs != ours:
        log(f"the diagnosis manifest differs (theirs {len(theirs)}, ours {len(ours)}); regenerating the base")
        return None
    shutil.copy2(predictions, workdir / "eval" / "base_predictions.jsonl")
    evidence["diagnose_revision"] = revision
    return _compact(read_json(metrics)) if metrics.is_file() else None


def discover_diagnose_revision() -> str | None:
    """The newest diagnosis outcome path's revision suffix in the private work dataset, if any."""
    from huggingface_hub import HfApi

    try:
        files = HfApi().list_repo_files(WORK_REPO, repo_type="dataset")
    except Exception:  # noqa: BLE001 - offline fallback below
        return None
    revisions = sorted(
        {
            file.split("artifacts/ministral-diagnose-", 1)[1].split("/", 1)[0]
            for file in files
            if file.startswith("artifacts/ministral-diagnose-") and file.endswith("/outcome/base_predictions.jsonl")
        }
    )
    return revisions[-1] if revisions else None


def CHECKPOINTS_TO_CHECK_hit(steps: int) -> tuple[int, ...]:
    """Checkpoint steps to read for selection: every ``RECOVERY_SAVE_STEPS`` up to ``steps``."""
    return tuple(step for step in range(RECOVERY_SAVE_STEPS, steps + 1, RECOVERY_SAVE_STEPS))


def training_evidence_entries(checkpoint: Path) -> list[dict[str, Any]]:
    """The checkpoint's logged step entries."""
    return (read_json(checkpoint / "trainer_state.json").get("log_history") or [])


def checkpoint_log_summary(checkpoint: Path) -> dict[str, Any]:
    """Which metrics the full run logged: loss steps and any KL/reference keys."""
    history = training_evidence_entries(checkpoint)
    keys = sorted({key for entry in history for key in entry})
    return {
        "entries": len(history),
        "loss_entries": sum(1 for entry in history if "loss" in entry),
        "kl_keys": [key for key in keys if "kl" in key or "ref_logps" in key],
        "min_log_prob_restriction": sorted({entry.get("min_log_prob_restriction") for entry in history}),
        "first": history[0] if history else None,
        "last": history[-1] if history else None,
    }


def print_summary(evidence: dict[str, Any]) -> None:
    """Print the run's result lines so a detached job's log carries the verdict."""
    print("\n===== MINISTRAL 3 RECOVER =====", flush=True)
    print(json.dumps({key: evidence.get(key) for key in (
        "error", "recipe", "selection", "gate", "training", "chosen_checkpoint", "checkpoint_checks",
        "metrics", "paired", "outcome_url",
    )}, indent=1, default=str)[:10000], flush=True)
    metrics = evidence.get("metrics")
    if metrics:
        base = metrics["base"]["overall"]
        trained = metrics["trained"]["overall"]
        print(f"BASE    strict={base.get('symbolic_accuracy')} lenient={base.get('lenient_accuracy')} "
              f"compliance={base.get('compliance_rate')}", flush=True)
        print(f"TRAINED strict={trained.get('symbolic_accuracy')} lenient={trained.get('lenient_accuracy')} "
              f"compliance={trained.get('compliance_rate')}", flush=True)
        print(f"BASE real={metrics['base']['by_source']['real']}", flush=True)
        print(f"TRAINED real={metrics['trained']['by_source']['real']}", flush=True)
    print(f"EVIDENCE: {evidence.get('evidence_url')}", flush=True)
    print(f"OUTCOME: {evidence.get('outcome_url')}", flush=True)
    print(f"SECONDS: {evidence.get('seconds')}", flush=True)
    print("===============================", flush=True)


if __name__ == "__main__":
    sys.exit(main())
