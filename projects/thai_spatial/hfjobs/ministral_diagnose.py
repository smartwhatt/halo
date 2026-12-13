"""Ministral 3 regression diagnosis: paired base/adapter predictions, token-level parity and reward reproduction.

The first hero round trained a LoRA adapter that lost 0.44 -> 0.255 strict on a fixed 200-row mixed
manifest. This driver rebuilds that exact evaluation contract (the ``ministral_eval_publish`` shard
set and manifest), regenerates base and adapter predictions on the same rows, and saves per-row
paired evidence. It also replays the stored rollout rows through Halo's own rendering and tokenizing
functions to record the prompt/completion boundary, the supervised token spans, the image-token
placement and whether the stored rewards reproduce exactly. No training step happens here.

Everything it learns goes to the private work dataset under ``artifacts/ministral-diagnose-<rev>/``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download

from halo.data.pipeline.prompt_completion import render_prompt_completions, tokenize_completions_alone
from halo.data.turn_markers import resolve_eos_token_ids
from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.vlm_render import render_vlm_text, run_vlm_processor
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
    load_processor,
    log,
    message_list,
    prepare_data,
    prepared_unified_qa,
    prompt_version,
    read_json,
    release_policy,
    reward_config,
    system_prompt,
    upload_evidence,
    upload_folder_to_dataset,
    write_eval_manifest,
    write_json,
    generate_texts,
)
from hfjobs.ministral_hero import EVAL_MAX_NEW_TOKENS, _compact, _run_evaluator, generate_predictions
from thai_spatial.evaluation.combined import _correctness, _rendered_inputs, _STRICT_EXTRACTION
from thai_spatial.rewards.rendered import rendered_verdict
from thai_spatial.rewards.combined import score_combined_completion
from thai_spatial.rewards.extraction import extract_final_answer

#: Rendered image shards that hold the non-train splits (the eval-publish contract's own set).
EVAL_RENDERED_SHARDS = (10, 11, 37, 38)

#: Rendered image shards holding training-split images, so the stored training rows' pixels exist here.
TRAIN_RENDERED_SHARDS = (12,)

#: The evaluation manifest is frozen over these shards only, matching the first fair evaluation.
EVAL_MANIFEST_SHARDS = (0, 1, 2, 3, *EVAL_RENDERED_SHARDS)

#: The first round's backed-up artifacts in the private work dataset.
BACKUP_PATH = "artifacts/ministral-hero-87ac465b/training"

#: Paired diagnostic rows sampled from the training pool, per source.
DIAGNOSTIC_PER_SOURCE = 8


def main(argv: list[str] | None = None) -> int:
    """Run the diagnosis and upload its evidence; exit 0 only after a completed, reported run."""
    parser = argparse.ArgumentParser(prog="ministral_diagnose")
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument("--eval-per-source", type=int, default=100)
    args = parser.parse_args(argv)
    workdir = args.workdir.expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    evidence: dict[str, Any] = {
        "phase": "diagnose",
        "model": BASE_MODEL,
        "dataset": {"repo": DATASET_REPO, "revision": DATASET_REVISION},
        "prompt_version": prompt_version(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "backup_path": BACKUP_PATH,
    }
    stage_started = started

    def mark(stage: str, **payload: Any) -> None:
        nonlocal stage_started
        seconds = round(time.time() - stage_started, 1)
        stage_started = time.time()
        evidence.setdefault("stages", {})[stage] = {"seconds": seconds, **payload}
        log(f"stage {stage} took {seconds}s")

    try:
        package = download_package(
            workdir / "package",
            image_shards=(*REAL_IMAGE_SHARDS, *EVAL_RENDERED_SHARDS, *TRAIN_RENDERED_SHARDS),
        )
        prepared = prepare_data(package, workdir / "data")
        reward, reward_record = reward_config()
        evidence["data"] = {"images": len(prepared.images), "qa": len(prepared.qa)}
        evidence["reward_config"] = reward_record
        backup_dir = download_backup(workdir / "backup")
        rows_path = backup_dir / "offline_grpo_train.jsonl"
        rows = read_jsonl(rows_path)
        evidence["training_rows"] = len(rows)
        mark("prepare", images=len(prepared.images), qa=len(prepared.qa), rows=len(rows))

        # ---- token-level parity and reward reproduction (CPU) -------------------------------
        try:
            parity = token_parity(prepared, backup_dir, rows, evidence)
            write_json(workdir / "parity.json", parity)
            evidence["parity"] = compact_parity(parity)
        except Exception as exc:  # noqa: BLE001 - the paired GPU measurement must survive a parity bug
            evidence["parity_error"] = f"{type(exc).__name__}: {exc}"
            log(f"WARNING: token parity failed: {evidence['parity_error']}")
        mark("parity")

        # ---- the fixed 200-row mixed manifest, as the first fair evaluation froze it --------
        eval_rows = eval_manifest_corpus(prepared)
        evidence["eval_corpus_rows"] = len(eval_rows)
        corpus_path = workdir / "eval" / "corpus_qa.jsonl"
        dump_qa_corpus(corpus_path, eval_rows)
        manifest_path = workdir / "eval" / "manifest.json"
        manifest = write_eval_manifest(manifest_path, eval_rows, per_source=args.eval_per_source)
        manifest_rows = list(manifest["rows"])
        realized = Counter(str(row["source"]) for row in manifest_rows)
        evidence["manifest"] = {"rows": len(manifest_rows), "realized": dict(realized)}
        clamp_stats = clamp_images(
            image_path(prepared, prepared_unified_qa(prepared, row)) for row in manifest_rows
        )
        evidence["manifest"]["image_clamp"] = clamp_stats
        mark("manifest", rows=len(manifest_rows))

        # ---- base predictions --------------------------------------------------------------
        base_model, base_processor, _ = load_policy()
        base_predictions = generate_predictions(
            base_model, base_processor, prepared, manifest_rows, workdir / "eval" / "base_predictions.jsonl"
        )
        release_policy(base_model)
        base_model = None
        mark("base_predictions", rows=len(base_predictions))

        # ---- adapter predictions -----------------------------------------------------------
        trained_model, trained_processor, adapter_parameters = load_policy(adapter_dir=backup_dir / "adapter")
        evidence["adapter_parameters"] = adapter_parameters
        trained_predictions = generate_predictions(
            trained_model, trained_processor, prepared, manifest_rows, workdir / "eval" / "trained_predictions.jsonl"
        )
        release_policy(trained_model)
        trained_model = None
        mark("trained_predictions", rows=len(trained_predictions))

        # ---- the project's own scoring, then per-row paired classification -----------------
        metrics = score_models(
            workdir,
            manifest_path=manifest_path,
            corpus_path=corpus_path,
            base_predictions=workdir / "eval" / "base_predictions.jsonl",
            trained_predictions=workdir / "eval" / "trained_predictions.jsonl",
        )
        evidence["metrics"] = metrics
        mark("score")
        paired = paired_classification(
            manifest_path=manifest_path,
            base_predictions=workdir / "eval" / "base_predictions.jsonl",
            trained_predictions=workdir / "eval" / "trained_predictions.jsonl",
        )
        write_json(workdir / "paired.json", paired)
        evidence["paired"] = compact_paired(paired)
        mark("paired")

        # ---- how the adapter behaves on its own training prompts ---------------------------
        drift = training_row_drift(prepared, rows, adapter_dir=backup_dir / "adapter")
        write_json(workdir / "drift.json", drift)
        evidence["training_row_drift"] = compact_drift(drift)
        mark("training_row_drift")

        # ---- upload every per-row artifact ------------------------------------------------
        outcome = workdir / "outcome"
        if outcome.exists():
            shutil.rmtree(outcome)
        outcome.mkdir()
        for name in ("base_predictions.jsonl", "trained_predictions.jsonl"):
            shutil.copy2(workdir / "eval" / name, outcome / name)
        shutil.copy2(manifest_path, outcome / "manifest.json")
        shutil.copy2(corpus_path, outcome / "corpus_qa.jsonl")
        for name in ("parity.json", "paired.json", "drift.json"):
            source = workdir / name
            if source.is_file():
                shutil.copy2(source, outcome / name)
        for name in ("base", "trained", "compare"):
            source = workdir / "eval" / name / "metrics.json"
            if source.is_file():
                shutil.copy2(source, outcome / f"metrics_{name}.json")
                report = source.parent / "report.md"
                if report.is_file():
                    shutil.copy2(report, outcome / f"report_{name}.md")
        revision = __import__("os").environ.get("CODE_REV", "unknown")[:8]
        evidence["outcome_url"] = upload_folder_to_dataset(
            WORK_REPO, outcome, f"artifacts/ministral-diagnose-{revision}/outcome"
        )
        mark("upload")
    except Exception as exc:  # noqa: BLE001 - a detached job must report the exact failure
        evidence["error"] = f"{type(exc).__name__}: {exc}"
        evidence["traceback"] = traceback.format_exc()
        log(f"DIAGNOSE FAILED: {evidence['error']}")
    finally:
        evidence["seconds"] = round(time.time() - started, 1)
        evidence_path = write_json(workdir / "diagnose_evidence.json", evidence)
        try:
            evidence["evidence_url"] = upload_evidence(evidence_path, "ministral_diagnose.json")
        except Exception as exc:  # noqa: BLE001
            evidence["evidence_url"] = f"upload failed: {type(exc).__name__}: {exc}"
        print_summary(evidence)
        write_json(workdir / "diagnose_evidence.json", evidence)
    return 0 if evidence.get("error") is None else 1


def download_backup(target: Path) -> Path:
    """Download the backed-up hero training artifacts from the private work dataset."""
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
    return backup


def token_parity(prepared, backup_dir: Path, rows: list[dict[str, Any]], evidence: dict[str, Any]) -> dict[str, Any]:
    """Replay stored rows through Halo's render/tokenize path and check the training boundary.

    For a sample of rows this records the rendered prompt (training and evaluation forms), the
    prompt/completion token ids, the supervised span, the image-token count versus the vision tensor,
    and whether the stored reward reproduces from the stored completion with the project's reward.
    """
    processor = load_processor()
    tokenizer = processor.tokenizer
    eos_token_ids = resolve_eos_token_ids(tokenizer)
    reward, _ = reward_config()
    qa_by_id = {record.qa_id: record for record in prepared.qa}

    # Reproduce every stored reward, not just the sample's.
    reproduced = 0
    mismatches = []
    reward_total = 0
    for row in rows:
        qa = qa_by_id.get(row["qa_id"])
        if qa is None:
            mismatches.append({"qa_id": row["qa_id"], "problem": "qa record absent"})
            continue
        for index, (completion, stored) in enumerate(zip(row["completions"], row["rewards"])):
            text = completion_text(completion)
            recomputed = float(score_combined_completion(text, qa, reward).total)
            reward_total += 1
            if abs(recomputed - float(stored)) > 1e-9:
                mismatches.append(
                    {"qa_id": row["qa_id"], "sample_index": index, "stored": stored, "recomputed": recomputed}
                )
            else:
                reproduced += 1

    sample = []
    seen_sources: Counter[str] = Counter()
    seen_tasks: Counter[str] = Counter()
    for row in rows:
        qa = qa_by_id[row["qa_id"]]
        source = "rendered" if qa.domain.value == "rendered" else "real"
        task = qa.task_type.value
        if seen_sources[source] >= 3 or (seen_tasks[(source, task)] >= 1 and task == "multi_hop"):
            continue
        seen_sources[source] += 1
        seen_tasks[(source, task)] += 1
        sample.append(row_summary(processor, tokenizer, eos_token_ids, prepared, qa, row, source))

    return {
        "reward_reproduction": {"checked": reward_total, "reproduced": reproduced, "mismatches": mismatches[:10]},
        "reward_config": evidence.get("reward_config"),
        "sample": sample,
        "eos_token_ids": sorted(eos_token_ids),
        "max_completion_length": 768,
        "max_prompt_length": 12288,
    }


def row_summary(processor, tokenizer, eos_token_ids, prepared, qa, row, source: str) -> dict[str, Any]:
    """One training row replayed through the offline-GRPO image-row rendering path."""
    path = image_path(prepared, qa)
    clamp_images([path])
    history, images = build_vlm_history(row["prompt"], [str(path)])
    pixels = [image.pixels for image in images]
    completions = [("completions", extract_assistant_history(completion)) for completion in row["completions"]]
    prompt_text, completion_texts = render_prompt_completions(
        lambda messages: render_vlm_text(processor, messages), history, completions
    )
    encoded = run_vlm_processor(processor, [prompt_text], [pixels])
    prompt_ids = encoded["input_ids"][0].tolist()
    completion_ids = tokenize_completions_alone(
        completion_texts, tokenizer, max_completion_length=768, eos_token_ids=eos_token_ids
    )
    image_token_ids = set()
    for candidate in ("[IMG]", "<image>", "<|image_pad|>", "<|image|>"):
        token_id = tokenizer.convert_tokens_to_ids(candidate)
        if isinstance(token_id, int) and token_id != tokenizer.unk_token_id:
            image_token_ids.add(token_id)
    image_tokens = sum(1 for token_id in prompt_ids if token_id in image_token_ids)

    # The evaluation path renders the same conversation through message_list + add_generation_prompt.
    eval_messages = message_list(qa.question_th, system_prompt())
    eval_history, eval_images = build_vlm_history(eval_messages, [str(path)])
    eval_text = render_vlm_text(processor, eval_history, add_generation_prompt=True)
    eval_ids = run_vlm_processor(processor, [eval_text], [[image.pixels for image in eval_images]])["input_ids"][0].tolist()

    # The boundary the trainer splits on: the full render against prompt + completion tokens.
    whole_ids = run_vlm_processor(processor, [prompt_text + completion_texts[0]], [pixels])["input_ids"][0].tolist()
    concatenated = prompt_ids + completion_ids[0]
    prefix = 0
    for left, right in zip(whole_ids, concatenated, strict=False):
        if left != right:
            break
        prefix += 1
    return {
        "qa_id": row["qa_id"],
        "source": source,
        "task_type": qa.task_type.value,
        "question_th": qa.question_th[:160],
        "answer_th": qa.answer_th[:160],
        "answer_symbolic": qa.answer_symbolic.to_dict(),
        "prompt_text_len": len(prompt_text),
        "prompt_text_tail": prompt_text[-200:],
        "completion_text_head": completion_texts[0][:200],
        "completion_text_tail": completion_texts[0][-200:],
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": [len(ids) for ids in completion_ids],
        "image_tokens_in_prompt": image_tokens,
        "image_token_ids": sorted(image_token_ids),
        "pixel_values_shape": list(encoded["pixel_values"].shape) if "pixel_values" in encoded else None,
        "prompt_tail_tokens": tokenizer.convert_ids_to_tokens(prompt_ids[-6:]),
        "completion_head_tokens": tokenizer.convert_ids_to_tokens(completion_ids[0][:6]),
        "completion_tail_tokens": tokenizer.convert_ids_to_tokens(completion_ids[0][-6:]),
        "completion_starts_with_eos": completion_ids[0][0] in eos_token_ids if completion_ids[0] else None,
        "completion_ends_with_eos": completion_ids[0][-1] in eos_token_ids if completion_ids[0] else None,
        "eval_prompt_tokens": len(eval_ids),
        "eval_prompt_equals_training_prompt": eval_ids == prompt_ids,
        "eval_prompt_tail": eval_text[-200:],
        "render_boundary": {
            "concatenated_equals_whole": whole_ids == concatenated,
            "matching_prefix_tokens": prefix,
            "whole_length": len(whole_ids),
            "concatenated_length": len(concatenated),
        },
        "zero_reward_group": all(float(value) == 0.0 for value in row["rewards"]),
    }


def eval_manifest_corpus(prepared) -> list[dict[str, Any]]:
    """The unified rows whose images sit in the evaluation shard set the first fair manifest froze.

    Adding the training shard for replay must not move the manifest, so the corpus is filtered back
    to the evaluation shards before the selection is built.
    """
    import pyarrow.parquet as pq

    image_ids: set[str] = set()
    for index in EVAL_MANIFEST_SHARDS:
        path = prepared.package_dir / "images" / f"images-{index:05d}.parquet"
        image_ids.update(pq.read_table(path, columns=["image_id"]).column("image_id").to_pylist())
    rows = [row for row in prepared.unified_rows if str(row.get("image_id")) in image_ids]
    if not rows:
        raise ValueError("no unified row joins an image of the evaluation shard set")
    return rows


def extract_assistant_history(completion: Any) -> list[dict[str, Any]]:
    """The completion list as Halo's conversation normalizer sees it, images none by contract."""
    from halo.data.vlm_render import extract_conversation_images

    history, images = extract_conversation_images(completion)
    if images:
        raise RuntimeError("an offline-GRPO completion carries an image, which the format forbids")
    return history


def compact_parity(parity: dict[str, Any]) -> dict[str, Any]:
    """The parity document without the full sample, for the small evidence JSON."""
    return {
        "reward_reproduction": parity["reward_reproduction"],
        "samples": [
            {
                key: sample[key]
                for key in (
                    "source",
                    "task_type",
                    "prompt_tokens",
                    "completion_tokens",
                    "image_tokens_in_prompt",
                    "pixel_values_shape",
                    "completion_ends_with_eos",
                    "eval_prompt_tokens",
                    "eval_prompt_equals_training_prompt",
                    "render_boundary",
                    "zero_reward_group",
                )
            }
            for sample in parity["sample"]
        ],
    }


def score_models(
    workdir: Path,
    *,
    manifest_path: Path,
    corpus_path: Path,
    base_predictions: Path,
    trained_predictions: Path,
) -> dict[str, Any]:
    """Score each prediction file with the project's combined evaluator and return its compact metrics."""
    documents: dict[str, dict[str, Any]] = {}
    for name, predictions in (("base", base_predictions), ("trained", trained_predictions)):
        output_dir = workdir / "eval" / name
        _run_evaluator(
            manifest_path=manifest_path,
            corpus_path=corpus_path,
            predictions=predictions,
            output_dir=output_dir,
            model=f"{BASE_MODEL} ({name})",
        )
        documents[name] = read_json(output_dir / "metrics.json")
    return {"base": _compact(documents["base"]), "trained": _compact(documents["trained"])}


def paired_classification(*, manifest_path: Path, base_predictions: Path, trained_predictions: Path) -> dict[str, Any]:
    """Classify every fixed-manifest row by its base/trained outcome and its trained failure kind.

    Correctness is the project's own combined comparator on the row's unified gold, so a base-only or
    trained-only row means the comparator scored those two completions differently.
    """
    manifest = read_json(manifest_path)
    rows = {str(row["question_id"]): row for row in manifest["rows"]}
    base = {item["question_id"]: item["completion"] for item in read_jsonl(base_predictions)}
    trained = {item["question_id"]: item["completion"] for item in read_jsonl(trained_predictions)}
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    counts: Counter[str] = Counter()
    counts_by_source: dict[str, Counter[str]] = defaultdict(Counter)
    failure_kinds: Counter[str] = Counter()
    for question_id, row in rows.items():
        base_text = base.get(question_id, "")
        trained_text = trained.get(question_id, "")
        base_strict, _ = _correctness(row, base_text, extract_final_answer(base_text, _STRICT_EXTRACTION))
        trained_strict, _ = _correctness(row, trained_text, extract_final_answer(trained_text, _STRICT_EXTRACTION))
        outcome = (
            "both_correct"
            if base_strict and trained_strict
            else "base_only"
            if base_strict
            else "trained_only"
            if trained_strict
            else "neither"
        )
        counts[outcome] += 1
        counts_by_source[str(row.get("source"))][outcome] += 1
        if not trained_strict:
            failure_kinds[(str(row.get("source")), trained_failure_kind(row, trained_text))] += 1
        buckets[outcome].append(
            {
                "question_id": question_id,
                "source": row.get("source"),
                "task_type": row.get("task_type"),
                "answer_type": row.get("answer_type"),
                "question_th": row.get("question_th"),
                "answer_symbolic": row.get("answer_symbolic"),
                "base_correct": base_strict,
                "trained_correct": trained_strict,
                "base_completion": base_text,
                "trained_completion": trained_text,
            }
        )
    return {
        "counts": dict(counts),
        "counts_by_source": {source: dict(counter) for source, counter in counts_by_source.items()},
        "trained_failure_kinds": {f"{source}|{kind}": count for (source, kind), count in failure_kinds.items()},
        "examples": {
            outcome: sorted(entries, key=lambda entry: str(entry["question_id"]))[:20]
            for outcome, entries in buckets.items()
        },
    }


def trained_failure_kind(row: dict[str, Any], completion: str) -> str:
    """Why the trained completion did not score: format, unparseable answer, or a wrong parsed one."""
    extraction = extract_final_answer(completion, _STRICT_EXTRACTION)
    if not completion.strip():
        return "empty"
    if not extraction.compliant:
        suffix = ",".join(extraction.issues) or "unknown"
        return f"noncompliance:{suffix}"
    if extraction.text is None:
        return "no_answer_block"
    if str(row.get("source")) == "rendered":
        answer_type, gold, entities, task_type = _rendered_inputs(row)
        try:
            verdict = rendered_verdict(
                completion, answer_type=answer_type, gold=gold, entities=entities, task_type=task_type
            )
        except (TypeError, ValueError) as exc:
            return f"rendered_rejected:{type(exc).__name__}"
        return f"rendered:{verdict.reason}"
    from thai_spatial.rewards.normalization import parse_answer

    try:
        parsed = parse_answer(extraction.text, row.get("answer_type"))
    except (TypeError, ValueError):
        parsed = None
    return "unparseable_answer" if parsed is None else "wrong_parsed_answer"


def compact_paired(paired: dict[str, Any]) -> dict[str, Any]:
    """The paired document without the long per-row examples, for the small evidence JSON."""
    return {
        "counts": paired["counts"],
        "trained_failure_kinds": paired["trained_failure_kinds"],
        "examples": {
            outcome: [
                {
                    "question_id": entry["question_id"],
                    "source": entry["source"],
                    "task_type": entry["task_type"],
                    "base_correct": entry["base_correct"],
                    "trained_correct": entry["trained_correct"],
                    "question_th": (entry["question_th"] or "")[:120],
                    "base_completion": (entry["base_completion"] or "")[:500],
                    "trained_completion": (entry["trained_completion"] or "")[:800],
                }
                for entry in entries[:8]
            ]
            for outcome, entries in paired["examples"].items()
        },
    }


def training_row_drift(prepared, rows: list[dict[str, Any]], *, adapter_dir: Path) -> dict[str, Any]:
    """Base versus adapter greedy answers on a fixed sample of the run's own training rows.

    The sampled rows are the exact groups the adapter trained on (real and rendered), so any
    systematic change of answer block, length or language is the adapter's own drift.
    """
    qa_by_id = {record.qa_id: record for record in prepared.qa}
    selected: list[tuple[dict[str, Any], Any, str, Path]] = []
    seen: Counter[str] = Counter()
    for row in rows:
        qa = qa_by_id[row["qa_id"]]
        source = "rendered" if qa.domain.value == "rendered" else "real"
        if seen[source] >= DIAGNOSTIC_PER_SOURCE:
            continue
        seen[source] += 1
        selected.append((row, qa, source, image_path(prepared, qa)))
    clamp_images([path for _, _, _, path in selected])
    reward, _ = reward_config()

    def answers(model, processor) -> list[str]:
        return [
            generate_texts(
                model,
                processor,
                message_list(qa.question_th, system_prompt()),
                [path],
                num_samples=1,
                max_new_tokens=EVAL_MAX_NEW_TOKENS,
                temperature=0.0,
                top_p=1.0,
                seed=42,
            )[0][0]
            for _, qa, _, path in selected
        ]

    base_model, base_processor, _ = load_policy()
    base_answers = answers(base_model, base_processor)
    release_policy(base_model)
    trained_model, trained_processor, _ = load_policy(adapter_dir=adapter_dir)
    adapter_answers = answers(trained_model, trained_processor)
    release_policy(trained_model)
    records = []
    for (row, qa, source, _), base_answer, adapter_answer in zip(
        selected, base_answers, adapter_answers, strict=True
    ):
        base_breakdown = score_combined_completion(base_answer, qa, reward)
        adapter_breakdown = score_combined_completion(adapter_answer, qa, reward)
        records.append(
            {
                "qa_id": qa.qa_id,
                "source": source,
                "task_type": qa.task_type.value,
                "question_th": qa.question_th,
                "answer_th": qa.answer_th,
                "answer_symbolic": qa.answer_symbolic.to_dict(),
                "stored_rewards": row["rewards"],
                "base_correct": bool(base_breakdown.correct),
                "base_compliant": bool(base_breakdown.compliant),
                "base_length": len(base_answer),
                "base_completion": base_answer,
                "adapter_correct": bool(adapter_breakdown.correct),
                "adapter_compliant": bool(adapter_breakdown.compliant),
                "adapter_length": len(adapter_answer),
                "adapter_completion": adapter_answer,
            }
        )
    return {"rows": records}


def compact_drift(drift: dict[str, Any]) -> dict[str, Any]:
    """Summary and a few examples of the training-row drift."""
    rows = drift["rows"]
    summary = {
        "rows": len(rows),
        "base_correct": sum(1 for row in rows if row["base_correct"]),
        "adapter_correct": sum(1 for row in rows if row["adapter_correct"]),
        "base_compliant": sum(1 for row in rows if row["base_compliant"]),
        "adapter_compliant": sum(1 for row in rows if row["adapter_compliant"]),
        "base_mean_chars": round(sum(row["base_length"] for row in rows) / max(len(rows), 1)),
        "adapter_mean_chars": round(sum(row["adapter_length"] for row in rows) / max(len(rows), 1)),
    }
    return {"summary": summary, "rows": rows}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file's rows."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def completion_text(completion: Any) -> str:
    """One stored completion's assistant text."""
    return completion[0]["content"][0]["text"]


def print_summary(evidence: dict[str, Any]) -> None:
    """Print the run's result lines so a detached job's log carries the verdict."""
    print("\n===== MINISTRAL 3 DIAGNOSE =====", flush=True)
    print(json.dumps({key: evidence.get(key) for key in ("error", "manifest", "paired", "parity", "metrics")},
                     indent=1, default=str)[:9000], flush=True)
    metrics = evidence.get("metrics")
    if metrics:
        base = metrics["base"]["overall"]
        trained = metrics["trained"]["overall"]
        print(f"BASE    strict={base.get('symbolic_accuracy')} lenient={base.get('lenient_accuracy')} "
              f"compliance={base.get('compliance_rate')} lengths={metrics['base'].get('lengths')}", flush=True)
        print(f"TRAINED strict={trained.get('symbolic_accuracy')} lenient={trained.get('lenient_accuracy')} "
              f"compliance={trained.get('compliance_rate')} lengths={metrics['trained'].get('lengths')}", flush=True)
    drift = evidence.get("training_row_drift", {}).get("summary")
    if drift:
        print(f"TRAINING-ROW DRIFT {json.dumps(drift)}", flush=True)
    print(f"EVIDENCE: {evidence.get('evidence_url')}", flush=True)
    print(f"OUTCOME: {evidence.get('outcome_url')}", flush=True)
    print(f"SECONDS: {evidence.get('seconds')}", flush=True)
    print("=================================", flush=True)


if __name__ == "__main__":
    sys.exit(main())
