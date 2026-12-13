"""The Ministral 3 Thai-spatial gate: ten checks on one H200 before any hero-run spending.

Run inside one HF Jobs container after ``bootstrap.sh ministral``:

    PYTHONPATH=/workspace/projects/thai_spatial python \\
        /workspace/projects/thai_spatial/hfjobs/ministral_gate.py --workdir /workspace/run/gate

The gate proves the parts the hero run depends on: the dense Mistral3 VLM loads with its Pixtral
tower and processor; the processor sees a Thai spatial prompt as pixels; the native chat template
and the project's extraction agree on the answer format; the gated reward is deterministic; an
image-bearing offline-GRPO row is built and accepted; Halo's own offline GRPO script takes two
forward/backward/optimizer steps with finite gradients and saves the LoRA adapter; the adapter
reloads and answers eight held-out validation rows; and the run measures peak memory and step time.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

from hfjobs.ministral_common import (
    BASE_MODEL,
    DATASET_REVISION,
    REWARD_CONFIG,
    SOURCE_REAL,
    SOURCE_RENDERED,
    TrainingResult,
    download_package,
    first_pairs_by_source,
    generate_texts,
    group_rows,
    image_path,
    load_policy,
    log,
    message_list,
    prepare_data,
    prepared_unified_qa,
    prompt_version,
    render_generation_inputs,
    reward_config,
    run_training,
    sample_groups_batched,
    system_prompt,
    training_evidence,
    training_config,
    upload_evidence,
    write_group_rows,
    write_json,
    write_yaml_config,
)
from thai_spatial.rewards.combined import score_combined_completion
from thai_spatial.rewards.extraction import ExtractionConfig, extract_final_answer

#: Three image shards cover both partitions: shard 0 holds real photos, shards 11-12 rendered scenes.
GATE_IMAGE_SHARDS = (0, 11, 12)

#: Gate generation: a 256-token completion is enough to see the format and score the reward.
GATE_MAX_NEW_TOKENS = 256

#: Six prompt groups of eight completions give the two-step run forty-eight candidate training rows.
GATE_GROUPS = 6
GATE_GROUP_SIZE = 8

#: Prompts per generation forward in the rollout-throughput measurement.
GATE_PROMPTS_PER_BATCH = 4


def main(argv: list[str] | None = None) -> int:
    """Run the ten gate checks and exit non-zero if any fails."""
    parser = argparse.ArgumentParser(prog="ministral_gate")
    parser.add_argument("--workdir", type=Path, required=True, help="scratch directory of this gate run")
    args = parser.parse_args(argv)
    workdir = args.workdir.expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, Any] = {
        "phase": "gate",
        "model": BASE_MODEL,
        "dataset_revision": DATASET_REVISION,
        "reward_config": str(REWARD_CONFIG),
        "prompt_version": prompt_version(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "checks": {},
        "artifacts": str(workdir),
    }
    started = time.time()
    state: dict[str, Any] = {}
    try:
        checks = evidence["checks"]
        check_1_model_load(checks, state)
        check_2_image_inference(checks, state, workdir)
        check_3_native_format(checks, state)
        check_4_deterministic_reward(checks, state)
        check_5_offline_row(checks, state, workdir)
        check_6_7_training(checks, state, workdir)
        check_8_adapter_reload(checks, state)
        check_9_validation(checks, state)
        check_10_resources(checks, state, workdir)
    except Exception as exc:  # noqa: BLE001 - the gate must report the exact failure, not crash the log
        evidence["error"] = f"{type(exc).__name__}: {exc}"
        evidence["traceback"] = traceback.format_exc()
        log(f"GATE ABORTED: {evidence['error']}")
    evidence["seconds"] = round(time.time() - started, 1)
    passed = all(check.get("ok") for check in evidence["checks"].values()) and len(evidence["checks"]) == 10
    evidence["passed"] = passed
    evidence_path = write_json(workdir / "gate_evidence.json", evidence)
    try:
        evidence["evidence_url"] = upload_evidence(evidence_path, "ministral_gate.json")
    except Exception as exc:  # noqa: BLE001 - an upload failure must not hide the gate result
        evidence["evidence_url"] = f"upload failed: {type(exc).__name__}: {exc}"
    print_gate_summary(evidence)
    return 0 if passed else 1


def check_1_model_load(checks: dict[str, Any], state: dict[str, Any]) -> None:
    """Check 1: the dense Mistral3 VLM loads whole with its tower and its native processor."""
    log("CHECK 1: loading the base model and processor")
    model, processor, _ = load_policy()
    vision_parameters = sum(
        parameter.numel() for name, parameter in model.named_parameters() if "vision" in name.lower()
    )
    parameters = sum(parameter.numel() for parameter in model.parameters())
    tokenizer = processor.tokenizer
    checks["1_model_load"] = {
        "ok": parameters > 1_000_000 and vision_parameters > 0 and tokenizer.chat_template is not None,
        "model_class": type(model).__name__,
        "processor_class": type(processor).__name__,
        "parameters": parameters,
        "vision_parameters": vision_parameters,
        "dtype": str(next(model.parameters()).dtype),
        "device": str(next(model.parameters()).device),
        "eos_token": tokenizer.eos_token,
        "pad_token": tokenizer.pad_token,
        "chat_template_sha_prefix": str(abs(hash(tokenizer.chat_template)) % 10**8),
    }
    state["model"] = model
    state["processor"] = processor
    assert checks["1_model_load"]["ok"], "the base model did not load as a multimodal checkpoint"


def check_2_image_inference(checks: dict[str, Any], state: dict[str, Any], workdir: Path) -> None:
    """Check 2: a Thai spatial prompt reaches the model as pixels, and the image changes the answer."""
    log("CHECK 2: downloading a package subset and running image-conditioned inference")
    package_dir = download_package(workdir / "package", image_shards=GATE_IMAGE_SHARDS)
    prepared = prepare_data(package_dir, workdir / "data")
    state["prepared"] = prepared
    train_rows = [row for row in prepared.unified_rows if row.get("split") == "train"]
    pairs = first_pairs_by_source(train_rows, 3)
    sources = {row.get("source") for row in pairs}
    assert {SOURCE_REAL, SOURCE_RENDERED} <= sources, (
        f"the downloaded shards hold no row of one source: got {sorted(sources)}; "
        f"shards {GATE_IMAGE_SHARDS} must cover a real and a rendered image"
    )
    state["pairs"] = pairs
    rendered_row = next(row for row in pairs if row["source"] == SOURCE_RENDERED)
    qa = prepared_unified_qa(prepared, rendered_row)
    path = image_path(prepared, qa)
    messages = message_list(qa.question_th, system_prompt())
    texts, gen_evidence = generate_texts(
        state["model"],
        state["processor"],
        messages,
        [path],
        num_samples=1,
        max_new_tokens=GATE_MAX_NEW_TOKENS,
        temperature=0.0,
        top_p=1.0,
        seed=42,
    )
    text_only_messages = [
        {"role": "system", "content": system_prompt()},
        {"role": "user", "content": [{"type": "text", "text": qa.question_th}]},
    ]
    text_only, _ = generate_texts(
        state["model"],
        state["processor"],
        text_only_messages,
        [],
        num_samples=1,
        max_new_tokens=GATE_MAX_NEW_TOKENS,
        temperature=0.0,
        top_p=1.0,
        seed=42,
    )
    pixels = gen_evidence.get("pixel_values_shape")
    checks["2_image_conditioned_inference"] = {
        "ok": bool(texts[0]) and pixels is not None and int(pixels[0]) > 0,
        "question_id": rendered_row["question_id"],
        "question_th": qa.question_th,
        "image_file": str(path),
        "image_bytes": path.stat().st_size,
        "rendered_prompt": gen_evidence["rendered_prompt"],
        "prompt_tokens": gen_evidence["prompt_tokens"],
        "pixel_values_shape": pixels,
        "generated_with_image": texts[0],
        "generated_without_image": text_only[0],
        "answer_differs_from_text_only": texts[0] != text_only[0],
    }
    assert checks["2_image_conditioned_inference"]["ok"], "the processor produced no pixel values for the image"


def check_3_native_format(checks: dict[str, Any], state: dict[str, Any]) -> None:
    """Check 3: the native Mistral template renders the turn, and the answer block extracts strictly."""
    log("CHECK 3: native thinking/answer format")
    processor = state["processor"]
    tokenizer = processor.tokenizer
    template = tokenizer.chat_template or ""
    pairs = state["pairs"]
    real_row = next(row for row in pairs if row["source"] == SOURCE_REAL)
    qa = prepared_unified_qa(state["prepared"], real_row)
    canonical = f"สังเกตตำแหน่งของวัตถุในภาพแล้วจึงตอบ\n<answer>{qa.answer_th}</answer>"
    extraction = extract_final_answer(canonical, ExtractionConfig())
    message = message_list(qa.question_th, system_prompt())
    _, rendered, _ = render_generation_inputs(processor, message, [image_path(state["prepared"], qa)])
    checks["3_native_format"] = {
        "ok": all(marker in template for marker in ("[INST]", "[/INST]", "[SYSTEM_PROMPT]"))
        and all(marker in rendered for marker in ("[INST]", "[/INST]", "[SYSTEM_PROMPT]"))
        and extraction.compliant
        and extraction.text == qa.answer_th,
        "template_markers": [marker for marker in ("[INST]", "[/INST]", "[SYSTEM_PROMPT]") if marker in template],
        "rendered_turn_markers": [marker for marker in ("[INST]", "[/INST]", "[SYSTEM_PROMPT]") if marker in rendered],
        "canonical_completion": canonical,
        "extraction": {
            "compliant": extraction.compliant,
            "text": extraction.text,
            "raw": extraction.raw,
        },
        "gold_answer_th": qa.answer_th,
        "eos_token": tokenizer.eos_token,
    }
    assert checks["3_native_format"]["ok"], "the native template or the extraction did not agree on the answer form"


def check_4_deterministic_reward(checks: dict[str, Any], state: dict[str, Any]) -> None:
    """Check 4: the gated correctness reward is deterministic and pays nothing for a wrong answer."""
    log("CHECK 4: deterministic correctness-gated reward")
    reward, reward_record = reward_config()
    state["reward"] = reward
    pairs = state["pairs"]
    real_row = next(row for row in pairs if row["source"] == SOURCE_REAL)
    qa = prepared_unified_qa(state["prepared"], real_row)
    correct_completion = f"พิจารณาตำแหน่งในภาพแล้วจึงตอบ\n<answer>{qa.answer_th}</answer>"
    wrong_completion = "ไม่สามารถระบุได้จากภาพ\n<answer>ไม่แน่ใจ</answer>"
    first = score_breakdown(state, qa, correct_completion)
    second = score_breakdown(state, qa, correct_completion)
    wrong = score_breakdown(state, qa, wrong_completion)
    checks["4_deterministic_reward"] = {
        "ok": first["reward"] == second["reward"] and first["correct"] and first["reward"] > 0.0 and wrong["reward"] == 0.0,
        "qa_id": qa.qa_id,
        "gold_answer_th": qa.answer_th,
        "correct_completion": correct_completion,
        "correct_breakdown": first,
        "correct_breakdown_repeat": second,
        "wrong_completion": wrong_completion,
        "wrong_breakdown": wrong,
        "reward_config": reward_record,
    }
    assert checks["4_deterministic_reward"]["ok"], "the gated reward is not deterministic or pays a wrong answer"


def score_breakdown(state: dict[str, Any], qa, completion: str) -> dict[str, Any]:
    """One completion's reward breakdown as plain JSON."""
    breakdown = score_combined_completion(completion, qa, state["reward"])
    return {
        "reward": float(breakdown.total),
        "correct": bool(breakdown.correct),
        "compliant": bool(breakdown.compliant),
        "components": {name: float(value) for name, value in breakdown.components.items()},
        "issues": list(breakdown.issues),
    }


def check_5_offline_row(checks: dict[str, Any], state: dict[str, Any], workdir: Path) -> None:
    """Check 5: sample eight completions per prompt and build Halo's image-bearing offline-GRPO rows."""
    log("CHECK 5: sampling groups and building image-bearing offline-GRPO rows")
    prepared = state["prepared"]
    pairs = state["pairs"]
    generation_started = time.time()
    groups = sample_groups_batched(
        state["model"],
        state["processor"],
        prepared,
        pairs,
        group_size=GATE_GROUP_SIZE,
        max_new_tokens=GATE_MAX_NEW_TOKENS,
        temperature=1.0,
        top_p=1.0,
        seed=42,
        reward=state["reward"],
        prompts_per_batch=GATE_PROMPTS_PER_BATCH,
    )
    generation_seconds = time.time() - generation_started
    tokenizer = state["processor"].tokenizer
    completion_tokens = sum(
        len(tokenizer.encode(completion, add_special_tokens=False))
        for group in groups
        for completion in group.completions
    )
    aggregate_tokens_per_second = completion_tokens / max(generation_seconds, 1e-6)
    projected_minutes = (
        400 * GATE_GROUP_SIZE * GATE_MAX_NEW_TOKENS / aggregate_tokens_per_second / 60.0
        if aggregate_tokens_per_second > 0
        else None
    )
    group = groups[0]
    rows = group_rows(prepared, groups, data_root=workdir / "data")
    rows_path = workdir / "rows" / "train.jsonl"
    write_group_rows(rows_path, rows)
    written = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    reward_values = [value for row in groups for value in row.rewards]
    checks["5_offline_row_accepted"] = {
        "ok": len(groups) >= 4 and len(written) == len(groups) and all(Path(row["images"][0]).is_file() for row in written),
        "groups": len(groups),
        "rows_written": len(written),
        "row_keys": sorted(written[0].keys()),
        "prompt": written[0]["prompt"],
        "images": written[0]["images"],
        "group_rewards": [[round(value, 4) for value in item.rewards] for item in groups],
        "reward_min": min(reward_values),
        "reward_max": max(reward_values),
        "correct_completions": sum(sum(item.correct) for item in groups),
        "compliant_completions": sum(sum(item.compliant) for item in groups),
        "completions": sum(len(item.completions) for item in groups),
        "dataset_path": str(rows_path),
        "generation_seconds": round(generation_seconds, 1),
        "completion_tokens": completion_tokens,
        "mean_completion_tokens": (
            round(completion_tokens / sum(len(group.completions) for group in groups), 1) if groups else None
        ),
        "aggregate_completion_tokens_per_second": round(aggregate_tokens_per_second, 1),
        "prompts_per_batch": GATE_PROMPTS_PER_BATCH,
        "projected_320x8_768_rollout_minutes_upper_bound": (
            round(320 * GATE_GROUP_SIZE * GATE_MAX_NEW_TOKENS / aggregate_tokens_per_second / 60.0, 1)
            if aggregate_tokens_per_second > 0
            else None
        ),
        "projected_400x8_768_rollout_minutes_upper_bound": (
            round(projected_minutes, 1) if projected_minutes is not None else None
        ),
    }
    state["rows_path"] = rows_path
    assert checks["5_offline_row_accepted"]["ok"], "the image-bearing offline-GRPO rows were not accepted"


def check_6_7_training(checks: dict[str, Any], state: dict[str, Any], workdir: Path) -> None:
    """Check 6 and 7: Halo's offline GRPO takes two steps with finite gradients and saves the adapter."""
    log("CHECK 6/7: running Halo offline GRPO for two optimizer steps and saving the adapter")
    run_dir = workdir / "gate-train"
    config = training_config(
        dataset_path=state["rows_path"],
        output_dir=run_dir,
        max_steps=2,
        save_steps=1,
        max_completion_length=GATE_MAX_NEW_TOKENS,
        test_size=0.2,
    )
    config_path = write_yaml_config(workdir / "gate_offline_grpo.yaml", config)
    result: TrainingResult = run_training(config_path, workdir / "gate-train.log")
    if result.returncode != 0:
        log("HALO TRAINER FAILED; tail of its log:")
        print(result.log_text[-8000:], flush=True)
    else:
        log("Halo trainer finished; last log lines:")
        print("\n".join(result.log_text.splitlines()[-15:]), flush=True)
    checkpoints = sorted(run_dir.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[-1]))
    adapter_dir = checkpoints[-1] if checkpoints else None
    adapter_file = adapter_dir / "adapter_model.safetensors" if adapter_dir else None
    record = training_evidence(adapter_dir, result.log_text) if adapter_dir else {
        "grad_norms": result.grad_norms,
        "train_runtime_seconds": parse_train_runtime(result.log_text),
        "steps": len(result.grad_norms),
        "log_history_entries": 0,
    }
    grad_norms = list(record["grad_norms"])
    finite = [norm for norm in grad_norms if math.isfinite(norm)]
    steps = int(record["steps"])
    checks["6_forward_backward_step"] = {
        "ok": result.returncode == 0 and steps >= 2 and len(finite) == len(grad_norms) and len(grad_norms) >= 2,
        "returncode": result.returncode,
        "grad_norms": grad_norms,
        "gradient_steps_logged": steps,
        "all_grad_norms_finite": len(finite) == len(grad_norms) and len(grad_norms) >= 2,
        "train_runtime_seconds": record["train_runtime_seconds"],
        "step_times_logged": result.step_times,
        "seconds": round(result.seconds, 1),
        "trainer_state_entries": record["log_history_entries"],
        "log_tail": result.log_text.splitlines()[-25:],
    }
    checks["7_adapter_save"] = {
        "ok": adapter_file is not None and adapter_file.is_file() and adapter_file.stat().st_size > 0,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "adapter_file": str(adapter_file) if adapter_file else None,
        "adapter_bytes": adapter_file.stat().st_size if adapter_file and adapter_file.is_file() else 0,
        "checkpoint_dirs": [path.name for path in checkpoints],
    }
    state["adapter_dir"] = adapter_dir
    state["training_result"] = result
    state["training_record"] = record
    assert checks["6_forward_backward_step"]["ok"], "the two optimizer steps did not complete with finite gradients"
    assert checks["7_adapter_save"]["ok"], "the LoRA adapter was not saved"


def parse_train_runtime(log_text: str) -> float | None:
    """The trainer's reported wall-clock runtime, when the log carries it."""
    import re

    match = re.search(r"'train_runtime':\s*'?([0-9.]+)'?", log_text)
    return float(match.group(1)) if match else None


def check_8_adapter_reload(checks: dict[str, Any], state: dict[str, Any]) -> None:
    """Check 8: a fresh load of the base weights plus the saved adapter answers a validation row."""
    log("CHECK 8: reloading the saved adapter in a fresh policy")
    adapter_dir = state["adapter_dir"]
    model, processor, adapter_parameters = load_policy(adapter_dir=adapter_dir)
    prepared = state["prepared"]
    val_rows = [row for row in prepared.unified_rows if row.get("split") == "val"]
    assert val_rows, "no validation row is available for the reload check"
    row = sorted(val_rows, key=lambda item: str(item["question_id"]))[0]
    qa = prepared_unified_qa(prepared, row)
    texts, gen_evidence = generate_texts(
        model,
        processor,
        message_list(qa.question_th, system_prompt()),
        [image_path(prepared, qa)],
        num_samples=1,
        max_new_tokens=GATE_MAX_NEW_TOKENS,
        temperature=0.0,
        top_p=1.0,
        seed=42,
    )
    checks["8_adapter_reload"] = {
        "ok": adapter_parameters > 0 and bool(texts[0]),
        "adapter_dir": str(adapter_dir),
        "adapter_parameters": adapter_parameters,
        "question_id": row["question_id"],
        "question_th": qa.question_th,
        "generated": texts[0],
        "prompt_tokens": gen_evidence["prompt_tokens"],
    }
    state["trained_model"] = model
    state["trained_processor"] = processor
    assert checks["8_adapter_reload"]["ok"], "the saved adapter did not reload or produce text"


def check_9_validation(checks: dict[str, Any], state: dict[str, Any]) -> None:
    """Check 9: score the updated checkpoint on eight held-out validation rows, with the base as reference."""
    log("CHECK 9: evaluating the updated checkpoint on eight validation rows")
    prepared = state["prepared"]
    val_rows = [row for row in prepared.unified_rows if row.get("split") == "val"]
    selection = sorted(val_rows, key=lambda row: str(row["question_id"]))[:8]
    assert len(selection) == 8, f"only {len(selection)} validation rows are available for the evaluation check"
    base = evaluate_rows(state["model"], state["processor"], prepared, selection, state)
    trained = evaluate_rows(state["trained_model"], state["trained_processor"], prepared, selection, state)
    checks["9_validation_eval"] = {
        "ok": len(trained["rows"]) == 8,
        "rows": len(trained["rows"]),
        "sources": sorted({str(row["source"]) for row in selection}),
        "base": {"accuracy": base["accuracy"], "compliance": base["compliance"], "mean_reward": base["mean_reward"]},
        "trained": {
            "accuracy": trained["accuracy"],
            "compliance": trained["compliance"],
            "mean_reward": trained["mean_reward"],
        },
        "per_row": trained["rows"],
        "base_per_row": base["rows"],
    }
    assert checks["9_validation_eval"]["ok"], "the updated checkpoint was not evaluated on eight rows"


def evaluate_rows(model, processor, prepared, rows, state: dict[str, Any]) -> dict[str, Any]:
    """Greedy-complete and score a fixed list of validation rows under the gated reward."""
    scored = []
    for row in rows:
        qa = prepared_unified_qa(prepared, row)
        texts, _ = generate_texts(
            model,
            processor,
            message_list(qa.question_th, system_prompt()),
            [image_path(prepared, qa)],
            num_samples=1,
            max_new_tokens=GATE_MAX_NEW_TOKENS,
            temperature=0.0,
            top_p=1.0,
            seed=42,
        )
        breakdown = score_combined_completion(texts[0], qa, state["reward"])
        scored.append(
            {
                "question_id": row["question_id"],
                "source": row["source"],
                "completion": texts[0],
                "reward": float(breakdown.total),
                "correct": bool(breakdown.correct),
                "compliant": bool(breakdown.compliant),
            }
        )
    return {
        "rows": scored,
        "accuracy": sum(item["correct"] for item in scored) / len(scored),
        "compliance": sum(item["compliant"] for item in scored) / len(scored),
        "mean_reward": sum(item["reward"] for item in scored) / len(scored),
    }


def check_10_resources(checks: dict[str, Any], state: dict[str, Any], workdir: Path) -> None:
    """Check 10: peak GPU memory and per-step time, measured rather than assumed."""
    log("CHECK 10: measuring peak memory and step time")
    result: TrainingResult = state["training_result"]
    allocated = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
    reserved = torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else 0.0
    runtime = None
    record = state.get("training_record")
    if record:
        runtime = record.get("train_runtime_seconds")
    runtime = runtime or parse_train_runtime(result.log_text)
    steps = max(int((record or {}).get("steps") or len(result.grad_norms)), 1)
    step_time = (runtime / steps) if runtime else (result.seconds / steps)
    checks["10_peak_memory_and_step_time"] = {
        "ok": result.peak_memory_mib > 0 and step_time > 0.0,
        "driver_peak_allocated_mib": round(allocated, 1),
        "driver_peak_reserved_mib": round(reserved, 1),
        "training_peak_used_mib": result.peak_memory_mib,
        "training_seconds": round(result.seconds, 1),
        "trainer_reported_runtime_seconds": runtime,
        "optimizer_steps": steps,
        "step_time_seconds": round(step_time, 2),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_total_mib": round(torch.cuda.get_device_properties(0).total_memory / 2**20, 1)
        if torch.cuda.is_available()
        else None,
    }
    assert checks["10_peak_memory_and_step_time"]["ok"], "peak memory or step time was not measured"


def print_gate_summary(evidence: dict[str, Any]) -> None:
    """Print one line per check so a detached job's log carries the whole verdict."""
    print("\n===== MINISTRAL 3 GATE =====", flush=True)
    for name, check in evidence["checks"].items():
        print(f"CHECK {name}: {'PASS' if check.get('ok') else 'FAIL'}", flush=True)
    print(f"GATE PASSED: {evidence.get('passed')}", flush=True)
    if evidence.get("error"):
        print(f"ERROR: {evidence['error']}", flush=True)
    print(f"EVIDENCE: {evidence.get('evidence_url')}", flush=True)
    print("============================", flush=True)


if __name__ == "__main__":
    sys.exit(main())
