"""Verify the Muse Glimmer prompt/completion parity fixes on one rollout's exported training rows.

Runs after ``hero_muse_rollout`` and compares, token id for token id, the three points that must agree:
the serving prompt (what the base policy sampled under), the Halo training prompt (what the trainer
tokenizes), and the rendered completion (what the loss supervises). It also proves the two P0 defects the
parity audit found are gone from this export: one BOS, never two, and no synthesized ``to=user`` answer
segment for a truncated turn. Exits nonzero on any violation, so a gate or a round stops before training.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image
from transformers import AutoConfig, GenerationConfig

from halo.data.pipeline.prompt_completion import tokenize_completions_alone
from halo.data.turn_markers import resolve_eos_token_ids
from halo.data.vlm_render import render_vlm_text, run_vlm_processor
from thai_spatial.data.export.halo_rows import resolve_image_path
from thai_spatial.inference.muse_glimmer import (
    TEMPLATE_RELATIVE_PATH,
    load_processor,
    parse_native_turn,
    prepare_single_prompt,
    render_prompt,
)
from thai_spatial.schemas import ImageRecord, QARecord, read_jsonl

#: The recipient marker of an answer segment: one per rendered answer, two when an answer is synthesized.
_ANSWER_MARKER = "to=user"

#: The assistant opener a generation prompt ends on, and every Halo-rendered completion starts on.
_OPENER_TEXT = "<|start|>assistant"


def build_parser() -> argparse.ArgumentParser:
    """The parity check's argument parser."""
    parser = argparse.ArgumentParser(prog="hero_muse_parity_gate")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--checkout-root", type=Path, default=Path("."))
    parser.add_argument("--rows", type=Path, default=None, help="training rows (default: the run's train.jsonl)")
    parser.add_argument("--samples", type=Path, default=None, help="rollout samples (default: beside the rows)")
    parser.add_argument("--max-completion-length", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True, help="parity evidence JSON")
    parser.add_argument("--show-fabricated", type=int, default=3, help="truncated turns to show the prevented render for")
    return parser


class ParityError(AssertionError):
    """A parity contract the export must satisfy, recorded before the check fails the process."""


def main(argv: list[str] | None = None) -> int:
    """Check every exported row; returns the process exit code, nonzero on a parity violation."""
    args = build_parser().parse_args(argv)
    data_root = args.data_root.expanduser().resolve()
    rows_path = args.rows or (data_root / "rl" / "offline_grpo" / "train.jsonl")
    samples_path = args.samples or rows_path.with_name("rollout.samples.jsonl")
    selection = json.loads((data_root / "selection.json").read_text(encoding="utf-8"))
    system_prompt = (data_root / selection["prompt_path"]).read_text(encoding="utf-8").strip()

    rows = _read_jsonl(rows_path)
    samples = _read_jsonl(samples_path)
    qa_by_id = {record.qa_id: record for record in read_jsonl(data_root / "records" / "qa.jsonl", QARecord)}
    image_by_id = {record.image_id: record for record in read_jsonl(data_root / "records" / "images.jsonl", ImageRecord)}
    if not rows:
        raise SystemExit("the rollout exported no training row")

    template_path = args.checkout_root.expanduser().resolve() / TEMPLATE_RELATIVE_PATH
    # load_processor raises unless the serving tokenization path carries exactly one BOS at position 0.
    processor = load_processor(args.model, args.revision, template_path)
    tokenizer = processor.tokenizer
    model_config = AutoConfig.from_pretrained(args.model, revision=args.revision)
    generation_config = GenerationConfig.from_pretrained(args.model, revision=args.revision)
    eos_token_ids = resolve_eos_token_ids(tokenizer, model_config, generation_config)
    pad_text = tokenizer.convert_ids_to_tokens(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else None
    opener_ids = tokenizer(_OPENER_TEXT, add_special_tokens=False)["input_ids"]

    answered: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for sample in samples:
        if _is_exportable(sample):
            answered[sample["qa_id"]][sample["sample_index"]] = sample
    unexportable = [sample for sample in samples if not _is_exportable(sample)]

    first_prompt = _prompt_check(rows[0], qa_by_id, image_by_id, data_root, processor, system_prompt, tokenizer)
    evidence: dict[str, Any] = {
        "rows": len(rows),
        "samples": len(samples),
        "exportable_samples": sum(len(group) for group in answered.values()),
        "unexportable_samples": len(unexportable),
        "max_completion_length": args.max_completion_length,
        "bos_token_id": tokenizer.bos_token_id,
        "first_prompt": first_prompt,
        "exported_completions": 0,
        "verbatim": 0,
        "nonverbatim": [],
        "violations": [],
        "fabricated_answer_segments": 0,
        "cap_violations": 0,
        "max_rendered_completion": 0,
        "unexportable_exported": 0,
        "prevented_fabrication": [],
    }
    exported_keys: set[tuple[str, int]] = set()
    if not first_prompt["serving_prefix_matches_training"]:
        evidence["violations"].append(
            "the serving prompt is not the training prompt plus the generation opener: "
            f"serving head {first_prompt['serving_first_8_ids']} vs training head {first_prompt['training_first_8_ids']}"
        )
    for row in rows:
        pixels = [_pixels(row)]
        prompt_text = render_vlm_text(processor, row["prompt"])
        prompt_ids = run_vlm_processor(processor, [prompt_text], [pixels])["input_ids"][0].tolist()
        _check_prompt(prompt_ids, tokenizer.bos_token_id, row["qa_id"], evidence)
        indices = sorted(answered.get(row["qa_id"], {}))
        if len(row["completions"]) != len(indices):
            raise ParityError(
                f"row {row['qa_id']} exports {len(row['completions'])} completions for {len(indices)} "
                f"answered samples"
            )
        for message, sample_index in zip(row["completions"], indices, strict=True):
            message = message[0] if isinstance(message, list) else message
            sample = answered[row["qa_id"]][sample_index]
            exported_keys.add((row["qa_id"], sample_index))
            if _message_text(message) != sample["answer"]:
                raise ParityError(
                    f"row {row['qa_id']} sample {sample_index}: the row's answer text is not the sampled "
                    f"to=user segment"
                )
            full_text = render_vlm_text(processor, [*row["prompt"], message])
            if not full_text.startswith(prompt_text):
                raise ParityError(f"row {row['qa_id']}: the template broke prompt/completion prefix parity")
            completion_text = full_text[len(prompt_text) :]
            rendered_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]
            closed_ids = tokenize_completions_alone(
                [completion_text],
                tokenizer,
                max_completion_length=args.max_completion_length,
                eos_token_ids=eos_token_ids,
            )[0]
            answer_segments = completion_text.count(_ANSWER_MARKER)
            if answer_segments != 1:
                evidence["fabricated_answer_segments"] += 1
                raise ParityError(
                    f"row {row['qa_id']} sample {sample_index}: the render carries {answer_segments} "
                    f"to=user segments, so an answer segment was synthesized"
                )
            if rendered_ids[: len(opener_ids)] != opener_ids:
                raise ParityError(f"row {row['qa_id']}: the rendered completion does not start on the assistant opener")
            sampled_ids = _sampled_ids(sample["raw"], tokenizer, pad_text)
            if rendered_ids[len(opener_ids) :] == sampled_ids:
                evidence["verbatim"] += 1
            else:
                evidence["nonverbatim"].append(
                    {
                        "qa_id": row["qa_id"],
                        "sample_index": sample_index,
                        "sampled_tokens": len(sampled_ids),
                        "rendered_tokens": len(rendered_ids) - len(opener_ids),
                        "ended": sample["ended"],
                    }
                )
            evidence["exported_completions"] += 1
            evidence["max_rendered_completion"] = max(evidence["max_rendered_completion"], len(closed_ids))
            if len(closed_ids) > args.max_completion_length:
                evidence["cap_violations"] += 1
                raise ParityError(
                    f"row {row['qa_id']} sample {sample_index}: the rendered completion is {len(closed_ids)} "
                    f"tokens against max_completion_length={args.max_completion_length}, so sampled tokens are cut"
                )

    _check_export_coverage(samples, answered, exported_keys, evidence)
    evidence["nonverbatim_count"] = len(evidence["nonverbatim"])
    evidence["verbatim_rate"] = evidence["verbatim"] / max(evidence["exported_completions"], 1)
    evidence["prevented_fabrication"] = [
        _prevented_fabrication(
            sample, qa_by_id, image_by_id, data_root, processor, system_prompt, tokenizer, opener_ids, pad_text
        )
        for sample in unexportable[: args.show_fabricated]
    ]
    evidence["ok"] = not evidence["violations"]
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in evidence.items() if key != "nonverbatim"}, ensure_ascii=False, indent=1))
    if evidence["nonverbatim"]:
        print(f"non-verbatim re-renders (whitespace or terminator normalization): {evidence['nonverbatim'][:8]}")
    if evidence["violations"]:
        print(f"PARITY_GATE FAILED: {evidence['violations']}", flush=True)
        return 1
    print("PARITY_GATE OK", flush=True)
    return 0


def _is_exportable(sample: dict[str, Any]) -> bool:
    """Whether a sampled turn carries a final answer segment the row builder can render verbatim."""
    return bool(sample["has_answer"]) and bool(sample["answer"].strip())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _message_text(message: dict[str, Any]) -> str:
    """The single text part of an exported assistant message."""
    parts = [part["text"] for part in message["content"] if part.get("type") == "text"]
    if len(parts) != 1:
        raise ParityError(f"an exported completion must carry one text part, got {len(parts)}")
    return parts[0]


def _pixels(row: dict[str, Any]) -> Image.Image:
    """The row's one image, decoded as the run stores it."""
    with Image.open(row["images"][0]) as opened:
        return opened.convert("RGB")


def _sampled_ids(raw: str, tokenizer, pad_text: str | None) -> list[int]:
    """The sampled token ids of one decoded turn, its generation padding cut off (a batch decodes the padded slice)."""
    if pad_text:
        raw = raw.split(pad_text)[0]
    return tokenizer(raw, add_special_tokens=False)["input_ids"]


def _check_prompt(prompt_ids: list[int], bos_token_id: int | None, qa_id: str, evidence: dict[str, Any]) -> None:
    """Every exported group's prompt carries exactly one BOS at position 0."""
    if bos_token_id is None or prompt_ids[0] != bos_token_id or prompt_ids.count(bos_token_id) != 1:
        evidence["violations"].append(f"row {qa_id}: the Halo training prompt carries {prompt_ids.count(bos_token_id)} BOS tokens")


def _check_export_coverage(
    samples: list[dict[str, Any]],
    answered: dict[str, dict[int, dict[str, Any]]],
    exported_keys: set[tuple[str, int]],
    evidence: dict[str, Any],
) -> None:
    """Every unexportable turn is absent, and every exportable turn left out belongs to a group under two exportable turns."""
    for sample in samples:
        key = (sample["qa_id"], sample["sample_index"])
        if not _is_exportable(sample):
            if key in exported_keys:
                evidence["unexportable_exported"] += 1
                evidence["violations"].append(f"unexportable turn {key} reached the export")
        elif key not in exported_keys and len(answered[sample["qa_id"]]) >= 2:
            evidence["violations"].append(
                f"exportable turn {key} was dropped from a group that holds enough exportable turns"
            )


def _prompt_check(
    row: dict[str, Any],
    qa_by_id: dict[str, QARecord],
    image_by_id: dict[str, ImageRecord],
    data_root: Path,
    processor,
    system_prompt: str,
    tokenizer,
) -> dict[str, Any]:
    """The serving prompt vs the Halo training prompt, token id for token id, on the first exported row."""
    qa = qa_by_id[row["qa_id"]]
    pixels = [_pixels(row)]
    training_text = render_vlm_text(processor, row["prompt"])
    training_ids = run_vlm_processor(processor, [training_text], [pixels])["input_ids"][0].tolist()
    serving_text = render_prompt(processor, system_prompt, qa.question_th)
    serving_ids = prepare_single_prompt(processor, [serving_text], pixels)[0]["input_ids"][0].tolist()
    bos_token_id = tokenizer.bos_token_id
    return {
        "qa_id": row["qa_id"],
        "serving_first_8_ids": serving_ids[:8],
        "serving_first_8_tokens": tokenizer.convert_ids_to_tokens(serving_ids[:8]),
        "training_first_8_ids": training_ids[:8],
        "bos_token_id": bos_token_id,
        "serving_bos_count": serving_ids.count(bos_token_id),
        "training_bos_count": training_ids.count(bos_token_id),
        "serving_prompt_tokens": len(serving_ids),
        "training_prompt_tokens": len(training_ids),
        "serving_generation_opener_ids": serving_ids[len(training_ids) :],
        "serving_prefix_matches_training": serving_ids[: len(training_ids)] == training_ids,
    }


def _prevented_fabrication(
    sample: dict[str, Any],
    qa_by_id: dict[str, QARecord],
    image_by_id: dict[str, ImageRecord],
    data_root: Path,
    processor,
    system_prompt: str,
    tokenizer,
    opener_ids: list[int],
    pad_text: str | None,
) -> dict[str, Any]:
    """The render the pre-fix builder would have stored for one truncated turn, and what it would have added."""
    qa = qa_by_id[sample["qa_id"]]
    image = image_by_id[qa.image_id]
    prompt = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": qa.question_th}]},
    ]
    with Image.open(resolve_image_path(image, data_root)) as opened:
        pixels = [opened.convert("RGB")]
    reply = parse_native_turn(sample["raw"])
    fabricated = {
        "role": "assistant",
        "content": [{"type": "text", "text": reply.answer or reply.clean_text}],
        "reasoning_content": reply.reasoning,
    }
    prompt_text = render_vlm_text(processor, prompt)
    full_text = render_vlm_text(processor, [*prompt, fabricated])
    completion_text = full_text[len(prompt_text) :]
    rendered_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]
    sampled_ids = _sampled_ids(sample["raw"], tokenizer, pad_text)
    return {
        "qa_id": sample["qa_id"],
        "sample_index": sample["sample_index"],
        "sampled_tokens_including_opener": len(sampled_ids) + len(opener_ids),
        "pre_fix_render_tokens": len(rendered_ids),
        "added_tokens": len(rendered_ids) - len(sampled_ids) - len(opener_ids),
        "pre_fix_answer_segments": completion_text.count(_ANSWER_MARKER),
        "exported": False,
    }


if __name__ == "__main__":
    sys.exit(main())
