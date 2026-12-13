"""Evaluate one Muse Glimmer checkpoint on the run's fixed validation selection.

Greedy generation on the same prompt and template the rollouts use, then the project's strict and
lenient answer contracts, format compliance and Thai-language metrics, split by source. The same
script scores the untouched base model and the trained adapter, so the two numbers share one code
path, one prompt and one selection.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from PIL import Image

from thai_spatial.data.export.halo_rows import resolve_image_path
from thai_spatial.evaluation.native_scoring import load_reward_config, score_text
from thai_spatial.inference.muse_glimmer import (
    TEMPLATE_RELATIVE_PATH,
    generate_prompt_batch,
    load_model,
    load_processor,
    parse_native_turn,
    render_prompt,
)
from thai_spatial.schemas import ImageRecord, QARecord, read_jsonl


def build_parser() -> argparse.ArgumentParser:
    """The evaluation command's argument parser."""
    parser = argparse.ArgumentParser(prog="hero_muse_evaluate")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--adapter", default=None, help="trained LoRA adapter directory (default: base model)")
    parser.add_argument("--checkout-root", type=Path, default=Path("."))
    parser.add_argument("--reward-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="metrics JSON")
    parser.add_argument("--predictions", type=Path, default=None, help="per-row predictions JSONL")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8, help="evaluation rows per batched generation call")
    parser.add_argument("--attn", default=None, help="attention implementation override, e.g. flash_attention_2")
    parser.add_argument("--label", default="base", help="the run whose numbers these are")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Score every selected validation row; returns the process exit code."""
    args = build_parser().parse_args(argv)
    data_root = args.data_root.expanduser().resolve()
    selection = json.loads((data_root / "selection.json").read_text(encoding="utf-8"))
    system_prompt = (data_root / selection["prompt_path"]).read_text(encoding="utf-8").strip()
    reward_config = load_reward_config(args.reward_config)
    semantic_config = replace(reward_config, answer_matching="semantic")
    qa_by_id = {record.qa_id: record for record in read_jsonl(data_root / "records" / "qa.jsonl", QARecord)}
    image_rows = read_jsonl(data_root / "records" / "images.jsonl", ImageRecord)
    image_by_id = {record.image_id: record for record in image_rows}
    entries = selection["eval"]
    if args.limit is not None:
        entries = entries[: args.limit]
    if not entries:
        raise SystemExit("the selection holds no evaluation row")

    template_path = args.checkout_root.expanduser().resolve() / TEMPLATE_RELATIVE_PATH
    processor = load_processor(args.model, args.revision, template_path)
    model = load_model(args.model, args.revision, adapter=args.adapter, attn_implementation=args.attn)
    import torch

    torch.cuda.reset_peak_memory_stats()
    predictions: list[dict[str, Any]] = []
    generated_tokens: list[int] = []
    started = time.time()
    batches = (len(entries) + args.batch_size - 1) // args.batch_size
    for batch_index in range(batches):
        chunk = entries[batch_index * args.batch_size : (batch_index + 1) * args.batch_size]
        texts: list[str] = []
        pixels: list[Any] = []
        for entry in chunk:
            qa = qa_by_id[entry["qa_id"]]
            image_record = image_by_id[qa.image_id]
            with Image.open(resolve_image_path(image_record, data_root)) as opened:
                pixels.append(opened.convert("RGB"))
            texts.append(render_prompt(processor, system_prompt, qa.question_th))
        raws, token_groups = generate_prompt_batch(
            processor,
            model,
            texts,
            pixels,
            num_samples=1,
            temperature=1.0,
            top_p=1.0,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )
        for entry, raw_group, lengths in zip(chunk, raws, token_groups, strict=True):
            qa = qa_by_id[entry["qa_id"]]
            raw = raw_group[0]
            generated_tokens.extend(lengths)
            reply = parse_native_turn(raw)
            verdict = score_text(reply.clean_text, qa, reward_config)
            semantic = score_text(reply.clean_text, qa, semantic_config)
            predictions.append(
                {
                "qa_id": qa.qa_id,
                "question_id": entry["question_id"],
                "source": entry["source"],
                "question_th": qa.question_th,
                "answer_th": qa.answer_th,
                "answer_symbolic": qa.answer_symbolic.to_dict(),
                "raw": raw,
                "reasoning": reply.reasoning,
                "answer": reply.answer,
                "has_reasoning": reply.has_reasoning,
                "has_answer": reply.has_answer,
                "ended": reply.ended,
                "reward": verdict.reward,
                "correct": verdict.correct,
                "semantic_correct": semantic.correct,
                "compliant": verdict.compliant,
                "lenient_correct": verdict.lenient_correct,
                "thai_consistent": verdict.thai_consistent,
                "final_answer_language": verdict.final_answer_language,
                "extracted": verdict.extracted,
                "lenient_extracted": verdict.lenient_extracted,
            }
            )
        done = min((batch_index + 1) * args.batch_size, len(entries))
        print(f"evaluated {done}/{len(entries)} in {time.time() - started:.0f}s", flush=True)

    metrics = _metrics(args, predictions, generated_tokens, time.time() - started)
    metrics_path = args.output.expanduser().resolve()
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.predictions is not None:
        path = args.predictions.expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for row in predictions:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=1)[:4000], flush=True)
    print(f"metrics written to {metrics_path}", flush=True)
    print(f"peak device memory allocated GiB: {torch.cuda.max_memory_allocated() / 2**30:.2f}", flush=True)
    return 0


def _metrics(
    args: argparse.Namespace, predictions: list[dict[str, Any]], generated_tokens: list[int], seconds: float
) -> dict[str, Any]:
    """Overall and per-source rates, plus the decoding settings they were measured under."""
    return {
        "label": args.label,
        "adapter": args.adapter,
        "count": len(predictions),
        "seconds": round(seconds, 1),
        "generated_tokens": sum(generated_tokens),
        "tokens_per_second": round(sum(generated_tokens) / max(seconds, 1e-6), 1),
        "max_new_tokens": args.max_new_tokens,
        "overall": _rates(predictions),
        "by_source": {
            source: _rates([row for row in predictions if row["source"] == source])
            for source in sorted({row["source"] for row in predictions})
        },
    }


def _rates(rows: list[dict[str, Any]]) -> dict[str, float]:
    count = len(rows)
    return {
        "count": float(count),
        "strict_accuracy": sum(1 for row in rows if row["correct"]) / max(count, 1),
        "semantic_accuracy": sum(1 for row in rows if row["semantic_correct"]) / max(count, 1),
        "lenient_accuracy": sum(1 for row in rows if row["lenient_correct"]) / max(count, 1),
        "format_compliance": sum(1 for row in rows if row["compliant"]) / max(count, 1),
        "thai_language_consistency_rate": sum(1 for row in rows if row["thai_consistent"]) / max(count, 1),
        "final_answer_thai_rate": sum(row["final_answer_language"] for row in rows) / max(count, 1),
        "native_reasoning_rate": sum(1 for row in rows if row["has_reasoning"]) / max(count, 1),
        "native_answer_rate": sum(1 for row in rows if row["has_answer"]) / max(count, 1),
        "ended_rate": sum(1 for row in rows if row["ended"]) / max(count, 1),
        "reward_mean": sum(row["reward"] for row in rows) / max(count, 1),
        "mean_reasoning_chars": sum(len(row["reasoning"]) for row in rows) / max(count, 1),
    }


if __name__ == "__main__":
    sys.exit(main())
