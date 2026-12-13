"""Sample the base Muse Glimmer's Thai spatial rollouts and score the gated reward into GRPO rows.

This is the behaviour-policy stage of the offline GRPO run: the untouched base model samples
``num_samples`` native-format turns for every pooled prompt, the project's deterministic gated reward
scores each turn, and the rows are written in Halo's offline-GRPO image-row shape with the sampled
reasoning kept in the message's ``reasoning_content`` so the trainer renders the native
``to=self``/``to=user`` segments. The adapter is not loaded here: these are on-policy-from-base rows.

Every generated turn is also written to a samples JSONL with its raw text and all correctness
policies' verdicts, so the reward design can be diagnosed from the exact completions before a round
trains on them.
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

from thai_spatial.data.export.halo_offline_grpo import validate_offline_grpo_row
from thai_spatial.data.export.halo_rows import image_part, resolve_image_path, text_part
from thai_spatial.evaluation.native_scoring import load_reward_config, score_text
from thai_spatial.inference.muse_glimmer import (
    TEMPLATE_RELATIVE_PATH,
    NativeReply,
    generate_prompt_batch,
    load_model,
    load_processor,
    parse_native_turn,
    render_prompt,
)
from thai_spatial.schemas import ImageRecord, QARecord, read_jsonl

#: The prompt: one system turn (the run's Thai instruction) and one image+question user turn.
SYSTEM_ROLE = "system"
USER_ROLE = "user"

#: The policies a generated turn is scored under before one is written into the rewards column.
MATCHING_POLICIES = ("legacy", "strict", "semantic")


def build_parser() -> argparse.ArgumentParser:
    """The rollout command's argument parser."""
    parser = argparse.ArgumentParser(prog="hero_muse_rollout")
    parser.add_argument("--data-root", type=Path, required=True, help="prepared run root")
    parser.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--checkout-root", type=Path, default=Path("."), help="root holding jinja-templates/")
    parser.add_argument("--reward-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None, help="GRPO JSONL (default under the run root)")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="only the first N pooled prompts (smoke run)")
    parser.add_argument("--show-first", action="store_true", help="print the first prompt's raw turns (smoke run)")
    parser.add_argument("--show-samples", type=int, default=0, help="print this many scored turns")
    parser.add_argument("--batch-prompts", type=int, default=4, help="prompts per batched generation call")
    parser.add_argument("--attn", default=None, help="attention implementation override, e.g. flash_attention_2")
    parser.add_argument(
        "--reward-matching",
        default="auto",
        choices=("strict", "semantic", "auto"),
        help="correctness policy for the written rewards; auto picks semantic when it recovers >= 0.10 more turns",
    )
    parser.add_argument("--stats-output", type=Path, default=None)
    parser.add_argument("--samples-output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Sample and score every pooled prompt; returns the process exit code."""
    args = build_parser().parse_args(argv)
    data_root = args.data_root.expanduser().resolve()
    selection = json.loads((data_root / "selection.json").read_text(encoding="utf-8"))
    system_prompt = (data_root / selection["prompt_path"]).read_text(encoding="utf-8").strip()
    reward_config = load_reward_config(args.reward_config)
    semantic_config = replace(reward_config, answer_matching="semantic")

    qa_rows = read_jsonl(data_root / "records" / "qa.jsonl", QARecord)
    qa_by_id = {record.qa_id: record for record in qa_rows}
    image_rows = read_jsonl(data_root / "records" / "images.jsonl", ImageRecord)
    image_by_id = {record.image_id: record for record in image_rows}
    pool = selection["pool"]
    if args.limit is not None:
        pool = pool[: args.limit]
    if not pool:
        raise SystemExit("the selection holds no pooled prompt")

    template_path = args.checkout_root.expanduser().resolve() / TEMPLATE_RELATIVE_PATH
    processor = load_processor(args.model, args.revision, template_path)
    model = load_model(args.model, args.revision, attn_implementation=args.attn)
    print("model loaded", flush=True)

    import torch

    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    samples: list[dict[str, Any]] = []
    generated_tokens: list[int] = []
    prompt_tokens = 0
    started = time.time()
    batches = (len(pool) + args.batch_prompts - 1) // args.batch_prompts
    for batch_index in range(batches):
        chunk = pool[batch_index * args.batch_prompts : (batch_index + 1) * args.batch_prompts]
        texts: list[str] = []
        pixels: list[Any] = []
        for entry in chunk:
            qa = qa_by_id[entry["qa_id"]]
            with Image.open(resolve_image_path(image_by_id[qa.image_id], data_root)) as opened:
                pixels.append(opened.convert("RGB"))
            texts.append(render_prompt(processor, system_prompt, qa.question_th))
        if not prompt_tokens:
            prompt_tokens = _prompt_tokens(processor, texts[0], pixels[0])
            print(
                f"first prompt tokens {prompt_tokens}; batch {len(texts)} prompts x {args.num_samples} samples",
                flush=True,
            )
        groups, token_groups = generate_prompt_batch(
            processor,
            model,
            texts,
            pixels,
            num_samples=args.num_samples,
            temperature=args.temperature,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
        )
        for entry, turns, lengths in zip(chunk, groups, token_groups, strict=True):
            qa = qa_by_id[entry["qa_id"]]
            if args.show_first and batch_index == 0 and entry is chunk[0]:
                for sample_index, raw in enumerate(turns):
                    print(f"--- raw turn {sample_index} ---\n{raw}", flush=True)
            for sample_index, raw in enumerate(turns):
                samples.append(
                    _score_sample(
                        qa, entry, sample_index, raw, lengths[sample_index], prompt_tokens, reward_config,
                        semantic_config
                    )
                )
                generated_tokens.append(lengths[sample_index])
        elapsed = time.time() - started
        done_prompts = min((batch_index + 1) * args.batch_prompts, len(pool))
        print(
            f"prompts {done_prompts}/{len(pool)} samples {done_prompts * args.num_samples} "
            f"elapsed {elapsed:.0f}s eta {elapsed / done_prompts * (len(pool) - done_prompts):.0f}s",
            flush=True,
        )

    matching = _choose_matching(args.reward_matching, samples)
    print(f"reward matching policy: {matching}", flush=True)
    if args.show_samples:
        for sample in samples[: args.show_samples]:
            print(
                f"[{sample['source']}] qa={sample['qa_id']} correct(legacy/strict/semantic)="
                f"{sample['legacy_correct']}/{sample['strict_correct']}/{sample['semantic_correct']} "
                f"lenient={sample['lenient_correct']} has_answer={sample['has_answer']} ended={sample['ended']}\n"
                f"  answer: {sample['answer'][:300]!r}\n  reasoning tail: {sample['reasoning'][-300:]!r}",
                flush=True,
            )

    # A turn that never wrote a final to=user answer segment is not exportable: the pinned template closes every
    # assistant turn it renders, so storing one would supervise an answer segment the model never sampled. The
    # reward can never pay those turns either (no answer to parse), so drop them and the groups they leave
    # without a signal; ``drop_degenerate_groups: true`` drops the all-alike remainder at tokenization.
    exported_samples = [sample for sample in samples if _is_exportable(sample)]
    rows, build = _build_rows(data_root, system_prompt, pool, qa_by_id, image_by_id, exported_samples, matching)
    build["dropped_no_answer_completions"] = len(samples) - len(exported_samples)
    output = args.output or (data_root / "rl" / "offline_grpo" / "train.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            validate_offline_grpo_row(row)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats = _stats(args, samples, generated_tokens, rows, len(pool), matching, time.time() - started, build)
    stats_path = args.stats_output or output.with_name("rollout.stats.json")
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    samples_path = args.samples_output or output.with_name("rollout.samples.jsonl")
    with samples_path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(_sample_record(sample), ensure_ascii=False) + "\n")
    print(json.dumps(stats, ensure_ascii=False, indent=1)[:4000], flush=True)
    print(f"wrote {len(rows)} groups to {output}", flush=True)
    print(f"peak device memory allocated GiB: {torch.cuda.max_memory_allocated() / 2**30:.2f}", flush=True)
    return 0


def _score_sample(
    qa: QARecord,
    entry: dict[str, Any],
    sample_index: int,
    raw: str,
    tokens: int,
    prompt_tokens: int,
    reward_config: Any,
    semantic_config: Any,
) -> dict[str, Any]:
    """One generated turn parsed and scored under every correctness policy."""
    reply = parse_native_turn(raw)
    legacy_text = _legacy_clean_text(reply)
    legacy = score_text(legacy_text, qa, reward_config)
    strict = score_text(reply.clean_text, qa, reward_config)
    semantic = score_text(reply.clean_text, qa, semantic_config)
    return {
        "qa_id": qa.qa_id,
        "question_id": entry["question_id"],
        "sample_index": sample_index,
        "source": entry["source"],
        "reply": reply,
        "raw": raw,
        "reasoning": reply.reasoning,
        "answer": reply.answer,
        "has_reasoning": reply.has_reasoning,
        "has_answer": reply.has_answer,
        "ended": reply.ended,
        "tokens": tokens,
        "prompt_tokens": prompt_tokens,
        "legacy_correct": legacy.correct,
        "legacy_compliant": legacy.compliant,
        "legacy_reward": legacy.reward,
        "strict_correct": strict.correct,
        "strict_compliant": strict.compliant,
        "strict_reward": strict.reward,
        "semantic_correct": semantic.correct,
        "semantic_compliant": semantic.compliant,
        "semantic_reward": semantic.reward,
        "lenient_correct": strict.lenient_correct,
        "thai_consistent": strict.thai_consistent,
        "language_score": strict.language_score,
        "reasoning_chars": len(reply.reasoning),
        "answer_chars": len(reply.answer),
    }


def _legacy_clean_text(reply: NativeReply) -> str:
    """The pre-fix text: the whole turn, draft answer blocks included (the diagnosis baseline)."""
    parts = [part for part in (reply.reasoning, reply.answer) if part]
    return "\n\n".join(parts)


def _is_exportable(sample: dict[str, Any]) -> bool:
    """Whether one sampled turn carries a final answer segment a training row can render verbatim."""
    return bool(sample["has_answer"]) and bool(sample["answer"].strip())


def _choose_matching(mode: str, samples: list[dict[str, Any]]) -> str:
    """Pick the correctness policy the rewards column uses; ``auto`` needs a real recovery gain."""
    if mode in ("strict", "semantic"):
        return mode
    rates = {policy: _rate(samples, f"{policy}_correct") for policy in MATCHING_POLICIES}
    if rates["semantic"] >= max(0.15, rates["strict"] + 0.10):
        print(f"auto matching: semantic {rates['semantic']:.3f} vs strict {rates['strict']:.3f}", flush=True)
        return "semantic"
    return "strict"


def _prompt_tokens(processor, text: str, pixels: Image.Image) -> int:
    inputs = processor(text=[text], images=[pixels], return_tensors="pt")
    return int(inputs["input_ids"].shape[1])


def _build_rows(
    data_root: Path,
    system_prompt: str,
    pool: list[dict[str, Any]],
    qa_by_id: dict[str, QARecord],
    image_by_id: dict[str, ImageRecord],
    samples: list[dict[str, Any]],
    matching: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """One Halo offline-GRPO image row per prompt whose sampled turns can be rendered verbatim.

    A group keeps only its answered turns, holds at least two of them, and every message it stores carries
    exactly the sampled answer text: no ``to=user`` segment is ever synthesized. Returns the rows and the
    export census.
    """
    grouped_samples: dict[str, list[dict[str, Any]]] = {}
    for sample in samples:
        grouped_samples.setdefault(sample["qa_id"], []).append(sample)
    rows = []
    group_sizes: list[int] = []
    dropped_small = 0
    for entry in pool:
        qa = qa_by_id[entry["qa_id"]]
        image = image_by_id[qa.image_id]
        group = sorted(grouped_samples.get(qa.qa_id, []), key=lambda sample: sample["sample_index"])
        if len(group) < 2:
            dropped_small += 1
            continue
        # completion_message raises for a turn without a final answer segment, so a fabricated one cannot be stored.
        completions = [sample["reply"].completion_message() for sample in group]
        rows.append(
            {
                "prompt": [
                    {"role": SYSTEM_ROLE, "content": system_prompt},
                    {"role": USER_ROLE, "content": [image_part(), text_part(qa.question_th)]},
                ],
                "completions": [[message] for message in completions],
                "rewards": [sample[f"{matching}_reward"] for sample in group],
                "images": [str(resolve_image_path(image, data_root))],
                "qa_id": qa.qa_id,
                "answer": qa.answer_th,
                "answer_symbolic": qa.answer_symbolic.to_dict(),
            }
        )
        group_sizes.append(len(group))
    return rows, {
        "exported_groups": len(rows),
        "exported_completions": sum(group_sizes),
        "dropped_groups_under_two_answered": dropped_small,
        "group_size_histogram": {str(size): group_sizes.count(size) for size in sorted(set(group_sizes))},
    }


def _stats(
    args: argparse.Namespace,
    samples: list[dict[str, Any]],
    generated_tokens: list[int],
    rows: list[dict[str, Any]],
    prompts: int,
    matching: str,
    seconds: float,
    build: dict[str, Any],
) -> dict[str, Any]:
    """The rollout-stage record: every policy's correctness, format and timing, per source."""
    by_source: dict[str, dict[str, float]] = {}
    for source in sorted({sample["source"] for sample in samples}):
        subset = [sample for sample in samples if sample["source"] == source]
        by_source[source] = _rates(subset, matching)
    degenerate = sum(1 for row in rows if len(set(row["rewards"])) == 1)
    return {
        "rows": len(rows),
        "prompts": prompts,
        "samples": len(samples),
        "num_samples": args.num_samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "matching": matching,
        "seconds": round(seconds, 1),
        "generated_tokens": sum(generated_tokens),
        "tokens_per_second": round(sum(generated_tokens) / max(seconds, 1e-6), 1),
        "overall": _rates(samples, matching),
        "by_source": by_source,
        "degenerate_groups": degenerate,
        "groups_with_reasoning": sum(1 for row in rows if row["completions"][0][0].get("reasoning_content")),
        "mean_prompt_tokens": samples[0]["prompt_tokens"] if samples else 0,
        **build,
    }


def _rates(samples: list[dict[str, Any]], matching: str) -> dict[str, float]:
    count = len(samples)
    rates = {
        "count": float(count),
        "reward_mean": sum(sample[f"{matching}_reward"] for sample in samples) / max(count, 1),
        "correct_rate": _rate(samples, f"{matching}_correct"),
        "compliant_rate": _rate(samples, f"{matching}_compliant"),
        "lenient_correct_rate": _rate(samples, "lenient_correct"),
        "thai_consistent_rate": _rate(samples, "thai_consistent"),
        "native_reasoning_rate": _rate(samples, "has_reasoning"),
        "native_answer_rate": _rate(samples, "has_answer"),
        "ended_rate": _rate(samples, "ended"),
        "mean_reasoning_chars": sum(sample["reasoning_chars"] for sample in samples) / max(count, 1),
        "mean_answer_chars": sum(sample["answer_chars"] for sample in samples) / max(count, 1),
        "mean_generated_tokens": sum(sample["tokens"] for sample in samples) / max(count, 1),
    }
    for policy in MATCHING_POLICIES:
        rates[f"{policy}_correct_rate"] = _rate(samples, f"{policy}_correct")
        rates[f"{policy}_compliant_rate"] = _rate(samples, f"{policy}_compliant")
    return rates


def _rate(samples: list[dict[str, Any]], field: str) -> float:
    return sum(1 for sample in samples if sample[field]) / max(len(samples), 1)


def _sample_record(sample: dict[str, Any]) -> dict[str, Any]:
    """One samples-JSONL row: the raw text and every verdict, without the reply object."""
    return {
        "qa_id": sample["qa_id"],
        "question_id": sample["question_id"],
        "sample_index": sample["sample_index"],
        "source": sample["source"],
        "raw": sample["raw"],
        "reasoning": sample["reasoning"],
        "answer": sample["answer"],
        "has_reasoning": sample["has_reasoning"],
        "has_answer": sample["has_answer"],
        "ended": sample["ended"],
        "tokens": sample["tokens"],
        "legacy_correct": sample["legacy_correct"],
        "legacy_compliant": sample["legacy_compliant"],
        "strict_correct": sample["strict_correct"],
        "strict_compliant": sample["strict_compliant"],
        "semantic_correct": sample["semantic_correct"],
        "semantic_compliant": sample["semantic_compliant"],
        "lenient_correct": sample["lenient_correct"],
        "thai_consistent": sample["thai_consistent"],
        "language_score": sample["language_score"],
        "reasoning_chars": sample["reasoning_chars"],
        "answer_chars": sample["answer_chars"],
    }


if __name__ == "__main__":
    sys.exit(main())
