"""Check whether the trained-model evaluation path preserves image inputs on Ministral 3.

The first-round adapter's LoRA B tensors are at most 9e-5 and the merged delta-W is about
2e-6 per entry, so the adapter should leave the base's logits nearly unchanged. The first-round
"trained" evaluation nevertheless produced 0.44 -> 0.255 with far longer answers, which points at the
evaluation wrapper rather than the weights. This probe loads the untouched base, then the same
backup adapter through PEFT, then the adapter merged into the base, and compares greedy answers and
logits with and without the image. A PEFT wrapper that silently drops ``pixel_values`` produces
text-only answers identical to the no-image control; the merged model is the reference for what the
trained weights actually do.
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from PIL import Image

from hfjobs.ministral_common import BASE_MODEL, WORK_REPO, load_policy, log, message_list, release_policy, system_prompt

BACKUP_PATH = "artifacts/ministral-hero-87ac465b/training"

DIAGNOSTIC_QUESTION = "ทรงกระบอกสีเทา อยู่ใกล้กล้องกว่าหรือไกลกล้องกว่า เครื่องปั่นไฟ"


def main(argv: list[str] | None = None) -> int:
    """Run the image-preservation probe and print one JSON result line."""
    parser = argparse.ArgumentParser(prog="ministral_peft_check")
    parser.add_argument("--workdir", type=Path, required=True)
    args = parser.parse_args(argv)
    workdir = args.workdir.expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    evidence: dict[str, Any] = {"phase": "peft-check", "model": BASE_MODEL, "started_at": time.strftime("%F %T")}
    try:
        adapter_dir = download_adapter(workdir / "backup")
        image = make_image()
        model, processor, _ = load_policy()
        answers = {}
        answers["base_with_image"] = generate(model, processor, image, with_image=True)
        answers["base_text_only"] = generate(model, processor, image, with_image=False)
        logits_base = completion_logprob(model, processor, image, with_image=True)
        logits_base_text = completion_logprob(model, processor, image, with_image=False)
        release_policy(model)

        model, processor, adapter_parameters = load_policy(adapter_dir=adapter_dir)
        evidence["peft_model_class"] = type(model).__name__
        evidence["base_model_class"] = type(model.base_model.model).__name__ if hasattr(model, "base_model") else None
        evidence["adapter_parameters"] = adapter_parameters
        peft = model
        answers["peft_with_image"] = generate(peft, processor, image, with_image=True)
        answers["peft_text_only"] = generate(peft, processor, image, with_image=False)
        logits_peft = completion_logprob(peft, processor, image, with_image=True)
        logits_peft_text = completion_logprob(peft, processor, image, with_image=False)
        merged = peft.merge_and_unload()
        answers["merged_with_image"] = generate(merged, processor, image, with_image=True)
        answers["merged_text_only"] = generate(merged, processor, image, with_image=False)
        logits_merged = completion_logprob(merged, processor, image, with_image=True)
        release_policy(merged)
        evidence["answers"] = answers
        evidence["similarity"] = {
            key: round(difflib.SequenceMatcher(None, answers["base_with_image"], value).ratio(), 4)
            for key, value in answers.items()
        }
        evidence["logprobs"] = {
            "base_with_image": logits_base["sum"],
            "base_text_only": logits_base_text["sum"],
            "peft_with_image": logits_peft["sum"],
            "peft_text_only": logits_peft_text["sum"],
            "merged_with_image": logits_merged["sum"],
        }
        evidence["logprob_deltas"] = {
            "peft_minus_base": round(logits_peft["sum"] - logits_base["sum"], 6),
            "merged_minus_base": round(logits_merged["sum"] - logits_base["sum"], 6),
            "textonly_minus_base": round(logits_base_text["sum"] - logits_base["sum"], 6),
        }
        evidence["verdict"] = {
            "peft_answers_match_text_only": answers["peft_with_image"] == answers["base_text_only"],
            "peft_answers_match_base": answers["peft_with_image"] == answers["base_with_image"],
            "merged_answers_match_base": answers["merged_with_image"] == answers["base_with_image"],
            "peft_logits_equal_text_only": bool(
                torch.equal(logits_peft["logits"], logits_peft_text["logits"])
            ),
            "peft_logits_equal_base": bool(torch.equal(logits_peft["logits"], logits_base["logits"])),
            "merged_logits_equal_base": bool(torch.equal(logits_merged["logits"], logits_base["logits"])),
        }
        evidence["max_logit_diff_peft_vs_base"] = round(
            float((logits_peft["logits"] - logits_base["logits"]).abs().max()), 6
        )
        evidence["max_logit_diff_merged_vs_base"] = round(
            float((logits_merged["logits"] - logits_base["logits"]).abs().max()), 6
        )
        evidence["first_row_logit_diff_peft_vs_base"] = round(
            float((logits_peft["logits"][0] - logits_base["logits"][0]).abs().max()), 6
        )
    except Exception as exc:  # noqa: BLE001 - a detached job must report the exact failure
        import traceback

        evidence["error"] = f"{type(exc).__name__}: {exc}"
        evidence["traceback"] = traceback.format_exc()
        log(f"PEFT CHECK FAILED: {evidence['error']}")
    evidence["seconds"] = round(time.time() - started, 1)
    Path(workdir / "peft_check.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n===== PEFT CHECK =====", flush=True)
    print(json.dumps(evidence, indent=1, ensure_ascii=False, default=str)[:12000], flush=True)
    print("======================", flush=True)
    return 0 if evidence.get("error") is None else 1


def download_adapter(target: Path) -> Path:
    """The backed-up first-round adapter from the private work dataset."""
    if target.exists():
        import shutil

        shutil.rmtree(target)
    snapshot_download(
        repo_id=WORK_REPO,
        repo_type="dataset",
        allow_patterns=[f"{BACKUP_PATH}/adapter/*"],
        local_dir=str(target),
    )
    return target / BACKUP_PATH / "adapter"


def make_image() -> Image.Image:
    """A deterministic synthetic 532x532 image with two shapes, a stand-in for a real photo."""
    image = Image.new("RGB", (532, 532), (196, 188, 170))
    for x in range(120, 250):
        for y in range(180, 340):
            image.putpixel((x, y), (96, 96, 104))
    for x in range(300, 470):
        for y in range(260, 430):
            image.putpixel((x, y), (150, 60, 48))
    return image


def render(processor, image: Image.Image, *, with_image: bool) -> dict[str, Any]:
    """The native-template generation inputs, with the image conversation or as a text-only control."""
    from halo.data.pipeline.vlm_rows import build_vlm_history
    from halo.data.vlm_render import render_vlm_text, run_vlm_processor

    messages = message_list(DIAGNOSTIC_QUESTION, system_prompt())
    if with_image:
        history, images = build_vlm_history(messages, [image])
        text = render_vlm_text(processor, history, add_generation_prompt=True)
        encoded = run_vlm_processor(processor, [text], [[item.pixels for item in images]], padding=True)
    else:
        text_only = [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": [{"type": "text", "text": DIAGNOSTIC_QUESTION}]},
        ]
        history, _ = build_vlm_history(text_only, None)
        text = render_vlm_text(processor, history, add_generation_prompt=True)
        encoded = run_vlm_processor(processor, [text], [()], padding=True)
    return {key: value.to("cuda") for key, value in encoded.items()}


def generate(model, processor, image: Image.Image, *, with_image: bool) -> str:
    """One greedy completion of the probe prompt; a failure is reported as text, not raised."""
    try:
        encoded = render(processor, image, with_image=with_image)
        with torch.inference_mode():
            output = model.generate(
                **encoded, max_new_tokens=128, do_sample=False, pad_token_id=processor.tokenizer.pad_token_id
            )
        new_tokens = output[:, encoded["input_ids"].shape[1] :]
        return processor.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
    except Exception as exc:  # noqa: BLE001 - one probe's failure is a result here
        return f"ERROR: {type(exc).__name__}: {exc}"


def completion_logprob(model, processor, image: Image.Image, *, with_image: bool) -> dict[str, Any]:
    """Sum log-probs of one fixed continuation, plus the raw next-token logits of its first position."""
    encoded = render(processor, image, with_image=with_image)
    completion = "ทรงกระบอกสีเทาอยู่ไกลกล้องมากกว่า\n\n<answer>ไกลกล้องกว่า</answer>"
    completion_ids = processor.tokenizer(completion, add_special_tokens=False, return_tensors="pt")["input_ids"].to(
        "cuda"
    )
    input_ids = torch.cat([encoded["input_ids"], completion_ids], dim=1)
    attention_mask = torch.ones_like(input_ids)
    vision = {key: value for key, value in encoded.items() if key not in ("input_ids", "attention_mask")}
    with torch.inference_mode():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, **vision)
        logits = outputs.logits.float()
    prompt_width = encoded["input_ids"].shape[1]
    picked = logits[0, prompt_width - 1 : prompt_width - 1 + completion_ids.shape[1]]
    log_probs = torch.log_softmax(picked, dim=-1)
    total = log_probs.gather(1, completion_ids.reshape(-1, 1)).sum()
    return {"sum": round(float(total), 6), "logits": picked.detach().cpu()}


if __name__ == "__main__":
    sys.exit(main())
