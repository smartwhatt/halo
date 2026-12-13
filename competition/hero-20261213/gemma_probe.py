#!/usr/bin/env python
"""One-image-row feasibility probe for google/gemma-4-E4B-it on one H200 through Halo's loader.

Stages, each recorded independently so a failure is evidence rather than a dead run:
Halo load -> processor -> image-token expansion -> Thai generation -> image-effect forward -> LoRA backward.

Run inside the Halo image from the repo root:
    torchrun --nproc_per_node=1 competition/hero-20261213/gemma_probe.py
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
import traceback

import torch
from PIL import Image, ImageDraw

MODEL_ID = "google/gemma-4-E4B-it"
THAI_PROMPT = "ภาพนี้มีอะไรบ้าง? ตอบเป็นภาษาไทยสั้น ๆ"
THAI_ANSWER = "ภาพนี้เป็นภาพวาดง่าย ๆ มีฟ้าด้านบน หญ้าด้านล่าง และรูปทรงสีต่าง ๆ อยู่ตรงกลาง"
OUT_JSON = "/workspace/gemma_probe.json"
RESULTS: dict = {}
T0 = time.time()


def record(stage: str, ok: bool, **extra) -> None:
    RESULTS[stage] = {"ok": ok, "seconds": round(time.time() - T0, 1), **extra}
    print(f"\n### STAGE {stage}: {'OK' if ok else 'FAILED'} :: "
          f"{json.dumps(extra, ensure_ascii=False, default=str)[:3000]}", flush=True)


def failed(stage: str, exc: BaseException) -> None:
    record(stage, False, error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-3000:])


def gpu_gb() -> float:
    return torch.cuda.max_memory_allocated() / 2**30


def scene(variant: int) -> Image.Image:
    """A deterministic synthetic spatial scene: sky/ground split, one circle left, one square right."""
    image = Image.new("RGB", (448, 448), (135, 206, 235))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 280, 448, 448], fill=(34, 139, 34))
    if variant == 0:
        draw.ellipse([60, 150, 190, 280], fill=(220, 20, 60))
        draw.rectangle([270, 160, 390, 270], fill=(255, 215, 0))
        draw.text((200, 20), "A", fill=(0, 0, 0))
    else:
        draw.rectangle([60, 150, 190, 280], fill=(220, 20, 60))
        draw.ellipse([270, 160, 390, 270], fill=(255, 215, 0))
        draw.text((200, 20), "B", fill=(0, 0, 0))
    return image


def move_inputs(inputs: dict) -> dict:
    moved = {}
    for key, value in inputs.items():
        if torch.is_tensor(value):
            value = value.to("cuda")
            if torch.is_floating_point(value):
                value = value.to(torch.bfloat16)
        moved[key] = value
    return moved


def image_row(processor, messages, image: Image.Image) -> dict:
    """Render a conversation with <|image|> and hand the pixels to the checkpoint's own processor."""
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    try:
        inputs = processor(text=[rendered], images=[image], return_tensors="pt")
    except TypeError:
        inputs = processor(images=[image], text=[rendered], return_tensors="pt")
    return move_inputs(inputs)


def print_model_facts(model) -> None:
    text_config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    tower_params = {}
    try:
        from halo.models.introspection.module_tree import media_module_names

        towers = media_module_names(model)
        tower_params = {name: sum(p.numel() for p in model.get_submodule(name).parameters()) for name in towers}
    except Exception as exc:  # the loader path is what is under test; a helper failure only loses detail
        towers = f"{type(exc).__name__}: {exc}"
    try:
        from halo.models.attention.selection import effective_attn_implementation

        attn = effective_attn_implementation(model.config)
    except Exception as exc:
        attn = f"{type(exc).__name__}: {exc}"
    print(f"model class            : {type(model).__name__}")
    print(f"model_type             : {model.config.model_type}")
    print(f"architectures          : {model.config.architectures}")
    print(f"parameters             : {sum(p.numel() for p in model.parameters()):,}")
    print(f"param dtype            : {next(model.parameters()).dtype}")
    print(f"text model_type        : {getattr(text_config, 'model_type', None)}")
    print(f"text layers            : {getattr(text_config, 'num_hidden_layers', None)}")
    print(f"enable_moe_block       : {getattr(text_config, 'enable_moe_block', None)}")
    print(f"num_experts            : {getattr(text_config, 'num_experts', None)}")
    print(f"global_head_dim        : {getattr(text_config, 'global_head_dim', None)}")
    print(f"attn implementation    : {attn}")
    print(f"media modules          : {tower_params}")
    print(f"vision_config present  : {getattr(model.config, 'vision_config', None) is not None}")
    print(f"audio_config present   : {getattr(model.config, 'audio_config', None) is not None}")
    print(f"image_token_id         : {getattr(model.config, 'image_token_id', None)}")
    print(f"vision_soft_tok/image  : {getattr(model.config, 'vision_soft_tokens_per_image', None)}")
    record("model_facts", True, class_name=type(model).__name__, params=sum(p.numel() for p in model.parameters()),
           text_layers=getattr(text_config, "num_hidden_layers", None),
           enable_moe_block=getattr(text_config, "enable_moe_block", None),
           num_experts=getattr(text_config, "num_experts", None), attn=str(attn), media_modules=tower_params,
           has_vision_config=getattr(model.config, "vision_config", None) is not None,
           has_audio_config=getattr(model.config, "audio_config", None) is not None)


def load_with_halo():
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.model_loading.parallel.loader import load_distributed_model
    from halo.runtime.process_group import init_distributed

    init_distributed()
    started = time.time()
    model, tokenizer = load_distributed_model(
        MODEL_ID,
        ParallelismConfig(ep_size=1),
        dtype=torch.bfloat16,
        trust_remote_code=False,
        use_liger_kernel=False,
    )
    record("halo_load", True, seconds=round(time.time() - started, 1), tokenizer_class=type(tokenizer).__name__,
           peak_alloc_gb=round(gpu_gb(), 2))
    return model


def load_with_transformers():
    import transformers

    started = time.time()
    last_exc: BaseException | None = None
    for name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForVision2Seq"):
        auto_class = getattr(transformers, name, None)
        if auto_class is None:
            print(f"{name} absent from transformers {transformers.__version__}")
            continue
        try:
            model = auto_class.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to("cuda")
            record("transformers_load", True, auto_class=name, seconds=round(time.time() - started, 1),
                   peak_alloc_gb=round(gpu_gb(), 2))
            return model
        except Exception as exc:  # try the next Auto* spelling
            last_exc = exc
            print(f"{name}.from_pretrained failed: {type(exc).__name__}: {exc}")
    raise RuntimeError(f"no transformers auto class could load {MODEL_ID}: {last_exc}")


def probe_row(processor, model) -> None:
    """Image-token expansion, one Thai generation, and an image-effect forward, on the loaded model."""
    img_a, img_b = scene(0), scene(1)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": THAI_PROMPT}]}]
    try:
        rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
    except (TypeError, ValueError):
        rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    print(f"RENDERED PROMPT:\n{rendered}\n")
    try:
        inputs_a = processor(text=[rendered], images=[img_a], return_tensors="pt")
    except TypeError:
        inputs_a = processor(images=[img_a], text=[rendered], return_tensors="pt")
    input_len = inputs_a["input_ids"].shape[-1]
    image_token_id = getattr(model.config, "image_token_id", None)
    image_tokens = int((inputs_a["input_ids"] == image_token_id).sum()) if image_token_id is not None else None
    record("processor_image_row", True, processor_class=type(processor).__name__,
           image_processor_class=type(getattr(processor, "image_processor", None)).__name__,
           input_len=input_len, image_token_id=image_token_id, image_tokens=image_tokens,
           vision_soft_tokens_per_image=getattr(model.config, "vision_soft_tokens_per_image", None),
           batch_keys=sorted(inputs_a))
    print(f"input_len={input_len} image_tokens={image_tokens} keys={sorted(inputs_a)}")

    inputs_a = move_inputs(inputs_a)
    model.config.use_cache = True
    started = time.time()
    with torch.inference_mode():
        outputs = model.generate(**inputs_a, max_new_tokens=64, do_sample=False)
    reply = processor.batch_decode(outputs[:, input_len:], skip_special_tokens=True)[0]
    raw = processor.batch_decode(outputs[:, input_len:], skip_special_tokens=False)[0]
    record("generate", True, seconds=round(time.time() - started, 1), thai_reply=reply, raw_reply=raw[:600],
           new_tokens=int(outputs.shape[-1] - input_len), peak_alloc_gb=round(gpu_gb(), 2))
    print(f"THAI GENERATION: {reply}")

    try:
        inputs_b = processor(text=[rendered], images=[img_b], return_tensors="pt")
    except TypeError:
        inputs_b = processor(images=[img_b], text=[rendered], return_tensors="pt")
    inputs_b = move_inputs(inputs_b)
    model.config.use_cache = False
    with torch.inference_mode():
        logits_a = model(**inputs_a, use_cache=False).logits[0, -1].float()
        logits_b = model(**inputs_b, use_cache=False).logits[0, -1].float()
    diff = (logits_a - logits_b).abs()
    record("image_effect", True, max_abs_logit_diff=round(diff.max().item(), 5),
           mean_abs_logit_diff=round(diff.mean().item(), 5),
           argmax_a=int(logits_a.argmax()), argmax_b=int(logits_b.argmax()))


def probe_lora_backward(processor, model) -> None:
    """One PEFT LoRA backward on the image row: the image conditions a trainable loss."""
    from peft import LoraConfig, get_peft_model

    attn_names = [name for name, _ in model.named_modules()
                  if name.endswith(("q_proj", "k_proj", "v_proj", "o_proj"))]
    language = [name for name in attn_names if "language_model" in name]
    record("lora_module_scan", True, attn_projection_modules=len(attn_names), language_model_modules=len(language),
           other_tower_modules=len(attn_names) - len(language), sample_language_names=language[:3])

    target = r".*language_model\..*\.(q_proj|k_proj|v_proj|o_proj)$"
    lora_config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=target, task_type=None)
    peft_model = get_peft_model(model, lora_config)
    adapted = [name for name, _ in peft_model.named_modules() if "lora_A" in name]
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    record("lora_apply", True, adapted_modules=len(adapted), trainable_params=trainable)
    if not adapted:
        raise RuntimeError("PEFT adapted no module with the language-model target regex")

    img = scene(0)
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": THAI_PROMPT}]},
        {"role": "assistant", "content": THAI_ANSWER},
    ]
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    try:
        inputs = processor(text=[rendered], images=[img], return_tensors="pt")
    except TypeError:
        inputs = processor(images=[img], text=[rendered], return_tensors="pt")
    inputs = move_inputs(inputs)
    labels = inputs["input_ids"].clone()
    image_token_id = getattr(peft_model.config, "image_token_id", None)
    if image_token_id is not None:
        labels[inputs["input_ids"] == image_token_id] = -100
    labels[..., 0] = -100
    peft_model.config.use_cache = False
    peft_model.train()
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    loss = peft_model(**inputs, labels=labels).loss
    loss.backward()
    grads = [p.grad.detach().float() for p in peft_model.parameters() if p.requires_grad and p.grad is not None]
    grad_norm = torch.sqrt(sum((g * g).sum() for g in grads)).item() if grads else 0.0
    record("lora_backward", True, seconds=round(time.time() - started, 1), loss=round(loss.item(), 5),
           grad_norm=round(grad_norm, 5), params_with_grad=len(grads), peak_alloc_gb=round(gpu_gb(), 2),
           labels_masked=bool((labels == -100).any()))
    print(f"LOSS={loss.item():.5f} GRAD_NORM={grad_norm:.5f} peaks={gpu_gb():.2f} GiB")


def main() -> int:
    torch.cuda.reset_peak_memory_stats()
    print(f"torch={torch.__version__} cuda={torch.version.cuda} transformers probe start", flush=True)
    import transformers

    print(f"transformers={transformers.__version__} gpu={torch.cuda.get_device_name(0)} "
          f"total_mem={torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB "
          f"HF_TOKEN_set={bool(os.environ.get('HF_TOKEN'))} HF_HOME={os.environ.get('HF_HOME')}", flush=True)
    print(f"has AutoModelForMultimodalLM={hasattr(transformers, 'AutoModelForMultimodalLM')} "
          f"has AutoModelForImageTextToText={hasattr(transformers, 'AutoModelForImageTextToText')}", flush=True)

    from transformers import AutoProcessor

    try:
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        record("processor_load", True, processor_class=type(processor).__name__,
               image_processor_class=type(getattr(processor, "image_processor", None)).__name__,
               tokenizer_class=type(getattr(processor, "tokenizer", None)).__name__,
               vocab_size=getattr(getattr(processor, "tokenizer", None), "vocab_size", None))
        print(f"PROCESSOR={type(processor).__name__} image_processor={type(getattr(processor, 'image_processor', None)).__name__}",
              flush=True)
    except Exception as exc:
        failed("processor_load", exc)
        print("EXACT PROCESSOR ERROR:\n" + traceback.format_exc(), flush=True)
        RESULTS["summary"] = {"verdict": "infeasible", "stage_failed": "processor_load"}
        _write_json()
        return 1

    model = None
    try:
        model = load_with_halo()
        print_model_facts(model)
    except Exception as exc:
        failed("halo_load", exc)
        print("EXACT HALO LOAD ERROR:\n" + traceback.format_exc(), flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        try:
            model = load_with_transformers()
            print_model_facts(model)
        except Exception as exc2:
            failed("transformers_load", exc2)
            print("EXACT TRANSFORMERS LOAD ERROR:\n" + traceback.format_exc(), flush=True)

    if model is None:
        RESULTS["summary"] = {"verdict": "infeasible", "stage_failed": "load"}
        _write_json()
        return 1

    try:
        probe_row(processor, model)
    except Exception as exc:
        failed("image_row", exc)
        print("EXACT IMAGE ROW ERROR:\n" + traceback.format_exc(), flush=True)

    try:
        probe_lora_backward(processor, model)
    except Exception as exc:
        failed("lora_backward", exc)
        print("EXACT LORA BACKWARD ERROR:\n" + traceback.format_exc(), flush=True)

    RESULTS["summary"] = {
        "halo_loader": RESULTS.get("halo_load", {}).get("ok", False),
        "processor": RESULTS.get("processor_load", {}).get("ok", False),
        "image_row": RESULTS.get("processor_image_row", {}).get("ok", False),
        "generate": RESULTS.get("generate", {}).get("ok", False),
        "lora_backward": RESULTS.get("lora_backward", {}).get("ok", False),
        "total_seconds": round(time.time() - T0, 1),
        "peak_alloc_gb": round(gpu_gb(), 2),
    }
    _write_json()
    return 0 if all(RESULTS["summary"].get(key) for key in
                    ("processor", "image_row", "generate", "lora_backward")) else 2


def _write_json() -> None:
    print("\n===SUMMARY_JSON===")
    print(json.dumps(RESULTS, ensure_ascii=False, indent=1, default=str))
    with open(OUT_JSON, "w", encoding="utf-8") as handle:
        json.dump(RESULTS, handle, ensure_ascii=False, indent=1, default=str)
    print(f"summary written to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
