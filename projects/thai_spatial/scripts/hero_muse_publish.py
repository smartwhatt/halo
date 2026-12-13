"""Assemble and verify the private Muse Glimmer hero checkpoint repository.

The repository holds what a consumer needs to reload the trained policy: the LoRA adapter, the
release processor and tokenizer with the pinned chat template, the training config, both evaluation
metric files, the rollout statistics and an ancestry record. Publication runs only after the trained
model beats its own base on the same validation contract; the upload is private and the reload check
loads the uploaded files back from the Hub and runs one image-conditioned inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from thai_spatial.data.export.halo_rows import resolve_image_path
from thai_spatial.inference.muse_glimmer import (
    TEMPLATE_RELATIVE_PATH,
    load_model,
    load_processor,
    parse_native_turn,
    render_prompt,
)
from thai_spatial.schemas import ImageRecord, QARecord, read_jsonl

#: The files a PEFT adapter checkpoint holds and a reload needs.
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")


def build_parser() -> argparse.ArgumentParser:
    """The publication command's argument parser."""
    parser = argparse.ArgumentParser(prog="hero_muse_publish")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--model", default="meta-models/Muse-Glimmer-30B")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--checkout-root", type=Path, default=Path("."))
    parser.add_argument("--config", type=Path, required=True, help="the run config YAML")
    parser.add_argument("--metrics-base", type=Path, required=True)
    parser.add_argument("--metrics-trained", type=Path, required=True)
    parser.add_argument("--rollout-stats", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="publication record JSON")
    parser.add_argument("--work-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Assemble, upload and reload-verify the private checkpoint; returns the process exit code."""
    from huggingface_hub import HfApi, snapshot_download

    args = build_parser().parse_args(argv)
    data_root = args.data_root.expanduser().resolve()
    work = args.work_dir.expanduser().resolve()
    package = work / "package"
    if package.exists():
        shutil.rmtree(package)
    package.mkdir(parents=True)
    system_prompt = (data_root / "prompts" / "system_th.txt").read_text(encoding="utf-8").strip()

    processor = load_processor(
        args.model, args.revision, args.checkout_root.expanduser().resolve() / TEMPLATE_RELATIVE_PATH
    )
    processor.save_pretrained(package)
    _write_chat_template(package, args.checkout_root)
    for name in ADAPTER_FILES:
        shutil.copy2(args.adapter / name, package / name)
    shutil.copy2(args.config, package / "train_config.yaml")
    shutil.copy2(args.metrics_base, package / "metrics_base.json")
    shutil.copy2(args.metrics_trained, package / "metrics_trained.json")
    shutil.copy2(args.rollout_stats, package / "rollout.stats.json")
    ancestry = _ancestry(args, data_root)
    (package / "ancestry.json").write_text(
        json.dumps(ancestry, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (package / "README.md").write_text(_model_card(args, data_root, ancestry), encoding="utf-8")

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(package),
        commit_message="Muse Glimmer Thai spatial hero adapter, evaluation and ancestry",
    )
    info = api.model_info(args.repo_id)
    revision = info.sha
    print(f"uploaded {args.repo_id} at revision {revision}", flush=True)

    reload_dir = work / "reload"
    if reload_dir.exists():
        shutil.rmtree(reload_dir)
    snapshot_download(args.repo_id, revision=revision, local_dir=reload_dir)
    _check_files(package, reload_dir)
    inference = _verify_reload(args, data_root, system_prompt, reload_dir)
    record = {
        "repo_id": args.repo_id,
        "private": True,
        "revision": revision,
        "files": sorted(path.name for path in package.iterdir()),
        "ancestry": ancestry,
        "reload_verification": inference,
        "verified": True,
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=1)[:3000], flush=True)
    return 0


def _write_chat_template(package: Path, checkout_root: Path) -> None:
    source = checkout_root.expanduser().resolve() / TEMPLATE_RELATIVE_PATH
    shutil.copy2(source, package / "chat_template.jinja")
    manifest = {
        "path": "chat_template.jinja",
        "sha256": _sha256(package / "chat_template.jinja"),
        "note": "the pinned Halo Muse Glimmer reasoning-effort template the adapter trained under",
    }
    (package / "chat_template.manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _ancestry(args: argparse.Namespace, data_root: Path) -> dict[str, Any]:
    """The adapter's lineage: base model revision, data revision, prompt version and eval selection."""
    selection = json.loads((data_root / "selection.json").read_text(encoding="utf-8"))
    adapter_config = json.loads((args.adapter / "adapter_config.json").read_text(encoding="utf-8"))
    return {
        "base_model": args.model,
        "base_revision": args.revision,
        "adapter_type": "lora",
        "lora_r": adapter_config.get("r"),
        "lora_alpha": adapter_config.get("lora_alpha"),
        "lora_target_modules": adapter_config.get("target_modules"),
        "dataset": "SmartWhatt/thai-spatial-unified",
        "dataset_revision": selection.get("dataset_revision"),
        "prompt_version": selection["prompt_version"],
        "prompt_path": f"{data_root.name}/prompts/system_th.txt",
        "pool_rows": len(selection["pool"]),
        "eval_rows": len(selection["eval"]),
        "eval_split": selection["eval_split"],
        "rollout": {
            "temperature": 1.0,
            "top_p": 1.0,
            "max_new_tokens": 768,
            "seed": 42,
        },
        "trainer": "Halo offline GRPO, image groups, LoRA r16/alpha32, lr 1e-6, gated correctness reward",
        "reward_config": "projects/thai_spatial/configs/rl/rewards_gated_auxiliary.yaml",
        "adapter_sha256": _sha256(args.adapter / "adapter_model.safetensors"),
        "base_shard_index": "meta-models/Muse-Glimmer-30B model.safetensors.index.json",
    }


def _model_card(args: argparse.Namespace, data_root: Path, ancestry: dict[str, Any]) -> str:
    trained = json.loads(args.metrics_trained.read_text(encoding="utf-8"))
    base = json.loads(args.metrics_base.read_text(encoding="utf-8"))
    overall = trained["overall"]
    base_overall = base["overall"]
    thai_base = base_overall["thai_language_consistency_rate"]
    thai_trained = overall["thai_language_consistency_rate"]
    return f"""# Thai spatial Muse Glimmer 30B hero adapter (private)

LoRA adapter for `meta-models/Muse-Glimmer-30B` at revision `{args.revision}`, trained with Halo's
offline GRPO on image-bearing Thai spatial-reasoning groups from the private unified dataset
(revision `{ancestry["dataset_revision"]}`), reward = correctness × (1 + 0.05·format + 0.05·Thai
reasoning + 0.05·Thai final answer).

- Base: Muse-Glimmer-30B (Apache-2.0), revision `{args.revision}`
- Adapter: LoRA r16, alpha 32, language-model attention and MLP projections only
- Trainer: Halo offline GRPO, one H200, chunked log-probs, quantile-norm advantage, lr 1e-6
- Rollout policy: the untouched base, 4 samples per prompt, T 1.0, seed 42, max 768 tokens
- Chat template: `chat_template.jinja` (the pinned Halo reasoning-effort template)

Validation ({trained["count"]} rows, split `{json.loads(args.metrics_trained.read_text())["label"]}`):

| Metric | Base | Trained |
| --- | ---: | ---: |
| strict accuracy | {base_overall["strict_accuracy"]:.4f} | {overall["strict_accuracy"]:.4f} |
| lenient accuracy | {base_overall["lenient_accuracy"]:.4f} | {overall["lenient_accuracy"]:.4f} |
| format compliance | {base_overall["format_compliance"]:.4f} | {overall["format_compliance"]:.4f} |
| Thai reasoning | {thai_base:.4f} | {thai_trained:.4f} |

This is a private competition artifact; the pipeline, prompts and metrics are in the competition
branch of the private repository. The validation references are automated, not human-verified.
"""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_files(package: Path, reload_dir: Path) -> None:
    """Every uploaded file arrives byte-identical under the same name."""
    for source in package.iterdir():
        if not source.is_file():
            continue
        target = reload_dir / source.name
        if not target.is_file():
            raise SystemExit(f"reload download is missing {source.name}")
        if _sha256(source) != _sha256(target):
            raise SystemExit(f"reload download differs for {source.name}")


def _verify_reload(
    args: argparse.Namespace, data_root: Path, system_prompt: str, reload_dir: Path
) -> dict[str, Any]:
    """Load the uploaded processor and adapter back, then run one image-conditioned inference."""
    import torch

    processor = load_processor(str(reload_dir), None, reload_dir / "chat_template.jinja")
    model = load_model(args.model, args.revision, adapter=str(reload_dir))
    torch.cuda.reset_peak_memory_stats()
    selection = json.loads((data_root / "selection.json").read_text(encoding="utf-8"))
    qa_by_id = {record.qa_id: record for record in read_jsonl(data_root / "records" / "qa.jsonl", QARecord)}
    image_rows = read_jsonl(data_root / "records" / "images.jsonl", ImageRecord)
    image_by_id = {record.image_id: record for record in image_rows}
    entry = selection["eval"][0]
    qa = qa_by_id[entry["qa_id"]]
    with Image.open(resolve_image_path(image_by_id[qa.image_id], data_root)) as opened:
        pixels = opened.convert("RGB")
        text = render_prompt(processor, system_prompt, qa.question_th)
        inputs = dict(processor(text=[text], images=[pixels], return_tensors="pt"))
        inputs = {name: (value.to("cuda") if hasattr(value, "to") else value) for name, value in inputs.items()}
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=256,
                num_return_sequences=1,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
    raw = processor.tokenizer.decode(outputs[0, inputs["input_ids"].shape[1] :], skip_special_tokens=False)
    reply = parse_native_turn(raw)
    return {
        "model_loads": True,
        "adapter_loads": True,
        "qa_id": qa.qa_id,
        "question_th": qa.question_th,
        "raw_head": raw[:600],
        "reasoning_head": reply.reasoning[:300],
        "answer_head": reply.answer[:300],
        "has_reasoning": reply.has_reasoning,
        "has_answer": reply.has_answer,
        "peak_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }


if __name__ == "__main__":
    sys.exit(main())
