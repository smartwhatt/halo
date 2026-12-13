"""Publish the frozen real-image adapters and merged checkpoint to private Hugging Face repositories.

The script is the *publication* stage's body: it runs inside the pinned Halo 1.3.1 image on a Modal CPU
worker, stages what is published, proves the adapter ancestry by re-running Halo's own streaming merge
from the published repositories, uploads three private repositories, and writes a publication record.

Ancestry it proves before merging:

    Qwen/Qwen3.5-4B (revision base)
      + SFT LoRA adapter            -> mixed-SFT merged checkpoint
          + RL LoRA adapter         -> final merged checkpoint (published)

The RL adapter is a delta trained against the mixed-SFT *merged* weights, not a cumulative adapter on
the base model: its ``adapter_config.base_model_name_or_path`` is the merged-SFT directory, and the SFT
update must be applied exactly once before it. The verification merges the SFT adapter first, then the
RL adapter, and requires the weight shards to match the training-time merged checkpoint byte for byte.

    python -m scripts.publish_checkpoints --job ${HALO_DATA_ROOT}/r2/runs/<experiment>/publish-<stamp>/job.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

HALO_MERGE_SCRIPT = "/workspace/scripts/after_training/merge_peft_adapters.py"

#: Files an adapter repository carries besides the weights; the trainer's scheduler/optimizer state is not
#: part of a servable or continuable artifact.
ADAPTER_REPO_FILES: tuple[str, ...] = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
)

#: Merged-checkpoint files compared between the training-time merge and the reproduction merge.
MERGED_WEIGHT_FILES = ("model.safetensors.index.json", "config.json", "chat_template.jinja")

#: Merged-checkpoint files that must exist for a servable multimodal model.
REQUIRED_MERGED_FILES = (
    "config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def utc_now() -> str:
    """The current UTC instant in the run-record format."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@dataclass(frozen=True)
class AdapterFacts:
    """The ancestry metadata one PEFT adapter carries, plus its weight checksum."""

    path: str
    base_model_name_or_path: str
    base_revision: str | None
    peft_type: str
    rank: int | None
    alpha: int | None
    target_modules: str | None
    task_type: str | None
    adapter_sha256: str
    adapter_bytes: int

    def to_dict(self) -> dict[str, Any]:
        """A JSON-safe view for the publication record and the ancestry document."""
        return {
            "path": self.path,
            "base_model_name_or_path": self.base_model_name_or_path,
            "base_revision": self.base_revision,
            "peft_type": self.peft_type,
            "rank": self.rank,
            "alpha": self.alpha,
            "target_modules": self.target_modules,
            "task_type": self.task_type,
            "adapter_sha256": self.adapter_sha256,
            "adapter_bytes": self.adapter_bytes,
        }


def sha256_file(path: str | Path) -> str:
    """Stream one file through SHA-256."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def read_adapter_facts(adapter_dir: str | Path) -> AdapterFacts:
    """Read and validate the files of one PEFT adapter directory."""
    directory = Path(adapter_dir)
    config_path = directory / "adapter_config.json"
    weights_path = directory / "adapter_model.safetensors"
    if not config_path.is_file():
        raise FileNotFoundError(f"{directory} has no adapter_config.json")
    if not weights_path.is_file():
        raise FileNotFoundError(f"{directory} has no adapter_model.safetensors")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    base = config.get("base_model_name_or_path")
    if not isinstance(base, str) or not base:
        raise ValueError(f"{config_path} has no base_model_name_or_path")
    return AdapterFacts(
        path=str(directory),
        base_model_name_or_path=base,
        base_revision=config.get("revision"),
        peft_type=str(config.get("peft_type", "")),
        rank=config.get("r"),
        alpha=config.get("lora_alpha"),
        target_modules=config.get("target_modules"),
        task_type=config.get("task_type"),
        adapter_sha256=sha256_file(weights_path),
        adapter_bytes=weights_path.stat().st_size,
    )


def validate_adapter_ancestry(
    base_hub_id: str,
    base_revision: str,
    sft: AdapterFacts,
    rl: AdapterFacts,
    training_sft_merged: str,
) -> dict[str, Any]:
    """Refuse a publication whose adapters do not form `base -> SFT -> merged SFT -> RL delta`.

    Returns the ancestry verdict, naming the RL adapter as a delta on the merged SFT checkpoint so a
    consumer never stacks both adapters on the base model.
    """
    if sft.base_model_name_or_path != base_hub_id:
        raise ValueError(
            f"the SFT adapter's base is {sft.base_model_name_or_path!r}, expected the base hub id {base_hub_id!r}"
        )
    if sft.base_revision != base_revision:
        raise ValueError(f"the SFT adapter's base revision is {sft.base_revision!r}, expected {base_revision!r}")
    declared = Path(rl.base_model_name_or_path)
    expected = Path(training_sft_merged)
    rl_base = str(declared.resolve()) if declared.is_absolute() else rl.base_model_name_or_path
    matches_reference = (
        rl_base.rstrip("/") == str(expected.resolve()).rstrip("/")
        if declared.is_absolute()
        else rl_base.rstrip("/") == training_sft_merged.rstrip("/")
    )
    if not matches_reference:
        raise ValueError(
            "the RL adapter's base is "
            f"{rl.base_model_name_or_path!r}, not the mixed-SFT merged checkpoint {training_sft_merged!r}; "
            "it is not the SFT+RL delta this publication promises"
        )
    return {
        "verdict": "rl_adapter_is_a_delta_on_the_merged_sft_checkpoint",
        "base": {"hub_id": base_hub_id, "revision": base_revision},
        "sft_adapter": sft.to_dict(),
        "rl_adapter": rl.to_dict(),
        "merged_sft_reference": str(training_sft_merged),
        "apply_order": [
            "merge the SFT adapter into the base model (gives the mixed-SFT merged checkpoint)",
            "merge the RL adapter into that merged checkpoint (gives the final model)",
        ],
        "warning": (
            "do not merge both adapters into the base model at once; the RL update trains against the "
            "SFT-merged weights"
        ),
    }


def copy_adapter_repo_files(adapter_dir: str | Path, target_dir: str | Path) -> list[str]:
    """Copy the servable adapter files into a repository staging directory; returns the copied names."""
    source = Path(adapter_dir)
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for name in ADAPTER_REPO_FILES:
        candidate = source / name
        if not candidate.is_file():
            raise FileNotFoundError(f"{source} is missing {name}; the adapter repository would be incomplete")
        shutil.copyfile(candidate, target / name)
        copied.append(name)
    return copied


def tree_checksums(directory: str | Path, names: Sequence[str] | None = None) -> dict[str, dict[str, Any]]:
    """SHA-256 and size of every regular file (or only `names`) under one directory, relative to it."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a directory")
    selected = sorted(root.rglob("*") if names is None else (root / name for name in names))
    facts: dict[str, dict[str, Any]] = {}
    for path in selected:
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        facts[relative] = {"size": path.stat().st_size, "sha256": sha256_file(path)}
    return facts


def _run_halo_merge(adapter_dir: Path, output_dir: Path, log_path: Path) -> None:
    """Run Halo's own streaming merge script against one adapter."""
    command = [
        sys.executable,
        HALO_MERGE_SCRIPT,
        "--adapter_dir",
        str(adapter_dir),
        "--output_dir",
        str(output_dir),
        "--streaming",
    ]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = "/workspace"  # Halo's own scripts package, never the project's
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(
            command, env=environment, stdout=log, stderr=subprocess.STDOUT, cwd="/workspace", check=False
        )
    if process.returncode != 0:
        raise RuntimeError(f"Halo merge failed with exit code {process.returncode}; see {log_path}")


def rewrite_adapter_base(adapter_dir: Path, new_base: str) -> None:
    """Point a copied adapter at the freshly merged SFT checkpoint for the reproduction merge."""
    config_path = adapter_dir / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["base_model_name_or_path"] = new_base
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def compare_merged_trees(
    reference: Mapping[str, dict[str, Any]], produced: Mapping[str, dict[str, Any]]
) -> dict[str, Any]:
    """Compare two merged-checkpoint file maps.

    The load-bearing files decide the verdict: the weight shards, the shard index, the model config and the
    chat template. A difference limited to the base repository's copied metadata files is reported as a
    warning instead of failing an otherwise exact weight reproduction.
    """
    critical = [
        name
        for name in reference
        if name.endswith(".safetensors")
        or name in ("model.safetensors.index.json", "config.json", "chat_template.jinja")
    ]
    missing = sorted(name for name in critical if name not in produced)
    mismatched = sorted(
        name for name in critical if name in produced and reference[name]["sha256"] != produced[name]["sha256"]
    )
    weight_names = sorted(name for name in critical if name.endswith(".safetensors"))
    weight_mismatch = [
        name for name in weight_names if name not in produced or reference[name]["sha256"] != produced[name]["sha256"]
    ]
    non_critical_mismatch = sorted(
        name
        for name in reference
        if name not in critical and name in produced and reference[name]["sha256"] != produced[name]["sha256"]
    )
    return {
        "reference_file_count": len(reference),
        "produced_file_count": len(produced),
        "critical_files": critical,
        "missing": missing,
        "mismatched": mismatched,
        "weight_files": weight_names,
        "weight_mismatch": weight_mismatch,
        "non_critical_mismatch": non_critical_mismatch,
        "weights_identical": not missing and not mismatched and not weight_mismatch,
    }


def config_dtypes(config: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Every declared precision field of a composite model config, flattened with its path."""
    found: dict[str, Any] = {}
    for key in ("torch_dtype", "dtype"):
        if key in config:
            found[prefix + key] = config[key]
    for child in ("text_config", "vision_config"):
        nested = config.get(child)
        if isinstance(nested, Mapping):
            found.update(config_dtypes(nested, prefix=f"{prefix}{child}."))
    return found


def safetensors_dtype_counts(shard: Path) -> dict[str, int]:
    """Tensor dtype counts from a safetensors header, without reading the weight payload."""
    with shard.open("rb") as handle:
        header_length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_length))
    counts: dict[str, int] = {}
    for name, meta in header.items():
        if name == "__metadata__" or not isinstance(meta, Mapping):
            continue
        dtype = str(meta.get("dtype"))
        counts[dtype] = counts.get(dtype, 0) + 1
    return counts


def resolve_stored_dtype(facts: Mapping[str, Any]) -> str | None:
    """The stored weight precision: declared by the shard headers first, then the model config."""
    shard_dtypes = facts.get("safetensors_dtypes") or {}
    if len(shard_dtypes) == 1:
        dtype_names = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}
        only = next(iter(shard_dtypes))
        return dtype_names.get(only, only)
    for key in ("torch_dtype", "dtype", "text_config.torch_dtype", "text_config.dtype"):
        value = facts.get("config_dtypes", {}).get(key)
        if isinstance(value, str):
            return value
    return None


def merged_model_facts(merged_dir: str | Path) -> dict[str, Any]:
    """Inspect a merged checkpoint for the parts a multimodal continuation model must keep."""
    directory = Path(merged_dir)
    missing = [name for name in REQUIRED_MERGED_FILES if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{directory} is missing servable files: {missing}")
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map = index.get("weight_map", {})
    vision_keys = sorted(key for key in weight_map if "visual" in key or "vision" in key)
    shards = sorted(directory.glob("model*.safetensors"))
    declared = config_dtypes(config)
    shard_dtypes: dict[str, int] = {}
    for shard in shards:
        for name, count in safetensors_dtype_counts(shard).items():
            shard_dtypes[name] = shard_dtypes.get(name, 0) + count
    dtype = resolve_stored_dtype({"safetensors_dtypes": shard_dtypes, "config_dtypes": declared})
    bf16_verified = bool(shard_dtypes) and set(shard_dtypes) == {"BF16"}
    return {
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures"),
        "torch_dtype": dtype,
        "dtype_verified_from_safetensors_header": bf16_verified
        or (bool(shard_dtypes) and set(shard_dtypes) <= {"BF16", "F32"}),
        "config_dtypes": declared,
        "safetensors_dtypes": shard_dtypes,
        "bf16_weights": bf16_verified,
        "no_quantization": all(dtype in {"BF16", "F32"} for dtype in shard_dtypes) if shard_dtypes else False,
        "tensor_count": len(weight_map),
        "vision_tensor_count": len(vision_keys),
        "vision_key_examples": vision_keys[:3],
        "shards": [path.name for path in shards],
        "shard_bytes": {path.name: path.stat().st_size for path in shards},
        "has_generation_config": (directory / "generation_config.json").is_file(),
    }


def _license_note(base_info: Any) -> dict[str, Any]:
    card = getattr(base_info, "card_data", None)
    license_value = None
    if card is not None:
        license_value = card.get("license") if isinstance(card, Mapping) else getattr(card, "license", None)
    return {"base_license": license_value, "base_gated": getattr(base_info, "gated", None)}


def render_model_card(kind: str, context: Mapping[str, Any]) -> str:
    """Render the model card for `kind` in {"sft_adapter", "rl_adapter", "rl_merged"}.

    The card states the evaluation contract, the known annotation defects and the competition position:
    the numbers are agreement with automated references, not human-verified spatial reasoning.
    """
    eval_block = context["evaluation"]
    dataset = context["dataset"]
    repos = context["repos"]
    revision_line = context["published_revision_line"]
    base = context["base"]
    common = f"""## Evaluation contract and results

`{eval_block["fixed_set_name"]}` has {eval_block["fixed_set_rows"]} real-image questions, held fixed across
every checkpoint of the real-image batch. Decoding is greedy with seed 0, 1024 new tokens, the native
Qwen3.5 thinking mode and the `{eval_block["prompt_version"]}` system prompt. The score is **strict
symbolic accuracy**: the designated `<answer>` block must equal the gold answer surface. On
{dataset["yesno_question_share"]:.1%} of the direction questions the Thai wording is a yes/no question
while the gold is still a direction word ("...อยู่ทางด้านขวาของ...หรือไม่?" -> `ด้านขวา`), so a literal
"ใช่" scores zero by contract.

| Metric | Validation ({eval_block["val_rows"]}) | Held-out test ({eval_block["test_rows"]}) |
| --- | --- | --- |
| Strict symbolic accuracy | {eval_block["val_strict"]:.1%} | {eval_block["test_strict"]:.1%} |
| Lenient accuracy | {eval_block["val_lenient"]:.1%} | {eval_block["test_lenient"]:.1%} |
| Format compliance | {eval_block["val_compliance"]:.1%} | {eval_block["test_compliance"]:.1%} |
| Thai reasoning consistency | {eval_block["val_thai"]:.1%} | {eval_block["test_thai"]:.1%} |
| Convention-free relation subset | {eval_block["val_well_posed"]:.1%} | {eval_block["test_well_posed"]:.1%} |

These numbers are **agreement with automated references, not human-verified spatial reasoning
accuracy**. The references are automated Tier-B verifier accepts with no human review; a fresh image
assessment of eight failures found reference-side defects in most of them, including ill-posed
reference phrases and annotation-granularity mismatches.

## Dataset and limitations

- Training data: `{dataset["repo_id"]}` revision `{dataset["revision"][:12]}` (`{dataset["version"]}`), a
  private Thai real-image spatial dataset. It is not redistributed with this model.
- Only the real-image partition was used. The rendered partition was not integrated.
- Malformed annotation convention: {dataset["label_defect"]}
- The RL prompt pool is {context["recipe"]["rl"]["prompt_pool"]} prompts, the capacity-limited non-saturated
  slice of the real-image training split; conclusions carry that scope.
- Base model: `{base["hub_id"]}` revision `{base["revision"]}` (license `{context["license"]["base_license"]}`).

## Loading and continuation training

{context["loading"]}

## Precision and files

Stored precision is `{context["precision"]["dtype"]}`. The safetensors tensor dtypes are
`{context["precision"]["safetensors_dtypes"]}`.
{context["precision"]["quantization_note"]}, so it is suitable for continuation training. Generation configuration:
{context["precision"]["generation_config"]}. The vision tower and multimodal projector keep the base
checkpoint's weights and configuration.

## Competition compliance

Built for the White Circle Halo Competition. Training and parameter updates use Halo {context["halo_release"]}
exclusively (SFT and Halo-native offline image GRPO; no TRL/veRL/SkyRL/Axolotl/Unsloth/DeepSpeed), on one
Hopper GPU per run. These repositories are **private**: they are the team handoff and a fallback, not the
competition submission. Competition rules treat a private model repository as missing for judging, so the
public release of the final model is the participant's decision before the submission cutoff.

{revision_line}
"""
    if kind == "sft_adapter":
        body = f"""# Thai spatial 4B: mixed-SFT LoRA adapter (real images)

This is a PEFT LoRA adapter for `{base["hub_id"]}` revision `{base["revision"]}`, trained with Halo
{context["halo_release"]} on real Thai images plus Thai text reasoning. It is the first stage of the
published real-image chain and the warm start the RL adapter builds on.

## Recipe

- {context["recipe"]["sft"]["rows"]} rows: real-image question/answer rows over the frozen dataset plus curated
  Thai reasoning and instruction-replay text; every row opens with the `{context["recipe"]["sft"]["prompt_version"]}`
  system prompt.
- LoRA r={context["recipe"]["sft"]["lora_r"]} / alpha={context["recipe"]["sft"]["lora_alpha"]} on the text-tower
  attention and MLP projections only; the vision tower stays frozen.
- {context["recipe"]["sft"]["steps"]} optimizer steps, learning rate {context["recipe"]["sft"]["learning_rate"]},
  3% warmup, one epoch, BF16.
- Adapter files: `adapter_model.safetensors`, `adapter_config.json`, tokenizer/processor files and the native
  Qwen3.5 chat template.

## Ancestry

`{base["hub_id"]}` revision `{base["revision"]}` plus this adapter gives the mixed-SFT merged checkpoint.
The RL adapter in `{repos["rl_adapter"]}` is trained against *that merged checkpoint*, not against the base
model; see `ancestry.json`.

"""
        return body + common
    if kind == "rl_adapter":
        body = f"""# Thai spatial 4B: correctness-gated RL LoRA adapter (real images)

This is a PEFT LoRA adapter trained with Halo {context["halo_release"]} offline image GRPO on top of the
**mixed-SFT merged checkpoint** (the base model plus the SFT adapter from `{repos["sft_adapter"]}`).
It is a **delta**, not a cumulative adapter: do not merge it into the base model without the SFT stage,
and do not apply the SFT adapter twice.

## Recipe

- Initialisation: base `{base["hub_id"]}` revision `{base["revision"]}` -> SFT adapter merged in.
- Reward: correctness 1.0 plus correctness-**gated** 0.05 each for answer format, Thai reasoning language
  and Thai final-answer language; an incorrect answer earns exactly 0 and every wrong completion ties.
- {context["recipe"]["rl"]["prompt_pool"]} cached SFT-policy rollouts with
  {context["recipe"]["rl"]["group_size"]} completions per prompt,
  {context["recipe"]["rl"]["steps"]} optimizer steps, learning rate {context["recipe"]["rl"]["learning_rate"]},
  3% warmup, LoRA r={context["recipe"]["rl"]["lora_r"]} / alpha={context["recipe"]["rl"]["lora_alpha"]}, KL term 0.
- The GRPO rows carry the evaluation system prompt as one leading system turn, so training and evaluation
  condition on the same instruction.
- Behaviour policy: mixed-SFT checkpoint step {context["recipe"]["rl"]["behaviour_step"]}; the rollout manifest
  and policy stamp are recorded in the publication record shipped with the team handoff.

## Ancestry

```
{base["hub_id"]} @ {base["revision"][:12]}
  + SFT adapter ({repos["sft_adapter"]})
  = mixed-SFT merged checkpoint
      + this RL adapter
      = final model ({repos["rl_merged"]})
```

`adapter_config.json` preserves `base_model_name_or_path` from training:
`{context["ancestry"]["merged_sft_reference"]}`.
That path is local to the training volume; `ancestry.json` is the authoritative, reproducible ancestry.
To reproduce the base, merge `{repos["sft_adapter"]}` into the base revision first, then merge this adapter.

"""
        return body + common
    if kind == "rl_merged":
        body = f"""# Thai spatial 4B: merged real-image model (SFT + correctness-gated RL)

Standalone BF16 causal/VLM checkpoint: `{base["hub_id"]}` revision `{base["revision"]}`, plus the
mixed-SFT LoRA adapter, plus the correctness-gated RL LoRA adapter, each applied exactly once. It contains
the complete vision tower, multimodal projector, tokenizer, processor, native Qwen3.5 chat template and the
model configuration; no quantization is applied, so it is the continuation-training artifact.

## Ancestry

```
{base["hub_id"]} @ {base["revision"][:12]}
  + SFT adapter ({repos["sft_adapter"]})
  = mixed-SFT merged
      + RL adapter ({repos["rl_adapter"]})
      = this merged checkpoint
```

The publication job re-ran Halo's streaming merge from the *published* adapters and compared every weight
shard and configuration file against the training-time merged checkpoint; the comparison is recorded in the
publication record's verification section, shipped with the team handoff.

## Recipe

- SFT stage: {context["recipe"]["sft"]["rows"]} rows,
  LoRA r={context["recipe"]["sft"]["lora_r"]}/alpha={context["recipe"]["sft"]["lora_alpha"]},
  lr {context["recipe"]["sft"]["learning_rate"]}, {context["recipe"]["sft"]["steps"]} steps.
- RL stage: {context["recipe"]["rl"]["prompt_pool"]} prompts with {context["recipe"]["rl"]["group_size"]} cached
  completions each, correctness-gated auxiliary reward, lr {context["recipe"]["rl"]["learning_rate"]},
  {context["recipe"]["rl"]["steps"]} steps,
  LoRA r={context["recipe"]["rl"]["lora_r"]}/alpha={context["recipe"]["rl"]["lora_alpha"]}, KL 0.
- Merged in BF16 with Halo's `merge_peft_adapters.py --streaming`; vision tower and projector kept.

## Serving

```bash
vllm serve {repos["rl_merged"]} --revision <published sha> \\
    --dtype bfloat16 --max-model-len 8192 --limit-mm-per-prompt '{{"image": 1, "video": 0}}' \\
    --chat-template chat_template.jinja
```

"""
        return body + common
    raise ValueError(f"unknown model card kind {kind!r}")


def _artifact_manifest(checksums: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"path": name, "size": facts["size"], "sha256": facts["sha256"]} for name, facts in sorted(checksums.items())
    ]


def _publish_repository(
    api: HfApi,
    repo_id: str,
    folder: Path,
    *,
    private: bool,
    commit_message: str,
) -> dict[str, Any]:
    """Create (privately) and upload one repository; returns its commit SHA and privacy flag.

    An existing public repository is refused *before* any upload: ``create_repo(private=True)`` cannot
    change an existing repository's visibility, so uploading first would expose the weights.
    """
    if api.repo_exists(repo_id=repo_id):
        existing = api.repo_info(repo_id=repo_id)
        if private and not bool(existing.private):
            raise RuntimeError(f"{repo_id} already exists and is public; refusing to upload private weights")
    else:
        api.create_repo(repo_id=repo_id, private=private, exist_ok=False)
    commit = api.upload_folder(repo_id=repo_id, folder_path=str(folder), commit_message=commit_message)
    info = api.repo_info(repo_id=repo_id, files_metadata=True)
    if bool(info.private) is not private:
        raise RuntimeError(f"{repo_id} is not private after upload (private={info.private})")
    files = [
        {
            "path": sibling.rfilename,
            "size": sibling.size,
            "lfs_sha256": getattr(getattr(sibling, "lfs", None), "sha256", None),
        }
        for sibling in info.siblings
    ]
    return {
        "repo_id": repo_id,
        "url": f"https://huggingface.co/{repo_id}",
        "private": bool(info.private),
        "commit_sha": info.sha,
        "weights_upload_commit": getattr(commit, "oid", None),
        "files": files,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the publication; returns 0 on success, 2 on a refused input."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--job", required=True, help="the publish stage's job.json")
    args = parser.parse_args(argv)
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    try:
        return _publish(job)
    except (OSError, ValueError, KeyError, RuntimeError, HfHubHTTPError) as error:
        print(f"publish_checkpoints: {error}", file=sys.stderr)
        return 2


def _publish(job: Mapping[str, Any]) -> int:
    base = job["base"]
    repos = job["repos"]
    staging = Path(job["staging_dir"])
    staging.mkdir(parents=True, exist_ok=True)
    record_path = Path(job["publication_record"])
    record_path.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(staging).free
    if free < 22 * 1024**3:
        raise RuntimeError(f"publication staging needs about 22 GiB free, found {free / 1024**3:.1f} GiB")
    print(f"staging {staging} with {free / 1024**3:.0f} GiB free", flush=True)
    repo_ids = [repos[key] for key in ("sft_adapter", "rl_adapter", "rl_merged")]
    if len(set(repo_ids)) != len(repo_ids):
        raise ValueError(f"the three publication repositories must be distinct: {repo_ids}")

    sft = read_adapter_facts(job["sft_adapter"])
    rl = read_adapter_facts(job["rl_adapter"])
    ancestry = validate_adapter_ancestry(base["hub_id"], base["revision"], sft, rl, job["sft_merged_reference"])
    print(f"ancestry OK: {ancestry['verdict']}", flush=True)

    api = HfApi()
    whoami = api.whoami()
    owner = repos["sft_adapter"].split("/")[0]
    account = whoami.get("name")
    organisations = {entry.get("name") for entry in whoami.get("orgs", []) or []}
    if account != owner and owner not in organisations:
        raise RuntimeError(f"the token belongs to {account!r} and cannot create repositories under {owner!r}")
    base_info = api.model_info(base["hub_id"], revision=base["revision"])
    license_facts = _license_note(base_info)
    print(f"authenticated as {account}; base license {license_facts['base_license']}", flush=True)

    sft_reference = tree_checksums(job["sft_merged_reference"])
    rl_reference = tree_checksums(job["rl_merged_reference"])
    reference_facts = merged_model_facts(job["rl_merged_reference"])

    if record_path.exists():
        record_path.unlink()  # replace the previous attempt only after every input check has passed

    # 1. Stage the two adapter repositories and the merged repository's extra files.
    sft_repo = staging / "sft_adapter_repo"
    rl_repo = staging / "rl_adapter_repo"
    merged_extra = staging / "rl_merged_extra"
    for directory in (sft_repo, rl_repo, merged_extra):
        if directory.exists():
            shutil.rmtree(directory)
    copy_adapter_repo_files(job["sft_adapter"], sft_repo)
    copy_adapter_repo_files(job["rl_adapter"], rl_repo)
    generation_note = "upstream base repository ships no generation_config.json"
    try:
        downloaded = hf_hub_download(
            repo_id=base["hub_id"],
            filename="generation_config.json",
            revision=base["revision"],
            local_dir=str(merged_extra),
        )
        generation_note = (
            f"generation_config.json copied from the base revision ({Path(downloaded).stat().st_size} bytes)"
        )
    except Exception as error:  # the base repository may genuinely not ship one
        print(f"no generation_config.json on the base: {error}", flush=True)
    if generation_note.startswith("upstream base repository ships no"):
        merged_config = json.loads((Path(job["rl_merged_reference"]) / "config.json").read_text(encoding="utf-8"))
        text_config = merged_config.get("text_config", {})
        token_ids = {
            key: text_config[key] for key in ("bos_token_id", "eos_token_id", "pad_token_id") if key in text_config
        }
        if token_ids:
            (merged_extra / "generation_config.json").write_text(
                json.dumps(token_ids, indent=2) + "\n", encoding="utf-8"
            )
            generation_note = (
                "the upstream base ships no generation_config.json; one is written here from the base text "
                f"config's token ids only ({sorted(token_ids)})"
            )

    precision = {
        "dtype": reference_facts["torch_dtype"],
        "bf16_weights": reference_facts["bf16_weights"],
        "no_quantization": reference_facts["no_quantization"],
        "safetensors_dtypes": reference_facts["safetensors_dtypes"],
        "generation_config": generation_note,
        "quantization_note": (
            "The checkpoint is not quantized"
            if reference_facts["no_quantization"]
            else "Inspect the tensor dtypes before reuse"
        ),
    }
    context = {
        "base": {"hub_id": base["hub_id"], "revision": base["revision"]},
        "precision": precision,
        "repos": repos,
        "dataset": job["dataset"],
        "evaluation": job["evaluation"],
        "recipe": job["recipe"],
        "halo_release": job.get("halo_release", "1.3.1"),
        "license": license_facts,
        "ancestry": ancestry,
        "published_revision_line": (
            "Private repository. The team handoff (`competition/handoff/FINAL_HANDOFF.md`) records the "
            "immutable revision to pin; every published commit keeps the same weights and configuration."
        ),
        "loading": job["loading"],
    }
    board = {
        "schema_version": "publication/1.0",
        "created_at": utc_now(),
        "publisher": account,
        "halo_release": job.get("halo_release", "1.3.1"),
        "base": {"hub_id": base["hub_id"], "revision": base["revision"]},
        "license": license_facts,
        "ancestry": ancestry,
        "dataset": job["dataset"],
        "evaluation": job["evaluation"],
        "recipe": job["recipe"],
        "code_version": job.get("code_version"),
        "generation_config": generation_note,
        "repositories": {},
        "verification": {},
    }

    # 2. Upload the adapter repositories once, so the verification can reload them from the Hub.
    for key, repo_id, folder, commit_message in (
        (
            "sft_adapter",
            repos["sft_adapter"],
            sft_repo,
            "Publish the mixed-SFT LoRA adapter (real-image Thai spatial)",
        ),
        (
            "rl_adapter",
            repos["rl_adapter"],
            rl_repo,
            "Publish the correctness-gated RL LoRA adapter (real-image Thai spatial)",
        ),
    ):
        (folder / "ancestry.json").write_text(
            json.dumps(ancestry, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (folder / "README.md").write_text(render_model_card(key, context), encoding="utf-8")
        published = _publish_repository(api, repo_id, folder, private=True, commit_message=commit_message)
        board["repositories"][key] = published
        print(f"uploaded {repo_id} at {published['commit_sha']}", flush=True)

    # 3. Upload the merged checkpoint from the training-time directory, then the card and ancestry extras.
    board["repositories"]["rl_merged"] = _publish_repository(
        api,
        repos["rl_merged"],
        Path(job["rl_merged_reference"]),
        private=True,
        commit_message="Publish the merged BF16 real-image model",
    )
    print(f"uploaded weights for {repos['rl_merged']}", flush=True)
    card_extra = staging / "rl_merged_card"
    card_extra.mkdir(exist_ok=True)
    (card_extra / "README.md").write_text(render_model_card("rl_merged", context), encoding="utf-8")
    (card_extra / "ancestry.json").write_text(
        json.dumps(ancestry, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for extra in sorted(merged_extra.iterdir()):
        if extra.is_file():  # hf_hub_download also leaves its own .cache/huggingface directory here
            shutil.copyfile(extra, card_extra / extra.name)
    api.upload_folder(
        repo_id=repos["rl_merged"],
        folder_path=str(card_extra),
        commit_message="Add the model card, ancestry and generation configuration",
    )
    merged_info = api.repo_info(repo_id=repos["rl_merged"], files_metadata=True)
    board["repositories"]["rl_merged"].update(
        {
            "commit_sha": merged_info.sha,
            "files": [
                {
                    "path": sibling.rfilename,
                    "size": sibling.size,
                    "lfs_sha256": getattr(getattr(sibling, "lfs", None), "sha256", None),
                }
                for sibling in merged_info.siblings
            ],
        }
    )
    print(f"uploaded card extras for {repos['rl_merged']}", flush=True)

    # 4. Re-load the published adapters and reproduce the merge chain from the Hub artifacts.
    verification_root = staging / "verify"
    if verification_root.exists():
        shutil.rmtree(verification_root)
    verification_root.mkdir(parents=True)
    reloaded = {}
    for key in ("sft_adapter", "rl_adapter"):
        repo = board["repositories"][key]
        directory = snapshot_download(
            repo_id=repo["repo_id"],
            revision=repo["commit_sha"],
            local_dir=str(verification_root / key),
            token=True,
        )
        reloaded[key] = Path(directory)
        print(f"reloaded {repo['repo_id']}@{repo['commit_sha'][:12]}", flush=True)
    sft_merged_copy = verification_root / "sft_merged"
    _run_halo_merge(reloaded["sft_adapter"], sft_merged_copy, verification_root / "merge-sft.log")
    sft_matches = compare_merged_trees(sft_reference, tree_checksums(sft_merged_copy))
    if not sft_matches["weights_identical"]:
        raise RuntimeError(
            f"the reloaded SFT adapter did not reproduce the training-time merged weights: {sft_matches}"
        )
    rl_copy = verification_root / "rl_adapter_rewritten"
    shutil.copytree(reloaded["rl_adapter"], rl_copy)
    rewrite_adapter_base(rl_copy, str(sft_merged_copy))
    rl_merged_copy = verification_root / "rl_merged"
    _run_halo_merge(rl_copy, rl_merged_copy, verification_root / "merge-rl.log")
    rl_produced = tree_checksums(rl_merged_copy)
    rl_matches = compare_merged_trees(rl_reference, rl_produced)
    if not rl_matches["weights_identical"]:
        raise RuntimeError(f"the reloaded RL adapter did not reproduce the training-time merged weights: {rl_matches}")
    reproduced_facts = merged_model_facts(rl_merged_copy)
    published_merged_files = {
        item["path"]: item["lfs_sha256"] for item in board["repositories"]["rl_merged"]["files"] if item["lfs_sha256"]
    }
    weight_shards = [name for name in rl_produced if name.endswith(".safetensors")]
    shard_matches = {
        shard: published_merged_files.get(shard) == rl_produced[shard]["sha256"] for shard in weight_shards
    }
    if not all(shard_matches.values()):
        raise RuntimeError(f"the published merged shards differ from the reproduced merge: {shard_matches}")
    board["verification"] = {
        "reloaded_from_hub": {key: str(path) for key, path in reloaded.items()},
        "sft_merge_reproduced_exactly": True,
        "rl_merge_reproduced_exactly": True,
        "sft_merge_comparison": sft_matches,
        "rl_merge_comparison": rl_matches,
        "published_merged_shard_sha_matches": shard_matches,
        "merged_model_facts": reference_facts,
        "reproduced_merged_model_facts": reproduced_facts,
        "vision_tower_present": reference_facts["vision_tensor_count"] > 0,
        "vision_tensor_count": reference_facts["vision_tensor_count"],
        "dtype": reference_facts["torch_dtype"],
        "safetensors_dtypes": reference_facts["safetensors_dtypes"],
        "bf16_weights": reference_facts["bf16_weights"],
        "no_quantization": reference_facts["no_quantization"],
        "generation_config": generation_note,
    }
    print(
        "merge-chain verification passed: adapters reload from the Hub and reproduce the merged weights exactly",
        flush=True,
    )

    # 5. Record the immutable heads; the card names the handoff document instead of its own commit,
    # because a card commit cannot cite the commit that contains it.
    for key in ("sft_adapter", "rl_adapter", "rl_merged"):
        repository = board["repositories"][key]
        info = api.repo_info(repo_id=repository["repo_id"])
        repository["commit_sha"] = info.sha
        repository["public_url"] = f"https://huggingface.co/{repository['repo_id']}/tree/{info.sha}"
        if not bool(info.private):
            raise RuntimeError(f"{repository['repo_id']} became public")
        print(f"final revision {repository['repo_id']}@{info.sha}", flush=True)

    # 6. Write the record and copy the cards out of the container-local staging.
    cards = record_path.parent / "cards"
    cards.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(sft_repo / "README.md", cards / "sft_adapter.md")
    shutil.copyfile(rl_repo / "README.md", cards / "rl_adapter.md")
    shutil.copyfile(card_extra / "README.md", cards / "rl_merged.md")
    board["artifacts"] = {
        "sft_adapter_files": _artifact_manifest(tree_checksums(sft_repo)),
        "rl_adapter_files": _artifact_manifest(tree_checksums(rl_repo)),
        "rl_merged_files": _artifact_manifest(rl_reference),
        "model_cards": str(cards),
    }
    record_path.write_text(json.dumps(board, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "publication": str(record_path),
                "repositories": {
                    key: {"repo_id": value["repo_id"], "private": value["private"], "revision": value["commit_sha"]}
                    for key, value in board["repositories"].items()
                },
                "verification": {
                    "sft": "exact",
                    "rl": "exact",
                    "shards": "match",
                    "vision_tensors": reference_facts["vision_tensor_count"],
                    "dtype": reference_facts["torch_dtype"],
                },
            },
            indent=1,
        )
    )
    shutil.rmtree(verification_root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
