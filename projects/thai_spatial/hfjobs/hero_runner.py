"""Single-container orchestration for the Qwen hero continuation run on HF Jobs.

An HF Jobs container has no serving endpoint, so the fresh behaviour-policy rollouts are
generated in process with transformers and the LoRA adapter is trained by Halo's own
offline-GRPO entry point. Three stages run as separate containers:

``smoke``  pipeline gate: load the merged checkpoint, generate image-conditioned answers,
           build offline-GRPO rows, run two Halo optimizer steps, reload the adapter and
           score eight held-out questions.
``round``  one continuation round: recover the pinned unified package, rebuild the frozen
           combined pool/val/test sets, sample fresh rollouts from the current policy,
           score them with the correctness-gated reward, build variance-only groups,
           train, and select checkpoints on clean_combined_val.
``select`` clean-validation choice on the full 800-row selection, the sealed test once, and
           the private model upload with a reload verification.

Heavy work reuses the project modules (recovery, combined set builder, reward scorer, GRPO
exporter, evaluation harness); this module ports only the Modal orchestration to a single
container and adds the in-process generator the endpoint-less provider needs.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import pyarrow.parquet as pq
import torch
import torch.nn.functional as functional
import transformers
import yaml
from huggingface_hub import HfApi, snapshot_download
from peft import PeftModel
from PIL import Image

from scripts.build_combined_grpo_rows import build_grpo_rows
from scripts.evaluate_combined import run as evaluate_combined_run
from scripts.generate_rollouts import SamplingConfig, policy_stamp
from scripts.score_completions import read_completions
from scripts.score_combined_completions import score_rows as score_completion_rows
from scripts.score_combined_completions import summarize as summarize_rewards
from thai_spatial.config import load_config
from thai_spatial.data.export.halo_rows import resolve_image_path
from thai_spatial.data.ingest.combined_sets import (
    build_combined_sets,
    configuration_hash,
    load_combined_config,
    read_package_qa_rows,
)
from thai_spatial.data.ingest.unified_package import dataset_config, load_config_document, qa_table_paths
from thai_spatial.data.ingest.unified_recovery import recover_unified_records
from thai_spatial.data.unified.evaluation import DEFAULT_CONTROL_FRACTION, DEFAULT_MIN_PER_SKILL
from thai_spatial.rewards.combined import is_rendered, score_combined_completion
from thai_spatial.rewards.components import RewardConfig
from thai_spatial.schemas import ImageRecord, QARecord, read_jsonl

#: Pinned inputs: the continuation checkpoint, its base, the dataset payload and the prompts.
CHECKPOINT_REPO = "SmartWhatt/thai-spatial-4b-rl-combined"
CHECKPOINT_REVISION = "cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511"
BASE_REPO = "Qwen/Qwen3.5-4B"
BASE_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
UNIFIED_REPO = "SmartWhatt/thai-spatial-unified"
UNIFIED_REVISION = "6c696f3c3265b225f703a565cf9c71a3e2cdf5d5"
HFJOBS_REPO = "SmartWhatt/thai-spatial-hfjobs"
HERO_REPO = "SmartWhatt/thai-spatial-qwen-hero"

#: Mount points a job may receive read-only volumes at; absent, the same files are downloaded.
MOUNTED_CHECKPOINT = Path("/data/base")
MOUNTED_PACKAGE = Path("/data/unified")

UNIFIED_CONFIG = PROJECT / "configs" / "posttrain" / "unified_dataset.yaml"
COMBINED_CONFIG = PROJECT / "configs" / "posttrain" / "combined.yaml"
TRAIN_TEMPLATE = PROJECT / "configs" / "rl" / "offline_grpo-qwen3.5-4b-combined.yaml"
REWARD_CONFIG = PROJECT / "configs" / "rl" / "rewards_gated_auxiliary.yaml"
TRAIN_SCRIPT = REPO / "scripts" / "training" / "grpo" / "offline.py"

PROMPT_VERSION = "combined_system_th/2"
GROUP_SIZE = 8
ROLLOUT_MAX_TOKENS = 768
ROLLOUT_TEMPERATURE = 1.0
ROLLOUT_TOP_P = 1.0
ROLLOUT_SEED = 42
EVAL_MAX_TOKENS = 1024
SMOKE_BATCH_PROMPTS = 16
SMOKE_PROMPTS = 32
SMOKE_EVAL_BATCH = 8
ROUND_BATCH_PROMPTS = 16
EVAL_BATCH_PROMPTS = 32
SLICE_PATTERNS = [
    "metadata/*",
    "qa/*",
    "images/images-00000.parquet",
    "images/images-00001.parquet",
    "images/images-00010.parquet",
    "images/images-00011.parquet",
]


class RunnerError(RuntimeError):
    """A stage cannot continue; the message names the mechanism and the remedy."""


# --- Logging, files and the Hub -------------------------------------------------------------------


def log(message: str) -> None:
    """Print one timestamped, flushed progress line so a detached job's log tells the story."""
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {message}", flush=True)


def utc_stamp() -> str:
    """A sortable UTC stamp used in run ids and artifact paths."""
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def write_json(path: Path, payload: Any) -> Path:
    """Write one deterministic JSON document, creating its parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def read_json(path: Path) -> Any:
    """Read one JSON document."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    """The SHA-256 of one file, streamed in 1 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def hub_api() -> HfApi:
    """The Hub client, authenticated from the job's injected ``HF_TOKEN``."""
    return HfApi(token=os.environ.get("HF_TOKEN"))


def ensure_repo(repo_id: str, repo_type: str) -> None:
    """Create a private Hub repository when it is absent; an existing one is left unchanged."""
    hub_api().create_repo(repo_id=repo_id, repo_type=repo_type, private=True, exist_ok=True)


def upload_file(local: Path | str, repo_id: str, path_in_repo: str, repo_type: str) -> dict[str, Any]:
    """Upload one file and return its size and SHA-256 as the evidence record."""
    local = Path(local)
    entry = {"path": str(local), "repo": repo_id, "repo_path": path_in_repo, "bytes": local.stat().st_size}
    entry["sha256"] = sha256_file(local)
    hub_api().upload_file(
        path_or_fileobj=str(local),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=f"hero qwen: {path_in_repo}",
    )
    log(f"uploaded {local.name} -> {repo_id}:{path_in_repo} ({entry['bytes']} bytes)")
    return entry


def upload_directory(local: Path, repo_id: str, path_in_repo: str | None, repo_type: str) -> dict[str, Any]:
    """Upload one directory tree and return its byte total."""
    total = sum(path.stat().st_size for path in local.rglob("*") if path.is_file())
    hub_api().upload_folder(
        folder_path=str(local),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=f"hero qwen: {path_in_repo}",
    )
    log(f"uploaded {local} -> {repo_id}:{path_in_repo or '/'} ({total} bytes)")
    return {"path": str(local), "repo": repo_id, "repo_path": path_in_repo, "bytes": total}


# --- Inputs: checkpoint and package ---------------------------------------------------------------


def stage_checkpoint(work: Path) -> dict[str, Any]:
    """The merged continuation checkpoint directory, from the read-only mount when present."""
    if (MOUNTED_CHECKPOINT / "config.json").is_file():
        log(f"using mounted checkpoint at {MOUNTED_CHECKPOINT}")
        return {"path": str(MOUNTED_CHECKPOINT), "source": "volume-mount", "repo": CHECKPOINT_REPO,
                "revision": CHECKPOINT_REVISION}
    target = work / "model" / "merged"
    log(f"downloading {CHECKPOINT_REPO}@{CHECKPOINT_REVISION[:12]} to {target}")
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=CHECKPOINT_REPO,
        revision=CHECKPOINT_REVISION,
        local_dir=str(target),
        token=os.environ.get("HF_TOKEN"),
    )
    return {"path": str(target), "source": "snapshot-download", "repo": CHECKPOINT_REPO, "revision": CHECKPOINT_REVISION}


def stage_package(work: Path, *, scope: str) -> dict[str, Any]:
    """The pinned unified package directory, from the read-only mount when present.

    ``scope`` is ``full`` for the round (all shards) or ``slice`` for the smoke (metadata,
    QA and four image shards). The full package is verified against its published counts;
    a slice is always a partial read and says so in the returned record.
    """
    if scope == "full" and (MOUNTED_PACKAGE / "metadata" / "manifest.json").is_file():
        package = MOUNTED_PACKAGE
        source = "volume-mount"
        log(f"using mounted package at {package}")
    else:
        package = work / "package"
        package.mkdir(parents=True, exist_ok=True)
        allow = None if scope == "full" else SLICE_PATTERNS
        log(f"downloading {UNIFIED_REPO}@{UNIFIED_REVISION[:12]} ({scope}) to {package}")
        snapshot_download(
            repo_id=UNIFIED_REPO,
            repo_type="dataset",
            revision=UNIFIED_REVISION,
            local_dir=str(package),
            allow_patterns=allow,
            token=os.environ.get("HF_TOKEN"),
        )
        source = "snapshot-download"
    manifest = verify_package_light(package, full=scope == "full")
    return {
        "path": str(package),
        "source": source,
        "scope": scope,
        "repo": UNIFIED_REPO,
        "revision": UNIFIED_REVISION,
        "dataset_version": manifest.get("dataset_version"),
        "schema_version": manifest.get("schema_version"),
        "manifest_sha256": sha256_file(package / "metadata" / "manifest.json"),
        "checksums_sha256": sha256_file(package / "metadata" / "checksums.json"),
    }


def verify_package_light(package: Path, *, full: bool) -> dict[str, Any]:
    """Verify the package identity without re-hashing every 16 GB shard.

    A full package additionally proves it carries every published QA row (Parquet footers
    only). The per-file checksum map stays in the record; the previous Modal run verified
    it over the same immutable revision.
    """
    manifest_path = package / "metadata" / "manifest.json"
    if not manifest_path.is_file():
        raise RunnerError(f"no unified package at {package}: metadata/manifest.json is missing")
    manifest = read_json(manifest_path)
    if manifest.get("dataset_version") != "unified-v1.1.0":
        raise RunnerError(f"package {package} is {manifest.get('dataset_version')!r}, not unified-v1.1.0")
    if full:
        expected = int(manifest["counts"]["qa"])
        actual = sum(pq.read_metadata(path).num_rows for path in qa_table_paths(package))
        if actual != expected:
            raise RunnerError(f"package QA rows {actual} != manifest {expected}; the snapshot is incomplete")
        log(f"package verified: {actual} QA rows, dataset_version unified-v1.1.0")
    else:
        log(f"package slice accepted at {package} (partial read, not checksum-verified)")
    return manifest


def recover_package(package: Path, work: Path) -> tuple[Path, list[ImageRecord], list[QARecord], Any]:
    """Recover the native records and extract every image under the export root."""
    export = work / "data" / "export"
    export.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    log(f"recovering unified records from {package} into {export}")
    recovered = recover_unified_records(package, export, extract_images=True)
    images = list(read_jsonl(export / "records" / "images.jsonl", ImageRecord))
    qa = list(read_jsonl(export / "records" / "qa.jsonl", QARecord))
    log(
        f"recovered {len(images)} images and {len(qa)} QA rows in {time.monotonic() - started:.0f}s "
        f"({recovered.qa_by_source})"
    )
    return export, images, qa, recovered


def build_combined_frozen(work: Path, package_info: dict[str, Any], package: Path, export: Path,
                          recovered: Any) -> dict[str, Any]:
    """Build the combined RL pool, clean_combined_val and the sealed test set under the export root."""
    config = dataset_config(load_config_document(UNIFIED_CONFIG), config_path=str(UNIFIED_CONFIG))
    combined = load_combined_config(COMBINED_CONFIG)
    dataset_block = {
        "repo_id": config.repo_id,
        "revision": UNIFIED_REVISION,
        "revision_source": "pinned-config",
        "dataset_version": config.dataset_version,
        "schema_version": config.schema_version,
        "private": config.private,
        "package": {
            "manifest_sha256": package_info["manifest_sha256"],
            "checksums_sha256": package_info["checksums_sha256"],
        },
    }
    unified_qa = read_package_qa_rows(package)
    images = list(read_jsonl(export / "records" / "images.jsonl", ImageRecord))
    qa = list(read_jsonl(export / "records" / "qa.jsonl", QARecord))
    started = time.monotonic()
    sets = build_combined_sets(
        images,
        qa,
        unified_qa,
        recovered=recovered,
        export_dir=export,
        dataset=dataset_block,
        combined=combined,
        config_path=str(UNIFIED_CONFIG),
        config_sha256=sha256_file(UNIFIED_CONFIG),
        combined_config_path=str(COMBINED_CONFIG),
        combined_config_sha256=sha256_file(COMBINED_CONFIG),
        config_hash=configuration_hash(config, combined),
    )
    summary = {
        "counts": sets["counts"],
        "ids_sha256": sets["ids_sha256"],
        "paths": sets["paths"],
        "manifests": sets["manifests"],
        "system_prompt": sets["system_prompt"],
        "seconds": round(time.monotonic() - started, 1),
    }
    write_json(work / "reports" / "combined_sets.json", summary)
    log(f"combined sets built: pool={sets['counts']['pool']} eval={sets['counts']['eval']}")
    return summary


# --- Reward and scoring ---------------------------------------------------------------------------


def load_reward() -> tuple[RewardConfig, dict[str, Any]]:
    """The correctness-gated reward config and its resolved content hash."""
    resolved = load_config(REWARD_CONFIG)
    return RewardConfig.from_mapping(resolved.data), {"path": str(REWARD_CONFIG), "sha256": resolved.sha256}


def qa_index(records: list[QARecord]) -> dict[str, QARecord]:
    """Index QA records by id; a repeat is refused."""
    index: dict[str, QARecord] = {}
    for record in records:
        if record.qa_id in index:
            raise RunnerError(f"QA record {record.qa_id} appears twice")
        index[record.qa_id] = record
    return index


def image_index(records: list[ImageRecord]) -> dict[str, ImageRecord]:
    """Index image records by id; a repeat is refused."""
    index: dict[str, ImageRecord] = {}
    for record in records:
        if record.image_id in index:
            raise RunnerError(f"image record {record.image_id} appears twice")
        index[record.image_id] = record
    return index


def score_and_export_rows(
    work: Path,
    export: Path,
    qa: list[QARecord],
    completions_path: Path,
    *,
    drop_degenerate: bool,
) -> dict[str, Any]:
    """Score rollout completions with the gated reward and export the Halo offline-GRPO rows."""
    reward_config, reward_info = load_reward()
    completions = read_completions(completions_path)
    log(f"scoring {len(completions)} completions with {REWARD_CONFIG.name}")
    scored = score_completion_rows(completions, qa_index(qa), reward_config)
    rewards_path = completions_path.parent / "rewards.jsonl"
    with rewards_path.open("w", encoding="utf-8") as handle:
        for row in scored:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary = summarize_rewards(scored)
    write_json(completions_path.parent / "rewards_summary.json", summary)
    log(
        f"reward mean={summary['reward']['mean']:.4f} correctness={summary['correctness_rate']:.4f} "
        f"compliance={summary['compliance_rate']:.4f} saturated={summary['groups']['saturated']}"
        f"/{summary['groups']['count']}"
    )
    grpo = build_grpo_rows(
        qa_path=export / "records" / "qa.jsonl",
        images_path=export / "records" / "images.jsonl",
        completions_path=completions_path,
        rewards_path=rewards_path,
        data_root=export,
        output=export / "rl" / "offline_grpo" / "train.jsonl",
        seed=ROLLOUT_SEED,
        group_size=GROUP_SIZE,
        val_ratio=0.0,
        test_ratio=0.0,
        system_prompt_file=export / "prompts" / "system_th.txt",
        drop_degenerate=drop_degenerate,
    )
    log(
        f"offline-GRPO rows: groups={grpo['groups']} rows={grpo['rows_per_split']} "
        f"dropped_degenerate={grpo['dropped_degenerate']}"
    )
    result = {
        "reward": reward_info,
        "completions": str(completions_path),
        "rewards": str(rewards_path),
        "reward_summary": summary,
        "grpo": grpo,
    }
    write_json(work / "reports" / "rollout_scoring.json", result)
    return result


# --- In-process generation ------------------------------------------------------------------------


def load_policy(model_dir: Path, adapter_dir: Path | None = None) -> tuple[Any, Any, dict[str, Any]]:
    """Load the merged checkpoint with its native processor, optionally wrapping a PEFT adapter.

    The auto-class and attention backend are probed in order because the composite Qwen3.5
    checkpoint names one architecture and the image cannot be checked ahead of the job.
    """
    processor = load_processor(model_dir)
    processor.tokenizer.padding_side = "left"
    model = None
    attempts: list[str] = []
    model_classes = (
        "AutoModelForImageTextToText",
        "AutoModelForMultimodalLM",
        "AutoModelForVision2Seq",
        "AutoModelForConditionalGeneration",
    )
    for class_name in model_classes:
        model_class = getattr(transformers, class_name, None)
        if model_class is None:
            continue
        for attention in ("flash_attention_2", "sdpa"):
            try:
                model = model_class.from_pretrained(
                    str(model_dir),
                    dtype=torch.bfloat16,
                    device_map={"": "cuda:0"},
                    attn_implementation=attention,
                )
                log(f"policy loaded via {class_name} ({attention})")
                break
            except Exception as exc:  # the image varies by release; record and try the next route
                attempts.append(f"{class_name}/{attention}: {type(exc).__name__}: {str(exc)[:200]}")
        if model is not None:
            break
    if model is None:
        raise RunnerError("cannot load the merged checkpoint: " + " | ".join(attempts))
    model.eval()
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        model.eval()
        log(f"adapter loaded from {adapter_dir}")
    loaded = {"model_classes": list(model_classes), "attempts": attempts}
    return model, processor, loaded


def load_processor(model_dir: Path) -> Any:
    """The checkpoint's native processor, probing the auto class then the concrete class."""
    attempts: list[str] = []
    try:
        return transformers.AutoProcessor.from_pretrained(str(model_dir))
    except Exception as exc:
        attempts.append(f"AutoProcessor: {type(exc).__name__}: {str(exc)[:200]}")
    processor_class = getattr(transformers, "Qwen3VLProcessor", None)
    if processor_class is not None:
        try:
            return processor_class.from_pretrained(str(model_dir))
        except Exception as exc:
            attempts.append(f"Qwen3VLProcessor: {type(exc).__name__}: {str(exc)[:200]}")
    raise RunnerError("cannot load the checkpoint processor: " + " | ".join(attempts))


def chat_text(processor: Any, system_prompt: str, question: str) -> str:
    """The exact chat text rollout generation and the training rows share."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
    ]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def open_image(path: Path) -> Image.Image:
    """Load one stored image as RGB."""
    return Image.open(path).convert("RGB")


def process_prompt(processor: Any, system_prompt: str, question: str, image_path: Path) -> dict[str, Any]:
    """Tokenize one prompt with its image into a batch of one."""
    text = chat_text(processor, system_prompt, question)
    return processor(text=[text], images=[open_image(image_path)], return_tensors="pt")


def combine_prompt_batch(
    processed: list[dict[str, Any]], *, num_samples: int, pad_token_id: int
) -> tuple[dict[str, Any], int]:
    """One generation batch: every prompt left-padded and repeated ``num_samples`` times.

    Decoding is memory-bandwidth bound at these shapes, so a batch of many prompts is the
    difference between a few hundred and well over a thousand generated tokens per second.
    The image tensors are tiled per prompt rather than row-interleaved, which is the order
    the multimodal model splits them back into.
    """
    max_length = max(int(item["input_ids"].shape[1]) for item in processed)
    token_ids = []
    attention = []
    for item in processed:
        missing = max_length - int(item["input_ids"].shape[1])
        token_ids.append(functional.pad(item["input_ids"], (missing, 0), value=pad_token_id))
        attention.append(functional.pad(item["attention_mask"], (missing, 0), value=0))
    batch: dict[str, Any] = {
        "input_ids": torch.cat(token_ids, dim=0).repeat_interleave(num_samples, dim=0),
        "attention_mask": torch.cat(attention, dim=0).repeat_interleave(num_samples, dim=0),
        "pixel_values": torch.cat([item["pixel_values"].repeat(num_samples, 1) for item in processed], dim=0),
        "image_grid_thw": torch.cat([item["image_grid_thw"].repeat(num_samples, 1) for item in processed], dim=0),
    }
    if all("second_per_grid_ts" in item for item in processed):
        batch["second_per_grid_ts"] = torch.cat(
            [
                item["second_per_grid_ts"].repeat(num_samples)
                if item["second_per_grid_ts"].dim() == 1
                else item["second_per_grid_ts"].repeat(num_samples, 1)
                for item in processed
            ],
            dim=0,
        )
    return batch, max_length


def completion_stamp(*, system_prompt: str, num_samples: int, max_tokens: int) -> dict[str, Any]:
    """The behaviour-policy stamp every rollout row carries, shared with the Modal generator."""
    sampling = SamplingConfig(
        model=CHECKPOINT_REPO,
        model_revision=CHECKPOINT_REVISION,
        temperature=ROLLOUT_TEMPERATURE,
        top_p=ROLLOUT_TOP_P,
        max_tokens=max_tokens,
        seed=ROLLOUT_SEED,
        num_samples=num_samples,
    )
    stamp = policy_stamp(sampling, system_prompt, PROMPT_VERSION)
    stamp["engine"] = "transformers"
    return stamp


def generate_rollouts(
    model: Any,
    processor: Any,
    records: list[QARecord],
    images_by_id: dict[str, ImageRecord],
    export: Path,
    system_prompt: str,
    out_path: Path,
    *,
    num_samples: int,
    max_tokens: int,
    batch_prompts: int = 16,
) -> dict[str, Any]:
    """Sample ``num_samples`` completions per QA record from the loaded policy.

    ``batch_prompts`` prompts share one forward with all their samples, which is what makes
    single-container decoding fast enough; every group stays uniform because each prompt's
    ``num_samples`` rows come from one prompt. A group with an empty decoded sample is
    dropped whole and counted: the GRPO exporter refuses a non-uniform group.
    """
    tokenizer = processor.tokenizer
    eos_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id or eos_token_id
    stamp = completion_stamp(system_prompt=system_prompt, num_samples=num_samples, max_tokens=max_tokens)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    written_groups = 0
    dropped_groups = 0
    written_completions = 0
    new_tokens = 0
    chunk_index = 0

    def run_chunk(chunk_records: list[QARecord], chunk_inputs: list[dict[str, Any]], handle: Any) -> None:
        nonlocal written_groups, dropped_groups, written_completions, new_tokens, chunk_index
        batch, prompt_length = combine_prompt_batch(chunk_inputs, num_samples=num_samples, pad_token_id=pad_token_id)
        batch = {key: value.to("cuda") if torch.is_tensor(value) else value for key, value in batch.items()}
        torch.manual_seed(ROLLOUT_SEED + chunk_index)
        chunk_index += 1
        with torch.inference_mode():
            output = model.generate(
                **batch,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=ROLLOUT_TEMPERATURE,
                top_p=ROLLOUT_TOP_P,
                pad_token_id=pad_token_id,
                eos_token_id=eos_token_id,
            )
        decoded = tokenizer.batch_decode(output[:, prompt_length:], skip_special_tokens=True)
        new_tokens += int(output.shape[1] - prompt_length) * len(chunk_records) * num_samples
        for position, record in enumerate(chunk_records):
            samples = decoded[position * num_samples : (position + 1) * num_samples]
            if any(not completion.strip() for completion in samples):
                dropped_groups += 1
                continue
            for sample_index, completion in enumerate(samples):
                handle.write(
                    json.dumps(
                        {"qa_id": record.qa_id, "sample_index": sample_index, "completion": completion, "policy": stamp},
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
            written_groups += 1
            written_completions += num_samples
        handle.flush()
        elapsed = time.monotonic() - started
        log(
            f"rollouts {written_groups}/{len(records)} prompts, {written_completions} completions, "
            f"{new_tokens} new tokens, {elapsed:.0f}s ({new_tokens / elapsed:.1f} tok/s)"
        )

    with out_path.open("w", encoding="utf-8") as handle:
        for start in range(0, len(records), batch_prompts):
            chunk_records = records[start : start + batch_prompts]
            chunk_inputs = []
            for record in chunk_records:
                image = images_by_id.get(record.image_id)
                if image is None:
                    raise RunnerError(f"QA record {record.qa_id} names image {record.image_id} with no record")
                image_path = resolve_image_path(image, export)
                chunk_inputs.append(process_prompt(processor, system_prompt, record.question_th, image_path))
            run_chunk(chunk_records, chunk_inputs, handle)
    elapsed = time.monotonic() - started
    result = {
        "policy": stamp,
        "prompts": len(records),
        "groups_written": written_groups,
        "groups_dropped_empty": dropped_groups,
        "completions": written_completions,
        "new_tokens": new_tokens,
        "seconds": round(elapsed, 1),
        "tokens_per_second": round(new_tokens / elapsed, 1) if elapsed else 0.0,
        "completions_path": str(out_path),
    }
    write_json(out_path.parent / "rollouts.manifest.json", result)
    log(f"rollout generation done: {written_completions} completions in {elapsed:.0f}s ({result['tokens_per_second']} tok/s)")
    return result


def ensure_left_padding(inputs: dict[str, Any], pad_token_id: int) -> dict[str, Any]:
    """Rebuild right-padded token tensors as left-padded ones so batched generation is correct.

    A processor may pad text on the right whatever the tokenizer's ``padding_side``; a decoder
    model then continues from the pad position. The image tensors carry no per-sequence padding,
    so only the two token tensors are rebuilt.
    """
    mask = inputs.get("attention_mask")
    if mask is None or mask.numel() == 0 or bool(mask[:, -1].all()):
        return inputs
    token_ids = inputs["input_ids"]
    lengths = mask.sum(dim=1).tolist()
    width = token_ids.shape[1]
    left_ids = torch.full_like(token_ids, pad_token_id)
    left_mask = torch.zeros_like(mask)
    for row, length in enumerate(lengths):
        left_ids[row, width - int(length) :] = token_ids[row][mask[row].bool()]
        left_mask[row, width - int(length) :] = 1
    return {**inputs, "input_ids": left_ids, "attention_mask": left_mask}


def generate_predictions(
    model: Any,
    processor: Any,
    items: list[dict[str, Any]],
    system_prompt: str,
    out_path: Path,
    *,
    max_tokens: int,
    batch_size: int = 8,
    label: str = "eval",
) -> dict[str, Any]:
    """Greedy one-completion-per-question predictions for the fixed evaluation selection."""
    tokenizer = processor.tokenizer
    eos_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id or eos_token_id
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    tokens = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            texts = [chat_text(processor, system_prompt, item["question"]) for item in chunk]
            pix = [open_image(Path(item["image_path"])) for item in chunk]
            inputs = processor(text=texts, images=pix, return_tensors="pt", padding=True)
            inputs = ensure_left_padding(inputs, pad_token_id)
            prompt_length = int(inputs["input_ids"].shape[1])
            inputs = {key: value.to("cuda") if torch.is_tensor(value) else value for key, value in inputs.items()}
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    pad_token_id=pad_token_id,
                    eos_token_id=eos_token_id,
                )
            completions = tokenizer.batch_decode(output[:, prompt_length:], skip_special_tokens=True)
            for item, completion in zip(chunk, completions, strict=True):
                handle.write(
                    json.dumps(
                        {"question_id": item["question_id"], "completion": completion, "sample_index": 0},
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    + "\n"
                )
            handle.flush()
            tokens += int(output.shape[1] - prompt_length) * len(chunk)
            if (start // batch_size) % 10 == 0:
                log(f"{label}: {min(start + batch_size, len(items))}/{len(items)} questions, {tokens} new tokens")
    elapsed = time.monotonic() - started
    result = {
        "label": label,
        "questions": len(items),
        "new_tokens": tokens,
        "seconds": round(elapsed, 1),
        "predictions": str(out_path),
    }
    write_json(out_path.parent / f"{label}.manifest.json", result)
    log(f"{label}: generated {len(items)} predictions in {elapsed:.0f}s")
    return result


def eval_items(manifest_path: Path) -> list[dict[str, Any]]:
    """The manifest's questions with their gold record's Thai question and stored image path."""
    document = read_json(manifest_path)
    directory = manifest_path.parent
    export = manifest_path.resolve().parents[2]
    native_ids = document["native_qa_ids"]
    qa_by_native = {record.qa_id: record for record in read_jsonl(directory / "qa.jsonl", QARecord)}
    images_by_id = {record.image_id: record for record in read_jsonl(directory / "images.jsonl", ImageRecord)}
    items: list[dict[str, Any]] = []
    for row in document["rows"]:
        question_id = row["question_id"]
        record = qa_by_native[native_ids[question_id]]
        image = images_by_id[record.image_id]
        items.append(
            {
                "question_id": question_id,
                "question": record.question_th,
                "image_path": str(resolve_image_path(image, export)),
            }
        )
    return items


# --- Halo training --------------------------------------------------------------------------------


def write_train_config(
    work: Path,
    *,
    dataset: Path,
    output_dir: Path,
    model_path: Path,
    groups: int,
    max_steps: int | None,
    save_steps: int,
    warmup_steps: int,
    num_train_epochs: float = 1.0,
) -> Path:
    """Write the Halo offline-GRPO config for this job's rows from the project's combined recipe.

    ``test_size`` is ``null`` below 100 groups: Halo then keeps Halo's placeholder test split
    instead of calling ``train_test_split``, which datasets refuses when a 5 % slice of a
    handful of rows rounds to nothing. The clean evaluation is an external frozen selection.
    """
    payload = yaml.safe_load(TRAIN_TEMPLATE.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RunnerError(f"{TRAIN_TEMPLATE} is not a YAML mapping")
    payload.update(
        {
            "model_name_or_path": str(model_path),
            "dataset": [str(dataset)],
            "output_dir": str(output_dir),
            "max_completion_length": ROLLOUT_MAX_TOKENS,
            "max_prompt_length": 8192,
            "per_device_train_batch_size": 1,
            "per_device_eval_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "learning_rate": 1.0e-6,
            "lr_scheduler_type": "cosine",
            "warmup_steps": warmup_steps,
            "num_train_epochs": num_train_epochs,
            "test_size": None if groups < 100 else 0.05,
            "save_steps": save_steps,
            "save_total_limit": 10,
            "save_only_model": True,
            "logging_steps": 5,
            "logging_first_step": True,
            "report_to": "none",
            "eval_strategy": "no",
            "dataloader_num_workers": 2,
            "remove_unused_columns": False,
            "dataloader_drop_last": True,
            "use_peft": True,
            "lora_r": 32,
            "lora_alpha": 64,
            "lora_target_modules": (
                r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
            ),
        }
    )
    if max_steps is not None:
        payload["max_steps"] = int(max_steps)
    target = work / "train" / "config.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    write_json(work / "train" / "config.json", payload)
    return target


def run_halo_train(work: Path, config_path: Path, *, timeout: float) -> dict[str, Any]:
    """Run Halo's offline-GRPO entry point; every parameter update happens there."""
    log_path = work / "train" / "train.log"
    environment = dict(os.environ)
    environment["PYTHONUNBUFFERED"] = "1"
    environment["TOKENIZERS_PARALLELISM"] = "false"
    environment["CUDA_VISIBLE_DEVICES"] = "0"
    command = [sys.executable, str(TRAIN_SCRIPT), str(config_path)]
    log(f"halo train: {' '.join(command)}")
    started = time.monotonic()
    returncode = -1
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write(f"command: {' '.join(command)}\n")
        handle.flush()
        try:
            completed = subprocess.run(
                command,
                cwd=str(PROJECT),
                env=environment,
                stdout=handle,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
            returncode = completed.returncode
        except subprocess.TimeoutExpired:
            log(f"halo train exceeded {timeout:.0f}s and was killed")
    tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
    result = {
        "returncode": returncode,
        "seconds": round(time.monotonic() - started, 1),
        "command": " ".join(command),
        "config": str(config_path),
        "log": str(log_path),
        "log_tail": tail,
    }
    write_json(work / "train" / "train_result.json", result)
    log(f"halo train finished rc={returncode} in {result['seconds']}s")
    return result


def checkpoint_steps(output_dir: Path) -> list[tuple[int, Path]]:
    """Every saved checkpoint of one Halo run as ``(global_step, directory)``, ascending."""
    found: list[tuple[int, Path]] = []
    for path in output_dir.glob("checkpoint-*"):
        suffix = path.name.removeprefix("checkpoint-")
        if path.is_dir() and suffix.isdigit() and (path / "adapter_config.json").is_file():
            found.append((int(suffix), path))
    return sorted(found)


# --- Evaluation -----------------------------------------------------------------------------------


def overall_metrics(output_dir: Path) -> dict[str, Any]:
    """The candidate row of one evaluation run's metrics document, plus the paired comparison."""
    document = read_json(output_dir / "metrics.json")
    candidate = document["models"][0]["metrics"]["overall"]
    result = {
        "symbolic_accuracy": candidate["symbolic_accuracy"],
        "lenient_accuracy": candidate["lenient_accuracy"],
        "compliance_rate": candidate["compliance_rate"],
        "count": candidate["count"],
        "missing": candidate["missing_count"],
        "metrics_path": str(output_dir / "metrics.json"),
    }
    comparison = document.get("comparison")
    if comparison:
        result["paired"] = {
            "paired_count": comparison["paired_count"],
            "candidate_accuracy": comparison["overall"]["candidate_accuracy"],
            "baseline_accuracy": comparison["overall"]["baseline_accuracy"],
            "delta": comparison["overall"]["delta"],
            "candidate_only_correct": comparison["overall"]["candidate_only_correct"],
            "baseline_only_correct": comparison["overall"]["baseline_only_correct"],
            "mcnemar_chi2": comparison["overall"]["mcnemar_chi2"],
        }
    return result


def score_predictions_file(
    manifest_path: Path,
    predictions_path: Path,
    output_dir: Path,
    *,
    model_id: str,
    model_revision: str,
    baseline: Path | None = None,
    final: bool = False,
    allow_test: bool = False,
) -> dict[str, Any]:
    """Score one predictions file through the project's combined evaluator."""
    arguments = argparse.Namespace(
        manifest=manifest_path,
        save_manifest=None,
        qa=None,
        images=None,
        predictions=[predictions_path],
        baseline=baseline,
        control=None,
        output_dir=output_dir,
        model=model_id,
        model_revision=model_revision,
        prompt_version=PROMPT_VERSION,
        temperature=0.0,
        top_p=1.0,
        max_tokens=EVAL_MAX_TOKENS,
        max_completion_chars=None,
        per_source=400,
        seed=ROLLOUT_SEED,
        split="val",
        min_per_skill=DEFAULT_MIN_PER_SKILL,
        control_fraction=DEFAULT_CONTROL_FRACTION,
        test_seal=False,
        allow_test=allow_test,
        final=final,
    )
    returncode = evaluate_combined_run(arguments)
    if returncode != 0:
        raise RunnerError(f"evaluate_combined failed for {predictions_path} (exit {returncode})")
    return overall_metrics(output_dir)


def free_policy(model: Any) -> None:
    """Release generation memory before Halo's training process takes the GPU."""
    del model
    gc.collect()
    torch.cuda.empty_cache()


# --- Artifacts ------------------------------------------------------------------------------------


def make_tar(source: Path, target: Path) -> dict[str, Any]:
    """Tar-gzip one directory; returns the archive record."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target, "w:gz") as archive:
        for path in sorted(source.rglob("*")):
            archive.add(path, arcname=str(path.relative_to(source)))
    return {"path": str(target), "bytes": target.stat().st_size, "sha256": sha256_file(target)}


def unpack_tar(source: Path, destination: Path) -> None:
    """Extract one archive after refusing a member that would escape the destination."""
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(source, "r:gz") as archive:
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            if not target.is_relative_to(root):
                raise RunnerError(f"archive member {member.name!r} escapes {destination}")
        archive.extractall(destination)


def build_eval_fixture(export: Path, work: Path, base_val_predictions: Path | None) -> Path:
    """Package the frozen clean val/test selections, their images and the base predictions."""
    fixture = work / "fixture"
    if fixture.exists():
        shutil.rmtree(fixture)
    shutil.copytree(export / "eval", fixture / "eval")
    shutil.copytree(export / "prompts", fixture / "prompts")
    copied = 0
    for name in ("combined_val", "combined_test"):
        for image in read_jsonl(fixture / "eval" / name / "images.jsonl", ImageRecord):
            relative = Path(image.content.storage_path)
            target = fixture / relative
            if target.is_file():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(export / relative, target)
            copied += 1
    if base_val_predictions is not None:
        shutil.copy2(base_val_predictions, fixture / "base_val_predictions.jsonl")
    log(f"eval fixture assembled: {copied} image files")
    return fixture


# --- Stages ---------------------------------------------------------------------------------------


def trainer_evidence(adapter_dir: Path) -> dict[str, Any]:
    """The trainer's own loss/grad-norm/learning-rate log, read from the saved trainer state."""
    state_path = adapter_dir / "trainer_state.json"
    if not state_path.is_file():
        return {"trainer_state": None}
    state = read_json(state_path)
    history = [entry for entry in state.get("log_history", []) if "loss" in entry or "grad_norm" in entry]
    return {
        "trainer_state": str(state_path),
        "global_step": state.get("global_step"),
        "epoch": state.get("epoch"),
        "entries": history[-8:],
    }


def image_control_probe(
    model: Any,
    processor: Any,
    prompts: list[QARecord],
    images_by_id: dict[str, ImageRecord],
    export: Path,
    system_prompt: str,
) -> list[dict[str, Any]]:
    """Ask the same questions with the real image and with a flat grey image."""
    tokenizer = processor.tokenizer
    grey = Image.new("RGB", (1024, 768), (128, 128, 128))
    reward_config, _ = load_reward()
    probes = [record for record in prompts if is_rendered(record)][:2] + [
        record for record in prompts if not is_rendered(record)
    ][:2]
    results: list[dict[str, Any]] = []
    for record in probes:
        image = images_by_id[record.image_id]
        text = chat_text(processor, system_prompt, record.question_th)
        prediction: dict[str, str] = {}
        for label, image_object in (("image", open_image(resolve_image_path(image, export))), ("grey", grey)):
            inputs = processor(text=[text], images=[image_object], return_tensors="pt")
            batch = {key: value.to("cuda") if torch.is_tensor(value) else value for key, value in inputs.items()}
            with torch.inference_mode():
                output = model.generate(
                    **batch,
                    max_new_tokens=ROLLOUT_MAX_TOKENS,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            prediction[label] = tokenizer.batch_decode(
                output[:, int(inputs["input_ids"].shape[1]) :], skip_special_tokens=True
            )[0]
        image_score = score_combined_completion(prediction["image"], record, reward_config)
        grey_score = score_combined_completion(prediction["grey"], record, reward_config)
        results.append(
            {
                "qa_id": record.qa_id,
                "source": "rendered" if is_rendered(record) else "real",
                "question": record.question_th,
                "image_answer": prediction["image"],
                "image_correct": image_score.correct,
                "grey_answer": prediction["grey"],
                "grey_correct": grey_score.correct,
                "answers_differ": prediction["image"] != prediction["grey"],
            }
        )
    return results


def select_rollout_prompts(pool: list[QARecord], count: int) -> list[QARecord]:
    """The round's prompt mix: 75 % rendered, 25 % real, deterministically chosen.

    The pool's file order is the sampler's order, not a guaranteed mix, so the split is
    made explicit here: the first three quarters of the requested count come from the
    rendered partition and the last quarter from the real one.
    """
    if count < 1:
        raise RunnerError(f"rollout prompt count must be positive, got {count}")
    rendered = [record for record in pool if is_rendered(record)]
    real = [record for record in pool if not is_rendered(record)]
    rendered_count = count - count // 4
    selected = rendered[:rendered_count] + real[: count - rendered_count]
    if len(selected) != count:
        raise RunnerError(
            f"the pool holds {len(rendered)} rendered and {len(real)} real prompts, not enough for a "
            f"{count}-prompt 75/25 mix"
        )
    return selected


def stage_smoke(work: Path, run_id: str) -> int:
    """The pipeline gate: full data rebuild, batched rollouts, two Halo steps, reload, evaluation."""
    ensure_repo(HFJOBS_REPO, "dataset")
    report: dict[str, Any] = {"stage": "smoke", "run_id": run_id, "started_at": utc_stamp()}
    work.mkdir(parents=True, exist_ok=True)
    checkpoint = stage_checkpoint(work)
    package_info = stage_package(work, scope="full")
    report.update({"checkpoint": checkpoint, "package": package_info})
    package_path = Path(package_info["path"])

    export, images, qa, recovered = recover_package(package_path, work)
    images_by_id = image_index(images)
    combined = load_combined_config(COMBINED_CONFIG)
    system_prompt = combined.system_prompt
    report["sets"] = build_combined_frozen(work, package_info, package_path, export, recovered)
    pool_records = list(read_jsonl(export / "rl" / f"pool_combined_2000.jsonl", QARecord))
    prompts = select_rollout_prompts(pool_records, SMOKE_PROMPTS)
    val_manifest, _test_manifest, val_items, _test_items = fixture_predictions_paths(export)
    held_out = val_items[:8]
    report["smoke_slice"] = {
        "prompts": len(prompts),
        "rendered_prompts": len([record for record in prompts if is_rendered(record)]),
        "real_prompts": len([record for record in prompts if not is_rendered(record)]),
        "held_out": len(held_out),
        "images": len(images),
        "qa": len(qa),
    }
    log(f"smoke slice: {report['smoke_slice']}")

    started = time.monotonic()
    model, processor, loaded = load_policy(Path(checkpoint["path"]))
    report["load_seconds"] = round(time.monotonic() - started, 1)
    report["loaded"] = loaded

    rollout_dir = work / "rollouts" / "smoke"
    report["rollout"] = generate_rollouts(
        model,
        processor,
        prompts,
        images_by_id,
        export,
        system_prompt,
        rollout_dir / "completions.jsonl",
        num_samples=GROUP_SIZE,
        max_tokens=ROLLOUT_MAX_TOKENS,
        batch_prompts=SMOKE_BATCH_PROMPTS,
    )
    log(f"measured rollout throughput: {report['rollout']['tokens_per_second']} tok/s")

    base_dir = work / "eval" / "smoke_base"
    report["base_generation"] = generate_predictions(
        model,
        processor,
        held_out,
        system_prompt,
        base_dir / "predictions.jsonl",
        max_tokens=EVAL_MAX_TOKENS,
        batch_size=SMOKE_EVAL_BATCH,
        label="base-smoke-val8",
    )
    report["base_metrics"] = score_predictions_file(
        val_manifest,
        base_dir / "predictions.jsonl",
        base_dir / "metrics",
        model_id=CHECKPOINT_REPO,
        model_revision=CHECKPOINT_REVISION,
    )
    log(f"base smoke val8: strict={report['base_metrics']['symbolic_accuracy']:.4f}")

    report["image_control"] = image_control_probe(model, processor, prompts, images_by_id, export, system_prompt)
    log(
        f"image control: {sum(row['image_correct'] for row in report['image_control'])}/4 correct with image, "
        f"{sum(row['answers_differ'] for row in report['image_control'])}/4 answers change on a grey image"
    )
    free_policy(model)

    scoring = score_and_export_rows(work, export, qa, rollout_dir / "completions.jsonl", drop_degenerate=False)
    report["scoring"] = scoring
    summary = scoring["reward_summary"]
    non_saturated = summary["groups"]["count"] - summary["groups"]["saturated"]
    report["group_variance"] = {
        "groups": summary["groups"]["count"],
        "saturated": summary["groups"]["saturated"],
        "non_saturated": non_saturated,
    }
    if non_saturated < 8:
        raise RunnerError(
            f"only {non_saturated} of {summary['groups']['count']} smoke groups have reward variance; "
            "generate more prompts before exercising the trainer"
        )

    train_config = write_train_config(
        work,
        dataset=export / "rl" / "offline_grpo" / "train.jsonl",
        output_dir=work / "train" / "grpo",
        model_path=Path(checkpoint["path"]),
        groups=scoring["grpo"]["groups"],
        max_steps=2,
        save_steps=1,
        warmup_steps=0,
    )
    train_result = run_halo_train(work, train_config, timeout=1500.0)
    report["training"] = train_result
    if train_result["returncode"] != 0:
        raise RunnerError(f"the smoke Halo run failed rc={train_result['returncode']}; tail: {train_result['log_tail']}")
    checkpoints = checkpoint_steps(work / "train" / "grpo")
    if not checkpoints:
        raise RunnerError("the smoke Halo run saved no adapter checkpoint")
    step, adapter_dir = checkpoints[-1]
    report["adapter_checkpoint"] = {
        "step": step,
        "path": str(adapter_dir),
        "files": sorted(path.name for path in adapter_dir.iterdir()),
    }
    report["training_evidence"] = trainer_evidence(adapter_dir)
    log(f"trainer evidence: {json.dumps(report['training_evidence'].get('entries', [])[-2:], default=str)}")

    reload_started = time.monotonic()
    first_model, first_processor, _ = load_policy(Path(checkpoint["path"]), adapter_dir)
    second_model, second_processor, _ = load_policy(Path(checkpoint["path"]), adapter_dir)
    reload_dir = work / "eval" / "smoke_reload_a"
    second_dir = work / "eval" / "smoke_reload_b"
    generate_predictions(
        first_model,
        first_processor,
        held_out,
        system_prompt,
        reload_dir / "predictions.jsonl",
        max_tokens=EVAL_MAX_TOKENS,
        batch_size=SMOKE_EVAL_BATCH,
        label="reload-a",
    )
    generate_predictions(
        second_model,
        second_processor,
        held_out,
        system_prompt,
        second_dir / "predictions.jsonl",
        max_tokens=EVAL_MAX_TOKENS,
        batch_size=SMOKE_EVAL_BATCH,
        label="reload-b",
    )
    rows_a = [json.loads(line) for line in (reload_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    rows_b = [json.loads(line) for line in (second_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    equal = [row["completion"] for row in rows_a] == [row["completion"] for row in rows_b]
    report["reload"] = {
        "adapter_dir": str(adapter_dir),
        "adapter_files": {path.name: sha256_file(path) for path in sorted(adapter_dir.glob("adapter_*"))},
        "reload_seconds": round(time.monotonic() - reload_started, 1),
        "independent_reloads_identical": equal,
        "predictions_sha256": {
            "a": sha256_file(reload_dir / "predictions.jsonl"),
            "b": sha256_file(second_dir / "predictions.jsonl"),
        },
    }
    report["trained_metrics"] = score_predictions_file(
        val_manifest,
        reload_dir / "predictions.jsonl",
        reload_dir / "metrics",
        model_id=f"{CHECKPOINT_REPO}+adapter-step-{step}",
        model_revision=CHECKPOINT_REVISION,
        baseline=base_dir / "predictions.jsonl",
    )
    free_policy(first_model)
    free_policy(second_model)
    log(
        f"trained smoke val8: strict={report['trained_metrics']['symbolic_accuracy']:.4f} "
        f"paired_delta={report['trained_metrics'].get('paired', {}).get('delta')} reload_equal={equal}"
    )

    report["finished_at"] = utc_stamp()
    report_path = write_json(work / "reports" / "smoke_report.json", report)
    upload_file(report_path, HFJOBS_REPO, f"smoke/{run_id}/report.json", "dataset")
    summary_path = write_json(
        work / "reports" / "smoke_summary.json",
        {
            "stage": "smoke",
            "run_id": run_id,
            "pass": bool(equal and train_result["returncode"] == 0),
            "rollout": {
                key: report["rollout"][key]
                for key in ("prompts", "groups_written", "groups_dropped_empty", "completions", "new_tokens",
                            "seconds", "tokens_per_second")
            },
            "rollout_batch_prompts": SMOKE_BATCH_PROMPTS,
            "smoke_slice": report["smoke_slice"],
            "group_variance": report["group_variance"],
            "base_metrics": report["base_metrics"],
            "trained_metrics": report["trained_metrics"],
            "training_evidence": report["training_evidence"],
            "reload_identical": equal,
            "image_control": {
                "image_correct": sum(row["image_correct"] for row in report["image_control"]),
                "grey_correct": sum(row["grey_correct"] for row in report["image_control"]),
                "answers_differ": sum(row["answers_differ"] for row in report["image_control"]),
                "rendered_probes": sum(1 for row in report["image_control"] if row["source"] == "rendered"),
            },
            "reported": str(report_path),
        },
    )
    log(f"smoke summary written to {summary_path}")
    return 0


def fixture_predictions_paths(export: Path) -> tuple[Path, Path, list[dict[str, Any]], list[dict[str, Any]]]:
    """The clean-val and sealed-test manifests and their question/image items."""
    val_manifest = export / "eval" / "combined_val" / "manifest.json"
    test_manifest = export / "eval" / "combined_test" / "manifest.json"
    return val_manifest, test_manifest, eval_items(val_manifest), eval_items(test_manifest)


def stage_round(work: Path, run_id: str, *, rollout_prompts: int, checkpoint_eval_rows: int) -> int:
    """One continuation round: fresh rollouts, gated rewards, Halo training and checkpoint selection."""
    ensure_repo(HFJOBS_REPO, "dataset")
    report: dict[str, Any] = {"stage": "round", "run_id": run_id, "started_at": utc_stamp()}
    work.mkdir(parents=True, exist_ok=True)
    checkpoint = stage_checkpoint(work)
    package_info = stage_package(work, scope="full")
    report.update({"checkpoint": checkpoint, "package": package_info})
    package_path = Path(package_info["path"])

    export, images, qa, recovered = recover_package(package_path, work)
    images_by_id = image_index(images)
    combined = load_combined_config(COMBINED_CONFIG)
    system_prompt = combined.system_prompt
    report["sets"] = build_combined_frozen(work, package_info, package_path, export, recovered)

    pool_records = list(read_jsonl(export / "rl" / "pool_combined_2000.jsonl", QARecord))
    rollout_points = select_rollout_prompts(pool_records, rollout_prompts)
    report["rollout_selection"] = {
        "pool_rows": len(pool_records),
        "used": len(rollout_points),
        "rendered": len([record for record in rollout_points if is_rendered(record)]),
        "real": len([record for record in rollout_points if not is_rendered(record)]),
        "qa_ids_sha256": hashlib.sha256(
            "\n".join(record.qa_id for record in rollout_points).encode()
        ).hexdigest(),
        "behaviour_policy": {"repo": CHECKPOINT_REPO, "revision": CHECKPOINT_REVISION},
    }

    val_manifest, test_manifest, val_items, test_items = fixture_predictions_paths(export)
    log(f"clean_combined_val holds {len(val_items)} rows; sealed clean_combined_test holds {len(test_items)}")
    report["eval_sets"] = {"val": len(val_items), "test": len(test_items)}

    started = time.monotonic()
    model, processor, loaded = load_policy(Path(checkpoint["path"]))
    report["load_seconds"] = round(time.monotonic() - started, 1)
    report["loaded"] = loaded

    rollout_dir = work / "rollouts"
    report["rollout"] = generate_rollouts(
        model,
        processor,
        rollout_points,
        images_by_id,
        export,
        system_prompt,
        rollout_dir / "completions.jsonl",
        num_samples=GROUP_SIZE,
        max_tokens=ROLLOUT_MAX_TOKENS,
        batch_prompts=ROUND_BATCH_PROMPTS,
    )

    base_val_dir = work / "eval" / "base_clean_val"
    report["base_eval"] = generate_predictions(
        model, processor, val_items, system_prompt, base_val_dir / "predictions.jsonl",
        max_tokens=EVAL_MAX_TOKENS, batch_size=EVAL_BATCH_PROMPTS, label="base-clean-val",
    )
    report["base_metrics"] = score_predictions_file(
        val_manifest,
        base_val_dir / "predictions.jsonl",
        work / "eval" / "base_clean_val_metrics",
        model_id=CHECKPOINT_REPO,
        model_revision=CHECKPOINT_REVISION,
    )
    log(
        f"base clean_combined_val: strict={report['base_metrics']['symbolic_accuracy']:.4f} "
        f"lenient={report['base_metrics']['lenient_accuracy']:.4f}"
    )
    free_policy(model)

    scoring = score_and_export_rows(work, export, qa, rollout_dir / "completions.jsonl", drop_degenerate=True)
    report["scoring"] = scoring
    group_count = scoring["grpo"]["groups"]
    if group_count < 2:
        raise RunnerError(f"only {group_count} non-degenerate GRPO groups; generate more prompts before training")
    # One optimizer step is one variance group at batch size 1 x accumulation 8. The policy
    # saturates roughly 60 % of the pool prompts (all eight samples equally right or wrong),
    # so 500 fresh prompts yield about 200 variance groups; passing over the variance groups
    # more than once reaches the 500-700 step budget the run needs without inventing data.
    epochs = max(1.0, float(min(3, round(500 / max(group_count, 1)))))
    report["epochs"] = epochs
    report["planned_steps"] = int(round(group_count * epochs))
    log(
        f"training on {group_count} variance groups ({group_count * GROUP_SIZE} completion rows) "
        f"for {epochs:g} epoch(s) = about {report['planned_steps']} optimizer steps"
    )
    report["base_metrics_progress"] = report["base_metrics"]

    # The frozen evaluation fixture is uploaded before training so a later failure still leaves
    # the clean selection and its images available to the select stage.
    evidence = work / "artifacts" / "rollout_evidence"
    if evidence.exists():
        shutil.rmtree(evidence)
    evidence.mkdir(parents=True)
    shutil.copytree(rollout_dir, evidence / "rollouts")
    shutil.copytree(export / "rl" / "offline_grpo", evidence / "offline_grpo")
    shutil.copytree(export / "prompts", evidence / "prompts")
    write_json(evidence / "selection.json", report["rollout_selection"])
    evidence_tar = make_tar(evidence, work / "artifacts" / "rollout_evidence.tar.gz")
    report["evidence_upload"] = upload_file(
        evidence_tar["path"], HFJOBS_REPO, f"round/{run_id}/rollout_evidence.tar.gz", "dataset"
    )
    fixture = build_eval_fixture(export, work, base_val_dir / "predictions.jsonl")
    fixture_tar = make_tar(fixture, work / "artifacts" / "fixture.tar.gz")
    report["fixture_upload"] = upload_file(fixture_tar["path"], HFJOBS_REPO, f"round/{run_id}/fixture.tar.gz", "dataset")
    write_json(work / "reports" / "report_progress.json", report)
    upload_file(work / "reports" / "report_progress.json", HFJOBS_REPO, f"round/{run_id}/report_progress.json", "dataset")

    train_config = write_train_config(
        work,
        dataset=export / "rl" / "offline_grpo" / "train.jsonl",
        output_dir=work / "train" / "grpo",
        model_path=Path(checkpoint["path"]),
        groups=group_count,
        max_steps=None,
        save_steps=100,
        warmup_steps=25,
        num_train_epochs=epochs,
    )
    report["train_config"] = str(train_config)
    report["training"] = run_halo_train(work, train_config, timeout=7200.0)
    if report["training"]["returncode"] != 0:
        write_json(work / "reports" / "round_report.json", report)
        upload_file(work / "reports" / "round_report.json", HFJOBS_REPO, f"round/{run_id}/round_report.json", "dataset")
        raise RunnerError(
            f"Halo training failed rc={report['training']['returncode']}; tail: {report['training']['log_tail']}"
        )
    checkpoints = checkpoint_steps(work / "train" / "grpo")
    if not checkpoints:
        raise RunnerError("the round Halo run saved no adapter checkpoint")
    report["checkpoints"] = [{"step": step, "path": str(path)} for step, path in checkpoints]
    trainer_state = read_json(checkpoints[-1][1] / "trainer_state.json") if (checkpoints[-1][1] / "trainer_state.json").is_file() else {}
    report["training"]["global_step"] = trainer_state.get("global_step")

    # Persist the final adapter before the checkpoint sweep, so a later failure still leaves one.
    final_adapter_dir = work / "artifacts" / "final_adapter"
    if final_adapter_dir.exists():
        shutil.rmtree(final_adapter_dir)
    final_adapter_dir.mkdir(parents=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copy2(checkpoints[-1][1] / name, final_adapter_dir / name)
    final_tar = make_tar(final_adapter_dir, work / "artifacts" / "final_adapter.tar.gz")
    report["final_adapter_upload"] = upload_file(
        final_tar["path"], HFJOBS_REPO, f"round/{run_id}/final_adapter.tar.gz", "dataset"
    )
    write_json(work / "reports" / "report_after_training.json", report)
    upload_file(work / "reports" / "report_after_training.json", HFJOBS_REPO, f"round/{run_id}/report_after_training.json", "dataset")

    selection_items = val_items[:checkpoint_eval_rows]
    selection_manifest_rows = read_json(val_manifest)["rows"][:checkpoint_eval_rows]
    write_json(work / "reports" / "checkpoint_selection_manifest.json", {
        "rows": len(selection_manifest_rows),
        "question_ids": [row["question_id"] for row in selection_manifest_rows],
        "rows_used": "checkpoint selection only; the select stage re-evaluates candidates on all 800 rows",
    })

    results: list[dict[str, Any]] = []
    reloaded = None
    # Evaluate every second save (>=200 steps apart) plus the last one: the sweep is a
    # selection screen, and the select stage re-scores the winners on the full 800 rows.
    sweep = [entry for entry in checkpoints if entry[0] % 200 == 0 or entry is checkpoints[-1]]
    for step, path in sweep:
        if reloaded is None:
            reloaded, reload_processor, _ = load_policy(Path(checkpoint["path"]), path)
        else:
            reloaded.load_adapter(str(path), adapter_name=f"ckpt-{step}")
            reloaded.set_adapter(f"ckpt-{step}")
        prediction_dir = work / "eval" / f"ckpt-{step:04d}"
        generate_predictions(
            reloaded, reload_processor, selection_items, system_prompt, prediction_dir / "predictions.jsonl",
            max_tokens=EVAL_MAX_TOKENS, batch_size=EVAL_BATCH_PROMPTS, label=f"ckpt-{step}",
        )
        metrics = score_predictions_file(
            val_manifest,
            prediction_dir / "predictions.jsonl",
            prediction_dir / "metrics",
            model_id=f"{CHECKPOINT_REPO}+adapter-step-{step}",
            model_revision=CHECKPOINT_REVISION,
            baseline=base_val_dir / "predictions.jsonl",
        )
        results.append({"step": step, "adapter": str(path), "metrics": metrics})
        log(f"checkpoint {step}: strict={metrics['symbolic_accuracy']:.4f} lenient={metrics['lenient_accuracy']:.4f} "
            f"paired_delta={metrics.get('paired', {}).get('delta')}")
    free_policy(reloaded)
    report["checkpoint_selection"] = results
    ranked = sorted(
        results,
        key=lambda entry: (-entry["metrics"]["symbolic_accuracy"], -entry["metrics"]["lenient_accuracy"]),
    )
    report["selected"] = ranked[0]

    candidates_dir = work / "bundle" / "candidates_selected"
    if candidates_dir.exists():
        shutil.rmtree(candidates_dir)
    for rank, entry in enumerate(ranked[:2], start=1):
        target = candidates_dir / f"rank{rank}-step-{entry['step']:04d}"
        target.mkdir(parents=True, exist_ok=True)
        source = Path(entry["adapter"])
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy2(source / name, target / name)
    selection_tar = make_tar(candidates_dir, work / "artifacts" / "selected_candidates.tar.gz")
    report["selection_upload"] = upload_file(
        selection_tar["path"], HFJOBS_REPO, f"round/{run_id}/selected_candidates.tar.gz", "dataset"
    )
    report["train_log_upload"] = upload_file(
        work / "train" / "train.log", HFJOBS_REPO, f"round/{run_id}/train.log", "dataset"
    )
    report["finished_at"] = utc_stamp()
    report_path = write_json(work / "reports" / "round_report.json", report)
    report["report_upload"] = upload_file(report_path, HFJOBS_REPO, f"round/{run_id}/round_report.json", "dataset")
    write_json(work / "reports" / "round_summary.json", {
        "stage": "round",
        "run_id": run_id,
        "base_clean_val": report["base_metrics"],
        "rollout": {key: report["rollout"][key] for key in ("groups_written", "groups_dropped_empty", "completions", "new_tokens", "seconds")},
        "scoring": {
            "reward_mean": scoring["reward_summary"]["reward"]["mean"],
            "correctness_rate": scoring["reward_summary"]["correctness_rate"],
            "compliance_rate": scoring["reward_summary"]["compliance_rate"],
            "groups": scoring["grpo"]["groups"],
            "dropped_degenerate": scoring["grpo"]["dropped_degenerate"],
        },
        "training": {
            "returncode": report["training"]["returncode"],
            "seconds": report["training"]["seconds"],
            "global_step": report["training"].get("global_step"),
        },
        "checkpoints": [
            {"step": entry["step"], "strict": entry["metrics"]["symbolic_accuracy"],
             "lenient": entry["metrics"]["lenient_accuracy"],
             "paired_delta": entry["metrics"].get("paired", {}).get("delta")}
            for entry in results
        ],
        "selected_step": ranked[0]["step"],
        "fixture": f"round/{run_id}/fixture.tar.gz",
        "final_adapter": f"round/{run_id}/final_adapter.tar.gz",
        "selected_candidates": f"round/{run_id}/selected_candidates.tar.gz",
    })
    return 0


def stage_select(work: Path, run_id: str, *, source_run: str, candidates: int) -> int:
    """Pick the clean-validation winner, run the sealed test once, and publish the adapter privately."""
    ensure_repo(HFJOBS_REPO, "dataset")
    ensure_repo(HERO_REPO, "model")
    report: dict[str, Any] = {"stage": "select", "run_id": run_id, "source_run": source_run, "started_at": utc_stamp()}
    work.mkdir(parents=True, exist_ok=True)
    checkpoint = stage_checkpoint(work)
    report["checkpoint"] = checkpoint

    api = hub_api()
    fixture_path = work / "downloads" / "fixture.tar.gz"
    fixture_path.parent.mkdir(parents=True, exist_ok=True)
    log(f"downloading fixture round/{source_run}/fixture.tar.gz")
    downloaded = api.hf_hub_download(
        repo_id=HFJOBS_REPO, filename=f"round/{source_run}/fixture.tar.gz", repo_type="dataset", local_dir=str(fixture_path.parent)
    )
    shutil.copy2(downloaded, fixture_path)
    bundle = work / "bundle"
    unpack_tar(fixture_path, bundle)
    export = bundle
    val_manifest, test_manifest, val_items, test_items = fixture_predictions_paths(export)
    base_val_predictions = bundle / "base_val_predictions.jsonl"
    if not base_val_predictions.is_file():
        raise RunnerError(f"the round fixture carries no base predictions at {base_val_predictions}")
    log(f"fixture: clean_combined_val {len(val_items)} rows, clean_combined_test {len(test_items)} rows")

    candidates_dir = work / "downloads" / "candidates"
    selected_tar_path = work / "downloads" / "selected_candidates.tar.gz"
    log(f"downloading round/{source_run}/selected_candidates.tar.gz")
    downloaded = api.hf_hub_download(
        repo_id=HFJOBS_REPO, filename=f"round/{source_run}/selected_candidates.tar.gz", repo_type="dataset",
        local_dir=str(work / "downloads"),
    )
    shutil.copy2(downloaded, selected_tar_path)
    unpack_tar(selected_tar_path, candidates_dir)
    candidate_dirs = sorted(path for path in candidates_dir.iterdir() if path.is_dir())[:candidates]
    if not candidate_dirs:
        raise RunnerError(f"no selected candidates found in round/{source_run}/selected_candidates.tar.gz")
    report["candidates"] = [path.name for path in candidate_dirs]

    model, processor, loaded = load_policy(Path(checkpoint["path"]))
    report["loaded"] = loaded
    combined = load_combined_config(COMBINED_CONFIG)
    system_prompt = combined.system_prompt

    val_results: list[dict[str, Any]] = []
    candidate_model = None
    for index, candidate in enumerate(candidate_dirs):
        if candidate_model is None:
            candidate_model, candidate_processor, _ = load_policy(Path(checkpoint["path"]), candidate)
            adapter_name = "default"
        else:
            adapter_name = f"candidate-{index}"
            candidate_model.load_adapter(str(candidate), adapter_name=adapter_name)
            candidate_model.set_adapter(adapter_name)

        prediction_dir = work / "eval" / "select" / candidate.name
        generate_predictions(
            candidate_model, candidate_processor, val_items, system_prompt, prediction_dir / "predictions.jsonl",
            max_tokens=EVAL_MAX_TOKENS, batch_size=EVAL_BATCH_PROMPTS, label=f"val-{candidate.name}",
        )
        metrics = score_predictions_file(
            val_manifest, prediction_dir / "predictions.jsonl", prediction_dir / "metrics",
            model_id=f"{CHECKPOINT_REPO}+{candidate.name}", model_revision=CHECKPOINT_REVISION,
            baseline=base_val_predictions,
        )
        val_results.append(
            {"candidate": candidate.name, "path": str(candidate), "adapter_name": adapter_name, "metrics": metrics}
        )
        log(f"candidate {candidate.name}: strict={metrics['symbolic_accuracy']:.4f} "
            f"paired_delta={metrics.get('paired', {}).get('delta')}")
    winner = max(
        val_results,
        key=lambda entry: (entry["metrics"]["symbolic_accuracy"], entry["metrics"]["lenient_accuracy"]),
    )
    report["val_selection"] = val_results
    report["winner"] = winner["candidate"]

    base_test_dir = work / "eval" / "select" / "base-test"
    generate_predictions(
        model, processor, test_items, system_prompt, base_test_dir / "predictions.jsonl",
        max_tokens=EVAL_MAX_TOKENS, batch_size=EVAL_BATCH_PROMPTS, label="test-base",
    )
    candidate_model.set_adapter(winner["adapter_name"])
    winner_model, winner_processor = candidate_model, candidate_processor
    winner_test_dir = work / "eval" / "select" / "winner-test"
    generate_predictions(
        winner_model, winner_processor, test_items, system_prompt, winner_test_dir / "predictions.jsonl",
        max_tokens=EVAL_MAX_TOKENS, batch_size=EVAL_BATCH_PROMPTS, label="test-winner",
    )
    report["sealed_test"] = score_predictions_file(
        test_manifest,
        winner_test_dir / "predictions.jsonl",
        work / "eval" / "select" / "sealed_test_metrics",
        model_id=f"{CHECKPOINT_REPO}+{winner['candidate']}",
        model_revision=CHECKPOINT_REVISION,
        baseline=base_test_dir / "predictions.jsonl",
        final=True,
        allow_test=True,
    )
    log(f"sealed clean_combined_test: strict={report['sealed_test']['symbolic_accuracy']:.4f} "
        f"paired_delta={report['sealed_test'].get('paired', {}).get('delta')}")

    publish_dir = work / "publish"
    if publish_dir.exists():
        shutil.rmtree(publish_dir)
    adapter_dir = publish_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copy2(Path(winner["path"]) / name, adapter_dir / name)
    for name in (
        "config.json",
        "chat_template.jinja",
        "processor_config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "video_preprocessor_config.json",
    ):
        source = Path(checkpoint["path"]) / name
        if source.is_file():
            shutil.copy2(source, publish_dir / name)
    training_manifest = {
        "hero_run": run_id,
        "source_round": source_run,
        "base_checkpoint": {"repo": CHECKPOINT_REPO, "revision": CHECKPOINT_REVISION},
        "adapter": {"candidate": winner["candidate"], "selected_step": int(winner["candidate"].split("-")[-1])},
        "dataset": {"repo": UNIFIED_REPO, "revision": UNIFIED_REVISION, "version": "unified-v1.1.0"},
        "reward": {"path": str(REWARD_CONFIG), "sha256": load_config(REWARD_CONFIG).sha256},
        "prompt_version": PROMPT_VERSION,
        "rollout": {
            "engine": "transformers",
            "num_samples": GROUP_SIZE,
            "temperature": ROLLOUT_TEMPERATURE,
            "top_p": ROLLOUT_TOP_P,
            "max_tokens": ROLLOUT_MAX_TOKENS,
            "seed": ROLLOUT_SEED,
        },
        "training": {
            "method": "offline_grpo",
            "framework": "Halo",
            "lora_r": 32,
            "lora_alpha": 64,
            "learning_rate": 1.0e-6,
            "lr_scheduler_type": "cosine",
        },
        "selection": {
            "set": "clean_combined_val (800 rows, greedy, strict answer contract)",
            "winner": winner["metrics"],
            "all_candidates": val_results,
        },
        "sealed_test": report["sealed_test"],
        "created_at": utc_stamp(),
    }
    write_json(publish_dir / "training_manifest.json", training_manifest)
    write_json(publish_dir / "ancestry.json", {
        "base_repo": BASE_REPO,
        "base_revision": BASE_REVISION,
        "continuation_repo": CHECKPOINT_REPO,
        "continuation_revision": CHECKPOINT_REVISION,
        "relationship": "hero adapter trains on the merged continuation weights; no SFT is repeated",
    })
    metrics_dir = publish_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    for source in (
        work / "eval" / "select" / "sealed_test_metrics" / "metrics.json",
        work / "eval" / "select" / "sealed_test_metrics" / "report.md",
        work / "eval" / "select" / "sealed_test_metrics" / "run_record.json",
    ):
        if source.is_file():
            shutil.copy2(source, metrics_dir / f"clean_test_{source.name}")
    for candidate in candidate_dirs:
        base = work / "eval" / "select" / candidate.name / "metrics"
        for name in ("metrics.json", "report.md", "run_record.json"):
            if (base / name).is_file():
                shutil.copy2(base / name, metrics_dir / f"clean_val_{candidate.name}_{name}")
    val_pair = winner["metrics"].get("paired") or {}
    test_pair = report["sealed_test"].get("paired") or {}
    readme = (
        f"# thai-spatial-qwen-hero\n\n"
        f"Private hero checkpoint for the White Circle Halo Competition post-training track (ft-hf).\n\n"
        f"- Base: {BASE_REPO} @ {BASE_REVISION}\n"
        f"- Continuation checkpoint: {CHECKPOINT_REPO} @ {CHECKPOINT_REVISION}\n"
        f"- Hero round: {run_id} from {source_run}; adapter {winner['candidate']}\n"
        f"- Data: {UNIFIED_REPO} @ {UNIFIED_REVISION} (unified-v1.1.0)\n"
        f"- Reward: correctness x (1 + 0.05 format + 0.05 Thai reasoning + 0.05 Thai final answer), gated on correctness\n"
        f"- Method: Halo offline GRPO, LoRA r32/alpha64, LR 1e-6 cosine, fresh rollouts from the continuation checkpoint\n\n"
        f"## Measured results\n\n"
        f"- clean_combined_val (800 rows): base strict {val_pair.get('baseline_accuracy')}, "
        f"selected strict {winner['metrics']['symbolic_accuracy']:.4f}, "
        f"delta {val_pair.get('delta')}\n"
        f"- clean_combined_test (sealed, 800 rows): base strict {test_pair.get('baseline_accuracy')}, "
        f"selected strict {report['sealed_test']['symbolic_accuracy']:.4f}, delta {test_pair.get('delta')}\n\n"
        f"Full metrics, predictions and the run report are under `metrics/`; the training manifest records the\n"
        f"dataset revision, reward config, optimizer settings and ancestry.\n"
    )
    (publish_dir / "README.md").write_text(readme, encoding="utf-8")
    report["publish"] = upload_directory(publish_dir, HERO_REPO, None, "model")
    report["publish_files"] = sorted(str(path.relative_to(publish_dir)) for path in publish_dir.rglob("*") if path.is_file())

    verify_dir = work / "downloads" / "verify"
    verify_dir.mkdir(parents=True, exist_ok=True)
    log("verifying the uploaded adapter and processor files")
    snapshot_download(
        repo_id=HERO_REPO,
        repo_type="model",
        local_dir=str(verify_dir),
        allow_patterns=["adapter/*", "config.json", "chat_template.jinja", "processor_config.json",
                        "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json",
                        "merges.txt", "video_preprocessor_config.json", "training_manifest.json"],
        token=os.environ.get("HF_TOKEN"),
    )
    verify_processor = load_processor(verify_dir)
    verify_processor.tokenizer.padding_side = "left"
    candidate_model.load_adapter(str(verify_dir / "adapter"), adapter_name="verify")
    candidate_model.set_adapter("verify")
    probe = val_items[0]
    verify_items = [probe]
    generate_predictions(
        candidate_model, verify_processor, verify_items, system_prompt,
        work / "eval" / "select" / "verify" / "predictions.jsonl", max_tokens=256, batch_size=1, label="verify-from-hub",
    )
    local_dir = work / "eval" / "select" / "verify" / "local"
    candidate_model.set_adapter(winner["adapter_name"])
    generate_predictions(
        winner_model, winner_processor, verify_items, system_prompt,
        local_dir / "predictions.jsonl", max_tokens=256, batch_size=1, label="verify-local",
    )
    reloaded_completion = json.loads(
        (work / "eval" / "select" / "verify" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )["completion"]
    local_completion = json.loads((local_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[0])["completion"]
    uploaded_weights = sha256_file(verify_dir / "adapter" / "adapter_model.safetensors")
    local_weights = sha256_file(publish_dir / "adapter" / "adapter_model.safetensors")
    report["reload_verification"] = {
        "question_id": probe["question_id"],
        "image": probe["image_path"],
        "uploaded_adapter_model_sha256": uploaded_weights,
        "local_adapter_model_sha256": local_weights,
        "adapter_weights_identical": uploaded_weights == local_weights,
        "completion_from_uploaded_files": reloaded_completion,
        "completion_from_local_adapter": local_completion,
        "greedy_answers_equal": reloaded_completion == local_completion,
        "uploaded_files_generate_an_answer": bool(reloaded_completion.strip()),
    }
    if not report["reload_verification"]["adapter_weights_identical"]:
        raise RunnerError("the adapter bytes on the Hub differ from the local adapter that was evaluated")
    if not report["reload_verification"]["uploaded_files_generate_an_answer"]:
        raise RunnerError("the uploaded processor/adapter produced no answer on a clean validation image")
    log(
        "uploaded adapter verified: identical weights, one image inference from the Hub files produced an answer "
        f"(greedy_equal={report['reload_verification']['greedy_answers_equal']})"
    )
    free_policy(candidate_model)
    free_policy(winner_model)
    free_policy(model)

    report["finished_at"] = utc_stamp()
    report_path = write_json(work / "reports" / "select_report.json", report)
    report["report_upload"] = upload_file(report_path, HFJOBS_REPO, f"select/{run_id}/select_report.json", "dataset")
    write_json(work / "reports" / "select_summary.json", {
        "stage": "select",
        "run_id": run_id,
        "source_run": source_run,
        "hero_repo": HERO_REPO,
        "adapter": winner["candidate"],
        "clean_val": winner["metrics"],
        "clean_test": report["sealed_test"],
        "reload_verified": report["reload_verification"]["adapter_weights_identical"],
    })
    return 0


# --- CLI ------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """The job's single argument parser; one stage runs per container."""
    parser = argparse.ArgumentParser(prog="hero_runner", description=__doc__)
    parser.add_argument("stage", choices=["smoke", "round", "select"])
    parser.add_argument("--work-dir", type=Path, required=True, help="ephemeral scratch root inside the container")
    parser.add_argument("--run-id", default=None, help="run id stamped on uploaded artifacts (default: now)")
    parser.add_argument("--rollout-prompts", type=int, default=500, help="round: pool prompts to sample rollouts for")
    parser.add_argument(
        "--checkpoint-eval-rows",
        type=int,
        default=200,
        help="round: clean_combined_val rows used to rank checkpoints (the select stage uses all 800)",
    )
    parser.add_argument("--source-run", default=None, help="select: the round run id whose artifacts to download")
    parser.add_argument("--candidates", type=int, default=2, help="select: how many uploaded candidates to compare")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one stage; an exception is recorded in a report and the process exits nonzero."""
    args = build_parser().parse_args(argv)
    run_id = args.run_id or utc_stamp()
    work = args.work_dir.expanduser().resolve()
    log(f"hero_runner stage={args.stage} run_id={run_id} work={work}")
    log(f"torch={torch.__version__} transformers={transformers.__version__} cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"gpu={torch.cuda.get_device_name(0)} memory={torch.cuda.get_device_properties(0).total_memory // (1024**2)}MiB")
    started = time.monotonic()
    try:
        if args.stage == "smoke":
            return stage_smoke(work, run_id)
        if args.stage == "round":
            return stage_round(work, run_id, rollout_prompts=args.rollout_prompts,
                               checkpoint_eval_rows=args.checkpoint_eval_rows)
        if args.stage == "select":
            if not args.source_run:
                raise RunnerError("select needs --source-run naming the round run id")
            return stage_select(work, run_id, source_run=args.source_run, candidates=args.candidates)
        raise RunnerError(f"unknown stage {args.stage!r}")
    except Exception as exc:  # noqa: BLE001 - the job log is the only durable record of a failure
        detail = traceback.format_exc()
        log(f"STAGE FAILED after {time.monotonic() - started:.0f}s: {type(exc).__name__}: {exc}")
        print(detail, flush=True)
        try:
            failure = write_json(work / "reports" / f"{args.stage}_failure.json", {
                "stage": args.stage,
                "run_id": run_id,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": detail,
                "seconds": round(time.monotonic() - started, 1),
            })
            ensure_repo(HFJOBS_REPO, "dataset")
            upload_file(failure, HFJOBS_REPO, f"failures/{run_id}_{args.stage}.json", "dataset")
        except Exception:  # noqa: BLE001 - a failed upload must not hide the original failure
            log("could not upload the failure report")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
