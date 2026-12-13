"""Shared driver pieces for the Ministral 3 Thai-spatial HF Jobs runs.

One HF Job is one container with no endpoint: this module loads the dataset subset from the pinned
unified package, recovers the native QA/image records, renders prompts with Halo's own VLM render
path, samples from the base model in-process with transformers, scores with the project's
correctness-gated combined reward, writes Halo offline-GRPO image rows and builds the fixed
evaluation selection. Nothing here trains: Halo's offline GRPO script owns every optimizer step.
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi, snapshot_download
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.vlm_render import render_vlm_text, run_vlm_processor
from thai_spatial.config import load_config, load_yaml
from thai_spatial.data.export.halo_offline_grpo import (
    build_offline_grpo_rows,
    write_halo_offline_grpo_jsonl,
)
from thai_spatial.data.export.halo_rows import index_images, resolve_image_path
from thai_spatial.data.ingest.combined_sets import native_qa_id, read_package_qa_rows
from thai_spatial.data.ingest.unified_recovery import recover_unified_records
from thai_spatial.data.unified.evaluation import build_eval_manifest
from thai_spatial.data.unified.sampling import CURRICULA, SamplingConfig, sample_prompts
from thai_spatial.evaluation.combined import save_eval_manifest
from thai_spatial.rewards.combined import score_combined_completion
from thai_spatial.rewards.components import RewardConfig
from thai_spatial.schemas import ImageRecord, QARecord, read_jsonl

#: The base checkpoint every run starts from and the only model the project trains here.
BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"

#: The pinned private dataset release (immutable payload revision, see configs/posttrain/unified_dataset.yaml).
DATASET_REPO = "SmartWhatt/thai-spatial-unified"
DATASET_REVISION = "6c696f3c3265b225f703a565cf9c71a3e2cdf5d5"

#: Private working repository holding code bundles and run evidence (never the published model).
WORK_REPO = "SmartWhatt/thai-spatial-hfjobs"

#: The Halo model repository the successful run publishes to (private until the participant says otherwise).
MODEL_REPO = "SmartWhatt/thai-spatial-ministral-hero"

#: Package tables every run needs: all QA shards are small; image shards are chosen per phase.
_QA_FILES = (
    "qa/train-00000.parquet",
    "qa/train-00001.parquet",
    "qa/val-00000.parquet",
    "qa/test-00000.parquet",
)

#: Real images are the first shards of the package; rendered ones follow (see metadata/manifest.json counts).
REAL_IMAGE_SHARDS = (0, 1, 2, 3)
RENDERED_IMAGE_SHARDS = (11, 12)

#: Longest edge every rollout/evaluation image is clamped to, so Pixtral's patch grid stays bounded.
MAX_IMAGE_EDGE = 1280

#: Patches per vision forward. Pixtral builds an O(patches^2) block attention mask over a batch's
#: concatenated images, so a batch's total patch count is budgeted rather than its sequence count.
VISION_PATCH_BUDGET = 60_000

#: Pixtral's patch side in pixels, the unit its block attention mask is quadratic in.
PIXTRAL_PATCH_SIZE = 14

#: The gated correctness reward: correctness decides the reward, the Thai format terms ride it.
REWARD_CONFIG = "configs/rl/rewards_gated_auxiliary.yaml"

#: Source labels the package uses for the two image partitions.
SOURCE_REAL = "real"
SOURCE_RENDERED = "rendered"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]


def log(message: str) -> None:
    """Print one flushed status line, so a detached job's log shows progress in order."""
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def system_prompt() -> str:
    """The frozen Thai spatial system prompt the whole project uses (configs/posttrain/combined.yaml)."""
    document = load_yaml(PROJECT_ROOT / "configs" / "posttrain" / "combined.yaml")
    prompt = document.get("system_prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("configs/posttrain/combined.yaml carries no system_prompt")
    return prompt


def prompt_version() -> str:
    """The prompt revision the combined preparation stamps into its manifests."""
    return str(load_yaml(PROJECT_ROOT / "configs" / "posttrain" / "combined.yaml")["prompt_version"])


def reward_config() -> tuple[RewardConfig, dict[str, Any]]:
    """The correctness-gated reward configuration and the record naming the file it was read from."""
    resolved = load_config(PROJECT_ROOT / REWARD_CONFIG)
    return RewardConfig.from_mapping(resolved.data), {"path": str(resolved.source), "sha256": resolved.sha256}


def download_package(package_dir: Path, *, image_shards: Sequence[int], include_train_qa: bool = True) -> Path:
    """Download the pinned package subset a run consumes into ``package_dir`` (metadata + QA + image shards)."""
    patterns = ["metadata/*", *_QA_FILES]
    patterns.extend(f"images/images-{index:05d}.parquet" for index in image_shards)
    if not include_train_qa:
        patterns = ["metadata/*", "qa/val-00000.parquet", "qa/test-00000.parquet"]
        patterns.extend(f"images/images-{index:05d}.parquet" for index in image_shards)
    log(f"downloading package subset ({len(patterns)} patterns) at {DATASET_REVISION[:12]}")
    snapshot_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        revision=DATASET_REVISION,
        allow_patterns=patterns,
        local_dir=str(package_dir),
    )
    return package_dir


def available_unified_image_ids(package_dir: Path) -> set[str]:
    """The unified image ids stored in the package's downloaded image shards."""
    ids: set[str] = set()
    for path in sorted((package_dir / "images").glob("*.parquet")):
        table = pq.read_table(path, columns=["image_id"])
        ids.update(table.column("image_id").to_pylist())
    if not ids:
        raise ValueError(f"{package_dir}/images holds no image rows")
    return ids


@dataclass
class PreparedData:
    """The recovered native records and the unified QA rows whose images this container holds."""

    package_dir: Path
    data_root: Path
    images: list[ImageRecord]
    qa: list[QARecord]
    unified_rows: list[dict[str, Any]]
    qa_by_native: dict[str, QARecord] = field(default_factory=dict)
    image_by_id: dict[str, ImageRecord] = field(default_factory=dict)
    unified_by_native: dict[str, dict[str, Any]] = field(default_factory=dict)


def prepare_data(package_dir: Path, data_root: Path) -> PreparedData:
    """Recover the native records of the downloaded package subset and join them to their unified rows."""
    data_root.mkdir(parents=True, exist_ok=True)
    log("recovering native records from the package subset")
    recover_unified_records(package_dir, data_root)
    records_dir = data_root / "records"
    images = list(read_jsonl(records_dir / "images.jsonl", ImageRecord))
    qa = list(read_jsonl(records_dir / "qa.jsonl", QARecord))
    available = available_unified_image_ids(package_dir)
    qa_by_native = {record.qa_id: record for record in qa}
    unified_rows = [
        row
        for row in read_package_qa_rows(package_dir)
        if is_usable_row(row, available, qa_by_native)
    ]
    if not unified_rows:
        raise ValueError("the downloaded package subset recovered no QA row whose image is present")
    log(
        f"recovered {len(images)} images and {len(qa)} QA records; {len(unified_rows)} QA rows join "
        f"a recovered record ({sum(row['split'] == 'train' for row in unified_rows)} train, "
        f"{sum(row['split'] == 'val' for row in unified_rows)} val)"
    )
    return PreparedData(
        package_dir=package_dir,
        data_root=data_root,
        images=images,
        qa=qa,
        unified_rows=unified_rows,
        qa_by_native=qa_by_native,
        image_by_id=index_images(images),
        unified_by_native={native_qa_id(row["question_id"]): row for row in unified_rows},
    )


def is_usable_row(
    row: Mapping[str, Any], available_image_ids: set[str], qa_by_native: Mapping[str, QARecord]
) -> bool:
    """Whether one unified QA row joins a recovered native record for an image this container holds."""
    image_id = row.get("image_id")
    question_id = row.get("question_id")
    if not isinstance(image_id, str) or not isinstance(question_id, str):
        return False
    return image_id in available_image_ids and native_qa_id(question_id) in qa_by_native


def dump_qa_corpus(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Write unified QA rows as the JSONL corpus ``scripts/evaluate_combined`` reads for a manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")
            count += 1
    return count


def _jsonable(value: Any) -> Any:
    """Arrow-backed values as plain JSON values; anything else keeps its string form."""
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def write_eval_manifest(path: Path, rows: Sequence[Mapping[str, Any]], *, per_source: int, seed: int = 42) -> dict[str, Any]:
    """Freeze the fixed validation selection from the joined rows and write its self-contained manifest."""
    corpus = [dict(_jsonable(row)) for row in rows if row.get("split") == "val"]
    if not corpus:
        raise ValueError("no validation row is available in this container; the eval manifest needs val-split rows")
    last_error: Exception | None = None
    for candidate in (per_source, max(per_source * 3 // 4, 25), max(per_source // 2, 20)):
        try:
            selection = build_eval_manifest(corpus, per_source=candidate, seed=seed, split="val")
            saved = save_eval_manifest(path, selection)
            log(f"froze evaluation manifest: {len(selection.rows)} rows at per_source={candidate} (seed {seed})")
            return saved
        except ValueError as exc:
            last_error = exc
    raise ValueError(f"could not build an evaluation selection from {len(corpus)} validation rows: {last_error}")


def sample_training_rows(rows: Sequence[Mapping[str, Any]], count: int, *, seed: int = 42) -> list[dict[str, Any]]:
    """Sample the 75/25 rendered/real training prompt pool the project's curriculum defines."""
    train_rows = [dict(row) for row in rows if row.get("split") == "train"]
    result = sample_prompts(train_rows, count, SamplingConfig(source_ratios=CURRICULA["main"], seed=seed))
    log(f"sampled {len(result.rows)} training prompts: {result.report.get('source_counts')}")
    return [dict(row) for row in result.rows]


def message_list(question_th: str, prompt: str) -> list[dict[str, Any]]:
    """The offline-GRPO group prompt: one system turn, then one image placeholder plus the question."""
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question_th}]},
    ]


def image_path(prepared: PreparedData, qa: QARecord) -> Path:
    """The recovered image file of one native QA record."""
    image = prepared.image_by_id.get(qa.image_id)
    if image is None:
        raise ValueError(f"QA record {qa.qa_id} names image {qa.image_id}, absent from the recovered records")
    return resolve_image_path(image, prepared.data_root)


def render_generation_inputs(
    processor, messages: list[dict[str, Any]], image_files: Sequence[Path], *, copies: int = 1
) -> tuple[dict[str, torch.Tensor], str, int]:
    """Halo's VLM render and processor call for generation: the native template with the image filled in.

    Returns the processor tensors, the rendered text and the expanded token count; the image is decoded
    once and repeated over ``copies`` because every copy of one prompt must see the same pixels.
    """
    history, images = build_vlm_history(messages, [str(Path(path)) for path in image_files])
    text = render_vlm_text(processor, history, add_generation_prompt=True)
    pixels = [image.pixels for image in images]
    encoded = run_vlm_processor(processor, [text] * copies, [pixels] * copies, padding=True)
    return {key: value.to("cuda") for key, value in encoded.items()}, text, int(encoded["input_ids"].shape[-1])


def generate_texts(
    model,
    processor,
    messages: list[dict[str, Any]],
    image_files: Sequence[Path],
    *,
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> tuple[list[str], dict[str, Any]]:
    """Sample ``num_samples`` completions of one prompt in one batch from the given policy."""
    encoded, text, prompt_tokens = render_generation_inputs(processor, messages, image_files, copies=num_samples)
    sampler = temperature > 0.0
    if sampler:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    generation = {
        "max_new_tokens": max_new_tokens,
        "do_sample": sampler,
        "pad_token_id": processor.tokenizer.pad_token_id,
    }
    if sampler:
        generation.update({"temperature": temperature, "top_p": top_p})
    with torch.inference_mode():
        outputs = model.generate(**encoded, **generation)
    new_tokens = outputs[:, encoded["input_ids"].shape[1] :]
    texts = processor.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    evidence = {
        "rendered_prompt": text,
        "prompt_tokens": prompt_tokens,
        "prompt_ids": encoded["input_ids"][:1].tolist(),
        "new_token_counts": [int(row.shape[0]) for row in new_tokens],
        "pixel_values_shape": list(encoded["pixel_values"].shape) if "pixel_values" in encoded else None,
    }
    return [completion.strip() for completion in texts], evidence


def generate_texts_batch(
    model,
    processor,
    items: Sequence[tuple[list[dict[str, Any]], Sequence[Path]]],
    *,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> list[str]:
    """Greedy or sampled completion of several prompts in one padded forward, one text per prompt.

    Evaluation wants the same deterministic contract for the base and the trained policy, so the
    batch takes one completion per prompt and decodes whole batches instead of one prompt per call.
    """
    texts: list[str] = []
    row_images: list[list[Any]] = []
    for messages, image_files in items:
        history, images = build_vlm_history(messages, [str(Path(path)) for path in image_files])
        texts.append(render_vlm_text(processor, history, add_generation_prompt=True))
        row_images.append([image.pixels for image in images])
    encoded = run_vlm_processor(processor, texts, row_images, padding=True)
    encoded = {key: value.to("cuda") for key, value in encoded.items()}
    sampler = temperature > 0.0
    if sampler:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    generation = {
        "max_new_tokens": max_new_tokens,
        "do_sample": sampler,
        "pad_token_id": processor.tokenizer.pad_token_id,
    }
    if sampler:
        generation.update({"temperature": temperature, "top_p": top_p})
    with torch.inference_mode():
        outputs = model.generate(**encoded, **generation)
    new_tokens = outputs[:, encoded["input_ids"].shape[1] :]
    return [completion.strip() for completion in processor.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]


def release_policy(model) -> None:
    """Drop a loaded policy and its cached blocks before a trainer subprocess needs the device."""
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass
class GroupSamples:
    """One prompt's sampled completions and their correctness-gated rewards."""

    unified_row: Mapping[str, Any]
    qa: QARecord
    image: Path
    completions: list[str]
    rewards: list[float]
    correct: list[bool]
    compliant: list[bool]


def _sample_oversized_bucket(
    model,
    processor,
    prepared: PreparedData,
    rows: Sequence[Mapping[str, Any]],
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    reward: RewardConfig,
) -> list[GroupSamples]:
    """Sample one patch-oversized image bucket prompt by prompt, in patch-budgeted chunk forwards."""
    groups: list[GroupSamples] = []
    for row in rows:
        qa = prepared_unified_qa(prepared, row)
        path = image_path(prepared, qa)
        messages = message_list(qa.question_th, system_prompt())
        texts = _sample_prompt_chunks(
            model,
            processor,
            messages,
            path,
            copies=group_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
        )
        group = _scored_group(row, qa, path, texts, reward) if all(text.strip() for text in texts) else None
        if group is None:
            group = sample_group(
                model,
                processor,
                prepared,
                row,
                num_samples=group_size,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed + 1,
                reward=reward,
            )
        if group is not None:
            groups.append(group)
    return groups


def sample_group(
    model,
    processor,
    prepared: PreparedData,
    unified_row: Mapping[str, Any],
    *,
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    reward: RewardConfig,
    retries: int = 1,
) -> GroupSamples | None:
    """Sample one prompt's group and score it; an empty completion is resampled, then the prompt is dropped."""
    qa = prepared_unified_qa(prepared, unified_row)
    path = image_path(prepared, qa)
    messages = message_list(qa.question_th, system_prompt())
    for attempt in range(retries + 1):
        texts = _sample_prompt_chunks(
            model,
            processor,
            messages,
            path,
            copies=num_samples,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed + attempt,
        )
        if all(text.strip() for text in texts):
            break
    else:
        return None
    rewards = []
    correct = []
    compliant = []
    for text in texts:
        breakdown = score_combined_completion(text, qa, reward)
        rewards.append(float(breakdown.total))
        correct.append(bool(breakdown.correct))
        compliant.append(bool(breakdown.compliant))
    return GroupSamples(
        unified_row=unified_row,
        qa=qa,
        image=path,
        completions=texts,
        rewards=rewards,
        correct=correct,
        compliant=compliant,
    )


_SIZE_CACHE: dict[str, tuple[int, int]] = {}


def clamp_image(path: Path, *, max_edge: int = MAX_IMAGE_EDGE) -> tuple[int, int]:
    """Bake orientation and downscale one stored image's longest edge, returning its upright size.

    Pixtral's vision tower builds a quadratic block attention mask over a batch's concatenated patch
    grids, so an unbounded native-resolution image can request a mask of hundreds of GiB. Clamping the
    pixels is generation/evaluation preprocessing of this model's own image path, not a Halo setting.
    """
    with Image.open(path) as image:
        image_format = image.format or ("PNG" if path.suffix.lower() == ".png" else "JPEG")
        upright = ImageOps.exif_transpose(image)
        width, height = upright.size
        needs_resize = max(width, height) > max_edge
        needs_rewrite = needs_resize or upright is not image
        if not needs_rewrite:
            _SIZE_CACHE[str(path)] = (width, height)
            return width, height
        if needs_resize:
            scale = max_edge / max(width, height)
            target = (max(1, round(width * scale)), max(1, round(height * scale)))
            upright = upright.resize(target, Image.LANCZOS)
        if image_format == "JPEG" and upright.mode not in ("L", "RGB"):
            upright = upright.convert("RGB")
        upright.save(path, format=image_format)
        size = upright.size
    _SIZE_CACHE[str(path)] = size
    return size


def patches_for_size(size: tuple[int, int]) -> int:
    """An upper estimate of one image's Pixtral patch count, padded for the processor's own rounding."""
    width, height = size
    return int(math.ceil(width / PIXTRAL_PATCH_SIZE) * math.ceil(height / PIXTRAL_PATCH_SIZE) * 1.15) + 16


def image_size(prepared: PreparedData, qa: QARecord) -> tuple[int, int]:
    """The recovered image's upright stored size, the key a generation batch can share."""
    path = image_path(prepared, qa)
    cached = _SIZE_CACHE.get(str(path))
    if cached is not None:
        return cached
    return clamp_image(path)


def clamp_images(paths: Iterable[Path]) -> dict[str, int]:
    """Clamp every given image file in place and report how many were rewritten."""
    files = list(dict.fromkeys(str(path) for path in paths))
    rewritten = 0
    largest = 0
    for file in files:
        path = Path(file)
        before = _SIZE_CACHE.get(file)
        size = clamp_image(path)
        largest = max(largest, patches_for_size(size))
        if before != size:
            rewritten += 1
    return {"images": len(files), "rewritten": rewritten, "max_patches": largest}


def _sample_prompt_chunks(
    model,
    processor,
    messages: list[dict[str, Any]],
    image: Path,
    *,
    copies: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> list[str]:
    """Sample ``copies`` completions of one prompt, splitting the batch when its patch count is high."""
    patches = patches_for_size(image_size_of_file(image))
    per_forward = max(1, min(copies, VISION_PATCH_BUDGET // max(patches, 1)))
    texts: list[str] = []
    remaining = copies
    attempt = 0
    while remaining > 0:
        chunk = min(per_forward, remaining)
        chunk_texts = generate_texts_batch(
            model,
            processor,
            [(messages, [image])] * chunk,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed + attempt,
        )
        texts.extend(chunk_texts)
        remaining -= chunk
        attempt += 1
    return texts


def image_size_of_file(path: Path) -> tuple[int, int]:
    """One image file's clamped upright size (clamping it or reading the cached size)."""
    cached = _SIZE_CACHE.get(str(path))
    return cached if cached is not None else clamp_image(path)


def sample_groups_batched(
    model,
    processor,
    prepared: PreparedData,
    unified_rows: Sequence[Mapping[str, Any]],
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
    reward: RewardConfig,
    prompts_per_batch: int = 8,
) -> list[GroupSamples]:
    """Sample ``group_size`` completions per prompt, batching prompts by image shape within a patch budget.

    Pixtral's vision tower builds one quadratic block attention mask over a batch's concatenated patch
    grids, so a forward holds only as many whole prompt-groups as the patch budget allows; a prompt
    whose own group exceeds it is sampled in several forwards. A prompt whose group holds an empty
    completion falls back to the single-prompt path once, then is dropped.
    """
    buckets: dict[tuple[int, int], list[Mapping[str, Any]]] = {}
    for row in unified_rows:
        qa = prepared_unified_qa(prepared, row)
        buckets.setdefault(image_size(prepared, qa), []).append(row)
    groups: list[GroupSamples] = []
    for size, rows in buckets.items():
        patches = patches_for_size(size)
        per_prompt = patches * group_size
        if per_prompt > VISION_PATCH_BUDGET:
            groups.extend(_sample_oversized_bucket(model, processor, prepared, rows, group_size=group_size,
                                                   max_new_tokens=max_new_tokens, temperature=temperature,
                                                   top_p=top_p, seed=seed, reward=reward))
            continue
        batch_prompts = max(1, min(prompts_per_batch, VISION_PATCH_BUDGET // max(per_prompt, 1)))
        for start in range(0, len(rows), batch_prompts):
            batch = list(rows[start : start + batch_prompts])
            qas = [prepared_unified_qa(prepared, row) for row in batch]
            paths = [image_path(prepared, qa) for qa in qas]
            messages = [message_list(qa.question_th, system_prompt()) for qa in qas]
            items = [
                item
                for message, path in zip(messages, paths, strict=True)
                for item in [(message, [path])] * group_size
            ]
            texts = generate_texts_batch(
                model,
                processor,
                items,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
            )
            for index, (row, qa, path) in enumerate(zip(batch, qas, paths, strict=True)):
                completions = texts[index * group_size : (index + 1) * group_size]
                group = _scored_group(row, qa, path, completions, reward) if all(completions) else None
                if group is None:
                    group = sample_group(
                        model,
                        processor,
                        prepared,
                        row,
                        num_samples=group_size,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        seed=seed + 1,
                        reward=reward,
                    )
                if group is not None:
                    groups.append(group)
    return groups


def _scored_group(
    unified_row: Mapping[str, Any],
    qa: QARecord,
    image: Path,
    completions: Sequence[str],
    reward: RewardConfig,
) -> GroupSamples:
    """Score one prompt's sampled completions with the correctness-gated combined reward."""
    scored = [score_combined_completion(text, qa, reward) for text in completions]
    return GroupSamples(
        unified_row=unified_row,
        qa=qa,
        image=image,
        completions=list(completions),
        rewards=[float(breakdown.total) for breakdown in scored],
        correct=[bool(breakdown.correct) for breakdown in scored],
        compliant=[bool(breakdown.compliant) for breakdown in scored],
    )


def prepared_unified_qa(prepared: PreparedData, unified_row: Mapping[str, Any]) -> QARecord:
    """The recovered native QA record of one unified QA row."""
    qa = prepared.qa_by_native.get(native_qa_id(str(unified_row["question_id"])))
    if qa is None:
        raise ValueError(f"unified question {unified_row['question_id']!r} has no recovered native record")
    return qa


def group_rows(
    prepared: PreparedData, groups: Sequence[GroupSamples], *, data_root: Path
) -> list[dict[str, Any]]:
    """The Halo offline-GRPO image rows for the sampled groups, all in the train split."""
    completions = [
        {"qa_id": group.qa.qa_id, "sample_index": index, "completion": text}
        for group in groups
        for index, text in enumerate(group.completions)
    ]
    rewards = [
        {"qa_id": group.qa.qa_id, "sample_index": index, "reward": reward}
        for group in groups
        for index, reward in enumerate(group.rewards)
    ]
    export = build_offline_grpo_rows(
        prepared.images,
        prepared.qa,
        completions,
        rewards,
        data_root=data_root,
        seed=42,
        val_ratio=0.0,
        test_ratio=0.0,
        group_size=len(groups[0].completions),
        system_prompt=system_prompt(),
    )
    return list(export.rows_by_split["train"])


def write_group_rows(path: Path, rows: Sequence[dict[str, Any]]) -> int:
    """Write the validated offline-GRPO rows as JSONL."""
    return write_halo_offline_grpo_jsonl(path, list(rows))


def training_config(
    *,
    dataset_path: Path,
    output_dir: Path,
    max_steps: int,
    save_steps: int,
    max_completion_length: int,
    learning_rate: float = 1.0e-06,
    lora_r: int = 32,
    lora_alpha: int = 64,
    test_size: float = 0.05,
    gradient_accumulation_steps: int = 8,
) -> dict[str, Any]:
    """One Halo offline-GRPO LoRA image-run configuration, the same contract for the gate and the hero run."""
    return {
        "model_name_or_path": BASE_MODEL,
        "use_liger_kernel": False,
        "dataset": [str(dataset_path)],
        "test_size": test_size,
        "images_field": "images",
        "loss_type": "grpo",
        "advantage_method": "quantile_norm",
        "policy_gradient_formulation": "prob_weighted",
        "use_chunked_grpo_logprobs": True,
        "min_log_prob": -3.0,
        "generate_eval_examples": False,
        "max_prompt_length": 12288,
        "max_completion_length": max_completion_length,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "num_train_epochs": 1.0,
        "max_steps": max_steps,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "learning_rate": learning_rate,
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "warmup_steps": max(1, max_steps // 20),
        "output_dir": str(output_dir),
        "save_strategy": "steps",
        "save_steps": save_steps,
        "save_total_limit": 3,
        "save_only_model": True,
        "eval_strategy": "no",
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "dataloader_num_workers": 2,
        "remove_unused_columns": False,
        "dataloader_drop_last": True,
        "pad_token": "<pad>",
        "eos_token": "</s>",
        "use_peft": True,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": 0.0,
        "lora_target_modules": (
            r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
            r"|mlp\.(gate_proj|up_proj|down_proj))"
        ),
    }


def write_yaml_config(path: Path, payload: Mapping[str, Any]) -> Path:
    """Write a run configuration with the YAML subset Halo's parser reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    import yaml

    path.write_text(yaml.safe_dump(dict(payload), sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


class GpuPeakSampler(threading.Thread):
    """Sample the device's used memory while a training subprocess runs, keeping its peak."""

    def __init__(self, interval_seconds: float = 2.0) -> None:
        super().__init__(daemon=True)
        self.interval_seconds = interval_seconds
        self.peak_mib = 0
        self._halt = threading.Event()

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                output = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True,
                    text=True,
                    check=False,
                ).stdout
                used = [int(line.strip()) for line in output.splitlines() if line.strip().isdigit()]
                if used:
                    self.peak_mib = max(self.peak_mib, max(used))
            except (OSError, ValueError):
                pass
            self._halt.wait(self.interval_seconds)

    def stop(self) -> int:
        """Stop sampling and return the peak used memory in MiB."""
        self._halt.set()
        self.join(timeout=self.interval_seconds * 2)
        return self.peak_mib


@dataclass
class TrainingResult:
    """What the trainer subprocess printed and produced."""

    returncode: int
    seconds: float
    log_path: Path
    log_text: str
    peak_memory_mib: int
    grad_norms: list[float] = field(default_factory=list)
    step_times: list[float] = field(default_factory=list)


_GRAD_NORM_RE = re.compile(r"'grad_norm':\s*'?([-+0-9.eE]+)'?")
_STEP_TIME_RE = re.compile(r"'step_time':\s*'?([-+0-9.eE]+)'?")


def run_training(config_path: Path, log_path: Path) -> TrainingResult:
    """Run Halo's offline GRPO script on one GPU; it owns the forward, backward and optimizer step."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    environment["TOKENIZERS_PARALLELISM"] = "false"
    sampler = GpuPeakSampler()
    sampler.start()
    started = time.time()
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            [sys.executable, str(REPO_ROOT / "scripts" / "training" / "grpo" / "offline.py"), str(config_path)],
            cwd=str(REPO_ROOT),
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        returncode = process.wait()
    seconds = time.time() - started
    peak = sampler.stop()
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    return TrainingResult(
        returncode=returncode,
        seconds=seconds,
        log_path=log_path,
        log_text=log_text,
        peak_memory_mib=peak,
        grad_norms=[float(value) for value in _GRAD_NORM_RE.findall(log_text)],
        step_times=[float(value) for value in _STEP_TIME_RE.findall(log_text)],
    )


def trainer_log_history(checkpoint_dir: Path) -> list[dict[str, Any]]:
    """One saved checkpoint's trainer log history, the record Halo's trainer writes beside the adapter."""
    path = Path(checkpoint_dir) / "trainer_state.json"
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    history = payload.get("log_history") or []
    return [dict(entry) for entry in history if isinstance(entry, dict)]


def training_evidence(
    checkpoint_dir: Path, log_text: str
) -> dict[str, Any]:
    """The measured step record: logged grad norms, the trainer's runtime and step count."""
    history = trainer_log_history(checkpoint_dir)
    grad_norms = [float(entry["grad_norm"]) for entry in history if "grad_norm" in entry]
    runtimes = [float(entry["train_runtime"]) for entry in history if "train_runtime" in entry]
    steps = max(
        [int(entry.get("step", 0)) for entry in history] + [len(grad_norms), 1]
    )
    if not grad_norms:
        grad_norms = [float(value) for value in _GRAD_NORM_RE.findall(log_text)]
    return {
        "grad_norms": grad_norms,
        "train_runtime_seconds": runtimes[-1] if runtimes else None,
        "steps": steps,
        "log_history_entries": len(history),
    }


def load_processor(revision: str | None = None):
    """Load only the native processor, tokenizer and chat template (no weights)."""
    return AutoProcessor.from_pretrained(BASE_MODEL, revision=revision)


def load_policy(*, adapter_dir: Path | None = None, revision: str | None = None):
    """Load the base policy and processor on the GPU, optionally with a saved LoRA adapter on top.

    ``revision`` pins the base checkpoint; leave it unset for the Hub's default branch.
    """
    processor = load_processor(revision=revision)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL, revision=revision, dtype=torch.bfloat16, device_map={"": "cuda"}
    )
    model.eval()
    adapter_parameters = 0
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir))
        adapter_parameters = sum(
            parameter.numel() for name, parameter in model.named_parameters() if "lora_" in name
        )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    return model, processor, adapter_parameters


def save_processor_bundle(processor, directory: Path) -> Path:
    """Save the processor, its tokenizer and the native chat template beside the adapter."""
    directory.mkdir(parents=True, exist_ok=True)
    processor.save_pretrained(str(directory))
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None:
        tokenizer.save_pretrained(str(directory))
        template = getattr(tokenizer, "chat_template", None)
        if template:
            (directory / "chat_template.jinja").write_text(template, encoding="utf-8")
    return directory


def upload_directory(repo_id: str, local_dir: Path, *, path_in_repo: str = "", private: bool = True) -> str:
    """Upload a directory into a private Hub repository and return the commit id."""
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(local_dir),
        path_in_repo=path_in_repo or None,
        commit_message=f"Ministral 3 Thai spatial hero run: {path_in_repo or 'root'}",
    )
    return commit.oid


def upload_folder_to_dataset(repo_id: str, local_dir: Path, path_in_repo: str) -> str:
    """Upload one directory into a private dataset repository and return its Hub path."""
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(local_dir),
        path_in_repo=path_in_repo,
        commit_message=f"Ministral 3 hero artifact: {path_in_repo}",
    )
    return f"hf://datasets/{repo_id}/{path_in_repo}"


def upload_evidence(path: Path, name: str) -> str:
    """Upload one evidence file into the private working dataset repository."""
    api = HfApi()
    api.create_repo(repo_id=WORK_REPO, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(path),
        path_in_repo=f"evidence/{name}",
        repo_id=WORK_REPO,
        repo_type="dataset",
        commit_message=f"evidence {name}",
    )
    return f"hf://datasets/{WORK_REPO}/evidence/{name}"


def write_json(path: Path, payload: Any) -> Path:
    """Write one JSON document with stable ordering, creating its directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path


def read_json(path: Path) -> Any:
    """Read one JSON document."""
    return json.loads(path.read_text(encoding="utf-8"))


def first_pairs_by_source(rows: Sequence[Mapping[str, Any]], count: int) -> list[Mapping[str, Any]]:
    """The first ``count`` rows of each source in question-id order, for a deterministic small request."""
    selected: list[Mapping[str, Any]] = []
    for source in (SOURCE_REAL, SOURCE_RENDERED):
        matching = sorted(
            (row for row in rows if row.get("source") == source), key=lambda row: str(row["question_id"])
        )
        selected.extend(matching[:count])
    return selected
