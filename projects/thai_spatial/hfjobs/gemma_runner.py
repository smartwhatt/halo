"""Single-container orchestration for the Gemma 4 E4B Thai-spatial hero run on HF Jobs.

An HF Jobs container has no serving endpoint, so the fresh behaviour-policy rollouts are
generated in process with transformers and the LoRA adapter is trained by Halo's own
offline-GRPO entry point. Three stages run as separate containers:

``smoke``  pipeline gate: load the untouched base, generate image-conditioned answers,
           build offline-GRPO rows, run real Halo optimizer steps, reload the adapter and
           score eight held-out questions.
``round``  one round from the untouched base: recover the pinned unified package, rebuild the
           frozen combined pool/val/test sets, sample 8 rollouts per prompt from the base,
           score them with the correctness-gated reward, build variance-only groups, train,
           evaluate the trained adapter against the base on clean_combined_val and publish
           the private adapter only when it beats the base on the same rows.
``select`` unused for this track; the round stage publishes after its own paired evaluation.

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
import random
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from functools import partial
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parents[1]
for _root in (REPO, PROJECT):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

import pyarrow.parquet as pq
import torch
import transformers
import yaml
from huggingface_hub import HfApi, snapshot_download
from peft import PeftModel
from PIL import Image

from halo.data.chat_render import lacks_emitted_bos
from halo.data.pipeline.prompt_completion import render_prompt_completions, tokenize_completions_alone
from halo.data.pipeline.vlm_rows import build_vlm_history
from halo.data.turn_markers import resolve_eos_token_ids
from halo.data.vlm_render import extract_conversation_images, render_vlm_text, run_vlm_processor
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

#: Pinned inputs: the untouched base checkpoint, the dataset payload and the prompts.
CHECKPOINT_REPO = "google/gemma-4-E4B-it"
CHECKPOINT_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
BASE_REPO = CHECKPOINT_REPO
BASE_REVISION = CHECKPOINT_REVISION
UNIFIED_REPO = "SmartWhatt/thai-spatial-unified"
UNIFIED_REVISION = "6c696f3c3265b225f703a565cf9c71a3e2cdf5d5"
HFJOBS_REPO = "SmartWhatt/thai-spatial-hfjobs"
HERO_REPO = "SmartWhatt/thai-spatial-gemma-hero"

#: Mount points a job may receive read-only volumes at; absent, the same files are downloaded.
MOUNTED_CHECKPOINT = Path("/data/base")
MOUNTED_PACKAGE = Path("/data/unified")

UNIFIED_CONFIG = PROJECT / "configs" / "posttrain" / "unified_dataset.yaml"
COMBINED_CONFIG = PROJECT / "configs" / "posttrain" / "combined.yaml"
TRAIN_TEMPLATE = PROJECT / "configs" / "rl" / "offline_grpo-gemma4-e4b-combined.yaml"
REWARD_CONFIG = PROJECT / "configs" / "rl" / "rewards_gated_auxiliary.yaml"
TRAIN_SCRIPT = REPO / "scripts" / "training" / "grpo" / "offline.py"

PROMPT_VERSION = "combined_system_th/2"
GROUP_SIZE = 8
ROLLOUT_MAX_TOKENS = 768
#: Rendered completions carry the template's assistant opener (3 Gemma 4 tokens) and its turn
#: terminator, so the training cap must sit above the sampling cap or a capped completion loses
#: sampled tail tokens (the parity audit's F4 fix: Gemma 4 needs 768 + 6).
RENDERED_COMPLETION_HEADROOM = 6
ROLLOUT_TEMPERATURE = 1.0
ROLLOUT_TOP_P = 1.0
ROLLOUT_SEED = 42
EVAL_MAX_TOKENS = 1024
SMOKE_ROLLOUT_MAX_TOKENS = 384
SLICE_PATTERNS = [
    "metadata/*",
    "qa/*",
    "images/images-00000.parquet",
    "images/images-00001.parquet",
    "images/images-00002.parquet",
    "images/images-00010.parquet",
    "images/images-00011.parquet",
    "images/images-00012.parquet",
]
#: Prompts generated in one forward when the image tensors stay batch-aligned (set by the CLI).
ROLLOUT_BATCH_PROMPTS = 1
#: Optimizer steps the smoke gate runs when it has at least that many variance groups.
SMOKE_STEPS = 3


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


def read_json_lines(path: Path) -> list[dict[str, Any]]:
    """Read one JSONL file into its row dictionaries; blank lines are skipped."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def write_json_lines(path: Path, rows: list[dict[str, Any]]) -> Path:
    """Write one JSONL file with sorted keys, the export's own deterministic form."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return path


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


def upload_file(local: Path, repo_id: str, path_in_repo: str, repo_type: str) -> dict[str, Any]:
    """Upload one file and return its size and SHA-256 as the evidence record."""
    entry = {"path": str(local), "repo": repo_id, "repo_path": path_in_repo, "bytes": local.stat().st_size}
    entry["sha256"] = sha256_file(local)
    hub_api().upload_file(
        path_or_fileobj=str(local),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type=repo_type,
        commit_message=f"hero gemma: {path_in_repo}",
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
        commit_message=f"hero gemma: {path_in_repo}",
    )
    log(f"uploaded {local} -> {repo_id}:{path_in_repo or '/'} ({total} bytes)")
    return {"path": str(local), "repo": repo_id, "repo_path": path_in_repo, "bytes": total}


# --- Inputs: checkpoint and package ---------------------------------------------------------------


def stage_checkpoint(work: Path) -> dict[str, Any]:
    """The untouched base checkpoint, read by model id at the pinned revision from the Hub cache."""
    log(f"checkpoint {CHECKPOINT_REPO}@{CHECKPOINT_REVISION[:12]} (hub cache, untouched base)")
    return {"path": CHECKPOINT_REPO, "source": "hub", "repo": CHECKPOINT_REPO, "revision": CHECKPOINT_REVISION}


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


def rollout_prompt_order(pool: list[QARecord]) -> list[QARecord]:
    """The rollout order: real photos and rendered scenes interleaved 1:1, then the remaining prompts.

    The clean-validation contract is half real and half rendered; interleaving keeps the measured
    mixed-group set near that mix instead of following the pool's 25/75 split, while the rendered
    tail (and the real photos inside it) still reaches the group target. Each source is shuffled
    with the rollout seed, so the order is deterministic and every prompt comes from the frozen
    pool; no prompt id is taken from another policy's run.
    """
    real = [record for record in pool if not is_rendered(record)]
    rendered = [record for record in pool if is_rendered(record)]
    generator = random.Random(ROLLOUT_SEED)
    generator.shuffle(real)
    generator.shuffle(rendered)
    interleaved = [record for pair in zip(real, rendered) for record in pair]
    return interleaved + real[len(rendered) :] + rendered[len(real) :]


def group_correctness_stats(rewards_path: Path, qa: list[QARecord]) -> dict[str, Any]:
    """Split every prompt group by the base policy's own correctness composition.

    A group only carries a GRPO correctness signal when the eight samples mix correct and wrong
    completions; a group whose rewards differ only in an auxiliary term while every answer is
    equally correct is excluded here, not left to the reward tie test. Returns the split, the
    correct-count histogram, the per-source split and the mixed group ids.
    """
    scored = read_json_lines(rewards_path)
    qa_by_id = qa_index(qa)
    by_group: dict[str, list[dict[str, Any]]] = {}
    for row in scored:
        by_group.setdefault(str(row["qa_id"]), []).append(row)
    if not by_group:
        raise RunnerError(f"no scored reward rows in {rewards_path}")
    counts = {"all_correct": 0, "all_wrong": 0, "mixed": 0}
    histogram = {str(value): 0 for value in range(GROUP_SIZE + 1)}
    sources = {
        source: {"groups": 0, "all_correct": 0, "all_wrong": 0, "mixed": 0, "mixed_with_compliant_correct": 0}
        for source in ("real", "rendered")
    }
    mixed_ids: list[str] = []
    balanced = 0
    for qa_id in sorted(by_group):
        rows = by_group[qa_id]
        if len(rows) != GROUP_SIZE:
            raise RunnerError(f"prompt group {qa_id} holds {len(rows)} scored completions, not {GROUP_SIZE}")
        correct = sum(1 for row in rows if row["correct"])
        compliant_correct = sum(1 for row in rows if row["correct"] and row["compliant"])
        histogram[str(correct)] += 1
        if correct == GROUP_SIZE:
            kind = "all_correct"
        elif correct == 0:
            kind = "all_wrong"
        else:
            kind = "mixed"
            mixed_ids.append(qa_id)
            if correct <= GROUP_SIZE - 2:
                balanced += 1
        counts[kind] += 1
        record = qa_by_id.get(qa_id)
        if record is None:
            raise RunnerError(f"scored group {qa_id} names a prompt absent from the package QA records")
        source = "rendered" if is_rendered(record) else "real"
        sources[source]["groups"] += 1
        sources[source][kind] += 1
        if kind == "mixed" and compliant_correct >= 1:
            sources[source]["mixed_with_compliant_correct"] += 1
    total = sum(counts.values())
    rates = {name: round(value / total, 6) for name, value in counts.items()}
    source_rates = {
        source: {
            "mixed_rate": round(values["mixed"] / values["groups"], 6) if values["groups"] else 0.0,
            "all_wrong_rate": round(values["all_wrong"] / values["groups"], 6) if values["groups"] else 0.0,
            "all_correct_rate": round(values["all_correct"] / values["groups"], 6) if values["groups"] else 0.0,
        }
        for source, values in sources.items()
    }
    return {
        "groups": total,
        "counts": counts,
        "rates": rates,
        "correct_count_histogram": histogram,
        "balanced_mixed_groups": balanced,
        "mixed_qa_ids": mixed_ids,
        "sources": {
            source: {**values, **source_rates[source]} for source, values in sources.items()
        },
    }


def filter_export_to_mixed_groups(export: Path, mixed_ids: list[str]) -> dict[str, Any]:
    """Keep only the groups that mix correct and wrong completions, in place in the train split."""
    train_path = export / "rl" / "offline_grpo" / "train.jsonl"
    rows = read_json_lines(train_path)
    keep = set(mixed_ids)
    kept = [row for row in rows if str(row["qa_id"]) in keep]
    dropped = sorted(str(row["qa_id"]) for row in rows if str(row["qa_id"]) not in keep)
    if not kept:
        raise RunnerError("the mixed-correctness filter left no group; raise the rollout cap")
    write_json_lines(train_path, kept)
    manifest = {
        "path": str(train_path),
        "kept": len(kept),
        "dropped": len(dropped),
        "dropped_qa_ids": dropped,
        "kept_qa_ids": sorted(keep & {str(row["qa_id"]) for row in rows}),
        "kept_qa_ids_sha256": hashlib.sha256("\n".join(sorted(keep)).encode()).hexdigest(),
    }
    write_json(export / "rl" / "offline_grpo" / "mixed_group_manifest.json", manifest)
    log(f"mixed-correctness filter: kept {len(kept)} groups, dropped {len(dropped)}")
    return manifest


# --- In-process generation ------------------------------------------------------------------------


def _load_with_halo(model_id: str, revision: str) -> tuple[Any, Any, str]:
    """Load through Halo's own loader, which resolves each tower's attention label (Gemma 4's audio
    tower takes eager alone, so a single label passed to every sub-model fails the build)."""
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.model_loading.parallel.loader import load_distributed_model
    from halo.runtime.process_group import init_distributed

    init_distributed()
    model, tokenizer = load_distributed_model(
        model_id,
        ParallelismConfig(ep_size=1),
        dtype=torch.bfloat16,
        trust_remote_code=False,
        use_liger_kernel=False,
        revision=revision,
    )
    return model, tokenizer, "halo:load_distributed_model"


def load_policy(model_dir: Any, adapter_dir: Path | None = None) -> tuple[Any, Any, dict[str, Any]]:
    """Load the base checkpoint with its native processor, optionally wrapping a PEFT adapter.

    Halo's loader is the primary route: the checkpoint is a composite whose audio tower refuses the
    run's attention label, and Halo resolves that per sub-config. Plain transformers classes are the
    fallback, with no attention label so each sub-model keeps its own default.
    """
    processor = load_processor(model_dir)
    processor.tokenizer.padding_side = "left"
    model = None
    route = None
    attempts: list[str] = []
    try:
        model, _tokenizer, route = _load_with_halo(str(model_dir), CHECKPOINT_REVISION)
        log(f"policy loaded via {route}")
    except Exception as exc:  # the image varies by release; record and try the next route
        attempts.append(f"halo: {type(exc).__name__}: {str(exc)[:300]}")
        log(f"halo loader route failed: {attempts[-1]}")
    if model is None:
        for class_name in ("AutoModelForImageTextToText", "AutoModelForMultimodalLM", "AutoModelForVision2Seq"):
            model_class = getattr(transformers, class_name, None)
            if model_class is None:
                continue
            try:
                model = model_class.from_pretrained(
                    str(model_dir),
                    dtype=torch.bfloat16,
                    device_map={"": "cuda:0"},
                )
                route = class_name
                log(f"policy loaded via {class_name}")
                break
            except Exception as exc:
                attempts.append(f"{class_name}: {type(exc).__name__}: {str(exc)[:200]}")
    if model is None:
        raise RunnerError("cannot load the base checkpoint: " + " | ".join(attempts))
    model.eval()
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        model.eval()
        log(f"adapter loaded from {adapter_dir}")
    return model, processor, {"route": route, "attempts": attempts}


def load_processor(model_dir: Any) -> Any:
    """The checkpoint's native processor, probing the auto class then the concrete class."""
    attempts: list[str] = []
    try:
        return transformers.AutoProcessor.from_pretrained(str(model_dir))
    except Exception as exc:
        attempts.append(f"AutoProcessor: {type(exc).__name__}: {str(exc)[:200]}")
    processor_class = getattr(transformers, "Gemma4Processor", None)
    if processor_class is not None:
        try:
            return processor_class.from_pretrained(str(model_dir))
        except Exception as exc:
            attempts.append(f"Gemma4Processor: {type(exc).__name__}: {str(exc)[:200]}")
    raise RunnerError("cannot load the checkpoint processor: " + " | ".join(attempts))


def chat_text(processor: Any, system_prompt: str, question: str) -> str:
    """The exact chat text rollout generation and the training rows share.

    Gemma 4's stock template supports a native system role; a template that refuses it gets the
    system prompt folded into the user turn instead.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
    ]
    try:
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        merged = f"{system_prompt}\n\n{question}"
        return processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": merged}]}],
            tokenize=False,
            add_generation_prompt=True,
        )


def _token_id_set(value: Any) -> frozenset[int]:
    """One id or a list of ids as a set, the shape a generation config declares its stops in."""
    if value is None:
        return frozenset()
    if isinstance(value, int):
        return frozenset({value})
    return frozenset(int(item) for item in value if item is not None)


def verify_training_row_token_parity(
    model: Any,
    processor: Any,
    system_prompt: str,
    record: QARecord,
    image: ImageRecord,
    export: Path,
) -> dict[str, Any]:
    """Sample one completion and prove its offline-GRPO training row tokenizes as the rollout did.

    The row is rebuilt exactly as Halo's image map rebuilds it (native processor, same template,
    same image file, same helper functions), then compared with the rollout prompt's own ids: the
    training prompt must be that prompt minus the generation header, the completion must open with
    exactly that header, the sampled tokens must be covered, and the image tensors must be equal.
    """
    tokenizer = processor.tokenizer
    pixels = [open_image(resolve_image_path(image, export))]
    rollout_text = chat_text(processor, system_prompt, record.question_th)
    rollout_encoded = _processor_batch(processor, [rollout_text], pixels)
    rollout_ids = rollout_encoded["input_ids"][0].tolist()
    eos_token_id = _served_eos_token_ids(model, tokenizer)
    pad_token_id = _generation_pad_token_id(tokenizer, eos_token_id)
    batch = {key: value.to("cuda") if torch.is_tensor(value) else value for key, value in rollout_encoded.items()}
    torch.manual_seed(ROLLOUT_SEED)
    with torch.inference_mode():
        output = model.generate(
            **batch,
            max_new_tokens=SMOKE_ROLLOUT_MAX_TOKENS,
            do_sample=True,
            temperature=ROLLOUT_TEMPERATURE,
            top_p=ROLLOUT_TOP_P,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
        )
    generated_ids = output[0, len(rollout_ids) :].tolist()
    completion = tokenizer.decode(generated_ids, skip_special_tokens=True)
    content_ids = list(generated_ids)
    stops = _token_id_set(eos_token_id)
    while content_ids and content_ids[-1] in stops:
        content_ids.pop()

    prompt_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": record.question_th}]},
    ]
    history, row_images = build_vlm_history(prompt_messages, pixels)
    row_pixels = [item.pixels for item in row_images]
    completion_history, completion_images = extract_conversation_images(
        [{"role": "assistant", "content": [{"type": "text", "text": completion}]}]
    )
    if completion_images:
        raise RunnerError("the parity check's completion rendered as an image turn")
    prompt_text, completion_texts = render_prompt_completions(
        partial(render_vlm_text, processor), history, [("completions", completion_history)]
    )
    training_encoded = run_vlm_processor(processor, [prompt_text], [row_pixels])
    prompt_ids = training_encoded["input_ids"][0].tolist()
    if lacks_emitted_bos(prompt_ids, tokenizer):
        prompt_ids = [tokenizer.bos_token_id, *prompt_ids]
    eos_token_ids = resolve_eos_token_ids(
        tokenizer, getattr(model, "config", None), getattr(model, "generation_config", None)
    )
    completion_ids = tokenize_completions_alone(
        completion_texts,
        tokenizer,
        max_completion_length=ROLLOUT_MAX_TOKENS + RENDERED_COMPLETION_HEADROOM,
        eos_token_ids=eos_token_ids,
    )[0]
    content_expected = tokenizer(completion, add_special_tokens=False)["input_ids"]
    training_sequence = prompt_ids + completion_ids
    rollout_content_sequence = rollout_ids + content_ids
    prompt_matches = bool(prompt_ids) and prompt_ids == rollout_ids[: len(prompt_ids)]
    header = rollout_ids[len(prompt_ids) :] if prompt_matches else []
    rollout_side = rollout_encoded.get("pixel_values")
    training_side = training_encoded.get("pixel_values")
    checks = {
        "prompt_prefix_matches": prompt_matches,
        "completion_opens_with_generation_header": bool(header) and completion_ids[: len(header)] == header,
        "training_sequence_covers_rollout_prompt": training_sequence[: len(rollout_ids)] == rollout_ids,
        "image_pixels_identical": bool(
            rollout_side is not None and training_side is not None and torch.equal(rollout_side, training_side)
        ),
        "completion_text_roundtrip_exact": content_expected == content_ids,
        "training_sequence_covers_sampled_tokens": training_sequence[: len(rollout_content_sequence)]
        == rollout_content_sequence,
    }
    structural = (
        checks["prompt_prefix_matches"]
        and checks["completion_opens_with_generation_header"]
        and checks["training_sequence_covers_rollout_prompt"]
        and checks["image_pixels_identical"]
    )
    result = {
        "qa_id": record.qa_id,
        "source": "rendered" if is_rendered(record) else "real",
        "pass": structural,
        "checks": checks,
        "prompt_tokens": len(prompt_ids),
        "generation_header_tokens": len(header),
        "completion_tokens": len(completion_ids),
        "sampled_tokens": len(generated_ids),
        "prompt_rendered_sha256": hashlib.sha256(prompt_text.encode()).hexdigest(),
        "completion_sha256": hashlib.sha256(completion.encode()).hexdigest(),
        "prompt_tail_text": prompt_text[-160:],
        "completion_head_text": completion[:160],
        "prompt_tail_ids": prompt_ids[-8:],
        "completion_head_ids": completion_ids[: len(header) + 8],
        "prompt_tail_decoded": tokenizer.decode(prompt_ids[-8:]),
        "completion_head_decoded": tokenizer.decode(completion_ids[: len(header) + 8]),
        "training_runtime": "halo:tokenize_offline_grpo_vlm_rows",
    }
    log(
        f"token parity ({record.qa_id}): pass={result['pass']} prompt={len(prompt_ids)} "
        f"(prefix={checks['prompt_prefix_matches']}) header={len(header)} "
        f"(exact={checks['completion_opens_with_generation_header']}) "
        f"completion={len(completion_ids)} sampled={len(generated_ids)} "
        f"images={checks['image_pixels_identical']} roundtrip={checks['completion_text_roundtrip_exact']}"
    )
    return result


def open_image(path: Path) -> Image.Image:
    """Load one stored image as RGB."""
    return Image.open(path).convert("RGB")


def repeat_single_prompt(inputs: dict[str, Any], count: int) -> dict[str, Any]:
    """Tile one processed prompt ``count`` times so one prompt samples ``count`` completions in a batch."""
    repeated: dict[str, Any] = {}
    for key, value in inputs.items():
        if not torch.is_tensor(value):
            repeated[key] = value
        elif key in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw", "second_per_grid_ts"):
            repeated[key] = value.repeat(count, 1) if value.dim() > 1 else value.repeat(count)
        else:
            repeated[key] = value.repeat(count, 1) if value.dim() > 1 else value.repeat(count)
    return repeated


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


def _served_eos_token_ids(model: Any, tokenizer: Any) -> Any:
    """The ids a served checkpoint stops at: the generation config's, else the tokenizer's."""
    declared = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    return declared if declared is not None else tokenizer.eos_token_id


def _generation_pad_token_id(tokenizer: Any, eos_token_id: Any) -> int:
    """The id generation fills padded positions with."""
    if tokenizer.pad_token_id is not None:
        return tokenizer.pad_token_id
    return eos_token_id[0] if isinstance(eos_token_id, (list, tuple)) else eos_token_id


def generation_contract(model: Any, processor: Any) -> dict[str, Any]:
    """The decoding contract a completion can be traced to."""
    tokenizer = processor.tokenizer
    eos_token_id = _served_eos_token_ids(model, tokenizer)
    return {
        "eos_token_id": eos_token_id,
        "pad_token_id": _generation_pad_token_id(tokenizer, eos_token_id),
        "temperature": ROLLOUT_TEMPERATURE,
        "top_p": ROLLOUT_TOP_P,
        "max_tokens": ROLLOUT_MAX_TOKENS,
        "seed": ROLLOUT_SEED,
        "num_samples": GROUP_SIZE,
        "batch_prompts": ROLLOUT_BATCH_PROMPTS,
    }


def _expandable(inputs: dict[str, Any], batch: int) -> bool:
    """Whether ``generate``'s ``num_return_sequences`` expansion maps every image tensor correctly.

    The expansion repeat-interleaves every tensor along dim 0 by the sample count, so an image
    tensor whose first dim is not the prompt batch (flattened patches, per-patch positions) would be
    expanded per patch. Such a batch generates one prompt at a time instead.
    """
    for key in ("pixel_values", "image_position_ids", "image_grid_thw", "pixel_attention_mask"):
        value = inputs.get(key)
        if torch.is_tensor(value) and value.dim() > 0 and int(value.shape[0]) != batch:
            return False
    return True


def _processor_batch(processor: Any, texts: list[str], pixels: list[Image.Image], *, padding: bool = True) -> dict:
    """Process several prompts at once, nesting each prompt's images so a per-sample processor validates.

    Gemma 4's processor counts the images of each sample and refuses a flat list, so the images go in
    one list per prompt; a processor that wants a flat list is retried flat.
    """
    try:
        return processor(text=texts, images=[[image] for image in pixels], return_tensors="pt", padding=padding)
    except (TypeError, ValueError):
        return processor(text=texts, images=list(pixels), return_tensors="pt", padding=padding)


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
    batch_prompts: int = 1,
) -> dict[str, Any]:
    """Sample ``num_samples`` completions per QA record from the loaded policy.

    ``batch_prompts`` > 1 generates several prompts in one forward with ``num_return_sequences``,
    which is much faster than one prompt at a time. A group whose decoded samples include an empty
    completion is dropped whole and counted: the GRPO exporter refuses a non-uniform group.
    """
    tokenizer = processor.tokenizer
    eos_token_id = _served_eos_token_ids(model, tokenizer)
    pad_token_id = _generation_pad_token_id(tokenizer, eos_token_id)
    stamp = completion_stamp(system_prompt=system_prompt, num_samples=num_samples, max_tokens=max_tokens)
    stamp["batch_prompts"] = batch_prompts
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    written_groups = 0
    dropped_groups = 0
    written_completions = 0
    new_tokens = 0
    single_prompt_batches = 0

    def sample_one(record: QARecord, image: ImageRecord) -> list[str]:
        nonlocal new_tokens
        text = chat_text(processor, system_prompt, record.question_th)
        inputs = processor(text=[text], images=[open_image(resolve_image_path(image, export))], return_tensors="pt")
        prompt_length = int(inputs["input_ids"].shape[1])
        batch = {
            key: value.to("cuda") if torch.is_tensor(value) else value
            for key, value in repeat_single_prompt(inputs, num_samples).items()
        }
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
        new_tokens += int(output.shape[1] - prompt_length) * num_samples
        return tokenizer.batch_decode(output[:, prompt_length:], skip_special_tokens=True)

    def sample_many(chunk: list[QARecord], chunk_images: list[ImageRecord]) -> list[list[str]] | None:
        nonlocal new_tokens
        texts = [chat_text(processor, system_prompt, record.question_th) for record in chunk]
        pixels = [open_image(resolve_image_path(image, export)) for image in chunk_images]
        inputs = _processor_batch(processor, texts, pixels)
        inputs = ensure_left_padding(inputs, pad_token_id)
        if not _expandable(inputs, len(chunk)):
            return None
        prompt_length = int(inputs["input_ids"].shape[1])
        batch = {key: value.to("cuda") if torch.is_tensor(value) else value for key, value in inputs.items()}
        with torch.inference_mode():
            output = model.generate(
                **batch,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=ROLLOUT_TEMPERATURE,
                top_p=ROLLOUT_TOP_P,
                num_return_sequences=num_samples,
                pad_token_id=pad_token_id,
                eos_token_id=eos_token_id,
            )
        new_tokens += int(output.shape[1] - prompt_length) * len(chunk) * num_samples
        decoded = tokenizer.batch_decode(output[:, prompt_length:], skip_special_tokens=True)
        return [decoded[index * num_samples : (index + 1) * num_samples] for index in range(len(chunk))]

    def record_group(handle: Any, record: QARecord, completions: list[str]) -> None:
        nonlocal written_groups, dropped_groups, written_completions
        if any(not completion.strip() for completion in completions):
            dropped_groups += 1
            return
        for sample_index, completion in enumerate(completions):
            handle.write(
                json.dumps(
                    {"qa_id": record.qa_id, "sample_index": sample_index, "completion": completion, "policy": stamp},
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
        handle.flush()
        written_groups += 1
        written_completions += len(completions)

    with out_path.open("w", encoding="utf-8") as handle:
        index = 0
        while index < len(records):
            chunk = records[index : index + batch_prompts]
            chunk_images: list[ImageRecord] = []
            for record in chunk:
                image = images_by_id.get(record.image_id)
                if image is None:
                    raise RunnerError(f"QA record {record.qa_id} names image {record.image_id} with no record")
                chunk_images.append(image)
            torch.manual_seed(ROLLOUT_SEED + index)
            grouped = sample_many(chunk, chunk_images) if batch_prompts > 1 else None
            if grouped is None:
                single_prompt_batches += len(chunk)
                for offset, record in enumerate(chunk):
                    torch.manual_seed(ROLLOUT_SEED + index + offset)
                    record_group(handle, record, sample_one(record, chunk_images[offset]))
            else:
                for record, completions in zip(chunk, grouped, strict=True):
                    record_group(handle, record, completions)
            index += len(chunk)
            if written_groups and written_groups % 20 == 0:
                elapsed = time.monotonic() - started
                log(
                    f"rollouts {written_groups}/{len(records)} prompts, {written_completions} completions, "
                    f"{new_tokens} new tokens, {elapsed:.0f}s"
                )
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
        "batch_prompts": batch_prompts,
        "single_prompt_batches": single_prompt_batches,
        "completions_path": str(out_path),
    }
    write_json(out_path.parent / "rollouts.manifest.json", result)
    log(
        f"rollout generation done: {written_completions} completions in {elapsed:.0f}s "
        f"({result['tokens_per_second']} tok/s, grouped={batch_prompts > 1 and single_prompt_batches == 0})"
    )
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
    eos_token_id = _served_eos_token_ids(model, tokenizer)
    pad_token_id = _generation_pad_token_id(tokenizer, eos_token_id)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    tokens = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            texts = [chat_text(processor, system_prompt, item["question"]) for item in chunk]
            pix = [open_image(Path(item["image_path"])) for item in chunk]
            inputs = _processor_batch(processor, texts, pix)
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
    max_steps: int | None,
    save_steps: int,
    warmup_steps: int,
    learning_rate: float = 5.0e-7,
    test_size: float | None = 0.05,
) -> Path:
    """Write the Halo offline-GRPO config for this job's rows from the project's combined recipe."""
    payload = yaml.safe_load(TRAIN_TEMPLATE.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RunnerError(f"{TRAIN_TEMPLATE} is not a YAML mapping")
    payload.update(
        {
            "model_name_or_path": str(model_path),
            "dataset": [str(dataset)],
            "output_dir": str(output_dir),
            "max_completion_length": ROLLOUT_MAX_TOKENS + RENDERED_COMPLETION_HEADROOM,
            "max_prompt_length": 8192,
            "test_size": test_size,
            "per_device_train_batch_size": 1,
            "per_device_eval_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "learning_rate": learning_rate,
            "lr_scheduler_type": "cosine",
            "warmup_steps": warmup_steps,
            "num_train_epochs": 1.0,
            "save_steps": save_steps,
            "save_total_limit": 10,
            "save_only_model": True,
            "logging_steps": 1,
            "logging_first_step": True,
            "report_to": "none",
            "eval_strategy": "no",
            "dataloader_num_workers": 2,
            "remove_unused_columns": False,
            "dataloader_drop_last": True,
            "drop_degenerate_groups": True,
            "use_peft": True,
            "lora_r": 32,
            "lora_alpha": 64,
            "lora_target_modules": (
                r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
            ),
        }
    )
    payload["model_revision"] = CHECKPOINT_REVISION
    payload["attn_implementation"] = "sdpa"
    payload["pad_token"] = "<pad>"
    payload["eos_token"] = "<turn|>"
    payload["gradient_checkpointing"] = True
    payload["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    payload.pop("max_pixels", None)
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
    # The runner itself is launched by torchrun for Halo's loader; the trainer process must build
    # its own single-process group, so the outer launcher's rendezvous is dropped.
    for key in list(environment):
        if key.startswith(("TORCHELASTIC_", "SLURM_", "OMPI_", "PMI_")) or key in (
            "RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK",
            "GROUP_WORLD_SIZE", "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
        ):
            environment.pop(key, None)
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


def train_log_metrics(log_path: Path) -> dict[str, Any]:
    """Loss, gradient norm, step time and memory the way Halo's log prints them."""
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    import re

    number = r"([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
    losses = [
        float(value)
        for value in re.findall(r"'loss':\s*'?" + number, text) + re.findall(r"'train_loss':\s*'?" + number, text)
    ]
    grad_norms = [float(value) for value in re.findall(r"'grad_norm':\s*'?" + number, text)]
    peaks = [float(value) for value in re.findall(r"(?:peak|max_memory)[^0-9]{0,40}" + number, text)]
    seconds = [float(value) for value in re.findall(r"'train_runtime':\s*'?" + number, text)]
    steps_per_second = [float(value) for value in re.findall(r"'train_steps_per_second':\s*'?" + number, text)]
    return {
        "loss_count": len(losses),
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "grad_norm_first": grad_norms[0] if grad_norms else None,
        "grad_norm_last": grad_norms[-1] if grad_norms else None,
        "peak_memory_values": peaks[:5],
        "train_runtime_seconds": seconds[0] if seconds else None,
        "train_steps_per_second": steps_per_second[0] if steps_per_second else None,
        "seconds_per_step": round(seconds[0] / losses.__len__(), 3) if seconds and losses else None,
        "log_tail": text.splitlines()[-15:],
    }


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
    metrics = document["models"][0]["metrics"]
    candidate = metrics["overall"]
    result = {
        "symbolic_accuracy": candidate["symbolic_accuracy"],
        "lenient_accuracy": candidate["lenient_accuracy"],
        "compliance_rate": candidate["compliance_rate"],
        "reasoning_language_rate": candidate.get("reasoning_language_rate"),
        "format_valid_rate": candidate.get("format_valid_rate"),
        "count": candidate["count"],
        "missing": candidate["missing_count"],
        "by_source": metrics.get("by_source"),
        "by_skill": metrics.get("by_skill"),
        "macro_skill_accuracy": metrics.get("macro_skill_accuracy"),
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
            "by_source": comparison.get("by_source"),
            "by_skill": comparison.get("by_skill"),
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


def stage_smoke(work: Path, run_id: str) -> int:
    """The pipeline gate: load, generate, export rows, real Halo steps, reload, evaluate."""
    ensure_repo(HFJOBS_REPO, "dataset")
    report: dict[str, Any] = {"stage": "smoke", "run_id": run_id, "started_at": utc_stamp()}
    work.mkdir(parents=True, exist_ok=True)
    checkpoint = stage_checkpoint(work)
    package = stage_package(work, scope="slice")
    report.update({"checkpoint": checkpoint, "package": package})

    export, images, qa, _recovered = recover_package(Path(package["path"]), work)
    images_by_id = image_index(images)
    combined = load_combined_config(COMBINED_CONFIG)
    system_prompt = combined.system_prompt
    prompt_file = export / "prompts" / "system_th.txt"
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    prompt_file.write_text(combined.system_prompt, encoding="utf-8")

    train_records = [record for record in qa if record.split == "train"]
    rendered = [record for record in train_records if is_rendered(record)]
    real = [record for record in train_records if not is_rendered(record)]
    prompts = (rendered[:12] + real[:6])[:16]
    eval_records = [record for record in qa if record.split == "val"]
    eval_rendered = [record for record in eval_records if is_rendered(record)]
    eval_real = [record for record in eval_records if not is_rendered(record)]
    held_out = (eval_rendered[:4] + eval_real[:4])[:8]
    if len(prompts) < 4 or len(held_out) < 4:
        raise RunnerError(
            f"the package slice recovered too few records: {len(prompts)} train prompts, {len(held_out)} val rows "
            f"({len(images)} images); widen SLICE_PATTERNS or use the full package"
        )
    report["slice"] = {
        "train_prompts": len(prompts),
        "held_out": len(held_out),
        "images": len(images),
        "qa": len(qa),
        "rendered_prompts": len([record for record in prompts if is_rendered(record)]),
        "real_prompts": len([record for record in prompts if not is_rendered(record)]),
    }
    log(f"smoke slice: {report['slice']}")

    started = time.monotonic()
    model, processor, loaded = load_policy(checkpoint["path"])
    report["load_seconds"] = round(time.monotonic() - started, 1)
    report["loaded"] = loaded
    report["generation"] = generation_contract(model, processor)
    report["template_sample"] = chat_text(processor, system_prompt, prompts[0].question_th)

    rollout_dir = work / "rollouts" / "smoke"
    rollout = generate_rollouts(
        model,
        processor,
        prompts,
        images_by_id,
        export,
        system_prompt,
        rollout_dir / "completions.jsonl",
        num_samples=GROUP_SIZE,
        max_tokens=SMOKE_ROLLOUT_MAX_TOKENS,
        batch_prompts=2,
    )
    report["rollout"] = rollout

    image_control: list[dict[str, Any]] = []
    grey = Image.new("RGB", (1024, 768), (128, 128, 128))
    tokenizer = processor.tokenizer
    eos_token_id = _served_eos_token_ids(model, tokenizer)
    pad_token_id = _generation_pad_token_id(tokenizer, eos_token_id)
    reward_config, _ = load_reward()
    for record in prompts[:4]:
        image = images_by_id[record.image_id]
        text = chat_text(processor, system_prompt, record.question_th)
        predictions: dict[str, str] = {}
        for label, image_object in (("image", open_image(resolve_image_path(image, export))), ("grey", grey)):
            inputs = processor(text=[text], images=[image_object], return_tensors="pt")
            batch = {key: value.to("cuda") if torch.is_tensor(value) else value for key, value in inputs.items()}
            with torch.inference_mode():
                output = model.generate(
                    **batch,
                    max_new_tokens=SMOKE_ROLLOUT_MAX_TOKENS,
                    do_sample=False,
                    pad_token_id=pad_token_id,
                    eos_token_id=eos_token_id,
                )
            predictions[label] = tokenizer.batch_decode(
                output[:, int(inputs["input_ids"].shape[1]) :], skip_special_tokens=True
            )[0]
        image_score = score_combined_completion(predictions["image"], record, reward_config)
        grey_score = score_combined_completion(predictions["grey"], record, reward_config)
        image_control.append(
            {
                "qa_id": record.qa_id,
                "question": record.question_th,
                "image_answer": predictions["image"],
                "image_correct": image_score.correct,
                "grey_answer": predictions["grey"],
                "grey_correct": grey_score.correct,
                "answers_differ": predictions["image"] != predictions["grey"],
            }
        )
    report["image_control"] = image_control
    log(
        f"image control: {sum(row['image_correct'] for row in image_control)}/4 correct with image, "
        f"{sum(row['answers_differ'] for row in image_control)}/4 answers change on a grey image"
    )
    free_policy(model)

    scoring = score_and_export_rows(work, export, qa, rollout_dir / "completions.jsonl", drop_degenerate=True)
    report["scoring"] = scoring
    if scoring["grpo"]["groups"] == 0:
        raise RunnerError("every smoke group was degenerate (identical rewards); the gate cannot train a step")

    train_config = write_train_config(
        work,
        dataset=export / "rl" / "offline_grpo" / "train.jsonl",
        output_dir=work / "train" / "grpo",
        model_path=Path(checkpoint["path"]),
        max_steps=min(SMOKE_STEPS, scoring["grpo"]["groups"]),
        save_steps=1,
        warmup_steps=0,
    )
    train_result = run_halo_train(work, train_config, timeout=1500.0)
    report["training"] = train_result
    report["train_metrics"] = train_log_metrics(work / "train" / "train.log")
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
    trainer_state = read_json(adapter_dir / "trainer_state.json") if (adapter_dir / "trainer_state.json").is_file() else {}
    report["training"]["global_step"] = trainer_state.get("global_step")
    log(
        f"train metrics: loss={report['train_metrics']['loss_first']} -> {report['train_metrics']['loss_last']}, "
        f"grad_norm={report['train_metrics']['grad_norm_last']}, log={report['train_metrics']['loss_count']} lines"
    )

    reload_started = time.monotonic()
    first_model, first_processor, _ = load_policy(checkpoint["path"], adapter_dir)
    second_model, second_processor, _ = load_policy(checkpoint["path"], adapter_dir)
    reload_items = [
        {
            "question_id": record.qa_id,
            "question": record.question_th,
            "image_path": str(resolve_image_path(images_by_id[record.image_id], export)),
        }
        for record in held_out
    ]
    generate_predictions(
        first_model, first_processor, reload_items, system_prompt, work / "eval" / "smoke_reload_a" / "predictions.jsonl",
        max_tokens=SMOKE_ROLLOUT_MAX_TOKENS, batch_size=4, label="reload-a",
    )
    generate_predictions(
        second_model, second_processor, reload_items, system_prompt, work / "eval" / "smoke_reload_b" / "predictions.jsonl",
        max_tokens=SMOKE_ROLLOUT_MAX_TOKENS, batch_size=4, label="reload-b",
    )
    rows_a = [json.loads(line) for line in (work / "eval" / "smoke_reload_a" / "predictions.jsonl").read_text().splitlines()]
    rows_b = [json.loads(line) for line in (work / "eval" / "smoke_reload_b" / "predictions.jsonl").read_text().splitlines()]
    equal = [row["completion"] for row in rows_a] == [row["completion"] for row in rows_b]

    qa_by_id = qa_index(qa)
    scored_held_out = []
    for row in rows_a:
        record = qa_by_id[row["question_id"]]
        breakdown = score_combined_completion(row["completion"], record, reward_config)
        scored_held_out.append(
            {
                "qa_id": row["question_id"],
                "completion": row["completion"],
                "correct": breakdown.correct,
                "compliant": breakdown.compliant,
                "reward": breakdown.total,
            }
        )
    report["reload"] = {
        "adapter_dir": str(adapter_dir),
        "adapter_files": {path.name: sha256_file(path) for path in sorted(adapter_dir.glob("adapter_*"))},
        "reload_seconds": round(time.monotonic() - reload_started, 1),
        "independent_reloads_identical": equal,
        "predictions_sha256": {
            "a": sha256_file(work / "eval" / "smoke_reload_a" / "predictions.jsonl"),
            "b": sha256_file(work / "eval" / "smoke_reload_b" / "predictions.jsonl"),
        },
    }
    accuracy = sum(row["correct"] for row in scored_held_out) / len(scored_held_out)
    compliance = sum(row["compliant"] for row in scored_held_out) / len(scored_held_out)
    report["eval"] = {
        "rows": scored_held_out,
        "correctness": accuracy,
        "compliance": compliance,
        "count": len(scored_held_out),
    }
    free_policy(first_model)
    free_policy(second_model)
    log(f"smoke evaluation: correctness={accuracy:.3f} compliance={compliance:.3f} on {len(scored_held_out)} rows")
    log(f"reload equality: {equal}")

    report["finished_at"] = utc_stamp()
    report_path = write_json(work / "reports" / "smoke_report.json", report)
    upload_file(report_path, HFJOBS_REPO, f"gemma/smoke/{run_id}/report.json", "dataset")
    write_json(work / "reports" / "smoke_summary.json", {
        "stage": "smoke",
        "run_id": run_id,
        "pass": bool(equal and report["training"]["returncode"] == 0 and len(scored_held_out) == len(held_out)),
        "correctness": accuracy,
        "compliance": compliance,
        "grad_global_step": report["training"].get("global_step"),
        "generation": report["generation"],
        "image_control": {
            "image_correct": sum(row["image_correct"] for row in image_control),
            "grey_correct": sum(row["grey_correct"] for row in image_control),
            "answers_differ": sum(row["answers_differ"] for row in image_control),
        },
        "rollout": {
            key: rollout[key]
            for key in ("groups_written", "groups_dropped_empty", "completions", "new_tokens", "seconds", "single_prompt_batches")
        },
        "train_metrics": report["train_metrics"],
        "scoring": {
            "reward_mean": scoring["reward_summary"]["reward"]["mean"],
            "correctness_rate": scoring["reward_summary"]["correctness_rate"],
            "groups": scoring["grpo"]["groups"],
            "dropped_degenerate": scoring["grpo"]["dropped_degenerate"],
        },
        "reload_identical": equal,
        "reported": str(report_path),
    })
    return 0


def fixture_predictions_paths(export: Path) -> tuple[Path, Path, list[dict[str, Any]], list[dict[str, Any]]]:
    """The clean-val and sealed-test manifests and their question/image items."""
    val_manifest = export / "eval" / "combined_val" / "manifest.json"
    test_manifest = export / "eval" / "combined_test" / "manifest.json"
    return val_manifest, test_manifest, eval_items(val_manifest), eval_items(test_manifest)


def upload_trained_bundle(
    work: Path,
    *,
    run_id: str,
    adapter_dir: Path,
    all_checkpoints: tuple[tuple[int, Path], ...] = (),
    stage_name: str = "round",
    save_steps: int = 50,
    training: dict[str, Any],
    train_metrics: dict[str, Any],
    rollout: dict[str, Any],
    group_count: int,
    eval_rows: int,
    learning_rate: float,
) -> dict[str, Any]:
    """Upload the trained adapter with its processor and metrics before any evaluation runs.

    A post-training bug must not be able to destroy the artifact, so this runs first after the trainer
    exits and before the first evaluation generation. The final adapter rides a tar with the processor
    files, and every other saved checkpoint's adapter is uploaded beside it, so a checkpoint-selection
    evaluation can never be the only copy and no adapter needs recompressing into one archive.
    """
    ensure_repo(HFJOBS_REPO, "dataset")
    bundle = work / "artifacts" / "trained_bundle"
    if bundle.exists():
        shutil.rmtree(bundle)
    (bundle / "adapter").mkdir(parents=True)
    for source in sorted(adapter_dir.glob("adapter_*")):
        shutil.copy2(source, bundle / "adapter" / source.name)
    base_files = work / "artifacts" / "bundle_processor_files"
    base_files.mkdir(parents=True, exist_ok=True)
    small = [
        "config.json", "chat_template.jinja", "processor_config.json", "preprocessor_config.json",
        "tokenizer_config.json", "tokenizer.json", "generation_config.json", "special_tokens_map.json",
    ]
    snapshot_download(
        repo_id=CHECKPOINT_REPO,
        revision=CHECKPOINT_REVISION,
        local_dir=str(base_files),
        allow_patterns=small,
        token=os.environ.get("HF_TOKEN"),
    )
    for name in small:
        if (base_files / name).is_file():
            shutil.copy2(base_files / name, bundle / name)
    write_json(
        bundle / "adapter_sha256.json",
        {
            str(path.relative_to(bundle)): sha256_file(path)
            for path in sorted(bundle.rglob("adapter_*"))
            if path.is_file()
        },
    )
    write_json(bundle / "training_metrics.json", {
        "base_checkpoint": {"repo": CHECKPOINT_REPO, "revision": CHECKPOINT_REVISION},
        "dataset": {"repo": UNIFIED_REPO, "revision": UNIFIED_REVISION, "version": "unified-v1.1.0"},
        "rollout": rollout,
        "variance_groups": group_count,
        "training": training,
        "logged_metrics": train_metrics,
        "lora": {"r": 32, "alpha": 64, "learning_rate": learning_rate, "epochs": 1.0, "save_steps": save_steps},
        "checkpoints": [step for step, _ in all_checkpoints],
        "eval_rows": eval_rows,
        "created_at": utc_stamp(),
    })
    archive = make_tar(bundle, work / "artifacts" / "trained_bundle.tar.gz")
    upload = upload_file(
        Path(archive["path"]), HFJOBS_REPO, f"gemma/{stage_name}/{run_id}/trained_bundle.tar.gz", "dataset"
    )
    checkpoint_uploads = []
    for step, checkpoint_dir in all_checkpoints:
        if checkpoint_dir == adapter_dir:
            continue
        for source in sorted(checkpoint_dir.glob("adapter_*")):
            checkpoint_uploads.append(
                upload_file(
                    source,
                    HFJOBS_REPO,
                    f"gemma/{stage_name}/{run_id}/checkpoints/step-{step:04d}/{source.name}",
                    "dataset",
                )
            )
    log(
        f"uploaded the trained adapter bundle and {len(checkpoint_uploads)} extra checkpoint files "
        f"({len(all_checkpoints)} checkpoints) before evaluation"
    )
    return {
        "archive": archive,
        "upload": upload,
        "checkpoint_uploads": checkpoint_uploads,
        "local": str(bundle),
    }


def publish_adapter(
    work: Path,
    *,
    run_id: str,
    adapter_dir: Path,
    base_metrics: dict[str, Any],
    trained_metrics: dict[str, Any],
    comparison: dict[str, Any],
    rollout: dict[str, Any],
    training: dict[str, Any],
    train_metrics: dict[str, Any],
    eval_rows: int,
    selection: list[dict[str, Any]],
) -> dict[str, Any]:
    """Publish the private adapter with its processor, training manifest and measured metrics."""
    ensure_repo(HERO_REPO, "model")
    publish_dir = work / "publish"
    if publish_dir.exists():
        shutil.rmtree(publish_dir)
    adapter_out = publish_dir / "adapter"
    adapter_out.mkdir(parents=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copy2(adapter_dir / name, adapter_out / name)
    base_files = work / "publish_base_files"
    base_files.mkdir(parents=True, exist_ok=True)
    small = [
        "config.json", "chat_template.jinja", "processor_config.json", "preprocessor_config.json",
        "tokenizer_config.json", "tokenizer.json", "generation_config.json", "special_tokens_map.json",
    ]
    snapshot_download(
        repo_id=CHECKPOINT_REPO,
        revision=CHECKPOINT_REVISION,
        local_dir=str(base_files),
        allow_patterns=small,
        token=os.environ.get("HF_TOKEN"),
    )
    for name in small:
        source = base_files / name
        if source.is_file():
            shutil.copy2(source, publish_dir / name)
    commands = {
        "smoke": (
            "bash projects/thai_spatial/hfjobs/submit_job.sh gemma 45m "
            "'torchrun --nproc_per_node=1 projects/thai_spatial/hfjobs/gemma_runner.py smoke "
            "--work-dir /workspace/work'"
        ),
        "round": (
            "bash projects/thai_spatial/hfjobs/submit_job.sh gemma 3h "
            "'torchrun --nproc_per_node=1 projects/thai_spatial/hfjobs/gemma_runner.py round "
            "--work-dir /workspace/work --rollout-prompts 300 --eval-rows 200'"
        ),
    }
    training_manifest = {
        "hero_run": run_id,
        "base_checkpoint": {"repo": CHECKPOINT_REPO, "revision": CHECKPOINT_REVISION},
        "adapter": {"files": ["adapter/adapter_config.json", "adapter/adapter_model.safetensors"]},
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
            "prompts": rollout.get("prompts"),
            "completions": rollout.get("completions"),
            "tokens_per_second": rollout.get("tokens_per_second"),
        },
        "training": {
            "method": "offline_grpo",
            "framework": "Halo",
            "lora_r": 32,
            "lora_alpha": 64,
            "learning_rate": 5.0e-7,
            "lr_scheduler_type": "cosine",
            "gradient_accumulation_steps": 8,
            "epochs": 1.0,
            "save_steps": 50,
            "run": training,
            "logged_metrics": train_metrics,
        },
        "evaluation": {
            "set": f"clean_combined_val first {eval_rows} rows, greedy, strict answer contract",
            "base": base_metrics,
            "trained": trained_metrics,
            "comparison": comparison,
            "checkpoint_selection": [
                {"step": entry["step"], "strict": entry["metrics"]["symbolic_accuracy"],
                 "lenient": entry["metrics"]["lenient_accuracy"]}
                for entry in selection
            ],
        },
        "commands": commands,
        "created_at": utc_stamp(),
    }
    write_json(publish_dir / "training_manifest.json", training_manifest)
    write_json(publish_dir / "ancestry.json", {
        "base_repo": BASE_REPO,
        "base_revision": BASE_REVISION,
        "relationship": "LoRA adapter trained on the untouched base checkpoint; no SFT or continuation weight was reused",
    })
    metrics_dir = publish_dir / "metrics"
    metrics_dir.mkdir()
    write_json(metrics_dir / "base_clean_val.json", base_metrics)
    write_json(metrics_dir / "trained_clean_val.json", trained_metrics)
    write_json(metrics_dir / "comparison.json", comparison)
    write_json(
        metrics_dir / "checkpoint_selection.json",
        [
            {"step": entry["step"], "strict": entry["metrics"]["symbolic_accuracy"],
             "lenient": entry["metrics"]["lenient_accuracy"],
             "paired_delta": (entry["metrics"].get("paired") or {}).get("delta")}
            for entry in selection
        ],
    )
    readme = (
        "# thai-spatial-gemma-hero\n\n"
        "Private hero adapter for the White Circle Halo Competition post-training track (ft-gemma).\n\n"
        f"- Base: {BASE_REPO} @ {CHECKPOINT_REVISION}\n"
        f"- Data: {UNIFIED_REPO} @ {UNIFIED_REVISION} (unified-v1.1.0)\n"
        f"- Reward: correctness-gated (configs/rl/rewards_gated_auxiliary.yaml)\n"
        "- Method: Halo offline GRPO, LoRA r32/alpha64, LR 5e-7 cosine, 1 epoch, rollouts sampled in process "
        "from the untouched base\n\n"
        "## Measured results\n\n"
        f"- clean_combined_val ({eval_rows} rows): base strict {comparison.get('base_symbolic_accuracy')}, "
        f"trained strict {comparison.get('trained_symbolic_accuracy')}, "
        f"paired delta {comparison.get('paired_delta')}\n\n"
        "Metrics and the training manifest are under `metrics/` and `training_manifest.json`.\n"
    )
    (publish_dir / "README.md").write_text(readme, encoding="utf-8")
    upload = upload_directory(publish_dir, HERO_REPO, None, "model")
    verify_dir = work / "downloads" / "publish_verify"
    verify_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=HERO_REPO,
        repo_type="model",
        local_dir=str(verify_dir),
        allow_patterns=["adapter/*", "training_manifest.json"],
        token=os.environ.get("HF_TOKEN"),
    )
    verify_hashes = {
        name: sha256_file(verify_dir / "adapter" / name) for name in ("adapter_config.json", "adapter_model.safetensors")
    }
    local_hashes = {
        name: sha256_file(adapter_dir / name) for name in ("adapter_config.json", "adapter_model.safetensors")
    }
    if verify_hashes != local_hashes:
        raise RunnerError(f"the uploaded adapter differs from the local one: {verify_hashes} != {local_hashes}")
    log(f"uploaded adapter verified by sha256: {verify_hashes}")
    return {"repo": HERO_REPO, "upload": upload, "verified_sha256": verify_hashes}


def stage_round(
    work: Path,
    run_id: str,
    *,
    rollout_prompts: int,
    eval_rows: int,
    batch_prompts: int,
    min_groups: int,
    max_prompts: int,
    rollout_minutes: float,
) -> int:
    """One round from the untouched base: rollouts, gated rewards, Halo training, paired evaluation, publish."""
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
    rollout_points = pool_records[:rollout_prompts]
    report["rollout_selection"] = {
        "pool_rows": len(pool_records),
        "used": len(rollout_points),
        "rendered": len([record for record in rollout_points if is_rendered(record)]),
        "real": len([record for record in rollout_points if not is_rendered(record)]),
        "qa_ids_sha256": hashlib.sha256("\n".join(record.qa_id for record in rollout_points).encode()).hexdigest(),
        "behaviour_policy": {"repo": CHECKPOINT_REPO, "revision": CHECKPOINT_REVISION},
    }
    log(f"rollout selection: {report['rollout_selection']['used']} prompts "
        f"({report['rollout_selection']['rendered']} rendered / {report['rollout_selection']['real']} real)")

    val_manifest, test_manifest, all_val_items, test_items = fixture_predictions_paths(export)
    val_items = all_val_items[: min(eval_rows, len(all_val_items))]
    report["eval_sets"] = {"val": len(val_items), "val_total": len(all_val_items), "test": len(test_items)}
    log(f"clean_combined_val: evaluating {len(val_items)} of {len(all_val_items)} rows")

    started = time.monotonic()
    model, processor, loaded = load_policy(checkpoint["path"])
    report["load_seconds"] = round(time.monotonic() - started, 1)
    report["loaded"] = loaded
    report["generation"] = generation_contract(model, processor)

    rollout_dir = work / "rollouts"
    master_path = rollout_dir / "completions.jsonl"
    rollout_dir.mkdir(parents=True, exist_ok=True)
    master_path.write_text("", encoding="utf-8")
    rollout_started = time.monotonic()
    used = 0
    chunk_size = rollout_prompts
    chunks: list[dict[str, Any]] = []
    scoring: dict[str, Any] = {}
    group_count = 0
    while True:
        chunk_records = pool_records[used : used + chunk_size]
        if not chunk_records:
            break
        chunk_dir = rollout_dir / f"chunk-{used:04d}"
        rollout_chunk = generate_rollouts(
            model,
            processor,
            chunk_records,
            images_by_id,
            export,
            system_prompt,
            chunk_dir / "completions.jsonl",
            num_samples=GROUP_SIZE,
            max_tokens=ROLLOUT_MAX_TOKENS,
            batch_prompts=batch_prompts,
        )
        with master_path.open("a", encoding="utf-8") as master, (chunk_dir / "completions.jsonl").open(
            encoding="utf-8"
        ) as source:
            shutil.copyfileobj(source, master)
        chunks.append(rollout_chunk)
        used += len(chunk_records)
        scoring = score_and_export_rows(work, export, qa, master_path, drop_degenerate=True)
        group_count = scoring["grpo"]["groups"]
        elapsed = time.monotonic() - rollout_started
        log(
            f"rollouts: {used} prompts, {group_count} variance groups, {elapsed:.0f}s "
            f"(contract {rollout_prompts}, target {min_groups} groups, cap {max_prompts} prompts / {rollout_minutes} min)"
        )
        if (
            group_count >= min_groups
            or used >= max_prompts
            or elapsed >= rollout_minutes * 60
            or used >= len(pool_records)
        ):
            break
        chunk_size = max(50, min(150, max_prompts - used))
    total_tokens = sum(chunk["new_tokens"] for chunk in chunks)
    rollout_seconds = round(time.monotonic() - rollout_started, 1)
    report["prompts_used"] = used
    report["rollout"] = {
        "prompts": used,
        "prompts_contract": rollout_prompts,
        "extended_prompts": max(0, used - rollout_prompts),
        "chunks": [chunk["prompts"] for chunk in chunks],
        "completions": sum(chunk["completions"] for chunk in chunks),
        "groups_written": sum(chunk["groups_written"] for chunk in chunks),
        "groups_dropped_empty": sum(chunk["groups_dropped_empty"] for chunk in chunks),
        "new_tokens": total_tokens,
        "seconds": rollout_seconds,
        "tokens_per_second": round(total_tokens / rollout_seconds, 1) if rollout_seconds else 0.0,
        "batch_prompts": batch_prompts,
        "variance_groups": group_count,
    }
    log(f"rollout block done: {used} prompts, {group_count} variance groups, {rollout_seconds}s")

    base_val_dir = work / "eval" / "base_clean_val"
    report["base_eval"] = generate_predictions(
        model, processor, val_items, system_prompt, base_val_dir / "predictions.jsonl",
        max_tokens=EVAL_MAX_TOKENS, batch_size=8, label="base-clean-val",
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

    report["scoring"] = scoring
    group_count = scoring["grpo"]["groups"]
    if group_count < 2:
        raise RunnerError(f"only {group_count} non-degenerate GRPO groups; generate more prompts before training")
    steps = group_count
    log(f"training on {group_count} variance groups ({group_count * GROUP_SIZE} completion rows, {steps} optimizer steps)")

    train_config = write_train_config(
        work,
        dataset=export / "rl" / "offline_grpo" / "train.jsonl",
        output_dir=work / "train" / "grpo",
        model_path=Path(checkpoint["path"]),
        max_steps=None,
        save_steps=50,
        warmup_steps=max(1, int(0.03 * steps)),
    )
    report["train_config"] = str(train_config)
    report["training"] = run_halo_train(work, train_config, timeout=2400.0)
    report["train_metrics"] = train_log_metrics(work / "train" / "train.log")
    upload_file(work / "train" / "train.log", HFJOBS_REPO, f"gemma/round/{run_id}/train.log", "dataset")
    if report["training"]["returncode"] != 0:
        write_json(work / "reports" / "round_report.json", report)
        upload_file(work / "reports" / "round_report.json", HFJOBS_REPO, f"gemma/round/{run_id}/round_report.json", "dataset")
        raise RunnerError(
            f"Halo training failed rc={report['training']['returncode']}; tail: {report['training']['log_tail']}"
        )
    checkpoints = checkpoint_steps(work / "train" / "grpo")
    if not checkpoints:
        raise RunnerError("the round Halo run saved no adapter checkpoint")
    report["checkpoints"] = [{"step": step, "path": str(path)} for step, path in checkpoints]
    trainer_state = read_json(checkpoints[-1][1] / "trainer_state.json") if (checkpoints[-1][1] / "trainer_state.json").is_file() else {}
    report["training"]["global_step"] = trainer_state.get("global_step")
    final_step, final_adapter_dir = checkpoints[-1]
    log(
        f"training finished in {report['training']['seconds']}s, step {report['training'].get('global_step')}, "
        f"loss {report['train_metrics']['loss_first']} -> {report['train_metrics']['loss_last']}, "
        f"grad_norm {report['train_metrics']['grad_norm_last']}"
    )

    report["trained_bundle"] = upload_trained_bundle(
        work,
        run_id=run_id,
        adapter_dir=final_adapter_dir,
        training={key: report["training"][key] for key in ("command", "seconds", "returncode", "global_step")},
        train_metrics=report["train_metrics"],
        rollout=report["rollout"],
        group_count=group_count,
        eval_rows=len(val_items),
        learning_rate=5.0e-7,
    )

    selection: list[dict[str, Any]] = []
    reloaded = None
    reload_processor = None
    for step, adapter_path in checkpoints:
        if reloaded is None:
            reloaded, reload_processor, _ = load_policy(checkpoint["path"], adapter_path)
        else:
            reloaded.load_adapter(str(adapter_path), adapter_name=f"ckpt-{step}")
            reloaded.set_adapter(f"ckpt-{step}")
        prediction_dir = work / "eval" / f"ckpt-{step:04d}"
        generate_predictions(
            reloaded, reload_processor, val_items, system_prompt, prediction_dir / "predictions.jsonl",
            max_tokens=EVAL_MAX_TOKENS, batch_size=8, label=f"ckpt-{step}",
        )
        steps_metrics = score_predictions_file(
            val_manifest,
            prediction_dir / "predictions.jsonl",
            prediction_dir / "metrics",
            model_id=f"{CHECKPOINT_REPO}+adapter-step-{step}",
            model_revision=CHECKPOINT_REVISION,
            baseline=base_val_dir / "predictions.jsonl",
        )
        selection.append({"step": step, "adapter": str(adapter_path), "metrics": steps_metrics})
        log(
            f"checkpoint {step}: strict={steps_metrics['symbolic_accuracy']:.4f} "
            f"lenient={steps_metrics['lenient_accuracy']:.4f} "
            f"paired_delta={steps_metrics.get('paired', {}).get('delta')}"
        )
    free_policy(reloaded)
    report["checkpoint_selection"] = selection
    winner = max(
        selection,
        key=lambda entry: (entry["metrics"]["symbolic_accuracy"], entry["metrics"]["lenient_accuracy"]),
    )
    report["selected_step"] = winner["step"]
    base_metrics = report["base_metrics"]
    candidate_metrics = winner["metrics"]
    paired = candidate_metrics.get("paired") or {}
    comparison = {
        "rows": len(val_items),
        "selected_step": winner["step"],
        "checkpoints": [entry["step"] for entry in selection],
        "checkpoint_strict": {entry["step"]: entry["metrics"]["symbolic_accuracy"] for entry in selection},
        "base_symbolic_accuracy": base_metrics["symbolic_accuracy"],
        "trained_symbolic_accuracy": candidate_metrics["symbolic_accuracy"],
        "delta_symbolic_accuracy": candidate_metrics["symbolic_accuracy"] - base_metrics["symbolic_accuracy"],
        "base_lenient_accuracy": base_metrics["lenient_accuracy"],
        "trained_lenient_accuracy": candidate_metrics["lenient_accuracy"],
        "paired_count": paired.get("paired_count"),
        "paired_delta": paired.get("delta"),
        "candidate_only_correct": paired.get("candidate_only_correct"),
        "baseline_only_correct": paired.get("baseline_only_correct"),
        "mcnemar_chi2": paired.get("mcnemar_chi2"),
    }
    report["comparison"] = comparison
    log(f"paired comparison: {comparison}")
    beats = comparison["trained_symbolic_accuracy"] > comparison["base_symbolic_accuracy"]
    report["beats_base"] = beats
    if beats:
        publish_dir = work / "artifacts" / "selected_adapter"
        if publish_dir.exists():
            shutil.rmtree(publish_dir)
        shutil.copytree(Path(winner["adapter"]), publish_dir)
        report["publish"] = publish_adapter(
            work,
            run_id=run_id,
            adapter_dir=publish_dir,
            base_metrics=base_metrics,
            trained_metrics=candidate_metrics,
            comparison=comparison,
            rollout=report["rollout"],
            training={key: report["training"][key] for key in ("command", "seconds", "returncode", "global_step")},
            train_metrics=report["train_metrics"],
            eval_rows=len(val_items),
            selection=selection,
        )
        log(f"published private adapter to {HERO_REPO}")
    else:
        report["publish"] = {"skipped": "trained model does not beat the base on the same rows"}
        log("not publishing: the trained adapter does not beat its base on the same contract")

    report["finished_at"] = utc_stamp()
    report_path = write_json(work / "reports" / "round_report.json", report)
    upload_file(report_path, HFJOBS_REPO, f"gemma/round/{run_id}/round_report.json", "dataset")
    write_json(work / "reports" / "round_summary.json", {
        "stage": "round",
        "run_id": run_id,
        "rollout": {
            key: report["rollout"][key]
            for key in (
                "prompts", "prompts_contract", "extended_prompts", "groups_written",
                "groups_dropped_empty", "completions", "new_tokens", "seconds", "variance_groups",
            )
        },
        "scoring": {
            "reward_mean": scoring["reward_summary"]["reward"]["mean"],
            "correctness_rate": scoring["reward_summary"]["correctness_rate"],
            "compliance_rate": scoring["reward_summary"]["compliance_rate"],
            "groups": group_count,
            "dropped_degenerate": scoring["grpo"]["dropped_degenerate"],
        },
        "training": {
            "seconds": report["training"]["seconds"],
            "global_step": report["training"].get("global_step"),
            "logged": report["train_metrics"],
        },
        "comparison": comparison,
        "published": report["publish"],
    })
    return 0


def stage_select(work: Path, run_id: str, *, source_run: str, candidates: int) -> int:
    """Unused: the round stage evaluates against the base and publishes in the same container."""
    raise RunnerError("select stage is not used for gemma; the round stage publishes after its paired evaluation")


def slice_predictions(predictions_path: Path, question_ids: set[str], target: Path) -> dict[str, Any]:
    """Write the predictions of ``question_ids`` to ``target``, keeping their input order."""
    rows = [row for row in read_json_lines(predictions_path) if str(row["question_id"]) in question_ids]
    if len(rows) != len(question_ids):
        raise RunnerError(
            f"predictions {predictions_path} cover {len(rows)} of the {len(question_ids)} selection rows"
        )
    write_json_lines(target, rows)
    return {"path": str(target), "rows": len(rows), "sha256": sha256_file(target)}


def upload_recovery_evidence(work: Path, run_id: str) -> dict[str, Any]:
    """Archive every measured input and output of the recovery round in one private artifact."""
    patterns = (
        "reports/*.json",
        "train/train.log",
        "train/config.yaml",
        "train/config.json",
        "train/train_result.json",
        "rollouts/*.json",
        "rollouts/*.jsonl",
        "data/export/rl/offline_grpo/train.jsonl",
        "data/export/rl/offline_grpo/mixed_group_manifest.json",
        "eval/**/metrics.json",
        "eval/**/predictions.jsonl",
        "eval/**/*.manifest.json",
    )
    files = sorted({path for pattern in patterns for path in work.glob(pattern) if path.is_file()})
    archive_path = work / "artifacts" / "recovery_evidence.tar.gz"
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as archive:
        for path in files:
            archive.add(path, arcname=str(path.relative_to(work)))
    upload = upload_file(archive_path, HFJOBS_REPO, f"gemma/recovery/{run_id}/recovery_evidence.tar.gz", "dataset")
    return {
        "archive": {"path": str(archive_path), "bytes": archive_path.stat().st_size, "sha256": sha256_file(archive_path)},
        "files": [str(path.relative_to(work)) for path in files],
        "upload": upload,
    }


def stage_recovery(
    work: Path,
    run_id: str,
    *,
    rollout_prompts: int,
    min_groups: int,
    max_prompts: int,
    rollout_minutes: float,
    batch_prompts: int,
    eval_rows: int,
    confirm_rows: int,
    learning_rate: float,
    save_steps: int,
) -> int:
    """One conservative recovery round from the untouched base on measured mixed-correctness groups.

    Rollouts come from the base itself over a prompt order that samples the real-photo prompts first;
    a group is kept only when its eight samples mix correct and wrong answers for this policy. The run
    then makes exactly one pass over those groups at a low LR, uploads every checkpoint before any
    trained-model evaluation, evaluates every checkpoint on the same clean-val rows, and confirms the
    best one on the full clean-val selection. Nothing is published: the decision is the measured result.
    """
    ensure_repo(HFJOBS_REPO, "dataset")
    report: dict[str, Any] = {"stage": "recovery", "run_id": run_id, "started_at": utc_stamp()}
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

    pool = list(read_jsonl(export / "rl" / "pool_combined_2000.jsonl", QARecord))
    ordered = rollout_prompt_order(pool)
    report["rollout_selection"] = {
        "pool_rows": len(pool),
        "pool_real": len([record for record in pool if not is_rendered(record)]),
        "pool_rendered": len([record for record in pool if is_rendered(record)]),
        "order": "real and rendered interleaved 1:1, then the remaining prompts; each source shuffled with the rollout seed",
        "min_groups": min_groups,
        "max_prompts": max_prompts,
        "rollout_minutes": rollout_minutes,
        "qa_ids_sha256": hashlib.sha256("\n".join(record.qa_id for record in ordered).encode()).hexdigest(),
        "behaviour_policy": {"repo": CHECKPOINT_REPO, "revision": CHECKPOINT_REVISION},
    }
    log(
        f"rollout order: interleaved 1:1 over {report['rollout_selection']['pool_real']} real / "
        f"{report['rollout_selection']['pool_rendered']} rendered prompts; "
        f"target {min_groups} mixed groups within {max_prompts} prompts / {rollout_minutes} min"
    )

    val_manifest, _test_manifest, all_val_items, test_items = fixture_predictions_paths(export)
    selection_items = all_val_items[: min(eval_rows, len(all_val_items))]
    confirm_items = all_val_items[: min(confirm_rows, len(all_val_items))]
    selection_ids = {str(item["question_id"]) for item in selection_items}
    report["eval_sets"] = {
        "selection": len(selection_items),
        "confirm": len(confirm_items),
        "val_total": len(all_val_items),
        "test": len(test_items),
    }
    log(
        f"clean_combined_val: selection {len(selection_items)} rows, confirmation {len(confirm_items)} of "
        f"{len(all_val_items)} rows"
    )

    started = time.monotonic()
    model, processor, loaded = load_policy(checkpoint["path"])
    report["load_seconds"] = round(time.monotonic() - started, 1)
    report["loaded"] = loaded
    report["generation"] = generation_contract(model, processor)
    report["template_sample"] = chat_text(processor, system_prompt, ordered[0].question_th)

    verify_record = ordered[0]
    verify_image = images_by_id.get(verify_record.image_id)
    if verify_image is None:
        raise RunnerError(f"parity-check prompt {verify_record.qa_id} names an image with no record")
    report["token_parity"] = verify_training_row_token_parity(
        model, processor, system_prompt, verify_record, verify_image, export
    )
    if not report["token_parity"]["pass"]:
        raise RunnerError(
            f"the training row's tokens do not match the rollout boundary: {report['token_parity']['checks']}"
        )

    rollout_dir = work / "rollouts"
    master_path = rollout_dir / "completions.jsonl"
    rollout_dir.mkdir(parents=True, exist_ok=True)
    master_path.write_text("", encoding="utf-8")
    rollout_started = time.monotonic()
    used = 0
    chunk_size = rollout_prompts
    chunks: list[dict[str, Any]] = []
    scoring: dict[str, Any] = {}
    group_count = 0
    while True:
        chunk_records = ordered[used : used + chunk_size]
        if not chunk_records:
            break
        chunk_dir = rollout_dir / f"chunk-{used:04d}"
        rollout_chunk = generate_rollouts(
            model,
            processor,
            chunk_records,
            images_by_id,
            export,
            system_prompt,
            chunk_dir / "completions.jsonl",
            num_samples=GROUP_SIZE,
            max_tokens=ROLLOUT_MAX_TOKENS,
            batch_prompts=batch_prompts,
        )
        with master_path.open("a", encoding="utf-8") as master, (chunk_dir / "completions.jsonl").open(
            encoding="utf-8"
        ) as source:
            shutil.copyfileobj(source, master)
        chunks.append(rollout_chunk)
        used += len(chunk_records)
        scoring = score_and_export_rows(work, export, qa, master_path, drop_degenerate=True)
        group_count = scoring["grpo"]["groups"]
        elapsed = time.monotonic() - rollout_started
        log(
            f"rollouts: {used} prompts, {group_count} reward-variance groups, {elapsed:.0f}s "
            f"(target {min_groups} groups, cap {max_prompts} prompts / {rollout_minutes} min)"
        )
        if (
            group_count >= min_groups
            or used >= max_prompts
            or elapsed >= rollout_minutes * 60
            or used >= len(ordered)
        ):
            break
        chunk_size = max(50, min(150, max_prompts - used))
    total_tokens = sum(chunk["new_tokens"] for chunk in chunks)
    rollout_seconds = round(time.monotonic() - rollout_started, 1)
    report["rollout"] = {
        "prompts": used,
        "completions": sum(chunk["completions"] for chunk in chunks),
        "chunks": [chunk["prompts"] for chunk in chunks],
        "rendered_prompts": len([record for record in ordered[:used] if is_rendered(record)]),
        "real_prompts": len([record for record in ordered[:used] if not is_rendered(record)]),
        "new_tokens": total_tokens,
        "seconds": rollout_seconds,
        "tokens_per_second": round(total_tokens / rollout_seconds, 1) if rollout_seconds else 0.0,
        "batch_prompts": batch_prompts,
        "reward_variance_groups": group_count,
    }
    report["scoring"] = scoring
    log(f"rollout block done: {used} prompts, {group_count} reward-variance groups, {rollout_seconds}s")

    stats = group_correctness_stats(rollout_dir / "rewards.jsonl", qa)
    report["group_stats"] = stats
    write_json(work / "reports" / "group_stats.json", stats)
    log(
        f"correctness groups: mixed={stats['counts']['mixed']} ({stats['rates']['mixed']:.3f}), "
        f"all-correct={stats['counts']['all_correct']}, all-wrong={stats['counts']['all_wrong']}, "
        f"balanced mixed={stats['balanced_mixed_groups']}, histogram={stats['correct_count_histogram']}"
    )
    report["mixed_filter"] = filter_export_to_mixed_groups(export, stats["mixed_qa_ids"])
    groups = int(report["mixed_filter"]["kept"])
    if groups < 2:
        raise RunnerError(f"only {groups} mixed-correctness groups; raise the rollout cap before training")

    free_policy(model)

    # The audit's exposure arithmetic: one optimizer step consumes `per_device_train_batch_size x
    # gradient_accumulation_steps` = GROUP_SIZE completion rows, i.e. one group's worth on average, so a
    # one-pass run on `groups` rows makes `groups` steps. The recovery leaves `test_size` unset (the
    # loader then makes its placeholder test split), so no group is carved off to a split never scored.
    recovery_test_size = None
    expected_steps = max(1, int(groups * (1.0 - (recovery_test_size or 0.0))))
    log(
        f"training on {groups} mixed-correctness groups ({groups * GROUP_SIZE} completion rows, "
        f"{expected_steps} expected optimizer steps, test_size unset)"
    )
    train_config = write_train_config(
        work,
        dataset=export / "rl" / "offline_grpo" / "train.jsonl",
        output_dir=work / "train" / "grpo",
        model_path=Path(checkpoint["path"]),
        max_steps=None,
        save_steps=save_steps,
        warmup_steps=max(1, int(0.03 * expected_steps)),
        learning_rate=learning_rate,
        test_size=recovery_test_size,
    )
    report["train_config"] = str(train_config)
    report["expected_optimizer_steps"] = expected_steps
    report["training"] = run_halo_train(work, train_config, timeout=max(900.0, 8.0 * expected_steps + 600.0))
    report["train_metrics"] = train_log_metrics(work / "train" / "train.log")
    upload_file(work / "train" / "train.log", HFJOBS_REPO, f"gemma/recovery/{run_id}/train.log", "dataset")
    if report["training"]["returncode"] != 0:
        write_json(work / "reports" / "recovery_report.json", report)
        upload_file(
            work / "reports" / "recovery_report.json",
            HFJOBS_REPO,
            f"gemma/recovery/{run_id}/recovery_report.json",
            "dataset",
        )
        raise RunnerError(
            f"Halo training failed rc={report['training']['returncode']}; tail: {report['training']['log_tail']}"
        )
    checkpoints = checkpoint_steps(work / "train" / "grpo")
    if not checkpoints:
        raise RunnerError("the recovery Halo run saved no adapter checkpoint")
    report["checkpoints"] = [{"step": step, "path": str(path)} for step, path in checkpoints]
    trainer_state = (
        read_json(checkpoints[-1][1] / "trainer_state.json")
        if (checkpoints[-1][1] / "trainer_state.json").is_file()
        else {}
    )
    report["training"]["global_step"] = trainer_state.get("global_step")
    log(
        f"training finished in {report['training']['seconds']}s at step {report['training'].get('global_step')}, "
        f"loss {report['train_metrics']['loss_first']} -> {report['train_metrics']['loss_last']}, "
        f"checkpoints {[step for step, _ in checkpoints]}"
    )
    report["trained_bundle"] = upload_trained_bundle(
        work,
        run_id=run_id,
        adapter_dir=checkpoints[-1][1],
        all_checkpoints=tuple(checkpoints),
        stage_name="recovery",
        save_steps=save_steps,
        training={key: report["training"][key] for key in ("command", "seconds", "returncode", "global_step")},
        train_metrics=report["train_metrics"],
        rollout=report["rollout"],
        group_count=groups,
        eval_rows=len(selection_items),
        learning_rate=learning_rate,
    )

    base_model, base_processor, _ = load_policy(checkpoint["path"])
    base_confirm_dir = work / "eval" / "base_confirm"
    report["base_confirm_eval"] = generate_predictions(
        base_model,
        base_processor,
        confirm_items,
        system_prompt,
        base_confirm_dir / "predictions.jsonl",
        max_tokens=EVAL_MAX_TOKENS,
        batch_size=8,
        label="base-confirm",
    )
    base_confirm_predictions = base_confirm_dir / "predictions.jsonl"
    base_selection_predictions = base_confirm_dir / "selection_predictions.jsonl"
    report["base_selection_slice"] = slice_predictions(
        base_confirm_predictions, selection_ids, base_selection_predictions
    )
    report["base_metrics"] = score_predictions_file(
        val_manifest,
        base_selection_predictions,
        work / "eval" / "base_selection_metrics",
        model_id=CHECKPOINT_REPO,
        model_revision=CHECKPOINT_REVISION,
    )
    if len(confirm_items) > len(selection_items):
        report["base_confirm_metrics"] = score_predictions_file(
            val_manifest,
            base_confirm_predictions,
            work / "eval" / "base_confirm_metrics",
            model_id=CHECKPOINT_REPO,
            model_revision=CHECKPOINT_REVISION,
        )
    log(
        f"base clean_combined_val: strict={report['base_metrics']['symbolic_accuracy']:.4f} "
        f"lenient={report['base_metrics']['lenient_accuracy']:.4f} on {report['base_metrics']['count']} rows"
    )
    free_policy(base_model)

    reloaded = None
    reload_processor = None
    adapter_names: dict[int, str] = {}
    selection: list[dict[str, Any]] = []
    for step, adapter_path in checkpoints:
        if reloaded is None:
            reloaded, reload_processor, _ = load_policy(checkpoint["path"], adapter_path)
            adapter_names[step] = "default"
        else:
            adapter_name = f"ckpt-{step}"
            reloaded.load_adapter(str(adapter_path), adapter_name=adapter_name)
            reloaded.set_adapter(adapter_name)
            adapter_names[step] = adapter_name
        prediction_dir = work / "eval" / f"ckpt-{step:04d}"
        generate_predictions(
            reloaded,
            reload_processor,
            selection_items,
            system_prompt,
            prediction_dir / "predictions.jsonl",
            max_tokens=EVAL_MAX_TOKENS,
            batch_size=8,
            label=f"ckpt-{step}",
        )
        step_metrics = score_predictions_file(
            val_manifest,
            prediction_dir / "predictions.jsonl",
            prediction_dir / "metrics",
            model_id=f"{CHECKPOINT_REPO}+adapter-step-{step}",
            model_revision=CHECKPOINT_REVISION,
            baseline=base_selection_predictions,
        )
        selection.append(
            {
                "step": step,
                "adapter": str(adapter_path),
                "metrics": step_metrics,
                "predictions": str(prediction_dir / "predictions.jsonl"),
            }
        )
        log(
            f"checkpoint {step}: strict={step_metrics['symbolic_accuracy']:.4f} "
            f"lenient={step_metrics['lenient_accuracy']:.4f} "
            f"paired_delta={(step_metrics.get('paired') or {}).get('delta')}"
        )
    report["checkpoint_selection"] = selection
    winner = max(
        selection,
        key=lambda entry: (entry["metrics"]["symbolic_accuracy"], entry["metrics"]["lenient_accuracy"]),
    )
    report["selected_step"] = winner["step"]
    log(f"selection winner: step {winner['step']}")

    report["confirmation"] = None
    if len(confirm_items) > len(selection_items):
        reloaded.set_adapter(adapter_names[winner["step"]])
        confirm_dir = work / "eval" / "winner_confirm"
        report["winner_confirm_eval"] = generate_predictions(
            reloaded,
            reload_processor,
            confirm_items,
            system_prompt,
            confirm_dir / "predictions.jsonl",
            max_tokens=EVAL_MAX_TOKENS,
            batch_size=8,
            label="winner-confirm",
        )
        report["confirmation"] = {
            "rows": len(confirm_items),
            "selected_step": winner["step"],
            "metrics": score_predictions_file(
                val_manifest,
                confirm_dir / "predictions.jsonl",
                confirm_dir / "metrics",
                model_id=f"{CHECKPOINT_REPO}+adapter-step-{winner['step']}",
                model_revision=CHECKPOINT_REVISION,
                baseline=base_confirm_predictions,
            ),
            "base_metrics": report.get("base_confirm_metrics"),
        }
    free_policy(reloaded)

    if report["confirmation"] is not None:
        decision_metrics = report["confirmation"]["metrics"]
        decision_base = report["confirmation"]["base_metrics"]
        decision_rows = report["confirmation"]["rows"]
    else:
        decision_metrics = winner["metrics"]
        decision_base = report["base_metrics"]
        decision_rows = decision_metrics["count"]
    paired = decision_metrics.get("paired") or {}
    comparison = {
        "rows": decision_rows,
        "selected_step": winner["step"],
        "selection_rows": len(selection_items),
        "checkpoints": [entry["step"] for entry in selection],
        "checkpoint_strict": {entry["step"]: entry["metrics"]["symbolic_accuracy"] for entry in selection},
        "checkpoint_paired_delta": {
            entry["step"]: (entry["metrics"].get("paired") or {}).get("delta") for entry in selection
        },
        "base_symbolic_accuracy": decision_base["symbolic_accuracy"],
        "trained_symbolic_accuracy": decision_metrics["symbolic_accuracy"],
        "delta_symbolic_accuracy": decision_metrics["symbolic_accuracy"] - decision_base["symbolic_accuracy"],
        "base_lenient_accuracy": decision_base["lenient_accuracy"],
        "trained_lenient_accuracy": decision_metrics["lenient_accuracy"],
        "delta_lenient_accuracy": decision_metrics["lenient_accuracy"] - decision_base["lenient_accuracy"],
        "base_compliance_rate": decision_base["compliance_rate"],
        "trained_compliance_rate": decision_metrics["compliance_rate"],
        "paired_count": paired.get("paired_count"),
        "paired_delta": paired.get("delta"),
        "candidate_only_correct": paired.get("candidate_only_correct"),
        "baseline_only_correct": paired.get("baseline_only_correct"),
        "mcnemar_chi2": paired.get("mcnemar_chi2"),
        "by_source": decision_metrics.get("by_source"),
        "by_skill": decision_metrics.get("by_skill"),
        "paired_by_source": paired.get("by_source"),
        "paired_by_skill": paired.get("by_skill"),
        "base_by_source": decision_base.get("by_source"),
        "base_by_skill": decision_base.get("by_skill"),
    }
    report["comparison"] = comparison
    report["beats_base"] = comparison["delta_symbolic_accuracy"] > 0
    report["decision"] = "positive" if report["beats_base"] else "null"
    log(f"paired comparison ({decision_rows} rows): {comparison['base_symbolic_accuracy']:.4f} -> "
        f"{comparison['trained_symbolic_accuracy']:.4f} (delta {comparison['delta_symbolic_accuracy']:+.4f}, "
        f"McNemar {comparison['mcnemar_chi2']})")

    report["finished_at"] = utc_stamp()
    write_json(work / "reports" / "group_stats.json", stats)
    write_json(work / "reports" / "checkpoint_selection.json", selection)
    write_json(work / "reports" / "comparison.json", comparison)
    summary = {
        "stage": "recovery",
        "run_id": run_id,
        "base_checkpoint": {"repo": CHECKPOINT_REPO, "revision": CHECKPOINT_REVISION},
        "rollout": report["rollout"],
        "group_stats": {
            "groups": stats["groups"],
            "counts": stats["counts"],
            "rates": stats["rates"],
            "correct_count_histogram": stats["correct_count_histogram"],
            "balanced_mixed_groups": stats["balanced_mixed_groups"],
            "sources": stats["sources"],
        },
        "training": {
            "groups": groups,
            "expected_optimizer_steps": report["expected_optimizer_steps"],
            "learning_rate": learning_rate,
            "save_steps": save_steps,
            "seconds": report["training"]["seconds"],
            "global_step": report["training"].get("global_step"),
            "loss_first": report["train_metrics"]["loss_first"],
            "loss_last": report["train_metrics"]["loss_last"],
            "grad_norm_first": report["train_metrics"]["grad_norm_first"],
            "grad_norm_last": report["train_metrics"]["grad_norm_last"],
            "checkpoints": [entry["step"] for entry in selection],
        },
        "token_parity": report["token_parity"],
        "base_selection": {
            "strict": report["base_metrics"]["symbolic_accuracy"],
            "lenient": report["base_metrics"]["lenient_accuracy"],
            "count": report["base_metrics"]["count"],
        },
        "checkpoint_selection": [
            {
                "step": entry["step"],
                "strict": entry["metrics"]["symbolic_accuracy"],
                "lenient": entry["metrics"]["lenient_accuracy"],
                "paired_delta": (entry["metrics"].get("paired") or {}).get("delta"),
                "candidate_only_correct": (entry["metrics"].get("paired") or {}).get("candidate_only_correct"),
                "baseline_only_correct": (entry["metrics"].get("paired") or {}).get("baseline_only_correct"),
            }
            for entry in selection
        ],
        "comparison": comparison,
        "decision": report["decision"],
        "published": False,
    }
    write_json(work / "reports" / "recovery_summary.json", summary)
    report["evidence"] = upload_recovery_evidence(work, run_id)
    write_json(work / "reports" / "recovery_report.json", report)
    upload_file(
        work / "reports" / "recovery_report.json",
        HFJOBS_REPO,
        f"gemma/recovery/{run_id}/recovery_report.json",
        "dataset",
    )
    upload_file(
        work / "reports" / "recovery_summary.json",
        HFJOBS_REPO,
        f"gemma/recovery/{run_id}/recovery_summary.json",
        "dataset",
    )
    return 0


# --- CLI ------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """The job's single argument parser; one stage runs per container."""
    parser = argparse.ArgumentParser(prog="hero_runner", description=__doc__)
    parser.add_argument("stage", choices=["smoke", "round", "recovery", "select"])
    parser.add_argument("--work-dir", type=Path, required=True, help="ephemeral scratch root inside the container")
    parser.add_argument("--run-id", default=None, help="run id stamped on uploaded artifacts (default: now)")
    parser.add_argument("--rollout-prompts", type=int, default=650, help="round: pool prompts to sample rollouts for")
    parser.add_argument(
        "--eval-rows",
        type=int,
        default=200,
        help="round: clean_combined_val rows the base and the trained adapter are compared on",
    )
    parser.add_argument(
        "--rollout-batch-prompts",
        type=int,
        default=1,
        help="round: prompts generated in one forward with num_return_sequences where the image tensors allow it",
    )
    parser.add_argument("--min-groups", type=int, default=150, help="round: extend prompts until this many variance groups")
    parser.add_argument("--max-prompts", type=int, default=900, help="round: prompt extension cap for the rollout block")
    parser.add_argument("--rollout-minutes", type=float, default=55.0, help="round: wall-clock cap for the rollout block")
    parser.add_argument("--source-run", default=None, help="select: the round run id whose artifacts to download")
    parser.add_argument("--candidates", type=int, default=2, help="select: how many uploaded candidates to compare")
    parser.add_argument(
        "--confirm-rows",
        type=int,
        default=800,
        help="recovery: clean_combined_val rows the selected checkpoint is confirmed on",
    )
    parser.add_argument("--learning-rate", type=float, default=3.0e-7, help="recovery: LoRA learning rate")
    parser.add_argument("--save-steps", type=int, default=50, help="recovery: checkpoint cadence in optimizer steps")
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
            return stage_round(
                work,
                run_id,
                rollout_prompts=args.rollout_prompts,
                eval_rows=args.eval_rows,
                batch_prompts=args.rollout_batch_prompts,
                min_groups=args.min_groups,
                max_prompts=args.max_prompts,
                rollout_minutes=args.rollout_minutes,
            )
        if args.stage == "recovery":
            return stage_recovery(
                work,
                run_id,
                rollout_prompts=args.rollout_prompts,
                min_groups=args.min_groups,
                max_prompts=args.max_prompts,
                rollout_minutes=args.rollout_minutes,
                batch_prompts=args.rollout_batch_prompts,
                eval_rows=args.eval_rows,
                confirm_rows=args.confirm_rows,
                learning_rate=args.learning_rate,
                save_steps=args.save_steps,
            )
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
