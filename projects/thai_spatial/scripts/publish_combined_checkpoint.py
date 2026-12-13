"""Publish the combined real+rendered post-training checkpoint to a private Hugging Face model repository.

The combined arm trains a single offline-GRPO adapter against the base Qwen3.5-4B policy (no preceding
SFT), so the ancestry is:

    Qwen/Qwen3.5-4B @ base_revision
      + combined RL LoRA adapter (delta on the base weights)
      = merged BF16 serving checkpoint (this repository)

The script stages the merged checkpoint, writes the model card, ancestry and training/evaluation records,
uploads the repository in size-bounded commits, verifies the uploaded revision, and records the immutable
revision in a publication file.

    python -m scripts.publish_combined_checkpoint --job ${HALO_DATA_ROOT}/runs/<experiment>/publish-<stamp>/job.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from huggingface_hub import CommitOperationAdd, HfApi, get_token

#: Files a servable merged checkpoint must carry.
REQUIRED_MERGED_FILES: tuple[str, ...] = (
    "config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)

#: Files copied from the adapter checkpoint as continuation-training material.
ADAPTER_REPO_FILES: tuple[str, ...] = ("adapter_model.safetensors", "adapter_config.json")

#: Bytes per upload commit; the two weight shards are ~4.3-5.0 GB each.
DEFAULT_BATCH_BYTES = 6 * 1024**3

#: Default destination for the private combined model.
DEFAULT_REPO_ID = "SmartWhatt/thai-spatial-4b-rl-combined"

MODEL_CARD_TEMPLATE = """---
library_name: transformers
base_model: {base_repo}
base_model_relation: adapter
datasets:
- {dataset_repo}
language:
- th
license: apache-2.0
private: true
---

# Thai spatial reasoning — combined real + rendered RL checkpoint

This is the combined real+rendered arm of a Thai visual spatial-reasoning post-training run: a
Halo-native offline-GRPO adapter trained from the untouched {base_repo} policy on a 75 % rendered /
25 % real-image prompt mixture, merged once into the base weights for serving.

It answers Thai questions about object positions, directions, sizes, ordering and between-relations in
an image, reasons in Thai inside the Qwen3.5 thinking block, and puts the final answer in one
`<answer>…</answer>` block. The deterministic scoring contract is the symbolic answer, not free text.

## Results (greedy, seed 0, max 1,024 new tokens, combined system prompt)

| Evaluation set | n | strict | lenient | format compliance | Thai reasoning |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean combined test (sealed) | 800 | **0.591** | 0.621 | 0.988 | 1.000 |
| clean combined validation | 800 | 0.630 | 0.661 | 0.994 | 1.000 |
| legacy combined test | 800 | 0.406 | 0.565 | 0.990 | 1.000 |
| teammate's real-image test sample | 500 | 0.300 | 0.558 | 0.974 | 0.996 |

Paired against the base model on the same clean test set: 0.571 against 0.423 strict, +0.149, with
146 candidate-only vs 27 baseline-only discordant pairs. The image-free control on clean validation
scores 0.000 strict against 0.620 with images, so the accuracy depends on the image.

"Legacy" sets are the original datasets before the question-semantics correction: they intentionally
contain yes/no-phrased direction questions whose gold answer is still a direction word, so a literal
answer scores zero there. The clean sets exclude every such original row.

## Training

- Base: {base_repo} @ `{base_revision}`.
- Data: private unified dataset {dataset_repo} @ {dataset_revision} (tag v1.1.0), combined preparation
  export with a 75/25 rendered/real prompt mixture (2,000 prompts, 8 rollouts each, seed 42, temperature
  1.0, top-p 1.0, max 768 tokens); 1,228 non-saturated groups after calibration.
- Method: Halo 1.3.1 native offline image GRPO, LoRA r32/alpha 64 on the text tower, lr 1e-6, one epoch
  (1,166 steps), BF16, KL 0, chunked log-probs, quantile-normalised advantages.
- Reward: correctness 1.0 plus a correctness-gated 0.05 answer-format, 0.05 Thai-reasoning and
  0.05 Thai-final-answer auxiliary term; an incorrect answer scores exactly 0.
- GPU: one H100, 67 min, peak 10.9 GiB.
- Selected checkpoint: step 1100 (clean validation strict 0.630 vs 0.623 for the final step).
- Dataset test split was scored once after checkpoint selection.

## Files

- `model-*.safetensors`: merged BF16 weights, vision tower and projector kept from the base.
- `adapter/`: the GRPO LoRA delta on the base weights (`adapter_model.safetensors`, `adapter_config.json`).
- `ancestry.json`: base revision, adapter checksum and merge relationship.
- `training_manifest.json`, `evaluation_metrics.json`: the sealed training and evaluation records.
- Tokenizer, processor, chat template, config and the base license.

## Limitations

- The references are automated verifier accepts and generated-scene geometry, not a human-verified
  benchmark; accuracy numbers are agreement with those references.
- Ordered answers (0.19) and between/label questions (~0.10) remain the weakest slices.
- This repository is private and is not a competition submission; it exists so the combined checkpoint
  survives independently of the Modal volume.
"""


def content_hash(payload: Any) -> str:
    """The SHA-256 of a canonical JSON payload."""
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def repository_is_private(repo_id: str) -> bool:
    """The Hub API's privacy verdict for one model repository, independent of the client version."""
    token = get_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    request = Request(f"https://huggingface.co/api/models/{repo_id}", headers=headers)
    with urlopen(request, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return bool(payload.get("private"))


def sha256_file(path: Path) -> str:
    """The SHA-256 and size of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_repository(job: Mapping[str, Any]) -> dict[str, Any]:
    """Copy the merged checkpoint and adapter into a staging directory and write the metadata files."""
    merged = Path(str(job["merged_dir"]))
    adapter = Path(str(job["adapter_dir"]))
    staging = Path(str(job["staging_dir"]))
    if staging.exists() and any(staging.iterdir()):
        raise RuntimeError(f"staging directory {staging} is not empty")
    staging.mkdir(parents=True, exist_ok=True)
    missing = [name for name in REQUIRED_MERGED_FILES if not (merged / name).is_file()]
    if missing:
        raise RuntimeError(f"merged checkpoint {merged} is missing {missing}")
    weight_files = sorted(merged.glob("*.safetensors"))
    if not weight_files:
        raise RuntimeError(f"merged checkpoint {merged} holds no safetensors weights")
    files: list[dict[str, Any]] = []
    for path in sorted(merged.iterdir()):
        if path.is_file() and path.name not in {
            "README.md",
            "ancestry.json",
            "training_manifest.json",
            "evaluation_metrics.json",
        }:
            shutil.copy2(path, staging / path.name)
    adapter_dir = staging / "adapter"
    adapter_dir.mkdir()
    for name in ADAPTER_REPO_FILES:
        if not (adapter / name).is_file():
            raise RuntimeError(f"adapter checkpoint {adapter} is missing {name}")
        shutil.copy2(adapter / name, adapter_dir / name)
    ancestry = {
        "base_repo": job["base_repo"],
        "base_revision": job["base_revision"],
        "adapter": {
            "path": str(adapter),
            "adapter_model_sha256": sha256_file(adapter / "adapter_model.safetensors"),
            "adapter_model_bytes": (adapter / "adapter_model.safetensors").stat().st_size,
            "training_mode": "LoRA r32/alpha 64 on the text tower, delta on the base weights",
        },
        "relationship": "merged BF16 weights = base weights + this adapter, applied exactly once",
        "merge_command": (
            "python scripts/after_training/merge_peft_adapters.py "
            "--adapter_dir <adapter> --output_dir <merged> --streaming"
        ),
    }
    (staging / "ancestry.json").write_text(json.dumps(ancestry, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (staging / "README.md").write_text(
        MODEL_CARD_TEMPLATE.format(
            base_repo=job["base_repo"],
            base_revision=job["base_revision"],
            dataset_repo=job["dataset_repo"],
            dataset_revision=job["dataset_revision"],
        ),
        encoding="utf-8",
    )
    shutil.copy2(Path(str(job["training_manifest"])), staging / "training_manifest.json")
    if job.get("evaluation_metrics"):
        shutil.copy2(Path(str(job["evaluation_metrics"])), staging / "evaluation_metrics.json")
    for path in sorted(staging.rglob("*")):
        if path.is_file():
            files.append({"path": path.relative_to(staging).as_posix(), "bytes": path.stat().st_size})
    return {"staging": str(staging), "files": files, "weights": [path.name for path in weight_files]}


def upload_repository(
    staging: Path,
    files: Sequence[Mapping[str, Any]],
    *,
    repo_id: str,
    batch_bytes: int,
) -> str:
    """Create the private model repository and upload the staged files in size-bounded commits."""
    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    revision: str | None = None
    batch: list[CommitOperationAdd] = []
    batch_size = 0
    ordered = sorted(files, key=lambda entry: (0 if entry["path"].endswith(".safetensors") else 1, entry["path"]))
    commits = 0
    for entry in ordered:
        path = staging / entry["path"]
        operation = CommitOperationAdd(path_in_repo=entry["path"], path_or_fileobj=str(path))
        if batch and batch_size + entry["bytes"] > batch_bytes:
            commit = api.create_commit(
                repo_id=repo_id,
                repo_type="model",
                operations=batch,
                commit_message=f"Upload combined checkpoint files ({commits + 1})",
            )
            revision = commit.oid
            commits += 1
            batch = []
            batch_size = 0
        batch.append(operation)
        batch_size += entry["bytes"]
    if batch:
        commit = api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=batch,
            commit_message=f"Upload combined checkpoint files ({commits + 1})",
        )
        revision = commit.oid
    if revision is None:
        raise RuntimeError("no files were uploaded")
    return revision


def verify_repository(
    staging: Path, files: Sequence[Mapping[str, Any]], *, repo_id: str, revision: str
) -> dict[str, Any]:
    """Verify the uploaded revision: private visibility, sizes and the small metadata files."""
    api = HfApi()
    if not repository_is_private(repo_id):
        raise RuntimeError(f"repository {repo_id} is not private")
    remote_sizes = {
        entry.path: entry.size
        for entry in api.list_repo_tree(repo_id, revision=revision, recursive=True)
        if getattr(entry, "size", None) is not None
    }
    size_mismatches = [entry["path"] for entry in files if remote_sizes.get(entry["path"]) != entry["bytes"]]
    if size_mismatches:
        raise RuntimeError(f"remote file sizes differ from the staged files: {size_mismatches}")
    checked = {}
    for name in ("README.md", "ancestry.json", "config.json", "adapter/adapter_config.json", "training_manifest.json"):
        path = staging / name
        if not path.is_file():
            continue
        remote_path = api.hf_hub_download(repo_id=repo_id, filename=name, revision=revision)
        if sha256_file(path) != sha256_file(Path(remote_path)):
            raise RuntimeError(f"downloaded {name} does not match the staged file")
        checked[name] = sha256_file(path)
    return {"private": True, "files": len(files), "size_matched": len(files), "downloaded_and_hashed": sorted(checked)}


def build_parser() -> argparse.ArgumentParser:
    """The publication command's argument parser."""
    parser = argparse.ArgumentParser(prog="publish_combined_checkpoint", description=__doc__)
    parser.add_argument("--job", type=Path, required=True, help="the publish stage's job.json")
    return parser


def finalize_existing_repository(job: Mapping[str, Any]) -> dict[str, Any]:
    """Verify an already uploaded repository and return its file list, revision and verification record."""
    staging = Path(str(job["staging_dir"]))
    files = [
        {"path": path.relative_to(staging).as_posix(), "bytes": path.stat().st_size}
        for path in sorted(staging.rglob("*"))
        if path.is_file()
    ]
    repo_id = str(job.get("repo_id") or DEFAULT_REPO_ID)
    if not repository_is_private(repo_id):
        raise RuntimeError(f"repository {repo_id} is not private")
    revision = str(HfApi().model_info(repo_id=repo_id).sha)
    verification = verify_repository(staging, files, repo_id=repo_id, revision=revision)
    return {"staging": str(staging), "files": files, "weights": [], "verification": verification, "revision": revision}


def main(argv: Sequence[str] | None = None) -> int:
    """Publish and verify one combined checkpoint repository; exit 2 on a refused or failed run."""
    parser = build_parser()
    parser.add_argument("--finalize", action="store_true", help="verify and record an already uploaded repository")
    args = parser.parse_args(argv)
    job = json.loads(args.job.read_text(encoding="utf-8"))
    if not isinstance(job, dict) or job.get("kind") != "publish":
        print(f"{args.job} is not a publish job", file=sys.stderr)
        return 2
    if args.finalize:
        staged = finalize_existing_repository(job)
        staging = Path(staged["staging"])
        repo_id = str(job.get("repo_id") or DEFAULT_REPO_ID)
        revision = (
            str(json.loads((Path(str(job["record_path"]))).read_text(encoding="utf-8"))["revision"])
            if Path(str(job["record_path"])).is_file()
            else ""
        )
        api = HfApi()
        revision = str(api.model_info(repo_id=repo_id).sha)
        verification = staged["verification"]
    else:
        staged = stage_repository(job)
        staging = Path(staged["staging"])
        repo_id = str(job.get("repo_id") or DEFAULT_REPO_ID)
        revision = upload_repository(
            staging,
            staged["files"],
            repo_id=repo_id,
            batch_bytes=int(job.get("batch_bytes") or DEFAULT_BATCH_BYTES),
        )
        verification = verify_repository(staging, staged["files"], repo_id=repo_id, revision=revision)
    record = {
        "schema_version": "publication/1.0",
        "repo_id": repo_id,
        "revision": revision,
        "tag": None,
        "private": True,
        "verified": True,
        "files": staged["files"],
        "weights": staged["weights"],
        "verification": verification,
        "published_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_repo": job["base_repo"],
        "base_revision": job["base_revision"],
        "dataset_repo": job["dataset_repo"],
        "dataset_revision": job["dataset_revision"],
    }
    record_path = Path(str(job["record_path"]))
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"repo_id": repo_id, "revision": revision, "record": str(record_path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
