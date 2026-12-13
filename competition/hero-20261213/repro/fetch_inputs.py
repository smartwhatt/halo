"""Download the pinned model and the pinned dataset slice for the reproduction smoke.

Both repositories are private; the job supplies `HF_TOKEN`. The 40 clean-validation rows the
smoke evaluates are real-photo rows, and the real-photo images live in the first eleven image
shards of the pinned release, so only those shards are fetched.

    python fetch_inputs.py --work-dir /tmp/repro-smoke
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import snapshot_download

#: The published model the combined arm's evaluation describes (private).
MODEL_REPO = "SmartWhatt/thai-spatial-4b-rl-combined"
MODEL_REVISION = "cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511"

#: The untouched base policy the adapter was trained from (public); fetched only when asked.
BASE_MODEL_REPO = "Qwen/Qwen3.5-4B"
BASE_MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

#: The immutable payload revision of dataset tag v1.1.0 (private).
DATASET_REPO = "SmartWhatt/thai-spatial-unified"
DATASET_REVISION = "6c696f3c3265b225f703a565cf9c71a3e2cdf5d5"

#: QA tables that carry the validation and sealed-test splits the clean selection reads.
QA_PATTERNS = ("qa/val-00000.parquet", "qa/test-00000.parquet")

#: Image shards that hold the clean-validation images: every real-photo shard plus the two rendered
#: shards the frozen selection's rendered rows fall in (mapped from the pinned revision's image ids).
IMAGE_PATTERNS = tuple(f"images/images-{index:05d}.parquet" for index in (*range(11), 37, 38))


def _dir_size_bytes(directory: Path) -> int:
    """Total size of the regular files below one directory."""
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def main(argv: list[str] | None = None) -> int:
    """Fetch the model weights and the dataset slice in parallel; print what landed."""
    parser = argparse.ArgumentParser(prog="fetch_inputs", description=__doc__.splitlines()[0])
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--with-base", action="store_true", help="also fetch the public base policy")
    args = parser.parse_args(argv)

    model_dir = args.work_dir / "model"
    base_dir = args.work_dir / "base"
    dataset_dir = args.work_dir / "dataset"
    model_dir.mkdir(parents=True, exist_ok=True)
    base_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    def fetch_model() -> None:
        snapshot_download(repo_id=MODEL_REPO, revision=MODEL_REVISION, local_dir=str(model_dir))

    def fetch_base() -> None:
        snapshot_download(repo_id=BASE_MODEL_REPO, revision=BASE_MODEL_REVISION, local_dir=str(base_dir))

    def fetch_dataset() -> None:
        snapshot_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            revision=DATASET_REVISION,
            local_dir=str(dataset_dir),
            allow_patterns=list(QA_PATTERNS) + list(IMAGE_PATTERNS),
        )

    jobs = [fetch_model, fetch_dataset]
    if args.with_base:
        jobs.append(fetch_base)
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(job) for job in jobs]
        for future in futures:
            future.result()

    report = {
        "model": {"repo_id": MODEL_REPO, "revision": MODEL_REVISION, "dir": str(model_dir), "bytes": _dir_size_bytes(model_dir)},
        "base_model": (
            {"repo_id": BASE_MODEL_REPO, "revision": BASE_MODEL_REVISION, "dir": str(base_dir), "bytes": _dir_size_bytes(base_dir)}
            if args.with_base
            else None
        ),
        "dataset": {
            "repo_id": DATASET_REPO,
            "revision": DATASET_REVISION,
            "dir": str(dataset_dir),
            "bytes": _dir_size_bytes(dataset_dir),
            "patterns": list(QA_PATTERNS) + list(IMAGE_PATTERNS),
        },
        "with_base": args.with_base,
    }
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
