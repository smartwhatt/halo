"""Publish an exported dataset repository to the HuggingFace Hub. DRY RUN BY DEFAULT.

The command validates the export first (a `DatasetManifest` plus the generated dataset card, every
declared file present at its recorded hash), prints exactly what would be uploaded, and only uploads
when ``--confirm-publish`` is given AND ``HF_TOKEN`` is set in the environment. The token is read from
the environment and never printed, logged or stored in this repository; ``huggingface_hub`` is imported
lazily so the dry run and the validation need no Hub dependency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from thai_spatial.data.export.hf_dataset import DATASET_CARD_FILE, DATASET_MANIFEST_FILE
from thai_spatial.schemas import DatasetManifest, SchemaError, load_record

#: A Hub uploader: (dataset dir, repo id, token, private, commit message) -> the repo URL.
Uploader = Callable[[Path, str, str, bool, str], str]


class PublishError(RuntimeError):
    """The export cannot be published as it stands, or the Hub upload is unavailable."""


def load_dataset_manifest(dataset_dir: str | Path) -> DatasetManifest:
    """Read and validate the export's frozen `DatasetManifest`."""
    root = Path(dataset_dir).expanduser().resolve()
    if not root.is_dir():
        raise PublishError(f"dataset directory {root} does not exist")
    manifest_path = root / DATASET_MANIFEST_FILE
    if not manifest_path.is_file():
        raise PublishError(f"{manifest_path} is missing; run `python -m scripts.export_halo` first")
    try:
        return load_record(DatasetManifest, json.loads(manifest_path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, SchemaError) as exc:
        raise PublishError(f"{manifest_path} is not a valid dataset manifest: {exc}") from exc


def validate_dataset_repo(dataset_dir: str | Path) -> tuple[Path, DatasetManifest, list[str]]:
    """Validate the dataset repo and return its root, manifest and the sorted relative file list."""
    root = Path(dataset_dir).expanduser().resolve()
    manifest = load_dataset_manifest(root)
    card = root / DATASET_CARD_FILE
    if not card.is_file() or not card.read_text(encoding="utf-8").strip():
        raise PublishError(f"{card} is missing or empty; every exported dataset needs its generated card")
    for file in manifest.files:
        target = root / file.path
        if not target.is_file():
            raise PublishError(f"manifest file {file.path} is missing from {root}")
        if _sha256_file(target) != file.sha256:
            raise PublishError(
                f"manifest file {file.path} does not match its recorded sha256; re-export instead of publishing "
                "changed data under the same manifest"
            )
    files = sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())
    return root, manifest, files


def describe_upload(root: Path, files: Sequence[str]) -> list[str]:
    """One line per file that would be uploaded, with its size."""
    return [f"{name}  ({_human_bytes((root / name).stat().st_size)})" for name in files]


def publish(
    dataset_dir: str | Path,
    *,
    repo_id: str,
    token: str,
    private: bool = True,
    message: str,
    uploader: Uploader | None = None,
) -> dict[str, Any]:
    """Validate the export, then upload it through ``uploader`` (``huggingface_hub`` when unset)."""
    if not repo_id.strip() or "/" not in repo_id:
        raise PublishError(f"repo_id must be an 'org/name' Hub dataset id, got {repo_id!r}")
    if not token.strip():
        raise PublishError("HF_TOKEN is empty; a Hub upload needs a write token")
    root, manifest, files = validate_dataset_repo(dataset_dir)
    upload = uploader or _upload_with_huggingface_hub
    url = upload(root, repo_id, token, private, message)
    return {
        "repo_id": repo_id,
        "url": url,
        "dataset_version": manifest.dataset_version,
        "rows": sum(file.rows for file in manifest.files),
        "files": files,
    }


def build_parser() -> argparse.ArgumentParser:
    """The publish command's argument parser."""
    parser = argparse.ArgumentParser(
        prog="publish_hf",
        description="Publish an exported dataset repo to the HuggingFace Hub (dry run by default).",
    )
    parser.add_argument("--dataset-dir", required=True, type=Path, help="the repo written by scripts.export_halo")
    parser.add_argument("--repo-id", required=True, help="Hub dataset id, e.g. org/thai-spatial")
    parser.add_argument(
        "--confirm-publish",
        action="store_true",
        help="actually upload; needs HF_TOKEN in the environment (without it the command only prints the plan)",
    )
    parser.add_argument("--public", action="store_true", help="publish publicly (default: private)")
    parser.add_argument("--message", default=None, help="Hub commit message")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the publish command; returns 0 on success, 2 on a refused export or missing credentials."""
    args = build_parser().parse_args(argv)
    try:
        root, manifest, files = validate_dataset_repo(args.dataset_dir)
    except PublishError as exc:
        print(f"publish_hf: {exc}", file=sys.stderr)
        return 2
    plan = describe_upload(root, files)
    print(f"publish plan: {manifest.dataset_version} -> {args.repo_id} ({'public' if args.public else 'private'})")
    print(f"files ({len(plan)}):")
    for line in plan:
        print(f"  {line}")
    if not args.confirm_publish:
        print("dry run: nothing uploaded. Pass --confirm-publish and set HF_TOKEN to publish.")
        return 0
    token = os.environ.get("HF_TOKEN") or ""
    if not token:
        print("publish_hf: --confirm-publish needs HF_TOKEN in the environment; nothing was uploaded", file=sys.stderr)
        return 2
    try:
        result = publish(
            root,
            repo_id=args.repo_id,
            token=token,
            private=not args.public,
            message=args.message or f"Upload Thai spatial-reasoning dataset {manifest.dataset_version}",
        )
    except PublishError as exc:
        print(f"publish_hf: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _upload_with_huggingface_hub(root: Path, repo_id: str, token: str, private: bool, message: str) -> str:
    """Upload the folder through ``huggingface_hub``; an absent install names the package to install."""
    try:
        import huggingface_hub  # noqa: PLC0415, RUF100
    except ImportError as exc:
        raise PublishError(
            "uploading needs huggingface_hub, which is not installed. Install it with "
            "`pip install huggingface_hub` (or `pip install 'thai-spatial[data]'`), set HF_TOKEN and pass "
            "--confirm-publish."
        ) from exc
    api = huggingface_hub.HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(root),
        commit_message=message,
        token=token,
    )
    return f"https://huggingface.co/datasets/{repo_id}"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _human_bytes(count: int) -> str:
    value = float(count)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024.0 or unit == "GiB":
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} GiB"


if __name__ == "__main__":
    raise SystemExit(main())
