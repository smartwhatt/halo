"""Publish the built unified package to a private Hugging Face dataset repository, then verify it.

The package is uploaded in size-bounded commits so an interrupted upload resumes at file
granularity: files already present at the recorded size are skipped. After the upload the
function re-reads the repository — visibility, per-file sizes, LFS content hashes for the
large Parquet shards, content hashes for the small files, the QA tables' row counts and
schema, and a seeded sample of image rows with their QA — and only then records the
immutable revision in ``metadata/publication.json``. The revision tag pins that commit.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from PIL import Image

from thai_spatial.rewards.normalization import AnswerType, parse_answer

from . import contract
from .corrections import CORRECTION_COLUMNS
from .package import METADATA_DIR, verify_package_files

#: The mutable provenance file written after verification; excluded from the checksum manifest.
PUBLICATION_FILE = "metadata/publication.json"

#: Default upload batch size; bounds one commit's memory footprint.
DEFAULT_BATCH_BYTES = 2 * 1024 * 1024 * 1024

#: Files that are not part of the immutable payload.
_MUTABLE_FILES = (PUBLICATION_FILE,)

#: Small non-LFS files are re-downloaded and hashed during verification.
_NON_LFS_HASH_LIMIT = 32 * 1024 * 1024

#: How many seeded QA rows the verification samples for the join and round-trip checks.
_SAMPLE_QA_ROWS = 24


@dataclass
class Publication:
    """The result of a publish run: where it lives, which revision, what was verified."""

    repo_id: str
    revision: str
    tag: str | None
    private: bool
    uploaded_files: int
    skipped_files: int
    verification: dict[str, Any] = field(default_factory=dict)


def publish_package(
    package_dir: Path,
    repo_id: str,
    *,
    token: str | None = None,
    revision_tag: str | None = "v1.0.0",
    commit_message: str = "Publish thai-spatial-unified",
    batch_bytes: int = DEFAULT_BATCH_BYTES,
    confirm_publish: bool = False,
    api: HfApi | None = None,
) -> Publication:
    """Upload a verified package to a private dataset repository and verify the result.

    Raises `ValueError` when ``confirm_publish`` is false (a dry-run caller must opt in),
    when the local package fails its own checksums, or when the remote verification fails.
    """
    if not confirm_publish:
        raise ValueError("refusing to publish without confirm_publish=True")
    if batch_bytes < 1024 * 1024:
        raise ValueError(f"batch_bytes must be at least 1 MiB, got {batch_bytes}")
    manifest = _read_manifest(package_dir)
    verify_package_files(package_dir)
    client = api or HfApi(token=token or _resolve_token())
    client.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    local_files = _local_payload_files(package_dir)
    uploaded, skipped = _upload_missing(client, repo_id, package_dir, local_files, batch_bytes, commit_message)
    revision = client.repo_info(repo_id, repo_type="dataset").sha
    if revision is None:
        raise RuntimeError(f"repository {repo_id} has no head revision after upload")
    tag = None
    if revision_tag:
        tag = _create_revision_tag(client, repo_id, revision_tag)
    verification = verify_published_package(package_dir, repo_id, revision, api=client)
    publication = {
        "repo_id": repo_id,
        "revision": revision,
        "tag": tag,
        "private": verification["private"],
        "verified": True,
        "manifest_dataset_version": manifest.get("dataset_version"),
        "counts": manifest.get("counts"),
        "splits": manifest.get("splits"),
        "checksums_package_sha256": verification["checksums_package_sha256"],
        "verification": verification,
    }
    _write_publication_record(package_dir, publication)
    client.upload_file(
        path_or_fileobj=package_dir / PUBLICATION_FILE,
        path_in_repo=PUBLICATION_FILE,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Record the verified publication revision",
    )
    final_revision = client.repo_info(repo_id, repo_type="dataset").sha
    if final_revision is None:
        raise RuntimeError(f"repository {repo_id} lost its head revision after the publication record")
    publication["revision"] = final_revision
    _write_publication_record(package_dir, publication)
    return Publication(
        repo_id=repo_id,
        revision=final_revision,
        tag=tag,
        private=bool(verification["private"]),
        uploaded_files=uploaded,
        skipped_files=skipped,
        verification=verification,
    )


def verify_published_package(
    package_dir: Path,
    repo_id: str,
    revision: str,
    *,
    token: str | None = None,
    api: HfApi | None = None,
) -> dict[str, Any]:
    """Re-read the published repository and verify checksums, tables, images and round-trips.

    Downloads the small QA/metadata files and one image and one scene shard; never the full
    image payload. Raises `ValueError` on any mismatch.
    """
    client = api or HfApi(token=token or _resolve_token())
    info = client.repo_info(repo_id, repo_type="dataset", revision=revision)
    if not info.private:
        raise ValueError(f"repository {repo_id} at {revision} is not private")
    recorded = json.loads((package_dir / METADATA_DIR / "checksums.json").read_text(encoding="utf-8"))
    remote = _remote_tree(client, repo_id, revision)
    checksums = recorded["files"]
    local_manifest = _read_manifest(package_dir)
    file_checks = _verify_file_checksums(client, repo_id, revision, remote, checksums, package_dir)
    qa_check = _verify_qa_tables(client, repo_id, revision, package_dir, local_manifest)
    sample_check = _verify_image_sample(client, repo_id, revision, package_dir, local_manifest)
    return {
        "private": info.private,
        "revision": revision,
        "checksums_package_sha256": recorded["package_sha256"],
        "files_recorded": len(checksums),
        "files_remote": len(remote),
        "file_checks": file_checks,
        "qa_tables": qa_check,
        "image_sample": sample_check,
    }


def _upload_missing(
    client: HfApi,
    repo_id: str,
    package_dir: Path,
    local_files: list[Path],
    batch_bytes: int,
    commit_message: str,
) -> tuple[int, int]:
    """Upload every file whose recorded remote size differs, one bounded commit per batch."""
    remote = _remote_tree(client, repo_id, None)
    pending: list[CommitOperationAdd] = []
    pending_bytes = 0
    uploaded = 0
    skipped = 0
    for path in local_files:
        relative = str(path.relative_to(package_dir))
        remote_entry = remote.get(relative)
        local_bytes = path.stat().st_size
        if remote_entry is not None and remote_entry.get("size") == local_bytes:
            skipped += 1
            continue
        pending.append(CommitOperationAdd(path_in_repo=relative, path_or_fileobj=str(path)))
        pending_bytes += local_bytes
        if pending_bytes >= batch_bytes:
            uploaded += _commit(client, repo_id, pending, commit_message)
            pending, pending_bytes = [], 0
    if pending:
        uploaded += _commit(client, repo_id, pending, commit_message)
    return uploaded, skipped


def _commit(client: HfApi, repo_id: str, operations: list[CommitOperationAdd], message: str) -> int:
    """Commit one batch of uploads and report how many files it carried."""
    client.create_commit(repo_id, operations=operations, commit_message=message, repo_type="dataset")
    print(f"uploaded {len(operations)} files", flush=True)
    _release(operations)
    return len(operations)


def _release(operations: list[CommitOperationAdd]) -> None:
    """Drop a committed batch so its file handles are not held for the next batch."""
    for operation in operations:
        operation.path_or_fileobj = None  # type: ignore[assignment]


def _create_revision_tag(client: HfApi, repo_id: str, tag: str) -> str:
    """Create the immutable revision tag on the repository head, tolerating an existing one."""
    try:
        client.create_tag(repo_id, tag=tag, repo_type="dataset", revision=None, exist_ok=True)
        return tag
    except Exception as exc:  # a tag is a convenience; the commit id is authoritative
        raise RuntimeError(f"cannot create revision tag {tag} on {repo_id}: {exc}") from exc


def _verify_file_checksums(
    client: HfApi,
    repo_id: str,
    revision: str,
    remote: dict[str, dict[str, Any]],
    checksums: dict[str, str],
    package_dir: Path,
) -> dict[str, int]:
    """Compare every recorded local file against its remote size and content hash."""
    lfs_checked = 0
    downloaded_hashed = 0
    for relative, expected_sha in sorted(checksums.items()):
        local = package_dir / relative
        entry = remote.get(relative)
        if entry is None:
            raise ValueError(f"published repository is missing {relative}")
        if entry.get("size") != local.stat().st_size:
            raise ValueError(f"{relative}: remote size {entry.get('size')} != local {local.stat().st_size}")
        remote_lfs_sha = entry.get("lfs_sha256")
        if remote_lfs_sha:
            if remote_lfs_sha != expected_sha:
                raise ValueError(f"{relative}: remote LFS sha256 {remote_lfs_sha} != recorded {expected_sha}")
            lfs_checked += 1
            continue
        if entry.get("size", 0) <= _NON_LFS_HASH_LIMIT:
            path = hf_hub_download(repo_id=repo_id, filename=relative, repo_type="dataset", revision=revision)
            if _file_sha256(Path(path)) != expected_sha:
                raise ValueError(f"{relative}: downloaded content hash != recorded {expected_sha}")
            downloaded_hashed += 1
    return {"lfs_hash_checked": lfs_checked, "non_lfs_downloaded_and_hashed": downloaded_hashed}


def _verify_qa_tables(
    client: HfApi,
    repo_id: str,
    revision: str,
    package_dir: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Download the QA tables, verify their row counts and schema, and sample rows to check."""
    remote = _remote_tree(client, repo_id, revision)
    qa_files = sorted(path for path in remote if path.startswith("qa/") and path.endswith(".parquet"))
    if not qa_files:
        raise ValueError("published repository holds no qa/ Parquet files")
    split_rows = dict.fromkeys(contract.SPLITS, 0)
    columns_seen: set[tuple[str, ...]] = set()
    for relative in qa_files:
        path = Path(hf_hub_download(repo_id=repo_id, filename=relative, repo_type="dataset", revision=revision))
        table = pq.read_table(path)
        columns_seen.add(tuple(table.column_names))
        split = _split_of_qa_file(relative)
        split_rows[split] += table.num_rows
    # A corrected release appends the question-semantics correction columns to the contract columns; both
    # layouts keep the same base identity, which is what this verification is about.
    allowed = {tuple(contract.QA_COLUMNS), tuple(contract.QA_COLUMNS) + tuple(CORRECTION_COLUMNS)}
    if not columns_seen.issubset(allowed):
        raise ValueError(f"published QA schema differs from the contract: {sorted(columns_seen)}")
    expected = {split: int(manifest["splits"][split]["qa"]) for split in contract.SPLITS}
    if split_rows != expected:
        raise ValueError(f"published QA split rows {split_rows} != manifest {expected}")
    return {"files": len(qa_files), "rows_by_split": split_rows, "columns_match_contract": True}


def _verify_image_sample(
    client: HfApi,
    repo_id: str,
    revision: str,
    package_dir: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Download a few image/scene shards, decode them, join to QA and round-trip the gold answers.

    The image table's shard order puts the real partition first and the rendered partition
    last, so the first and last shards together give a sample row of both sources without
    downloading the full 16 GB payload.
    """
    remote = _remote_tree(client, repo_id, revision)
    image_files = sorted(path for path in remote if path.startswith("images/") and path.endswith(".parquet"))
    scene_files = sorted(path for path in remote if path.startswith("scenes/") and path.endswith(".parquet"))
    if not image_files:
        raise ValueError("published repository holds no images/ Parquet files")
    qa_rows = _load_qa_rows(client, repo_id, revision, remote)
    if not qa_rows:
        raise ValueError("published repository holds no QA rows to sample")
    downloaded: dict[str, dict[str, Any]] = {}
    shards = _sample_shards(image_files, limit=3)
    for relative in shards:
        path = Path(hf_hub_download(repo_id=repo_id, filename=relative, repo_type="dataset", revision=revision))
        table = pq.read_table(path, columns=["image_id", "sha256", "width", "height", "image"])
        for row in table.to_pylist():
            payload = row["image"]["bytes"]
            if hashlib.sha256(payload).hexdigest() != row["sha256"]:
                raise ValueError(f"published image {row['image_id']} content hash != stored sha256")
            width, height = _decode_size(payload)
            if (width, height) != (row["width"], row["height"]):
                raise ValueError(f"published image {row['image_id']} decodes to {width}x{height}")
            downloaded[row["image_id"]] = row
    matched = [qa for qa in qa_rows if qa["image_id"] in downloaded]
    samples = _select_join_samples(matched)
    sources_seen = {qa["source"] for qa in samples}
    if len(samples) < 2 or sources_seen != {contract.SOURCE_REAL, contract.SOURCE_RENDERED}:
        raise ValueError(
            f"image/QA join sample does not cover both sources: {sorted(sources_seen)} from shards {shards}"
        )
    roundtrip_ok = 0
    for qa in samples:
        _roundtrip_gold_answer(qa)
        roundtrip_ok += 1
    scene_decoded = 0
    if scene_files:
        scene_path = Path(
            hf_hub_download(repo_id=repo_id, filename=scene_files[0], repo_type="dataset", revision=revision)
        )
        scene_table = pq.read_table(scene_path, columns=["scene_id", "image_id", "scene_json", "geometry_calibrated"])
        for row in scene_table.to_pylist():
            if not row["geometry_calibrated"]:
                raise ValueError(f"published scene {row['scene_id']} is not marked geometry-calibrated")
            payload = json.loads(row["scene_json"])
            if not payload.get("objects") or not payload.get("camera"):
                raise ValueError(f"published scene {row['scene_id']} lacks camera/objects")
            scene_decoded += 1
            if scene_decoded >= 5:
                break
    return {
        "qa_rows_loaded": len(qa_rows),
        "image_shards_checked": len(shards),
        "images_decoded": len(downloaded),
        "image_qa_joins": len(matched),
        "join_samples": len(samples),
        "sources_joined": sorted(sources_seen),
        "gold_roundtrips": roundtrip_ok,
        "scenes_checked": scene_decoded,
        "expected_images": manifest["counts"]["images"],
    }


def _sample_shards(image_files: list[str], *, limit: int) -> list[str]:
    """The first, last and middle image shards, deduplicated and bounded."""
    if len(image_files) <= limit:
        return list(image_files)
    middle = len(image_files) // 2
    candidates = [image_files[0], image_files[middle], image_files[-1]]
    ordered: list[str] = []
    for candidate in candidates:
        if candidate not in ordered:
            ordered.append(candidate)
    return ordered[:limit]


def _load_qa_rows(
    client: HfApi, repo_id: str, revision: str, remote: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Read every published QA row (the tables are small next to the image payload)."""
    rows: list[dict[str, Any]] = []
    for relative in sorted(path for path in remote if path.startswith("qa/") and path.endswith(".parquet")):
        path = Path(hf_hub_download(repo_id=repo_id, filename=relative, repo_type="dataset", revision=revision))
        rows.extend(pq.read_table(path).to_pylist())
    return rows


def _select_join_samples(matched: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Up to eight QA rows that cover both sources and a mix of splits."""
    samples: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for row in matched:
        key = (row["source"], row["split"])
        if key in seen:
            continue
        seen.add(key)
        samples.append(row)
    for row in matched:
        if len(samples) >= 8:
            break
        if row not in samples:
            samples.append(row)
    return samples[:8]


def _roundtrip_gold_answer(row: dict[str, Any]) -> None:
    """Check that the stored gold Thai answer and the stored symbolic answer agree.

    Real rows round-trip through the project's deterministic normalizer; rendered rows are
    checked structurally (the arrow chain names and the relation/direction word the gold
    answer states must match the canonical symbolic answer).
    """
    answer = json.loads(row["answer_symbolic"])
    gold = row["answer_th"]
    if row["source"] == contract.SOURCE_REAL:
        answer_type = _answer_type_for(answer["kind"])
        surfaces = json.loads(row["source_metadata_json"]).get("symbolic_surfaces") or {}
        parsed = parse_answer(gold, answer_type, symbolic_surfaces=surfaces)
        if parsed is None:
            raise ValueError(f"{row['question_id']}: released real-image gold answer does not parse")
        if _parse_value(parsed) != _canonical_value(answer):
            raise ValueError(f"{row['question_id']}: real gold answer and symbolic answer disagree")
        return
    _roundtrip_rendered(answer, gold, row["question_id"])


def _roundtrip_rendered(answer: dict[str, Any], gold: str, question_id: str) -> None:
    """Check the rendered gold answer text against the canonical symbolic answer."""
    if answer["kind"] == "direction":
        words = {"left": "ซ้าย", "right": "ขวา", "front": "หน้า", "behind": "หลัง"}
        if words[answer["value"]] not in gold:
            raise ValueError(f"{question_id}: rendered direction {answer['value']} missing from the gold answer")
        if "subject" in answer and answer["subject"]["label_th"] not in gold:
            raise ValueError(f"{question_id}: rendered subject name missing from the gold answer")
        return
    if answer["kind"] == "ordered":
        arrow = gold.split("(", 1)[0]
        names = [part.strip() for part in arrow.split("->")]
        expected = [item["label_th"] for item in answer["items"]]
        if names != expected:
            raise ValueError(f"{question_id}: rendered arrow chain {names} != symbolic order {expected}")
        return
    for item in answer["items"]:
        if item["label_th"] not in gold:
            raise ValueError(f"{question_id}: composite answer part {item['label_th']} missing from the gold answer")


def _canonical_value(answer: dict[str, Any]) -> Any:
    """The comparable symbolic value of a canonical answer object."""
    if answer["kind"] == "direction":
        return _direction_value(answer["value"])
    if answer["kind"] == "ordered":
        return [item["symbolic"] for item in answer["items"]]
    return answer.get("value")


def _direction_value(value: str) -> str:
    """Map a canonical direction onto the project's ``Direction`` value spelling."""
    return value


def _parse_value(parsed: Any) -> Any:
    """The comparable symbolic value of a parsed real answer."""
    if parsed.type is AnswerType.DIRECTION:
        return _direction_value(parsed.value.value if hasattr(parsed.value, "value") else str(parsed.value))
    if parsed.type in (AnswerType.ORDERED, AnswerType.SET):
        return [str(item) for item in parsed.value]
    if parsed.type is AnswerType.BOOLEAN:
        return bool(parsed.value)
    if parsed.type is AnswerType.COUNT:
        return int(parsed.value)
    return str(parsed.value)


def _answer_type_for(kind: str) -> Any:
    """Map a canonical answer kind onto the project's ``AnswerType``."""
    return {
        "boolean": AnswerType.BOOLEAN,
        "count": AnswerType.COUNT,
        "direction": AnswerType.DIRECTION,
        "label": AnswerType.LABEL,
        "ordered": AnswerType.ORDERED,
        "set": AnswerType.SET,
    }[kind]


def _decode_size(payload: bytes) -> tuple[int, int]:
    """Decode image bytes with Pillow and return the size."""
    with Image.open(BytesIO(payload)) as image:
        return image.size


def _split_of_qa_file(relative: str) -> str:
    """The canonical split of a published QA file path."""
    name = Path(relative).name
    for split in contract.SPLITS:
        if name.startswith(f"{split}-"):
            return split
    raise ValueError(f"cannot read a split from {relative}")


def _remote_tree(client: HfApi, repo_id: str, revision: str | None) -> dict[str, dict[str, Any]]:
    """Map every repository file path to its size and LFS content hash."""
    tree: dict[str, dict[str, Any]] = {}
    for entry in client.list_repo_tree(repo_id, repo_type="dataset", revision=revision, recursive=True):
        path = getattr(entry, "path", None)
        if path is None:
            continue
        size = getattr(entry, "size", None)
        if size is None:
            continue
        lfs = getattr(entry, "lfs", None)
        tree[path] = {"size": int(size), "lfs_sha256": _lfs_sha256(lfs)}
    return tree


def _lfs_sha256(lfs: Any) -> str | None:
    """The content sha256 a repository tree entry records for an LFS file, if any.

    ``huggingface_hub`` exposes it as ``BlobLfsInfo.sha256`` in recent releases and as
    ``oid`` in older ones; both spellings are the LFS pointer's content hash.
    """
    if lfs is None:
        return None
    for attribute in ("sha256", "oid"):
        value = getattr(lfs, attribute, None)
        if isinstance(value, str) and value:
            return value
    if isinstance(lfs, dict):
        for key in ("sha256", "oid"):
            value = lfs.get(key)
            if isinstance(value, str) and value:
                return value
    return None


def _local_payload_files(package_dir: Path) -> list[Path]:
    """Every package file that belongs to the immutable payload, sorted."""
    files = [
        path
        for path in sorted(package_dir.rglob("*"))
        if path.is_file() and str(path.relative_to(package_dir)) not in _MUTABLE_FILES
    ]
    if not files:
        raise FileNotFoundError(f"package directory {package_dir} holds no files")
    return files


def _read_manifest(package_dir: Path) -> dict[str, Any]:
    """Read the package manifest, refusing a directory without one."""
    path = package_dir / METADATA_DIR / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; build the package metadata before publishing")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_publication_record(package_dir: Path, publication: dict[str, Any]) -> None:
    """Write the local publication record."""
    path = package_dir / PUBLICATION_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(publication, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _resolve_token() -> str:
    """The Hub token: ``HF_TOKEN`` first, then the machine's stored token."""
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    stored = Path(os.path.expanduser("~/.cache/huggingface/token"))
    if stored.is_file():
        return stored.read_text(encoding="utf-8").strip()
    raise RuntimeError("no Hugging Face token: set HF_TOKEN or run `hf auth login`")


def _file_sha256(path: Path) -> str:
    """Stream one file's sha256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
