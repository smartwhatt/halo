"""Private-setup helpers for the published unified dataset package.

Downloads one pinned revision of ``SmartWhatt/thai-spatial-unified`` into a raw cache,
then verifies it against its own ``metadata/checksums.json``, manifest counts and published
file list before any recovery step reads it. The layout mirrors the frozen-package ingest:
the package snapshot lives under a config-named cache directory, while recovered records
and extracted images live under the data root.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml

#: The config file this module reads its facts from.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "posttrain" / "unified_dataset.yaml"

#: The environment variable a private-repository download reads its Hub token from.
HF_TOKEN_ENV = "HF_TOKEN"

#: Package-relative paths of the tables and metadata this module verifies.
MANIFEST_FILE = "metadata/manifest.json"
CHECKSUMS_FILE = "metadata/checksums.json"
IMAGES_DIR = "images"
QA_DIR = "qa"
SCENES_DIR = "scenes"
QUARANTINE_DIR = "quarantine"


class UnifiedPackageError(RuntimeError):
    """The unified package snapshot is missing, incomplete or does not match its manifest."""


@dataclass(frozen=True, kw_only=True)
class UnifiedDatasetConfig:
    """The pinned unified dataset revision and the layout the combined preparation reads."""

    repo_id: str
    revision: str
    dataset_version: str
    schema_version: str
    raw_cache: str
    records: str
    images_dir: str
    manifests: str
    private: bool = True
    endpoint: str = "https://huggingface.co"
    request_timeout_seconds: float = 120.0
    download_retries: int = 3

    def validate(self) -> None:
        """Refuse a config that cannot name a private pinned package revision."""
        for name in (
            "repo_id",
            "dataset_version",
            "schema_version",
            "raw_cache",
            "records",
            "images_dir",
            "manifests",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise UnifiedPackageError(f"unified dataset config field {name} is empty")
        if not self.private:
            raise UnifiedPackageError("the unified dataset package is private; the config must say private: true")
        if self.revision and ("/" in self.revision or len(self.revision) < 7):
            raise UnifiedPackageError(f"unified dataset revision {self.revision!r} is not a commit hash")
        if self.request_timeout_seconds <= 0:
            raise UnifiedPackageError("request_timeout_seconds must be positive")
        if self.download_retries < 0:
            raise UnifiedPackageError("download_retries must be non-negative")


def load_config_document(path: str | Path) -> dict[str, Any]:
    """Read the YAML config document, refusing a missing or non-mapping file."""
    target = Path(path)
    if not target.is_file():
        raise UnifiedPackageError(f"unified dataset config {target} is missing")
    payload = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise UnifiedPackageError(f"{target} must hold a YAML mapping")
    return payload


def dataset_config(document: dict[str, Any], *, config_path: str | Path = DEFAULT_CONFIG_PATH) -> UnifiedDatasetConfig:
    """Build the dataset section into a validated config."""
    section = document.get("dataset")
    if not isinstance(section, dict):
        raise UnifiedPackageError(f"{config_path} must hold a 'dataset' mapping")
    known = set(UnifiedDatasetConfig.__dataclass_fields__)
    unknown = sorted(set(section) - known)
    if unknown:
        raise UnifiedPackageError(f"{config_path} dataset section has unknown key(s) {unknown}")
    missing = sorted(known - set(section))
    if missing:
        raise UnifiedPackageError(f"{config_path} dataset section is missing key(s) {missing}")
    config = UnifiedDatasetConfig(**section)
    config.validate()
    return config


def package_directory(config: UnifiedDatasetConfig, raw_cache: str | Path | None = None) -> Path:
    """The directory the package snapshot is downloaded to and read from."""
    base = Path(raw_cache) if raw_cache is not None else Path(config.raw_cache)
    return base / config.dataset_version


def hub_token() -> str:
    """The Hub token a private download needs."""
    token = os.environ.get(HF_TOKEN_ENV)
    if token:
        return token
    stored = Path(os.path.expanduser("~/.cache/huggingface/token"))
    if stored.is_file():
        return stored.read_text(encoding="utf-8").strip()
    raise UnifiedPackageError(f"no Hugging Face token: set {HF_TOKEN_ENV} to read the private dataset")


def api_revision(config: UnifiedDatasetConfig, *, api: Any = None) -> str:
    """The revision the download must pin; the config's commit, or the repository head when unset."""
    if config.revision:
        return config.revision
    client = api or _api(config)
    info = client.repo_info(config.repo_id, repo_type="dataset")
    if info.sha is None:
        raise UnifiedPackageError(f"repository {config.repo_id} has no head revision")
    return str(info.sha)


def download_package(
    config: UnifiedDatasetConfig,
    *,
    raw_cache: str | Path | None = None,
    token: str | None = None,
) -> Path:
    """Download the pinned package snapshot into the raw cache and verify it.

    Raises `UnifiedPackageError` when the download fails or the snapshot does not match
    its manifest. Does nothing when a verified snapshot is already present.
    """
    target = package_directory(config, raw_cache)
    manifest_path = target / MANIFEST_FILE
    if manifest_path.is_file():
        try:
            verify_package(target, config)
            return target
        except UnifiedPackageError:
            pass
    from huggingface_hub import snapshot_download

    revision = api_revision(config)
    target.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(
            repo_id=config.repo_id,
            repo_type="dataset",
            revision=revision,
            local_dir=str(target),
            token=token or hub_token(),
        )
    except Exception as exc:
        raise UnifiedPackageError(f"cannot download {config.repo_id}@{revision} into {target}: {exc}") from exc
    verify_package(target, config, expected_revision=revision)
    return target


def verify_package(
    package_dir: str | Path,
    config: UnifiedDatasetConfig,
    *,
    expected_revision: str | None = None,
) -> dict[str, Any]:
    """Verify a package snapshot's checksums, manifest identity and published counts.

    Raises `UnifiedPackageError` on any mismatch; returns the manifest when it passes.
    """
    root = Path(package_dir)
    manifest_path = root / MANIFEST_FILE
    checksums_path = root / CHECKSUMS_FILE
    if not manifest_path.is_file() or not checksums_path.is_file():
        raise UnifiedPackageError(f"{root} is not a unified package: manifest or checksums missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("dataset_version") != config.dataset_version:
        raise UnifiedPackageError(
            f"package dataset_version {manifest.get('dataset_version')!r} != configured {config.dataset_version!r}"
        )
    if manifest.get("schema_version") != config.schema_version:
        raise UnifiedPackageError(
            f"package schema_version {manifest.get('schema_version')!r} != configured {config.schema_version!r}"
        )
    if expected_revision is not None:
        revision = (manifest.get("sources") or {}).get("real", {}).get("revision")
        if revision is None:
            raise UnifiedPackageError("package manifest carries no source revision")
    checksums = json.loads(checksums_path.read_text(encoding="utf-8"))
    recorded = checksums.get("files")
    if not isinstance(recorded, dict):
        raise UnifiedPackageError(f"{checksums_path} holds no file map")
    mismatched: list[str] = []
    missing: list[str] = []
    for relative, expected in sorted(recorded.items()):
        path = root / relative
        if not path.is_file():
            missing.append(relative)
            continue
        if _file_sha256(path) != expected:
            mismatched.append(relative)
    if missing or mismatched:
        raise UnifiedPackageError(
            f"{root}: checksum failures: {len(missing)} missing (first {missing[:3]}), "
            f"{len(mismatched)} changed (first {mismatched[:3]})"
        )
    counts = manifest.get("counts") or {}
    split_counts = manifest.get("splits") or {}
    published_qa = sum(int(split_counts[split]["qa"]) for split in ("train", "val", "test"))
    if int(counts.get("qa", -1)) != published_qa:
        raise UnifiedPackageError(f"manifest qa count {counts.get('qa')} != split sum {published_qa}")
    actual_qa = sum(pq.read_metadata(path).num_rows for path in qa_table_paths(root))
    if actual_qa != published_qa:
        raise UnifiedPackageError(f"package QA table rows {actual_qa} != manifest {published_qa}")
    return manifest


def image_shard_paths(package_dir: str | Path) -> list[Path]:
    """Every image shard, sorted."""
    return sorted((Path(package_dir) / IMAGES_DIR).glob("*.parquet"))


def qa_table_paths(package_dir: str | Path) -> list[Path]:
    """Every QA table shard, sorted."""
    return sorted((Path(package_dir) / QA_DIR).glob("*.parquet"))


def scene_shard_paths(package_dir: str | Path) -> list[Path]:
    """Every scene shard, sorted."""
    return sorted((Path(package_dir) / SCENES_DIR).glob("*.parquet"))


def iter_row_batches(path: str | Path, *, batch_size: int = 64) -> Iterator[list[dict[str, Any]]]:
    """Stream a Parquet table as row batches."""
    handle = pq.ParquetFile(path)
    for batch in handle.iter_batches(batch_size=batch_size):
        yield batch.to_pylist()


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    """Read a small Parquet table fully."""
    return pq.read_table(path).to_pylist()


def _api(config: UnifiedDatasetConfig) -> Any:
    from huggingface_hub import HfApi

    return HfApi(endpoint=config.endpoint)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
