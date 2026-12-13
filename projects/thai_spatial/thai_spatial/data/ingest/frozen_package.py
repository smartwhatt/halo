"""The private frozen real-image Hub package: identity config, verified download and Parquet access.

The package is a `datasets` repository whose Parquet tables carry the freeze's flat records and image
bytes, sealed by a per-file SHA-256 manifest. This module is its only home: it loads the committed
identity config, verifies the Hub revision, downloads and hash-checks the files into the data root's
raw cache, and reads the tables for record reconstruction. Only the download path reaches the network.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thai_spatial.config import load_yaml
from thai_spatial.paths import CONFIG_DIR

from .errors import IngestError

#: The committed identity and layout of the frozen package.
DEFAULT_CONFIG_PATH = CONFIG_DIR / "posttrain" / "frozen_dataset.yaml"

#: The files the repository adds itself and its seal, which the checksum manifest does not list.
UNCHECKSUMMED_FILES = frozenset({".gitattributes", "metadata/checksums.json"})

#: The seal's location inside the package and the local record of the Hub API answer.
CHECKSUM_FILE = "metadata/checksums.json"
API_RECORD_FILE = "metadata/hf_api.json"

#: The package's Parquet layout: image shards, one QA table and the audit-only table.
IMAGE_SHARD_GLOB = "images/*.parquet"
QA_TABLE_FILE = "qa/*.parquet"
AUDIT_TABLE_FILE = "audit/*.parquet"

#: Split names the frozen package assigns per near-duplicate group.
SPLIT_NAMES = ("train", "val", "test")

_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_REPO_RE = re.compile(r"^[\w.-]+/[\w.-]+$")
_DOWNLOAD_CHUNK = 1 << 20


@dataclass(frozen=True, kw_only=True)
class FrozenDatasetConfig:
    """The committed identity, expected counts and data-root layout of one frozen package."""

    repo_id: str
    revision: str
    dataset_version: str
    schema_version: str
    private: bool
    endpoint: str
    request_timeout_seconds: float
    download_retries: int
    images: int
    qa: int
    audit: int
    image_shards: int
    splits: dict[str, int]
    raw_cache: str
    records: str
    images_dir: str
    manifests: str

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> FrozenDatasetConfig:
        """Build the config from the YAML `dataset` section, refusing an unknown or missing key."""
        known = {field for field in cls.__dataclass_fields__}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise IngestError(f"frozen dataset config has unknown key(s) {unknown}")
        missing = sorted(known - set(mapping))
        if missing:
            raise IngestError(f"frozen dataset config is missing key(s) {missing}")
        payload = dict(mapping)
        payload["splits"] = _require_splits(payload["splits"])
        config = cls(**payload)
        config.validate()
        return config

    def validate(self) -> None:
        """Refuse a config whose identity, counts or layout cannot describe a frozen package."""
        if not _REPO_RE.fullmatch(self.repo_id):
            raise IngestError(f"dataset repo_id {self.repo_id!r} is not 'owner/name'")
        if not _REVISION_RE.fullmatch(self.revision):
            raise IngestError(f"dataset revision {self.revision!r} is not a 40-character commit sha")
        for name in ("dataset_version", "schema_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise IngestError(f"dataset {name} must be a non-empty string")
        if not isinstance(self.private, bool):
            raise IngestError("dataset private must be a boolean")
        if not isinstance(self.endpoint, str) or not self.endpoint.startswith("https://"):
            raise IngestError("dataset endpoint must be an https URL")
        for name in ("request_timeout_seconds",):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
                raise IngestError(f"dataset {name} must be a positive number")
        if isinstance(self.download_retries, bool) or not isinstance(self.download_retries, int):
            raise IngestError("dataset download_retries must be a non-negative integer")
        if self.download_retries < 0:
            raise IngestError("dataset download_retries must be a non-negative integer")
        for name in ("images", "qa", "audit", "image_shards"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise IngestError(f"dataset {name} must be a positive integer")
        if self.splits.keys() != set(SPLIT_NAMES):
            raise IngestError(f"dataset splits must name exactly {list(SPLIT_NAMES)}, got {sorted(self.splits)}")
        if sum(self.splits.values()) != self.qa:
            raise IngestError(f"dataset splits sum to {sum(self.splits.values())}, not the {self.qa} QA rows")
        for name in ("raw_cache", "records", "images_dir", "manifests"):
            _require_relative_directory(getattr(self, name), name)

    def to_mapping(self) -> dict[str, Any]:
        """The config as JSON-safe primitives, for the preparation manifests."""
        payload = {field: getattr(self, field) for field in self.__dataclass_fields__}
        payload["splits"] = dict(sorted(self.splits.items()))
        return payload


def _require_splits(value: Any) -> dict[str, int]:
    """Validate the split counts mapping: exactly the three split names, each a positive integer."""
    if not isinstance(value, Mapping):
        raise IngestError("dataset splits must be a mapping of split name to count")
    splits = dict(value)
    if set(splits) != set(SPLIT_NAMES):
        raise IngestError(f"dataset splits must name exactly {list(SPLIT_NAMES)}, got {sorted(splits)}")
    validated: dict[str, int] = {}
    for name in SPLIT_NAMES:
        count = splits[name]
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise IngestError(f"dataset split {name!r} must map to a positive integer")
        validated[name] = count
    return validated


def _require_relative_directory(value: Any, name: str) -> None:
    """Refuse a layout path that is empty, absolute or escapes the data root."""
    if not isinstance(value, str) or not value.strip():
        raise IngestError(f"dataset {name} must be a non-empty relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise IngestError(f"dataset {name} must be a data-root-relative path without '..', got {value!r}")


def load_config_document(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, dict[str, Any]]:
    """Load the preparation config and return its `dataset` and `posttrain` sections."""
    document = load_yaml(path)
    dataset = document.get("dataset")
    if not isinstance(dataset, Mapping):
        raise IngestError(f"{path} must hold a top-level 'dataset' mapping")
    posttrain = document.get("posttrain", {})
    if not isinstance(posttrain, Mapping):
        raise IngestError(f"{path} must hold a 'posttrain' mapping when present")
    return {"dataset": dict(dataset), "posttrain": dict(posttrain)}


def package_directory(config: FrozenDatasetConfig, raw_cache: str | Path) -> Path:
    """The local mirror of one frozen revision: ``<raw cache>/<repo, '/' to '--'>@<revision>``."""
    slug = config.repo_id.replace("/", "--")
    return Path(raw_cache) / f"{slug}@{config.revision}"


def resolve_api_revision(config: FrozenDatasetConfig, *, token: str | None = None) -> dict[str, Any]:
    """Ask the Hub for the revision and verify it is the frozen commit; returns the identity it saw."""
    url = f"{config.endpoint}/api/datasets/{config.repo_id}/revision/{config.revision}"
    try:
        payload = json.loads(_fetch_bytes(url, token=token, timeout=config.request_timeout_seconds))
    except IngestError:
        raise
    except json.JSONDecodeError as exc:
        raise IngestError(f"the Hub API at {url} answered something that is not JSON") from exc
    sha = payload.get("sha")
    if sha != config.revision:
        raise IngestError(
            f"dataset revision {config.revision} resolved to {sha!r}; the frozen package moved or the "
            "config names the wrong commit"
        )
    siblings = sorted(str(item["rfilename"]) for item in payload.get("siblings") or [] if "rfilename" in item)
    if not siblings:
        raise IngestError(f"the Hub API lists no files for {config.repo_id} at {config.revision}")
    return {
        "repo_id": config.repo_id,
        "revision": config.revision,
        "sha": sha,
        "private": bool(payload.get("private")),
        "last_modified": payload.get("lastModified"),
        "siblings": siblings,
    }


def read_api_record(package: str | Path) -> dict[str, Any] | None:
    """The Hub API identity recorded at download time, or None for a cache filled without the network."""
    path = Path(package) / API_RECORD_FILE
    if not path.is_file():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise IngestError(f"{path} is not valid JSON; delete it and download again") from exc
    if not isinstance(record, dict):
        raise IngestError(f"{path} must hold a JSON object")
    return record


def download_package(
    config: FrozenDatasetConfig,
    package: str | Path,
    *,
    token: str | None = None,
    api: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Download every file the checksum seal lists into ``package`` and verify each hash.

    Skips a file already present with the recorded size and hash, so a re-run resumes. A hash
    mismatch after the configured retries raises `IngestError` rather than leaving a corrupt cache;
    the Hub API answer is recorded beside the package for offline runs to replay.
    """
    target_root = Path(package)
    target_root.mkdir(parents=True, exist_ok=True)
    identity = api if api is not None else resolve_api_revision(config, token=token)
    checksums = _download_checksums(config, target_root, token=token)
    expected_paths = {entry["path"] for entry in checksums}
    unsealed = set(identity["siblings"]) - UNCHECKSUMMED_FILES
    if expected_paths != unsealed:
        raise IngestError(
            f"the checksum seal lists {len(expected_paths)} files but the Hub revision holds {len(unsealed)}; "
            f"seal-only {sorted(expected_paths - unsealed)[:3]}, hub-only {sorted(unsealed - expected_paths)[:3]}"
        )
    entries = []
    for entry in checksums:
        target = target_root / entry["path"]
        if not _is_intact(target, entry):
            _download_file(config, entry, target, token=token)
        if not _is_intact(target, entry):
            raise IngestError(f"{entry['path']} still differs from its sealed sha256 after downloading")
        entries.append({**entry, "verified": True})
    _write_json(target_root / API_RECORD_FILE, identity)
    return {"api": identity, "files": entries, "bytes": sum(entry["bytes"] for entry in entries)}


def _download_checksums(config: FrozenDatasetConfig, package: Path, *, token: str | None) -> list[dict[str, Any]]:
    """Download and parse the seal that lists every repository file's size and sha256."""
    target = package / CHECKSUM_FILE
    url = _resolve_url(config, CHECKSUM_FILE)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = _fetch_bytes(url, token=token, timeout=config.request_timeout_seconds)
    try:
        seal = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise IngestError(f"{CHECKSUM_FILE} is not valid JSON") from exc
    files = seal.get("files") if isinstance(seal, dict) else None
    if not isinstance(files, list) or not files:
        raise IngestError(f"{CHECKSUM_FILE} holds no files list")
    entries = []
    for entry in files:
        if not isinstance(entry, Mapping):
            raise IngestError(f"{CHECKSUM_FILE} entry is not a mapping: {entry!r}")
        path, size, digest = entry.get("path"), entry.get("bytes"), entry.get("sha256")
        if not isinstance(path, str) or not isinstance(size, int) or not isinstance(digest, str):
            raise IngestError(f"{CHECKSUM_FILE} entry is missing path, bytes or sha256: {entry!r}")
        _require_relative_directory(path, "checksum path")
        entries.append({"path": path, "bytes": size, "sha256": digest})
    target.write_bytes(raw)
    return sorted(entries, key=lambda entry: entry["path"])


def _resolve_url(config: FrozenDatasetConfig, relative: str) -> str:
    """The Hub resolve URL of one repository file at the frozen revision."""
    return f"{config.endpoint}/datasets/{config.repo_id}/resolve/{config.revision}/{relative}"


def _is_intact(path: Path, entry: Mapping[str, Any]) -> bool:
    """Whether a local file is present with the recorded size and SHA-256."""
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    return _hash_file(path) == entry["sha256"]


def _download_file(config: FrozenDatasetConfig, entry: Mapping[str, Any], target: Path, *, token: str | None) -> None:
    """Stream one file to a temp path, retrying a hash mismatch up to the configured retry count."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    last_error = ""
    for attempt in range(config.download_retries + 1):
        try:
            digest, size = _fetch_to_file(
                _resolve_url(config, entry["path"]), temporary, token=token, timeout=config.request_timeout_seconds
            )
        except IngestError as exc:
            last_error = str(exc)
        else:
            if size == entry["bytes"] and digest == entry["sha256"]:
                temporary.replace(target)
                return
            last_error = f"downloaded {size} bytes with sha256 {digest}, expected {entry['bytes']} / {entry['sha256']}"
        temporary.unlink(missing_ok=True)
        if attempt < config.download_retries:
            time.sleep(min(8.0, 0.5 * 2**attempt))
    raise IngestError(
        f"could not download {entry['path']} intact after {config.download_retries + 1} attempts: {last_error}"
    )


def verify_package(config: FrozenDatasetConfig, package: str | Path) -> dict[str, Any]:
    """Verify a local package against its seal and expected table counts, without touching the network."""
    root = Path(package)
    seal_path = root / CHECKSUM_FILE
    if not seal_path.is_file():
        raise IngestError(f"{root} holds no {CHECKSUM_FILE}; run the preparation CLI with --download first")
    try:
        files = json.loads(seal_path.read_text(encoding="utf-8"))["files"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise IngestError(f"{seal_path} is not a checksum seal") from exc
    entries = []
    for entry in files:
        path, expected = root / entry["path"], entry
        if not _is_intact(path, expected):
            raise IngestError(f"{entry['path']} does not match its sealed sha256; download the package again")
        entries.append({**expected, "verified": True})
    on_disk = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    local_only = on_disk - {entry["path"] for entry in entries} - {API_RECORD_FILE, CHECKSUM_FILE}
    if local_only:
        raise IngestError(f"{root} holds files the checksum seal does not name: {sorted(local_only)[:3]}")
    identity = read_api_record(root)
    if identity is not None and identity.get("sha") != config.revision:
        raise IngestError(f"{root} was downloaded at revision {identity.get('sha')!r}, not the configured revision")
    counts = verify_table_counts(config, root)
    return {
        "api": identity,
        "files": entries,
        "bytes": sum(entry["bytes"] for entry in entries),
        "counts": counts,
    }


def verify_table_counts(config: FrozenDatasetConfig, package: str | Path) -> dict[str, Any]:
    """Read the Parquet footers and verify the shard count, row counts and split counts the config expects."""
    root = Path(package)
    shards = image_shard_paths(root)
    if len(shards) != config.image_shards:
        raise IngestError(f"{root} holds {len(shards)} image shards, the config expects {config.image_shards}")
    counts = {
        "images": sum(_row_count(path) for path in shards),
        "qa": _row_count(qa_table_path(root)),
        "audit": _row_count(audit_table_path(root)),
        "image_shards": len(shards),
    }
    expected = {"images": config.images, "qa": config.qa, "audit": config.audit, "image_shards": config.image_shards}
    for name, value in expected.items():
        if counts[name] != value:
            raise IngestError(f"the frozen package holds {counts[name]} {name}, the config expects {value}")
    split_counts = _column_counts(qa_table_path(root), "split")
    if split_counts != dict(sorted(config.splits.items())):
        raise IngestError(f"the frozen package split counts {split_counts} differ from the config's {config.splits}")
    counts["splits"] = split_counts
    return counts


def image_shard_paths(package: str | Path) -> list[Path]:
    """The package's image shards in file-name order."""
    return sorted(Path(package).glob(IMAGE_SHARD_GLOB))


def qa_table_path(package: str | Path) -> Path:
    """The package's single QA table."""
    return _single_parquet(Path(package), QA_TABLE_FILE, "QA")


def audit_table_path(package: str | Path) -> Path:
    """The package's audit-only table, which must never reach a training set."""
    return _single_parquet(Path(package), AUDIT_TABLE_FILE, "audit")


def _single_parquet(root: Path, pattern: str, name: str) -> Path:
    paths = sorted(root.glob(pattern))
    if len(paths) != 1:
        raise IngestError(f"{root} must hold exactly one {name} table matching {pattern}, found {len(paths)}")
    return paths[0]


def read_rows(path: str | Path, *, columns: list[str] | None = None) -> list[dict[str, Any]]:
    """Read one Parquet file into row mappings, optionally restricting the columns."""
    _, parquet = _require_pyarrow()
    return parquet.read_table(Path(path), columns=columns).to_pylist()


def iter_row_batches(path: str | Path, *, batch_size: int = 100) -> Iterator[list[dict[str, Any]]]:
    """Stream one Parquet file in row batches, so an image shard's bytes never all sit in memory."""
    if batch_size < 1:
        raise IngestError(f"a Parquet batch size must be positive, got {batch_size}")
    _, parquet = _require_pyarrow()
    for batch in parquet.ParquetFile(Path(path)).iter_batches(batch_size=batch_size):
        yield batch.to_pylist()


def _row_count(path: Path) -> int:
    """The row count from one Parquet file's footer, without reading its columns."""
    _, parquet = _require_pyarrow()
    return parquet.ParquetFile(path).metadata.num_rows


def _column_counts(path: Path, column: str) -> dict[str, int]:
    """Value counts of one Parquet column, in sorted value order."""
    _, parquet = _require_pyarrow()
    values = parquet.read_table(path, columns=[column]).column(column).to_pylist()
    counts: dict[str, int] = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return dict(sorted(counts.items()))


def _require_pyarrow() -> tuple[Any, Any]:
    """The optional Parquet dependency; a missing install names the extra to install."""
    try:
        import pyarrow as pa  # noqa: PLC0415, RUF100
        import pyarrow.parquet as parquet  # noqa: PLC0415, RUF100
    except ImportError as exc:
        raise IngestError(
            "reading the frozen package needs pyarrow, which is not installed. Install the project's data "
            "extra: `pip install 'thai-spatial[data]'` (or `pip install pyarrow>=16.0`)."
        ) from exc
    return pa, parquet


def _hash_file(path: Path) -> str:
    """SHA-256 of a local file, streamed."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_DOWNLOAD_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch_bytes(url: str, *, token: str | None, timeout: float) -> bytes:
    """GET one URL and return its bytes; the token travels in the header and never in an error."""
    request = urllib.request.Request(url, headers=_headers(token))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        raise IngestError(f"{url} answered HTTP {exc.code}; check the token and the dataset revision") from exc
    except OSError as exc:
        raise IngestError(f"{url} could not be reached: {exc}") from exc


def _fetch_to_file(url: str, target: Path, *, token: str | None, timeout: float) -> tuple[str, int]:
    """Stream one URL to ``target`` and return the written file's SHA-256 and byte count."""
    request = urllib.request.Request(url, headers=_headers(token))
    digest = hashlib.sha256()
    size = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, target.open("wb") as handle:
            while chunk := response.read(_DOWNLOAD_CHUNK):
                handle.write(chunk)
                digest.update(chunk)
                size += len(chunk)
    except urllib.error.HTTPError as exc:
        raise IngestError(f"{url} answered HTTP {exc.code}.") from exc
    except OSError as exc:
        raise IngestError(f"{url} could not be downloaded: {exc}") from exc
    return digest.hexdigest(), size


def _headers(token: str | None) -> dict[str, str]:
    """The request headers for the Hub; the token, when present, is only ever a bearer header."""
    return {"Authorization": f"Bearer {token}"} if token else {}


def _write_json(path: Path, payload: Any) -> None:
    """Write one deterministic JSON file, creating its directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
