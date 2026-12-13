"""Run and dataset manifests: what was collected, what was generated, and with which inputs.

Collection manifests are append-only run records for one source. The dataset
manifest seals a versioned snapshot: stage config hashes, schema versions, split
rule, counts and file hashes. Both are written as JSON so a checkpoint or export
can be traced back to the exact pipeline state that produced its data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .codec import Record, SchemaError
from .version import COLLECTION_MANIFEST_SCHEMA_VERSION, DATASET_MANIFEST_SCHEMA_VERSION

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$")


@dataclass(kw_only=True)
class CollectionManifest(Record):
    """One collection run against one source: plan, counts, rejections and outputs."""

    run_id: str
    source: str
    created_at: str
    pipeline_version: str
    config_hash: str
    query_plan: list[str]
    counts: dict[str, int]
    bytes_accepted: int
    license_counts: dict[str, int]
    rejection_counts: dict[str, int]
    schema_version: str = COLLECTION_MANIFEST_SCHEMA_VERSION
    duration_seconds: float = 0.0
    outputs: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def validate(self) -> None:
        self.require_schema_version(COLLECTION_MANIFEST_SCHEMA_VERSION)
        if not self.run_id or not self.source:
            raise SchemaError("CollectionManifest: run_id and source are required")
        if not _ISO_UTC_RE.fullmatch(self.created_at):
            raise SchemaError("CollectionManifest.created_at must be an ISO-8601 UTC timestamp ending in Z")
        for name in ("bytes_accepted", "duration_seconds"):
            if getattr(self, name) < 0:
                raise SchemaError(f"CollectionManifest.{name} must be non-negative")
        for name in ("counts", "license_counts", "rejection_counts"):
            table = getattr(self, name)
            if any(value < 0 for value in table.values()):
                raise SchemaError(f"CollectionManifest.{name} holds a negative count")


@dataclass(kw_only=True)
class CollectionRejection(Record):
    """One candidate that never became a stored image, kept as a typed rejection log."""

    candidate_id: str
    source: str
    code: str
    stage: str
    schema_version: str = COLLECTION_MANIFEST_SCHEMA_VERSION
    detail: str = ""
    image_id: str | None = None
    sha256: str | None = None
    rejected_at: str = ""

    def validate(self) -> None:
        self.require_schema_version(COLLECTION_MANIFEST_SCHEMA_VERSION)
        if not self.candidate_id or not self.source or not self.code or not self.stage:
            raise SchemaError("CollectionRejection: candidate_id, source, code and stage are required")
        if self.sha256 is not None and not _SHA256_RE.fullmatch(self.sha256):
            raise SchemaError("CollectionRejection.sha256 must be 64 lowercase hex characters")


@dataclass(kw_only=True)
class ManifestFile(Record):
    """One exported data file with its row count and content hash."""

    path: str
    sha256: str
    rows: int
    bytes: int
    schema_version: str = DATASET_MANIFEST_SCHEMA_VERSION

    def validate(self) -> None:
        self.require_schema_version(DATASET_MANIFEST_SCHEMA_VERSION)
        if not self.path:
            raise SchemaError("ManifestFile.path is empty")
        if not _SHA256_RE.fullmatch(self.sha256):
            raise SchemaError("ManifestFile.sha256 must be 64 lowercase hex characters")
        if self.rows < 0 or self.bytes < 0:
            raise SchemaError("ManifestFile.rows and bytes must be non-negative")


@dataclass(kw_only=True)
class DatasetManifest(Record):
    """A sealed dataset version: provenance, split rule, counts and file hashes."""

    dataset_version: str
    created_at: str
    pipeline_version: str
    schema_versions: dict[str, str]
    config_hashes: dict[str, str]
    seed: int
    total_images: int
    total_qa: int
    images_by_domain: dict[str, int]
    qa_by_task_type: dict[str, int]
    qa_by_difficulty: dict[str, int]
    qa_by_split: dict[str, int]
    split_rule: str
    files: list[ManifestFile]
    schema_version: str = DATASET_MANIFEST_SCHEMA_VERSION
    source_manifest_hashes: list[str] = field(default_factory=list)
    dedup_groups: int = 0
    notes: list[str] = field(default_factory=list)

    def validate(self) -> None:
        self.require_schema_version(DATASET_MANIFEST_SCHEMA_VERSION)
        if not self.dataset_version:
            raise SchemaError("DatasetManifest.dataset_version is empty")
        if not _ISO_UTC_RE.fullmatch(self.created_at):
            raise SchemaError("DatasetManifest.created_at must be an ISO-8601 UTC timestamp ending in Z")
        for name in ("total_images", "total_qa", "dedup_groups"):
            if getattr(self, name) < 0:
                raise SchemaError(f"DatasetManifest.{name} must be non-negative")
        for name in ("images_by_domain", "qa_by_task_type", "qa_by_difficulty", "qa_by_split"):
            table = getattr(self, name)
            if any(value < 0 for value in table.values()):
                raise SchemaError(f"DatasetManifest.{name} holds a negative count")
        if not self.split_rule:
            raise SchemaError("DatasetManifest.split_rule is empty")
        if sum(self.qa_by_split.values()) not in (0, self.total_qa):
            raise SchemaError("DatasetManifest.qa_by_split does not sum to total_qa")
