"""Versioned record schemas and JSON codecs.

Import records from here:

    from thai_spatial.schemas import ImageRecord, SceneGraph, QARecord

`read_jsonl` and `write_jsonl` stream records of one class; `dump_record` and
`load_record` round-trip a single record through JSON-safe primitives.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from .codec import Record, SchemaError, decode_record, encode, record_json_schema
from .image import (
    Attribution,
    ContentInfo,
    Domain,
    GeoInfo,
    ImageRecord,
    ImageSource,
    LicenseDecision,
    LicenseInfo,
    Provenance,
    Rejection,
    ReviewInfo,
    ThaiRelevance,
    ValidationStatus,
    VerificationMethod,
    image_id_from_sha256,
)
from .manifest import CollectionManifest, CollectionRejection, DatasetManifest, ManifestFile
from .qa import (
    AnswerType,
    CriticEvidence,
    Difficulty,
    DifficultyBand,
    Direction,
    GenerationInfo,
    LlmInfo,
    QARecord,
    SolverEvidence,
    SymbolicAnswer,
    TaskType,
    VerificationCheck,
    VerificationInfo,
    VerificationStatus,
    VerifierKind,
    VlmCall,
    VlmProvenance,
)
from .scene_graph import (
    AnnotationProvenance,
    Attribute,
    BackendRun,
    DepthInfo,
    DepthLayer,
    DetectionRef,
    GeometryInfo,
    MaskRef,
    ObjectReference,
    ReferenceFrame,
    RelationType,
    SceneGraph,
    SceneObject,
    SpatialRelation,
)
from .version import (
    COLLECTION_MANIFEST_SCHEMA_VERSION,
    DATASET_MANIFEST_SCHEMA_VERSION,
    IMAGE_SCHEMA_VERSION,
    QA_SCHEMA_VERSION,
    SCENE_GRAPH_SCHEMA_VERSION,
)

__all__ = [
    "COLLECTION_MANIFEST_SCHEMA_VERSION",
    "DATASET_MANIFEST_SCHEMA_VERSION",
    "IMAGE_SCHEMA_VERSION",
    "QA_SCHEMA_VERSION",
    "SCENE_GRAPH_SCHEMA_VERSION",
    "AnnotationProvenance",
    "AnswerType",
    "Attribute",
    "Attribution",
    "BackendRun",
    "CollectionManifest",
    "CollectionRejection",
    "ContentInfo",
    "CriticEvidence",
    "DatasetManifest",
    "DepthInfo",
    "DepthLayer",
    "DetectionRef",
    "Difficulty",
    "DifficultyBand",
    "Direction",
    "Domain",
    "GenerationInfo",
    "GeoInfo",
    "GeometryInfo",
    "ImageRecord",
    "ImageSource",
    "LicenseDecision",
    "LicenseInfo",
    "LlmInfo",
    "ManifestFile",
    "MaskRef",
    "ObjectReference",
    "Provenance",
    "QARecord",
    "Record",
    "ReferenceFrame",
    "Rejection",
    "RelationType",
    "ReviewInfo",
    "SceneGraph",
    "SceneObject",
    "SchemaError",
    "SolverEvidence",
    "SpatialRelation",
    "SymbolicAnswer",
    "TaskType",
    "ThaiRelevance",
    "ValidationStatus",
    "VerificationCheck",
    "VerificationInfo",
    "VerificationMethod",
    "VerificationStatus",
    "VerifierKind",
    "VlmCall",
    "VlmProvenance",
    "decode_record",
    "dump_record",
    "encode",
    "image_id_from_sha256",
    "load_record",
    "read_jsonl",
    "record_json_schema",
    "write_jsonl",
]


def dump_record(record: Record) -> dict[str, Any]:
    """Return a record as a JSON-safe mapping (validates first)."""
    record.validate()
    return encode(record)


def load_record[RecordT: Record](cls: type[RecordT], data: dict[str, Any]) -> RecordT:
    """Decode and validate one record of `cls`."""
    return decode_record(cls, data)


def write_jsonl(path: str | Path, records: Iterable[Record]) -> int:
    """Write records as UTF-8 JSON lines; returns the row count."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(dump_record(record), ensure_ascii=False, sort_keys=True) + "\n")
            rows += 1
    return rows


def read_jsonl[RecordT: Record](path: str | Path, cls: type[RecordT]) -> Iterator[RecordT]:
    """Yield validated records from a JSON-lines file, naming the offending line on error."""
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                yield load_record(cls, json.loads(stripped))
            except (json.JSONDecodeError, SchemaError) as exc:
                raise SchemaError(f"{path}:{line_number}: {exc}") from exc
