"""Schema versions. Bump the minor part of a version when a field is added with a
default, and the major part when a field is removed, renamed or changes meaning;
`decode_record` accepts any record whose major version matches."""

from __future__ import annotations

IMAGE_SCHEMA_VERSION = "image/1.0"
SCENE_GRAPH_SCHEMA_VERSION = "scene_graph/1.0"
QA_SCHEMA_VERSION = "qa/1.0"
COLLECTION_MANIFEST_SCHEMA_VERSION = "collection_manifest/1.0"
DATASET_MANIFEST_SCHEMA_VERSION = "dataset_manifest/1.0"
