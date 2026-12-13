"""Generate the machine-readable JSON Schema files from the record dataclasses.

Run from the project root: `python -m scripts.export_schemas`.
The generated files are committed so the teammate-owned rendered pipeline can
read the contract without importing Python; a test fails when they drift.
"""

from __future__ import annotations

import json
from typing import Any

from thai_spatial.paths import SCHEMA_DIR
from thai_spatial.schemas import (
    CollectionManifest,
    DatasetManifest,
    ImageRecord,
    QARecord,
    SceneGraph,
    record_json_schema,
)

RECORD_SCHEMAS: dict[str, Any] = {
    "image": ImageRecord,
    "scene_graph": SceneGraph,
    "qa": QARecord,
    "collection_manifest": CollectionManifest,
    "dataset_manifest": DatasetManifest,
}


def render_schemas() -> dict[str, str]:
    """Return the JSON text of every schema file, keyed by file name."""
    rendered = {}
    for name, record_class in RECORD_SCHEMAS.items():
        schema = record_json_schema(record_class)
        rendered[f"{name}.schema.json"] = json.dumps(schema, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    return rendered


def main() -> int:
    target = SCHEMA_DIR / "v1"
    target.mkdir(parents=True, exist_ok=True)
    for file_name, text in render_schemas().items():
        (target / file_name).write_text(text, encoding="utf-8")
    print(f"wrote {len(RECORD_SCHEMAS)} schemas to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
