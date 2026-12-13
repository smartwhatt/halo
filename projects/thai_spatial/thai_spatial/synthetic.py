"""Deterministic synthetic scene graphs for demos, smoke tests and contract checks.

These scenes are not training data: they exist so the annotation -> scene graph ->
question generation -> export pipeline can be exercised end to end on a CPU-only
machine, and so the rendered-image teammate has a concrete example of the record
shape. Everything is derived from a seed, so a demo run is reproducible.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from .schemas import (
    AnnotationProvenance,
    Attribute,
    BackendRun,
    DepthInfo,
    DepthLayer,
    DetectionRef,
    GeometryInfo,
    ObjectReference,
    SceneGraph,
    SceneObject,
)

SYNTHETIC_IMAGE_SIZE = (1024, 768)
SYNTHETIC_PIPELINE_VERSION = "0.1.0"


@dataclass(frozen=True)
class _CatalogEntry:
    label: str
    label_th: str
    area: float
    depth: float
    layer: int
    attributes: tuple[tuple[str, str], ...] = ()


_CATALOG: tuple[_CatalogEntry, ...] = (
    _CatalogEntry("table", "โต๊ะ", 0.24, 0.45, 1),
    _CatalogEntry("cup", "ถ้วย", 0.025, 0.35, 1),
    _CatalogEntry("plate", "จาน", 0.035, 0.38, 1),
    _CatalogEntry("bowl", "ชาม", 0.03, 0.40, 1),
    _CatalogEntry("bottle", "ขวด", 0.018, 0.28, 0),
    _CatalogEntry("chair", "เก้าอี้", 0.10, 0.50, 1),
    _CatalogEntry("bag", "กระเป๋า", 0.045, 0.30, 0),
    _CatalogEntry("book", "หนังสือ", 0.02, 0.33, 1),
    _CatalogEntry("plant", "ต้นไม้", 0.12, 0.60, 2),
    _CatalogEntry("window", "หน้าต่าง", 0.18, 0.85, 2),
    _CatalogEntry("sign", "ป้าย", 0.04, 0.80, 2),
)


def synthetic_image_id(seed: int) -> str:
    """Return the stable image id for a synthetic scene seed."""
    return "img_" + hashlib.sha256(f"synthetic:{seed}".encode()).hexdigest()[:16]


def _place(entry: _CatalogEntry, rng: random.Random, index: int) -> list[float]:
    """Place a box of the entry's area inside its depth layer's vertical band."""
    y_band = {0: (0.52, 0.94), 1: (0.36, 0.72), 2: (0.06, 0.38)}[entry.layer]
    height = entry.area**0.5 * rng.uniform(0.8, 1.2)
    width = entry.area / max(height, 1e-6) * rng.uniform(0.9, 1.1)
    width = min(width, 0.5)
    height = min(height, y_band[1] - y_band[0])
    x1 = rng.uniform(0.04 + 0.12 * (index % 2), 0.92 - width)
    y1 = rng.uniform(y_band[0], max(y_band[0] + 1e-4, y_band[1] - height))
    return [round(x1, 4), round(y1, 4), round(x1 + width, 4), round(min(0.99, y1 + height), 4)]


def _contained_bbox(parent: list[float], area: float, rng: random.Random) -> list[float]:
    """Place a small object inside the upper half of a parent box."""
    size = area**0.5
    width = min(size * rng.uniform(0.8, 1.2), (parent[2] - parent[0]) * 0.4)
    height = min(area / max(width, 1e-6), (parent[3] - parent[1]) * 0.4)
    x1 = rng.uniform(parent[0] + 0.1 * (parent[2] - parent[0]), parent[2] - width - 0.02)
    y1 = rng.uniform(parent[1] + 0.05, parent[3] - height - 0.02)
    return [round(x1, 4), round(y1, 4), round(x1 + width, 4), round(y1 + height, 4)]


def _object(
    object_id: str,
    entry: _CatalogEntry,
    bbox: list[float],
    *,
    depth: float,
    layer: int,
    rng: random.Random,
    unique: bool,
    attributes: tuple[tuple[str, str], ...] = (),
) -> SceneObject:
    confidence = round(rng.uniform(0.82, 0.98), 3)
    produced = [Attribute(name=name, value=value, confidence=confidence) for name, value in attributes]
    produced.append(Attribute(name="classifier_th", value=_classifier(entry.label), confidence=1.0))
    return SceneObject(
        object_id=object_id,
        label=entry.label,
        label_th=entry.label_th,
        bbox=bbox,
        detection=DetectionRef(backend="synthetic", score=confidence),
        confidence=confidence,
        aliases=[],
        attributes=produced,
        depth=DepthInfo(relative_depth=depth, layer=layer, confidence=confidence),
        reference=ObjectReference(
            unique=unique,
            score=1.0 if unique else 0.55,
            ambiguity_notes=[] if unique else [f"multiple {entry.label} instances"],
        ),
    )


def _classifier(label: str) -> str:
    from .thai_lexicon import classifier_for

    return classifier_for(label)


def build_scene(seed: int = 0) -> SceneGraph:
    """Build one deterministic synthetic scene: a table with items, a facing person,
    foreground objects and background context across three depth layers."""
    rng = random.Random(seed)
    objects: list[SceneObject] = []

    table = _CATALOG[0]
    table_box = _place(table, rng, 0)
    objects.append(_object("o1", table, table_box, depth=0.45, layer=1, rng=rng, unique=True))
    for offset, entry in enumerate((_CATALOG[1], _CATALOG[2], _CATALOG[3])):
        objects.append(
            _object(
                f"o{2 + offset}",
                entry,
                _contained_bbox(table_box, entry.area, rng),
                depth=0.36 + 0.04 * offset,
                layer=1,
                rng=rng,
                unique=True,
            )
        )
    person = _CatalogEntry("person", "คน", 0.20, 0.42, 1)
    person_box = [round(rng.uniform(0.58, 0.70), 4), 0.16, 0.0, 0.78]
    person_box[2] = round(person_box[0] + 0.12, 4)
    objects.append(
        _object(
            "o5",
            person,
            person_box,
            depth=0.42,
            layer=1,
            rng=rng,
            unique=True,
            attributes=(("facing", "toward_camera"),),
        )
    )
    objects.append(
        _object(
            "o6",
            _CATALOG[5],
            [round(person_box[2] + 0.01, 4), 0.50, round(person_box[2] + 0.12, 4), 0.74],
            depth=0.30,
            layer=0,
            rng=rng,
            unique=True,
        )
    )
    objects.append(_object("o7", _CATALOG[4], [0.06, 0.60, 0.11, 0.86], depth=0.16, layer=0, rng=rng, unique=True))
    objects.append(_object("o8", _CATALOG[8], [0.20, 0.16, 0.42, 0.42], depth=0.62, layer=2, rng=rng, unique=True))
    objects.append(_object("o9", _CATALOG[9], [0.64, 0.08, 0.94, 0.34], depth=0.86, layer=2, rng=rng, unique=True))

    layers = [
        DepthLayer(layer=0, object_ids=["o6", "o7"]),
        DepthLayer(layer=1, object_ids=["o1", "o2", "o3", "o4", "o5"]),
        DepthLayer(layer=2, object_ids=["o8", "o9"]),
    ]
    return SceneGraph(
        image_id=synthetic_image_id(seed),
        image_size=list(SYNTHETIC_IMAGE_SIZE),
        objects=objects,
        relations=[],
        depth_layers=layers,
        geometry=GeometryInfo(source="estimated_relative"),
        annotation=AnnotationProvenance(
            created_at="2026-12-09T00:00:00Z",
            pipeline_version=SYNTHETIC_PIPELINE_VERSION,
            config_hash="synthetic",
            backends=[BackendRun(task="sidecar", model="synthetic", revision="1")],
        ),
        confidence=0.9,
        flags=["synthetic"],
    )


def build_scenes(count: int, seed: int = 0) -> list[SceneGraph]:
    """Build `count` deterministic scenes; each seed is offset by its index."""
    return [build_scene(seed + index) for index in range(count)]
