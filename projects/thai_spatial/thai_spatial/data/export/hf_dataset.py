"""HuggingFace dataset-repository export: Parquet splits, a generated dataset card and the sealed manifest.

The layout is the one ``datasets``/``huggingface_hub`` read from a dataset repo: ``data/<split>-
00000-of-00001.parquet`` files described by the card's front matter, an optional ``images/`` directory
of copied files, a generated ``README.md`` dataset card and ``dataset_manifest.json`` (the frozen
`DatasetManifest` from `thai_spatial.schemas`). The card is rendered in code, never committed as a
repo file, and carries the licence and attribution of every referenced image, the schema versions, the
split rule and the counts, so the published snapshot is traceable to the pipeline state that wrote it.

Parquet needs the optional ``data`` extra (``pyarrow``); an absent install fails with the install
command rather than a bare ``ModuleNotFoundError``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from thai_spatial import __version__ as PIPELINE_VERSION
from thai_spatial.schemas import (
    DATASET_MANIFEST_SCHEMA_VERSION,
    IMAGE_SCHEMA_VERSION,
    QA_SCHEMA_VERSION,
    DatasetManifest,
    ImageRecord,
    ManifestFile,
    QARecord,
    dump_record,
)

from .halo_rows import ExportError, index_images, resolve_data_root, resolve_image_path

#: The dataset-repo directory holding the Parquet splits.
DATA_DIR = "data"

#: The dataset-repo directory holding copied image files, written only with ``copy_images``.
IMAGES_DIR = "images"

#: The generated dataset card and manifest file names at the repository root.
DATASET_CARD_FILE = "README.md"
DATASET_MANIFEST_FILE = "dataset_manifest.json"

#: The splits the export writes, in order; a split with no rows gets no file.
SPLIT_NAMES = ("train", "val", "test")

#: The competition every export is attributed to.
COMPETITION_STATEMENT = (
    "This dataset was produced for the **White Circle Halo Competition** (Thai spatial-reasoning VLM "
    "track), trained with the Halo toolkit."
)

#: Parquet column name -> Arrow type tag (`string` or `float64`), in file order.
PARQUET_FIELDS: tuple[tuple[str, str], ...] = (
    ("qa_id", "string"),
    ("image_id", "string"),
    ("split", "string"),
    ("domain", "string"),
    ("task_type", "string"),
    ("difficulty_band", "string"),
    ("difficulty_overall", "float64"),
    ("question_th", "string"),
    ("answer_th", "string"),
    ("reasoning_th", "string"),
    ("answer_symbolic", "string"),
    ("answer_aliases_th", "string"),
    ("program", "string"),
    ("reference_frame", "string"),
    ("image_path", "string"),
    ("image_sha256", "string"),
    ("image_format", "string"),
    ("image_source", "string"),
    ("image_license_id", "string"),
    ("image_license_name", "string"),
    ("image_license_url", "string"),
    ("image_attribution", "string"),
    ("image_source_page_url", "string"),
    ("near_duplicate_group", "string"),
)


def export_dataset(
    images: Iterable[ImageRecord],
    qa: Iterable[QARecord],
    out_dir: str | Path,
    dataset_version: str,
    *,
    seed: int = 42,
    config_hashes: Mapping[str, str] | None = None,
    data_root: str | Path | None = None,
    copy_images: bool = False,
    check_image_paths: bool = True,
    source_manifest_hashes: Sequence[str] = (),
    created_at: str | None = None,
    overwrite: bool = False,
) -> DatasetManifest:
    """Write the dataset repo at ``out_dir`` and return (and write) its sealed `DatasetManifest`.

    ``created_at`` defaults to UTC now and is the only per-run changing field. ``copy_images`` copies
    the referenced image files into ``images/`` and stores their relative paths; without it the rows
    carry absolute source paths, so the Parquet is the manifest of those paths. Splits are the
    ``QARecord.split`` values assigned upstream per near-duplicate group. Every failure mode (an absent
    image, an absent Parquet dependency, a non-empty target without ``overwrite``) raises `ExportError`.
    """
    image_list = list(images)
    qa_list = list(qa)
    if not qa_list:
        raise ExportError("no QA records were given, so the dataset export would be empty")
    if not dataset_version.strip():
        raise ExportError("dataset_version must be a non-empty string")
    target = Path(out_dir).expanduser().resolve()
    root = resolve_data_root(data_root)
    image_index = index_images(image_list)
    referenced: dict[str, ImageRecord] = {}
    rows_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLIT_NAMES}
    paths: dict[str, Path] = {}
    for record in sorted(qa_list, key=lambda item: item.qa_id):
        image = image_index.get(record.image_id)
        if image is None:
            raise ExportError(f"QA record {record.qa_id} names image {record.image_id}, absent from the image input")
        if image.image_id not in referenced:
            referenced[image.image_id] = image
            paths[image.image_id] = resolve_image_path(image, root, check_exists=check_image_paths)
    # Everything that can refuse the export is checked before an overwrite deletes the previous one.
    _require_pyarrow()
    _prepare_target(target, overwrite)
    copied_paths = _copy_images(target, referenced, paths) if copy_images else {}
    for record in sorted(qa_list, key=lambda item: item.qa_id):
        image = image_index[record.image_id]
        image_path = (
            copied_paths[image.image_id].relative_to(target).as_posix() if copy_images else str(paths[image.image_id])
        )
        rows_by_split[record.split].append(_parquet_row(record, image, image_path))
    written: list[ManifestFile] = []
    for split in SPLIT_NAMES:
        rows = rows_by_split[split]
        if not rows:
            continue
        file_path = target / DATA_DIR / f"{split}-00000-of-00001.parquet"
        file_path.parent.mkdir(parents=True, exist_ok=True)
        _write_parquet([{name: row[name] for name, _ in PARQUET_FIELDS} for row in rows], file_path)
        written.append(
            ManifestFile(
                path=file_path.relative_to(target).as_posix(),
                sha256=_sha256_file(file_path),
                rows=len(rows),
                bytes=file_path.stat().st_size,
            )
        )
    referenced_images = [referenced[image_id] for image_id in sorted(referenced)]
    manifest = DatasetManifest(
        dataset_version=dataset_version,
        created_at=created_at or _utc_now(),
        pipeline_version=PIPELINE_VERSION,
        schema_versions={
            "image": IMAGE_SCHEMA_VERSION,
            "qa": QA_SCHEMA_VERSION,
            "dataset_manifest": DATASET_MANIFEST_SCHEMA_VERSION,
        },
        config_hashes=dict(sorted((config_hashes or {}).items())),
        seed=seed,
        total_images=len(referenced_images),
        total_qa=len(qa_list),
        images_by_domain=_counts(image.domain.value for image in referenced_images),
        qa_by_task_type=_counts(record.task_type.value for record in qa_list),
        qa_by_difficulty=_counts(record.difficulty.band.value for record in qa_list),
        qa_by_split=_counts(record.split for record in qa_list),
        split_rule="qa_record.split (assigned upstream per near-duplicate group)",
        files=written,
        source_manifest_hashes=list(source_manifest_hashes),
        dedup_groups=len({image.near_duplicate_group for image in referenced_images if image.near_duplicate_group}),
        notes=[
            f"images {'copied under ' + IMAGES_DIR + '/' if copy_images else 'referenced by absolute path'}",
            f"created by the thai_spatial export pipeline {PIPELINE_VERSION}",
        ],
    )
    card = render_dataset_card(manifest, referenced_images, copy_images=copy_images)
    (target / DATASET_CARD_FILE).write_text(card, encoding="utf-8")
    _write_manifest(target / DATASET_MANIFEST_FILE, manifest)
    return manifest


def render_dataset_card(manifest: DatasetManifest, images: Sequence[ImageRecord], *, copy_images: bool) -> str:
    """Render the dataset card: competition statement, provenance, counts, schema and every attribution."""
    lines = [
        "---",
        "license: other",
        "language:",
        "- th",
        "task_categories:",
        "- visual-question-answering",
        "tags:",
        "- spatial-reasoning",
        "- thai",
        "- halo-competition",
        f"pretty_name: Thai Spatial Reasoning ({manifest.dataset_version})",
    ]
    data_files = [{"split": file.path.split("/")[-1].split("-")[0], "path": file.path} for file in manifest.files]
    if data_files:
        lines.append("configs:")
        lines.append("- config_name: default")
        lines.append("  data_files:")
        for entry in data_files:
            lines.append(f"  - split: {entry['split']}")
            lines.append(f"    path: {entry['path']}")
    lines += [
        "---",
        "",
        f"# Thai Spatial Reasoning — {manifest.dataset_version}",
        "",
        COMPETITION_STATEMENT,
        "",
        "## Provenance",
        "",
        f"- Dataset version: `{manifest.dataset_version}`",
        f"- Created: {manifest.created_at}",
        f"- Pipeline version: `{manifest.pipeline_version}`",
        "- Schema versions: "
        + ", ".join(f"`{name}` `{version}`" for name, version in sorted(manifest.schema_versions.items())),
        f"- Seed: {manifest.seed}",
        f"- Split rule: {manifest.split_rule}",
        f"- Near-duplicate groups: {manifest.dedup_groups}",
        f"- Source image manifests: {', '.join(manifest.source_manifest_hashes) or 'none recorded'}",
        "",
        "## Counts",
        "",
        f"- QA rows: {manifest.total_qa}",
        f"- Images: {manifest.total_images}",
        "",
        "| Split | QA rows |",
        "| --- | --- |",
        *[f"| {split} | {count} |" for split, count in sorted(manifest.qa_by_split.items())],
        "",
        "| Domain | Images |",
        "| --- | --- |",
        *[f"| {domain} | {count} |" for domain, count in sorted(manifest.images_by_domain.items())],
        "",
        "| Task type | QA rows |",
        "| --- | --- |",
        *[f"| {task_type} | {count} |" for task_type, count in sorted(manifest.qa_by_task_type.items())],
        "",
        "| Difficulty | QA rows |",
        "| --- | --- |",
        *[f"| {band} | {count} |" for band, count in sorted(manifest.qa_by_difficulty.items())],
        "",
        "## Schema",
        "",
        "One Parquet row is one QA record joined onto its image record:",
        "",
        "| Column | Meaning |",
        "| --- | --- |",
    ]
    lines += [f"| `{name}` | {_column_meaning(name)} |" for name, _ in PARQUET_FIELDS]
    lines += [
        "",
        "`answer_symbolic` and `answer_aliases_th` are JSON text; the symbolic answer is the scoring truth and "
        "the model only ever sees `question_th` and the image.",
        "",
        "## Images",
        "",
        (
            f"The image files are copied under `{IMAGES_DIR}/` and `image_path` is relative to this dataset root."
            if copy_images
            else "The image files are not copied: `image_path` holds each image's absolute source path, and the "
            "files must be provisioned at those paths before training."
        ),
        "",
        "## Licence and attribution",
        "",
        "Every image below is listed with the licence and attribution its source requires:",
        "",
        *render_attributions(images),
        "",
        "## Files",
        "",
        "| File | Rows | Bytes | SHA-256 |",
        "| --- | --- | --- | --- |",
        *[f"| `{file.path}` | {file.rows} | {file.bytes} | `{file.sha256}` |" for file in manifest.files],
        "",
    ]
    return "\n".join(lines)


def render_attributions(images: Sequence[ImageRecord]) -> list[str]:
    """One attribution line per image, sorted by image id, as its licence requires."""
    lines = []
    for image in sorted(images, key=lambda item: item.image_id):
        license_url = f" ({image.license.url})" if image.license.url else ""
        lines.append(
            f"- **{image.image_id}** — {image.attribution.attribution_text} — "
            f"licence: {image.license.name} [`{image.license.id}`]{license_url} — "
            f"source: {image.attribution.source_page_url}"
        )
    return lines


def _parquet_row(record: QARecord, image: ImageRecord, image_path: str) -> dict[str, Any]:
    """One Parquet row: the QA record plus the image fields its provenance and licence need."""
    row = {
        "qa_id": record.qa_id,
        "image_id": record.image_id,
        "split": record.split,
        "domain": record.domain.value,
        "task_type": record.task_type.value,
        "difficulty_band": record.difficulty.band.value,
        "difficulty_overall": record.difficulty.overall,
        "question_th": record.question_th,
        "answer_th": record.answer_th,
        "reasoning_th": record.reasoning_th,
        "answer_symbolic": json.dumps(record.answer_symbolic.to_dict(), ensure_ascii=False, sort_keys=True),
        "answer_aliases_th": json.dumps(record.answer_aliases_th, ensure_ascii=False, sort_keys=True),
        "program": record.program,
        "reference_frame": record.reference_frame.value,
        "image_path": image_path,
        "image_sha256": image.content.sha256,
        "image_format": image.content.format,
        "image_source": image.source.value,
        "image_license_id": image.license.id,
        "image_license_name": image.license.name,
        "image_license_url": image.license.url,
        "image_attribution": image.attribution.attribution_text,
        "image_source_page_url": image.attribution.source_page_url,
        "near_duplicate_group": image.near_duplicate_group,
    }
    return row


def _prepare_target(target: Path, overwrite: bool) -> None:
    if target.exists() and not target.is_dir():
        raise ExportError(f"export target {target} exists and is not a directory")
    if target.is_dir() and any(target.iterdir()) and not overwrite:
        raise ExportError(
            f"export target {target} is not empty; pass overwrite=True (--overwrite) to replace the previous export"
        )
    if overwrite:
        for name in (DATA_DIR, IMAGES_DIR):
            if (target / name).is_dir():
                shutil.rmtree(target / name)
        for name in (DATASET_CARD_FILE, DATASET_MANIFEST_FILE):
            (target / name).unlink(missing_ok=True)
    target.mkdir(parents=True, exist_ok=True)


def _copy_images(target: Path, images: Mapping[str, ImageRecord], paths: Mapping[str, Path]) -> dict[str, Path]:
    copies: dict[str, Path] = {}
    for image_id in sorted(images):
        source = paths[image_id]
        suffix = Path(images[image_id].content.storage_path).suffix.lower()
        destination = target / IMAGES_DIR / f"{image_id}{suffix or '.img'}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        copies[image_id] = destination
    return copies


def _write_parquet(rows: list[dict[str, Any]], path: Path) -> None:
    pa, pq = _require_pyarrow()
    arrays = [
        pa.array([row[name] for row in rows], type=pa.string() if kind == "string" else pa.float64())
        for name, kind in PARQUET_FIELDS
    ]
    table = pa.table({name: array for (name, _), array in zip(PARQUET_FIELDS, arrays, strict=True)})
    pq.write_table(table, path)


def _require_pyarrow() -> tuple[Any, Any]:
    """The optional Parquet dependency; a missing install names the extra to install."""
    try:
        import pyarrow as pa  # noqa: PLC0415, RUF100
        import pyarrow.parquet as pq  # noqa: PLC0415, RUF100
    except ImportError as exc:
        raise ExportError(
            "Parquet export needs pyarrow, which is not installed. Install the project's data extra: "
            "`pip install 'thai-spatial[data]'` (or `pip install pyarrow>=16.0`)."
        ) from exc
    return pa, pq


def _write_manifest(path: Path, manifest: DatasetManifest) -> None:
    text = json.dumps(dump_record(manifest), ensure_ascii=False, indent=2, sort_keys=True)
    path.write_text(text + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _counts(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _column_meaning(name: str) -> str:
    meanings = {
        "qa_id": "QA record id",
        "image_id": "Image record id",
        "split": "train, val or test (upstream near-duplicate-group assignment)",
        "domain": "thai_real, general_real or rendered",
        "task_type": "spatial capability the question exercises",
        "difficulty_band": "easy, medium or hard",
        "difficulty_overall": "aggregate difficulty in [0, 1]",
        "question_th": "the Thai question the model sees",
        "answer_th": "the Thai answer the scorer accepts",
        "reasoning_th": "Thai reasoning trace (optional on train)",
        "answer_symbolic": "JSON-encoded symbolic ground truth",
        "answer_aliases_th": "JSON list of further accepted Thai surface forms",
        "program": "the functional spatial program that produced the truth",
        "reference_frame": "image, object or person reference frame",
        "image_path": "image file path (absolute unless images were copied)",
        "image_sha256": "image content hash",
        "image_format": "image file format",
        "image_source": "collector source",
        "image_license_id": "canonical licence id",
        "image_license_name": "licence name",
        "image_license_url": "licence URL",
        "image_attribution": "attribution text the licence requires",
        "image_source_page_url": "source page the attribution points at",
        "near_duplicate_group": "near-duplicate group id, the split and dedup unit",
    }
    return meanings[name]
