"""Rebuild the native ImageRecord and QARecord JSONL from the built unified dataset package.

The unified package stores every image once and every question with a typed symbolic answer; this
module re-assembles the project's native records, decodes each image and refuses a row whose bytes
disagree with the recorded hash or dimensions. What the unified contract does not carry is rebuilt
only as `RECONSTRUCTION` documents, and a row the native contract cannot represent stops the run.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image, UnidentifiedImageError

from thai_spatial.data.unified import contract
from thai_spatial.data.unified.corrections import SCHEMA_VERSION as CORRECTED_SCHEMA_VERSION
from thai_spatial.schemas import (
    AnswerType,
    Attribution,
    ContentInfo,
    Difficulty,
    DifficultyBand,
    Direction,
    Domain,
    GenerationInfo,
    GeoInfo,
    ImageRecord,
    ImageSource,
    LicenseDecision,
    LicenseInfo,
    Provenance,
    QARecord,
    ReferenceFrame,
    SymbolicAnswer,
    TaskType,
    ThaiRelevance,
    ValidationStatus,
    VerificationCheck,
    VerificationInfo,
    VerificationMethod,
    VerificationStatus,
    VerifierKind,
    image_id_from_sha256,
    load_record,
    write_jsonl,
)

#: Version of the record-recovery layout, written into the manifest and every rebuilt provenance.
RECOVERY_VERSION = "unified-recovery/1.0.0"

#: The unified package carries no build timestamp, so a fixed one keeps two recoveries byte-identical.
RECOVERY_TIMESTAMP = "2026-12-12T00:00:00Z"

#: Canonical storage suffix per decoded Pillow format; a format with no suffix cannot be stored.
IMAGE_FORMAT_SUFFIX: dict[str, str] = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}

#: Rows decoded per Parquet batch, so an image shard's bytes never all sit in memory.
IMAGE_BATCH_SIZE = 32
QA_BATCH_SIZE = 256

#: Image files and record tables are written below these names under the data root.
IMAGES_DIR_NAME = "images"
RECORDS_DIR_NAME = "records"

#: The rendered partition's published source, which is also its attribution page.
RENDERED_SOURCE_URL = "https://huggingface.co/datasets/Gal1leo2425/Thai-Spatial-3D"

_IMAGE_ID_RE = re.compile(r"^img_[0-9a-f]{16}$")
_ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$")

#: Unified task and answer shapes decode straight to the native enums; both rosters are identical.
_TASK_TYPES: dict[str, TaskType] = {value: TaskType(value) for value in contract.TASK_TYPES}
_ANSWER_TYPES: dict[str, AnswerType] = {value: AnswerType(value) for value in contract.ANSWER_TYPES}

#: The structural band names differ between the unified contract and the native enum.
_DIFFICULTY_BANDS: dict[str, DifficultyBand] = {
    "elementary": DifficultyBand.EASY,
    "intermediate": DifficultyBand.MEDIUM,
    "compositional": DifficultyBand.HARD,
}

#: Canonical score per structural band, used when the package records no structural_score.
_STRUCTURAL_SCORES: dict[str, float] = {"elementary": 0.25, "intermediate": 0.5, "compositional": 0.75}

#: How each unified reference frame maps; `none` has no native member and is refused.
_REFERENCE_FRAMES: dict[str, ReferenceFrame] = {
    "image_plane": ReferenceFrame.IMAGE,
    "scene_depth": ReferenceFrame.SCENE,
    "object": ReferenceFrame.OBJECT,
    "mixed": ReferenceFrame.IMAGE,
}

#: Real sources whose license claim a human or aggregator checked rather than the source API.
_SOURCE_VERIFICATION_METHOD: dict[ImageSource, VerificationMethod] = {
    ImageSource.OPENVERSE: VerificationMethod.AGGREGATOR,
    ImageSource.DOLLAR_STREET: VerificationMethod.MANUAL,
    ImageSource.MANUAL: VerificationMethod.MANUAL,
}

#: The QA columns the rebuild reads; the rest of the unified row has no native record field.
_QA_READ_COLUMNS: tuple[str, ...] = (
    "question_id",
    "image_id",
    "source",
    "domain",
    "split",
    "task_type",
    "answer_type",
    "reference_frame",
    "question_th",
    "answer_th",
    "answer_symbolic",
    "answer_entities_json",
    "reasoning_trace_th",
    "reasoning_program",
    "reasoning_program_text",
    "structural_difficulty",
    "structural_constraints",
    "structural_score",
    "ground_truth_method",
    "provenance_json",
    "source_metadata_json",
)

#: What the unified contract does not carry, and how the rebuild handles it; kept in the manifest.
RECONSTRUCTION: tuple[str, ...] = (
    "license.decision_reason: the package records the allowlist decision but not its reason; "
    "rebuilt as an empty string",
    "license.raw: not carried by the package; rebuilt as null",
    "license.verified_at: the row's source retrieved_at when it is ISO-8601 UTC, else the fixed "
    "recovery timestamp, because the package carries no build timestamp",
    "license.verification_method: rebuilt from the source family (manual for rendered and manually "
    "checked sources, aggregator for Openverse, source_api otherwise)",
    "image.source_url: the row's source_page_url, falling back to the frozen source_url when the page "
    "is absent; file_url falls back to it too",
    "image.caption_description_tags: not carried by the package; rebuilt as null, null and []",
    "image.thai_relevance: rebuilt from the recorded thai_label (unknown when absent) and thai_evidence, "
    "with cultural_relevance true when an evidence string names culture",
    "image.provenance.config_hash: sha256 of source_repo::source_revision::source_image_id, because the "
    "unified row keeps no native config hash",
    "qa.reasoning_th: the frozen real partition carries no Thai trace, so its train rows get null and its "
    "val/test rows the recorded program text; the native contract requires a trace on val/test",
    "qa.difficulty: rebuilt from the structural band and score, not empirical success; perceptual and "
    "linguistic are 0, and compositional is the band score only for the compositional band",
    "qa.reference_frame: mixed maps to the native image frame, which has no mixed member; per-part frames "
    "survive in the set answer's symbolic item ids",
    "qa.verification: the package publishes only admitted rows, so the record is marked verified with one "
    "source_accept check carrying the row's ground_truth_method",
    "qa.generation.created_at: the package carries no per-question creation time; rebuilt as the fixed "
    "recovery timestamp",
    "qa.template_id: the rendered question type for rendered rows, null otherwise",
    "qa.answer_symbolic: item labels fill symbolic_surfaces and the real partition's recorded "
    "symbolic_surfaces merge with them; the subject/reference labels rebuild required_objects and "
    "only their symbolic ids are lost",
    "qa.reference_object_id: not carried by the package, so an object reference frame cannot satisfy "
    "the native contract and stops the run instead of guessing an object",
    "qa.operations_skills_entities: reasoning_operations_json, spatial_skills_json and "
    "quality_tags_json have no native QARecord field; only the answer, its entities and program are kept",
    "image.split: the native ImageRecord has no split field; each question keeps its own split",
)


class RecoveryError(ValueError):
    """A unified package record cannot be rebuilt into the native records."""


@dataclass(frozen=True)
class RecoveredUnified:
    """What one recovery wrote: record counts, the manifest and the two output directories."""

    images: int
    qa: int
    images_by_source: dict[str, int]
    qa_by_source: dict[str, int]
    qa_by_split: dict[str, int]
    manifest: dict[str, Any]
    records_dir: Path
    images_dir: Path


def _sha256_file(path: Path) -> str:
    """SHA-256 of a file, streamed so a large image never has to fit in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_text(text: str) -> str:
    """SHA-256 of a UTF-8 string, used for the stable ids and config hashes."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _text(value: Any) -> str | None:
    """A stripped non-empty string, or None for an absent, blank or non-string value."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _content_text(value: Any, *, where: str) -> str:
    """A non-blank string returned verbatim; an absent value names the record and column."""
    if not isinstance(value, str) or not value.strip():
        raise RecoveryError(f"{where} is missing")
    return value


def _required_text(value: Any, *, where: str) -> str:
    """A stripped non-empty string; an absent or blank value names the record and column."""
    text = _text(value)
    if text is None:
        raise RecoveryError(f"{where} is missing")
    return text


def _json_object(value: Any, *, where: str) -> dict[str, Any]:
    """Decode a JSON-object column; a malformed or non-object value names the column."""
    if not isinstance(value, str):
        raise RecoveryError(f"{where} is not a JSON string")
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise RecoveryError(f"{where} is not valid JSON: {exc}") from exc
    if not isinstance(decoded, dict):
        raise RecoveryError(f"{where} must be a JSON object")
    return decoded


def _table_paths(package: Path, directory: str, what: str) -> list[Path]:
    """The package's Parquet shards under one table directory, in file-name order."""
    paths = sorted((package / directory).glob("*.parquet"))
    if not paths:
        raise RecoveryError(f"{package} holds no {what} table under {directory}/*.parquet")
    return paths


def _iter_batches(
    path: Path,
    *,
    required_columns: tuple[str, ...],
    batch_size: int,
    columns: list[str] | None = None,
) -> Iterator[list[dict[str, Any]]]:
    """Stream one Parquet table in row batches, refusing a table missing a contract column."""
    parquet = pq.ParquetFile(path)
    names = set(parquet.schema_arrow.names)
    missing = [column for column in required_columns if column not in names]
    if missing:
        raise RecoveryError(f"{path} is missing contract column(s) {missing}")
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
        yield batch.to_pylist()


def _read_package_metadata(package: Path) -> dict[str, Any]:
    """The package's dataset and schema versions and pinned source repositories and revisions."""
    path = package / "metadata" / "manifest.json"
    if not path.is_file():
        raise RecoveryError(f"{package} holds no metadata/manifest.json; the package is incomplete")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RecoveryError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise RecoveryError(f"{path} must hold a JSON object")
    schema_version = _required_text(payload.get("schema_version"), where=f"{path}: schema_version")
    if schema_version not in (contract.UNIFIED_SCHEMA_VERSION, CORRECTED_SCHEMA_VERSION):
        raise RecoveryError(
            f"{path}: schema_version {schema_version!r} is not the unified contract this recovery "
            f"implements ({contract.UNIFIED_SCHEMA_VERSION!r} or the corrected {CORRECTED_SCHEMA_VERSION!r})"
        )
    sources = payload.get("sources")
    if not isinstance(sources, Mapping):
        raise RecoveryError(f"{path}: sources is not a JSON object")
    pinned: dict[str, dict[str, str]] = {}
    for source in contract.SOURCES:
        block = sources.get(source)
        if not isinstance(block, Mapping):
            raise RecoveryError(f"{path}: sources has no {source!r} block")
        pinned[source] = {
            "repo": _required_text(block.get("repo"), where=f"{path}: sources.{source}.repo"),
            "revision": _required_text(block.get("revision"), where=f"{path}: sources.{source}.revision"),
        }
    return {
        "dataset_version": _required_text(payload.get("dataset_version"), where=f"{path}: dataset_version"),
        "schema_version": schema_version,
        "sources": pinned,
    }


def _stable_timestamp(provenance: Mapping[str, Any]) -> str:
    """The row's source retrieval time when it is ISO-8601 UTC, else the fixed recovery timestamp."""
    retrieved_at = provenance.get("retrieved_at")
    if isinstance(retrieved_at, str) and _ISO_UTC_RE.fullmatch(retrieved_at):
        return retrieved_at
    return RECOVERY_TIMESTAMP


def _license_verification_method(source: ImageSource) -> VerificationMethod:
    """How the license claim was verified, reconstructed from the source family."""
    if source is ImageSource.RENDERED:
        return VerificationMethod.MANUAL
    return _SOURCE_VERIFICATION_METHOD.get(source, VerificationMethod.SOURCE_API)


def _string_list(value: Any, *, where: str) -> list[str]:
    """A decoded JSON list of strings; an absent value is an empty list."""
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise RecoveryError(f"{where} must hold a JSON list of strings")
    return list(value)


def _geo_info(value: Any, *, where: str) -> GeoInfo | None:
    """Rebuild the geographic evidence from the recorded block; an all-null block means none."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise RecoveryError(f"{where} must hold a JSON object")
    evidence = _string_list(value.get("evidence"), where=f"{where}.evidence")
    fields: dict[str, Any] = {
        "country_code": _text(value.get("country_code")),
        "country": _text(value.get("country")),
        "region": _text(value.get("region")),
        "place_name": _text(value.get("place_name")),
        "latitude": value.get("latitude"),
        "longitude": value.get("longitude"),
        "precision_m": value.get("precision_m"),
        "evidence": evidence,
    }
    if not any(item is not None for name, item in fields.items() if name != "evidence") and not evidence:
        return None
    return GeoInfo(**fields)


def _thai_relevance(metadata: Mapping[str, Any], *, where: str) -> ThaiRelevance:
    """Rebuild the Thai-relevance label and evidence the record was admitted with."""
    evidence = _string_list(metadata.get("thai_evidence"), where=f"{where}: thai_evidence")
    label = _text(metadata.get("thai_label")) or "unknown"
    if label not in ("thai", "thai_context", "not_thai", "unknown"):
        raise RecoveryError(f"{where}: thai_label {label!r} is not a Thai-relevance label")
    cultural_relevance = any("cultural" in item.lower() for item in evidence)
    return ThaiRelevance(label=label, cultural_relevance=cultural_relevance, evidence=evidence)


def _decode_image(payload: bytes, *, where: str) -> tuple[int, int, str]:
    """Decode an encoded image's dimensions and format; unreadable bytes name the image."""
    try:
        with Image.open(io.BytesIO(payload)) as image:
            return image.width, image.height, image.format or ""
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise RecoveryError(f"{where}: the encoded bytes do not decode: {exc}") from exc


def _extract_image(target: Path, payload: bytes, *, digest: str, where: str) -> None:
    """Write one image file once; an existing file of different content stops the run."""
    if target.is_file():
        existing = _sha256_file(target)
        if existing == digest:
            return
        raise RecoveryError(
            f"{where}: {target} already holds sha256 {existing}, but the row records {digest}"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    temporary.write_bytes(payload)
    temporary.replace(target)


def _recorded_surfaces(metadata: Mapping[str, Any], *, where: str) -> dict[str, list[str]]:
    """Decode the real partition's recorded symbolic surfaces, refusing a malformed mapping."""
    value = metadata.get("symbolic_surfaces")
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise RecoveryError(f"{where}: symbolic_surfaces is not a JSON object")
    surfaces: dict[str, list[str]] = {}
    for symbolic, forms in value.items():
        if not isinstance(symbolic, str) or not symbolic:
            raise RecoveryError(f"{where}: symbolic_surfaces names a non-string item")
        surfaces[symbolic] = _string_list(forms, where=f"{where}: symbolic_surfaces[{symbolic!r}]")
        if not surfaces[symbolic]:
            raise RecoveryError(f"{where}: symbolic_surfaces[{symbolic!r}] holds no surface forms")
    return surfaces


def _merged_surfaces(base: Mapping[str, list[str]], item_surfaces: Mapping[str, list[str]]) -> dict[str, list[str]]:
    """Merge recorded surfaces with the item labels, keeping recorded forms first and dropping duplicates."""
    merged = {symbolic: list(forms) for symbolic, forms in base.items()}
    for symbolic, forms in item_surfaces.items():
        surfaces = merged.setdefault(symbolic, [])
        for form in forms:
            if form not in surfaces:
                surfaces.append(form)
    return merged


def _symbolic_answer(
    row: Mapping[str, Any],
    answer: Mapping[str, Any],
    metadata: Mapping[str, Any],
    *,
    source: str,
    where: str,
) -> tuple[SymbolicAnswer, dict[str, list[str]]]:
    """Rebuild the typed symbolic answer and its per-item surface forms from the unified row."""
    answer_type = _required_text(row.get("answer_type"), where=f"{where}: answer_type")
    is_rendered = source == contract.SOURCE_RENDERED
    if answer_type == "direction":
        value = answer.get("value")
        try:
            direction = Direction(value)  # type: ignore[arg-type]
        except ValueError as exc:
            raise RecoveryError(f"{where}: direction value {value!r} is not a known direction") from exc
        return SymbolicAnswer(type=AnswerType.DIRECTION, value=direction), {}
    if answer_type == "boolean":
        return SymbolicAnswer(type=AnswerType.BOOLEAN, value=answer.get("value")), {}
    if answer_type == "count":
        return SymbolicAnswer(type=AnswerType.COUNT, value=answer.get("value")), {}
    if answer_type == "label":
        recorded = {} if is_rendered else _recorded_surfaces(metadata, where=where)
        answer_label = SymbolicAnswer(
            type=AnswerType.LABEL,
            value=answer.get("value"),
            label_th=answer.get("label_th"),
        )
        return answer_label, recorded
    items = answer.get("items")
    if not isinstance(items, list):
        raise RecoveryError(f"{where}: a {answer_type} answer carries no item list")
    item_surfaces = {
        str(item["symbolic"]): [str(item["label_th"])] for item in items if isinstance(item, Mapping)
    }
    base = {} if is_rendered else _recorded_surfaces(metadata, where=where)
    kind = AnswerType.ORDERED if answer_type == "ordered" else AnswerType.SET
    values = [str(item["symbolic"]) for item in items if isinstance(item, Mapping)]
    return SymbolicAnswer(type=kind, value=values), _merged_surfaces(base, item_surfaces)


def _difficulty(row: Mapping[str, Any], *, where: str) -> Difficulty:
    """Rebuild the difficulty axes from the structural band and score the package recorded."""
    band_value = _required_text(row.get("structural_difficulty"), where=f"{where}: structural_difficulty")
    band = _DIFFICULTY_BANDS.get(band_value)
    if band is None:
        raise RecoveryError(f"{where}: structural_difficulty {band_value!r} is not a contract band")
    score = row.get("structural_score")
    if score is None:
        overall = _STRUCTURAL_SCORES[band_value]
    elif isinstance(score, bool) or not isinstance(score, (int, float)):
        raise RecoveryError(f"{where}: structural_score {score!r} is not a number")
    else:
        overall = float(score)
    constraints = row.get("structural_constraints")
    if constraints is None:
        constraint_count = 0
    elif isinstance(constraints, bool) or not isinstance(constraints, int):
        raise RecoveryError(f"{where}: structural_constraints {constraints!r} is not an integer")
    else:
        constraint_count = constraints
    return Difficulty(
        band=band,
        overall=overall,
        compositional=overall if band is DifficultyBand.HARD else overall / 2.0,
        perceptual=0.0,
        linguistic=0.0,
        features={
            "structural_band": _STRUCTURAL_SCORES[band_value],
            "structural_constraints": float(constraint_count),
        },
    )


def _verification(row: Mapping[str, Any], *, source: str, where: str) -> VerificationInfo:
    """Rebuild the verifier's verdict; every published row passed its source's admission check."""
    ground_truth_method = _required_text(row.get("ground_truth_method"), where=f"{where}: ground_truth_method")
    verifier = VerifierKind.DETERMINISTIC if source == contract.SOURCE_RENDERED else VerifierKind.LLM
    return VerificationInfo(
        status=VerificationStatus.VERIFIED,
        verifier=verifier,
        checks=[VerificationCheck(name="source_accept", passed=True, detail=ground_truth_method)],
    )


def _generation(row: Mapping[str, Any], *, where: str) -> GenerationInfo:
    """Rebuild how the question was produced; the package publishes no per-question creation time."""
    provenance_json = row.get("provenance_json")
    if not isinstance(provenance_json, str) or not provenance_json.strip():
        raise RecoveryError(f"{where}: provenance_json is missing")
    return GenerationInfo(
        method="program_first",
        generator_version=RECOVERY_VERSION,
        created_at=RECOVERY_TIMESTAMP,
        config_hash=_sha256_text(provenance_json),
    )


def _require_valid_record[RecordT: Any](record: RecordT, *, label: str) -> RecordT:
    """Return the record after its own invariants and every nested record's invariants pass."""
    try:
        record.validate()
        load_record(type(record), record.to_dict())
    except (ValueError, TypeError) as exc:
        raise RecoveryError(f"{label}: rebuilt record does not validate: {exc}") from exc
    return record


def _image_record(
    row: Mapping[str, Any],
    *,
    data_root: Path,
    extract_images: bool,
    native_ids: dict[str, str],
) -> ImageRecord:
    """Rebuild one ImageRecord from one unified image row, decoding and extracting its payload."""
    unified_image_id = _required_text(row.get("image_id"), where="image row: image_id")
    where = f"image {unified_image_id}"
    source = _required_text(row.get("source"), where=f"{where}: source")
    if source not in contract.SOURCES:
        raise RecoveryError(f"{where}: source {source!r} is not a contract source")
    is_rendered = source == contract.SOURCE_RENDERED
    metadata = _json_object(row.get("source_metadata_json"), where=f"{where}: source_metadata_json")
    provenance = _json_object(row.get("provenance_json"), where=f"{where}: provenance_json")

    encoded = row.get("image")
    if not isinstance(encoded, Mapping):
        raise RecoveryError(f"{where}: the row carries no encoded image struct")
    payload = encoded.get("bytes")
    if not isinstance(payload, bytes) or not payload:
        raise RecoveryError(f"{where}: the encoded image struct carries no bytes")

    recorded_sha = _required_text(row.get("sha256"), where=f"{where}: sha256")
    digest = hashlib.sha256(payload).hexdigest()
    if digest != recorded_sha:
        raise RecoveryError(f"{where}: the bytes hash to {digest}, the row records {recorded_sha}")

    width, height, image_format = _decode_image(payload, where=where)
    recorded_width = row.get("width")
    recorded_height = row.get("height")
    if isinstance(recorded_width, bool) or not isinstance(recorded_width, int):
        raise RecoveryError(f"{where}: width {recorded_width!r} is not an integer")
    if isinstance(recorded_height, bool) or not isinstance(recorded_height, int):
        raise RecoveryError(f"{where}: height {recorded_height!r} is not an integer")
    if (width, height) != (recorded_width, recorded_height):
        raise RecoveryError(
            f"{where}: the bytes decode to {width}x{height}, the row records "
            f"{recorded_width}x{recorded_height}"
        )
    suffix = IMAGE_FORMAT_SUFFIX.get(image_format)
    if suffix is None:
        raise RecoveryError(f"{where}: decoded format {image_format!r} has no canonical storage suffix")

    source_image_id = _required_text(row.get("source_image_id"), where=f"{where}: source_image_id")
    if is_rendered or not _IMAGE_ID_RE.fullmatch(source_image_id):
        image_id = image_id_from_sha256(digest)
    else:
        image_id = source_image_id
    previous = native_ids.get(image_id)
    if previous is not None:
        raise RecoveryError(f"unified images {previous} and {unified_image_id} both map to native image id {image_id}")
    native_ids[image_id] = unified_image_id

    if is_rendered:
        source_key = f"sp3d:{source_image_id}"
        source_url = file_url = RENDERED_SOURCE_URL
        domain = Domain.RENDERED
        record_source = ImageSource.RENDERED
        categories: list[str] = []
        thai_relevance = None
    else:
        source_key = _required_text(metadata.get("source_key"), where=f"{where}: source_key")
        source_url = _required_text(
            _text(row.get("source_page_url")) or _text(metadata.get("source_url")),
            where=f"{where}: source_page_url",
        )
        file_url = _text(metadata.get("file_url")) or source_url
        domain_value = _required_text(row.get("domain"), where=f"{where}: domain")
        try:
            domain = Domain(domain_value)
        except ValueError as exc:
            raise RecoveryError(f"{where}: domain {domain_value!r} is not a native domain") from exc
        if domain is Domain.RENDERED:
            raise RecoveryError(f"{where}: the real source records the rendered domain")
        source_value = _required_text(metadata.get("source"), where=f"{where}: source_metadata source")
        try:
            record_source = ImageSource(source_value)
        except ValueError as exc:
            allowed = [member.value for member in ImageSource]
            raise RecoveryError(f"{where}: source {source_value!r} is not one of {allowed}") from exc
        categories = _string_list(metadata.get("categories"), where=f"{where}: categories")
        thai_relevance = _thai_relevance(metadata, where=where)

    retrieved_at = _stable_timestamp(provenance)
    license_id = _required_text(row.get("license_id"), where=f"{where}: license_id")
    decision_value = _required_text(row.get("license_decision"), where=f"{where}: license_decision")
    try:
        decision = LicenseDecision(decision_value)
    except ValueError as exc:
        allowed = [member.value for member in LicenseDecision]
        raise RecoveryError(f"{where}: license_decision {decision_value!r} is not one of {allowed}") from exc
    license_info = LicenseInfo(
        id=license_id,
        name=_required_text(row.get("license_name"), where=f"{where}: license_name"),
        decision=decision,
        decision_reason="",
        verified=True,
        verification_method=_license_verification_method(record_source),
        verified_at=retrieved_at,
        url=_text(row.get("license_url")),
        raw=None,
        share_alike="sa" in license_id.split("-"),
        attribution_required=True,
    )
    scene_group_id = _required_text(row.get("scene_group_id"), where=f"{where}: scene_group_id")
    prefix = f"{source}:"
    if not scene_group_id.startswith(prefix) or len(scene_group_id) == len(prefix):
        raise RecoveryError(f"{where}: scene_group_id {scene_group_id!r} lacks the {source} namespace")
    storage_path = f"{IMAGES_DIR_NAME}/{digest}{suffix}"
    if extract_images:
        _extract_image(data_root / storage_path, payload, digest=digest, where=where)
    source_repo = _required_text(provenance.get("source_repo"), where=f"{where}: provenance source_repo")
    source_revision = _required_text(provenance.get("source_revision"), where=f"{where}: provenance source_revision")
    provenance_image_id = _required_text(
        provenance.get("source_image_id"), where=f"{where}: provenance source_image_id"
    )
    record = ImageRecord(
        image_id=image_id,
        domain=domain,
        source=record_source,
        source_key=source_key,
        source_url=source_url,
        file_url=file_url,
        license=license_info,
        attribution=Attribution(
            attribution_text=_text(row.get("attribution_text")) or "",
            source_page_url=_text(row.get("source_page_url")) or "",
            author=_text(row.get("author")),
            credit=_text(row.get("credit")),
            license_url=_text(row.get("license_url")),
        ),
        content=ContentInfo(
            sha256=digest,
            width=width,
            height=height,
            format=image_format,
            bytes=len(payload),
            storage_path=storage_path,
            dhash=_text(row.get("dhash")),
            original_width=None,
            original_height=None,
        ),
        provenance=Provenance(
            retrieved_at=retrieved_at,
            pipeline_version=RECOVERY_VERSION,
            config_hash=_sha256_text("::".join((source_repo, source_revision, provenance_image_id))),
            source_metadata={
                "source_repo": source_repo,
                "source_revision": source_revision,
                "source_image_id": provenance_image_id,
            },
        ),
        geo=_geo_info(metadata.get("geo"), where=f"{where}: geo") if not is_rendered else None,
        thai_relevance=thai_relevance,
        tags=[],
        categories=categories,
        status=ValidationStatus.ACCEPTED,
        rejections=[],
        near_duplicate_group=scene_group_id[len(prefix) :],
        review=None,
    )
    return _require_valid_record(record, label=where)


def _qa_id(unified_question_id: str) -> str:
    """The native question id: 'qa_' plus the first 16 hex characters of the unified question id's hash."""
    return f"qa_{_sha256_text(unified_question_id)[:16]}"


def _required_objects(row: Mapping[str, Any], *, where: str) -> list[str]:
    """The subject and reference Thai labels the row's answer entities name, in role order.

    The native relation comparators read the pair from ``required_objects``; dropping the unified
    row's entities disabled the entity role check and left every multi-hop answer unscoreable.
    """
    raw = row.get("answer_entities_json")
    if raw is None:
        return []
    entities = _json_object(raw, where=f"{where}: answer_entities_json")
    labels: list[str] = []
    for role in ("subject", "reference"):
        entry = entities.get(role)
        if entry is None:
            continue
        if not isinstance(entry, Mapping):
            raise RecoveryError(f"{where}: answer_entities_json.{role} is not an object")
        label = entry.get("label_th")
        if not isinstance(label, str) or not label.strip():
            raise RecoveryError(f"{where}: answer_entities_json.{role} needs a non-empty label_th")
        labels.append(label.strip())
    return labels if len(labels) == 2 else []


def _qa_record(row: Mapping[str, Any], *, native_image_id: str) -> QARecord:
    """Rebuild one QARecord from one unified QA row and the native image id recovered for it."""
    unified_question_id = _required_text(row.get("question_id"), where="question row: question_id")
    where = f"question {unified_question_id}"
    source = _required_text(row.get("source"), where=f"{where}: source")
    if source not in contract.SOURCES:
        raise RecoveryError(f"{where}: source {source!r} is not a contract source")
    is_rendered = source == contract.SOURCE_RENDERED
    metadata = _json_object(row.get("source_metadata_json"), where=f"{where}: source_metadata_json")
    answer_value = row.get("answer_symbolic")
    answer = _json_object(answer_value, where=f"{where}: answer_symbolic")
    answer_type = _required_text(row.get("answer_type"), where=f"{where}: answer_type")
    if answer_type not in contract.ANSWER_TYPES:
        raise RecoveryError(f"{where}: answer_type {answer_type!r} is not a contract answer type")
    try:
        contract.validate_symbolic_answer(answer_type, answer)
    except contract.ContractError as exc:
        raise RecoveryError(f"{where}: answer_symbolic is not a valid {answer_type} answer ({exc})") from exc
    symbolic, surfaces = _symbolic_answer(row, answer, metadata, source=source, where=where)

    domain_value = _required_text(row.get("domain"), where=f"{where}: domain")
    try:
        domain = Domain(domain_value)
    except ValueError as exc:
        raise RecoveryError(f"{where}: domain {domain_value!r} is not a native domain") from exc
    if (domain is Domain.RENDERED) != is_rendered:
        raise RecoveryError(f"{where}: domain {domain.value!r} does not match source {source!r}")
    split = _required_text(row.get("split"), where=f"{where}: split")
    if split not in contract.SPLITS:
        raise RecoveryError(f"{where}: split {split!r} is not one of {contract.SPLITS}")
    try:
        task_type = _TASK_TYPES[_required_text(row.get("task_type"), where=f"{where}: task_type")]
    except KeyError as exc:
        raise RecoveryError(f"{where}: task_type {exc.args[0]!r} has no native TaskType") from exc
    reference_value = _required_text(row.get("reference_frame"), where=f"{where}: reference_frame")
    reference_frame = _REFERENCE_FRAMES.get(reference_value)
    if reference_frame is None:
        raise RecoveryError(f"{where}: reference_frame {reference_value!r} has no native mapping")
    if is_rendered:
        reasoning_th = _content_text(row.get("reasoning_trace_th"), where=f"{where}: reasoning_trace_th")
    elif split == "train":
        reasoning_th = None
    else:
        reasoning_th = _content_text(row.get("reasoning_program_text"), where=f"{where}: reasoning_program_text")
    program_text = _text(row.get("reasoning_program_text"))
    program_json = _text(row.get("reasoning_program"))
    program = program_text or program_json
    if program is None:
        raise RecoveryError(f"{where}: both reasoning_program_text and reasoning_program are empty")
    record = QARecord(
        qa_id=_qa_id(unified_question_id),
        image_id=native_image_id,
        domain=domain,
        split=split,
        question_th=_content_text(row.get("question_th"), where=f"{where}: question_th"),
        answer_th=_content_text(row.get("answer_th"), where=f"{where}: answer_th"),
        answer_symbolic=symbolic,
        program=program,
        task_type=task_type,
        difficulty=_difficulty(row, where=where),
        reference_frame=reference_frame,
        verification=_verification(row, source=source, where=where),
        generation=_generation(row, where=where),
        reasoning_th=reasoning_th,
        answer_aliases_th=[],
        symbolic_surfaces=surfaces,
        required_objects=_required_objects(row, where=where),
        reference_object_id=None,
        template_id=_text(metadata.get("question_type")) if is_rendered else None,
        vlm=None,
    )
    return _require_valid_record(record, label=where)


def _recover_images(
    package: Path, data_root: Path, *, extract_images: bool
) -> tuple[list[ImageRecord], dict[str, str], dict[str, int]]:
    """Rebuild every image record, writing ``records/images.jsonl`` and returning the id mapping."""
    native_ids: dict[str, str] = {}
    records: list[ImageRecord] = []
    counted_by_source: Counter[str] = Counter()
    for shard in _table_paths(package, "images", "image"):
        for batch in _iter_batches(shard, required_columns=contract.IMAGE_COLUMNS, batch_size=IMAGE_BATCH_SIZE):
            for row in batch:
                records.append(
                    _image_record(
                        row,
                        data_root=data_root,
                        extract_images=extract_images,
                        native_ids=native_ids,
                    )
                )
                counted_by_source[_required_text(row.get("source"), where="image row: source")] += 1
    records.sort(key=lambda record: record.image_id)
    write_jsonl(data_root / RECORDS_DIR_NAME / "images.jsonl", records)
    native_by_unified = {unified: native for native, unified in native_ids.items()}
    return records, native_by_unified, dict(sorted(counted_by_source.items()))


def _select_qa_ids(package: Path, limit_qa: int) -> set[str]:
    """The first ``limit_qa`` native question ids in sorted order, so a limited run is deterministic."""
    ids: set[str] = set()
    for table in _table_paths(package, "qa", "QA"):
        batches = _iter_batches(
            table,
            required_columns=contract.QA_COLUMNS,
            batch_size=QA_BATCH_SIZE,
            columns=["question_id"],
        )
        for batch in batches:
            for row in batch:
                question_id = _required_text(row.get("question_id"), where=f"{table}: question_id")
                ids.add(_qa_id(question_id))
    return set(sorted(ids)[:limit_qa])


def _recover_qa(
    package: Path,
    data_root: Path,
    *,
    native_by_unified: Mapping[str, str],
    selected_qa_ids: set[str] | None,
) -> tuple[list[QARecord], int, dict[str, int]]:
    """Rebuild the selected QA records whose image was recovered, writing ``records/qa.jsonl``."""
    records: list[QARecord] = []
    question_by_qa_id: dict[str, str] = {}
    counted_by_source: Counter[str] = Counter()
    skipped = 0
    for table in _table_paths(package, "qa", "QA"):
        batches = _iter_batches(
            table,
            required_columns=contract.QA_COLUMNS,
            batch_size=QA_BATCH_SIZE,
            columns=list(_QA_READ_COLUMNS),
        )
        for batch in batches:
            for row in batch:
                question_id = _required_text(row.get("question_id"), where=f"{table}: question_id")
                qa_id = _qa_id(question_id)
                if selected_qa_ids is not None and qa_id not in selected_qa_ids:
                    continue
                unified_image_id = _required_text(row.get("image_id"), where=f"question {question_id}: image_id")
                native_image_id = native_by_unified.get(unified_image_id)
                if native_image_id is None:
                    skipped += 1
                    continue
                record = _qa_record(row, native_image_id=native_image_id)
                previous = question_by_qa_id.get(record.qa_id)
                if previous is not None:
                    raise RecoveryError(
                        f"questions {previous} and {question_id} both map to native qa id {record.qa_id}"
                    )
                question_by_qa_id[record.qa_id] = question_id
                counted_by_source[_required_text(row.get("source"), where=f"question {question_id}: source")] += 1
                records.append(record)
    records.sort(key=lambda record: record.qa_id)
    write_jsonl(data_root / RECORDS_DIR_NAME / "qa.jsonl", records)
    return records, skipped, dict(sorted(counted_by_source.items()))


def _file_entry(path: Path, *, base: Path, rows: int) -> dict[str, Any]:
    """One manifest file entry: its data-root-relative path, byte size, row count and SHA-256."""
    return {
        "path": path.resolve().relative_to(base.resolve()).as_posix(),
        "bytes": path.stat().st_size,
        "rows": rows,
        "sha256": _sha256_file(path),
    }


def _ids_sha256(ids: list[str]) -> str:
    """A stable hash over sorted native ids, so an audit can compare two recoveries."""
    return _sha256_text("\n".join(sorted(ids)))


def _build_manifest(
    *,
    package_metadata: Mapping[str, Any],
    data_root: Path,
    records_dir: Path,
    images: list[ImageRecord],
    qa: list[QARecord],
    images_by_source: Mapping[str, int],
    qa_by_source: Mapping[str, int],
    qa_skipped_missing_image: int,
    extract_images: bool,
    limit_qa: int | None,
) -> dict[str, Any]:
    """The sealed description of what one recovery wrote and how it was reconstructed."""
    return {
        "manifest_version": 1,
        "recovery_version": RECOVERY_VERSION,
        "package": {
            "dataset_version": package_metadata["dataset_version"],
            "schema_version": package_metadata["schema_version"],
        },
        "sources": dict(package_metadata["sources"]),
        "extract_images": extract_images,
        "limit_qa": limit_qa,
        "counts": {
            "images": len(images),
            "qa": len(qa),
            "images_by_source": dict(sorted(images_by_source.items())),
            "qa_by_source": dict(sorted(qa_by_source.items())),
            "qa_by_split": dict(sorted(Counter(record.split for record in qa).items())),
            "qa_skipped_missing_image": qa_skipped_missing_image,
        },
        "image_ids_sha256": _ids_sha256([image.image_id for image in images]),
        "qa_ids_sha256": _ids_sha256([record.qa_id for record in qa]),
        "records": [
            _file_entry(records_dir / "images.jsonl", base=data_root, rows=len(images)),
            _file_entry(records_dir / "qa.jsonl", base=data_root, rows=len(qa)),
        ],
        "reconstruction": list(RECONSTRUCTION),
    }


def _write_manifest(path: Path, payload: Mapping[str, Any]) -> None:
    """Write one deterministic JSON manifest (sorted keys, UTF-8, one trailing newline)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")


def recover_unified_records(
    package_dir: str | Path,
    data_root: str | Path,
    *,
    extract_images: bool = True,
    limit_qa: int | None = None,
) -> RecoveredUnified:
    """Rebuild the native records from one built unified package and write them under ``data_root``.

    Streams the image table without holding a shard's bytes in memory, then writes the QA records
    whose image was recovered. Refuses a package whose contract version, image bytes, image ids or
    rebuilt records disagree with what the native contract requires.
    """
    package = Path(package_dir).expanduser().resolve()
    root = Path(data_root).expanduser().resolve()
    if not package.is_dir():
        raise RecoveryError(f"unified package {package} is not a directory")
    if not root.is_dir():
        raise RecoveryError(f"data root {root} is not a directory; create it first")
    if limit_qa is not None and (isinstance(limit_qa, bool) or not isinstance(limit_qa, int) or limit_qa < 0):
        raise RecoveryError(f"limit_qa must be a non-negative integer, got {limit_qa!r}")
    package_metadata = _read_package_metadata(package)
    images, native_by_unified, images_by_source = _recover_images(package, root, extract_images=extract_images)
    selected_qa_ids = None if limit_qa is None else _select_qa_ids(package, limit_qa)
    records_dir = root / RECORDS_DIR_NAME
    qa, skipped, qa_by_source = _recover_qa(
        package,
        root,
        native_by_unified=native_by_unified,
        selected_qa_ids=selected_qa_ids,
    )
    manifest = _build_manifest(
        package_metadata=package_metadata,
        data_root=root,
        records_dir=records_dir,
        images=images,
        qa=qa,
        images_by_source=images_by_source,
        qa_by_source=qa_by_source,
        qa_skipped_missing_image=skipped,
        extract_images=extract_images,
        limit_qa=limit_qa,
    )
    _write_manifest(records_dir / "recovery.manifest.json", manifest)
    return RecoveredUnified(
        images=len(images),
        qa=len(qa),
        images_by_source=dict(sorted(images_by_source.items())),
        qa_by_source=dict(sorted(qa_by_source.items())),
        qa_by_split=dict(sorted(Counter(record.split for record in qa).items())),
        manifest=manifest,
        records_dir=records_dir,
        images_dir=root / IMAGES_DIR_NAME,
    )
