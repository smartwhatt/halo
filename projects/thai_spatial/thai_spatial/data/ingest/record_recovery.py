"""Rebuild validated ImageRecords and QARecords from the frozen package's flat tables.

The freeze kept each record's provenance, license, geography and Thai relevance as flat columns and its
image bytes in an `image` struct; this module re-assembles the records, re-decodes every image and
refuses a row whose bytes disagree with its recorded hash, dimensions or format. Fields the freeze did
not export are reconstructed only as documented in `RECONSTRUCTION`; a license decision the committed
policy no longer reproduces stops the ingest instead of being guessed.
"""

from __future__ import annotations

import functools
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thai_spatial.data.collectors.license import LicensePolicy, load_license_policy, parse_license_text
from thai_spatial.data.export.frozen_qa import qa_record as frozen_qa_record
from thai_spatial.data.export.frozen_qa import question_view
from thai_spatial.data.filtering.validation import ImageValidationConfig, validate_image_bytes
from thai_spatial.schemas import (
    Attribution,
    ContentInfo,
    Domain,
    GeoInfo,
    ImageRecord,
    ImageSource,
    LicenseDecision,
    LicenseInfo,
    Provenance,
    QARecord,
    SchemaError,
    ThaiRelevance,
    ValidationStatus,
    VerificationMethod,
    VerificationStatus,
    image_id_from_sha256,
    write_jsonl,
)

from .errors import IngestError
from .frozen_package import (
    SPLIT_NAMES,
    FrozenDatasetConfig,
    audit_table_path,
    image_shard_paths,
    iter_row_batches,
    qa_table_path,
    read_rows,
)
from .manifests import code_revision, file_entry, write_manifest

#: Canonical storage suffix per decoded image format; storage paths are content-addressed by sha256.
IMAGE_FORMAT_SUFFIX: dict[str, str] = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "GIF": ".gif",
    "BMP": ".bmp",
    "TIFF": ".tiff",
}

#: The stored original name's suffix -> the format it must decode to.
SUFFIX_TO_FORMAT: dict[str, str] = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
    ".gif": "GIF",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}

#: Ingestion decodes and hashes every image; the collection-time admission thresholds already held.
FROZEN_IMAGE_VALIDATION = ImageValidationConfig(
    min_width=1,
    min_height=1,
    min_bytes=1,
    max_bytes=64 * 1024 * 1024,
    max_pixels=200_000_000,
    allowed_formats=("JPEG", "PNG", "WEBP", "GIF", "BMP", "TIFF"),
    min_aspect_ratio=0.0,
    max_aspect_ratio=1_000.0,
)

#: Collector source -> how it verified the license claim; every other frozen source used its own API.
SOURCE_VERIFICATION_METHOD: dict[ImageSource, VerificationMethod] = {
    ImageSource.OPENVERSE: VerificationMethod.AGGREGATOR,
    ImageSource.DOLLAR_STREET: VerificationMethod.MANUAL,
}

#: What the freeze did not export, and how the rebuild handles it; carried into the ingest manifest.
RECONSTRUCTION = {
    "license_verified_at": "provenance.retrieved_at; the freeze exported no license-verification timestamp",
    "license_decision_reason": "re-derived by the committed license policy, which must reproduce the decision",
    "license_raw_claim": "not exported; LicenseInfo.raw stays null",
    "thai_relevance.cultural_relevance": "not exported; rebuilt as false rather than guessed",
    "caption_description_tags": "not exported by the package; rebuilt as null/null/[]",
    "content_dhash_phash": "recomputed from the stored bytes during ingest validation",
    "reasoning_th": "the package carries no trace: null for train rows, the recorded program template for val/test",
    "image_format": "decoded from the bytes; a stored original name whose suffix disagrees is repaired and counted",
}

#: The frozen corpus admitted claims from collection profiles whose trusted-source lists differed.
TRUSTED_FROZEN_SOURCES = tuple(sorted(source.value for source in ImageSource))


@dataclass
class RecoveredRecords:
    """The validated records one package yields, plus the manifest describing how they were rebuilt."""

    images: list[ImageRecord]
    qa: list[QARecord]
    manifest: dict[str, Any]


def recover_records(
    config: FrozenDatasetConfig,
    package: str | Path,
    data_root: str | Path,
    *,
    dataset: Mapping[str, Any],
    config_hash: str,
) -> RecoveredRecords:
    """Rebuild every record, extract every image and write the record JSONL and ingest manifest.

    Refuses a package whose split rule leaks a near-duplicate group across train/val/test, whose
    re-decoded image disagrees with a recorded hash, dimension or format, or whose recorded license
    decision the committed policy no longer reproduces. Rows marked ineligible or refused by the
    recorded verifier are excluded and counted, never trained on; the audit table must stay disjoint.
    """
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise IngestError(f"data root {root} is not a directory; pass --data-root or create it first")
    records_dir = root / config.records
    images_dir = root / config.images_dir
    images, repairs = _recover_images(config, Path(package), root, images_dir, records_dir)
    image_by_id = {image.image_id: image for image in images}
    qa, excluded = _recover_qa(config, Path(package), image_by_id)
    write_jsonl(records_dir / "qa.jsonl", qa)
    _verify_split_rule(images, qa)
    _verify_counts(config, images, qa, excluded)
    manifest = _ingest_manifest(
        config, root, records_dir, dataset, config_hash, images, qa, excluded, repairs
    )
    write_manifest(root / config.manifests / "ingest_manifest.json", manifest)
    return RecoveredRecords(images=images, qa=qa, manifest=manifest)


def image_record_from_row(
    row: Mapping[str, Any],
    *,
    data_root: str | Path,
    images_dir: str,
    repairs: list[dict[str, Any]] | None = None,
) -> ImageRecord:
    """One validated ImageRecord from a flat package row, extracting its bytes to the storage path.

    ``repairs`` collects a record for every stored original name whose suffix disagrees with the
    decoded format: the bytes are authoritative, and the repair is reported instead of silently kept.
    """
    image_id = _required_text(row, "image_id")
    domain = _decode_enum(Domain, row.get("domain"), image_id, "domain")
    source = _decode_enum(ImageSource, row.get("source"), image_id, "source")
    provenance = _provenance(row, image_id)
    verification_method = SOURCE_VERIFICATION_METHOD.get(source, VerificationMethod.SOURCE_API)
    license_info = _license_info(row, image_id, source, verification_method, provenance.retrieved_at)
    content, repair = _content(row, image_id, Path(data_root), images_dir)
    if repair is not None and repairs is not None:
        repairs.append(repair)
    if image_id != image_id_from_sha256(content.sha256):
        raise IngestError(
            f"image row {image_id}: the record id is not the content-addressed id of sha256 {content.sha256}; "
            "the package's ids and bytes disagree"
        )
    record = ImageRecord(
        image_id=image_id,
        domain=domain,
        source=source,
        source_key=_required_text(row, "source_key", image_id),
        source_url=_required_text(row, "source_url", image_id),
        file_url=_required_text(row, "file_url", image_id),
        license=license_info,
        attribution=_attribution(row, image_id, license_info),
        content=content,
        provenance=provenance,
        geo=_geo(row, image_id),
        thai_relevance=_thai_relevance(row, image_id),
        categories=_strings(row.get("categories_json"), f"image {image_id} categories_json"),
        status=ValidationStatus.ACCEPTED,
        near_duplicate_group=_required_text(row, "near_duplicate_group", image_id),
    )
    record.validate()
    return record


def qa_record_from_row(row: Mapping[str, Any], *, image: ImageRecord) -> QARecord:
    """One validated QARecord from a flat package row and the image record it asks about."""
    split = str(row.get("split") or "")
    if split not in SPLIT_NAMES:
        raise IngestError(f"QA row {row.get('qa_id')!r} has split {split!r}, which is not a frozen package split")
    thai_label = image.thai_relevance.label if image.thai_relevance is not None else "unknown"
    try:
        view = question_view(row)
        if view["image_id"] != image.image_id:
            raise IngestError(f"QA row {view.get('qa_id')} names image {view['image_id']}, not {image.image_id}")
        return frozen_qa_record(view, image_domain=image.domain, image_thai_label=thai_label, split=split)
    except ValueError as exc:
        if isinstance(exc, IngestError):
            raise
        raise IngestError(f"QA row {row.get('qa_id')!r} cannot be rebuilt into a QARecord: {exc}") from exc


def is_trainable_question(row: Mapping[str, Any]) -> bool:
    """Whether a frozen QA row may train: it passed the answer contract and is eligible for training."""
    return bool(row.get("eligible_for_training")) and str(row.get("contract_status") or "") == "ok"


def _recover_images(
    config: FrozenDatasetConfig,
    package: Path,
    data_root: Path,
    images_dir: Path,
    records_dir: Path,
) -> tuple[list[ImageRecord], list[dict[str, Any]]]:
    """Rebuild every image record, extracting each image once, and write ``records/images.jsonl``.

    Returns the records and every stored-name repair the package needed, so the manifest can report it.
    """
    shards = image_shard_paths(package)
    if not shards:
        raise IngestError(f"{package} holds no image shards; the package is incomplete")
    seen: dict[str, ImageRecord] = {}
    repairs: list[dict[str, Any]] = []
    for shard in shards:
        for batch in iter_row_batches(shard, batch_size=25):
            for row in batch:
                record = image_record_from_row(
                    row, data_root=data_root, images_dir=config.images_dir, repairs=repairs
                )
                previous = seen.get(record.image_id)
                if previous is not None:
                    raise IngestError(
                        f"image {record.image_id} appears in both {previous.content.storage_path} and "
                        f"{record.content.storage_path}'s shard; the package repeats an image"
                    )
                seen[record.image_id] = record
    records = sorted(seen.values(), key=lambda image: image.image_id)
    write_jsonl(records_dir / "images.jsonl", records)
    return records, sorted(repairs, key=lambda repair: repair["image_id"])


def _recover_qa(
    config: FrozenDatasetConfig,
    package: Path,
    image_by_id: Mapping[str, ImageRecord],
) -> tuple[list[QARecord], dict[str, Any]]:
    """Rebuild every trainable question and count the excluded rows rather than silently dropping them."""
    excluded_ineligible: list[str] = []
    excluded_rejected: list[str] = []
    table_splits: Counter[str] = Counter()
    records: list[QARecord] = []
    for row in read_rows(qa_table_path(package)):
        qa_id = str(row.get("qa_id") or "")
        table_splits[str(row.get("split") or "")] += 1
        if not is_trainable_question(row):
            excluded_ineligible.append(qa_id)
            continue
        image = image_by_id.get(str(row.get("image_id")))
        if image is None:
            raise IngestError(f"QA row {qa_id} names image {row.get('image_id')!r}, absent from the image shards")
        record = qa_record_from_row(row, image=image)
        if record.verification.status is VerificationStatus.REJECTED:
            excluded_rejected.append(qa_id)
            continue
        records.append(record)
    records.sort(key=lambda record: record.qa_id)
    duplicates = [qa_id for qa_id, count in Counter(record.qa_id for record in records).items() if count > 1]
    if duplicates:
        raise IngestError(f"the QA table repeats question id(s) {sorted(duplicates)[:3]}")
    audit_ids = _audit_ids(package)
    leaked = sorted(set(record.qa_id for record in records) & audit_ids)
    if leaked:
        raise IngestError(f"audit-only question(s) {leaked[:3]} appear in the training QA table")
    excluded = {
        "ineligible": {"count": len(excluded_ineligible), "qa_ids": sorted(excluded_ineligible)},
        "verifier_rejected": {"count": len(excluded_rejected), "qa_ids": sorted(excluded_rejected)},
        "audit": {"count": len(audit_ids), "qa_ids": sorted(audit_ids)},
        "table_by_split": dict(sorted(table_splits.items())),
    }
    return records, excluded


def _audit_ids(package: Path) -> set[str]:
    """The ids of the audit-only rows that must never reach a training set."""
    return {str(row.get("qa_id") or "") for row in read_rows(audit_table_path(package))}


def _verify_split_rule(images: list[ImageRecord], qa: list[QARecord]) -> None:
    """Refuse a package whose near-duplicate group appears under more than one split."""
    image_group = {image.image_id: image.near_duplicate_group for image in images}
    group_splits: dict[str, set[str]] = {}
    for record in qa:
        group = image_group.get(record.image_id)
        if group is None:
            raise IngestError(f"QA row {record.qa_id} names image {record.image_id} with no near-duplicate group")
        group_splits.setdefault(group, set()).add(record.split)
    leaking = sorted(group for group, splits in group_splits.items() if len(splits) > 1)
    if leaking:
        raise IngestError(
            f"{len(leaking)} near-duplicate group(s) appear under more than one split, first {leaking[0]!r}; "
            "the package's split rule is broken"
        )


def _verify_counts(
    config: FrozenDatasetConfig,
    images: list[ImageRecord],
    qa: list[QARecord],
    excluded: Mapping[str, Any],
) -> None:
    """Cross-check the rebuilt record, split and audit counts against the config's expected counts."""
    if len(images) != config.images:
        raise IngestError(f"rebuilt {len(images)} images, the config expects {config.images}")
    table_rows = len(qa) + excluded["ineligible"]["count"] + excluded["verifier_rejected"]["count"]
    if table_rows != config.qa:
        raise IngestError(f"the QA table holds {table_rows} rows, the config expects {config.qa}")
    if excluded["table_by_split"] != dict(sorted(config.splits.items())):
        raise IngestError(
            f"the QA table split counts {excluded['table_by_split']} differ from the config's {config.splits}"
        )
    if excluded["audit"]["count"] != config.audit:
        raise IngestError(
            f"the audit table holds {excluded['audit']['count']} rows, the config expects {config.audit}"
        )


def _ingest_manifest(
    config: FrozenDatasetConfig,
    data_root: Path,
    records_dir: Path,
    dataset: Mapping[str, Any],
    config_hash: str,
    images: list[ImageRecord],
    qa: list[QARecord],
    excluded: Mapping[str, Any],
    repairs: list[dict[str, Any]],
) -> dict[str, Any]:
    """The sealed description of the records the ingest wrote and the counts needed to audit them."""
    image_domains = Counter(image.domain.value for image in images)
    image_sources = Counter(image.source.value for image in images)
    image_licenses = Counter(image.license.id for image in images)
    image_formats = Counter(image.content.format for image in images)
    with_qa = {record.image_id for record in qa}
    return {
        "manifest_version": 1,
        "dataset": dict(dataset),
        "config_hash": config_hash,
        "code": code_revision(),
        "counts": {
            "images": len(images),
            "images_with_qa": len(with_qa),
            "images_without_qa": len(images) - len(with_qa),
            "image_bytes": sum(image.content.bytes for image in images),
            "qa": len(qa),
            "qa_excluded": excluded["ineligible"]["count"] + excluded["verifier_rejected"]["count"],
            "qa_by_split": dict(sorted(Counter(record.split for record in qa).items())),
            "audit_rows": excluded["audit"]["count"],
        },
        "images": {
            "without_qa_ids": sorted(image.image_id for image in images if image.image_id not in with_qa),
            "by_domain": dict(sorted(image_domains.items())),
            "by_source": dict(sorted(image_sources.items())),
            "by_license": dict(sorted(image_licenses.items())),
            "by_format": dict(sorted(image_formats.items())),
            "storage_layout": f"{config.images_dir}/<sha256>.<ext>",
        },
        "qa": {
            "by_answer_type": dict(sorted(Counter(record.answer_symbolic.type.value for record in qa).items())),
            "by_task_type": dict(sorted(Counter(record.task_type.value for record in qa).items())),
            "by_band": dict(sorted(Counter(record.difficulty.band.value for record in qa).items())),
            "by_domain": dict(sorted(Counter(record.domain.value for record in qa).items())),
            "by_band_answer_type": _band_answer_type_counts(qa),
        },
        "excluded": dict(excluded),
        "repairs": {"image_format": {"count": len(repairs), "entries": repairs}},
        "reconstruction": dict(RECONSTRUCTION),
        "outputs": {
            "data_root": str(data_root),
            "records": [
                file_entry(records_dir / "images.jsonl", base=data_root),
                file_entry(records_dir / "qa.jsonl", base=data_root),
            ],
            "images_extracted": len(images),
        },
    }


def _band_answer_type_counts(qa: list[QARecord]) -> dict[str, int]:
    """Count rows per 'band/answer_type' pair, in sorted order."""
    counts = Counter(f"{record.difficulty.band.value}/{record.answer_symbolic.type.value}" for record in qa)
    return dict(sorted(counts.items()))


@functools.cache
def _license_policy(accept_aggregator_claim: bool) -> LicensePolicy:
    """The committed policy re-created as the frozen corpus ran it: share-alike opted in, sources trusted.

    The frozen partition merged collection profiles that each trusted their own source, so every
    source is trusted here; an aggregator-only claim follows the stance the package recorded for it.
    """
    base = load_license_policy()
    return LicensePolicy(
        allow_families=base.allow_families,
        opt_in_families=base.opt_in_families,
        accept_opt_in=True,
        aggregator_claims="opt_in" if accept_aggregator_claim else "reject",
        trusted_license_sources=TRUSTED_FROZEN_SOURCES,
    )


def _license_info(
    row: Mapping[str, Any],
    image_id: str,
    source: ImageSource,
    verification_method: VerificationMethod,
    verified_at: str,
) -> LicenseInfo:
    """Rebuild the license record and require the committed policy to reproduce the recorded decision."""
    claim = parse_license_text(_required_text(row, "license_id", image_id))
    if claim is None:
        raise IngestError(f"image {image_id}: license id {row.get('license_id')!r} is not a known license")
    recorded = _decode_enum(LicenseDecision, row.get("license_decision"), image_id, "license_decision")
    accept_aggregator = verification_method is VerificationMethod.AGGREGATOR
    policy = _license_policy(accept_aggregator)
    decision, reason = policy.classify(claim, source=source, verification_method=verification_method)
    if decision is not recorded:
        raise IngestError(
            f"image {image_id}: the committed policy classifies {claim.id} as {decision.value!r} ({reason}) but the "
            f"package recorded {recorded.value!r}; the corpus was admitted under a policy this checkout does not hold"
        )
    name = _optional_text(row.get("license_name")) or claim.name
    url = _optional_text(row.get("license_url")) or claim.url
    return LicenseInfo(
        id=claim.id,
        name=name,
        decision=recorded,
        decision_reason=reason,
        verified=recorded is not LicenseDecision.DENY,
        verification_method=verification_method,
        verified_at=verified_at,
        url=url,
        share_alike=claim.share_alike,
        attribution_required=True,
        commercial_ok=claim.commercial_ok,
        derivatives_ok=claim.derivatives_ok,
    )


def _attribution(row: Mapping[str, Any], image_id: str, license_info: LicenseInfo) -> Attribution:
    """Rebuild the attribution the dataset card must display; a blank line or page refuses."""
    text = _optional_text(row.get("attribution_text"))
    page = _optional_text(row.get("source_page_url")) or _optional_text(row.get("source_url"))
    if text is None or page is None:
        raise IngestError(f"image {image_id}: attribution text or source page is missing from the package")
    return Attribution(
        attribution_text=text,
        source_page_url=page,
        author=_optional_text(row.get("author")),
        credit=_optional_text(row.get("credit")),
        license_url=license_info.url,
    )


def _geo(row: Mapping[str, Any], image_id: str) -> GeoInfo | None:
    """Rebuild the geographic evidence; an all-null mapping means the record carried no geo block."""
    payload = _json_mapping(row.get("geo_json"), f"image {image_id} geo_json")
    values = {key: value for key, value in payload.items() if key != "schema_version"}
    if not any(value not in (None, "", [], {}) for value in values.values()):
        return None
    try:
        return GeoInfo.from_dict(payload)
    except SchemaError as exc:
        raise IngestError(f"image {image_id}: geo block is not a valid GeoInfo ({exc})") from exc


def _thai_relevance(row: Mapping[str, Any], image_id: str) -> ThaiRelevance | None:
    """Rebuild the Thai-relevance label and evidence; the unexported cultural flag stays false."""
    label = row.get("thai_label")
    if label is None:
        return None
    evidence = _strings(row.get("thai_evidence_json"), f"image {image_id} thai_evidence_json")
    payload = {"label": str(label), "evidence": evidence, "cultural_relevance": False}
    try:
        return ThaiRelevance.from_dict(payload)
    except SchemaError as exc:
        raise IngestError(f"image {image_id}: Thai relevance is not a valid ThaiRelevance ({exc})") from exc


def _provenance(row: Mapping[str, Any], image_id: str) -> Provenance:
    """Rebuild the recorded retrieval provenance exactly as the freeze wrote it."""
    payload = _json_mapping(row.get("provenance_json"), f"image {image_id} provenance_json")
    try:
        return Provenance.from_dict(payload)
    except SchemaError as exc:
        raise IngestError(f"image {image_id}: provenance is not a valid Provenance ({exc})") from exc


def _content(
    row: Mapping[str, Any], image_id: str, data_root: Path, images_dir: str
) -> tuple[ContentInfo, dict[str, Any] | None]:
    """Decode the stored bytes, verify them against the flat columns, and extract the image file."""
    payload = row.get("image")
    if not isinstance(payload, Mapping):
        raise IngestError(f"image {image_id}: the package row carries no encoded image struct")
    data = payload.get("bytes")
    if not isinstance(data, bytes):
        raise IngestError(f"image {image_id}: the encoded image struct carries no bytes")
    original = Path(str(payload.get("path") or ""))
    if not original.name:
        raise IngestError(f"image {image_id}: the encoded image struct carries no original path")
    validation = validate_image_bytes(data, FROZEN_IMAGE_VALIDATION)
    if not validation.ok or validation.image is None:
        details = "; ".join(f"{item.code}: {item.detail}" for item in validation.rejections)
        raise IngestError(f"image {image_id}: the stored bytes do not decode into a usable image ({details})")
    validated = validation.image
    recorded_sha = str(row.get("sha256") or "")
    if validated.sha256 != recorded_sha:
        raise IngestError(
            f"image {image_id}: the stored bytes hash to {validated.sha256}, the row records {recorded_sha}"
        )
    if (validated.width, validated.height) != (int(row["width"]), int(row["height"])):
        raise IngestError(
            f"image {image_id}: the stored bytes are {validated.width}x{validated.height}, the row records "
            f"{row['width']}x{row['height']}"
        )
    suffix = IMAGE_FORMAT_SUFFIX.get(validated.image_format)
    if suffix is None:
        raise IngestError(f"image {image_id}: format {validated.image_format!r} has no canonical storage suffix")
    recorded_format = SUFFIX_TO_FORMAT.get(original.suffix.lower())
    repair = None
    if recorded_format != validated.image_format:
        repair = {
            "image_id": image_id,
            "original_name": original.name,
            "recorded_format": recorded_format,
            "decoded_format": validated.image_format,
        }
    storage_path = f"{images_dir}/{validated.sha256}{suffix}"
    _extract_image(data_root / storage_path, data)
    content = ContentInfo(
        sha256=validated.sha256,
        width=validated.width,
        height=validated.height,
        format=validated.image_format,
        bytes=validated.byte_size,
        storage_path=storage_path,
        dhash=validated.dhash,
        phash=validated.phash,
    )
    return content, repair


def _extract_image(target: Path, data: bytes) -> None:
    """Write one image file once, atomically; an existing file of the right size is the same content."""
    if target.is_file() and target.stat().st_size == len(data):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    temporary.write_bytes(data)
    temporary.replace(target)


def _decode_enum(enum_type: Any, value: Any, image_id: str, field: str) -> Any:
    """Decode one schema enum value, naming the image and field when it is unknown."""
    try:
        return enum_type(value)
    except ValueError as exc:
        allowed = [item.value for item in enum_type]
        raise IngestError(f"image {image_id}: {field} {value!r} is not one of {allowed}") from exc


def _required_text(row: Mapping[str, Any], name: str, image_id: str | None = None) -> str:
    """Read a required non-empty string column, naming the image and column when it is missing."""
    value = row.get(name)
    if not isinstance(value, str) or not value.strip():
        where = f"image {image_id}: " if image_id else ""
        raise IngestError(f"{where}the package row is missing required text column {name!r}")
    return value.strip()


def _optional_text(value: Any) -> str | None:
    """A stripped string, or None for an absent, blank or non-string value."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _json_mapping(value: Any, where: str) -> dict[str, Any]:
    """Decode a JSON object column; an absent value is an empty mapping."""
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    try:
        decoded = json.loads(str(value))
    except json.JSONDecodeError as exc:
        raise IngestError(f"{where} is not valid JSON: {exc}") from exc
    if not isinstance(decoded, dict):
        raise IngestError(f"{where} must hold a JSON object")
    return decoded


def _strings(value: Any, where: str) -> list[str]:
    """Decode a JSON string list column; an absent value is an empty list."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError as exc:
            raise IngestError(f"{where} is not valid JSON: {exc}") from exc
    else:
        decoded = value
    if not isinstance(decoded, list) or any(not isinstance(item, str) for item in decoded):
        raise IngestError(f"{where} must hold a JSON list of strings")
    return list(decoded)
