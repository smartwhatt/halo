"""Image records: provenance, licensing, geographic evidence and stored content.

One record describes one stored image and survives the whole pipeline: the
collector writes it, validation fills in content hashes, annotation reads it and
export writes its path. Rendered images use the same record with
`domain="rendered"`, `source="rendered"` and exact geometry left to the scene
graph, so both pipelines join on `image_id`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from .codec import Record, SchemaError
from .version import IMAGE_SCHEMA_VERSION

_IMAGE_ID_RE = re.compile(r"^img_[0-9a-f]{16}$")


def image_id_from_sha256(sha256: str) -> str:
    """Derive the content-addressed stable image id from a file hash."""
    if not _SHA256_RE.fullmatch(sha256):
        raise SchemaError("image_id_from_sha256 needs 64 lowercase hex characters")
    return f"img_{sha256[:16]}"


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HASH64_RE = re.compile(r"^[0-9a-f]{16}$")
_ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$")


class Domain(StrEnum):
    """Which curriculum domain an image belongs to."""

    THAI_REAL = "thai_real"
    GENERAL_REAL = "general_real"
    RENDERED = "rendered"


class ImageSource(StrEnum):
    """Where an image came from. `manual` covers sidecar-provided local images."""

    WIKIMEDIA_COMMONS = "wikimedia_commons"
    FLICKR = "flickr"
    OPEN_IMAGES = "open_images"
    OPENVERSE = "openverse"
    YFCC = "yfcc"
    DOLLAR_STREET = "dollar_street"
    INATURALIST = "inaturalist"
    RENDERED = "rendered"
    MANUAL = "manual"


class LicenseDecision(StrEnum):
    """The allowlist outcome for one image's license."""

    ALLOW = "allow"
    OPT_IN = "opt_in"
    DENY = "deny"


class ValidationStatus(StrEnum):
    """Where an image sits in the collection state machine."""

    CANDIDATE = "candidate"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class VerificationMethod(StrEnum):
    """How a license claim was checked."""

    SOURCE_API = "source_api"
    AGGREGATOR = "aggregator"
    MANUAL = "manual"


@dataclass(kw_only=True)
class LicenseInfo(Record):
    """A canonical license plus the decision the allowlist policy reached."""

    id: str
    name: str
    decision: LicenseDecision
    decision_reason: str
    verified: bool
    verification_method: VerificationMethod
    verified_at: str
    schema_version: str = IMAGE_SCHEMA_VERSION
    url: str | None = None
    raw: str | None = None
    share_alike: bool = False
    attribution_required: bool = True
    commercial_ok: bool = True
    derivatives_ok: bool = True

    def validate(self) -> None:
        self.require_schema_version(IMAGE_SCHEMA_VERSION)
        if not self.id:
            raise SchemaError("LicenseInfo.id is empty")
        if self.decision is not LicenseDecision.DENY and not self.verified:
            raise SchemaError("LicenseInfo: an allowed license must be verified against the source")
        if self.decision is not LicenseDecision.DENY and not _ISO_UTC_RE.fullmatch(self.verified_at):
            raise SchemaError("LicenseInfo.verified_at must be an ISO-8601 UTC timestamp ending in Z")


@dataclass(kw_only=True)
class Attribution(Record):
    """The attribution an image's license requires, kept verbatim for the dataset card."""

    attribution_text: str
    source_page_url: str
    schema_version: str = IMAGE_SCHEMA_VERSION
    author: str | None = None
    credit: str | None = None
    license_url: str | None = None

    def validate(self) -> None:
        self.require_schema_version(IMAGE_SCHEMA_VERSION)
        if not self.attribution_text:
            raise SchemaError("Attribution.attribution_text is empty")
        if not self.source_page_url:
            raise SchemaError("Attribution.source_page_url is empty")


@dataclass(kw_only=True)
class GeoInfo(Record):
    """Geographic evidence. Coordinates are optional; `evidence` says where they came from."""

    schema_version: str = IMAGE_SCHEMA_VERSION
    country_code: str | None = None
    country: str | None = None
    region: str | None = None
    place_name: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    precision_m: float | None = None
    evidence: list[str] = field(default_factory=list)

    def validate(self) -> None:
        self.require_schema_version(IMAGE_SCHEMA_VERSION)
        if (self.latitude is None) != (self.longitude is None):
            raise SchemaError("GeoInfo: latitude and longitude must be set together or both absent")
        if self.latitude is not None and not -90.0 <= self.latitude <= 90.0:
            raise SchemaError("GeoInfo.latitude is outside [-90, 90]")
        if self.longitude is not None and not -180.0 <= self.longitude <= 180.0:
            raise SchemaError("GeoInfo.longitude is outside [-180, 180]")


@dataclass(kw_only=True)
class ThaiRelevance(Record):
    """Why an image counts as Thai. Geographic origin and cultural relevance are separate."""

    label: Literal["thai", "thai_context", "not_thai", "unknown"]
    schema_version: str = IMAGE_SCHEMA_VERSION
    cultural_relevance: bool = False
    evidence: list[str] = field(default_factory=list)

    def validate(self) -> None:
        self.require_schema_version(IMAGE_SCHEMA_VERSION)
        if self.label in ("thai", "thai_context") and not self.evidence:
            raise SchemaError("ThaiRelevance: a Thai label needs at least one evidence string")


@dataclass(kw_only=True)
class ContentInfo(Record):
    """The stored image file and the hashes used by exact and near-duplicate checks."""

    sha256: str
    width: int
    height: int
    format: str
    bytes: int
    storage_path: str
    schema_version: str = IMAGE_SCHEMA_VERSION
    dhash: str | None = None
    phash: str | None = None
    original_width: int | None = None
    original_height: int | None = None

    def validate(self) -> None:
        self.require_schema_version(IMAGE_SCHEMA_VERSION)
        if not _SHA256_RE.fullmatch(self.sha256):
            raise SchemaError("ContentInfo.sha256 must be 64 lowercase hex characters")
        if self.width <= 0 or self.height <= 0:
            raise SchemaError("ContentInfo width and height must be positive")
        if self.bytes <= 0:
            raise SchemaError("ContentInfo.bytes must be positive")
        if not self.storage_path:
            raise SchemaError("ContentInfo.storage_path is empty")
        if not self.format:
            raise SchemaError("ContentInfo.format is empty")
        for name in ("dhash", "phash"):
            value = getattr(self, name)
            if value is not None and not _HASH64_RE.fullmatch(value):
                raise SchemaError(f"ContentInfo.{name} must be 16 lowercase hex characters")


@dataclass(kw_only=True)
class Provenance(Record):
    """When, how and from which query the image was obtained."""

    retrieved_at: str
    pipeline_version: str
    config_hash: str
    schema_version: str = IMAGE_SCHEMA_VERSION
    source_query: str | None = None
    modifications: list[str] = field(default_factory=list)
    source_metadata: dict[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        self.require_schema_version(IMAGE_SCHEMA_VERSION)
        if not _ISO_UTC_RE.fullmatch(self.retrieved_at):
            raise SchemaError("Provenance.retrieved_at must be an ISO-8601 UTC timestamp ending in Z")
        if not self.pipeline_version:
            raise SchemaError("Provenance.pipeline_version is empty")
        if not self.config_hash:
            raise SchemaError("Provenance.config_hash is empty")


@dataclass(kw_only=True)
class Rejection(Record):
    """One reason an image left the collection state machine."""

    code: str
    schema_version: str = IMAGE_SCHEMA_VERSION
    detail: str = ""
    stage: Literal["discovery", "license", "download", "validation", "dedup", "review"] = "validation"

    def validate(self) -> None:
        self.require_schema_version(IMAGE_SCHEMA_VERSION)
        if not self.code:
            raise SchemaError("Rejection.code is empty")


@dataclass(kw_only=True)
class ReviewInfo(Record):
    """Human review state from the contact sheet."""

    schema_version: str = IMAGE_SCHEMA_VERSION
    status: Literal["pending", "approved", "flagged"] = "pending"
    notes: str = ""
    reviewer: str = ""
    reviewed_at: str = ""

    def validate(self) -> None:
        self.require_schema_version(IMAGE_SCHEMA_VERSION)
        if self.reviewed_at and not _ISO_UTC_RE.fullmatch(self.reviewed_at):
            raise SchemaError("ReviewInfo.reviewed_at must be an ISO-8601 UTC timestamp ending in Z")


@dataclass(kw_only=True)
class ImageRecord(Record):
    """One image of either pipeline: stable ID, provenance, license, content and status."""

    image_id: str
    domain: Domain
    source: ImageSource
    source_key: str
    source_url: str
    file_url: str
    license: LicenseInfo
    attribution: Attribution
    content: ContentInfo
    provenance: Provenance
    schema_version: str = IMAGE_SCHEMA_VERSION
    geo: GeoInfo | None = None
    thai_relevance: ThaiRelevance | None = None
    caption: str | None = None
    description: str | None = None
    tags: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    status: ValidationStatus = ValidationStatus.CANDIDATE
    rejections: list[Rejection] = field(default_factory=list)
    near_duplicate_group: str | None = None
    review: ReviewInfo | None = None

    def validate(self) -> None:
        self.require_schema_version(IMAGE_SCHEMA_VERSION)
        if not _IMAGE_ID_RE.fullmatch(self.image_id):
            raise SchemaError("ImageRecord.image_id must match 'img_' + 16 lowercase hex characters")
        if not self.source_key:
            raise SchemaError("ImageRecord.source_key is empty")
        if not self.source_url or not self.file_url:
            raise SchemaError("ImageRecord.source_url and file_url are required")
        if (self.domain is Domain.RENDERED) != (self.source is ImageSource.RENDERED):
            raise SchemaError("ImageRecord: domain rendered and source rendered must agree")
        if self.status is ValidationStatus.REJECTED and not self.rejections:
            raise SchemaError("ImageRecord: a rejected image names at least one rejection")
        if self.status is ValidationStatus.ACCEPTED and self.rejections:
            raise SchemaError("ImageRecord: an accepted image carries no rejection")
