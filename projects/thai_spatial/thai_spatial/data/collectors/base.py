"""Source-adapter contract.

A collector adapter is metadata-first: it yields `CandidateImage` records from a
source's own API (page URL, direct file URL for a bounded-size rendition,
license evidence, attribution and geo/category context) without downloading
image bytes. The download manager owns bytes, validation, dedup and manifests,
so adding a source never touches that machinery.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, ClassVar

from ...config import ResolvedConfig
from ...schemas import (
    Attribution,
    ContentInfo,
    Domain,
    GeoInfo,
    ImageRecord,
    ImageSource,
    LicenseInfo,
    Provenance,
    ThaiRelevance,
    ValidationStatus,
)
from ...schemas.image import image_id_from_sha256
from .license import LicensePolicy

#: Human-readable source names used in attribution lines and the contact sheet.
SOURCE_DISPLAY_NAMES: dict[ImageSource, str] = {
    ImageSource.WIKIMEDIA_COMMONS: "Wikimedia Commons",
    ImageSource.FLICKR: "Flickr",
    ImageSource.OPEN_IMAGES: "Open Images",
    ImageSource.OPENVERSE: "Openverse",
    ImageSource.YFCC: "YFCC100M",
    ImageSource.DOLLAR_STREET: "Gapminder Dollar Street",
    ImageSource.INATURALIST: "iNaturalist",
    ImageSource.RENDERED: "rendered pipeline",
    ImageSource.MANUAL: "manual import",
}


@dataclass(kw_only=True)
class CandidateImage:
    """Metadata for one discovery result; no bytes have been downloaded yet."""

    domain: Domain
    source: ImageSource
    source_key: str
    source_url: str
    file_url: str
    license: LicenseInfo
    attribution: Attribution
    source_query: str = ""
    mime: str | None = None
    width: int | None = None
    height: int | None = None
    bytes: int | None = None
    caption: str | None = None
    description: str | None = None
    categories: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    geo: GeoInfo | None = None
    thai_relevance: ThaiRelevance | None = None
    source_metadata: dict[str, str] = field(default_factory=dict)
    #: URLs tried in order when `file_url` fails (a CDN mirror of the same image).
    fallback_file_urls: list[str] = field(default_factory=list)
    #: Optional detections from the source itself (for example Open Images boxes),
    #: written beside the stored image for the annotation pipeline's sidecar backend.
    annotations: list[dict[str, Any]] | None = None

    @property
    def candidate_id(self) -> str:
        """Stable identity before download: "<source>:<source key>"."""
        return f"{self.source.value}:{self.source_key}"


class SourceAdapter(ABC):
    """A source of license-verified image metadata."""

    name: ClassVar[ImageSource]

    @abstractmethod
    def iter_candidates(self, config: ResolvedConfig, policy: LicensePolicy) -> Iterator[CandidateImage]:
        """Yield candidates for the configured query plan.

        Implementations are resumable by the caller through `candidate_id`, so a
        repeated run may re-yield an already-seen candidate without harm.
        """


def build_accepted_record(
    candidate: CandidateImage,
    *,
    sha256: str,
    width: int,
    height: int,
    image_format: str,
    byte_size: int,
    storage_path: str,
    retrieved_at: str,
    pipeline_version: str,
    config_hash: str,
    dhash: str | None = None,
    phash: str | None = None,
    original_width: int | None = None,
    original_height: int | None = None,
    modifications: list[str] | None = None,
) -> ImageRecord:
    """Turn a downloaded, validated candidate into an accepted `ImageRecord`."""
    return ImageRecord(
        image_id=image_id_from_sha256(sha256),
        domain=candidate.domain,
        source=candidate.source,
        source_key=candidate.source_key,
        source_url=candidate.source_url,
        file_url=candidate.file_url,
        license=candidate.license,
        attribution=candidate.attribution,
        content=ContentInfo(
            sha256=sha256,
            dhash=dhash,
            phash=phash,
            width=width,
            height=height,
            format=image_format,
            bytes=byte_size,
            storage_path=storage_path,
            original_width=original_width,
            original_height=original_height,
        ),
        provenance=Provenance(
            retrieved_at=retrieved_at,
            pipeline_version=pipeline_version,
            config_hash=config_hash,
            source_query=candidate.source_query or None,
            modifications=modifications or [],
            source_metadata=candidate.source_metadata,
        ),
        geo=candidate.geo,
        thai_relevance=candidate.thai_relevance,
        caption=candidate.caption,
        description=candidate.description,
        tags=candidate.tags,
        categories=candidate.categories,
        status=ValidationStatus.ACCEPTED,
    )
