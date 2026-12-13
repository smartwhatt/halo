"""YFCC100M Thai acquisition: license-allowlisted Flickr photos into a separate root.

The filtered YFCC Thailand metadata lists Flickr photos whose GPS falls inside
Thailand. This module turns its license-allowed rows into stored images under a
dedicated acquisition root: Flickr's medium `_b` rendition first (the recorded
original as fallback), Pillow validation, exact dedupe against the main collection
and within the run, verbatim attribution and Thai provenance evidence, and an
append-only resumable ledger. The main `data/images.jsonl` is read-only here, so
several acquisitions can run at once without racing on the collection pipeline.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
import urllib.parse
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ...paths import free_bytes
from ...schemas import (
    CollectionManifest,
    CollectionRejection,
    Domain,
    GeoInfo,
    ImageRecord,
    ImageSource,
    LicenseInfo,
    SchemaError,
    ThaiRelevance,
    VerificationMethod,
)
from ..filtering.validation import ImageValidationConfig, validate_image_bytes
from .base import SOURCE_DISPLAY_NAMES, CandidateImage, build_accepted_record
from .download import RETRYABLE_STATUS, DownloadConfig, DownloadError, HostRateLimiter, fetch_bytes
from .license import LicensePolicy, build_license_info, compose_attribution, utc_now
from .wikimedia import in_thailand

logger = logging.getLogger(__name__)

#: Source label stored in manifests, provenance and stats; records keep `ImageSource.YFCC`.
SOURCE_LABEL = "yfcc100m"
PIPELINE_VERSION = "yfcc100m-0.1.0"
DEFAULT_USER_AGENT = "thai-spatial-collector/0.1 (Halo Competition YFCC100M Thai acquisition; contact: smartwhatt)"

#: Families this acquisition admits. ShareAlike is admitted through the policy's opt-in
#: because the YFCC analysis counted BY-SA photos as allowed; NC/ND stay refused.
ALLOW_FAMILIES = ("cc0", "public-domain", "cc-by")
SHARE_ALIKE_FAMILIES = ("cc-by-sa",)

#: The YFCC100M dump is the recorded Flickr license for each photo, so its claim is
#: treated as authoritative for that photo rather than as third-party aggregator data.
TRUSTED_LICENSE_SOURCES = ("wikimedia_commons", "flickr", "yfcc")

REJECT_LICENSE_DENIED = "license_denied"
REJECT_DOWNLOAD = "download_failed"
REJECT_DUPLICATE_EXACT = "duplicate_exact"
REJECT_DUPLICATE_EXISTING = "duplicate_existing"
REJECT_BUDGET = "run_budget_exhausted"

_THAILAND_CUES = (
    "thailand",
    "thai",
    "bangkok",
    "krung thep",
    "chiang mai",
    "chiangmai",
    "phuket",
    "pattaya",
    "ayutthaya",
    "sukhothai",
    "khon kaen",
    "krabi",
    "hua hin",
    "kanchanaburi",
    "songkran",
    "muay thai",
    "tuk tuk",
    "tuktuk",
    "wat",
    "grand palace",
    "emerald buddha",
    "reclining buddha",
    "siam",
    "khaosan",
    "samui",
    "phi phi",
    "pattani",
    "hat yai",
    "nakhon",
    "doi suthep",
    "isaan",
    "isan",
    "chao phraya",
)
_THAI_CUE_RE = re.compile(r"\b(?:" + "|".join(re.escape(cue) for cue in _THAILAND_CUES) + r")\b", re.IGNORECASE)
_THAI_SCRIPT_RE = re.compile(r"[\u0e00-\u0e7f]")
_RENDITION_SUFFIX_RE = re.compile(r"_(?:b|z|c|n|m|s|q|t)\.(?:jpe?g|png)$", re.IGNORECASE)
_EXTENSIONS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}
_RETRYABLE_CODES = frozenset({"timeout", "connection", "too_slow", "empty_body"})
_SPACE_RE = re.compile(r"\s+")

Transport = Callable[[str], bytes]
Sleep = Callable[[float], None]
Clock = Callable[[], float]


def build_default_policy(*, accept_share_alike: bool = True) -> LicensePolicy:
    """The acquisition allowlist: CC0, public domain, CC BY and (opt-in) CC BY-SA."""
    return LicensePolicy(
        allow_families=ALLOW_FAMILIES,
        opt_in_families=SHARE_ALIKE_FAMILIES,
        accept_opt_in=accept_share_alike,
        aggregator_claims="reject",
        trusted_license_sources=TRUSTED_LICENSE_SOURCES,
    )


def rendition_urls(download_url: str) -> list[str]:
    """Candidate URLs for one recorded YFCC download URL, medium rendition first.

    YFCC100M stores the Flickr original. Flickr publishes a `_b` rendition (1024 px
    on the long side) beside it, so the medium URL is tried first and the recorded
    original stays as the fallback. A URL that already names a sized rendition is
    returned unchanged.
    """
    url = download_url.strip()
    if not url:
        return []
    path = url.split("?", 1)[0]
    suffix = Path(path).suffix
    if suffix.lower() not in (".jpg", ".jpeg", ".png") or _RENDITION_SUFFIX_RE.search(path):
        return [url]
    remainder = url[len(path) :]
    return [f"{path[: -len(suffix)]}_b{suffix}{remainder}", url]


def _clean_text(value: object) -> str:
    """Decode the CSV-era `+`/percent encoding and collapse whitespace."""
    if value is None:
        return ""
    text = urllib.parse.unquote_plus(str(value))
    return _SPACE_RE.sub(" ", text).strip()


def _tag_list(value: object) -> list[str]:
    text = _clean_text(value)
    if not text:
        return []
    return [tag.strip() for tag in text.split(",") if tag.strip()]


def _as_float(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if number == number else None


@dataclass(frozen=True, kw_only=True)
class YfccMetadataRow:
    """One normalized YFCC Thailand metadata row (license decision not yet applied)."""

    photo_id: str
    latitude: float
    longitude: float
    page_url: str
    download_url: str
    license_name: str = ""
    license_url: str = ""
    uid: str = ""
    nickname: str = ""
    accuracy: str = ""
    title: str = ""
    tags: str = ""
    date_taken: str = ""

    @classmethod
    def from_mapping(cls, record: Mapping[str, Any]) -> YfccMetadataRow | None:
        """Parse one metadata row, or None when a required field is missing or malformed."""
        for name in ("photo_id", "page_url", "download_url"):
            if not isinstance(record.get(name), str) or not record[name].strip():
                return None
        latitude = _as_float(record.get("latitude"))
        longitude = _as_float(record.get("longitude"))
        if latitude is None or longitude is None or not -90.0 <= latitude <= 90.0 or not -180.0 <= longitude <= 180.0:
            return None
        return cls(
            photo_id=str(record["photo_id"]).strip(),
            latitude=latitude,
            longitude=longitude,
            page_url=str(record["page_url"]).strip(),
            download_url=str(record["download_url"]).strip(),
            license_name=_clean_text(record.get("license_name")),
            license_url=_clean_text(record.get("license_url")),
            uid=_clean_text(record.get("uid")),
            nickname=_clean_text(record.get("nickname")),
            accuracy=str(record.get("accuracy") or "").strip(),
            title=_clean_text(record.get("title")),
            tags=_clean_text(record.get("tags")),
            date_taken=_clean_text(record.get("date_taken")),
        )


def _license_claim(row: YfccMetadataRow) -> str:
    """The recorded license URL is more precise than the display name, so prefer it."""
    return row.license_url or row.license_name


def _license_info(row: YfccMetadataRow, policy: LicensePolicy) -> LicenseInfo:
    return build_license_info(
        _license_claim(row),
        policy=policy,
        source=ImageSource.YFCC,
        verification_method=VerificationMethod.SOURCE_API,
    )


def _thai_evidence(row: YfccMetadataRow) -> tuple[list[str], list[str], bool]:
    """Return (evidence lines, matched place cues, Thai-script flag) for one row."""
    evidence = [
        f"GPS {row.latitude:.5f}, {row.longitude:.5f} inside Thailand bounds"
        + (f" (Flickr accuracy level {row.accuracy})" if row.accuracy else "")
    ]
    match_text = f"{row.title} {row.tags}"
    cues = sorted({match.group(0).lower() for match in _THAI_CUE_RE.finditer(match_text)})
    has_thai_script = bool(_THAI_SCRIPT_RE.search(match_text))
    if has_thai_script:
        evidence.append("Thai script in title or tags")
    if cues:
        evidence.append("Thai place cues in title or tags: " + ", ".join(cues[:8]))
    return evidence, cues, has_thai_script


def _candidate_from_row(row: YfccMetadataRow, policy: LicensePolicy) -> CandidateImage | None:
    license_info = _license_info(row, policy)
    if not policy.admits(license_info.decision):
        return None
    urls = rendition_urls(row.download_url)
    if not urls:
        return None
    evidence, cues, has_thai_script = _thai_evidence(row)
    author = row.nickname or row.uid or None
    tags = _tag_list(row.tags)
    categories = ["YFCC100M"]
    if row.license_name:
        categories.append(row.license_name)
    source_metadata = {
        "dataset": SOURCE_LABEL,
        "source_label": SOURCE_LABEL,
        "photo_id": row.photo_id,
        "flickr_page_url": row.page_url,
        "original_download_url": row.download_url,
        "preferred_rendition": "medium" if len(urls) > 1 else "original",
        "license_name": row.license_name,
        "license_url": row.license_url,
        "uid": row.uid,
        "nickname": row.nickname,
        "accuracy": row.accuracy,
        "date_taken": row.date_taken,
        "thai_cues": ",".join(cues),
        "thai_script": "true" if has_thai_script else "false",
    }
    return CandidateImage(
        domain=Domain.THAI_REAL,
        source=ImageSource.YFCC,
        source_key=row.photo_id,
        source_url=row.page_url,
        file_url=urls[0],
        fallback_file_urls=urls[1:],
        license=license_info,
        attribution=compose_attribution(
            author=author,
            credit="YFCC100M (Flickr Creative Commons subset)",
            license_info=license_info,
            source_url=row.page_url,
            source_name=SOURCE_DISPLAY_NAMES[ImageSource.YFCC],
        ),
        source_query=SOURCE_LABEL,
        caption=row.title or None,
        categories=categories,
        tags=tags,
        geo=GeoInfo(
            country_code="TH",
            latitude=row.latitude,
            longitude=row.longitude,
            evidence=[evidence[0]],
        ),
        thai_relevance=ThaiRelevance(
            label="thai",
            cultural_relevance=has_thai_script or bool(cues),
            evidence=evidence,
        ),
        source_metadata={key: value for key, value in source_metadata.items() if value},
    )


def _iter_metadata_rows(path: Path) -> Iterator[YfccMetadataRow]:
    """Stream parsed rows, skipping blank and malformed JSON lines."""
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                logger.warning("%s:%d: skipping malformed JSON line", path, line_number)
                continue
            if not isinstance(payload, Mapping):
                logger.warning("%s:%d: skipping non-object line", path, line_number)
                continue
            row = YfccMetadataRow.from_mapping(payload)
            if row is None:
                logger.warning("%s:%d: skipping row with missing or invalid required fields", path, line_number)
                continue
            yield row


@dataclass(frozen=True, kw_only=True)
class MetadataScan:
    """What the metadata file contains before any download is attempted."""

    rows: int
    malformed_rows: int
    outside_thailand_rows: int
    duplicate_photo_ids: int
    allowed_rows: int
    allowed_by_license: dict[str, int]
    excluded_by_license_name: dict[str, int]
    excluded_unknown_license: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "malformed_rows": self.malformed_rows,
            "outside_thailand_rows": self.outside_thailand_rows,
            "duplicate_photo_ids": self.duplicate_photo_ids,
            "allowed_rows": self.allowed_rows,
            "allowed_by_license": self.allowed_by_license,
            "excluded_by_license_name": self.excluded_by_license_name,
            "excluded_unknown_license": self.excluded_unknown_license,
        }


def scan_metadata(path: Path, policy: LicensePolicy) -> MetadataScan:
    """Count rows, license exclusions and allowlisted candidates in one metadata file."""
    rows = malformed_rows = outside_thailand_rows = duplicate_photo_ids = allowed_rows = 0
    excluded_unknown_license = 0
    allowed_by_license: Counter[str] = Counter()
    excluded_by_license_name: Counter[str] = Counter()
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            rows += 1
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                malformed_rows += 1
                continue
            row = YfccMetadataRow.from_mapping(payload) if isinstance(payload, Mapping) else None
            if row is None:
                malformed_rows += 1
                continue
            if not in_thailand(row.latitude, row.longitude):
                outside_thailand_rows += 1
                continue
            if row.photo_id in seen:
                duplicate_photo_ids += 1
                continue
            seen.add(row.photo_id)
            license_info = _license_info(row, policy)
            if policy.admits(license_info.decision):
                allowed_rows += 1
                allowed_by_license[license_info.id] += 1
            elif license_info.id == "unknown":
                excluded_unknown_license += 1
            else:
                excluded_by_license_name[license_info.name] += 1
    return MetadataScan(
        rows=rows,
        malformed_rows=malformed_rows,
        outside_thailand_rows=outside_thailand_rows,
        duplicate_photo_ids=duplicate_photo_ids,
        allowed_rows=allowed_rows,
        allowed_by_license=dict(sorted(allowed_by_license.items())),
        excluded_by_license_name=dict(sorted(excluded_by_license_name.items(), key=lambda item: (-item[1], item[0]))),
        excluded_unknown_license=excluded_unknown_license,
    )


def iter_candidates(path: Path, policy: LicensePolicy) -> Iterator[CandidateImage]:
    """Yield allowlisted candidates from the metadata file, one per Flickr photo id."""
    seen: set[str] = set()
    for row in _iter_metadata_rows(path):
        if not in_thailand(row.latitude, row.longitude) or row.photo_id in seen:
            continue
        seen.add(row.photo_id)
        candidate = _candidate_from_row(row, policy)
        if candidate is not None:
            yield candidate


def _normalise_url(url: str) -> str:
    return url.strip().rstrip("/")


@dataclass
class DedupeIndex:
    """Source keys, page URLs and content hashes already present in a collection root."""

    candidate_ids: set[str] = field(default_factory=set)
    source_urls: set[str] = field(default_factory=set)
    sha_to_image: dict[str, str] = field(default_factory=dict)

    def observe(self, record: ImageRecord) -> None:
        self.candidate_ids.add(f"{record.source.value}:{record.source_key}")
        normalised = _normalise_url(record.source_url)
        if normalised:
            self.source_urls.add(normalised)
        self.sha_to_image[record.content.sha256] = record.image_id

    def candidate_match(self, candidate: CandidateImage) -> str | None:
        """Return a human-readable duplicate reason when this candidate is already collected."""
        key = f"{candidate.source.value}:{candidate.source_key}"
        if key in self.candidate_ids:
            return f"source key {key} already collected"
        normalised = _normalise_url(candidate.source_url)
        if normalised and normalised in self.source_urls:
            return f"source URL {normalised} already collected"
        return None

    def sha_match(self, sha256: str) -> str | None:
        return self.sha_to_image.get(sha256)


def _iter_record_payloads(path: Path) -> Iterator[dict[str, Any]]:
    """Stream JSON objects from an append-only JSONL file, tolerating a malformed tail."""
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                logger.warning("%s:%d: skipping malformed JSON line", path, line_number)
                continue
            if isinstance(payload, dict):
                yield payload


def load_dedupe_index(
    paths: Sequence[Path],
    *,
    index: DedupeIndex | None = None,
) -> tuple[DedupeIndex, int]:
    """Load source keys, source URLs and sha256 hashes from existing image collections."""
    dedupe = index if index is not None else DedupeIndex()
    loaded = 0
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"dedupe source not found: {path}")
        for payload in _iter_record_payloads(path):
            try:
                record = ImageRecord.from_dict(payload)
            except (SchemaError, TypeError, ValueError) as error:
                logger.warning("%s: skipping unreadable image record (%s)", path, error)
                continue
            dedupe.observe(record)
            loaded += 1
    return dedupe, loaded


@dataclass(frozen=True, kw_only=True)
class YfccSettings:
    """One acquisition run's paths, fetch/validation limits and retry policy."""

    metadata_path: Path
    output_root: Path
    existing_images_path: Path | None = None
    concurrency: int = 12
    batch_size: int | None = None
    download: DownloadConfig = field(default_factory=lambda: DownloadConfig(user_agent=DEFAULT_USER_AGENT))
    validation: ImageValidationConfig = field(default_factory=ImageValidationConfig)
    policy: LicensePolicy = field(default_factory=build_default_policy)
    max_run_bytes: int = 64 * 1024**3
    min_free_bytes: int = 5 * 1024**3
    retry_passes: int = 2
    retry_delay_seconds: float = 20.0
    log_interval_seconds: float = 30.0
    limit: int | None = None
    source_label: str = SOURCE_LABEL

    def __post_init__(self) -> None:
        """Validate settings and resolve defaults."""
        if not self.source_label:
            raise ValueError("source_label must not be empty")
        if self.concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if self.batch_size is None:
            object.__setattr__(self, "batch_size", self.concurrency * 3)
        elif self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if self.limit is not None and self.limit < 1:
            raise ValueError("limit must be at least 1 when set")
        if self.retry_passes < 0:
            raise ValueError("retry_passes must be non-negative")
        if self.retry_delay_seconds < 0.0:
            raise ValueError("retry_delay_seconds must be non-negative")
        if self.log_interval_seconds <= 0.0:
            raise ValueError("log_interval_seconds must be positive")
        if self.max_run_bytes <= 0:
            raise ValueError("max_run_bytes must be positive")
        if self.min_free_bytes < 0:
            raise ValueError("min_free_bytes must be non-negative")
        if not self.metadata_path.is_file():
            raise FileNotFoundError(f"YFCC metadata file not found: {self.metadata_path}")
        if self.existing_images_path is not None and not self.existing_images_path.is_file():
            raise FileNotFoundError(f"existing collection not found: {self.existing_images_path}")


def _config_hash(settings: YfccSettings) -> str:
    payload = {
        "pipeline_version": PIPELINE_VERSION,
        "source_label": settings.source_label,
        "allowed_families": list(settings.policy.allow_families),
        "opt_in_families": list(settings.policy.opt_in_families),
        "accept_opt_in": settings.policy.accept_opt_in,
        "trusted_license_sources": list(settings.policy.trusted_license_sources),
        "allowed_formats": list(settings.validation.allowed_formats),
        "min_width": settings.validation.min_width,
        "min_height": settings.validation.min_height,
        "min_bytes": settings.validation.min_bytes,
        "max_bytes": settings.validation.max_bytes,
        "max_retries": settings.download.max_retries,
        "max_download_bytes": settings.download.max_bytes,
        "retry_passes": settings.retry_passes,
        "max_run_bytes": settings.max_run_bytes,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass
class _RunCounters:
    accepted: int = 0
    rejected: int = 0
    retryable: int = 0
    skipped_processed: int = 0
    skipped_existing: int = 0
    bytes_accepted: int = 0
    accepted_by_license: Counter[str] = field(default_factory=Counter)
    attempted_by_license: Counter[str] = field(default_factory=Counter)
    rejection_counts: Counter[str] = field(default_factory=Counter)
    accepted_with_thai_cues: int = 0
    accepted_with_thai_script: int = 0


@dataclass
class _FetchResult:
    candidate: CandidateImage
    url: str | None = None
    data: bytes | None = None
    error: DownloadError | None = None
    retryable: bool = False


def _is_retryable(error: DownloadError, *, retryable_status: frozenset[int] = RETRYABLE_STATUS) -> bool:
    code = error.code
    if code.startswith("http_"):
        try:
            return int(code.removeprefix("http_")) in retryable_status
        except ValueError:
            return False
    return code in _RETRYABLE_CODES


def _http_transport(config: DownloadConfig) -> Transport:
    """Build the real HTTP transport: project fetch with rate limits, retries and byte caps."""
    limiter = HostRateLimiter(config.min_host_interval_seconds)

    def fetch(url: str) -> bytes:
        return fetch_bytes(url, config, limiter)

    return fetch


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class _AcquisitionRunner:
    """One resumable acquisition pass over the YFCC Thailand metadata."""

    def __init__(
        self,
        settings: YfccSettings,
        *,
        transport: Transport,
        sleep: Sleep,
        clock: Clock,
    ) -> None:
        self.settings = settings
        self.transport = transport
        self.sleep = sleep
        self.clock = clock
        self.root = settings.output_root
        self.images_path = self.root / "images.jsonl"
        self.rejects_path = self.root / "rejects.jsonl"
        self.state_path = self.root / "state.json"
        self.stats_path = self.root / "stats.json"
        self.manifest_path = self.root / "manifest.json"
        self.config_hash = _config_hash(settings)
        self.run_id = f"{settings.source_label}-{utc_now().replace('-', '').replace(':', '')}"
        self.started_at = utc_now()
        self.started = clock()
        self.policy = settings.policy
        self.batch_size = settings.batch_size or settings.concurrency * 3
        self.scan: MetadataScan | None = None
        self.index = DedupeIndex()
        self.processed: set[str] = set()
        self._resume_accepted = 0
        self._resume_rejected = 0
        self._resume_bytes = 0
        self._accepted_license_counts: Counter[str] = Counter()
        self._rejection_counts: Counter[str] = Counter()
        self._rejection_stage_counts: Counter[str] = Counter()
        self._counters = _RunCounters()
        self._retry_pending: set[str] = set()
        self._stop_reason: str | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._last_log = 0.0
        self._existing_records_loaded = 0

    # -- persistence ------------------------------------------------------
    def _append_jsonl(self, path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _store_image(self, data: bytes, sha256: str, image_format: str) -> str:
        extension = _EXTENSIONS.get(image_format, "bin")
        relative = Path("images") / sha256[:2] / f"img_{sha256[:16]}.{extension}"
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".part")
        temporary.write_bytes(data)
        os.replace(temporary, target)
        return relative.as_posix()

    def _persist_rejection(self, candidate: CandidateImage, code: str, stage: str, detail: str) -> None:
        self.processed.add(candidate.source_key)
        self._append_jsonl(
            self.rejects_path,
            CollectionRejection(
                candidate_id=candidate.candidate_id,
                source=candidate.source.value,
                code=code,
                stage=stage,
                detail=detail,
                rejected_at=utc_now(),
            ).to_dict(),
        )
        self._counters.rejected += 1
        self._counters.rejection_counts[code] += 1
        self._rejection_counts[code] += 1
        self._rejection_stage_counts[stage] += 1

    def _persist_accepted(self, record: ImageRecord) -> None:
        self._append_jsonl(self.images_path, record.to_dict())
        self.index.observe(record)
        self.processed.add(record.source_key)
        self._counters.accepted += 1
        self._counters.bytes_accepted += record.content.bytes
        self._counters.accepted_by_license[record.license.id] += 1
        self._accepted_license_counts[record.license.id] += 1
        metadata = record.provenance.source_metadata
        if metadata.get("thai_script") == "true":
            self._counters.accepted_with_thai_script += 1
        if metadata.get("thai_cues"):
            self._counters.accepted_with_thai_cues += 1

    # -- resume -----------------------------------------------------------
    def _load_existing(self) -> None:
        """Rebuild processed ids, totals and dedupe state from this root and the main collection."""
        self.root.mkdir(parents=True, exist_ok=True)
        if self.images_path.is_file():
            for payload in _iter_record_payloads(self.images_path):
                try:
                    record = ImageRecord.from_dict(payload)
                except (SchemaError, TypeError, ValueError) as error:
                    logger.warning("%s: skipping unreadable record (%s)", self.images_path, error)
                    continue
                self.index.observe(record)
                self.processed.add(record.source_key)
                self._resume_accepted += 1
                self._resume_bytes += record.content.bytes
                self._accepted_license_counts[record.license.id] += 1
        if self.rejects_path.is_file():
            for payload in _iter_record_payloads(self.rejects_path):
                try:
                    rejection = CollectionRejection.from_dict(payload)
                except (SchemaError, TypeError, ValueError) as error:
                    logger.warning("%s: skipping unreadable rejection (%s)", self.rejects_path, error)
                    continue
                photo_id = rejection.candidate_id.split(":", 1)[-1]
                self.processed.add(photo_id)
                self._resume_rejected += 1
                self._rejection_counts[rejection.code] += 1
                self._rejection_stage_counts[rejection.stage] += 1
        if self.settings.existing_images_path is not None:
            self.index, self._existing_records_loaded = load_dedupe_index(
                [self.settings.existing_images_path], index=self.index
            )

    # -- fetching ---------------------------------------------------------
    def _fetch(self, candidate: CandidateImage) -> _FetchResult:
        errors: list[DownloadError] = []
        for url in (candidate.file_url, *candidate.fallback_file_urls):
            try:
                return _FetchResult(candidate, url=url, data=self.transport(url))
            except DownloadError as error:
                errors.append(error)
            except OSError as error:
                errors.append(DownloadError("connection", str(error)))
        if len(errors) == 1:
            error = errors[0]
        else:
            codes = ",".join(sorted({item.code for item in errors}))
            error = DownloadError(f"all_sources_failed[{codes}]", f"all {len(errors)} source URL(s) failed")
        return _FetchResult(candidate, error=error, retryable=any(_is_retryable(item) for item in errors))

    def _budget_allows(self, incoming: int) -> bool:
        total = self._resume_bytes + self._counters.bytes_accepted
        if total + incoming > self.settings.max_run_bytes:
            return False
        return free_bytes(self.root) - incoming >= self.settings.min_free_bytes

    # -- per-candidate processing ----------------------------------------
    def _note_attempt(self, candidate: CandidateImage) -> None:
        self._counters.attempted_by_license[candidate.license.id] += 1

    def _process_success(self, candidate: CandidateImage, url: str, data: bytes) -> None:
        validation = validate_image_bytes(data, self.settings.validation)
        if not validation.ok:
            for rejection in validation.rejections:
                self._persist_rejection(candidate, rejection.code, "validation", rejection.detail)
            return
        validated = validation.image
        assert validated is not None
        existing = self.index.sha_match(validated.sha256)
        if existing is not None:
            self._persist_rejection(candidate, REJECT_DUPLICATE_EXACT, "dedup", f"same bytes as image {existing}")
            return
        if not self._budget_allows(len(data)):
            self._persist_rejection(candidate, REJECT_BUDGET, "download", "run byte budget or disk headroom exhausted")
            self._stop_reason = "budget"
            return
        storage_path = self._store_image(data, validated.sha256, validated.image_format)
        rendition_used = "medium" if url == candidate.file_url and candidate.fallback_file_urls else "original"
        resolved = replace(candidate, file_url=url, fallback_file_urls=[])
        record = build_accepted_record(
            resolved,
            sha256=validated.sha256,
            width=validated.width,
            height=validated.height,
            image_format=validated.image_format,
            byte_size=validated.byte_size,
            storage_path=storage_path,
            retrieved_at=utc_now(),
            pipeline_version=PIPELINE_VERSION,
            config_hash=self.config_hash,
            dhash=validated.dhash,
            phash=validated.phash,
        )
        record.provenance.source_metadata["download_url"] = url
        record.provenance.source_metadata["rendition_used"] = rendition_used
        record.validate()
        self._persist_accepted(record)

    def _process_result(self, result: _FetchResult) -> None:
        candidate = result.candidate
        self._note_attempt(candidate)
        if result.error is not None:
            if result.retryable:
                self._retry_pending.add(candidate.source_key)
                self._counters.retryable += 1
                logger.debug("retryable fetch failure for %s: %s", candidate.source_key, result.error.detail)
                return
            self._persist_rejection(
                candidate,
                f"{REJECT_DOWNLOAD}:{result.error.code}",
                "download",
                result.error.detail,
            )
            return
        assert result.url is not None and result.data is not None
        self._process_success(candidate, result.url, result.data)

    def _process_batch(self, batch: list[CandidateImage]) -> None:
        if not batch:
            return
        assert self._executor is not None
        results = list(self._executor.map(self._fetch, batch))
        for result in sorted(results, key=lambda item: f"{item.candidate.source.value}:{item.candidate.source_key}"):
            if self._stop_reason is not None:
                return
            if self.settings.limit is not None and self._counters.accepted >= self.settings.limit:
                self._stop_reason = "limit"
                return
            self._process_result(result)
        self._checkpoint()

    # -- candidate iteration ---------------------------------------------
    def _iter_pending(self) -> Iterator[CandidateImage]:
        for candidate in iter_candidates(self.settings.metadata_path, self.policy):
            if candidate.source_key in self.processed:
                self._counters.skipped_processed += 1
                continue
            reason = self.index.candidate_match(candidate)
            if reason is not None:
                self._persist_rejection(candidate, REJECT_DUPLICATE_EXISTING, "dedup", reason)
                self._counters.skipped_existing += 1
                continue
            yield candidate

    def _iter_selected(self, photo_ids: set[str]) -> Iterator[CandidateImage]:
        for candidate in iter_candidates(self.settings.metadata_path, self.policy):
            if candidate.source_key in photo_ids and candidate.source_key not in self.processed:
                yield candidate

    def _consume(self, candidates: Iterator[CandidateImage]) -> None:
        batch: list[CandidateImage] = []
        for candidate in candidates:
            if self._stop_reason is not None:
                return
            batch.append(candidate)
            if len(batch) >= self.batch_size:
                self._process_batch(batch)
                batch = []
        if batch and self._stop_reason is None:
            self._process_batch(batch)

    # -- checkpoints ------------------------------------------------------
    def _totals(self) -> dict[str, int]:
        return {
            "accepted": self._resume_accepted + self._counters.accepted,
            "rejected": self._resume_rejected + self._counters.rejected,
            "bytes_accepted": self._resume_bytes + self._counters.bytes_accepted,
        }

    def _remaining(self) -> int | None:
        if self.scan is None:
            return None
        return max(0, self.scan.allowed_rows - len(self.processed))

    def _throughput(self) -> dict[str, Any]:
        elapsed = max(0.0, self.clock() - self.started)
        rate = self._counters.accepted / elapsed if elapsed > 0.0 else 0.0
        remaining = self._remaining()
        eta = round(remaining / rate, 1) if remaining is not None and rate > 0.0 else None
        return {
            "elapsed_seconds": round(elapsed, 1),
            "images_per_second": round(rate, 3),
            "eta_seconds": eta,
        }

    def _checkpoint(self) -> None:
        self._write_state("running")
        now = self.clock()
        if now - self._last_log >= self.settings.log_interval_seconds:
            self._last_log = now
            self._log_progress()

    def _log_progress(self) -> None:
        totals = self._totals()
        throughput = self._throughput()
        logger.info(
            "progress accepted=%d (total %d) rejected=%d retryable=%d remaining=%s rate=%.2f/s eta=%ss",
            self._counters.accepted,
            totals["accepted"],
            self._counters.rejected,
            self._counters.retryable,
            self._remaining(),
            throughput["images_per_second"],
            throughput["eta_seconds"],
        )

    def _state_payload(self, status: str) -> dict[str, Any]:
        totals = self._totals()
        counters = self._counters
        return {
            "state_version": 1,
            "source": self.settings.source_label,
            "run_id": self.run_id,
            "status": status,
            "started_at": self.started_at,
            "updated_at": utc_now(),
            "metadata_path": str(self.settings.metadata_path),
            "output_root": str(self.root),
            "counts": {
                "accepted_total": totals["accepted"],
                "accepted_this_run": counters.accepted,
                "rejected_total": totals["rejected"],
                "rejected_this_run": counters.rejected,
                "retryable_this_run": counters.retryable,
                "retryable_pending": len(self._retry_pending),
                "skipped_processed": counters.skipped_processed,
                "skipped_existing": counters.skipped_existing,
                "duplicate_metadata_ids": self.scan.duplicate_photo_ids if self.scan else 0,
            },
            "remaining_candidates": self._remaining(),
            "throughput": self._throughput(),
            "paths": {
                "images_jsonl": str(self.images_path),
                "rejects_jsonl": str(self.rejects_path),
                "stats_json": str(self.stats_path),
                "manifest_json": str(self.manifest_path),
            },
        }

    def _stats_payload(self, status: str) -> dict[str, Any]:
        totals = self._totals()
        counters = self._counters
        payload = self._state_payload(status)
        payload["pipeline_version"] = PIPELINE_VERSION
        payload["config_hash"] = self.config_hash
        payload["policy"] = {
            "allow_families": list(self.policy.allow_families),
            "opt_in_families": list(self.policy.opt_in_families),
            "accept_opt_in": self.policy.accept_opt_in,
            "trusted_license_sources": list(self.policy.trusted_license_sources),
        }
        payload["metadata"] = self.scan.to_dict() if self.scan else {}
        payload["acceptance"] = {
            "bytes_total": totals["bytes_accepted"],
            "by_license": dict(sorted(self._accepted_license_counts.items())),
            "unique_accepted": totals["accepted"],
            "with_thai_cues": counters.accepted_with_thai_cues,
            "with_thai_script": counters.accepted_with_thai_script,
            "attempted_by_license": dict(sorted(counters.attempted_by_license.items())),
        }
        payload["rejection_counts"] = dict(
            sorted(self._rejection_counts.items(), key=lambda item: (-item[1], item[0]))
        )
        payload["rejection_stages"] = dict(sorted(self._rejection_stage_counts.items()))
        payload["dedupe_index"] = {
            "existing_records_loaded": self._existing_records_loaded,
            "source_keys": len(self.index.candidate_ids),
            "source_urls": len(self.index.source_urls),
            "sha256": len(self.index.sha_to_image),
        }
        payload["limits"] = {
            "concurrency": self.settings.concurrency,
            "batch_size": self.settings.batch_size,
            "limit": self.settings.limit,
            "retry_passes": self.settings.retry_passes,
            "max_run_bytes": self.settings.max_run_bytes,
            "min_free_bytes": self.settings.min_free_bytes,
        }
        return payload

    def _manifest(self, status: str) -> CollectionManifest:
        totals = self._totals()
        counters = self._counters
        counts = {
            "metadata_rows": self.scan.rows if self.scan else 0,
            "allowed_candidates": self.scan.allowed_rows if self.scan else 0,
            "accepted": totals["accepted"],
            "rejected": totals["rejected"],
            "retryable_pending": len(self._retry_pending),
            "skipped_processed": counters.skipped_processed,
            "skipped_existing": counters.skipped_existing,
        }
        return CollectionManifest(
            run_id=self.run_id,
            source=self.settings.source_label,
            created_at=self.started_at,
            pipeline_version=PIPELINE_VERSION,
            config_hash=self.config_hash,
            query_plan=[str(self.settings.metadata_path)],
            counts=counts,
            bytes_accepted=totals["bytes_accepted"],
            license_counts=dict(sorted(self._accepted_license_counts.items())),
            rejection_counts=dict(sorted(self._rejection_counts.items())),
            duration_seconds=round(max(0.0, self.clock() - self.started), 3),
            outputs=[str(self.images_path), str(self.rejects_path), str(self.stats_path), str(self.root / "images")],
            errors=[f"status={status}"] if status in ("failed", "interrupted") else [],
        )

    def _write_state(self, status: str) -> None:
        state = self._state_payload(status)
        if status != "running" or self.scan is not None:
            _write_json_atomic(self.state_path, state)
        _write_json_atomic(self.stats_path, self._stats_payload(status))
        _write_json_atomic(self.manifest_path, self._manifest(status).to_dict())

    # -- run --------------------------------------------------------------
    def run(self) -> dict[str, Any]:
        """Run the acquisition to completion, a limit or a budget stop; return the stats payload."""
        status = "completed"
        try:
            self._load_existing()
            self.scan = scan_metadata(self.settings.metadata_path, self.policy)
            self._write_state("running")
            logger.info(
                "yfcc100m start run=%s metadata=%s output=%s allowed=%d already_done=%d dedupe_existing=%d",
                self.run_id,
                self.settings.metadata_path,
                self.root,
                self.scan.allowed_rows,
                len(self.processed),
                self._existing_records_loaded,
            )
            logger.info("metadata scan: %s", json.dumps(self.scan.to_dict(), sort_keys=True))
            self._last_log = self.clock()
            with ThreadPoolExecutor(max_workers=self.settings.concurrency) as executor:
                self._executor = executor
                self._consume(self._iter_pending())
                for attempt in range(1, self.settings.retry_passes + 1):
                    if self._stop_reason is not None or not self._retry_pending:
                        break
                    selected = set(self._retry_pending)
                    self._retry_pending.clear()
                    logger.info(
                        "retry pass %d/%d for %d transient failure(s); waiting %.1fs",
                        attempt,
                        self.settings.retry_passes,
                        len(selected),
                        self.settings.retry_delay_seconds,
                    )
                    self.sleep(self.settings.retry_delay_seconds)
                    self._consume(self._iter_selected(selected))
            self._executor = None
        except KeyboardInterrupt:
            status = "interrupted"
            raise
        except Exception:
            status = "failed"
            raise
        finally:
            if self._stop_reason == "limit":
                status = "limit_reached"
            elif self._stop_reason == "budget":
                status = "budget_exhausted"
            self._write_state(status)
            self._log_final(status)
        return self._stats_payload(status)

    def _log_final(self, status: str) -> None:
        totals = self._totals()
        counters = self._counters
        throughput = self._throughput()
        logger.info(
            "yfcc100m %s run=%s accepted=%d (%d this run) rejected=%d retryable_pending=%d "
            "bytes=%d elapsed=%.1fs rate=%.2f/s",
            status,
            self.run_id,
            totals["accepted"],
            counters.accepted,
            totals["rejected"],
            len(self._retry_pending),
            totals["bytes_accepted"],
            throughput["elapsed_seconds"],
            throughput["images_per_second"],
        )
        logger.info(
            "counts by license: accepted=%s rejected=%s",
            json.dumps(dict(sorted(self._accepted_license_counts.items())), sort_keys=True),
            json.dumps(
                dict(sorted(self._rejection_counts.items(), key=lambda item: (-item[1], item[0]))), sort_keys=True
            ),
        )


def run_acquisition(
    settings: YfccSettings,
    *,
    transport: Transport | None = None,
    sleep: Sleep = time.sleep,
    clock: Clock = time.monotonic,
) -> dict[str, Any]:
    """Run one resumable YFCC100M acquisition pass into `settings.output_root`.

    `transport` is the network seam: it maps an image URL to its bytes and raises
    `DownloadError` for fetching failures, so tests run fully offline. Returns the
    stats payload that is also written to `stats.json`.
    """
    runner = _AcquisitionRunner(
        settings,
        transport=transport if transport is not None else _http_transport(settings.download),
        sleep=sleep,
        clock=clock,
    )
    return runner.run()
