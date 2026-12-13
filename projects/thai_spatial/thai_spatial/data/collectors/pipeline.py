"""Source-agnostic collection run: metadata -> bytes -> validation -> dedup -> manifests.

The pipeline owns everything after an adapter has produced a `CandidateImage`:
budget and disk-headroom checks, concurrent fetching (with per-host rate limits),
decode validation, exact and perceptual deduplication, content-addressed storage,
and append-only accepted/rejected logs. It is resumable: a rerun skips candidates
already accepted or rejected in the data root, so an interrupted pilot continues
instead of starting over.

Processing order is deterministic even though downloads are concurrent: a batch is
fetched in parallel and then validated in `candidate_id` order, so the duplicate
that wins does not depend on network timing.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ...config import ResolvedConfig
from ...paths import free_bytes
from ...schemas import (
    CollectionManifest,
    CollectionRejection,
    Domain,
    ImageRecord,
    LicenseDecision,
    read_jsonl,
)
from ...schemas.image import image_id_from_sha256
from ..filtering.dedup import DedupConfig, NearDuplicateIndex, near_duplicate_group_id
from ..filtering.validation import ImageValidationConfig, validate_image_bytes
from .base import CandidateImage, SourceAdapter, build_accepted_record
from .download import DownloadConfig, DownloadError, HostRateLimiter, fetch_bytes
from .license import LicensePolicy, utc_now

PIPELINE_VERSION = "0.1.0"
_EXTENSIONS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}

#: Run-level rejection codes (candidate-level codes come from validation/download).
REJECT_LICENSE_DENIED = "license_denied"
REJECT_LICENSE_OPT_IN = "license_opt_in_required"
REJECT_DUPLICATE_EXACT = "duplicate_exact"
REJECT_DUPLICATE_NEAR = "duplicate_near"
REJECT_BUDGET = "run_budget_exhausted"
REJECT_DOWNLOAD = "download_failed"
REJECT_UNEXPECTED = "processing_error"


@dataclass(frozen=True, kw_only=True)
class CollectionConfig:
    """One collection run's storage, budget, fetch and validation settings."""

    domain: Domain
    #: Path component under the data root, e.g. "thai_real/wikimedia_commons".
    storage_prefix: str
    validation: ImageValidationConfig
    dedup: DedupConfig
    download: DownloadConfig
    max_run_bytes: int = 8 * 1024**3
    min_free_bytes: int = 5 * 1024**3
    batch_size: int = 16
    max_consecutive_failures: int = 25
    #: Applied to every stored image's provenance, e.g. "scaled to 1600 px wide".
    modifications: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.storage_prefix:
            raise ValueError("storage_prefix must name a directory under the data root")
        if self.max_run_bytes <= 0 or self.min_free_bytes < 0:
            raise ValueError("byte budget values must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")

    @classmethod
    def from_mapping(
        cls,
        mapping: Mapping[str, Any],
        *,
        domain: Domain,
        storage_prefix: str,
    ) -> CollectionConfig:
        """Build from the `collection` config section, refusing unknown keys."""
        known = {
            "validation",
            "dedup",
            "download",
            "max_run_bytes",
            "min_free_bytes",
            "batch_size",
            "max_consecutive_failures",
            "modifications",
        }
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ValueError(f"unknown collection config key(s): {unknown}")
        return cls(
            domain=domain,
            storage_prefix=storage_prefix,
            validation=ImageValidationConfig.from_mapping(mapping.get("validation", {})),
            dedup=DedupConfig.from_mapping(mapping.get("dedup", {})),
            download=DownloadConfig.from_mapping(mapping.get("download", {})),
            max_run_bytes=int(mapping.get("max_run_bytes", 8 * 1024**3)),
            min_free_bytes=int(mapping.get("min_free_bytes", 5 * 1024**3)),
            batch_size=int(mapping.get("batch_size", 16)),
            max_consecutive_failures=int(mapping.get("max_consecutive_failures", 25)),
            modifications=tuple(mapping.get("modifications", ())),
        )


@dataclass
class CollectionStats:
    """Mutable counters for one run; turned into the immutable manifest at the end."""

    discovered: int = 0
    fetched: int = 0
    accepted: int = 0
    skipped: int = 0
    bytes_accepted: int = 0
    rejection_counts: dict[str, int] = field(default_factory=dict)
    license_counts: dict[str, int] = field(default_factory=dict)
    consecutive_failures: int = 0

    def note_rejection(self, code: str) -> None:
        self.rejection_counts[code] = self.rejection_counts.get(code, 0) + 1

    def note_license(self, license_id: str) -> None:
        self.license_counts[license_id] = self.license_counts.get(license_id, 0) + 1


@dataclass
class _FetchResult:
    candidate: CandidateImage
    data: bytes | None = None
    error: DownloadError | None = None


class ImageCollectionPipeline:
    """Collect candidates for one source into a data root, resumably."""

    def __init__(
        self,
        *,
        data_root: Path,
        config: CollectionConfig,
        policy: LicensePolicy,
        config_hash: str,
        run_id: str,
        pipeline_version: str = PIPELINE_VERSION,
    ) -> None:
        self.data_root = Path(data_root)
        self.config = config
        self.policy = policy
        self.config_hash = config_hash
        self.run_id = run_id
        self.pipeline_version = pipeline_version
        self.images_path = self.data_root / "images.jsonl"
        self.rejections_path = self.data_root / "rejections.jsonl"
        self.manifest_dir = self.data_root / "manifests" / run_id
        self.limiter = HostRateLimiter(config.download.min_host_interval_seconds)
        self.index = NearDuplicateIndex(config.dedup)
        self.stats = CollectionStats()
        self._observed: set[str] = set()
        self._sha_to_image: dict[str, str] = {}
        self._errors: list[str] = []
        self._stop_reason: str | None = None
        self._load_state()

    # -- state ------------------------------------------------------------
    def _load_state(self) -> None:
        if self.images_path.exists():
            for record in read_jsonl(self.images_path, ImageRecord):
                self._observe(record)
        if self.rejections_path.exists():
            for rejection in read_jsonl(self.rejections_path, CollectionRejection):
                self._observed.add(rejection.candidate_id)

    def _observe(self, record: ImageRecord) -> None:
        self._observed.add(f"{record.source.value}:{record.source_key}")
        self._sha_to_image[record.content.sha256] = record.image_id
        self.index.add(record.image_id, record.content.dhash or "0000000000000000", record.near_duplicate_group)

    # -- persistence ------------------------------------------------------
    def _append_jsonl(self, path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _persist_rejection(
        self, candidate: CandidateImage, code: str, stage: str, detail: str, *, retryable: bool = False
    ) -> None:
        """Record a rejected candidate.

        A retryable failure (a transient download/network error) is logged for this
        run but not written to the canonical rejection log, so a rerun tries the
        candidate again instead of treating a temporary outage as permanent.
        """
        if not retryable:
            self._observed.add(candidate.candidate_id)
            self._append_jsonl(
                self.rejections_path,
                CollectionRejection(
                    candidate_id=candidate.candidate_id,
                    source=candidate.source.value,
                    code=code,
                    stage=stage,
                    detail=detail,
                    rejected_at=utc_now(),
                ).to_dict(),
            )
        self._append_jsonl(
            self.manifest_dir / f"{candidate.source.value}.jsonl",
            {
                "candidate_id": candidate.candidate_id,
                "status": "retryable_failure" if retryable else "rejected",
                "code": code,
                "detail": detail,
            },
        )
        self.stats.note_rejection(code)

    def _persist_accepted(self, record: ImageRecord) -> None:
        self._append_jsonl(self.images_path, record.to_dict())
        self._append_jsonl(
            self.manifest_dir / f"{record.source.value}.jsonl",
            {
                "candidate_id": f"{record.source.value}:{record.source_key}",
                "status": "accepted",
                "image_id": record.image_id,
                "sha256": record.content.sha256,
            },
        )
        self._observe(record)
        self.stats.accepted += 1
        self.stats.bytes_accepted += record.content.bytes

    def _write_source_annotations(self, candidate: CandidateImage, image_id: str) -> None:
        """Write source-provided annotations beside the stored image for the sidecar backend."""
        path = self.data_root / "annotations" / candidate.source.value / f"{image_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "image_id": image_id,
            "source_key": candidate.source_key,
            "objects": candidate.annotations,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    def _store_image(self, data: bytes, sha256: str, image_format: str) -> str:
        """Write the image at a content-addressed path; return its data-root-relative path."""
        extension = _EXTENSIONS.get(image_format, "bin")
        relative = Path("images") / self.config.storage_prefix / sha256[:2] / f"img_{sha256[:16]}.{extension}"
        target = self.data_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".part")
        temporary.write_bytes(data)
        os.replace(temporary, target)
        return relative.as_posix()

    # -- processing -------------------------------------------------------
    def _fetch(self, candidate: CandidateImage) -> _FetchResult:
        """Fetch the candidate from its primary URL, then each fallback URL in order."""
        errors: list[DownloadError] = []
        for url in (candidate.file_url, *candidate.fallback_file_urls):
            try:
                return _FetchResult(candidate, data=fetch_bytes(url, self.config.download, self.limiter))
            except DownloadError as error:
                errors.append(error)
        if len(errors) == 1:
            return _FetchResult(candidate, error=errors[0])
        codes = ",".join(sorted({error.code for error in errors}))
        return _FetchResult(
            candidate,
            error=DownloadError(f"all_sources_failed[{codes}]", f"all {len(errors)} source URL(s) failed"),
        )

    def _budget_allows(self, incoming: int) -> bool:
        if self.stats.bytes_accepted + incoming > self.config.max_run_bytes:
            return False
        return free_bytes(self.data_root) - incoming >= self.config.min_free_bytes

    def _license_rejection(self, candidate: CandidateImage) -> tuple[str, str] | None:
        """Return a rejection (code, detail) when the policy refuses this claim.

        A share-alike claim is stored only when the run opted in; the policy object
        is the single authority for that, so the pipeline never widens it.
        """
        decision = candidate.license.decision
        if decision is LicenseDecision.OPT_IN and not self.policy.accept_opt_in:
            return REJECT_LICENSE_OPT_IN, candidate.license.decision_reason
        if decision is LicenseDecision.DENY:
            return REJECT_LICENSE_DENIED, candidate.license.decision_reason
        return None

    def _process(self, candidate: CandidateImage, data: bytes) -> None:
        self.stats.fetched += 1
        self.stats.note_license(candidate.license.id)
        rejection = self._license_rejection(candidate)
        if rejection is not None:
            self._persist_rejection(candidate, rejection[0], "license", rejection[1])
            return
        if not self._budget_allows(len(data)):
            self._persist_rejection(candidate, REJECT_BUDGET, "download", "run byte budget or disk headroom exhausted")
            self._stop_reason = REJECT_BUDGET
            return
        validation = validate_image_bytes(data, self.config.validation)
        if not validation.ok:
            for rejection in validation.rejections:
                self._persist_rejection(candidate, rejection.code, "validation", rejection.detail)
            return
        validated = validation.image
        assert validated is not None
        existing = self._sha_to_image.get(validated.sha256)
        if existing is not None:
            self._persist_rejection(candidate, REJECT_DUPLICATE_EXACT, "dedup", f"same bytes as {existing}")
            return
        kind, match = self.index.classify(validated.sha256, validated.dhash, set(self._sha_to_image))
        if kind == "near" and match is not None:
            self._persist_rejection(candidate, REJECT_DUPLICATE_NEAR, "dedup", f"near duplicate of {match.image_id}")
            return
        image_id = image_id_from_sha256(validated.sha256)
        group_id = match.group_id if kind == "group" and match is not None else near_duplicate_group_id(image_id)
        storage_path = self._store_image(data, validated.sha256, validated.image_format)
        record = build_accepted_record(
            candidate,
            sha256=validated.sha256,
            width=validated.width,
            height=validated.height,
            image_format=validated.image_format,
            byte_size=validated.byte_size,
            storage_path=storage_path,
            retrieved_at=utc_now(),
            pipeline_version=self.pipeline_version,
            config_hash=self.config_hash,
            dhash=validated.dhash,
            phash=validated.phash,
            modifications=list(self.config.modifications),
        )
        record.near_duplicate_group = group_id
        self._persist_accepted(record)
        if candidate.annotations:
            self._write_source_annotations(candidate, record.image_id)

    def _process_batch(self, batch: list[CandidateImage], limit: int | None) -> None:
        if not batch:
            return
        with ThreadPoolExecutor(max_workers=self.config.download.concurrency) as executor:
            results = list(executor.map(self._fetch, batch))
        for result in sorted(results, key=lambda item: item.candidate.candidate_id):
            if limit is not None and self.stats.accepted >= limit:
                self._stop_reason = "accepted_limit_reached"
                return
            if self._stop_reason is not None:
                return
            if result.error is not None:
                self.stats.note_license(result.candidate.license.id)
                self._persist_rejection(
                    result.candidate,
                    f"{REJECT_DOWNLOAD}:{result.error.code}",
                    "download",
                    result.error.detail,
                    retryable=True,
                )
                self.stats.consecutive_failures += 1
                if self.stats.consecutive_failures >= self.config.max_consecutive_failures:
                    self._errors.append(f"stopped after {self.stats.consecutive_failures} consecutive failures")
                    self._stop_reason = "consecutive_failures"
                continue
            self.stats.consecutive_failures = 0
            self._process(result.candidate, result.data or b"")

    def _iter_candidates(
        self, adapter: SourceAdapter, source_config: ResolvedConfig, limit: int | None
    ) -> Iterator[CandidateImage]:
        for candidate in adapter.iter_candidates(source_config, self.policy):
            self.stats.discovered += 1
            if candidate.candidate_id in self._observed:
                self.stats.skipped += 1
                continue
            # Metadata-first filtering: a license the policy refuses is rejected
            # before any bytes are fetched.
            rejection = self._license_rejection(candidate)
            if rejection is not None:
                self.stats.note_license(candidate.license.id)
                self._persist_rejection(
                    candidate,
                    rejection[0],
                    "license",
                    rejection[1],
                    retryable=rejection[0] == REJECT_LICENSE_OPT_IN,
                )
                continue
            yield candidate
            if limit is not None and self.stats.accepted >= limit:
                return

    def run(
        self,
        adapter: SourceAdapter,
        source_config: ResolvedConfig,
        *,
        limit: int | None = None,
        query_plan: list[str] | None = None,
    ) -> CollectionManifest:
        """Collect from `adapter` until the candidate iterator ends, the accepted limit is
        reached, the byte budget is exhausted or too many consecutive downloads fail."""
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        batch: list[CandidateImage] = []
        try:
            for candidate in self._iter_candidates(adapter, source_config, limit):
                if self._stop_reason is not None:
                    break
                batch.append(candidate)
                if len(batch) >= self.config.batch_size:
                    self._process_batch(batch, limit)
                    batch = []
            self._process_batch(batch, limit)
        except Exception as error:  # a source adapter may fail mid-stream
            self._errors.append(f"{type(error).__name__}: {error}")
            raise
        finally:
            manifest = self._write_manifest(adapter.name.value, query_plan or [], started)
        return manifest

    def _write_manifest(self, source: str, query_plan: list[str], started: float) -> CollectionManifest:
        counts = {
            "discovered": self.stats.discovered,
            "fetched": self.stats.fetched,
            "accepted": self.stats.accepted,
            "skipped": self.stats.skipped,
        }
        counts.update({f"rejected_{code}": value for code, value in sorted(self.stats.rejection_counts.items())})
        manifest = CollectionManifest(
            run_id=self.run_id,
            source=source,
            created_at=utc_now(),
            pipeline_version=self.pipeline_version,
            config_hash=self.config_hash,
            query_plan=query_plan,
            counts=counts,
            bytes_accepted=self.stats.bytes_accepted,
            license_counts=dict(sorted(self.stats.license_counts.items())),
            rejection_counts=dict(sorted(self.stats.rejection_counts.items())),
            duration_seconds=round(time.monotonic() - started, 3),
            outputs=[str(self.images_path), str(self.rejections_path), str(self.manifest_dir)],
            errors=list(self._errors),
        )
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        (self.manifest_dir / "manifest.json").write_text(
            json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return manifest


def disk_usage_summary(path: Path) -> dict[str, int]:
    """Return total/used/free bytes for the filesystem holding `path`."""
    usage = shutil.disk_usage(path)
    return {"total": usage.total, "used": usage.used, "free": usage.free}
