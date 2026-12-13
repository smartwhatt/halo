"""YFCC100M metadata adapter: Thai-located Flickr CC photos without a Flickr API key.

YFCC100M's per-photo metadata (coordinates, licence, page/download URLs) is no longer
downloadable without AWS credentials, but the YFCC15M metadata CSV mirror is public.
`scripts.yfcc_thailand` filters it to Thailand; this adapter turns that JSONL list
into the normal collection pipeline, so validation, deduplication, storage and
manifests behave exactly like the other sources. Licence evidence is the recorded
CC license URL/name (the dataset is authoritative for what Flickr reported); NC/ND
families are rejected by the policy and CC BY-SA stays opt-in.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

from ...config import ConfigError, ResolvedConfig
from ...schemas import Domain, GeoInfo, ImageSource, ThaiRelevance, VerificationMethod
from .base import SOURCE_DISPLAY_NAMES, CandidateImage, SourceAdapter
from .license import LicensePolicy, build_license_info, compose_attribution

logger = logging.getLogger(__name__)

_SECTION_KEYS = frozenset({"candidates_path", "label", "min_accuracy_meters"})
_REQUIRED_FIELDS = ("photo_id", "latitude", "longitude", "page_url", "download_url")


def rendition_urls(download_url: str) -> list[str]:
    """Candidate URLs for one YFCC download URL: the `_b` rendition first, then the original."""
    if not download_url:
        return []
    suffix = Path(download_url.split("?", 1)[0]).suffix.lower()
    if suffix not in (".jpg", ".jpeg", ".png"):
        return [download_url]
    base = download_url[: -len(suffix)]
    return [f"{base}_b{suffix}", download_url]


@dataclass(frozen=True, kw_only=True)
class YfccSettings:
    """Resolved `yfcc` config section."""

    candidates_path: str
    label: str = "yfcc100m"
    min_accuracy_meters: int | None = None

    @classmethod
    def from_config(cls, config: ResolvedConfig) -> YfccSettings:
        mapping = config.section("yfcc")
        unknown = sorted(set(mapping) - _SECTION_KEYS)
        if unknown:
            raise ValueError(f"unknown yfcc config key(s): {unknown}")
        path = mapping.get("candidates_path")
        if not isinstance(path, str) or not path.strip():
            raise ValueError("yfcc.candidates_path must name the filtered Thailand JSONL")
        accuracy = mapping.get("min_accuracy_meters")
        if accuracy is not None and (isinstance(accuracy, bool) or not isinstance(accuracy, int) or accuracy < 0):
            raise ValueError("yfcc.min_accuracy_meters must be a non-negative integer")
        return cls(
            candidates_path=path.strip(),
            label=str(mapping.get("label", "yfcc100m")),
            min_accuracy_meters=accuracy,
        )


class YfccAdapter(SourceAdapter):
    """Stream a filtered YFCC Thailand candidate list into the collection pipeline."""

    name = ImageSource.YFCC

    def __init__(self, config: ResolvedConfig, data_root: Path) -> None:
        self._settings = YfccSettings.from_config(config)
        path = Path(self._settings.candidates_path)
        self._candidates_path = path if path.is_absolute() else Path(data_root) / path
        if not self._candidates_path.is_file():
            raise ConfigError(
                f"yfcc candidates file not found: {self._candidates_path}; "
                "build it with scripts.yfcc_thailand (see the module docstring)"
            )

    def iter_candidates(self, config: ResolvedConfig, policy: LicensePolicy) -> Iterator[CandidateImage]:
        domain = Domain(str(config.get("domain")))
        seen: set[str] = set()
        skipped = 0
        with self._candidates_path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                if not isinstance(record, Mapping) or any(not record.get(field) for field in _REQUIRED_FIELDS):
                    skipped += 1
                    continue
                photo_id = str(record["photo_id"]).strip()
                if not photo_id or photo_id in seen:
                    continue
                seen.add(photo_id)
                candidate = self._candidate(record, domain, policy)
                if candidate is not None:
                    yield candidate
        if skipped:
            logger.warning("skipped %d malformed YFCC candidate row(s)", skipped)

    def _candidate(self, record: Mapping[str, object], domain: Domain, policy: LicensePolicy) -> CandidateImage | None:
        try:
            latitude = float(record["latitude"])  # type: ignore[arg-type]
            longitude = float(record["longitude"])  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        license_text = str(record.get("license_url") or record.get("license_name") or "").strip()
        license_info = build_license_info(
            license_text,
            policy=policy,
            source=ImageSource.YFCC,
            verification_method=VerificationMethod.SOURCE_API,
        )
        page_url = str(record["page_url"])
        download_url = str(record["download_url"])
        author = str(record.get("nickname") or record.get("uid") or "YFCC100M contributor").strip()
        attribution = compose_attribution(
            author=author,
            credit="YFCC100M (Flickr Creative Commons subset)",
            license_info=license_info,
            source_url=page_url,
            source_name=SOURCE_DISPLAY_NAMES[ImageSource.YFCC],
        )
        tags = [tag.strip() for tag in str(record.get("tags") or "").split(",") if tag.strip()]
        accuracy = str(record.get("accuracy") or "").strip()
        metadata = {
            "photo_id": str(record["photo_id"]),
            "dataset": self._settings.label,
            "license_name": str(record.get("license_name") or ""),
            "license_url": str(record.get("license_url") or ""),
            "accuracy": accuracy,
            "uid": str(record.get("uid") or ""),
        }
        return CandidateImage(
            domain=domain,
            source=ImageSource.YFCC,
            source_key=str(record["photo_id"]),
            source_url=page_url,
            file_url=rendition_urls(download_url)[0],
            fallback_file_urls=rendition_urls(download_url)[1:],
            license=license_info,
            attribution=attribution,
            source_query=self._settings.label,
            caption=str(record.get("title") or "").strip() or None,
            categories=["YFCC100M", str(record.get("license_name") or "").strip()],
            tags=tags,
            geo=GeoInfo(
                country_code="TH",
                latitude=latitude,
                longitude=longitude,
                evidence=[f"GPS {latitude:.5f}, {longitude:.5f} from YFCC100M metadata"],
            ),
            thai_relevance=ThaiRelevance(
                label="thai",
                cultural_relevance=False,
                evidence=[f"GPS {latitude:.5f}, {longitude:.5f} inside the Thailand bounding box"],
            ),
            source_metadata={key: value for key, value in metadata.items() if value},
        )
