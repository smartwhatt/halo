"""Thai Openverse expansion: location x scene queries over the CC-licensed catalogue.

Each Thai locality crossed with a scene type becomes one search unit; a unit is fed
through the frozen Openverse adapter (anonymous page/depth limits, aggregator license
mapping), then this module records Thai provenance evidence, refuses results whose
title/tags carry no Thai signal, and checkpoints the unit so a rate-limited rerun
resumes at the next query. Image bytes are downloaded, validated and deduplicated by
the shared `AcquisitionPipeline` into the expansion's own root.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any
from urllib.parse import urlsplit

from ...config import ResolvedConfig, content_hash
from ...schemas import Domain, ImageSource, ThaiRelevance
from .base import CandidateImage, SourceAdapter
from .download import HostRateLimiter
from .license import LicensePolicy
from .openverse import (
    ANONYMOUS_MAX_DEPTH,
    DEFAULT_LICENSE_FILTER,
    OpenverseAdapter,
    OpenverseQuery,
    OpenverseSettings,
)
from .wikimedia import THAI_PLACE_MARKERS, THAI_SCRIPT_RE, build_thai_context, names_thai_place
from .wikimedia_expansion import PlanCheckpoint

logger = logging.getLogger(__name__)

#: Thai localities with a dense Openverse/Flickr photo pool.
THAI_LOCATIONS: tuple[str, ...] = (
    "Bangkok",
    "Chiang Mai",
    "Chiang Rai",
    "Phuket",
    "Krabi",
    "Ayutthaya",
    "Khon Kaen",
    "Pattaya",
    "Sukhothai",
    "Kanchanaburi",
    "Hat Yai",
    "Nakhon Ratchasima",
    "Udon Thani",
    "Ubon Ratchathani",
    "Mae Hong Son",
    "Trang",
    "Ko Samui",
    "Hua Hin",
)

#: English scene terms crossed with every locality.
SCENE_TERMS: tuple[str, ...] = (
    "street",
    "market",
    "temple",
    "beach",
    "village",
    "street food",
    "river",
    "bus",
    "floating market",
    "rice field",
)

#: Thai-script scene terms reach photo pools the English terms miss.
THAI_SCENE_TERMS: tuple[str, ...] = ("ตลาด", "ถนน", "วัด", "ชายหาด")

#: Generic Thailand-wide queries fill gaps between the locality grid.
THAILAND_SCENE_TERMS: tuple[str, ...] = (
    "street",
    "market",
    "temple",
    "street food",
    "village",
    "rice field",
    "floating market",
    "river",
)

DEFAULT_MAX_RESULTS_PER_QUERY = 40
DEFAULT_MAX_REQUESTS = 900
DEFAULT_MAX_QUERY_FAILURES = 8
MAX_PAGE_BYTES = 8 * 1024**2
#: Accepted evidence tiers per `--min-evidence` level, strongest first.
_ACCEPTED_EVIDENCE = {
    "script": frozenset({"thai_script"}),
    "place": frozenset({"thai_script", "thai_place_name"}),
    "query": frozenset({"thai_script", "thai_place_name", "query_only"}),
}


class RequestBudgetExhausted(RuntimeError):
    """The run spent the anonymous API's daily request allowance."""


@dataclass
class RequestBudget:
    """Count metadata requests against the anonymous daily allowance."""

    limit: int | None
    used: int = 0

    @property
    def exhausted(self) -> bool:
        """Whether the allowance is spent."""
        return self.limit is not None and self.used >= self.limit

    def consume(self, url: str) -> None:
        """Reserve one request; raise once the allowance is spent."""
        if self.exhausted:
            raise RequestBudgetExhausted(f"request budget of {self.limit} exhausted at {url}")
        self.used += 1


def build_thai_queries(
    *,
    max_results: int = DEFAULT_MAX_RESULTS_PER_QUERY,
    license_filter: str = DEFAULT_LICENSE_FILTER,
    locations: Sequence[str] = THAI_LOCATIONS,
    include_thailand: bool = True,
) -> tuple[OpenverseQuery, ...]:
    """Cross Thai localities with scene terms into a deduplicated query grid."""
    if not 1 <= max_results <= ANONYMOUS_MAX_DEPTH:
        raise ValueError(
            f"max_results per query must be within [1, {ANONYMOUS_MAX_DEPTH}] for anonymous access, got {max_results}"
        )
    texts: list[str] = []
    for location in locations:
        texts.extend(f"{location} {scene}" for scene in SCENE_TERMS)
        texts.extend(f"{location} {term}" for term in THAI_SCENE_TERMS)
    if include_thailand:
        texts.extend(f"Thailand {scene}" for scene in THAILAND_SCENE_TERMS)
    seen: set[str] = set()
    queries: list[OpenverseQuery] = []
    for text in texts:
        key = text.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        queries.append(
            OpenverseQuery(
                q=text.strip(),
                domain=Domain.THAI_REAL,
                license_filter=license_filter,
                max_results=max_results,
            )
        )
    return tuple(queries)


def query_mapping(query: OpenverseQuery) -> dict[str, Any]:
    """Render one query back to the config mapping the frozen adapter parses."""
    mapping: dict[str, Any] = {
        "domain": query.domain.value,
        "q": query.q,
        "license": query.license_filter,
        "max_results": query.max_results,
    }
    if query.source:
        mapping["source"] = query.source
    if query.category:
        mapping["category"] = query.category
    return mapping


def query_unit_key(query: OpenverseQuery) -> str:
    """Stable checkpoint key for one search query."""
    return f"openverse:{query.q}:max{query.max_results}"


def build_openverse_config(
    config: ResolvedConfig,
    queries: Iterable[OpenverseQuery] | None = None,
) -> ResolvedConfig:
    """Return `config` with its `openverse.queries` replaced by the Thai grid."""
    section = dict(config.section("openverse"))
    section["queries"] = [query_mapping(query) for query in (queries or build_thai_queries())]
    data = {**config.data, "openverse": section}
    return ResolvedConfig(data=data, source=config.source, sha256=content_hash(data))


def describe_openverse_plan(config: ResolvedConfig) -> dict[str, Any]:
    """Summarize the Thai query plan without touching the network."""
    settings = OpenverseSettings.from_config(config)
    pages = sum(_page_count(query, settings.page_size) for query in settings.queries)
    return {
        "queries": len(settings.queries),
        "max_results": sum(query.max_results for query in settings.queries),
        "estimated_requests": pages,
        "page_size": settings.page_size,
        "license_filter": settings.queries[0].license_filter if settings.queries else "",
    }


def _page_count(query: OpenverseQuery, page_size: int) -> int:
    return -(-min(query.max_results, ANONYMOUS_MAX_DEPTH) // page_size)


def _single_query_config(config: ResolvedConfig, query: OpenverseQuery) -> ResolvedConfig:
    """A config view holding exactly one query, for one checkpointed search unit."""
    section = dict(config.section("openverse"))
    section["queries"] = [query_mapping(query)]
    data = {**config.data, "openverse": section}
    return ResolvedConfig(data=data, source=config.source, sha256=config.sha256)


def fetch_json_http(
    url: str,
    *,
    settings: OpenverseSettings,
    limiter: HostRateLimiter,
) -> dict[str, Any]:
    """Fetch one Openverse search page with rate limiting and retries."""
    headers = {"User-Agent": settings.user_agent, "Accept": "application/json"}
    last_error = "unknown"
    for attempt in range(3):
        limiter.wait(url)
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=settings.request_timeout) as response:
                payload = response.read(MAX_PAGE_BYTES)
        except urllib.error.HTTPError as error:
            retry_after = _retry_after_seconds(error.headers)
            last_error = f"http_{error.code}"
            if error.code in (429, 500, 502, 503, 504) and attempt < 2:
                delay = retry_after if retry_after is not None else 5.0 * (attempt + 1)
                if error.code == 429:
                    limiter.penalize(url, delay)
                time.sleep(delay)
                continue
            raise RuntimeError(f"Openverse returned HTTP {error.code} at {url}: {error.reason}") from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last_error = str(error)
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise RuntimeError(f"Openverse metadata request failed ({last_error}) at {url}") from error
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as error:
            raise RuntimeError(f"Openverse returned non-JSON metadata at {url}: {error}") from error
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise RuntimeError(f"Openverse returned an unexpected payload at {url}")
        return data
    raise RuntimeError(f"Openverse metadata request failed ({last_error}) at {url}")


def _retry_after_seconds(headers: object) -> float | None:
    value = headers.get("Retry-After") if headers is not None and hasattr(headers, "get") else None
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


#: Hosts whose files Openverse only re-indexes from Wikimedia Commons. The wiki
#: expansion owns that pool with source-API license evidence, and Wikimedia answers
#: original-file requests from this class of client with HTTP 429.
WIKIMEDIA_REHOST_MARKER = "wikimedia.org"


def is_wikimedia_rehosted(candidate: CandidateImage) -> bool:
    """Whether an Openverse result serves a Wikimedia Commons original file."""
    host = urlsplit(candidate.file_url).hostname or ""
    return host == "wikimedia.org" or host.endswith(".wikimedia.org")


def _matched_place_name(text: str) -> str | None:
    lowered = (text or "").lower()
    return next((marker for marker in THAI_PLACE_MARKERS if marker in lowered), None)


def thai_evidence_tier(candidate: CandidateImage) -> str:
    """Classify one Openverse candidate's recorded Thai-provenance evidence."""
    title = candidate.caption or ""
    tags = " ".join(candidate.tags)
    description = candidate.description or ""
    text = " ".join((title, tags, description))
    if THAI_SCRIPT_RE.search(text):
        return "thai_script"
    if _matched_place_name(text) is not None or any(names_thai_place(name) for name in candidate.categories):
        return "thai_place_name"
    if candidate.source_query and names_thai_place(candidate.source_query):
        return "query_only"
    return "none"


def enrich_thai_candidate(
    candidate: CandidateImage,
    *,
    min_evidence: str = "place",
) -> CandidateImage | None:
    """Attach Thai provenance evidence to a candidate; None when it carries too little.

    Openverse exposes no coordinates in its search payload, so evidence is the Thai
    script or Thai place name that made the location x scene query match, plus the
    aggregator's own source metadata (a Flickr landing page keeps its provenance).
    """
    allowed = _ACCEPTED_EVIDENCE.get(min_evidence)
    if allowed is None:
        raise ValueError(f"min_evidence must be one of {sorted(_ACCEPTED_EVIDENCE)}, got {min_evidence!r}")
    title = candidate.caption or ""
    tags = " ".join(candidate.tags)
    description = candidate.description or ""
    geo, relevance = build_thai_context(
        categories=candidate.categories,
        text_fields=(("title", title), ("tags", tags), ("description", description)),
        query_texts=(candidate.source_query,),
    )
    tier = thai_evidence_tier(candidate)
    if tier not in allowed:
        return None
    evidence = list(relevance.evidence)
    place = _matched_place_name(" ".join((title, tags, description)))
    if tier == "thai_place_name" and place is not None:
        evidence.append(f"Thai place name in title/tags/description: {place}")
    elif tier == "thai_script" and not any("Thai script" in line for line in evidence):
        evidence.append("Thai script in title/tags/description")
    candidate.geo = geo
    candidate.thai_relevance = ThaiRelevance(
        label="thai",
        cultural_relevance=relevance.cultural_relevance,
        evidence=evidence,
    )
    metadata = candidate.source_metadata
    metadata["provenance_evidence"] = tier
    metadata["thai_evidence"] = "; ".join(evidence)
    provider = metadata.get("provider", "")
    if provider == "flickr":
        metadata["flickr_photo_url"] = candidate.source_url
    return candidate


class OpenverseThailandAdapter(SourceAdapter):
    """Checkpointed Thai location x scene search over the Openverse image API.

    Wrap the frozen `OpenverseAdapter` one query at a time: it owns pagination, the
    anonymous page/depth limits and the license mapping, while this class owns the
    query grid, the request budget, Thai provenance evidence and checkpointing.
    """

    name = ImageSource.OPENVERSE

    def __init__(
        self,
        config: ResolvedConfig,
        *,
        fetch_json: Any = None,
        checkpoint: PlanCheckpoint | None = None,
        known_ids: Iterable[str] = (),
        telemetry: dict[str, Any] | None = None,
        min_evidence: str = "place",
        max_requests: int | None = DEFAULT_MAX_REQUESTS,
        max_query_failures: int = DEFAULT_MAX_QUERY_FAILURES,
    ) -> None:
        if min_evidence not in _ACCEPTED_EVIDENCE:
            raise ValueError(f"min_evidence must be one of {sorted(_ACCEPTED_EVIDENCE)}")
        self._settings = OpenverseSettings.from_config(config)
        self._fetch_json = fetch_json
        self._checkpoint = checkpoint
        self._known_ids = set(known_ids)
        self._telemetry = telemetry if telemetry is not None else {}
        self._min_evidence = min_evidence
        self._max_requests = max_requests
        self._max_query_failures = max_query_failures
        self._telemetry.setdefault("source", ImageSource.OPENVERSE.value)
        self._telemetry["known_ids"] = len(self._known_ids)
        self._telemetry["planned_units"] = len(self._settings.queries)
        self._telemetry["min_evidence"] = min_evidence

    @property
    def settings(self) -> OpenverseSettings:
        """The validated Openverse settings this adapter runs with."""
        return self._settings

    def iter_candidates(self, config: ResolvedConfig, policy: LicensePolicy) -> Iterator[CandidateImage]:
        """Yield candidates query by query, checkpointing each finished query."""
        budget = RequestBudget(limit=self._max_requests)
        limiter = HostRateLimiter(self._settings.max_api_interval_seconds)
        inner = self._fetch_json or partial(fetch_json_http, settings=self._settings, limiter=limiter)
        telemetry = self._telemetry

        def fetcher(url: str) -> dict[str, Any]:
            budget.consume(url)
            telemetry["requests_used"] = budget.used
            return inner(url)

        seen: set[str] = set()
        failures = 0
        completed = 0
        for query in self._settings.queries:
            unit = query_unit_key(query)
            if self._checkpoint is not None and self._checkpoint.is_done(unit):
                continue
            if budget.exhausted:
                telemetry["stopped"] = "request_budget_exhausted"
                logger.warning("stopped before %r: %s", query.q, telemetry["stopped"])
                break
            telemetry["current_unit"] = unit
            single = _single_query_config(config, query)
            adapter = OpenverseAdapter(single, fetch_json=fetcher)
            try:
                for candidate in adapter.iter_candidates(single, policy):
                    if candidate.candidate_id in self._known_ids or candidate.candidate_id in seen:
                        telemetry["skipped_known"] = telemetry.get("skipped_known", 0) + 1
                        continue
                    if is_wikimedia_rehosted(candidate):
                        telemetry["rejected_wikimedia_rehosted"] = telemetry.get("rejected_wikimedia_rehosted", 0) + 1
                        continue
                    enriched = enrich_thai_candidate(candidate, min_evidence=self._min_evidence)
                    if enriched is None:
                        telemetry["rejected_insufficient_evidence"] = (
                            telemetry.get("rejected_insufficient_evidence", 0) + 1
                        )
                        continue
                    seen.add(candidate.candidate_id)
                    yield enriched
            except RequestBudgetExhausted:
                telemetry["stopped"] = "request_budget_exhausted"
                logger.warning("stopped at %r: %s", query.q, telemetry["stopped"])
                break
            except RuntimeError as error:
                failures += 1
                telemetry["query_failures"] = failures
                logger.warning("query %r failed (%s); leaving it pending", query.q, error)
                if failures >= self._max_query_failures:
                    telemetry["stopped"] = "too_many_query_failures"
                    logger.error("stopping after %d failed queries; rerun later to resume", failures)
                    break
                continue
            if self._checkpoint is not None:
                self._checkpoint.mark(unit)
                telemetry["completed_units"] = self._checkpoint.completed
                telemetry["last_completed_unit"] = unit
            completed += 1
            telemetry["queries_completed"] = completed
        telemetry["requests_used"] = budget.used
        telemetry["requests_limit"] = budget.limit
        if completed:
            logger.info("completed %d Openverse queries with %d metadata request(s)", completed, budget.used)
