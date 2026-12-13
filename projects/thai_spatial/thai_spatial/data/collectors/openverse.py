"""Openverse image search adapter: aggregator metadata, never source-API evidence.

Every candidate carries `VerificationMethod.AGGREGATOR`, so the license policy
decides whether that claim is trusted. Anonymous access bounds a page to 20 items
and a query to 240, so each query stops at that ceiling instead of provoking a 401.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any
from urllib.parse import urlencode

from ...config import ResolvedConfig
from ...schemas import Domain, ImageSource, VerificationMethod
from .base import SOURCE_DISPLAY_NAMES, CandidateImage, SourceAdapter
from .download import DownloadError, HostRateLimiter
from .license import LicensePolicy, build_license_info, compose_attribution

logger = logging.getLogger(__name__)

#: Anonymous Openverse limits: a page holds at most 20 results and a query exposes
#: at most 240 items; exceeding either returns HTTP 401 with a JSON detail.
ANONYMOUS_MAX_PAGE_SIZE = 20
ANONYMOUS_MAX_DEPTH = 240
#: License slugs the public API can filter on, in its preferred spelling.
DEFAULT_LICENSE_FILTER = "cc0,pdm,by,by-sa"
_MAX_PAGE_BYTES = 8 * 1024**2

_LICENSE_TEXT_TEMPLATES: dict[str, str] = {
    "cc0": "CC0 1.0",
    "pdm": "Public domain",
    "by": "CC BY {version}",
    "by-sa": "CC BY-SA {version}",
}
_MIME_TYPES: dict[str, str] = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
    "gif": "image/gif",
}

JsonFetcher = Callable[[str], dict[str, Any]]

_SECTION_KEYS = frozenset(
    {
        "api_url",
        "user_agent",
        "queries",
        "page_size",
        "max_api_interval_seconds",
        "request_timeout",
        "token_url",
        "client_id_env",
        "client_secret_env",
    }
)
_QUERY_KEYS = frozenset({"domain", "q", "license", "max_results", "source", "category"})


@dataclass(frozen=True, kw_only=True)
class OpenverseQuery:
    """One search request: its text, curriculum domain and result budget."""

    q: str
    domain: Domain
    license_filter: str = DEFAULT_LICENSE_FILTER
    max_results: int = ANONYMOUS_MAX_PAGE_SIZE
    #: Openverse `source` filter (e.g. `flickr`); comma-separated list allowed.
    source: str | None = None
    #: Openverse `category` filter (e.g. `photograph`).
    category: str | None = None


@dataclass(frozen=True, kw_only=True)
class OpenverseSettings:
    """The resolved `openverse` config section."""

    api_url: str
    user_agent: str
    queries: tuple[OpenverseQuery, ...]
    page_size: int = ANONYMOUS_MAX_PAGE_SIZE
    max_api_interval_seconds: float = 0.7
    request_timeout: float = 30.0
    token_url: str = "https://api.openverse.org/v1/auth_tokens/token/"
    client_id_env: str = "OPENVERSE_CLIENT_ID"
    client_secret_env: str = "OPENVERSE_CLIENT_SECRET"

    def __post_init__(self) -> None:
        if not self.api_url.startswith(("https://", "http://")):
            raise ValueError(f"openverse.api_url must be an http(s) URL, got {self.api_url!r}")
        if not self.user_agent:
            raise ValueError("openverse.user_agent must identify the crawler")
        if not 1 <= self.page_size <= ANONYMOUS_MAX_PAGE_SIZE:
            raise ValueError(
                f"openverse.page_size must be between 1 and {ANONYMOUS_MAX_PAGE_SIZE} for anonymous access, "
                f"got {self.page_size}"
            )
        if self.max_api_interval_seconds < 0.0:
            raise ValueError("openverse.max_api_interval_seconds must be non-negative")
        if self.request_timeout <= 0.0:
            raise ValueError("openverse.request_timeout must be positive")
        if not self.queries:
            raise ValueError("openverse.queries must list at least one query")

    @classmethod
    def from_config(cls, config: ResolvedConfig) -> OpenverseSettings:
        """Build from the `openverse` section of a resolved config, refusing unknown keys."""
        mapping = config.section("openverse")
        unknown = sorted(set(mapping) - _SECTION_KEYS)
        if unknown:
            raise ValueError(f"unknown openverse config key(s): {unknown}")
        raw_queries = mapping.get("queries", ())
        if not isinstance(raw_queries, list):
            raise ValueError("openverse.queries must be a list of query mappings")
        queries = tuple(_parse_query(entry, position) for position, entry in enumerate(raw_queries, start=1))
        return cls(
            api_url=str(mapping.get("api_url", "https://api.openverse.org/v1/images/")),
            user_agent=str(mapping.get("user_agent", "")),
            queries=queries,
            page_size=int(mapping.get("page_size", ANONYMOUS_MAX_PAGE_SIZE)),
            max_api_interval_seconds=float(mapping.get("max_api_interval_seconds", 0.7)),
            request_timeout=float(mapping.get("request_timeout", 30.0)),
            token_url=str(mapping.get("token_url", "https://api.openverse.org/v1/auth_tokens/token/")),
            client_id_env=str(mapping.get("client_id_env", "OPENVERSE_CLIENT_ID")),
            client_secret_env=str(mapping.get("client_secret_env", "OPENVERSE_CLIENT_SECRET")),
        )


def _parse_query(entry: object, position: int) -> OpenverseQuery:
    if not isinstance(entry, Mapping):
        raise ValueError(f"openverse query {position} must be a mapping with q and domain")
    unknown = sorted(set(entry) - _QUERY_KEYS)
    if unknown:
        raise ValueError(f"openverse query {position} has unknown key(s): {unknown}")
    text = entry.get("q")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"openverse query {position} needs a non-empty q")
    raw_domain = entry.get("domain")
    if not isinstance(raw_domain, str):
        raise ValueError(f"openverse query {position} needs a domain")
    try:
        domain = Domain(raw_domain)
    except ValueError as error:
        raise ValueError(f"openverse query {position} has unknown domain {raw_domain!r}") from error
    max_results = int(entry.get("max_results", ANONYMOUS_MAX_PAGE_SIZE))
    if max_results < 1:
        raise ValueError(f"openverse query {position} must set max_results >= 1")
    license_filter = str(entry.get("license", DEFAULT_LICENSE_FILTER))
    if not license_filter:
        raise ValueError(f"openverse query {position} must set a non-empty license filter")
    source = entry.get("source")
    if source is not None and (not isinstance(source, str) or not source.strip()):
        raise ValueError(f"openverse query {position} has an empty source filter")
    category = entry.get("category")
    if category is not None and (not isinstance(category, str) or not category.strip()):
        raise ValueError(f"openverse query {position} has an empty category filter")
    return OpenverseQuery(
        q=text.strip(),
        domain=domain,
        license_filter=license_filter,
        max_results=max_results,
        source=source.strip() if isinstance(source, str) else None,
        category=category.strip() if isinstance(category, str) else None,
    )


def _license_claim_text(slug: str | None, version: str | None) -> str | None:
    """Turn an Openverse license slug and version into the raw claim the parser reads."""
    if not slug:
        return None
    normalised = slug.strip().lower()
    template = _LICENSE_TEXT_TEMPLATES.get(normalised)
    if template is None:
        return f"{normalised} {version}".strip() if version else normalised
    if "{version}" in template:
        return template.format(version=version) if version else template.split(" {", 1)[0]
    return template


def _as_int(value: object) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _page_url(settings: OpenverseSettings, query: OpenverseQuery, page: int) -> str:
    params = {
        "q": query.q,
        "license": query.license_filter,
        # The curriculum only admits commercial-use, modification-allowed licenses.
        "license_type": "commercial,modification",
        "page": page,
        "page_size": settings.page_size,
    }
    if query.source:
        params["source"] = query.source
    if query.category:
        params["category"] = query.category
    separator = "&" if "?" in settings.api_url else "?"
    return f"{settings.api_url}{separator}{urlencode(params)}"


#: Test seam: the process-wide opener used for both the token POST and searches.
_urlopen = urllib.request.urlopen


def _request_token(settings: OpenverseSettings) -> str | None:
    """Fetch a registered Openverse OAuth token from the client-credentials grant.

    Credentials come from the environment variables named by config, never from the
    repository. Any failure is logged and the adapter continues anonymously, so a
    missing or stale registration degrades rate limits instead of stopping a run.
    """
    client_id = os.environ.get(settings.client_id_env, "").strip()
    client_secret = os.environ.get(settings.client_secret_env, "").strip()
    if not client_id or not client_secret:
        return None
    form = urllib.parse.urlencode(
        {"grant_type": "client_credentials", "client_id": client_id, "client_secret": client_secret}
    ).encode("utf-8")
    request = urllib.request.Request(
        settings.token_url,
        data=form,
        headers={
            "User-Agent": settings.user_agent,
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
    )
    try:
        with _urlopen(request, timeout=settings.request_timeout) as response:
            payload = json.loads(response.read())
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
        logger.warning("Openverse OAuth registration failed (%s); continuing anonymously", error)
        return None
    token = payload.get("access_token") if isinstance(payload, dict) else None
    if not isinstance(token, str) or not token:
        logger.warning("Openverse OAuth token endpoint returned no access_token; continuing anonymously")
        return None
    logger.info("Openverse authenticated with the registered OAuth client")
    return token


def _fetch_json_http(
    url: str,
    *,
    settings: OpenverseSettings,
    limiter: HostRateLimiter,
    token: str | None = None,
) -> dict[str, Any]:
    """Fetch one page of search results through the shared HTTP layer."""
    headers = {"User-Agent": settings.user_agent, "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    last_error: str = "unknown"
    for attempt in range(3):
        limiter.wait(url)
        request = urllib.request.Request(url, headers=headers)
        try:
            with _urlopen(request, timeout=settings.request_timeout) as response:
                payload = response.read(_MAX_PAGE_BYTES)
        except urllib.error.HTTPError as error:
            retry_after = _retry_after_seconds(error.headers)
            last_error = f"http_{error.code}"
            if error.code == 429 and attempt < 2:
                time.sleep(retry_after or 5.0)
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
    value = None
    if headers is not None and hasattr(headers, "get"):
        value = headers.get("Retry-After")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _load_page(fetcher: JsonFetcher, url: str) -> dict[str, Any]:
    """Fetch one page, turning transport failures into actionable errors."""
    try:
        return fetcher(url)
    except DownloadError as error:
        if error.code == "http_401":
            raise RuntimeError(
                f"Openverse refused the anonymous request at {url}: anonymous access allows page_size <= "
                f"{ANONYMOUS_MAX_PAGE_SIZE} and pagination depth <= {ANONYMOUS_MAX_DEPTH}; lower openverse.page_size "
                "or a query's max_results"
            ) from error
        raise RuntimeError(f"Openverse metadata request failed ({error.code}) at {url}: {error.detail}") from error


def _candidate(result: Mapping[str, Any], query: OpenverseQuery, policy: LicensePolicy) -> CandidateImage | None:
    """Map one Openverse result to a candidate; None when it cannot be attributed."""
    openverse_id = result.get("id")
    if not isinstance(openverse_id, str) or not openverse_id:
        raise RuntimeError("Openverse returned a result without an id")
    source_url = result.get("foreign_landing_url") or result.get("detail_url")
    file_url = result.get("url")
    if not source_url or not file_url:
        logger.warning("skipping Openverse result %s without a landing page or file URL", openverse_id)
        return None
    license_info = build_license_info(
        _license_claim_text(result.get("license"), result.get("license_version")),
        policy=policy,
        source=ImageSource.OPENVERSE,
        verification_method=VerificationMethod.AGGREGATOR,
    )
    attribution = compose_attribution(
        author=result.get("creator"),
        credit=result.get("attribution"),
        license_info=license_info,
        source_url=str(source_url),
        source_name=SOURCE_DISPLAY_NAMES[ImageSource.OPENVERSE],
    )
    tags = [str(tag["name"]) for tag in result.get("tags") or [] if isinstance(tag, Mapping) and tag.get("name")]
    categories = [str(result["category"])] if result.get("category") else []
    source_metadata = {
        "openverse_id": openverse_id,
        "provider": str(result.get("source") or result.get("provider") or ""),
        "license_slug": str(result.get("license") or ""),
        "license_version": str(result.get("license_version") or ""),
        "license_url": str(result.get("license_url") or ""),
        "detail_url": str(result.get("detail_url") or ""),
    }
    return CandidateImage(
        domain=query.domain,
        source=ImageSource.OPENVERSE,
        source_key=openverse_id,
        source_url=str(source_url),
        file_url=str(file_url),
        license=license_info,
        attribution=attribution,
        source_query=query.q,
        mime=_MIME_TYPES.get(str(result.get("filetype") or "").lower()),
        width=_as_int(result.get("width")),
        height=_as_int(result.get("height")),
        bytes=_as_int(result.get("filesize")),
        caption=str(result["title"]) if result.get("title") else None,
        categories=categories,
        tags=tags,
        source_metadata=source_metadata,
    )


class OpenverseAdapter(SourceAdapter):
    """Openverse search across its CC0, public-domain and CC BY/SA catalogue."""

    name = ImageSource.OPENVERSE

    def __init__(self, config: ResolvedConfig, *, fetch_json: JsonFetcher | None = None) -> None:
        """Validate the `openverse` section now, so a malformed config fails before a run starts."""
        OpenverseSettings.from_config(config)
        self._fetch_json = fetch_json

    def iter_candidates(self, config: ResolvedConfig, policy: LicensePolicy) -> Iterator[CandidateImage]:
        """Yield each result once, honouring page-size and depth limits per query."""
        settings = OpenverseSettings.from_config(config)
        limiter = HostRateLimiter(settings.max_api_interval_seconds)
        token = _request_token(settings) if self._fetch_json is None else None
        fetcher: JsonFetcher = self._fetch_json or partial(
            _fetch_json_http, settings=settings, limiter=limiter, token=token
        )
        seen: set[str] = set()
        for query in settings.queries:
            yield from self._iter_query(query, settings, policy, fetcher, seen, authenticated=token is not None)

    def _iter_query(
        self,
        query: OpenverseQuery,
        settings: OpenverseSettings,
        policy: LicensePolicy,
        fetcher: JsonFetcher,
        seen: set[str],
        *,
        authenticated: bool = False,
    ) -> Iterator[CandidateImage]:
        budget = query.max_results if authenticated else min(query.max_results, ANONYMOUS_MAX_DEPTH)
        if not authenticated and query.max_results > ANONYMOUS_MAX_DEPTH:
            logger.warning(
                "openverse query %r asks for %d results; anonymous access caps a query at %d",
                query.q,
                query.max_results,
                ANONYMOUS_MAX_DEPTH,
            )
        page_count = math.ceil(budget / settings.page_size)
        emitted = 0
        for page in range(1, page_count + 1):
            payload = _load_page(fetcher, _page_url(settings, query, page))
            results = payload.get("results") or []
            for result in results:
                candidate = _candidate(result, query, policy)
                if candidate is None or candidate.source_key in seen:
                    continue
                seen.add(candidate.source_key)
                yield candidate
                emitted += 1
                if emitted >= budget:
                    return
            if len(results) < settings.page_size:
                return
