"""Wikimedia Commons source adapter: discovery, metadata, license and Thai context.

Discovery streams file titles from `deepcat` search pages and a breadth-first
category traversal; batched `imageinfo` calls then turn titles into
`CandidateImage` records with source-API-verified license claims, bounded-size
thumbnail URLs, attribution and Thai evidence. HTTP lives behind the injectable
`WikimediaClient`, which serializes calls and enforces the API's polite spacing.
"""

from __future__ import annotations

import html
import json
import logging
import math
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ...config import ConfigError, ResolvedConfig
from ...schemas import Domain, GeoInfo, ImageSource, ThaiRelevance, VerificationMethod
from .base import SOURCE_DISPLAY_NAMES, CandidateImage, SourceAdapter
from .license import LicensePolicy, build_license_info, compose_attribution

logger = logging.getLogger(__name__)

#: Commons mimes whose bytes the frozen validation stage accepts; other bitmaps
#: (TIFF, SVG, PDF) are skipped because a thumbnail would change the mime.
BITMAP_MIMES = frozenset({"image/jpeg", "image/png", "image/webp"})

#: Thailand's bounding box as (south, west, north, east) degrees.
THAILAND_BOUNDS = (5.6, 97.3, 20.5, 105.7)


def _titles_chars(batch: Sequence[_DiscoveredTitle]) -> int:
    """Percent-encoded length of the `titles=` parameter the batch would produce."""
    return sum(len(urllib.parse.quote(item.title, safe="")) for item in batch) + max(0, len(batch) - 1)


#: Script and place-name signals that make a Commons file Thai-relevant.
THAI_SCRIPT_RE = re.compile("[\u0e00-\u0e7f]")
THAI_PLACE_MARKERS = (
    "thailand",
    "thai",
    "bangkok",
    "chiang mai",
    "chiang rai",
    "phuket",
    "krabi",
    "ayutthaya",
    "pattaya",
    "khon kaen",
    "hat yai",
    "sukhothai",
    "kanchanaburi",
    "hua hin",
    "samui",
    "chonburi",
    "phitsanulok",
    "udon thani",
    "ubon ratchathani",
    "nakhon",
    "surat thani",
    "trang",
    "rayong",
    "mae hong son",
    "pattani",
    "yala",
    "narathiwat",
    "isan",
    "siam",
)

#: MediaWiki Action API limits the adapter must respect.
MAX_INFO_TITLES = 50
#: Commons answers an imageinfo request whose title list makes the URL too long with
#: HTTP 414 (URI Too Long); long Thai file names can do that well below 50 titles.
MAX_INFO_TITLE_CHARS = 6_000
#: MediaWiki's GeoSearch caps one call at this many results and rejects bounding
#: boxes larger than a small cell ("toobig"); the grid splits cells instead.
GEOSEARCH_LIMIT = 500
GEOSEARCH_MAX_SPLIT_DEPTH = 3
GEOSEARCH_NAMESPACE = 6
#: CirrusSearch rejects bursts with these codes; the geo sweep retries with a long
#: backoff, because the search cluster is shared and throttles per client.
GEOSEARCH_BUSY_CODES = frozenset({"cirrussearch-too-busy-error", "ratelimited", "maxlag", "http_429"})
GEOSEARCH_BUSY_BACKOFFS = (20.0, 40.0, 80.0)
SEARCH_PAGE_SIZE = 500
SEARCH_OFFSET_LIMIT = 10_000
CATEGORY_PAGE_SIZE = 500
MAX_CATEGORY_PAGES = 4
MAX_CATEGORY_DEPTH = 3

RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_DEGREE_RE = re.compile(r"^\s*([-+]?\d+(?:\.\d+)?)\s*$")
_DMS_RE = re.compile(
    r"^\s*(?P<dms>([-+]?\d+(?:\.\d+)?)\s*°\s*(?:(\d+(?:\.\d+)?)\s*['′]\s*)?"
    r"(?:(\d+(?:\.\d+)?)\s*[\"″]\s*)?)\s*(?P<hemisphere>[NSEW])?\s*$",
    re.IGNORECASE,
)


class WikimediaApiError(RuntimeError):
    """A Commons API call failed; `code` is stable for logs and tests."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


class WikimediaMetadataError(RuntimeError):
    """An imageinfo page did not carry the fields a candidate record needs."""


def clean_html(value: str | None) -> str | None:
    """Strip HTML tags and unescape entities from an extmetadata value."""
    if value is None:
        return None
    cleaned = _WHITESPACE_RE.sub(" ", html.unescape(_HTML_TAG_RE.sub("", value))).strip()
    return cleaned or None


def parse_coordinate(value: Any) -> float | None:
    """Parse a decimal or degree-minute-second coordinate; None when unreadable."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    decimal = _DEGREE_RE.match(text)
    if decimal is not None:
        return float(decimal.group(1))
    match = _DMS_RE.match(text)
    if match is None or match.group(2) is None:
        return None
    degrees = float(match.group(2))
    minutes = float(match.group(3) or 0.0)
    seconds = float(match.group(4) or 0.0)
    result = abs(degrees) + minutes / 60.0 + seconds / 3600.0
    if degrees < 0 or (match.group("hemisphere") or "").upper() in ("S", "W"):
        result = -result
    return result


def in_thailand(latitude: float, longitude: float) -> bool:
    """Whether a coordinate falls inside Thailand's bounding box."""
    south, west, north, east = THAILAND_BOUNDS
    return south <= latitude <= north and west <= longitude <= east


def names_thai_place(text: str | None) -> bool:
    """Whether a category, query or label names Thailand or a Thai locality."""
    if not text:
        return False
    lowered = text.lower()
    return any(marker in lowered for marker in THAI_PLACE_MARKERS)


def build_thai_context(
    *,
    categories: Sequence[str] = (),
    text_fields: Iterable[tuple[str, str | None]] = (),
    query_texts: Iterable[str | None] = (),
    latitude: float | None = None,
    longitude: float | None = None,
    gps_source: str = "source metadata",
) -> tuple[GeoInfo | None, ThaiRelevance]:
    """Derive geographic and Thai-relevance evidence from source metadata."""
    if (
        latitude is not None
        and longitude is not None
        and not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0)
    ):
        logger.warning("ignoring out-of-range GPS coordinates %s,%s", latitude, longitude)
        latitude = longitude = None
    evidence: list[str] = []
    culturally_thai = False
    category = next((name for name in categories if names_thai_place(name)), None)
    if category is not None:
        evidence.append(f"category names Thailand: {category}")
        culturally_thai = True
    for field_name, value in text_fields:
        if value and THAI_SCRIPT_RE.search(value):
            evidence.append(f"Thai script in {field_name}")
            culturally_thai = True
    query = next((text for text in query_texts if names_thai_place(text)), None)
    if query is not None:
        evidence.append(f"discovery query names Thailand: {query}")
    geo: GeoInfo | None = None
    geographically_thai = False
    outside_thailand = False
    if latitude is not None and longitude is not None:
        coordinates = f"{latitude:.5f}, {longitude:.5f}"
        geographically_thai = in_thailand(latitude, longitude)
        outside_thailand = not geographically_thai
        geo = GeoInfo(
            country_code="TH" if geographically_thai else None,
            latitude=latitude,
            longitude=longitude,
            evidence=[f"GPS {coordinates} from {gps_source}"],
        )
        if geographically_thai:
            evidence.append(f"GPS {coordinates} inside the Thailand bounding box")
        else:
            evidence.append(f"GPS {coordinates} outside the Thailand bounding box")
    if outside_thailand and culturally_thai:
        label = "thai_context"
    elif geographically_thai or culturally_thai or query is not None:
        label = "thai"
    elif outside_thailand:
        label = "not_thai"
    else:
        label = "unknown"
    return geo, ThaiRelevance(label=label, cultural_relevance=culturally_thai, evidence=evidence)


def _compact_metadata(values: Mapping[str, Any]) -> dict[str, str]:
    """Drop empty values and stringify the rest for CandidateImage.source_metadata."""
    return {key: str(value) for key, value in values.items() if value not in (None, "")}


def _ext_value(extmetadata: Mapping[str, Any], key: str) -> str | None:
    """Unwrap one extmetadata entry; hidden values are still real evidence."""
    entry = extmetadata.get(key)
    if not isinstance(entry, Mapping):
        return None
    value = entry.get("value")
    return None if value is None else str(value)


def _title_key(title: str) -> str:
    return title.replace("_", " ").strip()


def _category_name(title: str) -> str:
    name = title.removeprefix("Category:")
    return _title_key(name)


def _same_file_path(first: str, second: str) -> bool:
    """Whether two rendition URLs point at the same original file path."""
    return urllib.parse.urlsplit(first).path == urllib.parse.urlsplit(second).path


#: Thumbnail widths Wikimedia production renders; a direct request for any other
#: width is rejected with HTTP 400 ("Use thumbnail sizes listed on ...").
STANDARD_THUMB_WIDTHS: tuple[int, ...] = (500, 960, 1280, 1920, 3840)
#: Originals narrower than this cannot pass the stored-image validation floor, so a
#: fallback for them is skipped instead of upscaled into a blurry file.
MIN_STORED_ORIGINAL_WIDTH = 640


def _standard_thumb_width(requested: int) -> int:
    """Round a requested width up to a Wikimedia-production thumbnail size."""
    for width in STANDARD_THUMB_WIDTHS:
        if width >= requested:
            return width
    return STANDARD_THUMB_WIDTHS[-1]


def _scaled_thumb_url(original_url: str, target_width: int) -> str | None:
    """Build Commons' canonical scaled-thumbnail URL for an original, when possible."""
    parts = urllib.parse.urlsplit(original_url)
    marker = "/wikipedia/commons/"
    if marker not in parts.path:
        return None
    relative = parts.path.split(marker, 1)[1]
    segments = relative.split("/")
    if len(segments) < 3 or not segments[-1]:
        return None
    filename = segments[-1]
    prefix = "/".join(segments[:-1])
    return f"{parts.scheme}://{parts.netloc}/wikipedia/commons/thumb/{prefix}/{filename}/{target_width}px-{filename}"


def _retry_after_seconds(headers: Any) -> float | None:
    value = headers.get("Retry-After") if hasattr(headers, "get") else None
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _unverified_ssl_context() -> ssl.SSLContext:
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


class WikimediaClient:
    """One-in-flight, minimum-interval JSON client for the Commons Action API."""

    def __init__(
        self,
        *,
        api_url: str,
        user_agent: str,
        min_interval_seconds: float = 1.1,
        timeout_seconds: float = 30.0,
        verify_ssl: bool = True,
        max_retries: int = 3,
    ) -> None:
        if not api_url:
            raise ValueError("Wikimedia api_url must be set")
        if not user_agent:
            raise ValueError("Wikimedia user_agent must identify the crawler with contact information")
        if min_interval_seconds < 0.0:
            raise ValueError("Wikimedia min_interval_seconds must be non-negative")
        if timeout_seconds <= 0.0:
            raise ValueError("Wikimedia request timeout must be positive")
        if max_retries < 0:
            raise ValueError("Wikimedia max_retries must be non-negative")
        self._api_url = api_url
        self._user_agent = user_agent
        self._min_interval = min_interval_seconds
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._ssl_context = None if verify_ssl else _unverified_ssl_context()
        self._lock = threading.Lock()
        self._last_request_at: float | None = None

    def get_json(self, params: Mapping[str, Any]) -> dict[str, Any]:
        """Fetch one API response; API calls never run concurrently."""
        query = urllib.parse.urlencode({"format": "json", **params})
        request = urllib.request.Request(
            f"{self._api_url}?{query}",
            headers={"User-Agent": self._user_agent, "Accept": "application/json"},
        )
        with self._lock:
            return self._get_json_locked(request)

    def _get_json_locked(self, request: urllib.request.Request) -> dict[str, Any]:
        failure: WikimediaApiError | None = None
        for attempt in range(self._max_retries + 1):
            self._wait_for_slot()
            retry_after: float | None = None
            try:
                with urllib.request.urlopen(request, timeout=self._timeout, context=self._ssl_context) as response:
                    payload = response.read()
            except urllib.error.HTTPError as error:
                failure = WikimediaApiError(f"http_{error.code}", f"HTTP {error.code}: {error.reason}")
                if error.code not in RETRYABLE_STATUS:
                    raise failure from error
                retry_after = _retry_after_seconds(error.headers)
                error.close()
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                failure = WikimediaApiError("connection", str(error))
            else:
                return self._decode(payload)
            self._backoff(attempt, retry_after)
        assert failure is not None
        raise failure

    def _decode(self, payload: bytes) -> dict[str, Any]:
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as error:
            raise WikimediaApiError("invalid_json", f"Commons returned non-JSON: {error}") from error
        if not isinstance(data, dict):
            raise WikimediaApiError("invalid_json", f"Commons returned {type(data).__name__}, expected an object")
        api_error = data.get("error")
        if isinstance(api_error, Mapping):
            code = str(api_error.get("code", "api_error"))
            raise WikimediaApiError(code, str(api_error.get("info", "")))
        return data

    def _wait_for_slot(self) -> None:
        if self._last_request_at is not None:
            delay = self._min_interval - (time.monotonic() - self._last_request_at)
            if delay > 0.0:
                time.sleep(delay)
        self._last_request_at = time.monotonic()

    def _backoff(self, attempt: int, retry_after: float | None) -> None:
        if attempt >= self._max_retries:
            return
        delay = retry_after if retry_after is not None else min(60.0, 2.0 * (2**attempt))
        time.sleep(delay)


@dataclass(frozen=True, kw_only=True)
class _SearchPlan:
    domain: Domain
    search: str
    max_results: int


@dataclass(frozen=True, kw_only=True)
class _CategoryPlan:
    domain: Domain
    category: str
    max_depth: int
    max_files: int
    max_categories: int


@dataclass(frozen=True, kw_only=True)
class _GeoGridPlan:
    """A rectangular GeoSearch sweep: start cells from `regions`, split dense ones."""

    domain: Domain
    regions: tuple[tuple[float, float, float, float], ...]
    cell_degrees: float
    max_cells: int
    max_results: int
    max_split_depth: int
    api_interval_seconds: float = 3.0


@dataclass(frozen=True, kw_only=True)
class _WikimediaSettings:
    api_url: str
    user_agent: str
    thumb_width: int
    min_api_interval_seconds: float
    request_timeout: float
    verify_ssl: bool
    max_files_per_query: int
    queries: tuple[_SearchPlan, ...]
    category_roots: tuple[_CategoryPlan, ...]
    geo_grids: tuple[_GeoGridPlan, ...]


@dataclass(frozen=True, kw_only=True)
class _DiscoveredTitle:
    title: str
    domain: Domain
    source_query: str
    category_path: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class _Rendition:
    file_url: str
    width: int
    height: int
    bytes: int | None
    scaled: bool
    original_width: int
    original_height: int


_SETTINGS_KEYS = frozenset(
    {
        "api_url",
        "user_agent",
        "thumb_width",
        "min_api_interval_seconds",
        "request_timeout",
        "verify_ssl",
        "max_files_per_query",
        "queries",
        "category_roots",
        "geo_grids",
    }
)
_QUERY_KEYS = frozenset({"domain", "search", "max_results"})
_ROOT_KEYS = frozenset({"domain", "category", "max_depth", "max_files", "max_categories"})
_GEO_KEYS = frozenset(
    {"domain", "regions", "cell_degrees", "max_cells", "max_results", "max_split_depth", "api_interval_seconds"}
)
_GEO_REGION_KEYS = frozenset({"south", "west", "north", "east"})


def _refuse_unknown_keys(mapping: Mapping[str, Any], known: frozenset[str], context: str) -> None:
    unknown = sorted(set(mapping) - known)
    if unknown:
        raise ConfigError(f"unknown {context} config key(s): {unknown}")


def _require_positive_int(value: Any, context: str, *, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{context} must be a positive integer, got {value!r}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{context} must be at most {maximum}, got {value}")
    return value


def _require_positive_float(value: Any, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise ConfigError(f"{context} must be a positive number, got {value!r}")
    return float(value)


def _require_string(mapping: Mapping[str, Any], key: str, context: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{context}.{key} must be a non-empty string")
    return value.strip()


def _require_domain(value: Any, context: str) -> Domain:
    try:
        return Domain(value)
    except ValueError as error:
        valid = ", ".join(domain.value for domain in Domain)
        raise ConfigError(f"{context}.domain must be one of {valid}, got {value!r}") from error


def _parse_search_plan(entry: Any, index: int, default_max: int) -> _SearchPlan:
    if not isinstance(entry, Mapping):
        raise ConfigError(f"wikimedia.queries[{index}] must be a mapping")
    _refuse_unknown_keys(entry, _QUERY_KEYS, f"wikimedia.queries[{index}]")
    return _SearchPlan(
        domain=_require_domain(entry.get("domain"), f"wikimedia.queries[{index}]"),
        search=_require_string(entry, "search", f"wikimedia.queries[{index}]"),
        max_results=_require_positive_int(
            entry.get("max_results", default_max), f"wikimedia.queries[{index}].max_results"
        ),
    )


def _parse_category_plan(entry: Any, index: int, default_max: int) -> _CategoryPlan:
    context = f"wikimedia.category_roots[{index}]"
    if not isinstance(entry, Mapping):
        raise ConfigError(f"{context} must be a mapping")
    _refuse_unknown_keys(entry, _ROOT_KEYS, context)
    raw_category = _require_string(entry, "category", context)
    category = raw_category.removeprefix("Category:").strip()
    if not category:
        raise ConfigError(f"{context}.category must name a category")
    max_depth = _require_positive_int(
        entry.get("max_depth", MAX_CATEGORY_DEPTH), f"{context}.max_depth", maximum=MAX_CATEGORY_DEPTH
    )
    return _CategoryPlan(
        domain=_require_domain(entry.get("domain"), context),
        category=category,
        max_depth=max_depth,
        max_files=_require_positive_int(entry.get("max_files", default_max), f"{context}.max_files"),
        max_categories=_require_positive_int(entry.get("max_categories", 100), f"{context}.max_categories"),
    )


def _split_geo_cell(
    south: float, west: float, north: float, east: float, depth: int
) -> list[tuple[float, float, float, float, int]]:
    """Split one GeoSearch cell into four quadrants at the next depth."""
    mid_lat = (south + north) / 2.0
    mid_lon = (west + east) / 2.0
    return [
        (south, west, mid_lat, mid_lon, depth + 1),
        (south, mid_lon, mid_lat, east, depth + 1),
        (mid_lat, west, north, mid_lon, depth + 1),
        (mid_lat, mid_lon, north, east, depth + 1),
    ]


def _require_float(mapping: Mapping[str, Any], key: str, context: str) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{context}.{key} must be a number, got {value!r}")
    return float(value)


def _parse_geo_grid(entry: Any, index: int) -> _GeoGridPlan:
    context = f"wikimedia.geo_grids[{index}]"
    if not isinstance(entry, Mapping):
        raise ConfigError(f"{context} must be a mapping")
    _refuse_unknown_keys(entry, _GEO_KEYS, context)
    raw_regions = entry.get("regions")
    if not isinstance(raw_regions, list) or not raw_regions:
        raise ConfigError(f"{context}.regions must be a non-empty list of bounding boxes")
    regions: list[tuple[float, float, float, float]] = []
    for position, raw_region in enumerate(raw_regions):
        region_context = f"{context}.regions[{position}]"
        if not isinstance(raw_region, Mapping):
            raise ConfigError(f"{region_context} must be a mapping")
        _refuse_unknown_keys(raw_region, _GEO_REGION_KEYS, region_context)
        south = _require_float(raw_region, "south", region_context)
        west = _require_float(raw_region, "west", region_context)
        north = _require_float(raw_region, "north", region_context)
        east = _require_float(raw_region, "east", region_context)
        if not (-90.0 <= south < north <= 90.0):
            raise ConfigError(f"{region_context} needs -90 <= south < north <= 90")
        if not (-180.0 <= west < east <= 180.0):
            raise ConfigError(f"{region_context} needs -180 <= west < east <= 180")
        regions.append((south, west, north, east))
    cell_degrees = _require_float(entry, "cell_degrees", context)
    if not 0.01 <= cell_degrees <= 0.5:
        raise ConfigError(f"{context}.cell_degrees must be within [0.01, 0.5], got {cell_degrees}")
    max_results = _require_positive_int(
        entry.get("max_results", GEOSEARCH_LIMIT), f"{context}.max_results", maximum=GEOSEARCH_LIMIT
    )
    max_split_depth = entry.get("max_split_depth", 2)
    if (
        isinstance(max_split_depth, bool)
        or not isinstance(max_split_depth, int)
        or not 0 <= max_split_depth <= GEOSEARCH_MAX_SPLIT_DEPTH
    ):
        raise ConfigError(f"{context}.max_split_depth must be an integer within [0, {GEOSEARCH_MAX_SPLIT_DEPTH}]")
    api_interval = entry.get("api_interval_seconds", 3.0)
    if isinstance(api_interval, bool) or not isinstance(api_interval, int | float) or not 0.0 <= api_interval <= 60.0:
        raise ConfigError(f"{context}.api_interval_seconds must be within [0, 60]")
    return _GeoGridPlan(
        domain=_require_domain(entry.get("domain"), context),
        regions=tuple(regions),
        cell_degrees=cell_degrees,
        max_cells=_require_positive_int(entry.get("max_cells", 200), f"{context}.max_cells"),
        max_results=max_results,
        max_split_depth=max_split_depth,
        api_interval_seconds=float(api_interval),
    )


def parse_wikimedia_settings(section: Mapping[str, Any]) -> _WikimediaSettings:
    """Validate the `wikimedia` config section and freeze it into typed settings."""
    _refuse_unknown_keys(section, _SETTINGS_KEYS, "wikimedia")
    user_agent = _require_string(section, "user_agent", "wikimedia")
    if "contact:" not in user_agent.lower() and "@" not in user_agent:
        logger.warning("wikimedia.user_agent carries no contact information; Commons may throttle the crawler")
    max_files_per_query = _require_positive_int(
        section.get("max_files_per_query", 200), "wikimedia.max_files_per_query"
    )
    raw_queries = section.get("queries", [])
    raw_roots = section.get("category_roots", [])
    raw_geo = section.get("geo_grids", [])
    if not isinstance(raw_queries, list) or not isinstance(raw_roots, list):
        raise ConfigError("wikimedia.queries and wikimedia.category_roots must be lists")
    if not isinstance(raw_geo, list):
        raise ConfigError("wikimedia.geo_grids must be a list")
    verify_ssl = section.get("verify_ssl", True)
    if not isinstance(verify_ssl, bool):
        raise ConfigError(f"wikimedia.verify_ssl must be a boolean, got {verify_ssl!r}")
    interval = section.get("min_api_interval_seconds", 1.1)
    if isinstance(interval, bool) or not isinstance(interval, int | float) or interval < 0.0:
        raise ConfigError(f"wikimedia.min_api_interval_seconds must be a non-negative number, got {interval!r}")
    return _WikimediaSettings(
        api_url=_require_string(section, "api_url", "wikimedia"),
        user_agent=user_agent,
        thumb_width=_require_positive_int(section.get("thumb_width", 1280), "wikimedia.thumb_width"),
        min_api_interval_seconds=float(interval),
        request_timeout=_require_positive_float(section.get("request_timeout", 30.0), "wikimedia.request_timeout"),
        verify_ssl=verify_ssl,
        max_files_per_query=max_files_per_query,
        queries=tuple(
            _parse_search_plan(entry, index, max_files_per_query) for index, entry in enumerate(raw_queries)
        ),
        category_roots=tuple(
            _parse_category_plan(entry, index, max_files_per_query) for index, entry in enumerate(raw_roots)
        ),
        geo_grids=tuple(_parse_geo_grid(entry, index) for index, entry in enumerate(raw_geo)),
    )


def _gps_coordinates(
    info: Mapping[str, Any], extmetadata: Mapping[str, Any]
) -> tuple[float | None, float | None, str]:
    """Read decimal GPS coordinates, preferring extmetadata over raw EXIF."""
    latitude = parse_coordinate(_ext_value(extmetadata, "GPSLatitude"))
    longitude = parse_coordinate(_ext_value(extmetadata, "GPSLongitude"))
    if latitude is not None and longitude is not None:
        return latitude, longitude, "Commons extmetadata GPS"
    exif = info.get("metadata")
    if isinstance(exif, list):
        by_name = {
            str(entry.get("name")): entry.get("value")
            for entry in exif
            if isinstance(entry, Mapping) and entry.get("name")
        }
        exif_latitude = parse_coordinate(by_name.get("GPSLatitude"))
        exif_longitude = parse_coordinate(by_name.get("GPSLongitude"))
        if exif_latitude is not None and exif_longitude is not None:
            return exif_latitude, exif_longitude, "EXIF metadata GPS"
    return None, None, "Commons metadata"


def _resolve_rendition(
    info: Mapping[str, Any], thumb_width: int, original_url: str, width: int, height: int
) -> _Rendition | None:
    """Pick a bounded-size rendition; None means the image is too narrow to store.

    Guards Commons' unscaled-thumbnail fallback: when the API reports that the
    original is not wider than the requested rendition, the original URL would be
    fetched instead, and Wikimedia answers original-URL bot requests with HTTP 429.
    The adapter asks for a standard production-width rendition in that case.
    """
    thumb_url = info.get("thumburl")
    if isinstance(thumb_url, str) and thumb_url and not _same_file_path(thumb_url, original_url):
        thumb_width_reported = info.get("thumbwidth")
        thumb_height_reported = info.get("thumbheight")
        if not isinstance(thumb_width_reported, int) or thumb_width_reported <= 0:
            thumb_width_reported = thumb_width
        if not isinstance(thumb_height_reported, int) or thumb_height_reported <= 0:
            thumb_height_reported = max(1, round(height * thumb_width_reported / width))
        return _Rendition(
            file_url=thumb_url,
            width=thumb_width_reported,
            height=thumb_height_reported,
            bytes=None,
            scaled=True,
            original_width=width,
            original_height=height,
        )
    if width >= MIN_STORED_ORIGINAL_WIDTH:
        # Commons refuses to scale an image whose original is narrower than the
        # requested rendition and answers the original URL with HTTP 429. Ask for a
        # standard production width instead; those URLs render (and may upscale).
        target_width = _standard_thumb_width(thumb_width)
        fallback_url = _scaled_thumb_url(original_url, target_width)
        if fallback_url is not None:
            return _Rendition(
                file_url=fallback_url,
                width=target_width,
                height=max(1, round(height * target_width / width)),
                bytes=None,
                scaled=True,
                original_width=width,
                original_height=height,
            )
    return None


class WikimediaAdapter(SourceAdapter):
    """Yield license-verified Commons candidates for a configured query plan."""

    name = ImageSource.WIKIMEDIA_COMMONS

    def __init__(self, config: ResolvedConfig, client: WikimediaClient | None = None) -> None:
        self._settings = parse_wikimedia_settings(config.section("wikimedia"))
        self._client = client or WikimediaClient(
            api_url=self._settings.api_url,
            user_agent=self._settings.user_agent,
            min_interval_seconds=self._settings.min_api_interval_seconds,
            timeout_seconds=self._settings.request_timeout,
            verify_ssl=self._settings.verify_ssl,
        )
        self._seen_titles: set[str] = set()

    def iter_candidates(self, config: ResolvedConfig, policy: LicensePolicy) -> Iterator[CandidateImage]:
        """Yield candidates query by query, in configured order; each title once per run."""
        self._seen_titles = set()
        for plan in self._settings.queries:
            yield from self._iter_plan(self._search_titles(plan), policy)
        for root in self._settings.category_roots:
            yield from self._iter_plan(self._category_titles(root), policy)
        for grid in self._settings.geo_grids:
            yield from self._iter_plan(self._geo_titles(grid), policy)

    def _iter_plan(self, discovered: Iterator[_DiscoveredTitle], policy: LicensePolicy) -> Iterator[CandidateImage]:
        batch: list[_DiscoveredTitle] = []
        for item in discovered:
            if item.title in self._seen_titles:
                continue
            self._seen_titles.add(item.title)
            batch.append(item)
            if len(batch) >= MAX_INFO_TITLES or _titles_chars(batch) >= MAX_INFO_TITLE_CHARS:
                yield from self._fetch_candidates(batch, policy)
                batch = []
        if batch:
            yield from self._fetch_candidates(batch, policy)

    def _search_titles(self, plan: _SearchPlan) -> Iterator[_DiscoveredTitle]:
        params: dict[str, Any] = {
            "action": "query",
            "list": "search",
            "srnamespace": 6,
            "srsearch": plan.search,
        }
        delivered = 0
        while True:
            remaining = min(SEARCH_PAGE_SIZE, plan.max_results - delivered)
            if remaining <= 0:
                return
            request = {**params, "srlimit": remaining}
            data = self._client.get_json(request)
            results = data.get("query", {}).get("search", [])
            if not isinstance(results, list) or not results:
                return
            for result in results:
                title = result.get("title") if isinstance(result, Mapping) else None
                if isinstance(title, str) and title:
                    yield _DiscoveredTitle(title=title, domain=plan.domain, source_query=plan.search)
                delivered += 1
                if delivered >= plan.max_results:
                    return
            continuation = data.get("continue")
            if not isinstance(continuation, Mapping):
                return
            next_offset = int(continuation.get("sroffset", 0) or 0)
            if next_offset >= SEARCH_OFFSET_LIMIT:
                return
            params = {**params, **continuation}

    def _category_titles(self, root: _CategoryPlan) -> Iterator[_DiscoveredTitle]:
        queue: deque[tuple[str, int, tuple[str, ...]]] = deque([(root.category, 0, (root.category,))])
        visited: set[str] = set()
        expanded = 0
        delivered = 0
        while queue and delivered < root.max_files and expanded < root.max_categories:
            category, depth, path = queue.popleft()
            key = _title_key(category)
            if key in visited:
                continue
            visited.add(key)
            expanded += 1
            source_query = f"category:{root.category}"
            params: dict[str, Any] = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": f"Category:{category}",
                "cmtype": "file|subcat",
                "cmlimit": CATEGORY_PAGE_SIZE,
            }
            for _ in range(MAX_CATEGORY_PAGES):
                data = self._client.get_json(params)
                members = data.get("query", {}).get("categorymembers", [])
                if not isinstance(members, list) or not members:
                    break
                for member in members:
                    if not isinstance(member, Mapping):
                        continue
                    title = member.get("title")
                    if not isinstance(title, str) or not title:
                        continue
                    if member.get("ns") == 14:
                        if depth < root.max_depth and expanded + len(queue) < root.max_categories:
                            queue.append((_category_name(title), depth + 1, (*path, _category_name(title))))
                    elif member.get("ns") == 6:
                        yield _DiscoveredTitle(
                            title=title,
                            domain=root.domain,
                            source_query=source_query,
                            category_path=path,
                        )
                        delivered += 1
                        if delivered >= root.max_files:
                            return
                continuation = data.get("continue")
                if not isinstance(continuation, Mapping):
                    break
                params = {**params, **continuation}

    def _geo_titles(self, grid: _GeoGridPlan) -> Iterator[_DiscoveredTitle]:
        """Sweep `grid.regions` with GeoSearch; split dense or oversized cells.

        A cell is fetched at most once per run. A call that answers HTTP/API
        "toobig" or returns the full result cap is split into quadrants (up to
        `max_split_depth`) instead of silently dropping files; when a capped cell
        cannot be split further its results are still used.
        """
        cells: list[tuple[float, float, float, float, int]] = []
        for south, west, north, east in grid.regions:
            # The epsilon keeps exact multiples (0.1 / 0.05) from rounding up a row.
            rows = max(1, math.ceil((north - south) / grid.cell_degrees - 1e-9))
            columns = max(1, math.ceil((east - west) / grid.cell_degrees - 1e-9))
            for row in range(rows):
                cell_south = south + row * grid.cell_degrees
                cell_north = min(north, cell_south + grid.cell_degrees)
                for column in range(columns):
                    cell_west = west + column * grid.cell_degrees
                    cell_east = min(east, cell_west + grid.cell_degrees)
                    cells.append((cell_south, cell_west, cell_north, cell_east, 0))
        issued = 0
        position = 0
        skipped = 0
        last_request_at: float | None = None
        while position < len(cells) and issued < grid.max_cells:
            cell_south, cell_west, cell_north, cell_east, depth = cells[position]
            position += 1
            issued += 1
            bbox = f"{cell_north:.6f}|{cell_west:.6f}|{cell_south:.6f}|{cell_east:.6f}"
            params: dict[str, Any] = {
                "action": "query",
                "list": "geosearch",
                "gsnamespace": GEOSEARCH_NAMESPACE,
                "gslimit": grid.max_results,
                "gsbbox": bbox,
            }
            # GeoSearch is a CirrusSearch endpoint with a much tighter per-client
            # budget than imageinfo; pace it separately from the media-API client.
            if last_request_at is not None:
                pause = grid.api_interval_seconds - (time.monotonic() - last_request_at)
                if pause > 0.0:
                    time.sleep(pause)
            data: dict[str, Any] | None = None
            attempt = 0
            while True:
                try:
                    last_request_at = time.monotonic()
                    data = self._client.get_json(params)
                    break
                except WikimediaApiError as error:
                    if error.code == "toobig" and depth < grid.max_split_depth:
                        cells.extend(_split_geo_cell(cell_south, cell_west, cell_north, cell_east, depth))
                        data = None
                        break
                    if error.code in GEOSEARCH_BUSY_CODES and attempt < len(GEOSEARCH_BUSY_BACKOFFS):
                        delay = GEOSEARCH_BUSY_BACKOFFS[attempt]
                        attempt += 1
                        logger.warning("geo search busy (%s) for %s; retrying in %.0fs", error.code, bbox, delay)
                        time.sleep(delay)
                        continue
                    logger.warning("skipping geo cell %s: %s", bbox, error)
                    skipped += 1
                    data = None
                    break
            if data is None:
                continue
            results = data.get("query", {}).get("geosearch", [])
            if not isinstance(results, list):
                results = []
            if len(results) >= grid.max_results and depth < grid.max_split_depth:
                cells.extend(_split_geo_cell(cell_south, cell_west, cell_north, cell_east, depth))
                continue
            page = data
            while True:
                for result in page.get("query", {}).get("geosearch", []):
                    title = result.get("title") if isinstance(result, Mapping) else None
                    if isinstance(title, str) and title:
                        yield _DiscoveredTitle(
                            title=title,
                            domain=grid.domain,
                            source_query=f"geosearch:{cell_north:.3f},{cell_west:.3f},{cell_south:.3f},{cell_east:.3f}",
                        )
                continuation = page.get("continue")
                if not isinstance(continuation, Mapping) or issued >= grid.max_cells:
                    break
                params = {**params, **continuation}
                issued += 1
                page = self._client.get_json(params)
                last_request_at = time.monotonic()
        if skipped:
            logger.warning(
                "geo sweep skipped %d cell(s) after API throttling; raise api_interval_seconds if this repeats",
                skipped,
            )

    def _fetch_candidates(self, batch: Sequence[_DiscoveredTitle], policy: LicensePolicy) -> Iterator[CandidateImage]:
        if len(batch) > 1 and _titles_chars(batch) > MAX_INFO_TITLE_CHARS:
            split = len(batch) // 2
            yield from self._fetch_candidates(batch[:split], policy)
            yield from self._fetch_candidates(batch[split:], policy)
            return
        params = {
            "action": "query",
            "prop": "imageinfo",
            "iiprop": "url|size|mime|sha1|extmetadata|metadata",
            "iiurlwidth": self._settings.thumb_width,
            "titles": "|".join(item.title for item in batch),
        }
        data = self._client.get_json(params)
        query = data.get("query")
        pages: Any = query.get("pages", {}) if isinstance(query, Mapping) else {}
        entries = pages.values() if isinstance(pages, Mapping) else pages
        by_title: dict[str, Mapping[str, Any]] = {}
        for page in entries if isinstance(entries, Iterable) else ():
            if isinstance(page, Mapping) and isinstance(page.get("title"), str):
                by_title[_title_key(page["title"])] = page
        for item in batch:
            page = by_title.get(_title_key(item.title))
            if page is None or "missing" in page:
                continue
            candidate = self._candidate_from_page(page, item, policy)
            if candidate is not None:
                yield candidate

    def _candidate_from_page(
        self, page: Mapping[str, Any], item: _DiscoveredTitle, policy: LicensePolicy
    ) -> CandidateImage | None:
        page_title = str(page.get("title") or item.title)
        image_info = page.get("imageinfo")
        if not isinstance(image_info, list) or not image_info or not isinstance(image_info[0], Mapping):
            return None
        info = image_info[0]
        mime = str(info.get("mime") or "").lower()
        if mime not in BITMAP_MIMES:
            logger.debug("skipping %s: mime %r is not a supported bitmap", page_title, mime)
            return None
        description_url = info.get("descriptionurl")
        original_url = info.get("url")
        width = info.get("width")
        height = info.get("height")
        if not description_url or not isinstance(description_url, str):
            raise WikimediaMetadataError(f"Wikimedia imageinfo for {page_title!r} has no page URL")
        if not original_url or not isinstance(original_url, str):
            raise WikimediaMetadataError(f"Wikimedia imageinfo for {page_title!r} has no original file URL")
        if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
            raise WikimediaMetadataError(f"Wikimedia imageinfo for {page_title!r} has no valid dimensions")
        extmetadata = info.get("extmetadata")
        ext = extmetadata if isinstance(extmetadata, Mapping) else {}
        short_name = _ext_value(ext, "LicenseShortName")
        license_code = _ext_value(ext, "License")
        raw_license = short_name or license_code
        license_info = build_license_info(
            raw_license,
            policy=policy,
            source=ImageSource.WIKIMEDIA_COMMONS,
            verification_method=VerificationMethod.SOURCE_API,
        )
        if license_info.id == "unknown":
            logger.info("skipping %s: unparseable license claim %r", page_title, raw_license)
            return None
        artist = clean_html(_ext_value(ext, "Artist"))
        credit = clean_html(_ext_value(ext, "Credit"))
        description = clean_html(_ext_value(ext, "ImageDescription"))
        object_name = clean_html(_ext_value(ext, "ObjectName"))
        categories = list(item.category_path)
        for name in (_ext_value(ext, "Categories") or "").split("|"):
            cleaned = _title_key(name)
            if cleaned and cleaned not in categories:
                categories.append(cleaned)
        latitude, longitude, gps_source = _gps_coordinates(info, ext)
        geo, thai_relevance = build_thai_context(
            categories=categories,
            text_fields=(("title", page_title), ("description", description), ("artist", artist)),
            query_texts=(item.source_query,),
            latitude=latitude,
            longitude=longitude,
            gps_source=gps_source,
        )
        rendition = _resolve_rendition(info, self._settings.thumb_width, original_url, width, height)
        if rendition is None:
            logger.info("skipping %s: original %dx%d cannot yield a stored rendition", page_title, width, height)
            return None
        metadata = _compact_metadata(
            {
                "pageid": page.get("pageid"),
                "sha1": info.get("sha1"),
                "license_code": license_code,
                "license_short_name": short_name,
                "artist": artist,
                "credit": credit,
                "object_name": object_name,
                "date_time_original": _ext_value(ext, "DateTimeOriginal") or _ext_value(ext, "DateTime"),
                "categories": "|".join(categories),
                "original_width": rendition.original_width,
                "original_height": rendition.original_height,
                "modification": f"scaled to {rendition.width}px wide" if rendition.scaled else None,
            }
        )
        return CandidateImage(
            domain=item.domain,
            source=ImageSource.WIKIMEDIA_COMMONS,
            source_key=page_title,
            source_url=description_url,
            file_url=rendition.file_url,
            license=license_info,
            attribution=compose_attribution(
                author=artist,
                credit=credit,
                license_info=license_info,
                source_url=description_url,
                source_name=SOURCE_DISPLAY_NAMES[ImageSource.WIKIMEDIA_COMMONS],
            ),
            source_query=item.source_query,
            mime=mime,
            width=rendition.width,
            height=rendition.height,
            bytes=rendition.bytes,
            caption=object_name,
            description=description,
            categories=categories,
            geo=geo,
            thai_relevance=thai_relevance,
            source_metadata=metadata,
        )
