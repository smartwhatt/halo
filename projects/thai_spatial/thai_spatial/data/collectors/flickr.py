"""Flickr source adapter: key-gated license-filtered search and geo discovery.

Flickr's own API is authoritative for the license it returns, so every hit maps
its numeric license id to a canonical claim and the allowlist decides. Search
results are pre-filtered by the license parameter, paginated to Flickr's 4000-hit
cap, and turned into `CandidateImage` records with photo-page attribution,
bounded-size static URLs and Thai evidence. HTTP stays behind the injectable
`FlickrClient`; a missing key refuses the source and a third-party access refusal
stops discovery gracefully instead of crashing a multi-source run.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from ...config import ConfigError, ResolvedConfig, require_env
from ...schemas import Domain, ImageSource, VerificationMethod
from .base import SOURCE_DISPLAY_NAMES, CandidateImage, SourceAdapter
from .license import LicensePolicy, build_license_info, compose_attribution
from .wikimedia import build_thai_context, clean_html, parse_coordinate

logger = logging.getLogger(__name__)

DEFAULT_API_URL = "https://api.flickr.com/services/rest/"
DEFAULT_API_KEY_ENV = "FLICKR_API_KEY"
DEFAULT_USER_AGENT = "thai-spatial-collector/0.1 (Halo Competition image collection)"
DEFAULT_LICENSE_IDS = (4, 9, 10, 11)
MAX_RESULTS_PER_SEARCH = 4000
MAX_GEO_RADIUS_KM = 32.0
MAX_GEO_PER_PAGE = 250
MAX_PER_PAGE = 500
GRACEFUL_API_ERROR_CODES = frozenset({4, 22, 100})
RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})

#: Flickr license id -> raw allowance claim; None-ish ids cannot be collected.
FLICKR_LICENSE_RAW: dict[int, str] = {
    1: "Creative Commons Attribution-NonCommercial-ShareAlike 2.0",
    2: "Creative Commons Attribution-NonCommercial 2.0",
    3: "Creative Commons Attribution-NonCommercial-NoDerivatives 2.0",
    4: "Creative Commons Attribution 2.0",
    5: "Creative Commons Attribution-ShareAlike 2.0",
    6: "Creative Commons Attribution-NoDerivatives 2.0",
    7: "Public domain (No known copyright restrictions)",
    8: "Public domain (United States government work)",
    9: "CC0 1.0",
    10: "Public domain (Public Domain Mark 1.0)",
    11: "Creative Commons Attribution 4.0",
    12: "Creative Commons Attribution-ShareAlike 4.0",
}

EXTRAS = ("license", "owner_name", "geo", "description", "date_taken", "o_dims", "tags", "url_z", "url_b", "url_c")


class FlickrApiError(RuntimeError):
    """Flickr answered `stat: fail`; `code` is Flickr's numeric error code."""

    def __init__(self, code: int, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"Flickr API error {code}: {detail}")


def _retry_after_seconds(headers: Any) -> float | None:
    value = headers.get("Retry-After") if hasattr(headers, "get") else None
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _require_positive_int(value: Any, context: str, *, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{context} must be a positive integer, got {value!r}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{context} must be at most {maximum}, got {value}")
    return value


def _require_positive_float(value: Any, context: str, *, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise ConfigError(f"{context} must be a positive number, got {value!r}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{context} must be at most {maximum}, got {value}")
    return float(value)


def _require_bounded_float(value: Any, context: str, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not minimum <= value <= maximum:
        raise ConfigError(f"{context} must be a number in [{minimum}, {maximum}], got {value!r}")
    return float(value)


def _require_string(mapping: Mapping[str, Any], key: str, context: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{context}.{key} must be a non-empty string")
    return value.strip()


def _refuse_unknown_keys(mapping: Mapping[str, Any], known: frozenset[str], context: str) -> None:
    unknown = sorted(set(mapping) - known)
    if unknown:
        raise ConfigError(f"unknown {context} config key(s): {unknown}")


def _require_domain(value: Any, context: str) -> Domain:
    try:
        return Domain(value)
    except ValueError as error:
        valid = ", ".join(domain.value for domain in Domain)
        raise ConfigError(f"{context}.domain must be one of {valid}, got {value!r}") from error


@dataclass(frozen=True, kw_only=True)
class _GeoArea:
    latitude: float
    longitude: float
    radius_km: float


@dataclass(frozen=True, kw_only=True)
class _BboxArea:
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float

    def to_param(self) -> str:
        return f"{self.min_lon},{self.min_lat},{self.max_lon},{self.max_lat}"

    def label(self) -> str:
        return f"bbox:{self.to_param()}"


@dataclass(frozen=True, kw_only=True)
class _FlickrQuery:
    domain: Domain
    text: str | None
    license_ids: tuple[int, ...]
    geo: _GeoArea | None
    bbox: _BboxArea | None
    max_results: int
    label: str


@dataclass(frozen=True, kw_only=True)
class _FlickrSettings:
    api_url: str
    api_key_env: str
    per_page: int
    preferred_size: str
    max_api_interval_seconds: float
    request_timeout: float
    user_agent: str
    max_results_per_query: int
    queries: tuple[_FlickrQuery, ...]


_SETTINGS_KEYS = frozenset(
    {
        "api_url",
        "api_key_env",
        "per_page",
        "preferred_size",
        "max_api_interval_seconds",
        "request_timeout",
        "user_agent",
        "max_results_per_query",
        "queries",
    }
)
_QUERY_KEYS = frozenset({"domain", "text", "license_ids", "geo", "bbox", "max_results"})
_GEO_KEYS = frozenset({"lat", "lon", "radius_km"})
_BBOX_KEYS = frozenset({"min_lon", "min_lat", "max_lon", "max_lat"})


def _parse_geo(value: Any, context: str) -> _GeoArea:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{context}.geo must be a mapping with lat, lon and radius_km")
    _refuse_unknown_keys(value, _GEO_KEYS, f"{context}.geo")
    return _GeoArea(
        latitude=_require_bounded_float(value.get("lat"), f"{context}.geo.lat", -90.0, 90.0),
        longitude=_require_bounded_float(value.get("lon"), f"{context}.geo.lon", -180.0, 180.0),
        radius_km=_require_positive_float(
            value.get("radius_km"), f"{context}.geo.radius_km", maximum=MAX_GEO_RADIUS_KM
        ),
    )


def _parse_bbox(value: Any, context: str) -> _BboxArea:
    if isinstance(value, Mapping):
        _refuse_unknown_keys(value, _BBOX_KEYS, f"{context}.bbox")
        coordinates = [
            _require_bounded_float(value.get(key), f"{context}.bbox.{key}", -180.0, 180.0)
            for key in ("min_lon", "min_lat", "max_lon", "max_lat")
        ]
    elif isinstance(value, list | tuple) and len(value) == 4:
        coordinates = [
            _require_bounded_float(item, f"{context}.bbox[{index}]", -180.0, 180.0) for index, item in enumerate(value)
        ]
    else:
        raise ConfigError(f"{context}.bbox must be [min_lon, min_lat, max_lon, max_lat] or a mapping of those keys")
    bbox = _BboxArea(min_lon=coordinates[0], min_lat=coordinates[1], max_lon=coordinates[2], max_lat=coordinates[3])
    if not (-90.0 <= bbox.min_lat < bbox.max_lat <= 90.0) or not -180.0 <= bbox.min_lon < bbox.max_lon <= 180.0:
        raise ConfigError(f"{context}.bbox must satisfy min<max inside [-180,180] lon and [-90,90] lat")
    return bbox


def _parse_license_ids(value: Any, context: str) -> tuple[int, ...]:
    if value is None:
        return DEFAULT_LICENSE_IDS
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{context}.license_ids must be a non-empty list of Flickr license ids")
    license_ids: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item not in FLICKR_LICENSE_RAW:
            known = ", ".join(str(key) for key in sorted(FLICKR_LICENSE_RAW))
            raise ConfigError(f"{context}.license_ids entries must be mapped Flickr license ids ({known})")
        license_ids.append(item)
    return tuple(license_ids)


def _query_label(text: str | None, geo: _GeoArea | None, bbox: _BboxArea | None) -> str:
    if geo is not None:
        area = f"geo {geo.latitude},{geo.longitude} within {geo.radius_km:g} km"
        return f"{text} ({area})" if text else area
    if bbox is not None:
        return f"{text} ({bbox.label()})" if text else bbox.label()
    return text or "flickr search"


def _parse_query(entry: Any, index: int, default_max: int, per_page: int) -> _FlickrQuery:
    context = f"flickr.queries[{index}]"
    if not isinstance(entry, Mapping):
        raise ConfigError(f"{context} must be a mapping")
    _refuse_unknown_keys(entry, _QUERY_KEYS, context)
    raw_text = entry.get("text")
    text = raw_text.strip() if isinstance(raw_text, str) and raw_text.strip() else None
    geo = _parse_geo(entry["geo"], context) if entry.get("geo") is not None else None
    bbox = _parse_bbox(entry["bbox"], context) if entry.get("bbox") is not None else None
    if geo is not None and bbox is not None:
        raise ConfigError(f"{context} sets both geo and bbox; Flickr queries take one area filter")
    if text is None and geo is None and bbox is None:
        raise ConfigError(f"{context} needs text, geo or bbox so it can search for something")
    if geo is not None and per_page > MAX_GEO_PER_PAGE:
        raise ConfigError(f"{context} is a geo query; Flickr returns at most {MAX_GEO_PER_PAGE} photos per page")
    return _FlickrQuery(
        domain=_require_domain(entry.get("domain"), context),
        text=text,
        license_ids=_parse_license_ids(entry.get("license_ids"), context),
        geo=geo,
        bbox=bbox,
        max_results=_require_positive_int(
            entry.get("max_results", default_max), f"{context}.max_results", maximum=MAX_RESULTS_PER_SEARCH
        ),
        label=_query_label(text, geo, bbox),
    )


def parse_flickr_settings(section: Mapping[str, Any]) -> _FlickrSettings:
    """Validate the `flickr` config section and freeze it into typed settings."""
    _refuse_unknown_keys(section, _SETTINGS_KEYS, "flickr")
    per_page = _require_positive_int(section.get("per_page", 250), "flickr.per_page", maximum=MAX_PER_PAGE)
    preferred_size = section.get("preferred_size", "b")
    if preferred_size not in ("b", "z"):
        raise ConfigError(f"flickr.preferred_size must be 'b' or 'z', got {preferred_size!r}")
    interval = section.get("max_api_interval_seconds", 1.0)
    if isinstance(interval, bool) or not isinstance(interval, int | float) or interval < 0.0:
        raise ConfigError(f"flickr.max_api_interval_seconds must be a non-negative number, got {interval!r}")
    max_results_per_query = _require_positive_int(
        section.get("max_results_per_query", 500), "flickr.max_results_per_query", maximum=MAX_RESULTS_PER_SEARCH
    )
    raw_queries = section.get("queries", [])
    if not isinstance(raw_queries, list):
        raise ConfigError("flickr.queries must be a list")
    return _FlickrSettings(
        api_url=_require_string(section, "api_url", "flickr"),
        api_key_env=_require_string(section, "api_key_env", "flickr"),
        per_page=per_page,
        preferred_size=str(preferred_size),
        max_api_interval_seconds=float(interval),
        request_timeout=_require_positive_float(section.get("request_timeout", 30.0), "flickr.request_timeout"),
        user_agent=str(section.get("user_agent") or DEFAULT_USER_AGENT).strip(),
        max_results_per_query=max_results_per_query,
        queries=tuple(
            _parse_query(entry, index, max_results_per_query, per_page) for index, entry in enumerate(raw_queries)
        ),
    )


class FlickrClient:
    """One-in-flight, minimum-interval JSON client for the Flickr REST API."""

    def __init__(
        self,
        *,
        api_url: str,
        api_key: str,
        user_agent: str = DEFAULT_USER_AGENT,
        min_interval_seconds: float = 1.0,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        if not api_url:
            raise ValueError("Flickr api_url must be set")
        if not api_key:
            raise ValueError("Flickr api_key must be set from the configured environment variable")
        if min_interval_seconds < 0.0:
            raise ValueError("Flickr min_interval_seconds must be non-negative")
        if timeout_seconds <= 0.0:
            raise ValueError("Flickr request timeout must be positive")
        if max_retries < 0:
            raise ValueError("Flickr max_retries must be non-negative")
        self._api_url = api_url
        self._api_key = api_key
        self._user_agent = user_agent
        self._min_interval = min_interval_seconds
        self._timeout = timeout_seconds
        self._max_retries = max_retries
        self._lock = threading.Lock()
        self._last_request_at: float | None = None

    def get_json(self, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        """Fetch one API method; calls never run concurrently."""
        query = urllib.parse.urlencode(
            {"method": method, "api_key": self._api_key, "format": "json", "nojsoncallback": 1, **params}
        )
        request = urllib.request.Request(
            f"{self._api_url}?{query}",
            headers={"User-Agent": self._user_agent, "Accept": "application/json"},
        )
        with self._lock:
            return self._get_json_locked(request)

    def _get_json_locked(self, request: urllib.request.Request) -> dict[str, Any]:
        failure: FlickrApiError | None = None
        for attempt in range(self._max_retries + 1):
            self._wait_for_slot()
            retry_after: float | None = None
            try:
                with urllib.request.urlopen(request, timeout=self._timeout) as response:
                    payload = response.read()
            except urllib.error.HTTPError as error:
                failure = FlickrApiError(error.code, f"HTTP {error.code}: {error.reason}")
                if error.code not in RETRYABLE_STATUS:
                    raise failure from error
                retry_after = _retry_after_seconds(error.headers)
                error.close()
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                failure = FlickrApiError(-1, f"connection failed: {error}")
            else:
                return self._decode(payload)
            self._backoff(attempt, retry_after)
        assert failure is not None
        raise failure

    def _decode(self, payload: bytes) -> dict[str, Any]:
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as error:
            raise FlickrApiError(-1, f"Flickr returned non-JSON: {error}") from error
        if not isinstance(data, dict):
            raise FlickrApiError(-1, f"Flickr returned {type(data).__name__}, expected an object")
        if data.get("stat") == "fail":
            raw_code = data.get("code", -1)
            code = raw_code if isinstance(raw_code, int) else int(str(raw_code)) if str(raw_code).isdigit() else -1
            raise FlickrApiError(code, str(data.get("message", "no message")))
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


def _photo_url(photo: Mapping[str, Any], photo_id: str, size: str) -> tuple[str, str] | None:
    """Return the bounded-size static URL and the rendition size actually used."""
    for candidate_size in (size, "z" if size == "b" else "b"):
        url = photo.get(f"url_{candidate_size}")
        if isinstance(url, str) and url:
            return url, candidate_size
    server = photo.get("server")
    secret = photo.get("secret")
    if server in (None, "") or not isinstance(secret, str) or not secret:
        return None
    return f"https://live.staticflickr.com/{server}/{photo_id}_{secret}_{size}.jpg", size


def _photo_page_url(photo: Mapping[str, Any], photo_id: str) -> str:
    owner = photo.get("owner")
    if isinstance(owner, str) and owner:
        return f"https://www.flickr.com/photos/{urllib.parse.quote(owner, safe='@')}/{photo_id}/"
    return f"https://www.flickr.com/photo.gne?id={photo_id}"


def _description_text(photo: Mapping[str, Any]) -> str | None:
    description = photo.get("description")
    if isinstance(description, Mapping):
        description = description.get("_content")
    return clean_html(description if isinstance(description, str) else None)


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str) and value.isdigit() and int(value) > 0:
        return int(value)
    return None


def _tags_text(photo: Mapping[str, Any]) -> str | None:
    tags = photo.get("tags")
    return tags if isinstance(tags, str) and tags.strip() else None


class FlickrAdapter(SourceAdapter):
    """Yield license-filtered Flickr candidates for a configured query plan."""

    name = ImageSource.FLICKR

    def __init__(self, config: ResolvedConfig, client: FlickrClient | None = None) -> None:
        self._settings = parse_flickr_settings(config.section("flickr"))
        api_key = require_env(self._settings.api_key_env)
        self._client = client or FlickrClient(
            api_url=self._settings.api_url,
            api_key=api_key,
            user_agent=self._settings.user_agent,
            min_interval_seconds=self._settings.max_api_interval_seconds,
            timeout_seconds=self._settings.request_timeout,
        )
        self._seen_photos: set[str] = set()

    def iter_candidates(self, config: ResolvedConfig, policy: LicensePolicy) -> Iterator[CandidateImage]:
        """Yield candidates query by query; a third-party refusal ends discovery gracefully."""
        self._seen_photos = set()
        for plan in self._settings.queries:
            try:
                yield from self._iter_query(plan, policy)
            except FlickrApiError as error:
                if error.code in GRACEFUL_API_ERROR_CODES:
                    logger.warning(
                        "Flickr refused discovery (error %s: %s); stopping the Flickr source without results",
                        error.code,
                        error.detail,
                    )
                    return
                raise

    def _iter_query(self, plan: _FlickrQuery, policy: LicensePolicy) -> Iterator[CandidateImage]:
        per_page = self._settings.per_page
        page_limit = max(1, MAX_RESULTS_PER_SEARCH // per_page)
        search_limit = min(plan.max_results, MAX_RESULTS_PER_SEARCH)
        received = 0
        page = 1
        while received < search_limit and page <= page_limit:
            data = self._client.get_json("flickr.photos.search", self._search_params(plan, page))
            photos = data.get("photos")
            if not isinstance(photos, Mapping):
                return
            items = photos.get("photo")
            if not isinstance(items, list) or not items:
                return
            for photo in items:
                if received >= search_limit:
                    return
                received += 1
                if not isinstance(photo, Mapping):
                    continue
                candidate = self._candidate_from_photo(photo, plan, policy)
                if candidate is not None:
                    yield candidate
            total_pages = photos.get("pages")
            if not isinstance(total_pages, int) or page >= total_pages:
                return
            page += 1

    def _search_params(self, plan: _FlickrQuery, page: int) -> dict[str, Any]:
        params: dict[str, Any] = {
            "license": ",".join(str(license_id) for license_id in plan.license_ids),
            "per_page": self._settings.per_page,
            "page": page,
            "extras": ",".join(EXTRAS),
            "sort": "relevance",
        }
        if plan.text is not None:
            params["text"] = plan.text
        if plan.geo is not None:
            params.update(
                {
                    "lat": plan.geo.latitude,
                    "lon": plan.geo.longitude,
                    "radius": plan.geo.radius_km,
                    "radius_units": "km",
                    "has_geo": 1,
                    "accuracy": 11,
                }
            )
        elif plan.bbox is not None:
            params["bbox"] = plan.bbox.to_param()
        return params

    def _candidate_from_photo(
        self, photo: Mapping[str, Any], plan: _FlickrQuery, policy: LicensePolicy
    ) -> CandidateImage | None:
        photo_id = str(photo.get("id") or "").strip()
        if not photo_id or photo_id in self._seen_photos:
            return None
        self._seen_photos.add(photo_id)
        raw_license_id = photo.get("license")
        try:
            license_id = int(str(raw_license_id))
        except (TypeError, ValueError):
            logger.warning("skipping Flickr photo %s: unreadable license id %r", photo_id, raw_license_id)
            return None
        raw_license = FLICKR_LICENSE_RAW.get(license_id)
        if raw_license is None:
            logger.warning(
                "skipping Flickr photo %s: license id %s is not in the allowlist mapping", photo_id, license_id
            )
            return None
        license_info = build_license_info(
            raw_license,
            policy=policy,
            source=ImageSource.FLICKR,
            verification_method=VerificationMethod.SOURCE_API,
        )
        if license_info.id == "unknown":
            logger.info("skipping Flickr photo %s: unparseable license claim %r", photo_id, raw_license)
            return None
        resolved_url = _photo_url(photo, photo_id, self._settings.preferred_size)
        if resolved_url is None:
            logger.warning("skipping Flickr photo %s: no static image URL", photo_id)
            return None
        file_url, used_size = resolved_url
        source_url = _photo_page_url(photo, photo_id)
        title = clean_html(photo.get("title") if isinstance(photo.get("title"), str) else None)
        description = _description_text(photo)
        tags_text = _tags_text(photo)
        tags = tags_text.split() if tags_text else []
        ownername = photo.get("ownername")
        author = ownername if isinstance(ownername, str) and ownername.strip() else None
        owner = photo.get("owner") if isinstance(photo.get("owner"), str) else None
        author = author or owner
        latitude = parse_coordinate(photo.get("latitude"))
        longitude = parse_coordinate(photo.get("longitude"))
        geo, thai_relevance = build_thai_context(
            text_fields=(("title", title), ("description", description), ("tags", tags_text)),
            query_texts=(plan.text,),
            latitude=latitude,
            longitude=longitude,
            gps_source="Flickr geo metadata",
        )
        original_width = _int_or_none(photo.get("o_width"))
        original_height = _int_or_none(photo.get("o_height"))
        width = _int_or_none(photo.get(f"width_{used_size}")) or original_width
        height = _int_or_none(photo.get(f"height_{used_size}")) or original_height
        metadata = {
            key: str(value)
            for key, value in {
                "flickr_license_id": license_id,
                "flickr_license_name": raw_license,
                "owner_nsid": owner,
                "date_taken": photo.get("date_taken"),
                "accuracy": photo.get("accuracy"),
                "original_width": original_width,
                "original_height": original_height,
                "modification": (
                    f"scaled to {width}px wide" if width and original_width and original_width > width else None
                ),
            }.items()
            if value not in (None, "")
        }
        return CandidateImage(
            domain=plan.domain,
            source=ImageSource.FLICKR,
            source_key=photo_id,
            source_url=source_url,
            file_url=file_url,
            license=license_info,
            attribution=compose_attribution(
                author=author,
                credit=None,
                license_info=license_info,
                source_url=source_url,
                source_name=SOURCE_DISPLAY_NAMES[ImageSource.FLICKR],
            ),
            source_query=plan.label,
            mime="image/jpeg",
            width=width,
            height=height,
            caption=title,
            description=description,
            tags=tags,
            geo=geo,
            thai_relevance=thai_relevance,
            source_metadata=metadata,
        )
