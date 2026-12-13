"""HTTP fetching for collection: rate limits, retries and byte budgets.

Every request identifies the crawler, waits its host's minimum interval, and
retries only on a transient failure (timeout, connection error, 429, 5xx) with
exponential backoff and `Retry-After` support. A permanent 4xx, an oversized body
or an exhausted retry budget raises `DownloadError` carrying a stable code, which
the pipeline records as the candidate's rejection reason.
"""

from __future__ import annotations

import logging
import random
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


@dataclass(frozen=True, kw_only=True)
class DownloadConfig:
    """Politeness and failure policy for HTTP downloads."""

    user_agent: str
    min_host_interval_seconds: float = 0.5
    max_retries: int = 3
    backoff_base_seconds: float = 1.5
    #: Cap on any single retry wait (including a server's Retry-After), so one
    #: throttled host cannot freeze a batch for minutes.
    max_backoff_seconds: float = 30.0
    timeout_seconds: float = 30.0
    #: Wall-clock cap for one attempt, so a server trickling bytes cannot hold a
    #: worker forever (the socket timeout bounds a single blocked read, not the body).
    total_timeout_seconds: float = 180.0
    max_bytes: int = 25_000_000
    concurrency: int = 4
    accept: str = "image/jpeg,image/png,image/webp,image/*;q=0.8"

    def __post_init__(self) -> None:
        if self.min_host_interval_seconds < 0.0:
            raise ValueError("min_host_interval_seconds must be non-negative")
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if self.concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if not self.user_agent:
            raise ValueError("user_agent must name the crawler")
        if self.total_timeout_seconds <= 0.0:
            raise ValueError("total_timeout_seconds must be positive")
        if self.max_backoff_seconds <= 0.0:
            raise ValueError("max_backoff_seconds must be positive")

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> DownloadConfig:
        """Build from YAML, refusing unknown keys."""
        known = {name for name in cls.__dataclass_fields__}
        unknown = sorted(set(mapping) - known)
        if unknown:
            raise ValueError(f"unknown download config key(s): {unknown}")
        return cls(**mapping)


class DownloadError(RuntimeError):
    """A candidate's bytes could not be fetched; `code` is stable for manifests."""

    def __init__(self, code: str, detail: str, *, attempts: int = 1) -> None:
        self.code = code
        self.detail = detail
        self.attempts = attempts
        super().__init__(f"{code}: {detail} (attempts={attempts})")


class HostRateLimiter:
    """Enforce a minimum interval between requests to the same host, thread-safely."""

    def __init__(self, interval_seconds: float) -> None:
        self._interval = interval_seconds
        self._next_allowed: dict[str, float] = {}
        self._lock = threading.Lock()

    def wait(self, url: str) -> None:
        """Block until the host's next request slot is available, then reserve it."""
        host = urlparse(url).netloc
        with self._lock:
            now = time.monotonic()
            ready_at = self._next_allowed.get(host, now)
            self._next_allowed[host] = max(now, ready_at) + self._interval
        delay = ready_at - now
        if delay > 0.0:
            time.sleep(delay)

    def penalize(self, url: str, seconds: float) -> None:
        """Hold every request to this host for `seconds` after a server throttle.

        A per-worker backoff is not enough: other workers keep hitting a throttled
        host and renew its rate-limit window. The penalty is shared through the same
        host table every worker waits on.
        """
        host = urlparse(url).netloc
        with self._lock:
            now = time.monotonic()
            self._next_allowed[host] = max(self._next_allowed.get(host, now), now + max(0.0, seconds))


def _retry_after_seconds(headers: Mapping[str, str]) -> float | None:
    value = headers.get("Retry-After") if hasattr(headers, "get") else None
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def fetch_bytes(url: str, config: DownloadConfig, limiter: HostRateLimiter) -> bytes:
    """Fetch `url` into memory, enforcing the host rate limit, retries and size cap.

    Raises `DownloadError` with code "http_<status>", "too_large", "timeout" or
    "connection" when the body cannot be fetched.
    """
    request = urllib.request.Request(
        url,
        headers={"User-Agent": config.user_agent, "Accept": config.accept},
    )
    attempts = config.max_retries + 1
    last_error: DownloadError | None = None
    for attempt in range(1, attempts + 1):
        limiter.wait(url)
        started = time.monotonic()
        try:
            with urllib.request.urlopen(
                request, timeout=min(config.timeout_seconds, config.total_timeout_seconds)
            ) as response:
                declared = response.headers.get("Content-Length")
                if declared is not None and int(declared) > config.max_bytes:
                    raise DownloadError("too_large", f"Content-Length {declared} exceeds {config.max_bytes}")
                chunks: list[bytes] = []
                received = 0
                while chunk := response.read(1 << 16):
                    received += len(chunk)
                    if received > config.max_bytes:
                        raise DownloadError("too_large", f"body exceeds {config.max_bytes} bytes", attempts=attempt)
                    if time.monotonic() - started > config.total_timeout_seconds:
                        raise DownloadError(
                            "too_slow",
                            f"body still arriving after {config.total_timeout_seconds:.0f}s",
                            attempts=attempt,
                        )
                    chunks.append(chunk)
                if received == 0:
                    raise DownloadError("empty_body", "server returned an empty body", attempts=attempt)
                return b"".join(chunks)
        except urllib.error.HTTPError as error:
            status = error.code
            if status not in RETRYABLE_STATUS:
                raise DownloadError(f"http_{status}", error.reason or "http error", attempts=attempt) from error
            last_error = DownloadError(f"http_{status}", error.reason or "http error", attempts=attempt)
            retry_after = _retry_after_seconds(error.headers)
            if status == 429:
                # Hold the whole host, not just this worker, for the server's window.
                limiter.penalize(url, retry_after if retry_after is not None else config.max_backoff_seconds)
                delay = 0.0
            else:
                delay = retry_after if retry_after is not None else config.backoff_base_seconds * (2 ** (attempt - 1))
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            code = "timeout" if "timed out" in str(error) else "connection"
            last_error = DownloadError(code, str(error), attempts=attempt)
            delay = config.backoff_base_seconds * (2 ** (attempt - 1))
        if attempt < attempts:
            delay = min(delay, config.max_backoff_seconds)
            logger.warning(
                "fetch retry %d/%d for %s after %s; waiting %.1fs",
                attempt,
                attempts - 1,
                url,
                last_error.code if last_error is not None else "error",
                delay,
            )
            time.sleep(delay + random.uniform(0.0, 0.25))
    assert last_error is not None
    raise last_error
