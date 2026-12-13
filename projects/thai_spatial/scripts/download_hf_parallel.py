"""Parallel, resumable downloader for one Hugging Face repository revision.

The Hub's CDN throttles a single connection hard on some networks, which makes a
multi-GB dataset snapshot take hours through one stream. This fetches each file as a
set of ranged requests over concurrent connections, skips files that already exist at
the expected size, and is safe to rerun after an interruption. Used by the Modal CPU
stage that stages the source snapshots for the unified build.

    python -m scripts.download_hf_parallel SmartWhatt/thai-spatial-real-frozen \\
        --repo-type dataset --revision <sha> --dest ${HALO_DATA_ROOT}/data/thai-spatial/sources/real
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

#: Token file the Hub CLI writes on this machine; the environment wins when set.
HF_TOKEN_ENV = "HF_TOKEN"
STORED_TOKEN = Path(os.path.expanduser("~/.cache/huggingface/token"))

#: Largest range one request asks for; more requests give more concurrent streams.
MAX_CHUNK = 16 * 1024 * 1024

#: Requests are retried this many times before a file fails the download.
RANGE_ATTEMPTS = 4

_USER_AGENT = "thai-spatial-parallel-download/1.0"


def resolve_token() -> str | None:
    """The Hub token: the environment first, then the CLI's stored token, else None (public repos)."""
    token = os.environ.get(HF_TOKEN_ENV)
    if token:
        return token.strip()
    if STORED_TOKEN.is_file():
        return STORED_TOKEN.read_text(encoding="utf-8").strip()
    return None


def list_repo_files(repo: str, repo_type: str, revision: str, token: str | None) -> list[dict[str, Any]]:
    """Every file in the repository revision, with its size."""
    kind = "datasets" if repo_type == "dataset" else "models"
    url = f"https://huggingface.co/api/{kind}/{repo}/tree/{revision}?recursive=true"
    request = urllib.request.Request(url, headers=_headers(token))
    with urllib.request.urlopen(request, timeout=120) as response:
        rows = json.loads(response.read())
    return [row for row in rows if row.get("type") == "file"]


def resolve_url(repo: str, repo_type: str, revision: str, path: str, token: str | None) -> str:
    """Follow the resolve redirect to the signed CDN URL ranged requests read."""
    kind = "datasets" if repo_type == "dataset" else "models"
    url = f"https://huggingface.co/{kind}/{repo}/resolve/{revision}/{path}"
    request = urllib.request.Request(url, method="HEAD", headers=_headers(token))
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.geturl()


def fetch_whole(url: str, *, token: str | None) -> bytes:
    """Fetch a small file in one request; the signed URL works with or without the bearer token."""
    last: Exception | None = None
    for attempt in range(1, RANGE_ATTEMPTS + 1):
        headers = dict(_USER_HEADER)
        if token and attempt > 1:
            headers["Authorization"] = f"Bearer {token}"
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=300) as response:
                return response.read()
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last = exc
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"whole-file fetch failed after {RANGE_ATTEMPTS} attempts: {last}") from last


def _is_auth_failure(exc: Exception) -> bool:
    """Whether a failure looks like an expired or unauthorized signed URL."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (401, 403)
    return "401" in str(exc) or "403" in str(exc)


def fetch_range(url: str, start: int, end: int) -> bytes:
    """Fetch one inclusive byte range, retrying transient failures."""
    last: Exception | None = None
    for attempt in range(1, RANGE_ATTEMPTS + 1):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", **_USER_HEADER})
            with urllib.request.urlopen(request, timeout=300) as response:
                payload = response.read()
            expected = end - start + 1
            if len(payload) != expected:
                raise OSError(f"short range {start}-{end}: {len(payload)} of {expected} bytes")
            return payload
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last = exc
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"range {start}-{end} failed after {RANGE_ATTEMPTS} attempts: {last}") from last


def download_file(
    repo: str,
    repo_type: str,
    revision: str,
    path: str,
    size: int,
    dest: Path,
    *,
    token: str | None,
    connections: int,
    lock: threading.Lock,
) -> str:
    """Download one file and return ``skipped``, ``downloaded`` or ``empty``."""
    target = dest / path
    if size == 0:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"")
        return "empty"
    if target.is_file() and target.stat().st_size == size:
        with lock:
            print(f"skip {path} ({size / 1e6:.1f} MB, complete)", flush=True)
        return "skipped"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    started = time.monotonic()
    if size <= MAX_CHUNK:
        payload = fetch_whole(resolve_url(repo, repo_type, revision, path, token), token=token)
        if len(payload) != size:
            raise RuntimeError(f"{path}: expected {size} bytes, got {len(payload)}")
        partial.write_bytes(payload)
        partial.replace(target)
        print(f"done {path} ({size / 1e6:.1f} MB in one request)", flush=True)
        return "downloaded"
    url = resolve_url(repo, repo_type, revision, path, token)
    stream_count = max(1, min(connections, (size + MAX_CHUNK - 1) // MAX_CHUNK))
    chunk = (size + stream_count - 1) // stream_count
    ranges = [(index * chunk, min(size - 1, (index + 1) * chunk - 1)) for index in range(stream_count)]
    with partial.open("wb") as handle:
        handle.truncate(size)
    done = 0

    def work(index: int) -> None:
        nonlocal done
        start, end = ranges[index]
        payload = fetch_range(url, start, end)
        with partial.open("r+b") as handle:
            handle.seek(start)
            handle.write(payload)
        with lock:
            done += len(payload)
            elapsed = max(time.monotonic() - started, 1e-6)
            print(
                f"  {path}: {100.0 * done / size:5.1f}% {done / 1e6:8.1f}/{size / 1e6:.1f} MB "
                f"{done / elapsed / 1e6:.2f} MB/s",
                flush=True,
            )

    try:
        with concurrent.futures.ThreadPoolExecutor(stream_count) as pool:
            list(pool.map(work, range(stream_count)))
    except RuntimeError as exc:
        if not _is_auth_failure(exc):
            raise
        print(f"re-resolving expired signed URL for {path}", flush=True)
        url = resolve_url(repo, repo_type, revision, path, token)
        done = 0
        with concurrent.futures.ThreadPoolExecutor(stream_count) as pool:
            list(pool.map(work, range(stream_count)))
    if partial.stat().st_size != size:
        raise RuntimeError(f"{path}: expected {size} bytes, got {partial.stat().st_size}")
    partial.replace(target)
    print(f"done {path} ({size / 1e6:.1f} MB in {time.monotonic() - started:.0f}s)", flush=True)
    return "downloaded"


def download_repo(
    repo: str,
    *,
    repo_type: str = "dataset",
    revision: str = "main",
    dest: str | Path,
    connections: int = 24,
    file_parallelism: int = 2,
    include: list[str] | None = None,
    exclude: list[str] | None = None,
    token: str | None = None,
) -> dict[str, int]:
    """Download every selected file of one revision; returns counts by outcome."""
    files = list_repo_files(repo, repo_type, revision, token)
    if include:
        files = [row for row in files if any(pattern in row["path"] for pattern in include)]
    if exclude:
        files = [row for row in files if not any(pattern in row["path"] for pattern in exclude)]
    files.sort(key=lambda row: row["path"])
    target = Path(dest)
    total = sum(int(row.get("size", 0)) for row in files)
    print(f"{len(files)} files, {total / 1e9:.2f} GB -> {target}", flush=True)
    outcomes: dict[str, int] = {"skipped": 0, "downloaded": 0, "empty": 0}
    lock = threading.Lock()

    def run(row: dict[str, Any]) -> str:
        return download_file(
            repo,
            repo_type,
            revision,
            row["path"],
            int(row.get("size", 0)),
            target,
            token=token,
            connections=connections,
            lock=lock,
        )

    with concurrent.futures.ThreadPoolExecutor(file_parallelism) as pool:
        for outcome in pool.map(run, files):
            outcomes[outcome] += 1
    print(f"ALL DONE {outcomes}", flush=True)
    return outcomes


_USER_HEADER = {"User-Agent": _USER_AGENT}


def _headers(token: str | None) -> dict[str, str]:
    headers = dict(_USER_HEADER)
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def build_parser() -> argparse.ArgumentParser:
    """The downloader's argument parser."""
    parser = argparse.ArgumentParser(
        prog="download_hf_parallel",
        description="Download one Hugging Face repository revision with parallel ranged requests.",
    )
    parser.add_argument("repo", help="repository id, e.g. org/name")
    parser.add_argument("--repo-type", default="dataset", choices=["dataset", "model"])
    parser.add_argument("--revision", default="main")
    parser.add_argument("--dest", required=True, type=Path)
    parser.add_argument("--connections", type=int, default=24, help="concurrent ranged requests per file")
    parser.add_argument("--file-parallelism", type=int, default=2, help="files downloaded at once")
    parser.add_argument("--include", default=None, help="comma-separated path substrings to keep")
    parser.add_argument("--exclude", default=None, help="comma-separated path substrings to drop")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the download; returns 0 on success and 2 on an invalid request or failed file."""
    args = build_parser().parse_args(argv)
    if args.connections < 1 or args.file_parallelism < 1:
        print("download_hf_parallel: connections and file-parallelism must be positive", file=sys.stderr)
        return 2
    include = [part for part in args.include.split(",") if part] if args.include else None
    exclude = [part for part in args.exclude.split(",") if part] if args.exclude else None
    try:
        download_repo(
            args.repo,
            repo_type=args.repo_type,
            revision=args.revision,
            dest=args.dest,
            connections=args.connections,
            file_parallelism=args.file_parallelism,
            include=include,
            exclude=exclude,
            token=resolve_token(),
        )
    except (RuntimeError, urllib.error.URLError, OSError) as exc:
        print(f"download_hf_parallel: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
