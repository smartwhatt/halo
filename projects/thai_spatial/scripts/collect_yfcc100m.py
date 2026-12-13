"""Collect license-allowed Thai YFCC100M images into a dedicated acquisition root.

Reads the filtered YFCC Thailand metadata (`data/reports/yfcc_thailand.jsonl`),
admits CC BY / CC BY-SA / CC0 / public-domain rows through the project license
allowlist, downloads Flickr's medium rendition (recorded original as fallback) and
writes a resumable acquisition root under `data_acq/yfcc/` — images.jsonl, images/,
rejects.jsonl, state.json, stats.json, manifest.json. The main data/images.jsonl is
read only for dedupe and is never written.

    # 50-image smoke, then the full resumable run (both write the same root):
    env/bin/python -m scripts.collect_yfcc100m --limit 50
    setsid nohup env/bin/python -m scripts.collect_yfcc100m \
        > data_acq/yfcc/log.txt 2>&1 &

Every run prints one JSON summary line on stdout; the same payload lands in
`data_acq/yfcc/stats.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from thai_spatial.data.collectors.download import DownloadConfig
from thai_spatial.data.collectors.yfcc100m import (
    DEFAULT_USER_AGENT,
    SOURCE_LABEL,
    YfccSettings,
    build_default_policy,
    run_acquisition,
)

DEFAULT_METADATA = "data/reports/yfcc_thailand.jsonl"
DEFAULT_OUTPUT_ROOT = "data_acq/yfcc"
DEFAULT_EXISTING_IMAGES = "data/images.jsonl"


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return number


def _positive_float(value: str) -> float:
    number = float(value)
    if number <= 0.0:
        raise argparse.ArgumentTypeError(f"expected a positive number, got {value}")
    return number


def _non_negative_float(value: str) -> float:
    number = float(value)
    if number < 0.0:
        raise argparse.ArgumentTypeError(f"expected a non-negative number, got {value}")
    return number


def _non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {value}")
    return number


def build_parser() -> argparse.ArgumentParser:
    """Return the CLI parser for one YFCC100M acquisition run."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.collect_yfcc100m",
        description=(
            "Acquire license-allowed Thai YFCC100M images into a separate resumable root "
            "(data_acq/yfcc) without touching the main collection."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--metadata", default=DEFAULT_METADATA, help="filtered YFCC Thailand JSONL")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT, help="acquisition root to write")
    parser.add_argument(
        "--existing-images",
        default=DEFAULT_EXISTING_IMAGES,
        help="main collection images.jsonl to dedupe against (read only)",
    )
    parser.add_argument(
        "--no-existing-dedupe",
        action="store_true",
        help="skip loading the main collection for dedupe (smoke runs on an empty host only)",
    )
    parser.add_argument("--limit", type=_positive_int, default=None, help="stop after this many accepted images")
    parser.add_argument("--concurrency", type=_positive_int, default=12, help="parallel image downloads")
    parser.add_argument(
        "--batch-size", type=_positive_int, default=None, help="candidates per fetch batch (default: 3x concurrency)"
    )
    parser.add_argument("--min-host-interval", type=_non_negative_float, default=0.2)
    parser.add_argument("--max-retries", type=_non_negative_int, default=3, help="HTTP retries per URL")
    parser.add_argument("--backoff-base", type=_positive_float, default=1.5)
    parser.add_argument("--max-backoff", type=_positive_float, default=30.0)
    parser.add_argument("--timeout", type=_positive_float, default=30.0)
    parser.add_argument("--total-timeout", type=_positive_float, default=180.0)
    parser.add_argument("--max-download-bytes", type=_positive_int, default=25_000_000)
    parser.add_argument("--max-run-gib", type=_positive_float, default=64.0, help="accepted-bytes budget for this run")
    parser.add_argument("--min-free-gib", type=_non_negative_float, default=5.0)
    parser.add_argument(
        "--retry-passes", type=_non_negative_int, default=2, help="extra fetch passes for transient failures"
    )
    parser.add_argument("--retry-delay", type=_non_negative_float, default=20.0)
    parser.add_argument("--log-interval", type=_positive_float, default=30.0, help="progress log interval (seconds)")
    parser.add_argument(
        "--no-share-alike",
        dest="share_alike",
        action="store_false",
        help="refuse CC BY-SA rows (they are admitted through the policy opt-in by default)",
    )
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT)
    parser.add_argument("--verbose", action="store_true", help="debug logging")
    return parser


def _resolve(value: str) -> Path:
    return Path(value).expanduser().resolve()


def _settings(args: argparse.Namespace) -> YfccSettings:
    download = DownloadConfig(
        user_agent=args.user_agent,
        min_host_interval_seconds=args.min_host_interval,
        max_retries=args.max_retries,
        backoff_base_seconds=args.backoff_base,
        max_backoff_seconds=args.max_backoff,
        timeout_seconds=args.timeout,
        total_timeout_seconds=args.total_timeout,
        max_bytes=args.max_download_bytes,
        concurrency=args.concurrency,
    )
    return YfccSettings(
        metadata_path=_resolve(args.metadata),
        output_root=_resolve(args.output_root),
        existing_images_path=None if args.no_existing_dedupe else _resolve(args.existing_images),
        concurrency=args.concurrency,
        batch_size=args.batch_size,
        download=download,
        policy=build_default_policy(accept_share_alike=args.share_alike),
        max_run_bytes=int(args.max_run_gib * 1024**3),
        min_free_bytes=int(args.min_free_gib * 1024**3),
        retry_passes=args.retry_passes,
        retry_delay_seconds=args.retry_delay,
        log_interval_seconds=args.log_interval,
        limit=args.limit,
        source_label=SOURCE_LABEL,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI; returns the process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stdout,
        force=True,
    )
    try:
        settings = _settings(args)
        summary = run_acquisition(settings)
    except KeyboardInterrupt:
        print("interrupted; resume with the same command", file=sys.stderr)
        return 130
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
