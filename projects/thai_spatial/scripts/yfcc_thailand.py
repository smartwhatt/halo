"""Filter YFCC100M metadata to Thailand-located photos without any Flickr API key.

The official YFCC100M metadata dump (~15 GB bzip2) is not downloadable without AWS
credentials any more, but the metadata-only YFCC15M CSV mirror on HuggingFace
(`mehdidc/yfcc15m`, 15M rows derived from the same fields) carries longitude,
latitude, licence, page URL and download URL per photo. Streaming that CSV through
this filter yields the Thai candidate list without touching the image corpus:

    curl -sSL 'https://huggingface.co/datasets/mehdidc/yfcc15m/resolve/main/yfcc15m.csv?download=true' \\
      | python -m scripts.yfcc_thailand --input - --output data/reports/yfcc_thailand.jsonl \\
          --stats-json data/reports/yfcc_thailand_stats.json

The output keeps the licence name/URL and both Flickr URLs so a later collector can
attribute each image, and the stats report the yield by licence and year.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from thai_spatial.data.collectors.wikimedia import THAILAND_BOUNDS

_COLUMNS = {
    "photo_id": ("photoid", "photo_id", "id"),
    "latitude": ("latitude", "lat"),
    "longitude": ("longitude", "lon", "lng"),
    "accuracy": ("accuracy",),
    "license_name": ("licensename", "license_name", "license"),
    "license_url": ("licenseurl", "license_url"),
    "page_url": ("pageurl", "page_url", "url"),
    "download_url": ("downloadurl", "download_url"),
    "title": ("title",),
    "uid": ("uid", "user_id", "owner"),
    "nickname": ("unickname", "nickname", "username"),
    "tags": ("usertags", "tags"),
    "date_taken": ("datetaken", "date_taken"),
}


def _resolve_columns(fieldnames: Sequence[str]) -> dict[str, str]:
    """Map logical fields to the CSV's actual column names (case-insensitive)."""
    lowered = {name.strip().lower(): name for name in fieldnames}
    resolved: dict[str, str] = {}
    for logical, candidates in _COLUMNS.items():
        for candidate in candidates:
            if candidate in lowered:
                resolved[logical] = lowered[candidate]
                break
    missing = {"photo_id", "latitude", "longitude"} - set(resolved)
    if missing:
        raise ValueError(f"YFCC metadata is missing required column(s): {sorted(missing)}")
    return resolved


def _in_thailand(latitude: float, longitude: float) -> bool:
    south, west, north, east = THAILAND_BOUNDS
    return south <= latitude <= north and west <= longitude <= east


def _as_float(value: str | None) -> float | None:
    try:
        number = float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None
    return number if number is not None and number == number else None


def filter_stream(handle: TextIO, output: TextIO | None, *, limit: int | None = None) -> dict[str, Any]:
    """Stream a YFCC metadata CSV, writing Thai rows as JSONL and returning stats."""
    reader = csv.DictReader(handle)
    if not reader.fieldnames:
        raise ValueError("YFCC metadata CSV has no header row")
    columns = _resolve_columns(reader.fieldnames)
    stats: dict[str, Any] = {
        "rows_scanned": 0,
        "rows_with_coordinates": 0,
        "rows_in_thailand": 0,
        "duplicate_photo_ids": 0,
        "by_license": {},
        "by_year": {},
        "by_accuracy_bucket": {},
        "bbox": dict(zip(("south", "west", "north", "east"), THAILAND_BOUNDS, strict=True)),
    }
    licenses: Counter[str] = Counter()
    years: Counter[str] = Counter()
    accuracy: Counter[str] = Counter()
    seen: set[str] = set()
    for row in reader:
        stats["rows_scanned"] += 1
        if limit is not None and stats["rows_scanned"] > limit:
            break
        latitude = _as_float(row.get(columns["latitude"]))
        longitude = _as_float(row.get(columns["longitude"]))
        if latitude is None or longitude is None:
            continue
        stats["rows_with_coordinates"] += 1
        if not _in_thailand(latitude, longitude):
            continue
        photo_id = str(row.get(columns["photo_id"]) or "").strip()
        if not photo_id or photo_id in seen:
            stats["duplicate_photo_ids"] += 1
            continue
        seen.add(photo_id)
        date_taken = str(row.get(columns.get("date_taken", ""), "") or "").strip()
        year = date_taken[:4] if len(date_taken) >= 4 and date_taken[:4].isdigit() else "unknown"
        license_name = str(row.get(columns.get("license_name", ""), "") or "").strip()
        record = {
            "photo_id": photo_id,
            "uid": str(row.get(columns.get("uid", ""), "") or "").strip(),
            "nickname": str(row.get(columns.get("nickname", ""), "") or "").strip(),
            "latitude": latitude,
            "longitude": longitude,
            "accuracy": str(row.get(columns.get("accuracy", ""), "") or "").strip(),
            "license_name": license_name,
            "license_url": str(row.get(columns.get("license_url", ""), "") or "").strip(),
            "page_url": str(row.get(columns.get("page_url", ""), "") or "").strip(),
            "download_url": str(row.get(columns.get("download_url", ""), "") or "").strip(),
            "title": str(row.get(columns.get("title", ""), "") or "").strip()[:300],
            "tags": str(row.get(columns.get("tags", ""), "") or "").strip()[:500],
            "date_taken": date_taken,
        }
        licenses[license_name or "unknown"] += 1
        years[year] += 1
        accuracy[str(record["accuracy"]) if record["accuracy"] else "unknown"] += 1
        stats["rows_in_thailand"] += 1
        if output is not None:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    stats["by_license"] = dict(sorted(licenses.items(), key=lambda item: (-item[1], item[0])))
    stats["by_year"] = dict(sorted(years.items()))
    stats["by_accuracy_bucket"] = dict(sorted(accuracy.items(), key=lambda item: (-item[1], item[0]))[:12])
    stats["generated_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=None, help="metadata CSV path, or - for stdin")
    parser.add_argument("--output", type=Path, default=None, help="JSONL of Thailand candidates")
    parser.add_argument("--stats-json", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="scan at most this many rows (testing)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source: TextIO
    if args.input is None or str(args.input) == "-":
        source = sys.stdin
    else:
        source = args.input.open("r", encoding="utf-8", errors="replace", newline="")
    output = args.output.open("w", encoding="utf-8") if args.output is not None else None
    try:
        stats = filter_stream(source, output, limit=args.limit)
    finally:
        if output is not None:
            output.close()
        if source is not sys.stdin:
            source.close()
    if args.stats_json is not None:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(
            json.dumps(stats, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    summary = {key: stats[key] for key in ("rows_scanned", "rows_in_thailand", "by_license")}
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
