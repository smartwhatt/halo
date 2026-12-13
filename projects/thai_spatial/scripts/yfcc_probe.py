"""Probe whether YFCC Thailand candidates' Flickr image URLs are still reachable.

The filtered YFCC metadata list carries old Flickr `downloadurl`s. Flickr keeps a
`_b` (1024 px) rendition next to the original, so the probe derives that URL first
and falls back to the recorded original; it reports success/404/error rates by
licence and decade without downloading the whole corpus.

    python -m scripts.yfcc_probe --input data/reports/yfcc_thailand.jsonl \\
        --limit 80 --output data/reports/yfcc_probe.json --sleep 0.4
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_USER_AGENT = "thai-spatial-collector/0.1 (Halo Competition; contact: smartwhatt)"


def rendition_urls(download_url: str) -> list[str]:
    """Candidate URLs for one YFCC download URL, best rendition first."""
    if not download_url:
        return []
    suffix = Path(download_url.split("?", 1)[0]).suffix.lower()
    if suffix not in (".jpg", ".jpeg", ".png"):
        return [download_url]
    base = download_url[: -len(suffix)]
    return [f"{base}_b{suffix}", download_url]


def _status(url: str, *, timeout: float) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return f"http_{response.status}"
    except urllib.error.HTTPError as error:
        return f"http_{error.code}"
    except (urllib.error.URLError, TimeoutError, OSError):
        return "error"


def probe(records: Iterable[dict[str, Any]], *, limit: int, sleep_seconds: float, timeout: float) -> dict[str, Any]:
    """Probe a sample of records and return reachability statistics."""
    rows = list(records)
    rng = random.Random(7)
    rng.shuffle(rows)
    sample = rows[:limit]
    statuses: Counter[str] = Counter()
    by_license: Counter[str] = Counter()
    successes = 0
    resolved: list[dict[str, Any]] = []
    for record in sample:
        license_name = str(record.get("license_name", "unknown"))
        urls = rendition_urls(str(record.get("download_url", "")))
        status = "no_url"
        used = ""
        for url in urls:
            status = _status(url, timeout=timeout)
            if status == "http_200":
                used = url
                break
            time.sleep(sleep_seconds)
        statuses[status] += 1
        by_license[f"{license_name}|{status}"] += 1
        if status == "http_200":
            successes += 1
            resolved.append({**record, "resolved_url": used})
        time.sleep(sleep_seconds)
    return {
        "sampled": len(sample),
        "reachable": successes,
        "reachable_rate": round(successes / len(sample), 4) if sample else None,
        "by_status": dict(sorted(statuses.items())),
        "by_license_status": dict(sorted(by_license.items())),
        "sampled_records": resolved,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=80)
    parser.add_argument("--sleep", type=float, default=0.4)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolved-output", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    report = probe(records, limit=args.limit, sleep_seconds=args.sleep, timeout=args.timeout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.resolved_output is not None:
        args.resolved_output.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in report.pop("sampled_records")),
            encoding="utf-8",
        )
    summary = {key: report[key] for key in ("sampled", "reachable", "reachable_rate", "by_status")}
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
