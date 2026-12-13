"""Audit one collected data root: yield, license mix, rejection rates and coverage.

Reads the canonical `images.jsonl`/`rejections.jsonl` plus every collection
manifest under `manifests/` (per-run JSON and the per-source append-only JSONL,
which retains retryable failures such as CC BY-SA opt-in rejections). The report
answers the acquisition questions directly: where images come from, which scenes
and licenses they cover, why candidates were rejected, and how much a share-alike
opt-in run could add.

    python -m scripts.collection_audit --data-root data --output data/reports/collection_audit.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from thai_spatial.schemas import CollectionManifest, CollectionRejection, ImageRecord, read_jsonl

_LICENSE_RE = re.compile(r"(cc-by-sa-[0-9.]+|cc-by-[0-9.]+|cc0-[0-9.]+|public-domain)", re.IGNORECASE)


def _counter(values: Iterable[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def _scene_category(record: ImageRecord) -> str:
    """Best human-readable scene label: first source category, else unclassified."""
    for category in record.categories:
        label = category.strip()
        if label and not label.startswith(("open_images:", "openverse:")):
            return label
    return "unclassified"


def _retryable_failures(manifests_dir: Path) -> dict[str, dict[str, int]]:
    """Aggregate per-source retryable-failure JSONL files by code and license."""
    by_code: dict[str, Counter[str]] = {}
    by_license: dict[str, Counter[str]] = {}
    for path in sorted(manifests_dir.rglob("*.jsonl")):
        source = path.stem
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("status") != "retryable_failure":
                continue
            code = str(entry.get("code", "unknown"))
            by_code.setdefault(source, Counter())[code] += 1
            detail = str(entry.get("detail", ""))
            licences = _LICENSE_RE.findall(detail)
            for licence in licences:
                by_license.setdefault(source, Counter())[licence.lower()] += 1
    return {
        "by_code": {source: dict(sorted(counts.items())) for source, counts in sorted(by_code.items())},
        "by_license": {source: dict(sorted(counts.items())) for source, counts in sorted(by_license.items())},
    }


def _run_manifests(manifests_dir: Path) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for path in sorted(manifests_dir.rglob("manifest.json")):
        try:
            manifest = CollectionManifest.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, json.JSONDecodeError):
            continue
        runs.append(
            {
                "run_id": manifest.run_id,
                "source": manifest.source,
                "counts": manifest.counts,
                "license_counts": manifest.license_counts,
                "rejection_counts": manifest.rejection_counts,
                "duration_seconds": manifest.duration_seconds,
                "errors": manifest.errors,
            }
        )
    return runs


def _source_rates(
    images: Sequence[ImageRecord],
    rejections: Sequence[CollectionRejection],
    runs: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Per-source accepted vs rejected attempts and the rejection reason mix."""
    accepted = Counter(record.source.value for record in images)
    rejected = Counter(rejection.source for rejection in rejections)
    # Run manifests also count candidates rejected before the canonical log (retryable
    # failures such as an opt-in license); include those in the attempt denominator.
    retryable = Counter()
    for run in runs:
        for code, count in run["rejection_counts"].items():
            if code.startswith("rejected_"):
                retryable[run["source"]] += count
    table: dict[str, Any] = {}
    for source in sorted(set(accepted) | set(rejected) | set(retryable)):
        attempt_count = accepted[source] + rejected[source] + retryable[source]
        table[source] = {
            "accepted": accepted[source],
            "canonical_rejections": rejected[source],
            "retryable_failures": retryable[source],
            "attempts": attempt_count,
            "acceptance_rate": round(accepted[source] / attempt_count, 4) if attempt_count else None,
        }
    return table


def audit(data_root: Path, manifests_dir: Path) -> dict[str, Any]:
    """Build the audit payload from the data root on disk."""
    images = list(read_jsonl(data_root / "images.jsonl", ImageRecord))
    rejections = (
        list(read_jsonl(data_root / "rejections.jsonl", CollectionRejection))
        if (data_root / "rejections.jsonl").exists()
        else []
    )
    runs = _run_manifests(manifests_dir)
    retryable = _retryable_failures(manifests_dir)

    scene_categories = Counter(_scene_category(record) for record in images)
    license_counts = Counter(record.license.id for record in images)
    decision_counts = Counter(record.license.decision.value for record in images)

    opt_in_upper_bound: dict[str, int] = {}
    for source, codes in retryable["by_code"].items():
        opt_in_upper_bound[source] = sum(count for code, count in codes.items() if code == "license_opt_in_required")
    opt_in_license_seen: dict[str, int] = {}
    for run in runs:
        for licence, count in run["license_counts"].items():
            if licence.startswith("cc-by-sa"):
                opt_in_license_seen[run["source"]] = opt_in_license_seen.get(run["source"], 0) + count

    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data_root": str(data_root),
        "images": {
            "total": len(images),
            "bytes": sum(record.content.bytes for record in images),
            "by_source": _counter(record.source.value for record in images),
            "by_domain": _counter(record.domain.value for record in images),
            "by_license": dict(sorted(license_counts.items())),
            "by_license_decision": dict(sorted(decision_counts.items())),
            "near_duplicate_groups": len({record.near_duplicate_group for record in images}),
            "by_scene_category_top30": dict(scene_categories.most_common(30)),
            "distinct_scene_categories": len(scene_categories),
        },
        "canonical_rejections": {
            "total": len(rejections),
            "by_code": _counter(rejection.code for rejection in rejections),
            "by_stage": _counter(rejection.stage for rejection in rejections),
            "by_source": _counter(rejection.source for rejection in rejections),
        },
        "runs": runs,
        "retryable_failures": retryable,
        "sources": _source_rates(images, rejections, runs),
        "opt_in_potential": {
            "retryable_opt_in_candidates": dict(sorted(opt_in_upper_bound.items())),
            "share_alike_licenses_seen_in_runs": dict(sorted(opt_in_license_seen.items())),
            "note": (
                "retryable_opt_in_candidates counts candidates rejected only because the "
                "share-alike family needed --accept-opt-in; share_alike_licenses_seen counts "
                "every CC BY-SA licence the source reported (accepted or rejected)."
            ),
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    images = report["images"]
    lines = [
        "# Collection audit",
        "",
        f"Data root: `{report['data_root']}`",
        "",
        f"- accepted images: **{images['total']}** ({images['bytes'] / 1024**3:.2f} GiB)",
        f"- by source: {images['by_source']}",
        f"- by license: {images['by_license']}",
        f"- near-duplicate groups: {images['near_duplicate_groups']}",
        f"- scene categories: {images['distinct_scene_categories']} distinct",
        "",
        "| source | accepted | canonical rejections | retryable failures | attempts | acceptance rate |",
        "|---|---|---|---|---|---|",
    ]
    for source, row in report["sources"].items():
        lines.append(
            f"| {source} | {row['accepted']} | {row['canonical_rejections']} | "
            f"{row['retryable_failures']} | {row['attempts']} | {row['acceptance_rate']} |"
        )
    lines += [
        "",
        f"- canonical rejections by code: {report['canonical_rejections']['by_code']}",
        f"- retryable failures by code: {json.dumps(report['retryable_failures']['by_code'])}",
        f"- CC BY-SA opt-in candidates (upper bound): {report['opt_in_potential']['retryable_opt_in_candidates']}",
        "",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifests-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_root = args.data_root.resolve()
    manifests_dir = (args.manifests_dir or (data_root / "manifests")).resolve()
    report = audit(data_root, manifests_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report["images"]["by_source"], ensure_ascii=False))
    print(json.dumps(report["sources"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
