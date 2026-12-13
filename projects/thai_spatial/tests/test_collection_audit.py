"""Collection audit and license partition tests."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from scripts.collection_audit import audit, render_markdown
from scripts.partition_by_license import partition
from tests import support
from thai_spatial.schemas import (
    CollectionManifest,
    CollectionRejection,
    LicenseDecision,
    read_jsonl,
    write_jsonl,
)


def _write_audit_fixture(root: Path) -> None:
    images = [support.make_image_record(), support.make_image_record(image_id="img_" + "b" * 16)]
    write_jsonl(root / "images.jsonl", images)
    write_jsonl(
        root / "rejections.jsonl",
        [
            CollectionRejection(
                candidate_id="wikimedia_commons:File:Small.jpg",
                source="wikimedia_commons",
                code="resolution_below_minimum",
                stage="validation",
            )
        ],
    )
    run_dir = root / "manifests" / "run-1"
    run_dir.mkdir(parents=True)
    manifest = CollectionManifest(
        run_id="run-1",
        source="wikimedia_commons",
        created_at="2026-12-09T00:00:00Z",
        pipeline_version="0.1.0",
        config_hash="0" * 16,
        query_plan=["deepcat:Markets in Thailand"],
        counts={"accepted": 2, "discovered": 20, "fetched": 2, "skipped": 3},
        bytes_accepted=100,
        license_counts={"cc-by-4.0": 2, "cc-by-sa-4.0": 5},
        rejection_counts={"rejected_license_opt_in_required": 5, "rejected_download_failed:http_429": 1},
    )
    (run_dir / "manifest.json").write_text(json.dumps(manifest.to_dict()), encoding="utf-8")
    retryable = "\n".join(
        [
            json.dumps(
                {
                    "candidate_id": "wikimedia_commons:File:SA.jpg",
                    "code": "license_opt_in_required",
                    "detail": "cc-by-sa-4.0 is share-alike and needs the opt-in",
                    "status": "retryable_failure",
                }
            ),
            json.dumps(
                {
                    "candidate_id": "wikimedia_commons:File:Slow.jpg",
                    "code": "download_failed:http_429",
                    "detail": "too many requests",
                    "status": "retryable_failure",
                }
            ),
        ]
    )
    (run_dir / "wikimedia_commons.jsonl").write_text(retryable + "\n", encoding="utf-8")


def test_audit_reports_yield_rejections_and_opt_in_potential(tmp_path: Path) -> None:
    _write_audit_fixture(tmp_path)
    report = audit(tmp_path, tmp_path / "manifests")
    assert report["images"]["total"] == 2
    assert report["images"]["by_source"] == {"wikimedia_commons": 2}
    assert report["canonical_rejections"]["by_code"] == {"resolution_below_minimum": 1}
    assert report["retryable_failures"]["by_code"]["wikimedia_commons"] == {
        "download_failed:http_429": 1,
        "license_opt_in_required": 1,
    }
    assert report["opt_in_potential"]["retryable_opt_in_candidates"] == {"wikimedia_commons": 1}
    assert report["opt_in_potential"]["share_alike_licenses_seen_in_runs"] == {"wikimedia_commons": 5}
    source = report["sources"]["wikimedia_commons"]
    assert source["accepted"] == 2
    assert source["canonical_rejections"] == 1
    assert source["retryable_failures"] == 6  # run-manifest rejection counts
    assert source["attempts"] == 9
    assert "Collection audit" in render_markdown(report)


def test_partition_splits_strict_and_optin_records(tmp_path: Path) -> None:
    strict = support.make_image_record()
    optin = support.make_image_record(image_id="img_" + "c" * 16)
    optin.license = replace(
        optin.license,
        id="cc-by-sa-4.0",
        name="Creative Commons Attribution-ShareAlike 4.0",
        decision=LicenseDecision.OPT_IN,
        share_alike=True,
        url="https://creativecommons.org/licenses/by-sa/4.0/",
    )
    qa_strict = support.make_qa_record()
    qa_optin = support.make_qa_record(image_id=optin.image_id)
    qa_optin.qa_id = "qa_" + "d" * 16
    images_path = tmp_path / "images.jsonl"
    write_jsonl(images_path, [strict, optin])
    summary = partition([strict, optin], [qa_strict, qa_optin], tmp_path / "partitions")
    assert summary["strict"]["images"] == 1
    assert summary["optin"]["images"] == 1
    assert summary["optin"]["qa"] == 1
    assert "cc-by-sa-4.0" in summary["optin"]["by_license"]
    strict_images = list(read_jsonl(tmp_path / "partitions" / "images_strict.jsonl", type(strict)))
    assert [record.image_id for record in strict_images] == [strict.image_id]
    assert (tmp_path / "partitions" / "partition_stats.json").is_file()
