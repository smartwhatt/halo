"""Merge separately acquired image roots with validation and dedupe."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.merge_acquired_images import merge_sources
from tests import support


def _write_image_record(root: Path, image_id: str, *, license_id: str = "cc-by-4.0", source: str = "yfcc") -> dict:
    data = b"fake-image-bytes-" + image_id.encode()
    digest = hashlib.sha256(data).hexdigest()
    storage = f"images/thai_real/{source}/{image_id[:2]}/{image_id}.jpg"
    path = root / storage
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    record = support.make_image_record(image_id=image_id)
    record.source_key = f"key-{image_id}"
    record.source_url = f"https://example.test/{image_id}"
    record.file_url = f"https://example.test/{image_id}.jpg"
    record.content.sha256 = digest
    record.content.bytes = len(data)
    record.content.width = 640
    record.content.height = 480
    record.content.storage_path = storage
    record.content.dhash = hashlib.sha256(b"dhash" + image_id.encode()).hexdigest()[:16]
    record.content.phash = hashlib.sha256(b"phash" + image_id.encode()).hexdigest()[:16]
    record.license.id = license_id
    row = record.to_dict()
    row["source"] = source
    row["license"]["id"] = license_id
    row["license"]["decision"] = "allow"
    row["license"]["verified"] = True
    return row


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_merge_adds_new_rows_and_skips_duplicates_and_bad_licenses(tmp_path) -> None:
    target = tmp_path / "data"
    target.mkdir()
    existing = _write_image_record(target, "img_" + "a" * 16, source="wikimedia_commons")
    _write_jsonl(target / "images.jsonl", [existing])
    source = tmp_path / "acq"
    source.mkdir()
    new_row = _write_image_record(source, "img_" + "b" * 16)
    duplicate = _write_image_record(source, "img_" + "c" * 16, source="yfcc")
    duplicate["source_key"] = existing["source_key"]
    rejected = _write_image_record(source, "img_" + "d" * 16, license_id="cc-by-4.0")
    rejected["license"]["decision"] = "deny"
    rejected["license"]["verified"] = True
    opt_in = _write_image_record(source, "img_" + "e" * 16)
    opt_in["license"]["decision"] = "opt_in"
    opt_in["license"]["verified"] = True
    _write_jsonl(source / "images.jsonl", [new_row, duplicate, rejected, opt_in])
    report = merge_sources(target_root=target, source_roots=[source], execute=False)
    assert report["added"] == 1
    assert report["skipped_duplicate"] == 1
    assert report["skipped_license"] == 2
    assert len((target / "images.jsonl").read_text().splitlines()) == 1
    assert not (target / new_row["content"]["storage_path"]).exists()
    opt_in_report = merge_sources(target_root=target, source_roots=[source], execute=False, accept_opt_in=True)
    assert opt_in_report["added"] == 2  # new row + the opt_in row
    executed = merge_sources(target_root=target, source_roots=[source], execute=True, accept_opt_in=True)
    assert executed["added"] == 2
    assert (target / new_row["content"]["storage_path"]).is_file()
    assert len((target / "images.jsonl").read_text().splitlines()) == 3


def test_merge_skips_near_duplicates_by_perceptual_hash(tmp_path) -> None:
    """A different exact identity that is a perceptual copy is skipped, not added."""
    target = tmp_path / "data"
    target.mkdir()
    existing = _write_image_record(target, "img_" + "a" * 16, source="wikimedia_commons")
    _write_jsonl(target / "images.jsonl", [existing])
    source = tmp_path / "acq"
    source.mkdir()
    near = _write_image_record(source, "img_" + "b" * 16)
    near["source_key"] = "key-near"
    near["content"]["sha256"] = hashlib.sha256(b"other-bytes").hexdigest()
    near["content"]["dhash"] = f"{int(existing['content']['dhash'], 16) ^ 1:016x}"
    near["content"]["phash"] = f"{int(existing['content']['phash'], 16) ^ 1:016x}"
    _write_jsonl(source / "images.jsonl", [near])
    report = merge_sources(target_root=target, source_roots=[source], execute=True)
    assert report["added"] == 0
    assert report["skipped_near_duplicate"] == 1
    assert report["details"][0]["reason"].startswith("near-duplicate")
    assert len((target / "images.jsonl").read_text().splitlines()) == 1
    assert not (target / near["content"]["storage_path"]).exists()


def test_merge_appends_atomically_and_reports_inventory_shift(tmp_path) -> None:
    """The manifest is replaced through a temp file, validates rows and keeps a backup."""
    target = tmp_path / "data"
    target.mkdir()
    existing = _write_image_record(target, "img_" + "a" * 16, source="wikimedia_commons")
    _write_jsonl(target / "images.jsonl", [existing])
    source = tmp_path / "acq"
    source.mkdir()
    new_row = _write_image_record(source, "img_" + "b" * 16)
    invalid = _write_image_record(source, "img_" + "c" * 16)
    del invalid["attribution"]
    _write_jsonl(source / "images.jsonl", [new_row, invalid])
    report = merge_sources(target_root=target, source_roots=[source], execute=True)
    assert report["added"] == 1
    assert report["skipped_invalid"] == 1
    assert report["before"]["total"] == 1
    assert report["after"]["total"] == 2
    assert report["after"]["by_domain_source"] == {"thai_real/wikimedia_commons": 1, "thai_real/yfcc": 1}
    assert report["before"]["by_domain"] == {"thai_real": 1}
    assert (target / "images.jsonl.bak").is_file()
    rows = [json.loads(line) for line in (target / "images.jsonl").read_text().splitlines()]
    assert [row["image_id"] for row in rows] == [existing["image_id"], new_row["image_id"]]
    assert not list(target.glob(".*.tmp"))
