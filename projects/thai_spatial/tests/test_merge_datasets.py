"""Dataset merge tests: content dedupe, file copy, annotations and resumability."""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image as PILImage

from scripts.merge_datasets import merge_datasets
from tests import support
from thai_spatial.schemas import (
    Domain,
    ImageRecord,
    ImageSource,
    read_jsonl,
    write_jsonl,
)


def _record(root: Path, image_id: str, *, color: tuple[int, int, int]) -> ImageRecord:
    relative = f"images/thai_real/wikimedia_commons/aa/{image_id}.png"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    PILImage.new("RGB", (64, 48), color).save(path)
    payload = support.make_image_record(image_id=image_id).to_dict()
    sha256 = hashlib.sha256(image_id.encode("utf-8")).hexdigest()
    payload.update(
        {
            "domain": Domain.THAI_REAL.value,
            "source": ImageSource.WIKIMEDIA_COMMONS.value,
            "source_key": image_id,
            "content": {
                **payload["content"],
                "sha256": sha256,
                "width": 64,
                "height": 48,
                "storage_path": relative,
                "bytes": path.stat().st_size,
            },
        }
    )
    return ImageRecord.from_dict(payload)


def test_merge_copies_new_records_and_is_resumable(tmp_path) -> None:
    source, target = tmp_path / "source", tmp_path / "target"
    records = [
        _record(source, "img_" + "a" * 16, color=(255, 0, 0)),
        _record(source, "img_" + "b" * 16, color=(0, 255, 0)),
    ]
    write_jsonl(source / "images.jsonl", records)
    annotation = source / "annotations" / "wikimedia_commons" / f"{records[0].image_id}.json"
    annotation.parent.mkdir(parents=True, exist_ok=True)
    annotation.write_text('{"image_id": "' + records[0].image_id + '", "objects": []}', encoding="utf-8")
    target.mkdir()
    write_jsonl(target / "images.jsonl", [records[0]])

    stats = merge_datasets(source, target)
    assert stats["merged"] == 1
    assert stats["skipped_duplicates"] == 1
    merged = list(read_jsonl(target / "images.jsonl", ImageRecord))
    assert [record.image_id for record in merged] == [records[0].image_id, records[1].image_id]
    assert (target / records[1].content.storage_path).is_file()
    assert (target / "annotations" / "wikimedia_commons" / f"{records[0].image_id}.json").is_file()

    again = merge_datasets(source, target)
    assert again["merged"] == 0
    assert again["skipped_duplicates"] == 2
    assert len(list(read_jsonl(target / "images.jsonl", ImageRecord))) == 2


def test_merge_dry_run_writes_nothing(tmp_path) -> None:
    source, target = tmp_path / "source", tmp_path / "target"
    records = [_record(source, "img_" + "c" * 16, color=(0, 0, 255))]
    write_jsonl(source / "images.jsonl", records)
    target.mkdir()
    write_jsonl(target / "images.jsonl", [])
    stats = merge_datasets(source, target, dry_run=True)
    assert stats["merged"] == 1
    assert not (target / records[0].content.storage_path).exists()
    assert list(read_jsonl(target / "images.jsonl", ImageRecord)) == []


def test_merge_missing_stored_file_fails_loud(tmp_path) -> None:
    source, target = tmp_path / "source", tmp_path / "target"
    record = _record(source, "img_" + "d" * 16, color=(1, 2, 3))
    record.content.storage_path = "images/missing.png"
    write_jsonl(source / "images.jsonl", [record])
    target.mkdir()
    try:
        merge_datasets(source, target)
    except FileNotFoundError as error:
        assert "missing" in str(error)
    else:
        raise AssertionError("a missing stored file must raise")
