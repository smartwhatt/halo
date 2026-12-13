"""Contact-sheet and rejection-report tests.

Builds real Pillow images plus records in `tmp_path`, renders the HTML and checks
that attribution, license evidence, Thai/geo context and escaping reach the page,
and that thumbnails and paginated pages are created.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from tests.support import make_image_record
from thai_spatial.data.collectors.report import write_contact_sheet, write_rejection_summary
from thai_spatial.schemas import (
    Attribution,
    CollectionRejection,
    GeoInfo,
    ImageRecord,
    ThaiRelevance,
)

TIMESTAMP = "2026-12-09T00:00:00Z"


def _record(data_root: Path, image_id: str, *, author: str = "Alice", thai: bool = False) -> ImageRecord:
    record = make_image_record(image_id=image_id)
    storage = Path("images") / f"{image_id}.png"
    target = data_root / storage
    target.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (800, 600), (40, 80, 120))
    for x in range(0, 800, 40):
        for y in range(0, 600, 40):
            image.putpixel((x, y), ((x + y) % 256, (x * 3) % 256, (y * 5) % 256))
    image.save(target)
    record.content.storage_path = storage.as_posix()
    record.content.bytes = target.stat().st_size
    record.content.width = 800
    record.content.height = 600
    record.attribution = Attribution(
        attribution_text=f"{author}, CC BY 4.0, via Example, https://example.org/{image_id}",
        source_page_url=f"https://example.org/{image_id}",
        author=author,
        license_url="https://creativecommons.org/licenses/by/4.0/",
    )
    record.near_duplicate_group = "nd_abc123"
    if thai:
        record.thai_relevance = ThaiRelevance(label="thai", evidence=["category: Markets in Thailand"])
        record.geo = GeoInfo(place_name="Bangkok", country="Thailand", country_code="TH")
    return record


def test_contact_sheet_renders_evidence_and_thumbnails(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    records = [
        _record(data_root, "img_" + "1" * 16, thai=True),
        _record(data_root, "img_" + "2" * 16),
    ]
    output = data_root / "reports" / "contact.html"
    written = write_contact_sheet(records, data_root, output, max_thumb_width=120)
    assert written == output
    page = output.read_text(encoding="utf-8")
    for record in records:
        assert record.image_id in page
        assert f"https://example.org/{record.image_id}" in page
        thumbnail = data_root / "thumbnails" / f"{record.image_id}.jpg"
        assert thumbnail.is_file()
        with Image.open(thumbnail) as image:
            assert image.format == "JPEG"
            assert image.width <= 120
    assert "../thumbnails/" in page
    assert "Alice" in page
    assert "Creative Commons Attribution 4.0" in page
    assert "cc-by-4.0" in page
    assert "allow" in page
    assert "800×600 px" in page
    assert "thai (category: Markets in Thailand)" in page
    assert "Bangkok" in page
    assert "nd_abc123" in page
    assert "2 accepted image(s)" in page
    assert "thai_real" in page
    assert "Wikimedia Commons" in page
    assert "<script" not in page


def test_contact_sheet_escapes_record_text(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    record = _record(data_root, "img_" + "3" * 16)
    record.caption = '<script>alert("xss")</script>'
    record.source_url = "https://example.org/a?x=1&y=2"
    record.attribution = Attribution(
        attribution_text='<img src=x onerror="alert(1)">, CC BY 4.0',
        source_page_url="https://example.org/a?x=1&y=2",
        author='<b onmouseover="alert(1)">evil</b>',
    )
    output = data_root / "contact.html"
    write_contact_sheet([record], data_root, output)
    page = output.read_text(encoding="utf-8")
    assert '<script>alert("xss")</script>' not in page
    assert "&lt;script&gt;" in page
    assert "<img src=x" not in page
    assert "&lt;img src=x" in page
    assert 'href="https://example.org/a?x=1&amp;y=2"' in page


def test_contact_sheet_paginates_large_runs(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    records = [_record(data_root, f"img_{index:016x}") for index in range(1, 4)]
    output = data_root / "reports" / "contact.html"
    written = write_contact_sheet(records, data_root, output, page_size=2)
    assert written == output
    second_page = output.with_name("contact_p002.html")
    assert second_page.is_file()
    first_html = output.read_text(encoding="utf-8")
    second_html = second_page.read_text(encoding="utf-8")
    assert first_html.count('class="card"') == 2
    assert records[2].image_id in second_html
    assert records[0].image_id not in second_html
    assert 'href="contact_p002.html"' in first_html
    assert 'href="contact.html"' in second_html


def test_contact_sheet_handles_an_empty_run(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    output = data_root / "reports" / "empty.html"
    write_contact_sheet([], data_root, output)
    page = output.read_text(encoding="utf-8")
    assert "No accepted images in this run." in page
    assert "0 accepted image(s)" in page


def test_rejection_summary_groups_by_code_and_stage(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    rejections = [
        CollectionRejection(
            candidate_id="openverse:1",
            source="openverse",
            code="license_denied",
            stage="license",
            detail="aggregator metadata",
            rejected_at=TIMESTAMP,
        ),
        CollectionRejection(
            candidate_id="openverse:2",
            source="openverse",
            code="license_denied",
            stage="license",
            detail="aggregator metadata",
            rejected_at=TIMESTAMP,
        ),
        CollectionRejection(
            candidate_id="open_images:3",
            source="open_images",
            code="corrupt_image",
            stage="validation",
            detail="does not decode",
            rejected_at=TIMESTAMP,
        ),
    ]
    manifest_path = data_root / "manifests" / "run" / "manifest.json"
    output = data_root / "reports" / "rejections.html"
    written = write_rejection_summary(rejections, [manifest_path], output)
    assert written == output
    page = output.read_text(encoding="utf-8")
    assert "3 rejection(s)" in page
    assert "<code>license_denied</code>" in page
    assert "<code>corrupt_image</code>" in page
    assert "<td>license</td>" in page
    assert "<td>validation</td>" in page
    assert '<span class="count">2</span>' in page
    assert "openverse:1" in page and "open_images:3" in page
    assert "manifest.json" in page
