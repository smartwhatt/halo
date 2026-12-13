"""Dataset statistics tests: counters, geocoding and QA coverage."""

from __future__ import annotations

from scripts.dataset_stats import render_markdown, summarise
from tests import support
from thai_spatial.schemas import CollectionRejection, GeoInfo, ThaiRelevance


def test_summarise_counts_images_rejections_and_qa() -> None:
    images = [
        support.make_image_record(),
        support.make_image_record(image_id="img_" + "b" * 16),
    ]
    images[0].geo = GeoInfo(latitude=13.75, longitude=100.5, evidence=["gps"])
    images[0].thai_relevance = ThaiRelevance(label="thai", evidence=["category"])
    rejections = [
        CollectionRejection(
            candidate_id="wikimedia_commons:a", source="wikimedia_commons", code="license_denied", stage="license"
        ),
        CollectionRejection(
            candidate_id="wikimedia_commons:b", source="wikimedia_commons", code="license_denied", stage="license"
        ),
    ]
    qa = [support.make_qa_record(), support.make_qa_record()]
    qa[1].qa_id = "qa_" + "c" * 16
    stats = summarise(images, rejections, qa)
    assert stats["images"]["total"] == 2
    assert stats["images"]["geocoded"] == 1
    assert stats["images"]["geocoded_in_thailand"] == 1
    assert stats["images"]["thai_relevance"] == {"thai": 1}
    assert stats["rejections"]["by_code"] == {"license_denied": 2}
    assert stats["qa"]["total"] == 2
    assert stats["qa"]["verified"] == 2
    markdown = render_markdown(stats)
    assert "| images | 2 |" in markdown
