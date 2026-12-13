"""YFCC reachability probe: URL derivation logic."""

from __future__ import annotations

from scripts.yfcc_probe import rendition_urls


def test_rendition_urls_prefers_the_b_rendition() -> None:
    assert rendition_urls("http://farm1.staticflickr.com/1/29060_e90c2a0c1c.jpg") == [
        "http://farm1.staticflickr.com/1/29060_e90c2a0c1c_b.jpg",
        "http://farm1.staticflickr.com/1/29060_e90c2a0c1c.jpg",
    ]


def test_rendition_urls_keeps_unknown_extensions_untouched() -> None:
    assert rendition_urls("http://example.org/video.mp4") == ["http://example.org/video.mp4"]
    assert rendition_urls("") == []
