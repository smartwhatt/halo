"""Dry-run planning for the end-to-end VLM dataset build."""

from __future__ import annotations

from scripts.vlm_build_e2e_dataset import build_pilot_rows, estimate_plan


def _image(image_id: str, domain: str, source: str) -> dict[str, object]:
    return {
        "image_id": image_id,
        "domain": domain,
        "source": source,
        "license": {"id": "cc-by-4.0"},
    }


def test_build_pilot_rows_wraps_image_records() -> None:
    rows = build_pilot_rows([_image("img_a", "thai_real", "wikimedia_commons")])
    assert rows[0]["image_id"] == "img_a"
    assert rows[0]["image"]["domain"] == "thai_real"


def test_estimate_plan_counts_volume_and_cost() -> None:
    images = [
        _image("img_a", "thai_real", "wikimedia_commons"),
        _image("img_b", "general_real", "open_images"),
    ]
    plan = estimate_plan(
        images,
        candidates_per_tier=2,
        price_input_per_mtok=0.15,
        price_output_per_mtok=0.5,
        estimated_input_tokens=1600,
        estimated_output_tokens=900,
    )
    assert plan["images"] == 2
    assert plan["max_candidates_per_image"] == 6
    assert plan["estimated_calls"] == 2 * 13
    expected_cost = plan["estimated_calls"] * (1600 / 1e6 * 0.15 + 900 / 1e6 * 0.5)
    assert plan["estimated_cost_usd"] == round(expected_cost, 2)
    assert plan["by_domain"] == {"thai_real": 1, "general_real": 1}
    assert plan["by_source"] == {"wikimedia_commons": 1, "open_images": 1}
