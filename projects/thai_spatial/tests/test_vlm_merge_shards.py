"""Bulk shard merge aggregation."""

from __future__ import annotations

from scripts.vlm_merge_shards import merge_stats


def test_merge_stats_sums_counters_and_recomputes_rates() -> None:
    merged = merge_stats(
        [
            {
                "dataset_version": "pilot",
                "images_processed": 10,
                "accepted_images": 4,
                "accepted_questions": 6,
                "rejected_questions": 9,
                "candidates_generated": 30,
                "candidates_selected": 6,
                "cost_usd": 0.12,
                "task_types": {"relative_position": 4, "depth_order": 2},
                "difficulty": {"easy": 2, "medium": 3, "hard": 1},
                "candidate_rejection_codes": {"critic_rejected": 5},
                "selected_reasoning_primitives": {"RELATE": 4, "ORDER": 2},
            },
            {
                "dataset_version": "pilot",
                "images_processed": 10,
                "accepted_images": 5,
                "accepted_questions": 7,
                "rejected_questions": 8,
                "candidates_generated": 28,
                "candidates_selected": 7,
                "cost_usd": 0.11,
                "task_types": {"relative_position": 3, "spatial_counting": 4},
                "difficulty": {"easy": 3, "medium": 2, "hard": 2},
                "candidate_rejection_codes": {"answer_leakage": 2},
                "selected_reasoning_primitives": {"RELATE": 3, "COUNT": 4},
            },
        ]
    )
    assert merged["images_processed"] == 20
    assert merged["accepted_questions"] == 13
    assert merged["image_acceptance_rate"] == 0.45
    assert merged["valid_questions_per_image"] == 0.65
    assert merged["task_types"] == {"relative_position": 7, "depth_order": 2, "spatial_counting": 4}
    assert merged["candidate_rejection_codes"] == {"critic_rejected": 5, "answer_leakage": 2}
    assert merged["reasoning_diversity"] == 3
    assert merged["cost_usd"] == 0.23
    assert merged["cost_per_accepted_question"] == round(0.23 / 13, 6)
