"""Candidate-count ablation report aggregation."""

from __future__ import annotations

from scripts.vlm_candidate_ablation import render_report, summarize_run


def test_summarize_run_reports_cost_diversity_and_difficulty_gradients() -> None:
    stats = {
        "images_processed": 8,
        "accepted_images": 6,
        "image_acceptance_rate": 0.75,
        "accepted_questions": 12,
        "cost_usd": 0.24,
        "reasoning_diversity": 4,
        "selected_reasoning_primitives": {"RELATE": 6, "ORDER": 3, "COUNT": 2, "TRANSFORM": 1},
        "task_types": {"relative_position": 6, "depth_order": 3, "spatial_counting": 2, "perspective": 1},
    }
    candidates = [
        {
            "status": "selected",
            "difficulty_band": "easy",
            "reasoning_depth": 1,
            "critic": {"dimensions": {"spatial_difficulty": {"score": 3}}},
        },
        {
            "status": "selected",
            "difficulty_band": "hard",
            "reasoning_depth": 3,
            "critic": {"dimensions": {"spatial_difficulty": {"score": 5}}},
        },
        {"status": "rejected", "rejection_codes": ["critic_rejected", "answer_leakage"]},
    ]
    summary = summarize_run(stats, candidates, candidates_per_tier=3)
    assert summary["accepted_questions"] == 12
    assert summary["accepted_questions_per_image"] == 1.5
    assert summary["cost_per_accepted_question"] == 0.02
    assert summary["reasoning_diversity"] == 4
    assert summary["difficulty_separation"]["easy"]["mean_reasoning_depth"] == 1.0
    assert summary["difficulty_separation"]["hard"]["mean_spatial_difficulty_score"] == 5.0
    assert summary["candidate_rejection_codes"] == {"critic_rejected": 1, "answer_leakage": 1}
    assert summary["human_rated_correctness"] is None


def test_report_renders_every_config_and_pending_human_rating() -> None:
    results = [
        {
            "config": "candidates_3",
            "images": 8,
            "accepted_questions": 4,
            "accepted_questions_per_image": 0.5,
            "candidates_generated": 24,
            "candidates_selected": 4,
            "cost_usd": 0.1,
            "cost_per_accepted_question": 0.025,
            "reasoning_diversity": 3,
            "difficulty_separation": {
                "easy": {"selected": 2, "mean_reasoning_depth": 1.0, "mean_spatial_difficulty_score": 3.0}
            },
        }
    ]
    report = render_report(results)  # type: ignore[arg-type]
    assert "candidates_3" in report
    assert "$0.025" in report
    assert "Human-rated correctness is pending" in report
