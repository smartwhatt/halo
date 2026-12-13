"""Tests for the training-time source-aware prompt sampler.

Fixtures are synthetic unified QA rows built in-test; they carry the columns the
sampler reads, while the published contract retains the rest. Every selection test
pins a seed, so the assertions are deterministic rather than distributional.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter

import pytest

from thai_spatial.data.unified import contract
from thai_spatial.data.unified.sampling import (
    CURRICULA,
    DEFAULT_SOURCE_RATIOS,
    REAL_TAGGED_RELIABILITY,
    REAL_UNTAGGED_RELIABILITY,
    RENDERED_RELIABILITY,
    SamplingConfig,
    curriculum_ratios,
    realized_report,
    sample_prompts,
    sampling_weights,
    validate_ratios,
)

TASKS = contract.TASK_TYPES
ANSWERS = contract.ANSWER_TYPES
BANDS = contract.STRUCTURAL_BANDS
FRAMES = contract.REFERENCE_FRAMES
SKILLS = tuple(
    (
        "conditional_counting",
        "multi_hop_reference",
        "logical_composition",
        "spatial_comparison",
        "depth_ordering",
        "perspective_transform",
        "relative_position",
    )
)
HIGH_CONFIDENCE = "heuristic_high_confidence"


def qa_row(
    source: str,
    index: int,
    *,
    split: str = "train",
    scene: int | None = None,
    image: int | None = None,
    question: str | None = None,
    tags: tuple[str, ...] = (),
    empirical: float | None = None,
    task: str | None = None,
    answer: str | None = None,
    band: str | None = None,
) -> dict:
    """One synthetic unified QA row with the fields and JSON-list columns the sampler reads."""
    return {
        "question_id": f"{source}:q{index:06d}",
        "image_id": f"{source}:img{(index if image is None else image):06d}",
        "source": source,
        "domain": "thai_real" if source == contract.SOURCE_REAL else "rendered",
        "scene_group_id": f"{source}:scene{(index if scene is None else scene):06d}",
        "split": split,
        "source_split": split,
        "task_type": task if task is not None else TASKS[index % len(TASKS)],
        "answer_type": answer if answer is not None else ANSWERS[index % len(ANSWERS)],
        "reference_frame": FRAMES[index % len(FRAMES)],
        "structural_difficulty": band if band is not None else BANDS[index % len(BANDS)],
        "question_th": question if question is not None else f"คำถามข้อที่ {index} ทางซ้ายหรือไม่",
        "quality_tags_json": json.dumps(list(tags), ensure_ascii=False),
        "spatial_skills_json": json.dumps([SKILLS[index % len(SKILLS)]]),
        "empirical_difficulty": empirical,
    }


def pool(source: str, count: int, *, split: str = "train") -> list[dict]:
    """``count`` rows of one source, every row in its own scene group."""
    return [qa_row(source, index, split=split) for index in range(count)]


def question_ids(rows: list[dict]) -> list[str]:
    return [row["question_id"] for row in rows]


def test_validate_ratios_accepts_the_curricula_and_rejects_bad_ratios() -> None:
    """Only a positive two-source ratio summing to 1 passes; every malformed shape fails loudly."""
    validate_ratios(DEFAULT_SOURCE_RATIOS)
    for ratios in CURRICULA.values():
        validate_ratios(ratios)
    for bad in (
        {"rendered": 0.75},
        {"rendered": 0.75, "real": 0.25, "synthetic": 0.0},
        {"rendered": 0.75, "real": 0.30},
        {"rendered": 0.0, "real": 1.0},
        {"rendered": 1.01, "real": -0.01},
        {"rendered": "0.75", "real": "0.25"},
        {1: 0.75, 2: 0.25},
    ):
        with pytest.raises(ValueError):
            validate_ratios(bad)
    with pytest.raises(ValueError):
        SamplingConfig(source_ratios={"rendered": 0.75, "real": 0.10})
    with pytest.raises(ValueError):
        SamplingConfig(per_scene_cap=0)
    with pytest.raises(ValueError):
        SamplingConfig(split="audit")


def test_source_allocation_matches_the_75_25_ratio_exactly_at_n_2000() -> None:
    """A 75/25 config at n=2000 selects exactly 1500 rendered and 500 real rows."""
    rows = pool("rendered", 2500) + pool("real", 2500)
    result = sample_prompts(rows, 2000, SamplingConfig())
    assert result.report["requested"] == 2000
    assert result.report["source_quotas"] == {"rendered": 1500, "real": 500}
    assert result.report["rows_by_source"] == {"rendered": 1500, "real": 500}
    assert result.report["ratios_by_source"]["rendered"] == pytest.approx(0.75)
    assert result.report["ratios_by_source"]["real"] == pytest.approx(0.25)
    assert len(result.rows) == 2000
    odd = sample_prompts(rows, 2001, SamplingConfig())
    assert odd.report["rows_by_source"] == {"rendered": 1501, "real": 500}


def test_sampling_is_deterministic_and_input_order_independent() -> None:
    """The same config and rows select the same ids in any input order; a new seed moves the set."""
    rows = pool("rendered", 800) + pool("real", 800)
    first = sample_prompts(rows, 400, SamplingConfig(seed=7))
    second = sample_prompts(list(reversed(rows)), 400, SamplingConfig(seed=7))
    assert question_ids(first.rows) == question_ids(second.rows)
    assert first.report == second.report
    assert question_ids(first.rows) == sorted(question_ids(first.rows))
    other_seed = sample_prompts(rows, 400, SamplingConfig(seed=8))
    assert question_ids(other_seed.rows) != question_ids(first.rows)


def test_per_scene_cap_limits_prompts_from_one_scene_group() -> None:
    """The default cap keeps one prompt per scene group; a raised cap fills the quota up to it."""
    rows = [qa_row("rendered", index, scene=index // 5, image=index // 5) for index in range(1000)]
    rows += pool("real", 1000)
    capped = sample_prompts(rows, 1000, SamplingConfig())
    rendered_scenes = Counter(row["scene_group_id"] for row in capped.rows if row["source"] == "rendered")
    assert capped.report["rows_by_source"]["rendered"] == 200
    assert max(rendered_scenes.values()) == 1
    assert any("rendered" in warning for warning in capped.report["warnings"])

    relaxed = sample_prompts(rows, 1000, SamplingConfig(per_scene_cap=4))
    rendered_scenes = Counter(row["scene_group_id"] for row in relaxed.rows if row["source"] == "rendered")
    assert relaxed.report["rows_by_source"]["rendered"] == 750
    assert max(rendered_scenes.values()) <= 4
    assert relaxed.report["scene_reuse_max"] <= 4


def test_stratification_covers_every_task_type_answer_type_and_band() -> None:
    """The stratified fill keeps every categorical value the source holds in the sample."""
    rows = pool("rendered", 1200) + pool("real", 1200)
    result = sample_prompts(rows, 800, SamplingConfig(seed=3))
    for source in contract.SOURCES:
        selected = [row for row in result.rows if row["source"] == source]
        assert {row["task_type"] for row in selected} == set(TASKS)
        assert {row["answer_type"] for row in selected} == set(ANSWERS)
        assert {row["structural_difficulty"] for row in selected} == set(BANDS)
        assert set(result.report["task_type_counts"][source]) == set(TASKS)
        assert sum(result.report["task_type_counts"][source].values()) == len(selected)
    assert result.report["unsaturated_cell_warnings"] == []
    assert result.report["warnings"] == []


def test_reliability_weights_prefer_rendered_and_keep_untagged_real_eligible() -> None:
    """Rendered exact geometry outweighs a tagged real row, which outweighs an untagged one."""
    config = SamplingConfig()
    tagged = qa_row("real", 0, tags=(HIGH_CONFIDENCE,))
    untagged = qa_row("real", 1)
    assert sampling_weights(qa_row("rendered", 0), config) == pytest.approx(RENDERED_RELIABILITY)
    assert sampling_weights(tagged, config) == pytest.approx(REAL_TAGGED_RELIABILITY)
    assert sampling_weights(untagged, config) == pytest.approx(REAL_UNTAGGED_RELIABILITY)
    assert RENDERED_RELIABILITY > REAL_TAGGED_RELIABILITY > REAL_UNTAGGED_RELIABILITY

    rows = pool("rendered", 1500)
    rows += [qa_row("real", index, tags=(HIGH_CONFIDENCE,)) for index in range(500)]
    rows += [qa_row("real", 500 + index) for index in range(500)]
    result = sample_prompts(rows, 2000, SamplingConfig(seed=11))
    real_selected = [row for row in result.rows if row["source"] == "real"]
    tagged_count = sum(HIGH_CONFIDENCE in json.loads(row["quality_tags_json"]) for row in real_selected)
    untagged_count = len(real_selected) - tagged_count
    assert tagged_count > untagged_count, "the tagged real rows must rank above the untagged ones"
    assert untagged_count > 0, "untagged real rows stay eligible and are still selected"
    assert result.report["quality_tag_counts"]["real"]["untagged"] == untagged_count

    unweighted = sample_prompts(rows, 2000, SamplingConfig(seed=11, reliability_weighted=False))
    unweighted_real = [row for row in unweighted.rows if row["source"] == "real"]
    unweighted_tagged = sum(HIGH_CONFIDENCE in json.loads(row["quality_tags_json"]) for row in unweighted_real)
    assert unweighted_tagged != tagged_count


def test_empirical_difficulty_prefers_mid_difficulty_and_is_optional() -> None:
    """Mid empirical difficulty doubles the weight; null is neutral and the flag turns it off."""
    config = SamplingConfig()
    assert sampling_weights(qa_row("rendered", 0, empirical=None), config) == pytest.approx(1.0)
    assert sampling_weights(qa_row("rendered", 0, empirical=0.5), config) == pytest.approx(2.0)
    assert sampling_weights(qa_row("rendered", 0, empirical=0.0), config) == pytest.approx(1.0)
    assert sampling_weights(qa_row("rendered", 0, empirical=1.0), config) == pytest.approx(1.0)
    assert sampling_weights(qa_row("rendered", 0, empirical=0.8), config) == pytest.approx(1.4)
    unweighted = SamplingConfig(empirical_difficulty_priority=False)
    assert sampling_weights(qa_row("rendered", 0, empirical=0.5), unweighted) == pytest.approx(1.0)

    rows = pool("rendered", 1600)
    for index, row in enumerate(rows):
        row["empirical_difficulty"] = 0.5 if index < 800 else 0.0
    rows += pool("real", 1600)
    result = sample_prompts(rows, 1200, SamplingConfig(seed=5))
    mid = sum(row["empirical_difficulty"] == 0.5 for row in result.rows)
    saturated = sum(row["empirical_difficulty"] == 0.0 for row in result.rows)
    assert mid > saturated

    invalid = qa_row("rendered", 0)
    invalid["empirical_difficulty"] = 1.5
    with pytest.raises(ValueError, match="empirical_difficulty"):
        sampling_weights(invalid, config)


def test_curriculum_ratios_cover_the_three_stages_and_reach_the_sampler() -> None:
    """90/10, 75/25 and 60/40 select the matching source counts; an unknown stage raises."""
    assert curriculum_ratios("warmup") == {"rendered": 0.90, "real": 0.10}
    assert curriculum_ratios("main") == {"rendered": 0.75, "real": 0.25}
    assert curriculum_ratios("adapt") == {"rendered": 0.60, "real": 0.40}
    with pytest.raises(ValueError, match="unknown curriculum"):
        curriculum_ratios("finetune")

    rows = pool("rendered", 1500) + pool("real", 1500)
    for name, rendered in (("warmup", 900), ("main", 750), ("adapt", 600)):
        result = sample_prompts(rows, 1000, SamplingConfig(source_ratios=curriculum_ratios(name)))
        assert result.report["rows_by_source"]["rendered"] == rendered
        assert result.report["rows_by_source"]["real"] == 1000 - rendered


def test_report_records_distributions_warnings_and_a_stable_id_hash() -> None:
    """The report carries every realized distribution and an id hash the caller can pin."""
    rows = pool("rendered", 600) + pool("real", 600)
    result = sample_prompts(rows, 400, SamplingConfig(seed=2))
    report = result.report
    for key in (
        "requested",
        "selected",
        "rows_by_source",
        "ratios_by_source",
        "task_type_counts",
        "answer_type_counts",
        "structural_difficulty_counts",
        "shift_counts",
        "scene_reuse_max",
        "quality_tag_counts",
        "dropped_duplicates",
        "dropped_off_split",
        "unsaturated_cell_warnings",
        "warnings",
        "question_id_sha256",
    ):
        assert key in report
    json.dumps(report)  # the report must stay JSON-serializable for a run log
    expected_sha = hashlib.sha256("\n".join(sorted(question_ids(result.rows))).encode()).hexdigest()
    assert report["question_id_sha256"] == expected_sha
    assert report["selected"] == len(result.rows) == 400
    assert sum(report["rows_by_source"].values()) == 400
    for axis in ("task_type_counts", "answer_type_counts", "structural_difficulty_counts", "shift_counts"):
        assert sum(report[axis]["rendered"].values()) == report["rows_by_source"]["rendered"]
        assert sum(report[axis]["real"].values()) == report["rows_by_source"]["real"]
    assert report["scene_reuse_max"] == 1
    helper = realized_report(result.rows)
    for key, value in helper.items():
        assert report[key] == value


def test_duplicate_questions_are_dropped_and_conflicting_ids_fail() -> None:
    """A repeated image/question pair is counted and dropped; one id with two contents raises."""
    rows = pool("rendered", 400)
    duplicates = [dict(rows[0], question_id=f"rendered:qdup{index:06d}") for index in range(10)]
    val_rows = [qa_row("rendered", 1000 + index, split="val") for index in range(10)]
    result = sample_prompts(rows + duplicates + [dict(rows[1])] + val_rows, 200, SamplingConfig(split="train"))
    assert result.report["dropped_duplicates"] == 11
    assert result.report["dropped_off_split"] == 10
    selected = question_ids(result.rows)
    assert not any(question_id.startswith("rendered:qdup") for question_id in selected)
    assert all(row["split"] == "train" for row in result.rows)
    pairs = [(row["image_id"], row["question_th"]) for row in result.rows]
    assert len(set(pairs)) == len(pairs)

    conflicting = dict(rows[0], image_id="rendered:img999999")
    with pytest.raises(ValueError, match="conflicting"):
        sample_prompts([rows[0], conflicting], 1, SamplingConfig())


def test_a_source_that_cannot_fill_its_quota_returns_what_exists_with_a_warning() -> None:
    """A small real partition yields fewer rows and a warning instead of an exception."""
    rows = pool("rendered", 1200) + pool("real", 10)
    result = sample_prompts(rows, 400, SamplingConfig())
    assert result.report["rows_by_source"] == {"rendered": 300, "real": 10}
    assert len(result.rows) == 310
    assert any("real" in warning for warning in result.report["warnings"])

    only_rendered = sample_prompts(pool("rendered", 400), 100, SamplingConfig())
    assert only_rendered.report["rows_by_source"]["real"] == 0
    assert any("no rows" in warning for warning in only_rendered.report["warnings"])
