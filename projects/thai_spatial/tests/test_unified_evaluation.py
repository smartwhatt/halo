"""Tests for the fixed stratified evaluation manifests.

Fixtures are synthetic unified QA rows built in-test with every row in its own scene group
unless a test wants a small split, so scene-diversity and skill-coverage behaviour is
exercised deliberately rather than accidentally.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter

import pytest

from thai_spatial.data.unified import contract
from thai_spatial.data.unified.evaluation import (
    EVAL_CREATED_FOR,
    EVAL_MANIFEST_SCHEMA_VERSION,
    EvalSelection,
    build_eval_manifest,
    verify_manifest,
)

TASKS = contract.TASK_TYPES
ANSWERS = contract.ANSWER_TYPES
BANDS = contract.STRUCTURAL_BANDS
SKILLS = (
    "conditional_counting",
    "multi_hop_reference",
    "logical_composition",
    "spatial_comparison",
    "depth_ordering",
    "perspective_transform",
    "relative_position",
)


def qa_row(
    source: str,
    index: int,
    *,
    split: str = "val",
    scene: int | None = None,
    image: int | None = None,
    task: str | None = None,
    answer: str | None = None,
    band: str | None = None,
    skills: tuple[str, ...] | None = None,
) -> dict:
    """One synthetic unified QA row with the fields the evaluation manifest reads."""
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
        "reference_frame": "image_plane",
        "structural_difficulty": band if band is not None else BANDS[index % len(BANDS)],
        "question_th": f"คำถามข้อที่ {index} ทางซ้ายหรือไม่",
        "spatial_skills_json": json.dumps(list(skills if skills is not None else (SKILLS[index % len(SKILLS)],))),
    }


def pool(source: str, count: int, *, split: str = "val", start: int = 0) -> list[dict]:
    """``count`` rows of one source from ``start``, every row in its own scene group."""
    return [qa_row(source, start + index, split=split) for index in range(count)]


def selection_sha(rows: list[dict]) -> str:
    """The manifest hash the module records: sha256 over sorted source::question_id pairs."""
    payload = "\n".join(sorted(f"{row['source']}::{row['question_id']}" for row in rows))
    return hashlib.sha256(payload.encode()).hexdigest()


def refreshed(selection: EvalSelection, rows: list[dict]) -> EvalSelection:
    """Copy ``selection`` with its hash, counts and scene block recomputed for ``rows``."""
    manifest = json.loads(json.dumps(selection.manifest))
    manifest["selection_sha256"] = selection_sha(rows)
    manifest["total"] = len(rows)
    manifest["realized"] = {source: sum(row["source"] == source for row in rows) for source in contract.SOURCES}
    rendered = [row for row in rows if row["source"] == "rendered"]
    scenes = Counter(row["scene_group_id"] for row in rendered)
    images = Counter(row["image_id"] for row in rendered)
    manifest["scene_counts"]["rendered"] = {
        "questions": len(rendered),
        "images": len(images),
        "scene_groups": len(scenes),
        "max_questions_per_scene_group": max(scenes.values(), default=0),
        "max_questions_per_image": max(images.values(), default=0),
        "relaxed": False,
        "relaxation_level": 0,
    }
    return EvalSelection(rows=rows, manifest=manifest)


def test_per_source_selection_is_exact_and_scene_diverse() -> None:
    """300 rendered + 300 real questions, no repeated image or scene group, all verifiable."""
    rows = pool("rendered", 600) + pool("real", 600)
    selection = build_eval_manifest(rows, per_source=300, seed=0)
    assert selection.manifest["realized"] == {"rendered": 300, "real": 300}
    assert selection.manifest["targets"] == {"rendered": 300, "real": 300}
    assert selection.manifest["total"] == 600
    assert len(selection.rows) == 600
    assert len({row["image_id"] for row in selection.rows}) == 600
    assert len({row["scene_group_id"] for row in selection.rows}) == 600
    for source in contract.SOURCES:
        counts = selection.manifest["scene_counts"][source]
        assert counts["questions"] == 300
        assert counts["max_questions_per_scene_group"] == 1
        assert counts["max_questions_per_image"] == 1
        assert counts["relaxed"] is False
        assert sum(selection.manifest["distributions"]["task_type"][source].values()) == 300
        assert sum(selection.manifest["distributions"]["answer_type"][source].values()) == 300
        assert sum(selection.manifest["distributions"]["structural_band"][source].values()) == 300
        assert sum(selection.manifest["distributions"]["spatial_skill"][source].values()) == 300
    assert selection.manifest["warnings"] == []
    verify_manifest(selection, rows)


def test_manifest_is_json_serializable_and_freezes_schema_and_provenance() -> None:
    """The manifest names its schema, contract version, purpose and creation target."""
    rows = pool("rendered", 500) + pool("real", 500)
    selection = build_eval_manifest(rows, per_source=200)
    manifest = selection.manifest
    json.dumps(manifest)
    assert manifest["schema_version"] == EVAL_MANIFEST_SCHEMA_VERSION
    assert manifest["unified_schema_version"] == contract.UNIFIED_SCHEMA_VERSION
    assert manifest["created_for"] == EVAL_CREATED_FOR
    assert manifest["split"] == "val"
    assert manifest["sealed"] is False
    assert manifest["purpose"] == "model_selection_diagnostics"
    assert "created_at" not in manifest and "timestamp" not in manifest


def test_manifest_hash_is_stable_and_order_independent() -> None:
    """The same rows in any order produce the same ids and the same pinned hash."""
    rows = pool("rendered", 500) + pool("real", 500)
    first = build_eval_manifest(rows, per_source=200, seed=4)
    second = build_eval_manifest(list(reversed(rows)), per_source=200, seed=4)
    assert [row["question_id"] for row in first.rows] == [row["question_id"] for row in second.rows]
    assert first.manifest == second.manifest
    assert first.manifest["selection_sha256"] == selection_sha(first.rows)
    other_seed = build_eval_manifest(rows, per_source=200, seed=5)
    assert other_seed.manifest["selection_sha256"] != first.manifest["selection_sha256"]
    verify_manifest(first, rows)


def test_scene_group_relaxation_is_recorded_when_the_split_is_too_small() -> None:
    """A split with fewer distinct scene groups than requested relaxes only what it must."""
    rows = [
        qa_row("rendered", scene * 4 + image * 2 + repeat, scene=scene, image=scene * 2 + image)
        for scene in range(150)
        for image in range(2)
        for repeat in range(2)
    ]
    selection = build_eval_manifest(rows, per_source=300, seed=0)
    counts = selection.manifest["scene_counts"]["rendered"]
    assert selection.manifest["realized"]["rendered"] == 300
    assert counts["relaxed"] is True
    assert counts["relaxation_level"] == 1, "2 images per scene group cover 300 questions with unique images"
    assert counts["max_questions_per_scene_group"] == 2
    assert counts["max_questions_per_image"] == 1
    assert any("relaxed" in warning for warning in selection.manifest["warnings"])
    verify_manifest(selection, rows)


def test_image_uniqueness_relaxation_is_recorded_for_a_tiny_split() -> None:
    """A split with too few images relaxes image uniqueness to the smallest level that fills."""
    rows = [qa_row("rendered", index, scene=index // 10, image=index // 10) for index in range(400)]
    selection = build_eval_manifest(rows, per_source=120, seed=0)
    counts = selection.manifest["scene_counts"]["rendered"]
    assert selection.manifest["realized"]["rendered"] == 120
    assert counts["relaxed"] is True
    assert counts["relaxation_level"] == 2
    assert counts["max_questions_per_image"] == counts["max_questions_per_scene_group"]
    assert 2 <= counts["max_questions_per_image"] <= 10
    verify_manifest(selection, rows)


def test_test_seal_selects_only_the_test_split_and_marks_the_manifest() -> None:
    """A sealed manifest is built from test rows only and says it is for the final evaluation."""
    rows = (
        pool("rendered", 300, split="train", start=0)
        + pool("rendered", 300, split="test", start=300)
        + pool("real", 300, split="train", start=600)
        + pool("real", 300, split="test", start=900)
    )
    selection = build_eval_manifest(rows, per_source=200, test_seal=True)
    manifest = selection.manifest
    assert manifest["sealed"] is True
    assert manifest["split"] == "test"
    assert manifest["purpose"] == "final_evaluation_after_model_selection"
    assert len(selection.rows) == 400
    assert all(row["split"] == "test" for row in selection.rows)
    test_ids = {row["question_id"] for row in rows if row["split"] == "test"}
    train_ids = {row["question_id"] for row in rows if row["split"] == "train"}
    assert {row["question_id"] for row in selection.rows} <= test_ids
    assert not {row["question_id"] for row in selection.rows} & train_ids
    verify_manifest(selection, rows)


def test_min_per_skill_top_up_covers_a_skill_the_proportional_fill_undersamples() -> None:
    """A skill concentrated in one dense stratum still reaches the minimum without losing the total."""
    rows = [
        qa_row(
            "rendered",
            index,
            task="existence",
            answer="boolean",
            band="elementary",
            skills=("depth_ordering",) if index < 40 else ("relative_position",),
        )
        for index in range(240)
    ]
    rows += pool("rendered", 160, start=240)
    rows += pool("real", 400)
    selection = build_eval_manifest(rows, per_source=100, seed=2, min_per_skill=10)
    skill_counts = selection.manifest["distributions"]["spatial_skill"]["rendered"]
    assert selection.manifest["realized"] == {"rendered": 100, "real": 100}
    assert skill_counts, "the fixture must populate the skill axis"
    for skill, count in skill_counts.items():
        assert count >= 10, f"{skill} stayed below the per-skill minimum"
    assert selection.manifest["warnings"] == []
    verify_manifest(selection, rows)


def test_control_fraction_marks_a_deterministic_subset() -> None:
    """The control subset is a seeded fraction of the selection, stable across input order."""
    rows = pool("rendered", 500) + pool("real", 500)
    before = json.dumps(rows)
    selection = build_eval_manifest(rows, per_source=200, seed=1, control_fraction=0.1)
    assert json.dumps(rows) == before, "building the manifest must not mutate the QA rows"
    control = selection.manifest["control"]
    assert control["fraction"] == pytest.approx(0.1)
    assert control["count"] == 40
    assert control["question_ids"] == sorted(control["question_ids"])
    selected_ids = {row["question_id"] for row in selection.rows}
    assert set(control["question_ids"]) <= selected_ids
    repeat = build_eval_manifest(list(reversed(rows)), per_source=200, seed=1, control_fraction=0.1)
    assert repeat.manifest["control"] == control
    none = build_eval_manifest(rows, per_source=200, control_fraction=0.0)
    assert none.manifest["control"]["count"] == 0


def test_verify_manifest_rejects_tampered_ids_hashes_and_corpus() -> None:
    """A broken id list, hash or corpus is refused; a duplicate scene group outside the record is too."""
    rows = [qa_row("rendered", index, scene=index // 2) for index in range(500)]
    rows += pool("real", 500)
    selection = build_eval_manifest(rows, per_source=200, seed=3)
    verify_manifest(selection, rows)

    tampered_rows = [dict(row) for row in selection.rows]
    tampered_rows[0]["question_id"] = "rendered:qmissing0"
    with pytest.raises(ValueError):
        verify_manifest(EvalSelection(rows=tampered_rows, manifest=selection.manifest), rows)

    tampered_manifest = dict(selection.manifest, selection_sha256="0" * 64)
    with pytest.raises(ValueError, match="sha256"):
        verify_manifest(EvalSelection(rows=selection.rows, manifest=tampered_manifest), rows)

    tampered_content = [dict(row) for row in selection.rows]
    other_task = "existence" if tampered_content[0]["task_type"] != "existence" else "comparison"
    tampered_content[0]["task_type"] = other_task
    with pytest.raises(ValueError, match="differs"):
        verify_manifest(EvalSelection(rows=tampered_content, manifest=selection.manifest), rows)

    excluded = selection.rows[0]["question_id"]
    with pytest.raises(ValueError, match="absent"):
        verify_manifest(selection, [row for row in rows if row["question_id"] != excluded])

    selected_ids = {row["question_id"] for row in selection.rows}
    used_scene = next(row for row in selection.rows if row["source"] == "rendered")["scene_group_id"]
    twin = next(
        row
        for row in rows
        if row["source"] == "rendered"
        and row["scene_group_id"] == used_scene
        and row["question_id"] not in selected_ids
    )
    doubled = refreshed(selection, [*selection.rows, twin])
    with pytest.raises(ValueError, match="scene group"):
        verify_manifest(doubled, rows)


def test_verify_manifest_rejects_cross_source_scene_group_collision() -> None:
    """A scene group id shared by the real and rendered partitions fails verification."""
    rows = [qa_row("rendered", index) for index in range(200)] + [qa_row("real", index) for index in range(200)]
    for row in rows:
        row["scene_group_id"] = "shared:scene"
    selection = build_eval_manifest(rows, per_source=50, seed=0)
    with pytest.raises(ValueError, match="scene group"):
        verify_manifest(selection, rows)


def test_build_manifest_rejects_out_of_range_inputs() -> None:
    """Out-of-range per-source sizes and fractions fail loudly instead of building a bad manifest."""
    rows = pool("rendered", 10)
    for bad in (0, 1001, -5, True):
        with pytest.raises(ValueError):
            build_eval_manifest(rows, per_source=bad)
    with pytest.raises(ValueError):
        build_eval_manifest(rows, control_fraction=1.5)
    with pytest.raises(ValueError):
        build_eval_manifest(rows, control_fraction=-0.1)
    with pytest.raises(ValueError):
        build_eval_manifest(rows, min_per_skill=-1)
    with pytest.raises(ValueError):
        build_eval_manifest(rows, split="audit")
