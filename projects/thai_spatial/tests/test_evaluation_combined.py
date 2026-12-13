"""Combined evaluation harness tests: manifest join, fixed-manifest metrics, comparison and CLI.

Every expected number below is hand-computed from the twelve-row synthetic selection built
in these tests, so a mis-grouped slice, a wrong answer comparator, a lost lenient column, a
mis-paired discordant count or a non-deterministic artifact fails here rather than in a
report. The fixture answers every contract answer type across both partitions.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

import pytest

from thai_spatial.data.unified import contract
from thai_spatial.data.unified.evaluation import build_eval_manifest
from thai_spatial.evaluation.combined import (
    COMBINED_METRICS_SCHEMA_VERSION,
    EVAL_MANIFEST_FILE_SCHEMA_VERSION,
    METRIC_KEYS,
    CombinedMetrics,
    PredictionRow,
    compare_predictions,
    control_deltas,
    detect_truncation,
    load_eval_manifest,
    load_predictions,
    missing_question_ids,
    save_eval_manifest,
    score_predictions,
)

#: The twelve selected rows: six real-image and six rendered, one per answer type pair.
WORLD_PER_SOURCE = 6
CAKE = "เค้ก"
DONUT = "โดนัทสีส้ม"
BALL = "ทรงกลมสีฟ้า"

#: The world's overall metric values, hand-computed from the completions below.
WORLD_OVERALL: dict[str, float] = {
    "count": 12,
    "symbolic_accuracy": 7 / 12,
    "lenient_accuracy": 10 / 12,
    "compliance_rate": 9 / 12,
    "reasoning_language_rate": 6 / 12,
    "format_valid_rate": 8 / 12,
    "truncation_rate": 0.0,
}


# ------------------------------------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------------------------------------


def entity(symbolic: str, label_th: str) -> dict[str, str]:
    return {"symbolic": symbolic, "label_th": label_th}


def boolean_gold(value: bool) -> dict[str, Any]:
    return {"kind": "boolean", "value": value}


def count_gold(value: int) -> dict[str, Any]:
    return {"kind": "count", "value": value}


def direction_gold(value: str) -> dict[str, Any]:
    return {"kind": "direction", "value": value, "frame": "image_plane"}


def label_gold(value: str, label_th: str) -> dict[str, Any]:
    return {"kind": "label", "value": value, "label_th": label_th}


def ordered_gold(items: list[dict[str, str]]) -> dict[str, Any]:
    return {"kind": "ordered", "frame": "image_plane", "axis": "x", "items": items}


def set_gold(items: list[dict[str, str]]) -> dict[str, Any]:
    return {"kind": "set", "frame": "mixed", "items": items}


def unified_row(
    source: str,
    index: int,
    *,
    answer_type: str,
    answer_symbolic: dict[str, Any],
    answer_entities: dict[str, Any] | None = None,
    answer_th: str = "ใช่",
    task_type: str = "relative_position",
    band: str = "elementary",
    split: str = "val",
    skills: tuple[str, ...] = ("relative_position",),
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One synthetic unified QA row with every column the evaluator and manifest read."""
    question_id = f"{source}:q{index:06d}"
    return {
        "question_id": question_id,
        "image_id": f"{source}:img{index:06d}",
        "source": source,
        "domain": "thai_real" if source == contract.SOURCE_REAL else "rendered",
        "scene_group_id": f"{source}:scene{index:06d}",
        "split": split,
        "source_split": split,
        "task_type": task_type,
        "answer_type": answer_type,
        "reference_frame": "image_plane",
        "question_th": f"คำถามข้อที่ {index}",
        "answer_th": answer_th,
        "answer_symbolic": json.dumps(answer_symbolic, ensure_ascii=False, sort_keys=True),
        "answer_entities_json": (
            None if answer_entities is None else json.dumps(answer_entities, ensure_ascii=False, sort_keys=True)
        ),
        "spatial_skills_json": json.dumps(list(skills)),
        "structural_difficulty": band,
        "source_metadata_json": json.dumps(metadata or {}, ensure_ascii=False, sort_keys=True),
    }


def _direction_entities() -> dict[str, Any]:
    return {"subject": entity("obj:1", CAKE), "reference": entity("obj:2", DONUT)}


def _ordered_entities() -> dict[str, Any]:
    return {
        "items": [
            entity("obj:1", BALL),
            entity("obj:2", DONUT),
            entity("obj:3", CAKE),
        ]
    }


def world_rows(*, split: str = "val") -> list[dict[str, Any]]:
    """The twelve fixed-manifest rows: real indices 0-5 then rendered indices 0-5."""
    rows = [
        unified_row(
            contract.SOURCE_REAL,
            0,
            answer_type="boolean",
            answer_symbolic=boolean_gold(True),
            task_type="existence",
            skills=("relative_position",),
        ),
        unified_row(
            contract.SOURCE_REAL,
            1,
            answer_type="count",
            answer_symbolic=count_gold(3),
            answer_th="สาม",
            task_type="spatial_counting",
            skills=("conditional_counting",),
        ),
        unified_row(
            contract.SOURCE_REAL,
            2,
            answer_type="direction",
            answer_symbolic=direction_gold("left"),
            answer_th="ทางซ้าย",
            band="intermediate",
            skills=("relative_position", "multi_hop_reference"),
        ),
        unified_row(
            contract.SOURCE_REAL,
            3,
            answer_type="label",
            answer_symbolic=label_gold("o1", "ถ้วย"),
            answer_th="ถ้วย",
            task_type="logical_composition",
            band="intermediate",
            skills=("logical_composition",),
            metadata={"symbolic_surfaces": {"o1": ["ถ้วย", "cup"]}},
        ),
        unified_row(
            contract.SOURCE_REAL,
            4,
            answer_type="ordered",
            answer_symbolic=ordered_gold([entity("o2", "ถ้วย"), entity("o1", "โต๊ะ")]),
            answer_entities={"items": [entity("o2", "ถ้วย"), entity("o1", "โต๊ะ")]},
            answer_th="ถ้วย, โต๊ะ",
            task_type="ordering",
            band="compositional",
            skills=("depth_ordering",),
            metadata={"symbolic_surfaces": {"o2": ["ถ้วย"], "o1": ["โต๊ะ"]}},
        ),
        unified_row(
            contract.SOURCE_REAL,
            5,
            answer_type="boolean",
            answer_symbolic=boolean_gold(True),
            task_type="existence",
            skills=("relative_position",),
        ),
        unified_row(
            contract.SOURCE_RENDERED,
            0,
            answer_type="direction",
            answer_symbolic=direction_gold("left"),
            answer_entities=_direction_entities(),
            answer_th=f"{CAKE} -> {DONUT}",
        ),
        unified_row(
            contract.SOURCE_RENDERED,
            1,
            answer_type="direction",
            answer_symbolic=direction_gold("left"),
            answer_entities=_direction_entities(),
            answer_th="ทางซ้าย",
            skills=("depth_ordering",),
        ),
        unified_row(
            contract.SOURCE_RENDERED,
            2,
            answer_type="ordered",
            answer_symbolic=ordered_gold([entity("obj:1", BALL), entity("obj:2", DONUT), entity("obj:3", CAKE)]),
            answer_entities=_ordered_entities(),
            answer_th=f"{BALL} -> {DONUT} -> {CAKE}",
            task_type="ordering",
            band="intermediate",
            skills=("depth_ordering",),
        ),
        unified_row(
            contract.SOURCE_RENDERED,
            3,
            answer_type="ordered",
            answer_symbolic=ordered_gold([entity("obj:1", BALL), entity("obj:2", DONUT), entity("obj:3", CAKE)]),
            answer_entities=_ordered_entities(),
            answer_th=f"{BALL} -> {DONUT} -> {CAKE}",
            task_type="ordering",
            band="intermediate",
            skills=("logical_composition",),
        ),
        unified_row(
            contract.SOURCE_RENDERED,
            4,
            answer_type="set",
            answer_symbolic=set_gold([entity("image_plane:left", "ซ้าย"), entity("scene_depth:front", "ด้านหน้า")]),
            answer_th="ซ้าย; ด้านหน้า",
            task_type="logical_composition",
            band="compositional",
            skills=("logical_composition",),
        ),
        unified_row(
            contract.SOURCE_RENDERED,
            5,
            answer_type="set",
            answer_symbolic=set_gold([entity("image_plane:left", "ซ้าย"), entity("scene_depth:front", "ด้านหน้า")]),
            answer_th="ซ้าย; ด้านหน้า",
            task_type="logical_composition",
            band="compositional",
            skills=("spatial_comparison",),
        ),
    ]
    return [{**row, "split": split, "source_split": split} for row in rows]


def world_completions(rows: list[dict[str, Any]]) -> dict[str, str]:
    """The candidate's completion per row; the mix of wrapped, bare and malformed output is deliberate."""
    real = [row for row in rows if row["source"] == contract.SOURCE_REAL]
    rendered = [row for row in rows if row["source"] == contract.SOURCE_RENDERED]
    thai_reasoning = "ถ้วยอยู่ทางซ้ายของจานในภาพนี้"
    return {
        # wrapepd, compliant, correct; Thai reasoning.
        real[0]["question_id"]: f"{thai_reasoning} <answer>ใช่</answer>",
        # compliant and correct, but with no reasoning text so the Thai rate must not pay.
        real[1]["question_id"]: "<answer>3</answer>",
        # bare natural Thai answer: strict fails, the lenient column recovers it.
        real[2]["question_id"]: thai_reasoning,
        # compliant but the wrong label.
        real[3]["question_id"]: "<answer>โต๊ะ</answer>",
        # compliant and correct ordered answer translated through symbolic surfaces.
        real[4]["question_id"]: "ถ้วยอยู่ใกล้กว่าโต๊ะ <answer>ถ้วย, โต๊ะ</answer>",
        # raw answer block over the character bound, but its cleaned surface still matches:
        # compliance stays true while the raw-format column must refuse it.
        real[5]["question_id"]: f"{thai_reasoning} <answer>ใช่{'!' * 130}</answer>",
        # wrapped golden rendered form, correct.
        rendered[0]["question_id"]: f"<answer>{CAKE} -> {DONUT} ({CAKE} อยู่ด้านซ้ายของ {DONUT})</answer>",
        # wrapped but wrong direction.
        rendered[1]["question_id"]: "<answer>ทางขวา</answer>",
        # bare golden ordered chain: strict fails, the rendered comparator accepts it for lenient credit.
        rendered[2]["question_id"]: f"{BALL} -> {DONUT} -> {CAKE} (เรียงจากขวาไปซ้าย)",
        # wrapped ordered chain, correct.
        rendered[3]["question_id"]: (f"<answer>{BALL} -> {DONUT} -> {CAKE} (เรียงจากขวาไปซ้าย)</answer>"),
        # bare two-part set: strict fails, lenient accepts it.
        rendered[4]["question_id"]: "ซ้าย; ด้านหน้า",
        # wrapped two-part set, correct.
        rendered[5]["question_id"]: "<answer>ซ้าย; ด้านหน้า</answer>",
    }


def all_wrong_completions(rows: list[dict[str, Any]]) -> dict[str, str]:
    """One deliberately wrong but well-formed answer per row (strict and lenient both fail)."""
    real = [row for row in rows if row["source"] == contract.SOURCE_REAL]
    rendered = [row for row in rows if row["source"] == contract.SOURCE_RENDERED]
    return {
        real[0]["question_id"]: "<answer>ไม่ใช่</answer>",
        real[1]["question_id"]: "<answer>2</answer>",
        real[2]["question_id"]: "<answer>ทางขวา</answer>",
        real[3]["question_id"]: "<answer>จาน</answer>",
        real[4]["question_id"]: "<answer>โต๊ะ, ถ้วย</answer>",
        real[5]["question_id"]: "<answer>ไม่ใช่</answer>",
        rendered[0]["question_id"]: "<answer>ทางขวา</answer>",
        rendered[1]["question_id"]: "<answer>ทางขวา</answer>",
        rendered[2]["question_id"]: f"<answer>{CAKE} -> {DONUT} -> {BALL}</answer>",
        rendered[3]["question_id"]: f"<answer>{CAKE} -> {DONUT} -> {BALL}</answer>",
        rendered[4]["question_id"]: "<answer>ซ้าย</answer>",
        rendered[5]["question_id"]: "<answer>ซ้าย</answer>",
    }


def baseline_completions(rows: list[dict[str, Any]]) -> dict[str, str]:
    """Right on rows 0, 3 and 7 only: both discordant counts are non-zero against the candidate."""
    correct_answers = {
        0: "<answer>ใช่</answer>",
        3: "<answer>ถ้วย</answer>",
        7: "<answer>ทางซ้าย</answer>",
    }
    wrong = all_wrong_completions(rows)
    return {
        row["question_id"]: correct_answers.get(index, wrong[row["question_id"]]) for index, row in enumerate(rows)
    }


def write_qa_corpus(path: Path, rows: list[dict[str, Any]]) -> Path:
    """Write the unified QA corpus JSONL a CLI manifest build reads."""
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    return path


def write_predictions(path: Path, completions: dict[str, str], *, sample_index: int = 0) -> Path:
    """Write the predictions JSONL a run scores."""
    path.write_text(
        "".join(
            json.dumps(
                {"question_id": question_id, "completion": completion, "sample_index": sample_index},
                ensure_ascii=False,
            )
            + "\n"
            for question_id, completion in completions.items()
        ),
        encoding="utf-8",
    )
    return path


def build_selection(
    tmp_path: Path, rows: list[dict[str, Any]], *, split: str = "val", test_seal: bool = False
) -> tuple[Path, dict[str, Any]]:
    """Build, save and reload the fixed selection the tests score against."""
    selection = build_eval_manifest(
        rows,
        per_source=WORLD_PER_SOURCE,
        seed=0,
        split=split,
        min_per_skill=0,
        control_fraction=0.0,
        test_seal=test_seal,
    )
    manifest_path = tmp_path / "eval_manifest.json"
    save_eval_manifest(manifest_path, selection)
    return manifest_path, load_eval_manifest(manifest_path)


def predictions_for(rows: list[dict[str, Any]], completions: dict[str, str]) -> list[PredictionRow]:
    """The in-memory predictions the API functions accept."""
    return [
        PredictionRow(
            question_id=row["question_id"],
            source=row["source"],
            split=row["split"],
            completion=completions[row["question_id"]],
        )
        for row in rows
    ]


def gold_rows_by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["question_id"]: row for row in rows}


def world_metrics(tmp_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any], CombinedMetrics]:
    """The scored, loaded candidate world the metric tests assert against."""
    rows = world_rows()
    _, document = build_selection(tmp_path, rows)
    metrics = score_predictions(predictions_for(rows, world_completions(rows)), document, gold_rows_by_id(rows))
    return rows, document, metrics


def _quantile(values: list[int], q: float) -> float:
    """The same linear-interpolation quantile the evaluation metrics use."""
    position = q * (len(values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(values[lower])
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


# ------------------------------------------------------------------------------------------------------------
# Metric math
# ------------------------------------------------------------------------------------------------------------


def test_fixed_manifest_metrics_are_hand_computed(tmp_path: Path) -> None:
    _, _, metrics = world_metrics(tmp_path)
    assert metrics.overall["count"] == 12
    assert metrics.overall["manifest_count"] == 12
    assert metrics.overall["missing_count"] == 0
    for key in METRIC_KEYS:
        assert key in metrics.overall
        assert metrics.overall[key] == pytest.approx(WORLD_OVERALL[key]), key
    payload = metrics.to_dict()
    json.dumps(payload, ensure_ascii=False)
    assert payload["overall"] == metrics.overall
    assert payload["manifest"]["schema_version"] == "unified-eval/1.0.0"
    assert payload["manifest"]["total"] == 12


def test_metrics_split_by_source(tmp_path: Path) -> None:
    _, _, metrics = world_metrics(tmp_path)
    expected = {
        "real": {
            "count": 6,
            "symbolic_accuracy": 4 / 6,
            "lenient_accuracy": 5 / 6,
            "compliance_rate": 5 / 6,
            "reasoning_language_rate": 4 / 6,
            "format_valid_rate": 4 / 6,
            "truncation_rate": 0.0,
        },
        "rendered": {
            "count": 6,
            "symbolic_accuracy": 3 / 6,
            "lenient_accuracy": 5 / 6,
            "compliance_rate": 4 / 6,
            "reasoning_language_rate": 2 / 6,
            "format_valid_rate": 4 / 6,
            "truncation_rate": 0.0,
        },
    }
    assert set(metrics.by_source) == set(contract.SOURCES)
    for source, summary in expected.items():
        for key in METRIC_KEYS:
            assert metrics.by_source[source][key] == pytest.approx(summary[key]), (source, key)


def test_metrics_cover_every_answer_type(tmp_path: Path) -> None:
    _, _, metrics = world_metrics(tmp_path)
    assert set(metrics.by_answer_type) == set(contract.ANSWER_TYPES)
    expected = {
        "boolean": (2, 2 / 2, 2 / 2, 2 / 2, 2 / 2, 1 / 2),
        "count": (1, 1.0, 1.0, 1.0, 0.0, 1.0),
        "direction": (3, 1 / 3, 2 / 3, 2 / 3, 1 / 3, 2 / 3),
        "label": (1, 0.0, 0.0, 1.0, 0.0, 1.0),
        "ordered": (3, 2 / 3, 1.0, 2 / 3, 2 / 3, 2 / 3),
        "set": (2, 1 / 2, 1.0, 1 / 2, 1 / 2, 1 / 2),
    }
    for answer_type, (count, strict, lenient, compliance, thai, valid) in expected.items():
        summary = metrics.by_answer_type[answer_type]
        assert summary["count"] == count
        assert summary["symbolic_accuracy"] == pytest.approx(strict)
        assert summary["lenient_accuracy"] == pytest.approx(lenient)
        assert summary["compliance_rate"] == pytest.approx(compliance)
        assert summary["reasoning_language_rate"] == pytest.approx(thai)
        assert summary["format_valid_rate"] == pytest.approx(valid)


def test_metrics_split_by_task_type_and_structural_band(tmp_path: Path) -> None:
    _, _, metrics = world_metrics(tmp_path)
    tasks = {key: (value["count"], value["symbolic_accuracy"]) for key, value in metrics.by_task_type.items()}
    assert tasks == {
        "existence": (2, 1.0),
        "logical_composition": (3, 1 / 3),
        "ordering": (3, 2 / 3),
        "relative_position": (3, 1 / 3),
        "spatial_counting": (1, 1.0),
    }
    bands = {
        key: (value["count"], value["symbolic_accuracy"]) for key, value in metrics.by_structural_difficulty.items()
    }
    assert bands == {
        "compositional": (3, 2 / 3),
        "elementary": (5, 4 / 5),
        "intermediate": (4, 1 / 4),
    }


def test_macro_skill_accuracy_averages_per_skill(tmp_path: Path) -> None:
    _, _, metrics = world_metrics(tmp_path)
    by_skill = {key: (value["count"], value["symbolic_accuracy"]) for key, value in metrics.by_skill.items()}
    assert by_skill == {
        "conditional_counting": (1, 1.0),
        "depth_ordering": (3, 1 / 3),
        "logical_composition": (3, 1 / 3),
        "multi_hop_reference": (1, 0.0),
        "relative_position": (4, 3 / 4),
        "spatial_comparison": (1, 1.0),
    }
    accuracies = [value["symbolic_accuracy"] for value in metrics.by_skill.values()]
    assert metrics.macro_skill_accuracy["overall"] == pytest.approx(math.fsum(accuracies) / len(accuracies))
    assert metrics.macro_skill_accuracy["overall"] == pytest.approx(41 / 72)
    # Per source: only the skills that source's rows exercise.
    assert metrics.macro_skill_accuracy["real"] == pytest.approx(8 / 15)
    assert metrics.macro_skill_accuracy["rendered"] == pytest.approx(5 / 8)


def test_completion_lengths_and_truncation_detection(tmp_path: Path) -> None:
    rows, document, metrics = world_metrics(tmp_path)
    completions = world_completions(rows)
    lengths = sorted(len(completion) for completion in completions.values())
    assert metrics.lengths["mean_chars"] == statistics.fmean(lengths)
    assert metrics.lengths["median_chars"] == float(statistics.median(lengths))
    assert metrics.lengths["p95_chars"] == pytest.approx(_quantile(lengths, 0.95))
    assert metrics.lengths["max_chars"] == max(lengths)
    assert metrics.lengths["truncation_rate"] == 0.0
    assert metrics.overall["truncation_rate"] == 0.0

    budget = 60
    truncated = score_predictions(
        predictions_for(rows, completions),
        document,
        gold_rows_by_id(rows),
        max_completion_chars=budget,
    )
    expected = sum(1 for length in lengths if length >= budget) / len(lengths)
    assert truncated.overall["truncation_rate"] == pytest.approx(expected)
    assert truncated.overall["truncation_rate"] > 0.0

    assert detect_truncation("abc", 4) is False
    assert detect_truncation("abcd", 4) is True
    assert detect_truncation("abcde", 4) is True
    with pytest.raises(ValueError, match="positive integer"):
        detect_truncation("abc", 0)
    with pytest.raises(TypeError, match="completion must be a string"):
        detect_truncation(None)  # type: ignore[arg-type]


def test_strict_lenient_compliance_language_and_format_are_separate_columns(tmp_path: Path) -> None:
    _, _, metrics = world_metrics(tmp_path)
    boolean = metrics.by_answer_type["boolean"]
    # The long raw answer block is compliant after cleaning but fails the raw format bound.
    assert boolean["compliance_rate"] == pytest.approx(1.0)
    assert boolean["format_valid_rate"] == pytest.approx(0.5)
    # A wrapped Thai reasoning row earns the language column; a bare numeric answer earns none.
    assert boolean["reasoning_language_rate"] == pytest.approx(1.0)
    assert metrics.by_answer_type["count"]["reasoning_language_rate"] == 0.0
    # A bare natural answer is never strict, but the lenient recovery pays it.
    assert metrics.by_answer_type["ordered"]["symbolic_accuracy"] == pytest.approx(2 / 3)
    assert metrics.by_answer_type["ordered"]["lenient_accuracy"] == 1.0
    assert metrics.by_answer_type["set"]["symbolic_accuracy"] == pytest.approx(0.5)
    assert metrics.by_answer_type["set"]["lenient_accuracy"] == 1.0


def test_malformed_completions_score_wrong_and_never_raise(tmp_path: Path) -> None:
    rows = world_rows()
    _, document = build_selection(tmp_path, rows)
    malformed = [
        "",
        "<answer></answer>",
        "<answer>",
        "<answer>???</answer><answer>???</answer>",
        "\x00\x01 เรียง",
        "ไม่รู้",
        "<answer>" + "ก" * 500 + "</answer>",
        "<answer>maybe</answer>",
    ]
    completions = {row["question_id"]: malformed[index % len(malformed)] for index, row in enumerate(rows[:8])}
    metrics = score_predictions(predictions_for(rows[:8], completions), document, gold_rows_by_id(rows))
    assert metrics.overall["count"] == 8
    assert metrics.overall["symbolic_accuracy"] == 0.0
    assert metrics.overall["lenient_accuracy"] == 0.0
    assert metrics.overall["missing_count"] == 4


def test_missing_predictions_are_counted_not_fatal(tmp_path: Path) -> None:
    rows = world_rows()
    manifest_path, document = build_selection(tmp_path, rows)
    completions = world_completions(rows)
    partial = dict(list(completions.items())[:10])
    predictions = load_predictions(write_predictions(tmp_path / "partial.jsonl", partial), document)
    assert len(predictions) == 10
    missing = missing_question_ids(predictions, document)
    assert missing == [row["question_id"] for row in rows if row["question_id"] not in partial]
    metrics = score_predictions(predictions, document, gold_rows_by_id(rows))
    assert metrics.overall["count"] == 10
    assert metrics.overall["manifest_count"] == 12
    assert metrics.overall["missing_count"] == 2
    assert manifest_path.is_file()


# ------------------------------------------------------------------------------------------------------------
# Manifest and prediction loading
# ------------------------------------------------------------------------------------------------------------


def test_manifest_round_trip_is_deterministic_and_tamper_evident(tmp_path: Path) -> None:
    rows = world_rows()
    selection = build_eval_manifest(rows, per_source=WORLD_PER_SOURCE, seed=0, split="val", min_per_skill=0)
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    document = save_eval_manifest(first, selection)
    save_eval_manifest(second, selection)
    assert first.read_bytes() == second.read_bytes()
    assert document["file_schema_version"] == EVAL_MANIFEST_FILE_SCHEMA_VERSION
    assert load_eval_manifest(first) == document
    assert len(document["rows"]) == 12

    tampered = json.loads(first.read_text(encoding="utf-8"))
    tampered["manifest"]["selection_sha256"] = "0" * 64
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        load_eval_manifest(broken)

    truncated = json.loads(first.read_text(encoding="utf-8"))
    truncated["rows"] = truncated["rows"][:-1]
    short = tmp_path / "short.json"
    short.write_text(json.dumps(truncated), encoding="utf-8")
    with pytest.raises(ValueError):
        load_eval_manifest(short)

    invalid = tmp_path / "invalid.json"
    invalid.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_eval_manifest(invalid)


def test_save_manifest_refuses_an_empty_selection(tmp_path: Path) -> None:
    empty = build_eval_manifest([], per_source=1, seed=0)
    with pytest.raises(ValueError, match="evaluation selection is empty"):
        save_eval_manifest(tmp_path / "empty.json", empty)
    assert not (tmp_path / "empty.json").exists()


def test_bare_builder_manifest_is_refused_without_rows(tmp_path: Path) -> None:
    rows = world_rows()
    selection = build_eval_manifest(rows, per_source=WORLD_PER_SOURCE, seed=0, min_per_skill=0)
    completions = world_completions(rows)
    path = write_predictions(tmp_path / "predictions.jsonl", completions)
    with pytest.raises(ValueError, match="records no selected QA rows"):
        load_predictions(path, selection.manifest)


def test_load_predictions_joins_the_fixed_manifest(tmp_path: Path) -> None:
    rows = world_rows()
    manifest_path, document = build_selection(tmp_path, rows)
    completions = world_completions(rows)
    path = write_predictions(tmp_path / "predictions.jsonl", completions, sample_index=3)
    predictions = load_predictions(path, document)
    assert [prediction.question_id for prediction in predictions] == [row["question_id"] for row in document["rows"]]
    assert {prediction.source for prediction in predictions} == set(contract.SOURCES)
    assert all(prediction.sampled_seed == 3 for prediction in predictions)
    assert manifest_path.is_file()


def test_load_predictions_refuses_unknown_duplicate_and_malformed_rows(tmp_path: Path) -> None:
    rows = world_rows()
    _, document = build_selection(tmp_path, rows)
    completions = world_completions(rows)

    unknown = dict(completions)
    unknown["real:q999999"] = "<answer>ใช่</answer>"
    with pytest.raises(ValueError, match="not in the fixed manifest"):
        load_predictions(write_predictions(tmp_path / "unknown.jsonl", unknown), document)

    duplicated = tmp_path / "duplicate.jsonl"
    first_id = rows[0]["question_id"]
    duplicated.write_text(
        json.dumps({"question_id": first_id, "completion": "<answer>ใช่</answer>"})
        + "\n"
        + json.dumps({"question_id": first_id, "completion": "<answer>ไม่ใช่</answer>"})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="repeats question_id"):
        load_predictions(duplicated, document)

    malformed = tmp_path / "malformed.jsonl"
    malformed.write_text("{nope\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_predictions(malformed, document)

    wrong_completion = tmp_path / "wrong_completion.jsonl"
    wrong_completion.write_text(json.dumps({"question_id": first_id, "completion": 7}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="string completion"):
        load_predictions(wrong_completion, document)

    negative_seed = tmp_path / "negative_seed.jsonl"
    negative_seed.write_text(
        json.dumps({"question_id": first_id, "completion": "<answer>ใช่</answer>", "sample_index": -1}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-negative-integer"):
        load_predictions(negative_seed, document)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="holds no predictions"):
        load_predictions(empty, document)


def test_test_split_needs_allow_test(tmp_path: Path) -> None:
    rows = world_rows(split="test")
    _, document = build_selection(tmp_path, rows, split="test", test_seal=True)
    assert document["manifest"]["sealed"] is True
    assert document["manifest"]["split"] == "test"
    completions = world_completions(rows)
    path = write_predictions(tmp_path / "predictions.jsonl", completions)
    with pytest.raises(ValueError, match="scored only by the sealed final evaluation"):
        load_predictions(path, document)
    predictions = load_predictions(path, document, allow_test=True)
    assert len(predictions) == 12
    with pytest.raises(ValueError, match="scored only by the sealed final evaluation"):
        score_predictions(predictions, document, gold_rows_by_id(rows))
    metrics = score_predictions(predictions, document, gold_rows_by_id(rows), allow_test=True)
    assert metrics.overall["symbolic_accuracy"] == pytest.approx(7 / 12)


def test_predictions_must_match_the_manifest_source_and_split(tmp_path: Path) -> None:
    rows = world_rows()
    _, document = build_selection(tmp_path, rows)
    completions = world_completions(rows)
    valid = predictions_for(rows, completions)
    wrong_source = [
        PredictionRow(
            question_id=prediction.question_id,
            source=contract.SOURCE_RENDERED,
            split=prediction.split,
            completion=prediction.completion,
        )
        for prediction in valid
    ]
    with pytest.raises(ValueError, match="records source"):
        score_predictions(wrong_source, document, gold_rows_by_id(rows))
    wrong_split = [
        PredictionRow(
            question_id=prediction.question_id,
            source=prediction.source,
            split="train",
            completion=prediction.completion,
        )
        for prediction in valid
    ]
    with pytest.raises(ValueError, match="records split"):
        score_predictions(wrong_split, document, gold_rows_by_id(rows))


def test_score_requires_every_gold_row_of_the_selection(tmp_path: Path) -> None:
    rows = world_rows()
    _, document = build_selection(tmp_path, rows)
    completions = world_completions(rows)
    predictions = predictions_for(rows, completions)
    with pytest.raises(ValueError, match="missing 1 selected question"):
        score_predictions(predictions, document, gold_rows_by_id(rows[:-1]))


# ------------------------------------------------------------------------------------------------------------
# Paired comparison and controls
# ------------------------------------------------------------------------------------------------------------


def test_compare_predictions_reports_paired_deltas_and_mcnemar_counts(tmp_path: Path) -> None:
    rows = world_rows()
    _, document = build_selection(tmp_path, rows)
    candidate = predictions_for(rows, world_completions(rows))
    baseline = predictions_for(rows, baseline_completions(rows))
    comparison = compare_predictions(candidate, baseline, document, gold_rows_by_id(rows))
    overall = comparison["overall"]
    assert comparison["paired_count"] == 12
    assert comparison["unpaired_count"] == 0
    assert overall["candidate_accuracy"] == pytest.approx(7 / 12)
    assert overall["baseline_accuracy"] == pytest.approx(3 / 12)
    assert overall["delta"] == pytest.approx(4 / 12)
    assert overall["candidate_only_correct"] == 6
    assert overall["baseline_only_correct"] == 2
    assert overall["both_correct"] == 1
    assert overall["neither_correct"] == 3
    assert overall["mcnemar_chi2"] == pytest.approx(9 / 8)
    assert overall["candidate_accuracy_lenient"] == pytest.approx(10 / 12)
    assert overall["baseline_accuracy_lenient"] == pytest.approx(3 / 12)
    assert overall["delta_lenient"] == pytest.approx(7 / 12)

    real = comparison["by_source"]["real"]
    assert real["count"] == 6
    assert real["candidate_accuracy"] == pytest.approx(4 / 6)
    assert real["baseline_accuracy"] == pytest.approx(2 / 6)
    assert real["delta"] == pytest.approx(2 / 6)
    assert (real["candidate_only_correct"], real["baseline_only_correct"]) == (3, 1)
    assert comparison["by_source"]["rendered"]["candidate_only_correct"] == 3
    assert comparison["by_source"]["rendered"]["baseline_only_correct"] == 1
    skill = comparison["by_skill"]["relative_position"]
    assert skill["count"] == 4
    assert skill["candidate_accuracy"] == pytest.approx(3 / 4)
    assert skill["baseline_accuracy"] == pytest.approx(1 / 4)
    assert skill["delta"] == pytest.approx(0.5)


def test_compare_predictions_is_deterministic_and_requires_shared_ids(tmp_path: Path) -> None:
    rows = world_rows()
    _, document = build_selection(tmp_path, rows)
    candidate = predictions_for(rows, world_completions(rows))
    baseline = predictions_for(rows, baseline_completions(rows))
    first = compare_predictions(candidate, baseline, document, gold_rows_by_id(rows))
    second = compare_predictions(list(reversed(candidate)), list(reversed(baseline)), document, gold_rows_by_id(rows))
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    with pytest.raises(ValueError, match="share no question id"):
        compare_predictions(candidate[:1], baseline[-1:], document, gold_rows_by_id(rows))


def test_control_deltas_measure_how_much_the_image_adds(tmp_path: Path) -> None:
    rows = world_rows()
    _, document = build_selection(tmp_path, rows)
    image = predictions_for(rows, world_completions(rows))
    control = predictions_for(rows, all_wrong_completions(rows))
    deltas = control_deltas(image, control, document, gold_rows_by_id(rows))
    assert deltas["image_accuracy_overall"] == pytest.approx(7 / 12)
    assert deltas["control_accuracy_overall"] == 0.0
    assert deltas["delta_overall"] == pytest.approx(7 / 12)
    assert deltas["delta_real"] == pytest.approx(4 / 6)
    assert deltas["delta_rendered"] == pytest.approx(3 / 6)
    with pytest.raises(ValueError, match="needs the fixed manifest and its gold rows"):
        control_deltas(image, control)  # type: ignore[call-arg]
    assert set(deltas) == {
        "image_accuracy_overall",
        "control_accuracy_overall",
        "delta_overall",
        "image_accuracy_real",
        "control_accuracy_real",
        "delta_real",
        "image_accuracy_rendered",
        "control_accuracy_rendered",
        "delta_rendered",
    }


# ------------------------------------------------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------------------------------------------------


def _cli_inputs(tmp_path: Path, rows: list[dict[str, Any]]) -> dict[str, Path]:
    """Write the corpus and predictions files a CLI test scores."""
    qa = write_qa_corpus(tmp_path / "qa.jsonl", rows)
    completions = world_completions(rows)
    return {
        "qa": qa,
        "manifest": tmp_path / "cli_manifest.json",
        "predictions": write_predictions(tmp_path / "candidate.jsonl", completions),
        "baseline": write_predictions(tmp_path / "baseline.jsonl", baseline_completions(rows)),
        "control": write_predictions(tmp_path / "control.jsonl", all_wrong_completions(rows)),
    }


def _save_manifest_args(inputs: dict[str, Path]) -> list[str]:
    return [
        "--save-manifest",
        str(inputs["manifest"]),
        "--qa",
        str(inputs["qa"]),
        "--split",
        "val",
        "--seed",
        "0",
        "--per-source",
        str(WORLD_PER_SOURCE),
        "--min-per-skill",
        "0",
        "--control-fraction",
        "0.0",
    ]


def _score_args(inputs: dict[str, Path], output: Path, *extra: str) -> list[str]:
    return [
        "--manifest",
        str(inputs["manifest"]),
        "--qa",
        str(inputs["qa"]),
        "--predictions",
        str(inputs["predictions"]),
        "--output-dir",
        str(output),
        "--model",
        "whitecircle/unit-test-candidate",
        "--model-revision",
        "main",
        "--prompt-version",
        "eval_system_th/1",
        "--temperature",
        "0.0",
        "--top-p",
        "1.0",
        "--max-tokens",
        "1024",
        *extra,
    ]


def test_cli_save_manifest_then_evaluate_writes_artifacts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.evaluate_combined import main

    rows = world_rows()
    inputs = _cli_inputs(tmp_path, rows)
    assert main(_save_manifest_args(inputs)) == 0
    assert inputs["manifest"].is_file()
    saved = load_eval_manifest(inputs["manifest"])
    assert saved["manifest"]["split"] == "val"
    assert len(saved["rows"]) == 12
    assert "wrote" in capsys.readouterr().out

    output = tmp_path / "run"
    assert main(_score_args(inputs, output)) == 0
    stdout = capsys.readouterr().out
    assert "symbolic_accuracy=0.5833" in stdout
    assert "lenient_accuracy=0.8333" in stdout

    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["schema_version"] == COMBINED_METRICS_SCHEMA_VERSION
    assert metrics["mode"] == "evaluate"
    assert metrics["final_evaluation"] is False
    assert metrics["comparison"] is None
    assert metrics["control"] is None
    assert len(metrics["models"]) == 1
    model = metrics["models"][0]
    assert model["role"] == "candidate"
    assert model["rows"] == 12
    assert model["metrics"]["overall"]["symbolic_accuracy"] == pytest.approx(7 / 12)
    assert model["metrics"]["manifest"]["selection_sha256"] == saved["manifest"]["selection_sha256"]
    assert metrics["manifest"]["sha256"] == hashlib.sha256(inputs["manifest"].read_bytes()).hexdigest()

    report = (output / "report.md").read_text(encoding="utf-8")
    assert "# Combined real + rendered evaluation" in report
    assert "## Model candidate" in report
    assert "0.5833" in report
    assert "0.7500" in report
    assert "By source" in report
    assert "macro skill accuracy" in report

    record = json.loads((output / "run_record.json").read_text(encoding="utf-8"))
    assert record["schema_version"] == "combined_eval_run/1.0"
    assert record["mode"] == "evaluate"
    assert record["model"] == {"id": "whitecircle/unit-test-candidate", "revision": "main"}
    assert record["prompt_version"] == "eval_system_th/1"
    assert record["decoding"] == {
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": 1024,
        "max_completion_chars": 4096,
    }
    assert len(record["manifest"]["sha256"]) == 64
    assert record["code_version"].startswith("combined-eval-code/")
    roles = [entry["role"] for entry in record["inputs"]]
    assert roles == ["manifest", "qa", "candidate"]
    assert all(len(entry["sha256"]) == 64 for entry in record["inputs"])


def test_cli_compare_and_control_modes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.evaluate_combined import main

    rows = world_rows()
    inputs = _cli_inputs(tmp_path, rows)
    assert main(_save_manifest_args(inputs)) == 0
    capsys.readouterr()

    compare_output = tmp_path / "compare"
    assert main(_score_args(inputs, compare_output, "--baseline", str(inputs["baseline"]))) == 0
    comparison = json.loads((compare_output / "metrics.json").read_text(encoding="utf-8"))
    assert comparison["mode"] == "compare"
    assert [model["role"] for model in comparison["models"]] == ["candidate", "baseline"]
    overall = comparison["comparison"]["overall"]
    assert overall["delta"] == pytest.approx(4 / 12)
    assert overall["candidate_only_correct"] == 6
    assert overall["baseline_only_correct"] == 2
    assert "Paired comparison vs baseline" in (compare_output / "report.md").read_text(encoding="utf-8")
    assert "comparison: paired=12" in capsys.readouterr().out

    control_output = tmp_path / "control"
    assert main(_score_args(inputs, control_output, "--control", str(inputs["control"]))) == 0
    control = json.loads((control_output / "metrics.json").read_text(encoding="utf-8"))
    assert control["mode"] == "control"
    assert [model["role"] for model in control["models"]] == ["candidate", "control"]
    assert control["control"]["delta_overall"] == pytest.approx(7 / 12)
    assert "Image control" in (control_output / "report.md").read_text(encoding="utf-8")
    assert "control: delta_overall=0.5833" in capsys.readouterr().out


def test_cli_refuses_the_test_split_without_the_final_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts.evaluate_combined import main

    rows = world_rows(split="test")
    inputs = _cli_inputs(tmp_path, rows)
    sealed_args = [*_save_manifest_args(inputs), "--test-seal"]
    assert main(sealed_args) == 2
    assert "--final" in capsys.readouterr().err
    assert main([*sealed_args, "--final"]) == 0
    assert load_eval_manifest(inputs["manifest"])["manifest"]["sealed"] is True
    capsys.readouterr()

    output = tmp_path / "sealed-run"
    assert main(_score_args(inputs, output)) == 2
    assert "scored only by the sealed final evaluation" in capsys.readouterr().err
    assert main(_score_args(inputs, output, "--allow-test")) == 2
    assert "--final" in capsys.readouterr().err
    assert main(_score_args(inputs, output, "--allow-test", "--final")) == 0
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["final_evaluation"] is True
    assert metrics["models"][0]["metrics"]["overall"]["symbolic_accuracy"] == pytest.approx(7 / 12)


def test_cli_derives_truncation_budget_from_decoding_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.evaluate_combined import main

    rows = world_rows()
    inputs = _cli_inputs(tmp_path, rows)
    assert main(_save_manifest_args(inputs)) == 0
    capsys.readouterr()

    token_run = tmp_path / "token-budget"
    token_args = _score_args(inputs, token_run)
    token_args[token_args.index("--max-tokens") + 1] = "3"
    assert main(token_args) == 0
    record = json.loads((token_run / "run_record.json").read_text(encoding="utf-8"))
    assert record["decoding"]["max_tokens"] == 3
    assert record["decoding"]["max_completion_chars"] == 12
    metrics = json.loads((token_run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["models"][0]["metrics"]["overall"]["truncation_rate"] == 1.0

    explicit_run = tmp_path / "explicit-budget"
    assert main(_score_args(inputs, explicit_run, "--max-completion-chars", "5000")) == 0
    record = json.loads((explicit_run / "run_record.json").read_text(encoding="utf-8"))
    assert record["decoding"]["max_completion_chars"] == 5000
    metrics = json.loads((explicit_run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["models"][0]["metrics"]["overall"]["truncation_rate"] == 0.0


def test_cli_accepts_directory_inputs_and_records_the_images_hash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts.evaluate_combined import main

    rows = world_rows()
    inputs = _cli_inputs(tmp_path, rows)
    assert main(_save_manifest_args(inputs)) == 0
    capsys.readouterr()
    package_dir = tmp_path / "package"
    package_dir.mkdir()
    (package_dir / "eval_manifest.json").write_bytes(inputs["manifest"].read_bytes())
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "qa.jsonl").write_bytes(inputs["qa"].read_bytes())
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (images_dir / "images.jsonl").write_text(json.dumps({"image_id": rows[0]["image_id"]}) + "\n", encoding="utf-8")
    output = tmp_path / "directory-run"
    assert (
        main(
            [
                "--manifest",
                str(package_dir),
                "--qa",
                str(corpus_dir),
                "--images",
                str(images_dir),
                "--predictions",
                str(inputs["predictions"]),
                "--output-dir",
                str(output),
                "--model",
                "whitecircle/unit-test-candidate",
            ]
        )
        == 0
    )
    record = json.loads((output / "run_record.json").read_text(encoding="utf-8"))
    assert [entry["role"] for entry in record["inputs"]] == ["manifest", "qa", "images", "candidate"]
    assert len(record["inputs"][2]["sha256"]) == 64


def test_cli_outputs_are_deterministic(tmp_path: Path) -> None:
    from scripts.evaluate_combined import main

    rows = world_rows()
    inputs = _cli_inputs(tmp_path, rows)
    assert main(_save_manifest_args(inputs)) == 0
    first = tmp_path / "first"
    second = tmp_path / "second"
    assert main(_score_args(inputs, first)) == 0
    assert main(_score_args(inputs, second)) == 0
    for name in ("metrics.json", "report.md", "run_record.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


def test_cli_errors_exit_two(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.evaluate_combined import main

    rows = world_rows()
    inputs = _cli_inputs(tmp_path, rows)
    assert main(_score_args(inputs, tmp_path / "no-manifest")) == 2
    assert "error:" in capsys.readouterr().err

    assert main(["--allow-test", "--manifest", str(inputs["manifest"])]) == 2
    assert "sealed final evaluation" in capsys.readouterr().err

    assert main(_save_manifest_args(inputs)) == 0
    capsys.readouterr()
    unknown = tmp_path / "unknown.jsonl"
    unknown.write_text(
        json.dumps({"question_id": "real:q999999", "completion": "<answer>ใช่</answer>"}) + "\n",
        encoding="utf-8",
    )
    args = _score_args(inputs, tmp_path / "unknown-run")
    args[args.index(str(inputs["predictions"]))] = str(unknown)
    assert main(args) == 2
    assert "not in the fixed manifest" in capsys.readouterr().err
    assert not (tmp_path / "unknown-run" / "metrics.json").exists()
