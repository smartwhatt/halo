"""Validator precision/recall metrics: input parsing, join, rates, categories, cost and CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from scripts.validator_metrics import (
    CATEGORY_AMBIGUITY,
    CATEGORY_DIFFICULTY,
    CATEGORY_GROUNDING,
    CATEGORY_THAI,
    CORRECT,
    INCORRECT,
    UNSURE,
    Decision,
    HumanLabel,
    Joined,
    build_report,
    category_for_code,
    join_decisions_with_labels,
    load_combined_decisions,
    load_decisions,
    load_labels,
    main,
    render_markdown,
    summarize,
    write_report,
)


def _decision(candidate_id: str, accepted: bool, validator: str = "v1", **overrides: object) -> Decision:
    """A minimal decision; accepted/rejected is derived from the flag."""
    defaults: dict[str, object] = {
        "status": "selected" if accepted else "rejected",
        "cost_usd": 0.0,
    }
    defaults.update(overrides)
    return Decision(candidate_id=candidate_id, validator=validator, accepted=accepted, **defaults)  # type: ignore[arg-type]


def _label(candidate_id: str | None, verdict: str | None, **overrides: object) -> HumanLabel:
    return HumanLabel(candidate_id=candidate_id, verdict=verdict, **overrides)  # type: ignore[arg-type]


def _joined(accepted: bool, verdict: str | None, **overrides: object) -> Joined:
    """One joined record; `candidate_id` and label fields can be overridden."""
    decision_overrides = dict(overrides)
    label_overrides: dict[str, object] = {}
    for field_name in ("ambiguous", "thai_quality", "actual_difficulty", "grounding_ok", "reference_ok"):
        if field_name in decision_overrides:
            label_overrides[field_name] = decision_overrides.pop(field_name)
    candidate_id = str(decision_overrides.pop("candidate_id", "c1"))
    label = _label(candidate_id, verdict, **label_overrides)
    return Joined(decision=_decision(candidate_id, accepted, **decision_overrides), label=label)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _dataset(tmp_path: Path, *, labels_only_rows: list[dict[str, Any]] | None = None) -> tuple[Path, Path]:
    """A small 4-decision dataset with two false results, plus its label CSV."""
    decisions = _write_jsonl(
        tmp_path / "decisions.jsonl",
        [
            {
                "candidate_id": "c1",
                "config": "v1",
                "status": "selected",
                "rejection_codes": [],
                "difficulty_band": "easy",
                "cost_usd": 1.0,
                "question_th": "คำถามหนึ่ง",
            },
            {
                "candidate_id": "c2",
                "config": "v1",
                "status": "rejected",
                "rejection_codes": [{"code": "critic_ambiguity"}],
                "difficulty_band": "medium",
                "cost_usd": 2.0,
                "question_th": "คำถามสอง",
            },
            {
                "candidate_id": "c3",
                "config": "v2",
                "status": "selected",
                "rejection_codes": [],
                "difficulty_band": "hard",
                "cost_usd": 3.0,
                "question_th": "คำถามสาม",
            },
            {
                "candidate_id": "c4",
                "config": "v2",
                "status": "rejected",
                "rejection_codes": ["critic_thai_quality"],
                "difficulty_band": "easy",
                "cost_usd": 4.0,
                "question_th": "คำถามสี่",
            },
        ],
    )
    label_rows = labels_only_rows or [
        {
            "candidate_id": "c1",
            "verdict": "correct",
            "ambiguous": "0",
            "thai_quality": "5",
            "actual_difficulty": "easy",
        },
        {
            "candidate_id": "c2",
            "verdict": "correct",
            "ambiguous": "1",
            "thai_quality": "2",
            "actual_difficulty": "medium",
        },
        {
            "candidate_id": "c3",
            "verdict": "incorrect",
            "ambiguous": "0",
            "thai_quality": "4",
            "actual_difficulty": "medium",
        },
        {
            "candidate_id": "c4",
            "verdict": "incorrect",
            "ambiguous": "0",
            "thai_quality": "1",
            "actual_difficulty": "easy",
        },
    ]
    labels = _write_csv(
        tmp_path / "labels.csv",
        ["candidate_id", "verdict", "ambiguous", "thai_quality", "actual_difficulty", "notes"],
        label_rows,
    )
    return decisions, labels


# --- input parsing -------------------------------------------------------------------


def test_candidate_artifact_jsonl_loads_decisions(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "vlm_candidates.jsonl",
        [
            {
                "image_id": "img_a",
                "candidate_index": 0,
                "status": "selected",
                "rejection_codes": [],
                "difficulty_band": "easy",
                "task_type": "relative_position",
                "question_th": "คำถาม",
            },
            {
                "image_id": "img_a",
                "candidate_index": 2,
                "status": "rejected",
                "rejection_codes": ["solver_disagreement", {"code": "critic_ambiguity"}],
                "difficulty_band": "hard",
            },
        ],
    )
    loaded = load_decisions([path])
    assert [decision.candidate_id for decision in loaded.decisions] == ["img_a::0", "img_a::2"]
    assert [decision.accepted for decision in loaded.decisions] == [True, False]
    assert loaded.decisions[1].codes == ("solver_disagreement", "critic_ambiguity")
    assert loaded.decisions[1].difficulty == "hard"
    assert {decision.validator for decision in loaded.decisions} == {"default"}
    assert loaded.decisions[0].cost_usd is None
    assert loaded.warnings == []


def test_comparison_bundle_jsonl_loads_one_decision_per_candidate(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "comparison.jsonl",
        [
            {
                "pair_id": "affordance_6::img_a::0",
                "image_id": "img_a",
                "variant_a": {"label": "old", "qa": {"qa_id": "qa_old", "question_th": "เก่า"}},
                "variant_b": {
                    "label": "new",
                    "status": "rejected",
                    "qa": {"qa_id": "qa_new", "question_th": "ใหม่", "difficulty": {"band": "medium"}},
                    "metadata": {
                        "config": "affordance_6",
                        "cost_usd": 0.25,
                        "rejection_reasons": [
                            {"code": "critic_ambiguity", "axis": "critic", "detail": "two readings"},
                            {"code": "solver_disagreement", "axis": "solver", "detail": "count off"},
                        ],
                    },
                },
            }
        ],
    )
    loaded = load_decisions([path])
    assert len(loaded.decisions) == 1
    decision = loaded.decisions[0]
    assert decision.candidate_id == "affordance_6::img_a::0"
    assert decision.pair_id == "affordance_6::img_a::0"
    assert decision.validator == "affordance_6"
    assert decision.accepted is False
    assert decision.codes == ("critic_ambiguity", "solver_disagreement")
    assert decision.cost_usd == pytest.approx(0.25)
    assert decision.difficulty == "medium"
    assert decision.question == "ใหม่"


def test_generic_csv_decisions_read_the_accepted_column(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "decisions.csv",
        ["candidate_id", "accepted", "cost_usd", "validator", "difficulty_band"],
        [
            {
                "candidate_id": "c1",
                "accepted": "true",
                "cost_usd": "0.5",
                "validator": "vx",
                "difficulty_band": "easy",
            },
            {"candidate_id": "c2", "accepted": "0", "cost_usd": "1.5", "validator": "vx", "difficulty_band": "hard"},
        ],
    )
    loaded = load_decisions([path])
    assert [decision.accepted for decision in loaded.decisions] == [True, False]
    assert loaded.decisions[0].cost_usd == pytest.approx(0.5)
    assert loaded.decisions[1].difficulty == "hard"


def test_whitespace_padded_cells_are_tolerated(tmp_path: Path) -> None:
    decisions = _write_csv(
        tmp_path / "decisions.csv",
        ["candidate_id", "status", "cost_usd"],
        [{"candidate_id": "c1", "status": " selected ", "cost_usd": " 1.5 "}],
    )
    labels = _write_csv(
        tmp_path / "labels.csv",
        ["candidate_id", "verdict", "ambiguous"],
        [{"candidate_id": "c1", "verdict": " correct ", "ambiguous": " 1 "}],
    )
    loaded_decisions = load_decisions([decisions])
    loaded_labels = load_labels([labels])
    assert loaded_decisions.decisions[0].accepted is True
    assert loaded_decisions.decisions[0].cost_usd == pytest.approx(1.5)
    assert loaded_labels.labels[0].verdict == CORRECT
    assert loaded_labels.labels[0].ambiguous is True


def test_unknown_validator_status_raises(tmp_path: Path) -> None:
    path = _write_jsonl(tmp_path / "decisions.jsonl", [{"candidate_id": "c1", "status": "maybe-ok"}])
    with pytest.raises(ValueError, match="unknown validator status"):
        load_decisions([path])


def test_missing_config_is_inferred_from_the_pair_id_prefix(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "decisions.jsonl",
        [
            {"candidate_id": "x", "pair_id": "config_a::img_1::0", "config": "config_a", "status": "selected"},
            {"candidate_id": "y", "pair_id": "config_a::img_2::0", "config": "config_a", "status": "rejected"},
            {"candidate_id": "z", "pair_id": "config_a::img_3::0", "status": "rejected"},
        ],
    )
    loaded = load_decisions([path])
    assert {decision.validator for decision in loaded.decisions} == {"config_a"}
    assert [warning["code"] for warning in loaded.warnings] == ["inferred_validator"]


def test_validator_label_csv_fields(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "labels.csv",
        [
            "candidate_id",
            "verdict",
            "ambiguous",
            "thai_quality",
            "actual_difficulty",
            "grounding_ok",
            "reference_ok",
            "notes",
            "updated_at",
        ],
        [
            {
                "candidate_id": "c1",
                "verdict": "correct",
                "ambiguous": "1",
                "thai_quality": "3",
                "actual_difficulty": "hard",
                "grounding_ok": "0",
                "reference_ok": "1",
                "notes": "fish sauce vs soy sauce",
                "updated_at": "2026-12-09T00:00:00Z",
            }
        ],
    )
    loaded = load_labels([path])
    assert len(loaded.labels) == 1
    label = loaded.labels[0]
    assert label.candidate_id == "c1"
    assert label.verdict == CORRECT
    assert label.ambiguous is True
    assert label.thai_quality == 3
    assert label.actual_difficulty == "hard"
    assert label.grounding_ok is False
    assert label.reference_ok is True
    assert label.notes == "fish sauce vs soy sauce"
    assert loaded.coverage["grounding_ok"] == 1


def test_current_qc_interface_verdict_csv_maps_to_correctness(tmp_path: Path) -> None:
    """The single-variant QC export: qa_id + verdict accept/unsure/reject + rating."""
    path = _write_csv(
        tmp_path / "qc_ratings.csv",
        ["qa_id", "verdict", "rating", "flags", "comment"],
        [
            {"qa_id": "qa_1", "verdict": "accept", "rating": "5", "flags": "", "comment": ""},
            {"qa_id": "qa_2", "verdict": "reject", "rating": "", "flags": "wrong_answer", "comment": "bad"},
            {"qa_id": "qa_3", "verdict": "unsure", "rating": "3", "flags": "", "comment": ""},
            {"qa_id": "qa_4", "verdict": "", "rating": "", "flags": "", "comment": ""},
        ],
    )
    loaded = load_labels([path])
    labels = {label.qa_id: label for label in loaded.labels}
    assert labels["qa_1"].verdict == CORRECT
    assert labels["qa_2"].verdict == INCORRECT
    assert labels["qa_3"].verdict == UNSURE
    assert "qa_4" not in labels  # a row with no judgment is pending, not a label
    assert loaded.rows == 4
    assert loaded.empty_rows == 1
    assert loaded.coverage["correctness_usable"] == 2
    assert loaded.coverage["unsure"] == 1


def test_comparison_preference_only_labels_do_not_become_correctness(tmp_path: Path) -> None:
    """The current 224-row comparison export: preference/rating exist, correctness does not."""
    labels_path = _write_csv(
        tmp_path / "qc_comparison_ratings.csv",
        ["pair_id", "status", "old_rating", "new_rating", "preference", "flags", "comment", "updated_at"],
        [
            {"pair_id": "v1::img::0", "status": "selected", "preference": "new", "new_rating": "5"},
            {"pair_id": "v1::img::1", "status": "rejected", "preference": "new"},
            {"pair_id": "v1::img::2", "status": "rejected"},
        ],
    )
    decisions = load_decisions(
        [
            _write_jsonl(
                tmp_path / "decisions.jsonl",
                [
                    {"candidate_id": "v1::img::0", "config": "v1", "status": "selected"},
                    {"candidate_id": "v1::img::1", "config": "v1", "status": "rejected"},
                    {"candidate_id": "v1::img::2", "config": "v1", "status": "rejected"},
                ],
            )
        ]
    )
    labels = load_labels([labels_path])
    assert labels.coverage["correctness"] == 0
    assert labels.coverage["preference"] == 2
    assert labels.coverage["quality_rating"] == 1
    payload, false_rejections, false_acceptances = build_report(decisions, labels)
    assert payload["status"] == "insufficient_labels"
    assert payload["overall"]["rates"] is None
    assert payload["overall"]["confusion"]["n_labeled"] == 0
    assert payload["overall"]["confusion"]["pending"] == 3
    assert false_rejections == []
    assert false_acceptances == []
    assert "insufficient_labels" in {warning["code"] for warning in payload["warnings"]}


def test_duplicate_label_rows_last_row_wins(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "labels.jsonl",
        [
            {"candidate_id": "c1", "verdict": "correct"},
            {"candidate_id": "c1", "verdict": "incorrect"},
        ],
    )
    loaded = load_labels([path])
    assert len(loaded.labels) == 1
    assert loaded.labels[0].verdict == INCORRECT
    assert [warning["code"] for warning in loaded.warnings] == ["duplicate_labels"]


def test_invalid_label_values_are_reported_and_left_blank(tmp_path: Path) -> None:
    path = _write_csv(
        tmp_path / "labels.csv",
        ["candidate_id", "verdict", "ambiguous", "thai_quality", "actual_difficulty"],
        [
            {
                "candidate_id": "c1",
                "verdict": "correct",
                "ambiguous": "maybe",
                "thai_quality": "9",
                "actual_difficulty": "extreme",
            }
        ],
    )
    loaded = load_labels([path])
    label = loaded.labels[0]
    assert (label.ambiguous, label.thai_quality, label.actual_difficulty) == (None, None, None)
    assert loaded.coverage["invalid_values"] == 3
    assert loaded.warnings[0]["code"] == "invalid_values"
    assert "ambiguous='maybe'" in loaded.warnings[0]["message"]


def test_validator_action_vocabulary_maps_to_accepted_and_deferred(tmp_path: Path) -> None:
    """Rows from the validation policy carry an action, plus rejected/kept/deferred booleans."""
    path = _write_jsonl(
        tmp_path / "policy_decisions.jsonl",
        [
            {"candidate_id": "accept", "action": "accept", "rejected": False, "kept": True},
            {
                "candidate_id": "hard",
                "action": "hard_reject",
                "rejected": True,
                "kept": False,
                "hard_codes": ["critic_ambiguity"],
            },
            {"candidate_id": "soft", "action": "soft_repair", "rejected": False, "kept": True},
            {"candidate_id": "reclass", "action": "reclassify", "rejected": False, "kept": True},
            {"candidate_id": "defer", "action": "information", "rejected": False, "deferred": True},
            {"candidate_id": "flag-defer", "deferred": True},
        ],
    )
    loaded = load_decisions([path])
    decisions = {decision.candidate_id: decision for decision in loaded.decisions}
    assert decisions["accept"].accepted is True and decisions["accept"].deferred is False
    assert decisions["soft"].accepted is True and decisions["hard"].accepted is False
    assert decisions["reclass"].accepted is True
    assert decisions["hard"].accepted is False
    assert decisions["defer"].deferred is True and decisions["defer"].accepted is False
    assert decisions["flag-defer"].deferred is True
    assert decisions["hard"].codes == ("critic_ambiguity",)


def test_validation_policy_aggregate_rows_parse(tmp_path: Path) -> None:
    """The policy aggregate wraps the action and code groups under `decision`; rows unwrap too."""
    payload = {
        "policy_version": "validation-policy/1.0",
        "rows": [
            {
                "index": 0,
                "image_id": "img_a",
                "candidate_index": 1,
                "candidate_id": "config::img_a::1",
                "codes": ["critic_ambiguity"],
                "decision": {
                    "action": "hard_reject",
                    "rejected": True,
                    "kept": False,
                    "deferred": False,
                    "hard_codes": ["critic_ambiguity"],
                    "soft_codes": [],
                    "info_codes": [],
                },
            },
            {
                "index": 1,
                "image_id": "img_b",
                "candidate_id": "config::img_b::0",
                "codes": [],
                "decision": {
                    "action": "information",
                    "rejected": False,
                    "deferred": True,
                    "info_codes": ["needs_depth"],
                },
            },
        ],
    }
    path = tmp_path / "validation_policy.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_decisions([path])
    decisions = {decision.candidate_id: decision for decision in loaded.decisions}
    assert decisions["config::img_a::1"].accepted is False
    assert decisions["config::img_a::1"].codes == ("critic_ambiguity",)
    assert decisions["config::img_b::0"].deferred is True


def test_deferred_decisions_are_excluded_from_confusion_and_examples() -> None:
    joined = [
        _joined(True, CORRECT, candidate_id="accepted-good"),
        _joined(False, CORRECT, candidate_id="rejected-good"),
        Joined(decision=_decision("deferred", False, deferred=True), label=_label("deferred", CORRECT)),
    ]
    overall = summarize(joined, min_labeled=1)["overall"]
    assert overall["decisions"] == 3
    assert overall["accepted"] == 1
    assert overall["rejected"] == 1
    assert overall["deferred"] == 1
    assert overall["confusion"]["n_labeled"] == 2
    assert overall["confusion"]["deferred"] == 1
    assert overall["confusion"]["fn"] == 1
    assert overall["rates"]["recall"] == 0.5
    assert overall["label_coverage"]["correctness_pending"] == 0
    assert overall["cost"]["accepted"] == 1
    assert overall["cost"]["deferred"] == 1
    assert overall["category_rates"][CATEGORY_AMBIGUITY]["human"]["labeled"] == 0


# --- join ----------------------------------------------------------------------------


def test_join_uses_candidate_id_before_pair_id_and_flags_conflicts() -> None:
    first = _label("c1", CORRECT)
    second = HumanLabel(candidate_id="c2", verdict=INCORRECT)
    decisions = [
        Decision(candidate_id="c1", validator="v", accepted=True, status="selected", pair_id="c2"),
    ]
    result = join_decisions_with_labels(decisions, [first, second])
    assert result.joined[0].label is first
    assert result.conflicting_joins == 1
    assert result.join_methods == {"candidate_id": 1}


def test_join_by_qa_id_and_reports_unmatched_labels() -> None:
    labels = [
        HumanLabel(qa_id="qa_1", verdict=CORRECT),
        HumanLabel(candidate_id="never-seen", verdict=INCORRECT),
    ]
    decisions = [Decision(candidate_id="qa_1", validator="v", accepted=True, status="selected", qa_id="qa_1")]
    result = join_decisions_with_labels(decisions, labels)
    assert result.joined[0].label is labels[0]
    assert result.join_methods == {"candidate_id": 1}
    assert result.unmatched_label_keys == ["never-seen"]
    assert result.labels_used == 1


# --- confusion math ------------------------------------------------------------------


def test_confusion_matrix_and_rates() -> None:
    joined = [
        _joined(True, CORRECT, candidate_id="tp"),
        _joined(True, INCORRECT, candidate_id="fp"),
        _joined(False, CORRECT, candidate_id="fn"),
        _joined(False, INCORRECT, candidate_id="tn"),
    ]
    overall = summarize(joined, min_labeled=1)["overall"]
    assert overall["confusion"] == {
        "tp": 1,
        "fp": 1,
        "fn": 1,
        "tn": 1,
        "unsure": 0,
        "pending": 0,
        "deferred": 0,
        "n_labeled": 4,
    }
    assert overall["rates"] == {
        "precision": 0.5,
        "recall": 0.5,
        "false_reject_rate": 0.5,
        "false_accept_rate": 0.5,
    }
    assert overall["status"] == "ok"


def test_all_accepted_never_false_rejects() -> None:
    joined = [
        _joined(True, CORRECT, candidate_id="a"),
        _joined(True, CORRECT, candidate_id="b"),
        _joined(True, INCORRECT, candidate_id="c"),
    ]
    rates = summarize(joined, min_labeled=1)["overall"]["rates"]
    assert rates is not None
    assert rates["recall"] == 1.0
    assert rates["false_reject_rate"] == 0.0
    assert rates["precision"] == pytest.approx(2 / 3)
    assert rates["false_accept_rate"] == pytest.approx(1 / 3)


def test_no_truly_correct_candidate_leaves_recall_undefined() -> None:
    joined = [_joined(True, INCORRECT), _joined(False, INCORRECT)]
    overall = summarize(joined, min_labeled=1)["overall"]
    assert overall["confusion"]["tp"] == 0
    assert overall["confusion"]["fn"] == 0
    assert overall["rates"] == {
        "precision": 0.0,
        "recall": None,
        "false_reject_rate": None,
        "false_accept_rate": 1.0,
    }


def test_no_accepted_candidate_leaves_precision_undefined() -> None:
    joined = [_joined(False, CORRECT), _joined(False, CORRECT)]
    rates = summarize(joined, min_labeled=1)["overall"]["rates"]
    assert rates == {
        "precision": None,
        "recall": 0.0,
        "false_reject_rate": 1.0,
        "false_accept_rate": None,
    }


def test_per_validator_metrics_are_split_by_validator() -> None:
    joined = [
        _joined(True, CORRECT, candidate_id="a", validator="good"),
        _joined(False, CORRECT, candidate_id="b", validator="good"),
        _joined(True, INCORRECT, candidate_id="c", validator="bad"),
        _joined(False, INCORRECT, candidate_id="d", validator="bad"),
    ]
    summary = summarize(joined, min_labeled=1)
    assert summary["overall"]["decisions"] == 4
    assert summary["per_validator"]["good"]["rates"] == {
        "precision": 1.0,
        "recall": 0.5,
        "false_reject_rate": 0.5,
        "false_accept_rate": 0.0,
    }
    assert summary["per_validator"]["bad"]["rates"] == {
        "precision": 0.0,
        "recall": None,
        "false_reject_rate": None,
        "false_accept_rate": 1.0,
    }


def test_missing_labels_stay_pending_and_never_enter_a_rate() -> None:
    joined = [
        _joined(True, CORRECT, candidate_id="labeled"),
        Joined(decision=_decision("unlabeled-1", True), label=None),
        Joined(decision=_decision("unlabeled-2", False), label=None),
        _joined(True, UNSURE, candidate_id="unsure"),
    ]
    overall = summarize(joined, min_labeled=1)["overall"]
    assert overall["confusion"]["n_labeled"] == 1
    assert overall["confusion"]["pending"] == 2
    assert overall["confusion"]["unsure"] == 1
    assert overall["label_coverage"]["correctness_pending"] == 2
    assert overall["rates"]["precision"] == 1.0
    assert [entry["candidate_id"] for entry in overall["pending_examples"]["candidates"]] == [
        "unlabeled-1",
        "unlabeled-2",
    ]


def test_insufficient_labels_reports_null_rates() -> None:
    joined = [
        Joined(decision=_decision("a", True), label=None),
        Joined(decision=_decision("b", False), label=_label("b", None, preference="new")),
    ]
    summary = summarize(joined, min_labeled=1)
    assert summary["overall"]["status"] == "insufficient_labels"
    assert summary["overall"]["rates"] is None
    assert summary["overall"]["confusion"]["n_labeled"] == 0


def test_sparse_labels_warn_small_sample(tmp_path: Path) -> None:
    decisions, labels = _dataset(tmp_path)
    payload, _false_rejections, _false_acceptances = build_report(
        load_decisions([decisions]),
        load_labels([labels]),
        min_labeled=10,
    )
    assert payload["status"] == "sparse_labels"
    codes = {warning["code"] for warning in payload["warnings"]}
    assert "small_sample" in codes


# --- cost ----------------------------------------------------------------------------


def test_cost_per_valid_question_divides_total_cost_by_tp() -> None:
    joined = [
        _joined(True, CORRECT, candidate_id="a", cost_usd=1.0),
        _joined(True, CORRECT, candidate_id="b", cost_usd=2.0),
        _joined(False, CORRECT, candidate_id="c", cost_usd=3.0),
        _joined(True, INCORRECT, candidate_id="d", cost_usd=4.0),
    ]
    cost = summarize(joined, min_labeled=1)["overall"]["cost"]
    assert cost["total_usd"] == pytest.approx(10.0)
    assert cost["accepted_valid"] == 2
    assert cost["cost_per_valid_question"] == pytest.approx(5.0)
    assert cost["cost_per_accepted_question"] == pytest.approx(10.0 / 3.0)
    assert cost["cost_coverage"] == 1.0


def test_zero_cost_is_zero_not_null() -> None:
    joined = [_joined(True, CORRECT, cost_usd=0.0), _joined(False, CORRECT, cost_usd=0.0)]
    cost = summarize(joined, min_labeled=1)["overall"]["cost"]
    assert cost["total_usd"] == 0.0
    assert cost["cost_per_valid_question"] == 0.0


def test_missing_cost_reports_null_total_and_a_warning(tmp_path: Path) -> None:
    decisions = _write_jsonl(
        tmp_path / "decisions.jsonl",
        [{"candidate_id": "c1", "status": "selected"}, {"candidate_id": "c2", "status": "rejected"}],
    )
    labels = _write_csv(
        tmp_path / "labels.csv", ["candidate_id", "verdict"], [{"candidate_id": "c1", "verdict": "correct"}]
    )
    payload, _fr, _fa = build_report(load_decisions([decisions]), load_labels([labels]))
    cost = payload["overall"]["cost"]
    assert cost["total_usd"] is None
    assert cost["cost_per_valid_question"] is None
    assert cost["decisions_missing_cost"] == 2
    assert "missing_cost" in {warning["code"] for warning in payload["warnings"]}


def test_assume_missing_cost_zero_completes_coverage(tmp_path: Path) -> None:
    decisions = _write_jsonl(
        tmp_path / "decisions.jsonl",
        [{"candidate_id": "c1", "status": "selected"}, {"candidate_id": "c2", "status": "rejected"}],
    )
    labels = _write_csv(
        tmp_path / "labels.csv", ["candidate_id", "verdict"], [{"candidate_id": "c1", "verdict": "correct"}]
    )
    payload, _fr, _fa = build_report(
        load_decisions([decisions], assume_missing_cost_zero=True),
        load_labels([labels]),
    )
    cost = payload["overall"]["cost"]
    assert cost["decisions_missing_cost"] == 0
    assert cost["total_usd"] == 0.0
    assert cost["cost_per_valid_question"] == 0.0
    assert "missing_cost" not in {warning["code"] for warning in payload["warnings"]}


def test_partial_cost_coverage_is_reported(tmp_path: Path) -> None:
    _decisions, labels = _dataset(tmp_path)
    rows = [
        {"candidate_id": "c1", "status": "selected", "cost_usd": 1.0},
        {"candidate_id": "c2", "status": "rejected", "cost_usd": 2.0},
        {"candidate_id": "c3", "status": "selected"},
        {"candidate_id": "c4", "status": "rejected"},
    ]
    payload, _fr, _fa = build_report(
        load_decisions([_write_jsonl(tmp_path / "d2.jsonl", rows)]), load_labels([labels])
    )
    cost = payload["overall"]["cost"]
    assert cost["cost_coverage"] == 0.5
    assert cost["total_usd"] == pytest.approx(3.0)
    assert "partial_cost" in {warning["code"] for warning in payload["warnings"]}


# --- categories and difficulty -------------------------------------------------------


def test_category_for_code_maps_the_validator_stages() -> None:
    assert category_for_code("critic_ambiguity") == CATEGORY_AMBIGUITY
    assert category_for_code("solver_ambiguous:glm") == CATEGORY_AMBIGUITY
    assert category_for_code("object_frame_without_reference") == CATEGORY_GROUNDING
    assert category_for_code("reference:label_conflict") == CATEGORY_GROUNDING
    assert category_for_code("critic_thai_quality") == CATEGORY_THAI
    assert category_for_code("difficulty:band_inflated") == CATEGORY_DIFFICULTY
    assert category_for_code("critic_spatial_difficulty") == CATEGORY_DIFFICULTY
    assert category_for_code("solver_disagreement") is None
    assert category_for_code("skill:trivial_aggregation") is None


def test_category_rates_cover_validator_rejection_quality_and_human_issues() -> None:
    joined = [
        # A rejected-by-ambiguous candidate the human called correct: a false alarm.
        _joined(
            False,
            CORRECT,
            candidate_id="ambiguity-false-alarm",
            codes=("critic_ambiguity",),
            ambiguous=True,
        ),
        # A rejected-by-reference candidate the human called incorrect: a good rejection.
        _joined(
            False,
            INCORRECT,
            candidate_id="reference-hit",
            codes=("object_frame_without_reference",),
            grounding_ok=False,
        ),
        # An accepted low-Thai-quality candidate: a Thai-quality false accept.
        _joined(True, INCORRECT, candidate_id="thai-accepted", thai_quality=1),
        # An accepted clear candidate with good grounding: no issue.
        _joined(True, CORRECT, candidate_id="clean", thai_quality=5, grounding_ok=True),
    ]
    overall = summarize(joined, min_labeled=1)["overall"]
    ambiguity = overall["category_rates"][CATEGORY_AMBIGUITY]
    assert ambiguity["validator"] == {
        "rejections": 1,
        "human_correct": 1,
        "human_incorrect": 0,
        "pending": 0,
        "rejection_precision": 0.0,
        "rejection_false_alarm_rate": 1.0,
    }
    assert ambiguity["human"]["issue_count"] == 1
    assert ambiguity["human"]["accepted_with_issue"] == 0
    assert ambiguity["human"]["issue_detection_rate"] == 1.0

    grounding = overall["category_rates"][CATEGORY_GROUNDING]
    assert grounding["validator"]["rejection_precision"] == 1.0
    assert grounding["human"]["issue_count"] == 1
    assert grounding["human"]["rejected_with_issue"] == 1

    thai = overall["category_rates"][CATEGORY_THAI]
    assert thai["validator"]["rejections"] == 0
    assert thai["human"]["issue_count"] == 1
    assert thai["human"]["accepted_with_issue"] == 1
    assert thai["human"]["issue_false_accept_rate"] == 1.0


def test_difficulty_band_confusion_and_agreement() -> None:
    joined = [
        _joined(True, CORRECT, candidate_id="agree", difficulty="easy", actual_difficulty="easy"),
        _joined(True, CORRECT, candidate_id="inflated", difficulty="hard", actual_difficulty="medium"),
        _joined(False, INCORRECT, candidate_id="unpredicted", difficulty=None, actual_difficulty="medium"),
    ]
    side = summarize(joined, min_labeled=1)["overall"]["category_rates"][CATEGORY_DIFFICULTY]["human"]
    assert side["labeled"] == 3
    assert side["compared"] == 2
    assert side["prediction_missing"] == 1
    assert side["band_agreement_rate"] == 0.5
    assert side["band_confusion"] == {"easy": {"easy": 1}, "hard": {"medium": 1}}
    assert side["issue_count"] == 1
    assert side["accepted_with_issue"] == 1
    assert side["issue_false_accept_rate"] == 1.0


def test_rejection_stage_counts_use_the_funnel_taxonomy() -> None:
    joined = [
        _joined(False, INCORRECT, candidate_id="a", codes=("critic_ambiguity", "solver_disagreement")),
        _joined(True, CORRECT, candidate_id="b"),
    ]
    counts = summarize(joined, min_labeled=1)["overall"]["rejection_stage_counts"]
    assert counts == {"solver_disagreement": 1, "ambiguity": 1}


# --- report and CLI ------------------------------------------------------------------


def test_cli_writes_report_examples_and_markdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    decisions, labels = _dataset(tmp_path)
    out = tmp_path / "report"
    return_code = main(
        ["--decisions", str(decisions), "--labels", str(labels), "--out", str(out), "--min-labeled", "2"]
    )
    assert return_code == 0
    stdout = capsys.readouterr().out
    assert "precision 0.500 recall 0.500" in stdout
    assert "wrote" in stdout
    payload = json.loads((out / "validator_metrics.json").read_text(encoding="utf-8"))
    assert payload["status"] == "ok"
    assert payload["overall"]["rates"]["precision"] == 0.5
    assert payload["summary"]["decisions"] == 4
    assert payload["summary"]["cost_per_valid_question"] == pytest.approx(10.0)
    assert payload["overall"]["cost"]["accepted_valid"] == 1
    false_rejections = [json.loads(line) for line in (out / "false_rejections.jsonl").read_text().splitlines()]
    false_acceptances = [json.loads(line) for line in (out / "false_acceptances.jsonl").read_text().splitlines()]
    assert [row["candidate_id"] for row in false_rejections] == ["c2"]
    assert [row["candidate_id"] for row in false_acceptances] == ["c3"]
    markdown = (out / "validator_metrics.md").read_text(encoding="utf-8")
    assert "# Validator precision/recall and cost" in markdown
    assert "## Per-validator metrics" in markdown
    assert "## False rejections (rejected but human-correct)" in markdown
    assert "| `c2` |" in markdown
    assert "How to use after the QC labels exist" in markdown


def test_cli_insufficient_labels_exit_zero_and_no_fabricated_metrics(tmp_path: Path) -> None:
    decisions = _write_jsonl(
        tmp_path / "decisions.jsonl",
        [
            {"candidate_id": "v1::img::0", "config": "v1", "status": "selected", "cost_usd": 1.0},
            {"candidate_id": "v1::img::1", "config": "v1", "status": "rejected", "cost_usd": 1.0},
            {"candidate_id": "v1::img::2", "config": "v1", "status": "rejected", "cost_usd": 1.0},
            {"candidate_id": "v1::img::3", "config": "v1", "status": "selected", "cost_usd": 1.0},
        ],
    )
    labels = _write_csv(
        tmp_path / "qc_comparison_ratings.csv",
        ["pair_id", "status", "old_rating", "new_rating", "preference", "flags", "comment", "updated_at"],
        [
            {"pair_id": "v1::img::0", "status": "selected", "preference": "new", "new_rating": "5"},
            {"pair_id": "v1::img::1", "status": "rejected", "preference": "new"},
            {"pair_id": "v1::img::2", "status": "rejected"},
            {"pair_id": "v1::img::3", "status": "selected"},
        ],
    )
    out = tmp_path / "report"
    assert main(["--decisions", str(decisions), "--labels", str(labels), "--out", str(out)]) == 0
    payload = json.loads((out / "validator_metrics.json").read_text(encoding="utf-8"))
    assert payload["status"] == "insufficient_labels"
    assert payload["overall"]["rates"] is None
    assert payload["overall"]["confusion"]["n_labeled"] == 0
    assert payload["label_coverage"]["preference"] == 2
    assert payload["label_coverage"]["quality_rating"] == 1
    assert payload["summary"]["cost_per_valid_question"] is None
    assert "insufficient_labels" in {warning["code"] for warning in payload["warnings"]}
    markdown = (out / "validator_metrics.md").read_text(encoding="utf-8")
    assert "INSUFFICIENT HUMAN LABELS" in markdown
    assert "are **not computed**" in markdown


def test_cli_combined_export_derives_decisions_from_automated_columns(tmp_path: Path) -> None:
    export = _write_csv(
        tmp_path / "validator_qc_export.csv",
        [
            "candidate_id",
            "config",
            "automated_status",
            "automated_stage_codes",
            "verdict",
            "ambiguous",
            "thai_quality",
        ],
        [
            {
                "candidate_id": "v1::img::0",
                "config": "v1",
                "automated_status": "selected",
                "automated_stage_codes": "",
                "verdict": "correct",
                "ambiguous": "0",
                "thai_quality": "5",
            },
            {
                "candidate_id": "v1::img::1",
                "config": "v1",
                "automated_status": "rejected",
                "automated_stage_codes": "critic_ambiguity;solver_disagreement",
                "verdict": "incorrect",
                "ambiguous": "1",
                "thai_quality": "2",
            },
        ],
    )
    out = tmp_path / "report"
    assert main(["--labels", str(export), "--out", str(out), "--min-labeled", "1"]) == 0
    payload = json.loads((out / "validator_metrics.json").read_text(encoding="utf-8"))
    assert payload["status"] == "ok"
    assert payload["summary"]["decisions"] == 2
    assert payload["overall"]["rates"]["precision"] == 1.0
    assert payload["overall"]["rates"]["recall"] == 1.0
    assert payload["per_validator"]["v1"]["decisions"] == 2
    assert payload["overall"]["category_rates"][CATEGORY_AMBIGUITY]["validator"]["rejections"] == 1


def test_cli_combined_export_without_automated_columns_fails_loudly(tmp_path: Path) -> None:
    labels = _write_csv(
        tmp_path / "labels.csv", ["candidate_id", "verdict"], [{"candidate_id": "c1", "verdict": "correct"}]
    )
    return_code = main(["--labels", str(labels), "--out", str(tmp_path / "report")])
    assert return_code == 1


def test_cli_bad_decision_row_returns_an_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    decisions = _write_jsonl(tmp_path / "decisions.jsonl", [{"candidate_id": "c1"}])
    labels = _write_csv(
        tmp_path / "labels.csv", ["candidate_id", "verdict"], [{"candidate_id": "c1", "verdict": "correct"}]
    )
    assert main(["--decisions", str(decisions), "--labels", str(labels), "--out", str(tmp_path / "report")]) == 1
    stderr = capsys.readouterr().err
    assert stderr.startswith("error:")
    assert "no validator status" in stderr


def test_combined_loader_keeps_automated_codes(tmp_path: Path) -> None:
    export = _write_csv(
        tmp_path / "export.csv",
        ["candidate_id", "config", "automated_status", "automated_stage_codes"],
        [
            {
                "candidate_id": "v1::img::0",
                "config": "v1",
                "automated_status": "rejected",
                "automated_stage_codes": "critic_thai_quality;critic_ambiguity",
            }
        ],
    )
    loaded = load_combined_decisions([export])
    assert loaded.decisions[0].codes == ("critic_thai_quality", "critic_ambiguity")
    assert loaded.decisions[0].accepted is False


def test_report_renders_definitions_and_sources(tmp_path: Path) -> None:
    decisions, labels = _dataset(tmp_path)
    payload, false_rejections, false_acceptances = build_report(load_decisions([decisions]), load_labels([labels]))
    markdown = render_markdown(payload)
    for name in ("precision", "recall", "false_reject_rate", "false_accept_rate", "cost_per_valid_question"):
        assert f"`{name}`:" in markdown
    assert payload["sources"]["decisions"] == [str(decisions)]
    assert payload["sources"]["labels"] == [str(labels)]
    assert len(write_report(payload, false_rejections, false_acceptances, tmp_path / "out")) == 4
    assert (tmp_path / "out" / "validator_metrics.json").is_file()
