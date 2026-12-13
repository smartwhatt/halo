"""Combined scoring CLI: mixed-source reward rows, per-source summary and loud refusals.

The CLI must accept the real scorer's completions schema, write rows the offline-GRPO exporter
can consume one reward per completion, and refuse duplicates, unknown ids and non-finite rewards.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from scripts import score_combined_completions
from scripts.score_combined_completions import main, read_qa, summarize
from tests.support import make_qa_record
from thai_spatial.config import load_config
from thai_spatial.data.export.halo_offline_grpo import validate_offline_grpo_row
from thai_spatial.data.export.halo_rows import ExportError
from thai_spatial.rewards.combined import score_combined_completion
from thai_spatial.rewards.components import RewardConfig
from thai_spatial.rewards.composite import RewardBreakdown
from thai_spatial.schemas import (
    AnswerType,
    Direction,
    Domain,
    QARecord,
    ReferenceFrame,
    SymbolicAnswer,
    TaskType,
    write_jsonl,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REWARD_CONFIG_PATH = PROJECT_ROOT / "configs" / "rl" / "rewards.yaml"
THAI_REASONING = "จากภาพนี้จะเห็นว่าวัตถุทั้งสองวางอยู่ใกล้กันอย่างชัดเจน"
CAKE = "เค้ก"
DONUT = "โดนัท"
BALL = "ทรงกลมสีฟ้า"
ROW_KEYS = {
    "qa_id",
    "sample_index",
    "reward",
    "correct",
    "compliant",
    "components",
    "weights",
    "language_score",
    "extracted",
    "issues",
    "source",
}


def wrapped(answer: str) -> str:
    return f"<answer>{answer}</answer>"


def golden_relation(subject: str, reference: str, phrase: str) -> str:
    return f"{subject} -> {reference} ({subject} {phrase} {reference})"


def make_real_qa(qa_id: str) -> QARecord:
    return replace(
        make_qa_record(),
        qa_id=qa_id,
        question_th="ถ้วยอยู่ทางไหนของจาน",
        answer_th="ทางซ้าย",
        answer_symbolic=SymbolicAnswer(type=AnswerType.DIRECTION, value=Direction.LEFT),
    )


def make_rendered_direction_qa(qa_id: str) -> QARecord:
    return replace(
        make_qa_record(),
        qa_id=qa_id,
        domain=Domain.RENDERED,
        question_th="เมื่อเทียบกับ เค้ก แล้ว โดนัท อยู่ทางซ้ายหรือทางขวา",
        answer_th=golden_relation(CAKE, DONUT, "อยู่ทางขวาของ"),
        answer_symbolic=SymbolicAnswer(type=AnswerType.DIRECTION, value=Direction.RIGHT),
        task_type=TaskType.RELATIVE_POSITION,
        reference_frame=ReferenceFrame.IMAGE,
        program="pair_lr chain=[0, 1]: image x 20 > 10 -> right",
        template_id="pair_lr",
        required_objects=[CAKE, DONUT],
    )


def make_rendered_ordered_qa(qa_id: str) -> QARecord:
    order = ("obj:0", "obj:1", "obj:2")
    labels = {"obj:0": BALL, "obj:1": DONUT, "obj:2": CAKE}
    return replace(
        make_qa_record(),
        qa_id=qa_id,
        domain=Domain.RENDERED,
        question_th="จงเรียงลำดับวัตถุจากซ้ายไปขวา",
        answer_th=" -> ".join(labels[symbolic] for symbolic in order),
        answer_symbolic=SymbolicAnswer(type=AnswerType.ORDERED, value=list(order)),
        symbolic_surfaces={symbolic: [labels[symbolic]] for symbolic in order},
        task_type=TaskType.ORDERING,
        reference_frame=ReferenceFrame.IMAGE,
        program="order_all chain=[0, 1, 2]: image x ascending -> left_to_right",
        template_id="order_all",
    )


def completion_line(qa_id: str, sample_index: int, completion: str) -> dict[str, Any]:
    return {"qa_id": qa_id, "sample_index": sample_index, "completion": completion}


def write_inputs(
    directory: Path,
    name: str,
    qa_records: list[QARecord],
    completions: list[dict[str, Any]],
) -> tuple[Path, Path]:
    qa_path = directory / f"{name}-qa.jsonl"
    write_jsonl(qa_path, qa_records)
    completions_path = directory / f"{name}-completions.jsonl"
    lines = [json.dumps(row, ensure_ascii=False) for row in completions]
    completions_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return qa_path, completions_path


def run_cli(
    directory: Path,
    name: str,
    qa_records: list[QARecord],
    completions: list[dict[str, Any]],
    *,
    limit: int | None = None,
) -> tuple[int, list[dict[str, Any]], dict[str, Any], Path, Path]:
    qa_path, completions_path = write_inputs(directory, name, qa_records, completions)
    output_path = directory / f"{name}-rewards.jsonl"
    summary_path = directory / f"{name}-summary.json"
    argv = [
        "--qa",
        str(qa_path),
        "--completions",
        str(completions_path),
        "--config",
        str(REWARD_CONFIG_PATH),
        "--output",
        str(output_path),
        "--summary",
        str(summary_path),
    ]
    if limit is not None:
        argv.extend(["--limit", str(limit)])
    exit_code = main(argv)
    rows = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines() if line]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    return exit_code, rows, summary, output_path, summary_path


def reward_config() -> RewardConfig:
    return RewardConfig.from_mapping(load_config(REWARD_CONFIG_PATH).data)


def mixed_inputs() -> tuple[list[QARecord], list[dict[str, Any]]]:
    real = make_real_qa("qa_0000000000000001")
    direction = make_rendered_direction_qa("qa_0000000000000002")
    ordered = make_rendered_ordered_qa("qa_0000000000000003")
    ordered_chain = " -> ".join([BALL, DONUT, CAKE])
    completions = [
        completion_line(real.qa_id, 1, THAI_REASONING + wrapped("ทางขวา")),
        completion_line(real.qa_id, 0, THAI_REASONING + wrapped("ทางซ้าย")),
        completion_line(direction.qa_id, 0, THAI_REASONING + wrapped(golden_relation(CAKE, DONUT, "อยู่ทางขวาของ"))),
        completion_line(direction.qa_id, 1, THAI_REASONING + wrapped(golden_relation(CAKE, DONUT, "อยู่ทางขวาของ"))),
        completion_line(ordered.qa_id, 0, THAI_REASONING + wrapped(f"{ordered_chain} (เรียงจากซ้ายไปขวา)")),
        completion_line(
            ordered.qa_id,
            1,
            THAI_REASONING + wrapped(f"{BALL} -> {CAKE} -> {DONUT} (เรียงจากซ้ายไปขวา)"),
        ),
    ]
    return [real, direction, ordered], completions


def test_cli_scores_mixed_sources_into_one_rewards_file(tmp_path: Path) -> None:
    qa_records, completions = mixed_inputs()
    exit_code, rows, _, _, _ = run_cli(tmp_path, "mixed", qa_records, completions)
    assert exit_code == 0
    assert len(rows) == len(completions)
    for row in rows:
        assert set(row) == ROW_KEYS
        assert isinstance(row["reward"], float)
        assert math.isfinite(row["reward"])
    assert [(row["qa_id"], row["sample_index"]) for row in rows] == [
        ("qa_0000000000000001", 0),
        ("qa_0000000000000001", 1),
        ("qa_0000000000000002", 0),
        ("qa_0000000000000002", 1),
        ("qa_0000000000000003", 0),
        ("qa_0000000000000003", 1),
    ]
    assert [row["source"] for row in rows] == ["real", "real", "rendered", "rendered", "rendered", "rendered"]
    config = reward_config()
    qa_by_id = {record.qa_id: record for record in qa_records}
    ordered_completions = sorted(completions, key=lambda item: (item["qa_id"], item["sample_index"]))
    for row, completion in zip(rows, ordered_completions, strict=True):
        expected = score_combined_completion(completion["completion"], qa_by_id[row["qa_id"]], config)
        assert row["reward"] == round(expected.total, 6)
        assert row["correct"] is expected.correct
        assert row["compliant"] is expected.compliant
        assert set(row["components"]) == set(expected.components)
        assert set(row["weights"]) == set(expected.weights)
    assert rows[0]["correct"] is True
    assert rows[1]["correct"] is False
    assert rows[4]["correct"] is True
    assert rows[5]["correct"] is False


def test_cli_summary_reports_sources_components_and_group_saturation(tmp_path: Path) -> None:
    qa_records, completions = mixed_inputs()
    _, _, summary, _, _ = run_cli(tmp_path, "summary", qa_records, completions)
    assert summary["count"] == 6
    assert set(summary["reward"]) == {"mean", "median", "min", "max"}
    assert summary["correctness_rate"] == pytest.approx(round(4 / 6, 6))
    assert summary["compliance_rate"] == 1.0
    assert set(summary["components"]) == {
        "correctness",
        "reasoning_language",
        "answer_compliance",
        "final_answer_language",
    }
    assert summary["components"]["correctness"] == pytest.approx(round(4 / 6, 6))
    assert summary["groups"]["count"] == 3
    assert summary["groups"]["saturated"] == 1
    assert summary["groups"]["saturated_rate"] == pytest.approx(round(1 / 3, 6))
    assert set(summary["sources"]) == {"real", "rendered"}
    assert summary["sources"]["real"]["count"] == 2
    assert summary["sources"]["rendered"]["count"] == 4
    assert summary["sources"]["real"]["correctness_rate"] == 0.5
    assert summary["sources"]["rendered"]["correctness_rate"] == pytest.approx(round(3 / 4, 6))
    assert summary["sources"]["rendered"]["groups"]["count"] == 2
    assert summary["sources"]["rendered"]["groups"]["saturated"] == 1
    assert summary["warnings"] == []
    assert summary["config"]["path"] == str(REWARD_CONFIG_PATH)
    assert summary["config"]["sha256"]


def test_cli_rows_satisfy_the_offline_grpo_reward_contract(tmp_path: Path) -> None:
    ordered = make_rendered_ordered_qa("qa_0000000000000003")
    completions = [
        completion_line(ordered.qa_id, 0, THAI_REASONING + wrapped(f"{BALL} -> {DONUT} -> {CAKE}")),
        completion_line(ordered.qa_id, 1, THAI_REASONING + wrapped(f"{CAKE} -> {DONUT} -> {BALL}")),
    ]
    _, rows, _, _, _ = run_cli(tmp_path, "contract", [ordered], completions)
    group = {
        "prompt": [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": ordered.question_th}]}],
        "completions": [
            [{"role": "assistant", "content": [{"type": "text", "text": completion["completion"]}]}]
            for completion in completions
        ],
        "rewards": [row["reward"] for row in rows],
        "images": [str(tmp_path / "image.png")],
        "qa_id": ordered.qa_id,
        "answer": ordered.answer_th,
        "answer_symbolic": ordered.answer_symbolic.to_dict(),
    }
    validate_offline_grpo_row(group, check_image_paths=False)
    broken = {**group, "rewards": [group["rewards"][0], float("nan")]}
    with pytest.raises(ExportError, match="not finite"):
        validate_offline_grpo_row(broken, check_image_paths=False)


def test_cli_refuses_duplicate_completions(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    real = make_real_qa("qa_0000000000000001")
    completions = [
        completion_line(real.qa_id, 0, wrapped("ทางซ้าย")),
        completion_line(real.qa_id, 0, wrapped("ทางขวา")),
    ]
    qa_path, completions_path = write_inputs(tmp_path, "duplicate", [real], completions)
    with pytest.raises(SystemExit):
        main(
            [
                "--qa",
                str(qa_path),
                "--completions",
                str(completions_path),
                "--config",
                str(REWARD_CONFIG_PATH),
                "--output",
                str(tmp_path / "rewards.jsonl"),
                "--summary",
                str(tmp_path / "summary.json"),
            ]
        )
    assert "duplicate" in capsys.readouterr().err


def test_cli_refuses_unknown_qa_ids(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    real = make_real_qa("qa_0000000000000001")
    qa_path, completions_path = write_inputs(
        tmp_path, "unknown", [real], [completion_line("qa_ffffffffffffffff", 0, wrapped("ทางซ้าย"))]
    )
    with pytest.raises(SystemExit):
        main(
            [
                "--qa",
                str(qa_path),
                "--completions",
                str(completions_path),
                "--config",
                str(REWARD_CONFIG_PATH),
                "--output",
                str(tmp_path / "rewards.jsonl"),
                "--summary",
                str(tmp_path / "summary.json"),
            ]
        )
    assert "unknown qa_id" in capsys.readouterr().err


def test_cli_refuses_non_finite_rewards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    real = make_real_qa("qa_0000000000000001")
    qa_path, completions_path = write_inputs(
        tmp_path, "nonfinite", [real], [completion_line(real.qa_id, 0, wrapped("ทางซ้าย"))]
    )

    def bad_score(completion: str, qa: QARecord, config: RewardConfig, **kwargs: Any) -> RewardBreakdown:
        return RewardBreakdown(
            total=float("nan"),
            components={"correctness": 0.0},
            weights={"correctness": 1.0},
            correct=False,
            compliant=False,
            language_score=0.0,
            extracted=None,
            issues=[],
        )

    monkeypatch.setattr(score_combined_completions, "score_combined_completion", bad_score)
    with pytest.raises(SystemExit):
        main(
            [
                "--qa",
                str(qa_path),
                "--completions",
                str(completions_path),
                "--config",
                str(REWARD_CONFIG_PATH),
                "--output",
                str(tmp_path / "rewards.jsonl"),
                "--summary",
                str(tmp_path / "summary.json"),
            ]
        )
    assert "not finite" in capsys.readouterr().err


def test_cli_is_deterministic_and_honours_limit(tmp_path: Path) -> None:
    qa_records, completions = mixed_inputs()
    _, first_rows, first_summary, first_output, first_summary_path = run_cli(
        tmp_path, "first", qa_records, completions
    )
    _, second_rows, second_summary, second_output, second_summary_path = run_cli(
        tmp_path, "second", qa_records, completions
    )
    assert first_rows == second_rows
    assert first_summary == second_summary
    assert first_output.read_text(encoding="utf-8") == second_output.read_text(encoding="utf-8")
    assert first_summary_path.read_text(encoding="utf-8") == second_summary_path.read_text(encoding="utf-8")
    _, limited_rows, limited_summary, _, _ = run_cli(tmp_path, "limited", qa_records, completions, limit=2)
    assert len(limited_rows) == 2
    assert limited_rows == first_rows[:2]
    assert limited_summary["count"] == 2


def test_cli_writes_an_empty_result_with_a_warning(tmp_path: Path) -> None:
    real = make_real_qa("qa_0000000000000001")
    exit_code, rows, summary, output_path, _ = run_cli(tmp_path, "empty", [real], [])
    assert exit_code == 0
    assert rows == []
    assert output_path.read_text(encoding="utf-8") == ""
    assert summary["count"] == 0
    assert summary["warnings"] == ["no completions were scored"]
    assert summary["sources"]["real"]["count"] == 0
    assert summary["sources"]["rendered"]["count"] == 0


def test_cli_refuses_a_non_positive_limit(tmp_path: Path) -> None:
    real = make_real_qa("qa_0000000000000001")
    qa_path, completions_path = write_inputs(
        tmp_path, "limit", [real], [completion_line(real.qa_id, 0, wrapped("ทางซ้าย"))]
    )
    with pytest.raises(SystemExit):
        main(
            [
                "--qa",
                str(qa_path),
                "--completions",
                str(completions_path),
                "--config",
                str(REWARD_CONFIG_PATH),
                "--output",
                str(tmp_path / "rewards.jsonl"),
                "--summary",
                str(tmp_path / "summary.json"),
                "--limit",
                "0",
            ]
        )


def test_summarize_reports_reward_shape_component_means_and_saturation() -> None:
    def row(
        qa_id: str,
        reward: float,
        *,
        source: str,
        correct: bool,
        compliance: float,
        correctness: float,
    ) -> dict[str, Any]:
        return {
            "qa_id": qa_id,
            "sample_index": 0,
            "reward": reward,
            "correct": correct,
            "compliant": compliance == 1.0,
            "components": {"correctness": correctness, "answer_compliance": compliance},
            "weights": {"correctness": 1.0},
            "language_score": 0.0,
            "extracted": None,
            "issues": [],
            "source": source,
        }

    rows = [
        row("qa_a", 0.2, source="real", correct=True, compliance=1.0, correctness=1.0),
        row("qa_a", 0.2, source="real", correct=True, compliance=0.5, correctness=1.0),
        row("qa_b", 1.0, source="rendered", correct=True, compliance=1.0, correctness=1.0),
        row("qa_b", 0.5, source="rendered", correct=False, compliance=1.0, correctness=0.0),
    ]
    summary = summarize(rows)
    assert summary["count"] == 4
    assert summary["reward"] == {"mean": 0.475, "median": 0.35, "min": 0.2, "max": 1.0}
    assert summary["correctness_rate"] == 0.75
    assert summary["compliance_rate"] == 0.75
    assert summary["components"]["correctness"] == 0.75
    assert summary["components"]["answer_compliance"] == pytest.approx(0.875)
    assert summary["groups"] == {"count": 2, "saturated": 1, "saturated_rate": 0.5}
    assert summary["sources"]["real"]["count"] == 2
    assert summary["sources"]["real"]["compliance_rate"] == 0.5
    assert summary["sources"]["real"]["reward"] == {"mean": 0.2, "median": 0.2, "min": 0.2, "max": 0.2}
    assert summary["sources"]["rendered"]["correctness_rate"] == 0.5
    assert summary["sources"]["rendered"]["components"]["correctness"] == 0.5
    assert summary["warnings"] == []


def test_summarize_warns_when_every_reward_is_identical() -> None:
    rows = [
        {
            "qa_id": "qa_a",
            "reward": 0.5,
            "correct": False,
            "compliant": True,
            "components": {"correctness": 0.0},
            "issues": [],
            "source": "rendered",
        },
        {
            "qa_id": "qa_b",
            "reward": 0.5,
            "correct": False,
            "compliant": True,
            "components": {"correctness": 0.0},
            "issues": [],
            "source": "real",
        },
    ]
    assert summarize(rows)["warnings"] == [
        "all rewards are identical (0.500000); check the config, the completions and the qa join"
    ]


def test_read_qa_refuses_a_repeated_qa_id(tmp_path: Path) -> None:
    real = make_real_qa("qa_0000000000000001")
    qa_path = tmp_path / "qa.jsonl"
    write_jsonl(qa_path, [real, real])
    with pytest.raises(ValueError, match="duplicate qa_id"):
        read_qa(qa_path)
