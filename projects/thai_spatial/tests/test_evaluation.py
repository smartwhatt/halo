"""Evaluation harness tests: scoring math, live runner, run records, offline scoring and CLI.

These fail when a slice is mis-grouped, the confidence interval stops bracketing
the accuracy, joint accuracy collapses into the product of its factors, a resume
re-requests a scored question, or the one-command CLI stops writing its artifacts.
"""

from __future__ import annotations

import base64
import dataclasses
import io
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from tests import support
from thai_spatial.evaluation.config import GROUP_BY_CHOICES, load_eval_config, with_overrides
from thai_spatial.evaluation.metrics import (
    aggregate_results,
    bootstrap_accuracy_ci,
    classify_language,
    relation_family,
)
from thai_spatial.evaluation.predictions import (
    CompletionScorer,
    check_images,
    load_completions,
    load_qa_records,
    read_predictions,
    score_predictions,
    train_gold_rows,
)
from thai_spatial.evaluation.run_record import RunRecordError, read_training_metrics, write_run_record
from thai_spatial.evaluation.runner import (
    ModelRequestError,
    OpenAICompatibleVisionModel,
    ResumeError,
    build_messages,
    build_request_body,
    evaluate_model,
    image_data_url,
    resolve_image_path,
)
from thai_spatial.paths import CONFIG_DIR
from thai_spatial.schemas import (
    AnswerType,
    DifficultyBand,
    Direction,
    Domain,
    ImageRecord,
    QARecord,
    SymbolicAnswer,
    TaskType,
    write_jsonl,
)

EVAL_CONFIG_PATH = CONFIG_DIR / "eval" / "eval.yaml"
TIMESTAMP = "2026-12-09T00:00:00Z"


# ------------------------------------------------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------------------------------------------------


def make_qa(
    *,
    qa_id: str,
    image_id: str = "img_" + "a" * 16,
    split: str = "test",
    domain: Domain = Domain.THAI_REAL,
    task_type: TaskType = TaskType.RELATIVE_POSITION,
    band: DifficultyBand = DifficultyBand.EASY,
    answer: SymbolicAnswer | None = None,
    answer_th: str = "ใช่",
    question_th: str = "ถ้วยอยู่ทางซ้ายของจานหรือไม่",
    program: str = "(relation left_of (ref o1) (ref o2))",
) -> QARecord:
    base = support.make_qa_record(image_id=image_id)
    return dataclasses.replace(
        base,
        qa_id=qa_id,
        image_id=image_id,
        split=split,
        domain=domain,
        task_type=task_type,
        answer_th=answer_th,
        answer_symbolic=answer or SymbolicAnswer(type=AnswerType.BOOLEAN, value=True),
        question_th=question_th,
        program=program,
        difficulty=dataclasses.replace(base.difficulty, band=band),
    )


def make_row(
    qa_id: str,
    *,
    domain: str = "thai_real",
    difficulty: str = "easy",
    task_type: str = "relative_position",
    predicted_text: str = "ใช่",
    gold_symbolic: Any = None,
    correct: bool = True,
    compliant: bool = True,
    thai_consistent: bool = True,
    program: str | None = "(relation left_of (ref o1) (ref o2))",
    answer_type: str = "boolean",
    parseable: bool | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "qa_id": qa_id,
        "image_id": "img_" + "a" * 16,
        "domain": domain,
        "difficulty": difficulty,
        "task_type": task_type,
        "predicted_text": predicted_text,
        "gold_symbolic": gold_symbolic if gold_symbolic is not None else {"type": "boolean", "value": True},
        "answer_type": answer_type,
        "correct": correct,
        "compliant": compliant,
        "thai_consistent": thai_consistent,
    }
    if program is not None:
        row["program"] = program
    if parseable is not None:
        row["parseable"] = parseable
    return row


def _six_rows() -> list[dict[str, Any]]:
    """Six hand-scored rows whose every slice is checked by hand below."""
    return [
        make_row("qa_0000000000000001"),
        make_row(
            "qa_0000000000000002",
            difficulty="hard",
            task_type="spatial_counting",
            predicted_text="๔",
            gold_symbolic={"type": "count", "value": 4},
            answer_type="count",
            correct=False,
            program="(count (filter label cup (ref o1)))",
        ),
        make_row(
            "qa_0000000000000003",
            domain="general_real",
            task_type="multi_hop",
            predicted_text="",
            gold_symbolic={"type": "boolean", "value": False},
            correct=False,
            compliant=False,
            parseable=False,
            program="(and (relation inside (ref o1) (ref o2)) (count (ref o3)))",
        ),
        make_row(
            "qa_0000000000000004",
            domain="general_real",
            difficulty="hard",
            task_type="multi_hop",
            predicted_text="left ทางซ้าย",
            gold_symbolic={"type": "direction", "value": "left"},
            answer_type="direction",
            correct=True,
            thai_consistent=False,
        ),
        make_row("qa_0000000000000005", domain="rendered"),
        make_row(
            "qa_0000000000000006",
            domain="rendered",
            difficulty="medium",
            task_type="containment",
            predicted_text="ไม่ใช่",
            gold_symbolic={"type": "boolean", "value": True},
            correct=False,
            program="(relation inside (ref o1) (ref o2))",
        ),
    ]


# ------------------------------------------------------------------------------------------------------------
# Metric math
# ------------------------------------------------------------------------------------------------------------


def test_overall_accuracy_compliance_language_and_joint_are_hand_computed() -> None:
    metrics = aggregate_results(_six_rows(), seed=0, bootstrap_samples=200)
    overall = metrics["overall"]
    assert overall["num_rows"] == 6
    assert overall["num_correct"] == 3
    assert overall["accuracy"] == pytest.approx(0.5)
    assert overall["num_compliant"] == 5
    assert overall["final_answer_compliance_rate"] == pytest.approx(5 / 6)
    assert overall["num_thai_consistent"] == 5
    assert overall["thai_language_consistency_rate"] == pytest.approx(5 / 6)
    assert overall["num_joint"] == 3
    assert overall["joint_accuracy_and_compliance"] == pytest.approx(0.5)
    assert overall["unparseable_answers"] == 1
    assert overall["num_images"] == 1


def test_joint_accuracy_is_not_the_product_of_its_factors() -> None:
    overall = aggregate_results(_six_rows(), bootstrap_samples=100)["overall"]
    product = overall["accuracy"] * overall["final_answer_compliance_rate"]
    assert overall["joint_accuracy_and_compliance"] != pytest.approx(product)


def test_accuracy_is_grouped_by_domain_difficulty_and_task_type() -> None:
    metrics = aggregate_results(_six_rows(), bootstrap_samples=100)
    domain = {key: value["accuracy"] for key, value in metrics["by_domain"].items()}
    assert domain == {"general_real": 0.5, "rendered": 0.5, "thai_real": 0.5}
    difficulty = {key: value["accuracy"] for key, value in metrics["by_difficulty"].items()}
    assert difficulty == {"easy": 2 / 3, "hard": 0.5, "medium": 0.0}
    task_type = {key: value["accuracy"] for key, value in metrics["by_task_type"].items()}
    assert task_type == {
        "containment": 0.0,
        "multi_hop": 0.5,
        "relative_position": 1.0,
        "spatial_counting": 0.0,
    }
    assert metrics["by_domain"]["thai_real"]["num_rows"] == 2


def test_rows_are_grouped_by_relation_family_and_predicted_language() -> None:
    metrics = aggregate_results(_six_rows(), bootstrap_samples=100)
    families = {key: value["num_rows"] for key, value in metrics["by_relation_family"].items()}
    assert families == {
        "containment:containment": 1,
        "multi_hop:containment": 1,
        "multi_hop:direction": 1,
        "relative_position:direction": 2,
        "spatial_counting:counting": 1,
    }
    languages = {key: value["accuracy"] for key, value in metrics["by_language"].items()}
    assert languages == {"empty": 0.0, "mixed": 1.0, "thai": 0.5}
    assert metrics["by_language"]["thai"]["num_rows"] == 4


def test_answer_type_breakdown_is_per_gold_symbolic_type() -> None:
    metrics = aggregate_results(_six_rows(), bootstrap_samples=100)
    answer_types = {key: (value["num_rows"], value["accuracy"]) for key, value in metrics["by_answer_type"].items()}
    assert answer_types == {"boolean": (4, 0.5), "count": (1, 0.0), "direction": (1, 1.0)}


def test_empty_groups_are_omitted() -> None:
    metrics = aggregate_results([make_row("qa_0000000000000001")], bootstrap_samples=50)
    assert set(metrics["by_domain"]) == {"thai_real"}
    assert set(metrics["by_difficulty"]) == {"easy"}
    assert set(metrics["by_task_type"]) == {"relative_position"}
    assert set(metrics["by_language"]) == {"thai"}


def test_duplicate_or_malformed_rows_fail_loud() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_results([make_row("qa_0000000000000001"), make_row("qa_0000000000000001")], bootstrap_samples=10)
    bad = make_row("qa_0000000000000002")
    bad["correct"] = "yes"
    with pytest.raises(ValueError, match="non-boolean correct"):
        aggregate_results([bad], bootstrap_samples=10)
    del bad["gold_symbolic"]
    with pytest.raises(ValueError, match="missing required key"):
        aggregate_results([bad], bootstrap_samples=10)
    with pytest.raises(ValueError, match="no evaluation rows"):
        aggregate_results([])


def test_bootstrap_ci_is_seeded_brackets_accuracy_and_order_independent() -> None:
    labels = [True] * 8 + [False] * 2
    first = bootstrap_accuracy_ci(labels, seed=7, samples=400)
    assert first == bootstrap_accuracy_ci(labels, seed=7, samples=400)
    assert 0.0 <= first[0] <= 0.8 <= first[1] <= 1.0
    assert bootstrap_accuracy_ci([True] * 5, seed=7, samples=100) == (1.0, 1.0)

    rows = _six_rows()
    forward = aggregate_results(rows, seed=3, bootstrap_samples=300)["overall"]["accuracy_ci95"]
    backward = aggregate_results(list(reversed(rows)), seed=3, bootstrap_samples=300)["overall"]["accuracy_ci95"]
    assert forward == backward
    assert aggregate_results(rows, seed=0, bootstrap_samples=100)["overall"]["bootstrap"] == {
        "samples": 100,
        "seed": 0,
        "alpha": 0.05,
    }


def test_relation_family_and_language_classification_cases() -> None:
    left = "(relation left_of (ref o1) (ref o2))"
    assert relation_family("relative_position", left) == "relative_position:direction"
    assert relation_family("spatial_counting", "(count (filter label cup (ref o1)))") == "spatial_counting:counting"
    assert relation_family("multi_hop", "(and (exists (ref o1)) (exists (ref o2)))") == "multi_hop:existence"
    assert relation_family("depth_order", "(depth_order (ref o1) (ref o2))") == "depth_order:depth"
    assert relation_family("comparison", "(compare_area (ref o1) (ref o2))") == "comparison:size"
    assert relation_family("comparison", None) == "comparison:size"
    assert relation_family("logical_composition", "(program (and true false))") == "logical_composition"
    assert classify_language("ทางซ้าย") == "thai"
    assert classify_language("left ทางซ้าย") == "mixed"
    assert classify_language("left") == "latin"
    assert classify_language("๓") == "thai"
    assert classify_language("3") == "neutral"
    assert classify_language("   ") == "empty"


def test_text_only_shortcut_delta_and_answer_prior() -> None:
    rows = _six_rows()
    text_only = [{**row, "correct": index == 0} for index, row in enumerate(rows)]
    train_rows = [
        {"gold_symbolic": {"type": "boolean", "value": True}, "gold_answer_text": "ใช่"},
        {"gold_symbolic": {"type": "boolean", "value": True}, "gold_answer_text": "ใช่"},
        {"gold_symbolic": {"type": "count", "value": 4}, "gold_answer_text": "สี่"},
        {"gold_symbolic": {"type": "boolean", "value": False}, "gold_answer_text": "ไม่ใช่"},
    ]
    metrics = aggregate_results(rows, text_only_rows=text_only, train_rows=train_rows, bootstrap_samples=100)
    baselines = metrics["baselines"]
    assert baselines["text_only_accuracy"] == pytest.approx(1 / 6)
    assert baselines["text_only_shortcut_delta"] == pytest.approx(0.5 - 1 / 6)
    assert baselines["text_only_num_rows"] == 6
    assert baselines["answer_prior"]["answer"] == "ใช่"
    assert baselines["answer_prior"]["train_rows"] == 4
    assert baselines["answer_prior"]["accuracy"] == pytest.approx(3 / 6)


def test_text_only_rows_must_overlap_the_scored_rows() -> None:
    with pytest.raises(ValueError, match="share no qa_id"):
        aggregate_results(
            [make_row("qa_0000000000000001")],
            text_only_rows=[make_row("qa_00000000000000ff")],
            bootstrap_samples=10,
        )


# ------------------------------------------------------------------------------------------------------------
# Eval config
# ------------------------------------------------------------------------------------------------------------


def test_default_eval_config_loads_and_hashes_deterministically() -> None:
    config = load_eval_config(EVAL_CONFIG_PATH)
    assert config.system_prompt.strip()
    assert "<answer>" in config.system_prompt
    assert config.temperature == 0.0
    assert config.bootstrap_samples >= 100
    assert config.group_by == GROUP_BY_CHOICES
    assert config.text_only is False
    assert config.extraction_mode == "both"
    assert config.accuracy_modes == ("strict", "lenient")
    assert config.extraction_lenient["fallbacks_compliant"] is True
    assert config.extraction_lenient["require_single"] is False
    assert len(config.sha256) == 16
    assert load_eval_config(EVAL_CONFIG_PATH).sha256 == config.sha256
    changed = with_overrides(config, temperature=0.7)
    assert changed.temperature == 0.7
    assert changed.sha256 != config.sha256
    assert with_overrides(config, extraction_mode="strict").accuracy_modes == ("strict",)
    assert with_overrides(config, extraction_mode="lenient").accuracy_modes == ("lenient",)


def test_eval_config_rejects_unknown_keys_and_bad_values(tmp_path: Path) -> None:
    base = EVAL_CONFIG_PATH.read_text(encoding="utf-8")
    unknown = tmp_path / "unknown.yaml"
    unknown.write_text(base + "\nunexpected: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown key"):
        load_eval_config(unknown)
    bad_type = tmp_path / "bad_type.yaml"
    bad_type.write_text(base.replace("max_tokens: 1024", "max_tokens: many"), encoding="utf-8")
    with pytest.raises(ValueError, match="max_tokens"):
        load_eval_config(bad_type)
    bad_group = tmp_path / "bad_group.yaml"
    bad_group.write_text(base.replace("language, answer_type]", "language, nonsense]"), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown slice"):
        load_eval_config(bad_group)
    bad_mode = tmp_path / "bad_mode.yaml"
    bad_mode.write_text(base.replace("mode: both", "mode: sideways"), encoding="utf-8")
    with pytest.raises(ValueError, match="must be one of"):
        load_eval_config(bad_mode)
    bad_extraction = tmp_path / "bad_extraction.yaml"
    bad_extraction.write_text(
        base.replace("fallbacks_compliant: true", "fallbacks_compliant: true\n    nope: 1"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="unknown key"):
        load_eval_config(bad_extraction)


# ------------------------------------------------------------------------------------------------------------
# Run record
# ------------------------------------------------------------------------------------------------------------


def _run_record_fields() -> dict[str, Any]:
    return {
        "dataset_version": "ds/1.0",
        "dataset_manifest_path": "manifest.json",
        "eval_data_version": "eval-abc123",
        "split": "test",
        "seed": 0,
        "model_id": "whitecircle/model-base",
        "model_revision": "main",
        "served_model_name": "served-base",
        "base_url": "http://localhost:8000/v1",
        "prompt_version": "eval_system_th/1",
        "config_hash": "0123456789abcdef",
        "code_version": "eval-code/feedface",
        "started_at": "2026-12-09T00:00:00Z",
        "finished_at": "2026-12-09T00:10:00Z",
        "metrics": {"overall": {"accuracy": 0.5}},
        "notes": ["mode: online"],
    }


def test_run_record_round_trips_all_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("HOSTNAME", "SLURM_JOB_ID", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "NCCL_SOCKET_IFNAME"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOSTNAME", "eval-host")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    out = tmp_path / "run_record.json"
    record = write_run_record(out, **_run_record_fields())
    written = json.loads(out.read_text(encoding="utf-8"))
    assert written == record
    assert record["schema_version"] == "eval_run/1.0"
    assert record["model"]["id"] == "whitecircle/model-base"
    assert record["server"]["base_url"] == "http://localhost:8000/v1"
    assert record["metrics"] == {"overall": {"accuracy": 0.5}}
    assert record["environment"] == {"HOSTNAME": "eval-host", "CUDA_VISIBLE_DEVICES": "0,1"}
    assert record["training_metrics"] is None
    with pytest.raises(RunRecordError, match="model_id"):
        write_run_record(tmp_path / "bad.json", **{**_run_record_fields(), "model_id": ""})
    with pytest.raises(RunRecordError, match="ISO-8601"):
        write_run_record(tmp_path / "bad_time.json", **{**_run_record_fields(), "started_at": "yesterday"})


def test_run_record_includes_training_metrics(tmp_path: Path) -> None:
    fields = _run_record_fields()
    record = write_run_record(
        tmp_path / "run_record.json",
        **{**fields, "training_metrics": {"global_step": 10, "loss": 0.5}},
    )
    assert record["training_metrics"] == {"global_step": 10, "loss": 0.5}


def _trainer_state() -> dict[str, Any]:
    return {
        "global_step": 120,
        "epoch": 1.5,
        "max_steps": 200,
        "log_history": [
            {"loss": 1.2, "learning_rate": 0.0001, "step": 100},
            {"eval_loss": 0.95, "eval_accuracy": 0.5, "step": 100},
            {"loss": 0.8, "learning_rate": 0.00005, "step": 120},
            {"eval_loss": 0.7, "eval_accuracy": 0.6, "step": 120},
        ],
    }


def test_read_training_metrics_extracts_the_curve(tmp_path: Path) -> None:
    path = tmp_path / "trainer_state.json"
    path.write_text(json.dumps(_trainer_state()), encoding="utf-8")
    metrics = read_training_metrics(path)
    assert metrics["global_step"] == 120
    assert metrics["epoch"] == 1.5
    assert metrics["max_steps"] == 200
    assert metrics["log_entries"] == 4
    assert metrics["loss"] == 0.8
    assert metrics["eval_loss"] == 0.7
    assert metrics["best_eval_loss"] == 0.7
    assert metrics["learning_rate"] == 0.00005
    assert metrics["eval_metrics"] == {"eval_loss": 0.7, "eval_accuracy": 0.6}


def test_malformed_trainer_state_fails_loud(tmp_path: Path) -> None:
    invalid = tmp_path / "trainer_state.json"
    invalid.write_text("{not json", encoding="utf-8")
    with pytest.raises(RunRecordError, match="not valid JSON"):
        read_training_metrics(invalid)
    wrong_history = tmp_path / "wrong_history.json"
    wrong_history.write_text(json.dumps({"log_history": "nope"}), encoding="utf-8")
    with pytest.raises(RunRecordError, match="log_history"):
        read_training_metrics(wrong_history)
    missing = tmp_path / "missing.json"
    with pytest.raises(RunRecordError, match="not found"):
        read_training_metrics(missing)


# ------------------------------------------------------------------------------------------------------------
# Runner: request building
# ------------------------------------------------------------------------------------------------------------


def test_build_messages_puts_image_first_then_thai_question() -> None:
    messages = build_messages("ถ้วยอยู่ที่ไหน", "data:image/png;base64,AAAA", "ตอบเป็นภาษาไทย")
    assert messages[0] == {"role": "system", "content": "ตอบเป็นภาษาไทย"}
    content = messages[1]["content"]
    assert content[0] == {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    assert content[1] == {"type": "text", "text": "ถ้วยอยู่ที่ไหน"}
    text_only = build_messages("ถ้วยอยู่ที่ไหน", None, "ตอบเป็นภาษาไทย")
    assert [part["type"] for part in text_only[1]["content"]] == ["text"]


def test_build_request_body_sends_seed_only_when_set() -> None:
    messages = build_messages("q", None, "s")
    body = build_request_body("m", messages, temperature=0.0, max_tokens=32, top_p=1.0, seed=None)
    assert body == {
        "model": "m",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 32,
        "top_p": 1.0,
        "stream": False,
    }
    assert build_request_body("m", messages, temperature=0.0, max_tokens=32, top_p=1.0, seed=11)["seed"] == 11


def test_image_data_url_encodes_the_file(tmp_path: Path) -> None:
    image_path = tmp_path / "scene.png"
    payload = b"\x89PNG\r\n\x1a\nfake-image-bytes"
    image_path.write_bytes(payload)
    url = image_data_url(image_path)
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == payload
    with pytest.raises(ValueError, match="MIME"):
        image_data_url(tmp_path / "scene.unknown")


class _FakeResponse:
    def __init__(self, payload: str) -> None:
        self._payload = payload.encode("utf-8")

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _chat_payload(content: str) -> str:
    return json.dumps({"choices": [{"message": {"role": "assistant", "content": content}}]})


def test_model_client_posts_an_openai_compatible_request(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: list[urllib.request.Request] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float | None = None) -> _FakeResponse:
        captured.append(request)
        return _FakeResponse(_chat_payload("ใช่"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setenv("EVAL_TEST_KEY", "secret-token")
    client = OpenAICompatibleVisionModel(
        "http://host:8000/v1/",
        "served-model",
        api_key_env="EVAL_TEST_KEY",
        temperature=0.0,
        top_p=1.0,
        max_tokens=64,
        max_retries=1,
    )
    assert client.chat("คำถาม", system_prompt="sys", image_url="data:image/png;base64,AA", seed=3) == "ใช่"
    request = captured[0]
    assert request.full_url == "http://host:8000/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer secret-token"
    body = json.loads(request.data)
    assert body["model"] == "served-model"
    assert body["seed"] == 3
    assert body["temperature"] == 0.0
    assert body["max_tokens"] == 64
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][1]["content"][0]["type"] == "image_url"


def test_model_client_retries_5xx_with_exponential_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[urllib.request.Request] = []
    sleeps: list[float] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float | None = None) -> _FakeResponse:
        calls.append(request)
        if len(calls) == 1:
            raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, io.BytesIO(b"overloaded"))
        return _FakeResponse(_chat_payload("ok"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("time.sleep", sleeps.append)
    client = OpenAICompatibleVisionModel("http://host:8000/v1", "m", max_retries=2, backoff_initial=0.5)
    assert client.complete([{"role": "user", "content": "q"}], seed=None) == "ok"
    assert len(calls) == 2
    assert sleeps == [0.5]


def test_model_client_raises_on_non_retryable_status(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[urllib.request.Request] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float | None = None) -> _FakeResponse:
        calls.append(request)
        raise urllib.error.HTTPError(request.full_url, 401, "unauthorized", {}, io.BytesIO(b"bad key"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OpenAICompatibleVisionModel("http://host:8000/v1", "m", max_retries=3)
    with pytest.raises(ModelRequestError, match="HTTP 401"):
        client.complete([{"role": "user", "content": "q"}])
    assert len(calls) == 1


def test_model_client_reports_exhausted_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(request: urllib.request.Request, timeout: float | None = None) -> _FakeResponse:
        raise urllib.error.HTTPError(request.full_url, 500, "boom", {}, io.BytesIO(b"boom"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    client = OpenAICompatibleVisionModel("http://host:8000/v1", "m", max_retries=1)
    with pytest.raises(ModelRequestError, match="after 2 attempts"):
        client.complete([{"role": "user", "content": "q"}])


# ------------------------------------------------------------------------------------------------------------
# Runner: evaluate_model with a fake server
# ------------------------------------------------------------------------------------------------------------


class _ModeModel:
    """A stand-in for the served model whose answer depends on whether the image is attached."""

    def __init__(self, image_answers: dict[str, str], text_only_answers: dict[str, str]) -> None:
        self.image_answers = image_answers
        self.text_only_answers = text_only_answers
        self.calls: list[tuple[str, str | None, int | None]] = []

    def chat(
        self, question_th: str, *, system_prompt: str, image_url: str | None = None, seed: int | None = None
    ) -> str:
        self.calls.append((question_th, image_url, seed))
        source = self.text_only_answers if image_url is None else self.image_answers
        return source[question_th]


class _ExplodingModel:
    def __init__(self) -> None:
        self.calls = 0

    def chat(
        self, question_th: str, *, system_prompt: str, image_url: str | None = None, seed: int | None = None
    ) -> str:
        self.calls += 1
        raise AssertionError(f"unexpected request for {question_th}")


def _fake_scorer(qa: Any, completion: str) -> dict[str, Any]:
    predicted = completion.strip()
    return {
        "qa_id": qa.qa_id,
        "image_id": qa.image_id,
        "domain": qa.domain.value,
        "difficulty": qa.difficulty.band.value,
        "task_type": qa.task_type.value,
        "program": qa.program,
        "answer_type": qa.answer_symbolic.type.value,
        "gold_symbolic": qa.answer_symbolic.to_dict(),
        "gold_answer_text": qa.answer_th,
        "predicted_text": predicted,
        "correct": predicted == qa.answer_th,
        "compliant": bool(predicted),
        "parseable": bool(predicted),
        "thai_consistent": True,
        "language": classify_language(predicted),
    }


def _runner_fixtures(tmp_path: Path) -> tuple[list[QARecord], dict[str, ImageRecord], Path]:
    data_root = tmp_path / "data"
    image_record = support.make_image_record()
    storage = data_root / image_record.content.storage_path
    storage.parent.mkdir(parents=True, exist_ok=True)
    storage.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")
    assert resolve_image_path(image_record, data_root) == storage
    qa_records = [
        make_qa(qa_id=f"qa_{index:016x}", question_th=f"คำถามข้อ {index}", answer_th="ใช่") for index in range(1, 5)
    ]
    return qa_records, {image_record.image_id: image_record}, data_root


def test_evaluate_model_writes_predictions_per_row_and_shortcut_delta(tmp_path: Path) -> None:
    qa_records, images, data_root = _runner_fixtures(tmp_path)
    image_answers = {record.question_th: "ใช่" if index % 2 else "ไม่ใช่" for index, record in enumerate(qa_records)}
    text_only_answers = {record.question_th: "ไม่ใช่" for record in qa_records}
    model = _ModeModel(image_answers, text_only_answers)
    output = tmp_path / "run"
    config = with_overrides(load_eval_config(EVAL_CONFIG_PATH), text_only=False, text_only_baseline=True)

    metrics = evaluate_model(
        model,
        qa_records=qa_records,
        images=images,
        data_root=data_root,
        split="test",
        output_dir=output,
        config=config,
        scorer=_fake_scorer,
        seed=4,
        text_only_baseline=True,
    )

    assert (output / "predictions.jsonl").is_file()
    assert (output / "per_row.jsonl").is_file()
    assert (output / "predictions_text_only.jsonl").is_file()
    assert (output / "per_row_text_only.jsonl").is_file()
    predictions = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
    assert [row["qa_id"] for row in predictions] == [record.qa_id for record in qa_records]
    assert predictions[0]["text_only"] is False
    assert predictions[0]["completion"] == image_answers[qa_records[0].question_th]
    assert metrics["overall"]["accuracy"] == pytest.approx(2 / 4)
    assert metrics["baselines"]["text_only_accuracy"] == 0.0
    assert metrics["baselines"]["text_only_shortcut_delta"] == pytest.approx(0.5)
    # four image requests, then four text-only requests, all with the run seed
    assert [call[1] is None for call in model.calls] == [False] * 4 + [True] * 4
    assert {call[2] for call in model.calls} == {4}
    assert any("data:image/jpeg;base64," in str(call[1]) for call in model.calls[:4])


def test_evaluate_model_limit_and_text_only_modes(tmp_path: Path) -> None:
    qa_records, _images, _data_root = _runner_fixtures(tmp_path)
    model = _ModeModel(
        {record.question_th: "ใช่" for record in qa_records},
        {record.question_th: "ใช่" for record in qa_records},
    )
    config = load_eval_config(EVAL_CONFIG_PATH)
    metrics = evaluate_model(
        model,
        qa_records=qa_records,
        images={},
        data_root=tmp_path,
        split="test",
        output_dir=tmp_path / "text-run",
        config=config,
        scorer=_fake_scorer,
        text_only=True,
        limit=2,
    )
    assert metrics["overall"]["num_rows"] == 2
    assert len(model.calls) == 2
    assert all(call[1] is None for call in model.calls)


def test_evaluate_model_resume_skips_saved_questions(tmp_path: Path) -> None:
    qa_records, images, data_root = _runner_fixtures(tmp_path)
    output = tmp_path / "resume-run"
    config = load_eval_config(EVAL_CONFIG_PATH)
    answers = {record.question_th: "ใช่" for record in qa_records}
    first_model = _ModeModel(answers, answers)
    first = evaluate_model(
        first_model,
        qa_records=qa_records,
        images=images,
        data_root=data_root,
        split="test",
        output_dir=output,
        config=config,
        scorer=_fake_scorer,
        seed=0,
    )
    assert first["overall"]["accuracy"] == 1.0
    assert len(first_model.calls) == 4
    saved = (output / "predictions.jsonl").read_text(encoding="utf-8")

    exploding = _ExplodingModel()
    resumed = evaluate_model(
        exploding,
        qa_records=qa_records,
        images=images,
        data_root=data_root,
        split="test",
        output_dir=output,
        config=config,
        scorer=_fake_scorer,
        resume=True,
    )
    assert exploding.calls == 0
    assert resumed["overall"]["accuracy"] == first["overall"]["accuracy"]
    assert (output / "predictions.jsonl").read_text(encoding="utf-8") == saved


def test_evaluate_model_resume_rejects_predictions_from_another_selection(tmp_path: Path) -> None:
    qa_records, images, data_root = _runner_fixtures(tmp_path)
    output = tmp_path / "stale-run"
    output.mkdir()
    stale = {"qa_id": "qa_" + "f" * 16, "completion": "ใช่", "sample_index": 0, "split": "test", "text_only": False}
    (output / "predictions.jsonl").write_text(json.dumps(stale) + "\n", encoding="utf-8")
    with pytest.raises(ResumeError, match="outside the current selection"):
        evaluate_model(
            _ExplodingModel(),
            qa_records=qa_records,
            images=images,
            data_root=data_root,
            split="test",
            output_dir=output,
            config=load_eval_config(EVAL_CONFIG_PATH),
            scorer=_fake_scorer,
            resume=True,
        )


def test_evaluate_model_fails_loud_on_a_missing_image(tmp_path: Path) -> None:
    qa_records, _, _ = _runner_fixtures(tmp_path)
    images = {support.make_image_record().image_id: support.make_image_record()}
    with pytest.raises(FileNotFoundError, match="not on disk"):
        evaluate_model(
            _ModeModel({}, {}),
            qa_records=qa_records,
            images=images,
            data_root=tmp_path / "nowhere",
            split="test",
            output_dir=tmp_path / "missing-run",
            config=load_eval_config(EVAL_CONFIG_PATH),
            scorer=_fake_scorer,
        )


def test_evaluate_model_rejects_text_only_and_baseline_together(tmp_path: Path) -> None:
    qa_records, images, data_root = _runner_fixtures(tmp_path)
    with pytest.raises(ValueError, match="mutually exclusive"):
        evaluate_model(
            _ModeModel({}, {}),
            qa_records=qa_records,
            images=images,
            data_root=data_root,
            split="test",
            output_dir=tmp_path / "bad-run",
            config=load_eval_config(EVAL_CONFIG_PATH),
            scorer=_fake_scorer,
            text_only=True,
            text_only_baseline=True,
        )


# ------------------------------------------------------------------------------------------------------------
# Offline scoring against the real reward modules
# ------------------------------------------------------------------------------------------------------------


def _offline_qa(tmp_path: Path) -> tuple[Path, Path, list[QARecord]]:
    """Five scored test rows plus a three-row train split that supplies the answer prior."""
    test_records = [
        make_qa(qa_id=f"qa_{index:016x}", question_th=f"ถ้วยอยู่ทางซ้ายของจานหรือไม่ ข้อ {index}") for index in range(1, 6)
    ]
    test_records[1] = make_qa(
        qa_id=test_records[1].qa_id,
        question_th=test_records[1].question_th,
        answer=SymbolicAnswer(type=AnswerType.BOOLEAN, value=False),
        answer_th="ไม่ใช่",
    )
    test_records[4] = make_qa(
        qa_id=test_records[4].qa_id,
        question_th=test_records[4].question_th,
        answer=SymbolicAnswer(type=AnswerType.DIRECTION, value=Direction.LEFT),
        answer_th="ทางซ้าย",
    )
    ordered = make_qa(
        qa_id=f"qa_{6:016x}",
        question_th="วัตถุใดอยู่ใกล้กล้องมากกว่ากัน ข้อ 6",
        answer=SymbolicAnswer(type=AnswerType.ORDERED, value=["o2", "o1"]),
        answer_th="ถ้วย, โต๊ะ",
        task_type=TaskType.DEPTH_ORDER,
        program="(depth_order (ref o1) (ref o2))",
    )
    test_records.append(dataclasses.replace(ordered, symbolic_surfaces={"o2": ["ถ้วย"], "o1": ["โต๊ะ"]}))
    train_records = [
        make_qa(qa_id=f"qa_{1000 + index:016x}", split="train", question_th=f"คำถามฝึกข้อ {index}") for index in range(3)
    ]
    qa_path = tmp_path / "qa.jsonl"
    write_jsonl(qa_path, [*test_records, *train_records])
    images_path = tmp_path / "images.jsonl"
    write_jsonl(images_path, [support.make_image_record()])
    return qa_path, images_path, test_records


def _write_predictions(path: Path, completions: dict[str, str], *, sample_index: int = 0) -> None:
    rows = [
        {"qa_id": qa_id, "completion": completion, "sample_index": sample_index}
        for qa_id, completion in completions.items()
    ]
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _offline_completions(qa_records: list[QARecord]) -> dict[str, str]:
    thai_reasoning = "ถ้วยอยู่ทางซ้ายของจานในภาพนี้"
    return {
        qa_records[0].qa_id: f"{thai_reasoning} <answer>ใช่</answer>",
        qa_records[1].qa_id: "The cup is on the left of the plate. <answer>ใช่</answer>",
        qa_records[2].qa_id: "คำตอบ: ใช่",
        qa_records[3].qa_id: "ไม่แน่ใจ",
        qa_records[4].qa_id: f"{thai_reasoning} <answer>left ทางซ้าย</answer>",
        qa_records[5].qa_id: f"{thai_reasoning} <answer>ถ้วย, โต๊ะ</answer>",
    }


def test_offline_scorer_extracts_normalizes_and_grades_thai(tmp_path: Path) -> None:
    qa_path, _, qa_records = _offline_qa(tmp_path)
    qa_by_id = load_qa_records(qa_path)
    predictions_path = tmp_path / "predictions.jsonl"
    _write_predictions(predictions_path, _offline_completions(qa_records))
    completions = load_completions(predictions_path)
    scorer = CompletionScorer.from_config(load_eval_config(EVAL_CONFIG_PATH))
    rows = score_predictions(qa_by_id=qa_by_id, completions=completions, split="test", scorer=scorer)

    assert [row["qa_id"] for row in rows] == sorted(record.qa_id for record in qa_records)
    by_id = {row["qa_id"]: row for row in rows}
    assert by_id[qa_records[0].qa_id]["correct"] is True
    assert by_id[qa_records[0].qa_id]["compliant"] is True
    assert by_id[qa_records[0].qa_id]["thai_consistent"] is True
    assert by_id[qa_records[1].qa_id]["correct"] is False
    assert by_id[qa_records[1].qa_id]["compliant"] is True
    # A Thai prefix fallback is scored but reported as non-compliant, so the joint rate keeps the gap.
    assert by_id[qa_records[2].qa_id]["correct"] is True
    assert by_id[qa_records[2].qa_id]["compliant"] is False
    assert by_id[qa_records[3].qa_id]["predicted_text"] == ""
    assert by_id[qa_records[3].qa_id]["parseable"] is False
    assert by_id[qa_records[3].qa_id]["compliant"] is False
    assert by_id[qa_records[3].qa_id]["correct_lenient"] is False
    assert by_id[qa_records[3].qa_id]["parseable_lenient"] is False
    # A mixed Thai/Latin surface is extracted and compliant but normalizes to no answer.
    assert by_id[qa_records[4].qa_id]["predicted_text"] == "left ทางซ้าย"
    assert by_id[qa_records[4].qa_id]["compliant"] is True
    assert by_id[qa_records[4].qa_id]["parseable"] is False
    assert by_id[qa_records[4].qa_id]["language"] == "mixed"
    # The lenient surface match recovers the Thai direction from the mixed surface.
    assert by_id[qa_records[4].qa_id]["correct_lenient"] is True
    assert by_id[qa_records[4].qa_id]["predicted_text_lenient"] == "ทางซ้าย"
    # An ORDERED gold holds object ids; symbolic_surfaces translate the Thai prediction back.
    assert by_id[qa_records[5].qa_id]["answer_type"] == "ordered"
    assert by_id[qa_records[5].qa_id]["correct"] is True
    assert by_id[qa_records[5].qa_id]["parseable"] is True
    assert by_id[qa_records[5].qa_id]["compliant"] is True

    metrics = aggregate_results(
        rows,
        seed=0,
        bootstrap_samples=100,
        train_rows=train_gold_rows(qa_by_id),
        text_only_rows=[
            {**row, "correct": index == 0, "correct_lenient": index == 0} for index, row in enumerate(rows)
        ],
    )
    overall = metrics["overall"]
    assert metrics["accuracy_modes"] == ["strict", "lenient"]
    assert overall["num_rows"] == 6
    assert overall["accuracy"] == pytest.approx(0.5)
    assert overall["accuracy_strict"] == pytest.approx(0.5)
    assert overall["accuracy_lenient"] == pytest.approx(4 / 6)
    assert overall["compliance_rate"] == pytest.approx(4 / 6)
    assert overall["final_answer_compliance_rate"] == pytest.approx(4 / 6)
    assert overall["thai_language_consistency_rate"] == pytest.approx(5 / 6)
    assert overall["joint_accuracy_and_compliance"] == pytest.approx(2 / 6)
    assert overall["joint_accuracy_lenient_and_compliance"] == pytest.approx(3 / 6)
    assert overall["unparseable_answers"] == 2
    assert overall["unparseable_answers_lenient"] == 1
    assert metrics["by_answer_type"]["ordered"]["num_rows"] == 1
    assert metrics["by_answer_type"]["ordered"]["accuracy"] == 1.0
    assert metrics["by_answer_type"]["ordered"]["accuracy_lenient"] == 1.0
    assert metrics["by_language"]["thai"]["num_rows"] == 4
    assert metrics["by_language"]["mixed"]["num_rows"] == 1
    assert metrics["by_language"]["mixed"]["accuracy_lenient"] == 1.0
    assert metrics["baselines"]["text_only_accuracy"] == pytest.approx(1 / 6)
    assert metrics["baselines"]["text_only_shortcut_delta"] == pytest.approx(0.5 - 1 / 6)
    assert metrics["baselines"]["text_only_accuracy_lenient"] == pytest.approx(1 / 6)
    assert metrics["baselines"]["text_only_shortcut_delta_lenient"] == pytest.approx(4 / 6 - 1 / 6)
    assert metrics["baselines"]["answer_prior"]["answer"] == "ใช่"
    assert metrics["baselines"]["answer_prior"]["train_rows"] == 3
    assert metrics["baselines"]["answer_prior"]["accuracy"] == pytest.approx(3 / 6)


def test_ordered_answers_match_through_symbolic_surfaces() -> None:
    ordered = dataclasses.replace(
        make_qa(
            qa_id="qa_00000000000000aa",
            answer=SymbolicAnswer(type=AnswerType.ORDERED, value=["o2", "o1"]),
            answer_th="ถ้วย, โต๊ะ",
            task_type=TaskType.DEPTH_ORDER,
            program="(depth_order (ref o1) (ref o2))",
        ),
        symbolic_surfaces={"o2": ["ถ้วย"], "o1": ["โต๊ะ"]},
    )
    scorer = CompletionScorer.from_config(load_eval_config(EVAL_CONFIG_PATH))
    correct = scorer(ordered, "ถ้วยใกล้กว่าโต๊ะ <answer>ถ้วย, โต๊ะ</answer>")
    reversed_order = scorer(ordered, "<answer>โต๊ะ, ถ้วย</answer>")
    assert correct["correct"] is True and correct["parseable"] is True
    assert correct["correct_lenient"] is True and correct["parseable_lenient"] is True
    assert reversed_order["correct"] is False and reversed_order["parseable"] is True
    assert reversed_order["correct_lenient"] is False and reversed_order["parseable_lenient"] is True

    # A SET answer is order-insensitive under both policies and still uses surfaces.
    as_set = dataclasses.replace(
        make_qa(
            qa_id="qa_00000000000000ab",
            answer=SymbolicAnswer(type=AnswerType.SET, value=["o1", "o2"]),
            answer_th="ถ้วย, โต๊ะ",
            task_type=TaskType.CONTAINMENT,
            program="(relation contains (ref o1) (ref o2))",
        ),
        symbolic_surfaces={"o1": ["ถ้วย"], "o2": ["โต๊ะ"]},
    )
    set_row = scorer(as_set, "ในถ้วยมีของ <answer>โต๊ะ, ถ้วย</answer>")
    assert set_row["correct"] is True and set_row["correct_lenient"] is True


def test_prediction_loading_rejects_bad_files_and_selects_a_sample(tmp_path: Path) -> None:
    qa_path, _, qa_records = _offline_qa(tmp_path)
    duplicate = tmp_path / "duplicate.jsonl"
    qa_id = qa_records[0].qa_id
    duplicate.write_text(
        json.dumps({"qa_id": qa_id, "completion": "a", "sample_index": 0})
        + "\n"
        + json.dumps({"qa_id": qa_id, "completion": "b", "sample_index": 0})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="repeats"):
        read_predictions(duplicate)

    multi = tmp_path / "multi.jsonl"
    multi.write_text(
        "".join(
            json.dumps({"qa_id": record.qa_id, "completion": f"sample-{sample}", "sample_index": sample}) + "\n"
            for record in qa_records
            for sample in (0, 1)
        ),
        encoding="utf-8",
    )
    assert load_completions(multi, sample_index=1) == {record.qa_id: "sample-1" for record in qa_records}
    sparse = tmp_path / "sparse.jsonl"
    _write_predictions(sparse, {qa_records[0].qa_id: "only zero"})
    with pytest.raises(ValueError, match="sample_index 1"):
        load_completions(sparse, sample_index=1)

    qa_by_id = load_qa_records(qa_path)
    scorer = CompletionScorer.from_config(load_eval_config(EVAL_CONFIG_PATH))
    with pytest.raises(ValueError, match="absent from the QA file"):
        score_predictions(
            qa_by_id=qa_by_id,
            completions={record.qa_id: "ใช่" for record in qa_records} | {"qa_" + "f" * 16: "ใช่"},
            split="test",
            scorer=scorer,
        )
    with pytest.raises(ValueError, match="missing"):
        score_predictions(qa_by_id=qa_by_id, completions={qa_records[0].qa_id: "ใช่"}, split="test", scorer=scorer)
    train_record = make_qa(qa_id="qa_" + "f" * 16, split="train")
    with pytest.raises(ValueError, match="outside split"):
        score_predictions(
            qa_by_id={**qa_by_id, train_record.qa_id: train_record},
            completions={record.qa_id: "ใช่" for record in qa_records} | {train_record.qa_id: "ใช่"},
            split="test",
            scorer=scorer,
        )
    with pytest.raises(ValueError, match="image file is missing"):
        check_images(qa_by_id, {}, "test")


# ------------------------------------------------------------------------------------------------------------
# One-command CLI
# ------------------------------------------------------------------------------------------------------------


def _cli_args(qa_path: Path, images_path: Path, predictions: Path, output: Path, *extra: str) -> list[str]:
    return [
        "--model",
        "whitecircle/unit-test-base",
        "--qa",
        str(qa_path),
        "--images",
        str(images_path),
        "--split",
        "test",
        "--seed",
        "0",
        "--predictions",
        str(predictions),
        "--output-dir",
        str(output),
        *extra,
    ]


def test_cli_offline_writes_metrics_predictions_and_run_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts.evaluate import main

    qa_path, images_path, qa_records = _offline_qa(tmp_path)
    predictions_path = tmp_path / "predictions.jsonl"
    _write_predictions(predictions_path, _offline_completions(qa_records))
    text_only_path = tmp_path / "text_only.jsonl"
    _write_predictions(
        text_only_path,
        {
            qa_records[0].qa_id: "<answer>ใช่</answer>",
            qa_records[1].qa_id: "ไม่แน่ใจ",
            qa_records[2].qa_id: "<answer>ไม่ใช่</answer>",
            qa_records[3].qa_id: "ไม่แน่ใจ",
            qa_records[4].qa_id: "ไม่แน่ใจ",
            qa_records[5].qa_id: "ไม่แน่ใจ",
        },
    )
    training_state = tmp_path / "trainer_state.json"
    training_state.write_text(json.dumps(_trainer_state()), encoding="utf-8")
    output = tmp_path / "run"
    exit_code = main(
        _cli_args(
            qa_path,
            images_path,
            predictions_path,
            output,
            "--text-only-predictions",
            str(text_only_path),
            "--training-state",
            str(training_state),
        )
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "accuracy_strict=0.5000 accuracy_lenient=0.6667" in stdout
    assert "compliance_rate=0.6667" in stdout
    assert "delta_strict=0.3333" in stdout
    assert "delta_lenient=0.5000" in stdout

    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["overall"]["accuracy"] == pytest.approx(0.5)
    assert metrics["overall"]["accuracy_strict"] == pytest.approx(0.5)
    assert metrics["overall"]["accuracy_lenient"] == pytest.approx(4 / 6)
    assert metrics["baselines"]["text_only_shortcut_delta"] == pytest.approx(0.5 - 1 / 6)
    assert metrics["baselines"]["text_only_shortcut_delta_lenient"] == pytest.approx(0.5)
    assert len((output / "per_row.jsonl").read_text(encoding="utf-8").splitlines()) == 6
    assert len((output / "predictions.jsonl").read_text(encoding="utf-8").splitlines()) == 6
    run_record = json.loads((output / "run_record.json").read_text(encoding="utf-8"))
    assert run_record["model"]["id"] == "whitecircle/unit-test-base"
    assert run_record["split"] == "test"
    assert run_record["seed"] == 0
    assert run_record["training_metrics"]["loss"] == 0.8
    assert run_record["metrics"] == metrics
    assert run_record["code_version"].startswith("eval-code/")
    assert len(run_record["eval_data_version"]) == 16


def test_cli_offline_honours_limit(tmp_path: Path) -> None:
    from scripts.evaluate import main

    qa_path, images_path, qa_records = _offline_qa(tmp_path)
    predictions_path = tmp_path / "predictions.jsonl"
    _write_predictions(predictions_path, _offline_completions(qa_records))
    output = tmp_path / "limited"
    assert main(_cli_args(qa_path, images_path, predictions_path, output, "--limit", "2")) == 0
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["overall"]["num_rows"] == 2


def test_cli_exits_non_zero_on_a_data_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from scripts.evaluate import main

    qa_path, images_path, qa_records = _offline_qa(tmp_path)
    predictions_path = tmp_path / "predictions.jsonl"
    _write_predictions(predictions_path, _offline_completions(qa_records) | {"qa_" + "e" * 16: "ใช่"})
    assert main(_cli_args(qa_path, images_path, predictions_path, tmp_path / "bad")) == 2
    assert "error:" in capsys.readouterr().err

    missing_server = [
        "--model",
        "m",
        "--qa",
        str(qa_path),
        "--images",
        str(images_path),
        "--output-dir",
        str(tmp_path / "no-server"),
    ]
    assert main(missing_server) == 2
    assert main([*missing_server, "--base-url", "http://localhost:1/v1", "--config", str(tmp_path / "nope.yaml")]) == 2
    assert (
        main(
            [
                "--model",
                "m",
                "--qa",
                str(tmp_path / "nope.jsonl"),
                "--predictions",
                str(predictions_path),
                "--output-dir",
                str(tmp_path / "no-qa"),
            ]
        )
        == 2
    )


def test_cli_offline_rejects_baseline_flags_without_files(tmp_path: Path) -> None:
    from scripts.evaluate import main

    qa_path, images_path, qa_records = _offline_qa(tmp_path)
    predictions_path = tmp_path / "predictions.jsonl"
    _write_predictions(predictions_path, _offline_completions(qa_records))
    args = _cli_args(qa_path, images_path, predictions_path, tmp_path / "flag-run", "--text-only-baseline")
    assert main(args) == 2


def test_cli_online_wires_the_server_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts.evaluate import main

    qa_path, images_path, _ = _offline_qa(tmp_path)
    data_root = tmp_path / "data-root"
    storage = data_root / "images" / "example.jpg"
    storage.parent.mkdir(parents=True)
    storage.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")
    requests: list[urllib.request.Request] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float | None = None) -> _FakeResponse:
        requests.append(request)
        body = json.loads(request.data)
        question = next(part["text"] for part in body["messages"][1]["content"] if part["type"] == "text")
        if "ข้อ 2" in question:
            answer = "ไม่ใช่"
        elif "ข้อ 5" in question:
            answer = "ทางซ้าย"
        elif "ข้อ 6" in question:
            answer = "ถ้วย, โต๊ะ"
        else:
            answer = "ใช่"
        reasoning = "ถ้วยอยู่ทางซ้ายของจานในภาพ"
        return _FakeResponse(_chat_payload(f"{reasoning} <answer>{answer}</answer>"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    output = tmp_path / "online-run"
    exit_code = main(
        [
            "--model",
            "whitecircle/unit-test-trained",
            "--base-url",
            "http://localhost:8000/v1",
            "--qa",
            str(qa_path),
            "--images",
            str(images_path),
            "--split",
            "test",
            "--seed",
            "0",
            "--output-dir",
            str(output),
            "--data-root",
            str(data_root),
            "--text-only-baseline",
        ]
    )
    assert exit_code == 0
    assert len(requests) == 12
    first_body = json.loads(requests[0].data)
    assert first_body["messages"][1]["content"][0]["type"] == "image_url"
    assert first_body["seed"] == 0
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["overall"]["accuracy_strict"] == 1.0
    assert metrics["overall"]["accuracy_lenient"] == 1.0
    assert metrics["baselines"]["text_only_shortcut_delta"] == pytest.approx(0.0)
    assert (output / "predictions_text_only.jsonl").is_file()
    assert "accuracy_strict=1.0000 accuracy_lenient=1.0000" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------------------
# Strict vs lenient extraction policies
# ------------------------------------------------------------------------------------------------------------


def _row_with_lenient(
    qa_id: str,
    *,
    strict_correct: bool,
    lenient_correct: bool,
    domain: str = "thai_real",
    compliant: bool = False,
) -> dict[str, Any]:
    row = make_row(qa_id, domain=domain, correct=strict_correct, compliant=compliant)
    row["correct_lenient"] = lenient_correct
    row["parseable_lenient"] = True
    return row


def test_metrics_report_strict_and_lenient_accuracy_per_group() -> None:
    rows = [
        _row_with_lenient("qa_0000000000000001", strict_correct=True, lenient_correct=True),
        _row_with_lenient("qa_0000000000000002", strict_correct=False, lenient_correct=True, compliant=True),
        _row_with_lenient("qa_0000000000000003", strict_correct=False, lenient_correct=False, domain="rendered"),
    ]
    metrics = aggregate_results(rows, bootstrap_samples=50)
    overall = metrics["overall"]
    assert metrics["accuracy_modes"] == ["strict", "lenient"]
    assert overall["accuracy_strict"] == pytest.approx(1 / 3)
    assert overall["accuracy"] == pytest.approx(1 / 3)
    assert overall["accuracy_lenient"] == pytest.approx(2 / 3)
    assert overall["compliance_rate"] == pytest.approx(1 / 3)
    assert overall["joint_accuracy_and_compliance"] == 0.0
    assert overall["joint_accuracy_lenient_and_compliance"] == pytest.approx(1 / 3)
    assert metrics["by_domain"]["thai_real"]["accuracy_strict"] == 0.5
    assert metrics["by_domain"]["thai_real"]["accuracy_lenient"] == 1.0
    assert metrics["by_domain"]["rendered"]["accuracy_lenient"] == 0.0
    assert metrics["by_domain"]["rendered"]["num_rows"] == 1
    assert overall["accuracy_ci95_lenient"] is not None


def test_accuracy_modes_mask_the_unrequested_column() -> None:
    rows = [
        _row_with_lenient("qa_0000000000000001", strict_correct=True, lenient_correct=True),
        _row_with_lenient("qa_0000000000000002", strict_correct=False, lenient_correct=True, compliant=True),
    ]
    strict_only = aggregate_results(rows, bootstrap_samples=20, accuracy_modes=("strict",))
    assert strict_only["overall"]["accuracy_strict"] == 0.5
    assert strict_only["overall"]["accuracy_lenient"] is None
    assert strict_only["overall"]["accuracy_ci95_lenient"] is None
    assert strict_only["by_domain"]["thai_real"]["accuracy_lenient"] is None
    assert strict_only["overall"]["compliance_rate"] == 0.5
    lenient_only = aggregate_results(rows, bootstrap_samples=20, accuracy_modes=("lenient",))
    assert lenient_only["overall"]["accuracy_strict"] is None
    assert lenient_only["overall"]["accuracy"] is None
    assert lenient_only["overall"]["joint_accuracy_and_compliance"] is None
    assert lenient_only["overall"]["accuracy_lenient"] == 1.0
    assert lenient_only["overall"]["joint_accuracy_lenient_and_compliance"] == 0.5
    assert lenient_only["overall"]["compliance_rate"] == 0.5
    with pytest.raises(ValueError, match="unknown accuracy mode"):
        aggregate_results(rows, bootstrap_samples=10, accuracy_modes=("loose",))


def test_lenient_recovery_gives_natural_thai_answers_credit() -> None:
    left = make_qa(
        qa_id="qa_00000000000000dd",
        answer=SymbolicAnswer(type=AnswerType.DIRECTION, value=Direction.LEFT),
        answer_th="ทางซ้าย",
    )
    config = load_eval_config(EVAL_CONFIG_PATH)
    both = CompletionScorer.from_config(config)
    strict_only = CompletionScorer.from_config(with_overrides(config, extraction_mode="strict"))

    natural = both(left, "ถ้วยอยู่ทางซ้ายของจานในภาพนี้")
    assert natural["correct"] is False
    assert natural["compliant"] is False
    assert natural["correct_lenient"] is True
    assert natural["compliant_lenient"] is False
    assert natural["predicted_text_lenient"] == "ทางซ้าย"
    assert natural["language"] == "thai"

    wrong = both(left, "ถ้วยอยู่ทางขวาของจานในภาพนี้")
    assert wrong["correct"] is False
    assert wrong["correct_lenient"] is False

    assert "correct_lenient" not in strict_only(left, "ถ้วยอยู่ทางซ้ายของจานในภาพนี้")
    rows = score_predictions(
        qa_by_id={left.qa_id: left},
        completions={left.qa_id: "ถ้วยอยู่ทางซ้ายของจานในภาพนี้"},
        split="test",
        scorer=strict_only,
    )
    metrics = aggregate_results(rows, bootstrap_samples=20)
    assert metrics["overall"]["accuracy_strict"] == 0.0
    assert metrics["overall"]["accuracy_lenient"] is None


def test_lenient_sentence_and_surface_recovery_for_boolean_count_and_label() -> None:
    scorer = CompletionScorer.from_config(load_eval_config(EVAL_CONFIG_PATH))
    boolean = make_qa(qa_id="qa_00000000000000e1")
    # An exact answer on its own line is recovered by the sentence pass.
    sentence = scorer(boolean, "ฉันเห็นถ้วยบนโต๊ะ\nใช่\n")
    assert sentence["correct"] is False and sentence["correct_lenient"] is True
    # A particle-bearing surface is recovered by the contained-surface pass.
    assert scorer(boolean, "ใช่ครับ ถ้วยอยู่บนโต๊ะ")["correct_lenient"] is True
    assert scorer(boolean, "ไม่ใช่ ถ้วยอยู่บนโต๊ะ")["correct_lenient"] is False

    count = make_qa(
        qa_id="qa_00000000000000e2",
        answer=SymbolicAnswer(type=AnswerType.COUNT, value=3),
        answer_th="สาม",
    )
    assert scorer(count, "ในภาพมีถ้วย 3 ใบ")["correct_lenient"] is True
    assert scorer(count, "ในภาพมีถ้วย ๒ ใบ")["correct_lenient"] is False
    assert scorer(count, "ในภาพมีถ้วย 13 ใบ")["correct_lenient"] is False
    assert scorer(count, "ในภาพมีถ้วยสามใบ")["correct_lenient"] is True

    label = make_qa(
        qa_id="qa_00000000000000e3",
        answer=SymbolicAnswer(type=AnswerType.LABEL, value="cup", label_th="ถ้วย"),
        answer_th="ถ้วย",
    )
    assert scorer(label, "ถ้วยอยู่ทางซ้ายของจาน")["correct_lenient"] is True
    assert scorer(label, "จานอยู่ทางซ้าย")["correct_lenient"] is False


def test_cli_extraction_flag_selects_the_reported_columns(tmp_path: Path) -> None:
    from scripts.evaluate import main

    qa_path, images_path, qa_records = _offline_qa(tmp_path)
    predictions_path = tmp_path / "predictions.jsonl"
    _write_predictions(predictions_path, _offline_completions(qa_records))
    strict_output = tmp_path / "strict-mode"
    assert main(_cli_args(qa_path, images_path, predictions_path, strict_output, "--extraction", "strict")) == 0
    strict_metrics = json.loads((strict_output / "metrics.json").read_text(encoding="utf-8"))
    assert strict_metrics["accuracy_modes"] == ["strict"]
    assert strict_metrics["overall"]["accuracy_strict"] == pytest.approx(0.5)
    assert strict_metrics["overall"]["accuracy_lenient"] is None
    strict_record = json.loads((strict_output / "run_record.json").read_text(encoding="utf-8"))
    assert any("extraction_mode: strict" in note for note in strict_record["notes"])

    lenient_output = tmp_path / "lenient-mode"
    assert main(_cli_args(qa_path, images_path, predictions_path, lenient_output, "--extraction", "lenient")) == 0
    lenient_metrics = json.loads((lenient_output / "metrics.json").read_text(encoding="utf-8"))
    assert lenient_metrics["accuracy_modes"] == ["lenient"]
    assert lenient_metrics["overall"]["accuracy_strict"] is None
    assert lenient_metrics["overall"]["accuracy_lenient"] == pytest.approx(4 / 6)
    assert lenient_metrics["overall"]["compliance_rate"] == pytest.approx(4 / 6)
