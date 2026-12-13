"""LLM synthesis client tests: provider config, retries, budgets, resume and prompts.

The transport is injected, so these tests never touch the network or a provider key
file; a fake env var stands in for the key.
"""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path

import pytest

from scripts.llm_generate import apply_reasoning, load_task_config, loaded_request_keys, pending_bundles
from tests import support
from thai_spatial.config import ConfigError
from thai_spatial.llm.client import (
    PROVIDER_BASE_URLS,
    LLMConfig,
    LLMError,
    OpenAICompatibleLLM,
)
from thai_spatial.llm.prompts import build_reasoning_request, build_verification_request
from thai_spatial.schemas import QARecord, read_jsonl


def _config(**overrides) -> LLMConfig:
    values = {
        "provider": "openrouter",
        "model": "provider/model-v1",
        "max_retries": 1,
        "backoff_base_seconds": 0.0,
        "timeout_seconds": 5.0,
    }
    values.update(overrides)
    return LLMConfig(**values)


def _response_body(text: str = "คำตอบสุดท้าย: ใช่", total_tokens: int = 42) -> bytes:
    return json.dumps(
        {
            "model": "provider/model-v1-2026",
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 22, "total_tokens": total_tokens},
        }
    ).encode()


def test_config_defaults_and_validation() -> None:
    assert _config().resolved_base_url == PROVIDER_BASE_URLS["openrouter"]
    assert _config().resolved_api_key_env == "OPENROUTER_API_KEY"
    assert _config(provider="nebius").resolved_api_key_env == "NEBIUS_API_KEY"
    with pytest.raises(ConfigError, match="unknown LLM provider"):
        _config(provider="somewhere-else")
    with pytest.raises(ConfigError, match="model is empty"):
        _config(model="")
    with pytest.raises(ConfigError, match="unknown LLM config key"):
        LLMConfig.from_mapping({"provider": "openrouter", "model": "x", "nope": 1})


def test_chat_parses_completion_and_usage(monkeypatch) -> None:
    monkeypatch.setenv("TEST_LLM_KEY", "secret")
    calls: list[dict] = []

    def transport(request, timeout):
        calls.append(
            {
                "url": request.full_url,
                "auth": request.get_header("Authorization"),
                "body": json.loads(request.data),
            }
        )
        return _response_body()

    client = OpenAICompatibleLLM(_config(api_key_env="TEST_LLM_KEY"), transport=transport)
    response = client.chat([{"role": "user", "content": "hi"}])
    assert response.text == "คำตอบสุดท้าย: ใช่"
    assert response.usage.total_tokens == 42
    assert client.requests_made == 1
    assert calls[0]["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert calls[0]["auth"] == "Bearer secret"
    assert calls[0]["body"]["model"] == "provider/model-v1"
    assert calls[0]["body"]["max_tokens"] == 1024


def test_transient_status_is_retried(monkeypatch) -> None:
    monkeypatch.setenv("TEST_LLM_KEY", "secret")
    attempts = {"count": 0}

    def transport(request, timeout):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, None)
        return _response_body()

    client = OpenAICompatibleLLM(_config(max_retries=2, api_key_env="TEST_LLM_KEY"), transport=transport)
    assert client.chat([{"role": "user", "content": "hi"}]).text
    assert attempts["count"] == 2


def test_permanent_status_is_not_retried(monkeypatch) -> None:
    monkeypatch.setenv("TEST_LLM_KEY", "secret")
    attempts = {"count": 0}

    def transport(request, timeout):
        attempts["count"] += 1
        raise urllib.error.HTTPError(request.full_url, 401, "bad key", {}, None)

    client = OpenAICompatibleLLM(_config(max_retries=3, api_key_env="TEST_LLM_KEY"), transport=transport)
    with pytest.raises(LLMError, match="http_401"):
        client.chat([{"role": "user", "content": "hi"}])
    assert attempts["count"] == 1


def test_budget_stops_before_sending(monkeypatch) -> None:
    monkeypatch.setenv("TEST_LLM_KEY", "secret")
    client = OpenAICompatibleLLM(
        _config(max_requests=1, api_key_env="TEST_LLM_KEY"),
        transport=lambda request, timeout: _response_body(),
    )
    client.chat([{"role": "user", "content": "one"}])
    with pytest.raises(LLMError, match="budget"):
        client.chat([{"role": "user", "content": "two"}])


def test_missing_key_is_a_config_error(monkeypatch) -> None:
    monkeypatch.delenv("TEST_LLM_KEY", raising=False)
    client = OpenAICompatibleLLM(
        _config(api_key_env="TEST_LLM_KEY"), transport=lambda request, timeout: _response_body()
    )
    with pytest.raises(ConfigError, match="TEST_LLM_KEY"):
        client.chat([{"role": "user", "content": "hi"}])


def test_malformed_provider_payload_is_loud(monkeypatch) -> None:
    monkeypatch.setenv("TEST_LLM_KEY", "secret")
    client = OpenAICompatibleLLM(
        _config(api_key_env="TEST_LLM_KEY"), transport=lambda request, timeout: b'{"choices": []}'
    )
    with pytest.raises(LLMError, match="malformed_response"):
        client.chat([{"role": "user", "content": "hi"}])


# -- prompt building -------------------------------------------------------
def _prompt_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "prompts"
    directory.mkdir()
    for name in ("reasoning_generation.md", "verification.md", "question_constitution.md"):
        (directory / name).write_text(f"# {name}\nThai only.\n", encoding="utf-8")
    return directory


def test_reasoning_prompt_includes_only_cited_objects(tmp_path) -> None:
    from thai_spatial.synthetic import build_scene

    scene = build_scene(0)
    record = support.make_qa_record(image_id=scene.image_id)
    record.required_objects = ["o1", "o2"]
    bundle = build_reasoning_request(record, scene, prompt_dir=_prompt_dir(tmp_path))
    assert bundle.messages[0]["role"] == "system"
    context = json.loads(bundle.messages[1]["content"].split("Context JSON:\n", 1)[1])
    assert {obj["object_id"] for obj in context["objects"]} == {"o1", "o2"}
    assert context["answer_symbolic"]["value"] is True
    assert len(bundle.request_key) == 32


def test_request_key_changes_with_prompt_version_and_missing_prompt_is_loud(tmp_path) -> None:
    record = support.make_qa_record()
    prompts = _prompt_dir(tmp_path)
    first = build_verification_request(record, None, prompt_dir=prompts)
    second = build_verification_request(record, None, prompt_dir=prompts, prompt_version="llm-prompts/2.0")
    assert first.request_key != second.request_key
    with pytest.raises(FileNotFoundError, match="system prompt"):
        build_verification_request(record, None, prompt_dir=tmp_path / "absent")


# -- script helpers --------------------------------------------------------
def _write_llm_config(tmp_path: Path) -> Path:
    path = tmp_path / "llm.yaml"
    path.write_text(
        """
providers:
  openrouter:
    base_url: "https://openrouter.ai/api/v1"
    api_key_env: TEST_LLM_KEY
tasks:
  reasoning:
    provider: openrouter
    model: "provider/model-v1"
    temperature: 0.7
    max_tokens: 900
    max_requests: 5
""",
        encoding="utf-8",
    )
    return path


def test_load_task_config_merges_provider_task_and_cli(tmp_path) -> None:
    path = _write_llm_config(tmp_path)
    config = load_task_config(path, None, None, {"task": "reasoning"})
    assert config.provider == "openrouter"
    assert config.base_url == "https://openrouter.ai/api/v1"
    assert config.api_key_env == "TEST_LLM_KEY"
    assert config.max_requests == 5
    overridden = load_task_config(
        path, "openrouter", "provider/model-x", {"task": "reasoning", "max_requests": 2, "temperature": 0.2}
    )
    assert overridden.provider == "openrouter"
    assert overridden.resolved_base_url == PROVIDER_BASE_URLS["openrouter"]
    assert overridden.model == "provider/model-x"
    assert overridden.max_requests == 2 and overridden.temperature == 0.2
    with pytest.raises(ConfigError, match="not declared"):
        load_task_config(path, "nebius", None, {"task": "reasoning"})
    with pytest.raises(ConfigError, match="not declared"):
        load_task_config(path, None, None, {"task": "nope"})


def test_resume_skips_completed_request_keys(tmp_path) -> None:
    prompts = _prompt_dir(tmp_path)
    record = support.make_qa_record()
    bundle = build_reasoning_request(record, None, prompt_dir=prompts)
    output = tmp_path / "log.jsonl"
    output.write_text(
        json.dumps({"qa_id": record.qa_id, "request_key": bundle.request_key, "response": "already done"}) + "\n",
        encoding="utf-8",
    )
    assert loaded_request_keys(output) == {bundle.request_key}
    pending = pending_bundles([(record, None)], "reasoning", loaded_request_keys(output), prompts)
    assert pending == []
    pending_without_resume = pending_bundles([(record, None)], "reasoning", set(), prompts)
    assert len(pending_without_resume) == 1


def test_apply_reasoning_rewrites_with_provenance(tmp_path) -> None:
    qa_path = tmp_path / "qa.jsonl"
    record = support.make_qa_record()
    other = support.make_qa_record()
    other.qa_id = "qa_" + "d" * 16
    from thai_spatial.schemas import write_jsonl

    write_jsonl(qa_path, [record, other])
    log_path = tmp_path / "log.jsonl"
    log_path.write_text(
        json.dumps(
            {
                "qa_id": record.qa_id,
                "request_key": "x",
                "prompt_version": "llm-prompts/1.0",
                "provider": "openrouter",
                "model": "provider/model-v1-2026",
                "response": "เหตุผลภาษาไทย",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "qa_llm.jsonl"
    assert apply_reasoning(qa_path, log_path, output) == 1
    records = {item.qa_id: item for item in read_jsonl(output, QARecord)}
    assert records[record.qa_id].reasoning_th == "เหตุผลภาษาไทย"
    assert records[record.qa_id].generation.method == "llm_assisted"
    assert records[record.qa_id].generation.llm is not None
    assert records[other.qa_id].generation.method == "program_first"
    assert records[other.qa_id].reasoning_th == other.reasoning_th
