"""The combined system prompt is one fact copied into three files; keep them identical."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

PROJECT_DIR = Path(__file__).resolve().parents[1]
COMBINED_CONFIG = PROJECT_DIR / "configs" / "posttrain" / "combined.yaml"
COMBINED_EVAL_CONFIG = PROJECT_DIR / "configs" / "eval" / "combined.yaml"


def _document(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_both_combined_configs_carry_the_same_system_prompt_and_version() -> None:
    training = _document(COMBINED_CONFIG)
    evaluation = _document(COMBINED_EVAL_CONFIG)
    assert training["system_prompt"] == evaluation["system_prompt"]
    assert training["prompt_version"] == evaluation["prompt_version"] == "combined_system_th/2"


def test_the_combined_prompt_is_thai_and_delimits_exactly_one_answer() -> None:
    prompt = _document(COMBINED_CONFIG)["system_prompt"]
    assert any("\u0e00" <= character <= "\u0e7f" for character in prompt), "the prompt must be Thai"
    assert prompt.count("<answer>") == 1
    assert prompt.count("</answer>") == 1
    assert prompt.index("<answer>") < prompt.index("</answer>")


def test_the_combined_prompt_mentions_the_object_chain_answer_form() -> None:
    prompt = _document(COMBINED_CONFIG)["system_prompt"]
    assert "->" in prompt, "the rendered ordering answer form must be stated in the prompt"
    assert "ทางซ้าย" in prompt or "ด้านหน้า" in prompt, "direction answers must be stated in the prompt"


def test_the_combined_eval_config_reuses_the_shared_evaluation_policy() -> None:
    evaluation = _document(COMBINED_EVAL_CONFIG)
    for section in ("server", "extraction", "metrics", "generation"):
        assert section in evaluation, f"combined eval config lost the {section!r} section"
    assert evaluation["generation"]["temperature"] == pytest.approx(0.0)
    assert evaluation["generation"]["max_tokens"] == 1024
