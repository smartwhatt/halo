"""Prompt contract and pipeline artifacts for multi-candidate generation."""

from __future__ import annotations

from thai_spatial.vlm.contracts import CONSTITUTION_VERSION, MAX_CANDIDATES_PER_IMAGE
from thai_spatial.vlm.prompts import output_contract_text


def test_output_contract_names_every_primitive_and_operation_steps() -> None:
    contract = output_contract_text(3)
    for primitive in (
        "LOCATE",
        "RELATE",
        "COMPARE",
        "FILTER",
        "INTERSECT",
        "EXCLUDE",
        "COUNT",
        "ORDER",
        "TRANSFORM",
    ):
        assert primitive in contract
    assert "operation_steps" in contract
    assert "depends_on" in contract
    assert "at most 9 questions" in contract
    assert "3 candidates for EACH difficulty band" in contract


def test_candidate_quota_is_capped_and_configurable() -> None:
    assert "at most 3 questions" in output_contract_text(1)
    assert "at most 6 questions" in output_contract_text(2)
    assert MAX_CANDIDATES_PER_IMAGE == 9
    assert CONSTITUTION_VERSION == "vlm-constitution/2.2"
