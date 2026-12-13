"""Tests for image-conditioned affordance assessment: contract, checks and prompting.

A simple scene must earn only the easy band, a rich scene all three bands; a claimed
skill or band the counts cannot support is narrowed deterministically instead of trusted.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from thai_spatial.schemas.qa import DifficultyBand
from thai_spatial.vlm.affordance import (
    AFFORDANCE_CONTRACT_VERSION,
    AFFORDANCE_PAYLOAD_KEY,
    DEFAULT_AFFORDANCE_POLICY,
    SKILL_AFFORDANCE_REQUIREMENTS,
    AffordancePolicy,
    AffordanceRejection,
    AffordanceRejectionCode,
    AffordanceSupport,
    ImageAffordanceAssessment,
    affordance_from_generation_payload,
    affordance_from_payload,
    affordance_prompt_section,
    affordance_schema_text,
    assess_affordance_support,
    cap_difficulty_bands,
    filter_supported_skills,
    load_affordance_fragment,
    resolve_afforded_bands,
    resolve_afforded_skills,
)
from thai_spatial.vlm.contracts import SpatialPrimitive, VlmOutputError
from thai_spatial.vlm.skills import SkillId, get_skill_spec

_IMAGE_ID = "img_" + "a" * 16
_ALL_OPERATIONS = [primitive.value for primitive in SpatialPrimitive]


def _simple_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "distinguishable_objects": 2,
        "spatial_relations": 1,
        "depth_layers": 1,
        "unique_references": 2,
        "compositional_opportunities": 0,
        "available_operations": ["LOCATE", "RELATE"],
        "supported_skills": ["relative_position"],
        "supported_difficulty_bands": ["easy"],
        "rejection": None,
    }
    payload.update(overrides)
    return payload


def _medium_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "distinguishable_objects": 3,
        "spatial_relations": 2,
        "depth_layers": 2,
        "unique_references": 3,
        "compositional_opportunities": 1,
        "available_operations": ["LOCATE", "RELATE", "COMPARE", "FILTER", "COUNT"],
        "supported_skills": ["relative_position", "spatial_comparison", "conditional_counting"],
        "supported_difficulty_bands": ["easy", "medium"],
        "rejection": None,
    }
    payload.update(overrides)
    return payload


def _complex_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "distinguishable_objects": 6,
        "spatial_relations": 4,
        "depth_layers": 3,
        "unique_references": 6,
        "compositional_opportunities": 3,
        "available_operations": list(_ALL_OPERATIONS),
        "supported_skills": [skill.value for skill in SkillId],
        "supported_difficulty_bands": ["easy", "medium", "hard"],
        "rejection": None,
    }
    payload.update(overrides)
    return payload


def _rejected_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "distinguishable_objects": 1,
        "spatial_relations": 0,
        "depth_layers": 1,
        "unique_references": 0,
        "compositional_opportunities": 0,
        "available_operations": [],
        "supported_skills": [],
        "supported_difficulty_bands": [],
        "rejection": {
            "code": AffordanceRejectionCode.NO_SPATIAL_RELATION.value,
            "reason": "a single object fills the frame",
        },
    }
    payload.update(overrides)
    return payload


def _parse(payload: dict[str, object], *, image_id: str = _IMAGE_ID) -> ImageAffordanceAssessment:
    return affordance_from_payload(payload, image_id=image_id)


def _sampled(*skills: SkillId) -> tuple[object, ...]:
    return tuple(get_skill_spec(skill) for skill in skills)


# ---------------------------------------------------------------------------
# Parse and serialize
# ---------------------------------------------------------------------------


def test_parse_and_serialize_roundtrip() -> None:
    assessment = _parse(_simple_payload())
    assert assessment.image_id == _IMAGE_ID
    assert assessment.available_operations == (SpatialPrimitive.LOCATE, SpatialPrimitive.RELATE)
    assert assessment.supported_skills == (SkillId.RELATIVE_POSITION,)
    assert assessment.difficulty_bands == (DifficultyBand.EASY,)
    assert assessment.rejection is None
    serialized = assessment.to_dict()
    assert serialized == _simple_payload()
    assert json.loads(json.dumps(serialized)) == serialized
    assert affordance_from_payload(serialized, image_id=assessment.image_id) == assessment


def test_parse_accepts_case_insensitive_vocabulary() -> None:
    assessment = _parse(
        _simple_payload(
            available_operations=["locate", "relate"],
            supported_skills=["RELATIVE_POSITION"],
            supported_difficulty_bands=["EASY"],
        )
    )
    assert assessment.available_operations == (SpatialPrimitive.LOCATE, SpatialPrimitive.RELATE)
    assert assessment.supported_skills == (SkillId.RELATIVE_POSITION,)
    assert assessment.difficulty_bands == (DifficultyBand.EASY,)


def test_parse_rejection_roundtrip() -> None:
    assessment = _parse(_rejected_payload())
    assert assessment.rejection == AffordanceRejection(
        code=AffordanceRejectionCode.NO_SPATIAL_RELATION.value,
        reason="a single object fills the frame",
    )
    assert assessment.supported_skills == ()
    assert assessment.difficulty_bands == ()
    assert affordance_from_payload(assessment.to_dict(), image_id=assessment.image_id) == assessment


def test_parse_nested_generation_member() -> None:
    payload = {"image_suitability": "suitable", AFFORDANCE_PAYLOAD_KEY: _simple_payload(), "questions": []}
    parsed = affordance_from_generation_payload(payload, image_id=_IMAGE_ID)
    assert parsed == _parse(_simple_payload())


def test_parse_missing_nested_generation_member() -> None:
    with pytest.raises(VlmOutputError, match="affordance"):
        affordance_from_generation_payload({"questions": []}, image_id=_IMAGE_ID)


# ---------------------------------------------------------------------------
# Simple vs complex images
# ---------------------------------------------------------------------------


def test_simple_image_supports_easy_only() -> None:
    assessment = _parse(_simple_payload())
    assert resolve_afforded_bands(assessment) == (DifficultyBand.EASY,)
    assert resolve_afforded_skills(assessment) == (SkillId.RELATIVE_POSITION,)
    support = assess_affordance_support(assessment)
    assert support.admitted is True
    assert support.usable is True
    assert support.consistent is True
    assert support.bands == (DifficultyBand.EASY,)


def test_medium_image_earns_easy_and_medium_but_not_hard() -> None:
    assessment = _parse(_medium_payload())
    assert resolve_afforded_bands(assessment) == (DifficultyBand.EASY, DifficultyBand.MEDIUM)
    afforded = resolve_afforded_skills(assessment)
    assert SkillId.MULTI_HOP_REFERENCE in afforded
    assert SkillId.DEPTH_ORDERING not in afforded
    support = assess_affordance_support(assessment)
    assert support.admitted is True
    assert support.consistent is True
    assert support.bands == (DifficultyBand.EASY, DifficultyBand.MEDIUM)


def test_complex_image_supports_every_band_and_skill() -> None:
    assessment = _parse(_complex_payload())
    assert resolve_afforded_bands(assessment) == (
        DifficultyBand.EASY,
        DifficultyBand.MEDIUM,
        DifficultyBand.HARD,
    )
    assert set(resolve_afforded_skills(assessment)) == set(SkillId)
    support = assess_affordance_support(assessment)
    assert support.consistent is True
    assert support.usable is True


def test_complex_scene_missing_composition_or_depth_stops_at_medium() -> None:
    no_composition = _parse(_medium_payload(compositional_opportunities=0, depth_layers=2))
    assert resolve_afforded_bands(no_composition) == (DifficultyBand.EASY, DifficultyBand.MEDIUM)
    flat = _parse(_medium_payload(compositional_opportunities=0, depth_layers=1))
    assert resolve_afforded_bands(flat) == (DifficultyBand.EASY,)
    assert resolve_afforded_bands(_parse(_complex_payload(compositional_opportunities=1))) == (
        DifficultyBand.EASY,
        DifficultyBand.MEDIUM,
    )


# ---------------------------------------------------------------------------
# Deterministic rejection
# ---------------------------------------------------------------------------


def test_generator_rejection_is_a_consistent_verdict() -> None:
    assessment = _parse(_rejected_payload())
    support = assess_affordance_support(assessment)
    assert support.admitted is False
    assert support.failed_codes == ()
    assert support.rejection is not None
    assert support.rejection.code == AffordanceRejectionCode.NO_SPATIAL_RELATION.value
    assert support.usable is False
    assert cap_difficulty_bands([DifficultyBand.EASY], assessment) == ()
    assert filter_supported_skills(_sampled(SkillId.RELATIVE_POSITION), assessment) == ()


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"distinguishable_objects": 1, "unique_references": 1}, AffordanceRejectionCode.NOTHING_DISTINGUISHABLE),
        ({"spatial_relations": 0}, AffordanceRejectionCode.NO_SPATIAL_RELATION),
        ({"unique_references": 1}, AffordanceRejectionCode.NO_UNIQUE_REFERENCE),
    ],
)
def test_missing_admission_floor_rejects_the_image(
    overrides: dict[str, int], expected: AffordanceRejectionCode
) -> None:
    assessment = replace(_parse(_simple_payload()), **overrides)
    support = assess_affordance_support(assessment)
    assert support.admitted is False
    assert support.rejection is not None
    assert support.rejection.code == expected.value
    assert expected.value in support.failed_codes
    assert support.skills == ()
    assert support.bands == ()
    assert support.usable is False


def test_rejection_floor_reports_all_missing_floors() -> None:
    assessment = replace(
        _parse(_simple_payload()),
        distinguishable_objects=1,
        spatial_relations=0,
        unique_references=0,
    )
    support = assess_affordance_support(assessment)
    assert set(support.failed_codes) == {
        AffordanceRejectionCode.NOTHING_DISTINGUISHABLE.value,
        AffordanceRejectionCode.NO_SPATIAL_RELATION.value,
        AffordanceRejectionCode.NO_UNIQUE_REFERENCE.value,
    }


# ---------------------------------------------------------------------------
# Unsupported-skill filtering
# ---------------------------------------------------------------------------


def test_skill_claim_beyond_evidence_is_filtered() -> None:
    payload = _medium_payload(
        depth_layers=1,
        available_operations=["LOCATE", "RELATE", "COMPARE", "FILTER", "COUNT", "ORDER"],
        supported_skills=["relative_position", "depth_ordering"],
    )
    assessment = _parse(payload)
    support = assess_affordance_support(assessment)
    assert support.admitted is True
    assert support.skills == (SkillId.RELATIVE_POSITION,)
    assert support.failed_codes == ("unsupported_skill:depth_ordering",)
    assert support.consistent is False
    sampled = _sampled(SkillId.RELATIVE_POSITION, SkillId.DEPTH_ORDERING, SkillId.PERSPECTIVE_TRANSFORM)
    assert filter_supported_skills(sampled, assessment) == _sampled(SkillId.RELATIVE_POSITION)


def test_skill_never_declared_is_not_filtered_in() -> None:
    assessment = _parse(_medium_payload())
    assert filter_supported_skills(_sampled(SkillId.PERSPECTIVE_TRANSFORM), assessment) == ()
    assert filter_supported_skills(_sampled(SkillId.RELATIVE_POSITION), assessment) == _sampled(
        SkillId.RELATIVE_POSITION
    )


def test_claiming_only_unsupported_skills_leaves_no_usable_skill() -> None:
    payload = _medium_payload(
        depth_layers=1,
        available_operations=["LOCATE", "RELATE", "COMPARE", "FILTER", "COUNT", "ORDER"],
        supported_skills=["depth_ordering"],
    )
    assessment = _parse(payload)
    support = assess_affordance_support(assessment)
    assert support.admitted is True
    assert support.skills == ()
    assert support.usable is False
    assert filter_supported_skills(_sampled(SkillId.DEPTH_ORDERING), assessment) == ()


def test_complex_image_keeps_every_sampled_skill_in_order() -> None:
    assessment = _parse(_complex_payload())
    sampled = _sampled(SkillId.MULTI_HOP_REFERENCE, SkillId.RELATIVE_POSITION, SkillId.DEPTH_ORDERING)
    assert filter_supported_skills(sampled, assessment) == sampled


# ---------------------------------------------------------------------------
# Difficulty caps
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "requested", "expected"),
    [
        (_simple_payload(), ["easy", "medium", "hard"], (DifficultyBand.EASY,)),
        (_simple_payload(), ["medium"], ()),
        (_simple_payload(), ["easy", "medium"], (DifficultyBand.EASY,)),
        (_medium_payload(), ["easy", "medium", "hard"], (DifficultyBand.EASY, DifficultyBand.MEDIUM)),
        (_medium_payload(), ["medium", "hard"], (DifficultyBand.MEDIUM,)),
        (_medium_payload(), ["hard"], ()),
        (
            _complex_payload(),
            ["easy", "medium", "hard"],
            (DifficultyBand.EASY, DifficultyBand.MEDIUM, DifficultyBand.HARD),
        ),
        (_complex_payload(), ["hard"], (DifficultyBand.HARD,)),
    ],
)
def test_cap_difficulty_bands(
    payload: dict[str, object],
    requested: list[str],
    expected: tuple[DifficultyBand, ...],
) -> None:
    assert cap_difficulty_bands(requested, _parse(payload)) == expected


def test_cap_difficulty_bands_deduplicates_and_orders() -> None:
    assessment = _parse(_complex_payload())
    assert cap_difficulty_bands([DifficultyBand.HARD, DifficultyBand.EASY, DifficultyBand.EASY], assessment) == (
        DifficultyBand.EASY,
        DifficultyBand.HARD,
    )


def test_cap_difficulty_bands_rejects_unknown_band() -> None:
    with pytest.raises(ValueError, match="unknown difficulty band"):
        cap_difficulty_bands(["impossible"], _parse(_simple_payload()))


def test_band_overclaim_is_narrowed_not_trusted() -> None:
    assessment = _parse(_simple_payload(supported_difficulty_bands=["easy", "medium", "hard"]))
    support = assess_affordance_support(assessment)
    assert support.admitted is True
    assert support.bands == (DifficultyBand.EASY,)
    assert support.failed_codes == ("unsupported_band:medium", "unsupported_band:hard")
    assert support.consistent is False
    assert cap_difficulty_bands(["easy", "medium", "hard"], assessment) == (DifficultyBand.EASY,)


# ---------------------------------------------------------------------------
# Policy knobs and support record
# ---------------------------------------------------------------------------


def test_tightened_policy_rejects_previously_admitted_scene() -> None:
    policy = AffordancePolicy(min_objects=3, min_unique_references=3)
    assessment = _parse(_simple_payload())
    assert resolve_afforded_bands(assessment) == (DifficultyBand.EASY,)
    assert resolve_afforded_bands(assessment, policy=policy) == ()
    support = assess_affordance_support(assessment, policy=policy)
    assert support.admitted is False
    assert support.rejection is not None
    assert support.rejection.code == AffordanceRejectionCode.NOTHING_DISTINGUISHABLE.value


def test_default_policy_is_stable() -> None:
    assert AffordancePolicy() == DEFAULT_AFFORDANCE_POLICY
    assert DEFAULT_AFFORDANCE_POLICY.version == AFFORDANCE_CONTRACT_VERSION


def test_invalid_policy_is_refused() -> None:
    with pytest.raises(ValueError, match="medium_min_objects"):
        AffordancePolicy(medium_min_objects=1)
    with pytest.raises(ValueError, match="hard_min_relations"):
        AffordancePolicy(hard_min_relations=1)


def test_skill_requirement_table_covers_the_catalog() -> None:
    assert set(SKILL_AFFORDANCE_REQUIREMENTS) == set(SkillId)


def test_support_record_is_json_safe_and_marks_consistency() -> None:
    record = assess_affordance_support(_parse(_complex_payload())).to_record()
    assert json.loads(json.dumps(record)) == record
    assert record["admitted"] is True
    assert record["usable"] is True
    assert record["consistent"] is True
    assert record["rejection"] is None
    assert record["supported_difficulty_bands"] == ["easy", "medium", "hard"]


def test_support_requires_a_rejection_when_unadmitted() -> None:
    with pytest.raises(ValueError, match="unadmitted"):
        AffordanceSupport(
            policy_version=AFFORDANCE_CONTRACT_VERSION,
            admitted=False,
            rejection=None,
            skills=(),
            bands=(),
            failed_codes=(),
            detail="bad",
        )


# ---------------------------------------------------------------------------
# Invalid payloads
# ---------------------------------------------------------------------------


def _without(key: str) -> dict[str, object]:
    payload = _simple_payload()
    del payload[key]
    return payload


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ([], "must be a JSON object"),
        (_without("distinguishable_objects"), "distinguishable_objects is required"),
        (_simple_payload(distinguishable_objects="2"), "distinguishable_objects must be an integer"),
        (_simple_payload(distinguishable_objects=True), "distinguishable_objects must be an integer"),
        (_simple_payload(distinguishable_objects=2.0), "distinguishable_objects must be an integer"),
        (_simple_payload(distinguishable_objects=-1), "distinguishable_objects must be at least 0"),
        (_simple_payload(depth_layers=0), "depth_layers must be at least 1"),
        (_simple_payload(unique_references=5), "unique_references must not exceed"),
        (_simple_payload(available_operations=["LOOK"]), "available_operations"),
        (_simple_payload(available_operations="RELATE"), "available_operations must be a list"),
        (_simple_payload(available_operations=["LOCATE"]), "meaningful operation"),
        (_simple_payload(available_operations=["RELATE", "RELATE"]), "repeats"),
        (_simple_payload(supported_skills=["depth_ordering"]), "requires ORDER"),
        (_simple_payload(supported_skills=["nonsense_skill"]), "supported_skills"),
        (_simple_payload(supported_skills=[]), "must declare supported_skills"),
        (_simple_payload(supported_skills=["relative_position", "relative_position"]), "repeats"),
        (_simple_payload(supported_difficulty_bands=["medium"]), "leading prefix"),
        (_simple_payload(supported_difficulty_bands=["easy", "hard"]), "leading prefix"),
        (_simple_payload(supported_difficulty_bands=["easy", "easy"]), "leading prefix"),
        (_simple_payload(supported_difficulty_bands=["impossible"]), "must be one of"),
        (_simple_payload(supported_difficulty_bands="easy"), "must be a list"),
        (_simple_payload(rejection=[]), "must be an object or null"),
        (_simple_payload(rejection={"code": "Bad Code", "reason": "x"}), "lower_snake_case"),
        (_simple_payload(rejection={"code": "no_spatial_relation", "reason": " "}), "reason"),
        (
            _simple_payload(rejection={"code": "no_spatial_relation", "reason": "nothing visible"}),
            "rejected image carries no",
        ),
        (_rejected_payload(supported_skills=["relative_position"]), "rejected image carries no"),
        (_rejected_payload(supported_difficulty_bands=["easy"]), "rejected image carries no"),
    ],
)
def test_invalid_payloads_raise_with_the_defect(payload: object, match: str) -> None:
    with pytest.raises(VlmOutputError, match=match):
        affordance_from_payload(payload, image_id=_IMAGE_ID)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Prompt fragment and schema text
# ---------------------------------------------------------------------------


def test_affordance_fragment_loads_and_names_the_contract() -> None:
    fragment = load_affordance_fragment()
    assert AFFORDANCE_CONTRACT_VERSION in fragment
    assert AFFORDANCE_PAYLOAD_KEY in fragment
    assert "before" in fragment
    assert "rejection" in fragment


def test_affordance_fragment_override_path(tmp_path: Path) -> None:
    path = tmp_path / "fragment.md"
    path.write_text("custom assessment fragment", encoding="utf-8")
    assert load_affordance_fragment(path).strip() == "custom assessment fragment"
    empty = tmp_path / "empty.md"
    empty.write_text("   ", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_affordance_fragment(empty)


def test_schema_text_covers_the_contract_vocabulary() -> None:
    schema = affordance_schema_text()
    assert AFFORDANCE_PAYLOAD_KEY in schema
    assert '"rejection"' in schema
    assert "before" in schema
    for primitive in SpatialPrimitive:
        assert primitive.value in schema
    for skill in SkillId:
        assert skill.value in schema
    for band in DifficultyBand:
        assert band.value in schema
    for code in AffordanceRejectionCode:
        assert code.value in schema


def test_prompt_section_combines_fragment_and_schema() -> None:
    section = affordance_prompt_section()
    assert load_affordance_fragment().strip() in section
    assert affordance_schema_text().strip() in section
    assert AFFORDANCE_CONTRACT_VERSION in section
