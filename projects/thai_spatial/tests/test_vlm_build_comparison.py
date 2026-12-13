"""Comparison builder: machine-readable candidate evidence and the review-log join."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from PIL import Image

from scripts.vlm_build_comparison import build_comparison, main
from tests.support import make_image_record

IMAGE_ID = "img_" + "a" * 16
OLD_QUESTION = "ถ้วยอยู่ทางซ้ายของจานหรือไม่"
NEW_QUESTION = "ถ้วยตั้งอยู่ทางด้านซ้ายหรือด้านขวาของจาน"
REJECTED_QUESTION = "ในภาพนี้มีถ้วยอยู่หรือไม่"


def _jpeg(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), (120, 90, 60)).save(path, "JPEG")
    return path


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def _write_ratings_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    fields = [
        "pair_id",
        "image_id",
        "config",
        "old_question",
        "new_question",
        "old_rating",
        "new_rating",
        "preference",
        "flags",
        "comment",
        "updated_at",
        "status",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    return path


def _pilot(tmp_path: Path) -> Path:
    pilot_dir = tmp_path / "pilot"
    image = make_image_record(image_id=IMAGE_ID)
    _jpeg(pilot_dir / "images" / f"{IMAGE_ID}.jpg")
    _jpeg(pilot_dir / "full" / f"{IMAGE_ID}.jpg")
    _write_jsonl(
        pilot_dir / "pilot_images.jsonl",
        [{"image_id": IMAGE_ID, "image": image.to_dict(), "stratum": "thai_real"}],
    )
    return pilot_dir


def _call(tokens_in: int, tokens_out: int, cost: float, *, prompt_version: str) -> dict[str, object]:
    return {
        "provider": "baseten",
        "model": "zai-org/GLM-5.3-Flash",
        "prompt_version": prompt_version,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": cost,
        "latency_seconds": 1.5,
    }


def _new_qa(
    *,
    question: str = NEW_QUESTION,
    generator: tuple[int, int, float] = (3200, 4000, 0.0021),
    solver: tuple[int, int, float] = (731, 208, 0.0002),
    critic: tuple[int, int, float] = (1280, 370, 0.0004),
) -> dict[str, object]:
    """One accepted VLM QA row with the call provenance the pipeline writes."""
    return {
        "qa_id": "qa_" + "1" * 16,
        "image_id": IMAGE_ID,
        "domain": "thai_real",
        "split": "train",
        "question_th": question,
        "answer_th": "ด้านซ้าย",
        "answer_symbolic": {"type": "direction", "value": "left"},
        "reasoning_th": "ถ้วยตั้งอยู่ทางซ้ายของจาน",
        "task_type": "relative_position",
        "difficulty": {
            "band": "easy",
            "overall": 0.25,
            "compositional": 0.2,
            "perceptual": 0.35,
            "linguistic": 0.3,
        },
        "vlm": {
            "generator": _call(*generator, prompt_version="generation/v2"),
            "solver": {"call": _call(*solver, prompt_version="solver/v2"), "answer_th": "ด้านซ้าย"},
            "critic": {"call": _call(*critic, prompt_version="critic/v2"), "overall_pass": True},
        },
    }


def _passing_critic() -> dict[str, object]:
    return {
        "overall_pass": True,
        "rejection_codes": [],
        "dimensions": {
            "meaningfulness": {"passed": True, "score": 4, "reason": "genuine spatial relation"},
            "thai_quality": {"passed": True, "score": 4, "reason": "natural Thai"},
            "ambiguity": {"passed": True, "score": 4, "reason": "one reading"},
            "cultural_grounding": {"passed": True, "score": 3, "reason": "generic scene"},
            "spatial_difficulty": {"passed": True, "score": 3, "reason": "one RELATE step"},
        },
    }


def _failing_critic() -> dict[str, object]:
    return {
        "overall_pass": False,
        "rejection_codes": ["grounding"],
        "dimensions": {
            "meaningfulness": {"passed": True, "score": 3, "reason": "spatial"},
            "thai_quality": {"passed": True, "score": 4, "reason": "natural Thai"},
            "ambiguity": {"passed": False, "score": 2, "reason": "two readings of ด้านขวา"},
            "cultural_grounding": {"passed": False, "score": 1, "reason": "the cup is not visible"},
            "spatial_difficulty": {"passed": True, "score": 2, "reason": "one step"},
        },
    }


def _candidate(
    *,
    question: str = NEW_QUESTION,
    status: str = "selected",
    candidate_index: int = 0,
    candidates_generated: int = 3,
    rejection_codes: tuple[str, ...] = (),
    critic: dict[str, object] | None = None,
    answer_th: str = "ด้านซ้าย",
    answer_symbolic: dict[str, object] | None = None,
    solver_answer: dict[str, object] | None = None,
    agreement: str = "agree",
    solver_usage: tuple[int, int, float] = (731, 208, 0.0002),
    critic_usage: tuple[int, int, float] = (1280, 370, 0.0004),
    requested_difficulty: str | None = "easy",
    requested_skill: str | None = "relative_position",
    answer_contract: dict[str, object] | None = None,
    difficulty_axes: dict[str, object] | None = None,
    verification: dict[str, object] | None = None,
) -> dict[str, object]:
    """One candidate exactly as `vlm_candidates.jsonl` records it, plus the new pipeline fields."""
    return {
        "candidate_index": candidate_index,
        "candidates_generated": candidates_generated,
        "status": status,
        "requested_skill": requested_skill,
        "requested_difficulty": requested_difficulty,
        "question_th": question,
        "answer_th": answer_th,
        "answer_symbolic": answer_symbolic or {"type": "direction", "value": "left"},
        "task_type": "relative_position",
        "difficulty_band": "easy",
        "reference_frame": "image",
        "reasoning_primitives": ["RELATE"],
        "operation_steps": [
            {"step": 1, "primitive": "RELATE", "target": "ถ้วยกับจาน", "depends_on": [], "detail": "left"}
        ],
        "reasoning_depth": 1,
        "visual_evidence": ["ถ้วยอยู่ด้านซ้ายของจาน"],
        "reasoning_th": "ถ้วยอยู่ด้านซ้ายของจาน",
        "grounded_labels": ["ถ้วย", "จาน"],
        "uncertainty_flags": [],
        "solver_answer": solver_answer
        if solver_answer is not None
        else {
            "answer_th": "ด้านซ้าย",
            "answer_symbolic": {"type": "direction", "value": "left"},
            "confidence": 0.9,
            "reasoning_th": "ถ้วยอยู่ซ้าย",
            "ambiguity_flags": [],
        },
        "agreement": agreement,
        "critic": critic if critic is not None else _passing_critic(),
        "crosscheck": {"checked": False, "passed": None, "authority": "auxiliary", "reason": "not checked"},
        "answer_contract": answer_contract,
        "difficulty_axes": difficulty_axes
        if difficulty_axes is not None
        else {"structural": 1, "perceptual": 0.35, "empirical": None},
        "verification": verification
        if verification is not None
        else {"status": "verified", "checks": [{"name": "solver_agreement", "passed": True}]},
        "rejection_codes": list(rejection_codes),
        "style_flags": [],
        "scores": {
            "reasoning_depth": 1.0,
            "critic_mean": 3.6,
            "solver_confidence": 0.9,
            "rank_score": 8.75,
        },
        "solver_tokens_in": solver_usage[0],
        "solver_tokens_out": solver_usage[1],
        "solver_cost_usd": solver_usage[2],
        "critic_tokens_in": critic_usage[0],
        "critic_tokens_out": critic_usage[1],
        "critic_cost_usd": critic_usage[2],
        "domain": "thai_real",
        "image_id": IMAGE_ID,
        "image_path": "/data/images/thai/cup.jpg",
        "generator_model": "zai-org/GLM-5.3-Flash",
        "solver_model": "qwen/qwen4-35b-a3b",
        "critic_model": "zai-org/GLM-5.3-Flash",
    }


def _build(
    tmp_path: Path,
    *,
    candidates: list[dict[str, object]] | None = None,
    new_qa: list[dict[str, object]] | None = None,
    ratings_path: Path | None = None,
    config_label: str = "candidates_6",
) -> tuple[dict[str, object], list[dict[str, object]]]:
    pilot_dir = _pilot(tmp_path)
    old_qa = _write_jsonl(
        tmp_path / "old_qa.jsonl",
        [{"image_id": IMAGE_ID, "qa_id": "qa_old", "question_th": OLD_QUESTION, "answer_th": "ใช่"}],
    )
    new_qa_path = _write_jsonl(tmp_path / "new_qa.jsonl", new_qa if new_qa is not None else [_new_qa()])
    candidates_path = _write_jsonl(
        tmp_path / "candidates.jsonl", candidates if candidates is not None else [_candidate()]
    )
    out_dir = tmp_path / "compare"
    meta = build_comparison(
        pilot_dir=pilot_dir,
        old_qa_path=old_qa,
        new_qa_path=new_qa_path,
        out_dir=out_dir,
        candidates_path=candidates_path,
        config_label=config_label,
        ratings_path=ratings_path,
    )
    pairs = [json.loads(line) for line in (out_dir / "comparison.jsonl").read_text(encoding="utf-8").splitlines()]
    return meta, pairs


def _metadata(pair: dict[str, object]) -> dict[str, object]:
    variant = pair["variant_b"]
    assert isinstance(variant, dict)
    metadata = variant.get("metadata")
    assert isinstance(metadata, dict)
    return metadata


def test_selected_candidate_metadata_is_machine_readable(tmp_path: Path) -> None:
    _, pairs = _build(tmp_path, candidates=[_candidate()])

    assert len(pairs) == 1
    metadata = _metadata(pairs[0])
    # Existing candidate keys stay for the QC UI and every old export consumer.
    assert metadata["config"] == "candidates_6"
    assert metadata["generator_model"] == "zai-org/GLM-5.3-Flash"
    assert metadata["solver_model"] == "qwen/qwen4-35b-a3b"
    assert metadata["task_type"] == "relative_position"
    assert metadata["difficulty_band"] == "easy"
    assert metadata["candidate_rank"] == 0
    assert metadata["candidates_generated"] == 3
    assert metadata["deterministic_checks"]["rejection_codes"] == []

    critic = metadata["critic_detail"]
    assert critic["overall_pass"] is True
    assert critic["failed_dimensions"] == []
    assert critic["dimensions"]["meaningfulness"] == {
        "passed": True,
        "score": 4.0,
        "reason": "genuine spatial relation",
    }
    assert critic["mean_score"] == pytest.approx(3.6)

    solver = metadata["solver"]
    assert solver["agreement"] == "agree"
    assert solver["agrees"] is True
    assert solver["confidence"] == pytest.approx(0.9)
    assert solver["ambiguous"] is False
    assert solver["answer_type"] == "direction" and solver["answer_value"] == "left"

    normalization = metadata["answer_normalization"]
    assert normalization["canonical_type"] == "direction"
    assert normalization["canonical_value"] == "left"
    assert normalization["normalized_th"] == "ด้านซ้าย"
    assert normalization["round_trip_ok"] is True
    assert normalization["source"] == "derived"

    difficulty = metadata["difficulty"]
    assert difficulty["requested_tier"] == "easy"
    assert difficulty["served_band"] == "easy"
    assert difficulty["tier_matches"] is True
    assert difficulty["requested_skill"] == "relative_position"
    assert difficulty["served_skill"] == "relative_position"
    assert difficulty["skill_matches"] is True
    assert difficulty["supported_band"] is None
    assert difficulty["accepted"] is None
    assert difficulty["blocking_codes"] == []
    assert difficulty["axes"] == {"structural": 1, "perceptual": 0.35, "empirical": None}
    selection = metadata["selection"]
    assert selection["status"] == "selected"
    assert selection["automated_selected"] is True
    assert selection["rank_score"] == pytest.approx(8.75)


def test_usage_is_split_per_generation_solver_critic_and_candidate(tmp_path: Path) -> None:
    meta, pairs = _build(tmp_path, candidates=[_candidate()])
    usage = _metadata(pairs[0])["usage"]

    assert usage["generation"]["tokens_in"] == 3200
    assert usage["generation"]["tokens_out"] == 4000
    assert usage["generation"]["cost_usd"] == pytest.approx(0.0021)
    assert usage["generation"]["scope"] == "image"
    assert usage["generation"]["calls"] is None  # one combined call, attempt count is not recorded
    assert usage["solver"]["tokens_in"] == 731
    assert usage["solver"]["tokens_out"] == 208
    assert usage["solver"]["calls"] == 1
    assert usage["critic"]["tokens_in"] == 1280
    assert usage["critic"]["cost_usd"] == pytest.approx(0.0004)
    assert usage["candidate_total"]["tokens_in"] == 2011
    assert usage["candidate_total"]["tokens_out"] == 578
    assert usage["candidate_total"]["cost_usd"] == pytest.approx(0.0006)
    assert usage["image"]["candidates"] == 1
    assert usage["image"]["total"]["tokens_in"] == 5211
    assert usage["image"]["total"]["cost_usd"] == pytest.approx(0.0027)
    # `cost_usd` keeps its old numeric type but now prefers the candidate's call split.
    assert _metadata(pairs[0])["cost_usd"] == pytest.approx(0.0006)

    assert meta["usage"]["generation"]["tokens_in"] == 3200
    assert meta["usage"]["solver"]["tokens_in"] == 731
    assert meta["usage"]["critic"]["tokens_out"] == 370
    assert meta["usage"]["total"]["cost_usd"] == pytest.approx(0.0027)
    assert meta["candidates"] == {"loaded": 1, "selected": 1, "rejected": 0, "pair_variants": 1}


def test_rejection_reasons_name_the_stage_and_critic_dimensions(tmp_path: Path) -> None:
    rejected = _candidate(
        status="rejected",
        candidate_index=1,
        rejection_codes=("solver_disagreement", "critic_rejected", "object_frame_without_reference"),
        critic=_failing_critic(),
        answer_th="ด้านขวา",
        answer_symbolic={"type": "direction", "value": "left"},
        solver_answer={
            "answer_th": "ด้านขวา",
            "answer_symbolic": {"type": "direction", "value": "right"},
            "confidence": 0.4,
            "reasoning_th": "ถ้วยอยู่ขวา",
            "ambiguity_flags": ["two_cups"],
        },
        agreement="disagree",
    )
    _, pairs = _build(tmp_path, candidates=[_candidate(), rejected])

    assert len(pairs) == 2
    metadata = _metadata(pairs[1])
    reasons = metadata["rejection_reasons"]
    by_code = {reason["code"]: reason for reason in reasons}
    assert by_code["solver_disagreement"]["axis"] == "solver"
    assert "expected direction='left'" in by_code["solver_disagreement"]["detail"]
    assert "solver answered direction='right'" in by_code["solver_disagreement"]["detail"]
    assert by_code["critic_rejected"]["axis"] == "critic"
    assert "ambiguity" in by_code["critic_rejected"]["detail"]
    assert "cultural_grounding" in by_code["critic_rejected"]["detail"]
    assert by_code["object_frame_without_reference"]["axis"] == "reference_frame"
    # The critic writes the prose for each failing dimension; keep it machine-readable too.
    assert by_code["critic_ambiguity"] == {
        "code": "critic_ambiguity",
        "axis": "critic",
        "detail": "two readings of ด้านขวา",
        "score": 2.0,
    }
    assert by_code["critic_cultural_grounding"]["detail"] == "the cup is not visible"

    normalization = metadata["answer_normalization"]
    assert normalization["canonical_type"] == "direction"
    assert normalization["canonical_value"] == "right"
    assert normalization["round_trip_ok"] is False
    assert "but the artifact answer is" in normalization["round_trip_reason"]

    solver = metadata["solver"]
    assert solver["confidence"] == pytest.approx(0.4)
    assert solver["ambiguous"] is True
    assert solver["ambiguity_flags"] == ["two_cups"]
    assert metadata["selection"]["automated_selected"] is False


def test_verified_but_unselected_candidate_gets_a_selection_reason(tmp_path: Path) -> None:
    unselected = _candidate(status="rejected", candidate_index=2)
    _, pairs = _build(tmp_path, candidates=[_candidate(), unselected])

    reasons = _metadata(pairs[1])["rejection_reasons"]
    assert reasons == [
        {
            "code": "not_selected",
            "axis": "selection",
            "detail": "the candidate passed its checks but per-tier selection kept another one",
        }
    ]


def test_policy_integration_fields_feed_the_export(tmp_path: Path) -> None:
    contract = {
        "expected_answer_types": ["direction"],
        "findings": [
            {
                "code": "answer_th_needs_canonicalization",
                "detail": "use the canonical Thai direction surface",
                "severity": "warning",
            }
        ],
        "clean": True,
        "roundtrip_ok": True,
        "roundtrip_detail": "answer_th round-trips through the reward normalizer",
        "normalized": {
            "answer_th": "ทางซ้าย",
            "answer_symbolic": {"type": "direction", "value": "left"},
            "changes": ["answer_th"],
        },
    }
    difficulty_axes = {
        "policy_version": "difficulty-policy/1.0",
        "declared_band": "medium",
        "supported_band": "easy",
        "accepted": False,
        "axes": {"structural": {"axis": "structural", "score": 0.2, "band": "easy"}},
        "operations": {"meaningful_operations": 1},
        "violations": [
            {
                "code": "declared_band_inflated",
                "axis": "structural",
                "detail": "one meaningful step earns easy",
                "step": None,
            }
        ],
        "codes": ["declared_band_inflated"],
        "blocking_codes": ["declared_band_inflated"],
    }
    verification = {
        "accepted": False,
        "agreement": "agree",
        "rejection_codes": ["solver_ambiguity"],
        "ambiguity_evidence": ["solver_ambiguity"],
        "escalation_reason": None,
        "critic_passed": True,
        "calls": 2,
        "tokens_in": 1500,
        "tokens_out": 420,
        "cost_usd": 0.0003,
        "solver_runs": [
            {
                "role": "primary",
                "provider": "openrouter",
                "model": "qwen/qwen4-35b-a3b",
                "answer_th": "ด้านซ้าย",
                "answer_symbolic": {"type": "direction", "value": "left"},
                "confidence": 0.4,
                "ambiguity_flags": ["two_cups"],
                "agreement": "agree",
                "agreement_reason": "symbolic answers agree",
                "tokens_in": 750,
                "tokens_out": 210,
                "cost_usd": 0.00015,
            },
            {
                "role": "secondary",
                "provider": "baseten",
                "model": "zai-org/GLM-5.3-Flash",
                "answer_th": "ด้านซ้าย",
                "answer_symbolic": {"type": "direction", "value": "left"},
                "confidence": 0.9,
                "ambiguity_flags": [],
                "agreement": "agree",
                "agreement_reason": "symbolic answers agree",
                "tokens_in": 750,
                "tokens_out": 210,
                "cost_usd": 0.00015,
            },
        ],
    }
    candidate = _candidate(
        status="rejected",
        candidate_index=0,
        rejection_codes=(
            "answer_contract:answer_th_needs_canonicalization",
            "difficulty:declared_band_inflated",
            "skill:missing_comparison",
            "solver_ambiguity",
        ),
        answer_contract=contract,
        difficulty_axes=difficulty_axes,
        verification=verification,
        solver_usage=(1500, 420, 0.0003),
        requested_difficulty="medium",
    )
    _, pairs = _build(tmp_path, candidates=[candidate])

    # The rejected candidate is the second pair: the new QA row keeps its own pair first.
    metadata = _metadata(pairs[1])
    reasons = {reason["code"]: reason for reason in metadata["rejection_reasons"]}
    assert reasons["answer_contract:answer_th_needs_canonicalization"] == {
        "code": "answer_contract:answer_th_needs_canonicalization",
        "axis": "answer_contract",
        "detail": "use the canonical Thai direction surface",
    }
    assert reasons["difficulty:declared_band_inflated"]["axis"] == "difficulty"
    assert reasons["difficulty:declared_band_inflated"]["detail"] == "one meaningful step earns easy"
    assert reasons["skill:missing_comparison"]["axis"] == "skill"
    assert "missing_comparison" in reasons["skill:missing_comparison"]["detail"]
    assert reasons["solver_ambiguity"]["axis"] == "solver"
    assert reasons["solver_ambiguity"]["detail"] == "ambiguity flags: two_cups"

    normalization = metadata["answer_normalization"]
    assert normalization["source"] == "answer_contract"
    assert normalization["canonical_type"] == "direction"
    assert normalization["canonical_value"] == "left"
    assert normalization["normalized_th"] == "ทางซ้าย"
    assert normalization["round_trip_ok"] is True
    assert normalization["round_trip_reason"] == "answer_th round-trips through the reward normalizer"

    difficulty = metadata["difficulty"]
    assert difficulty["requested_tier"] == "medium"
    assert difficulty["served_band"] == "easy"
    assert difficulty["tier_matches"] is False
    assert difficulty["supported_band"] == "easy"
    assert difficulty["accepted"] is False
    assert difficulty["blocking_codes"] == ["declared_band_inflated"]

    solver = metadata["solver"]
    assert [run["role"] for run in solver["runs"]] == ["primary", "secondary"]
    assert solver["runs"][0]["confidence"] == pytest.approx(0.4)
    assert solver["runs"][0]["ambiguity_flags"] == ["two_cups"]
    assert solver["runs"][1]["model"] == "zai-org/GLM-5.3-Flash"

    usage = metadata["usage"]
    assert usage["solver"]["tokens_in"] == 1500
    assert usage["solver"]["calls"] == 2
    assert metadata["verification"] == verification


def test_missing_candidate_fields_are_tolerated(tmp_path: Path) -> None:
    sparse = {
        "image_id": IMAGE_ID,
        "status": "selected",
        "question_th": NEW_QUESTION,
        "candidate_index": 0,
    }
    sparse_rejected = {
        "image_id": IMAGE_ID,
        "status": "rejected",
        "question_th": REJECTED_QUESTION,
        "candidate_index": 1,
    }
    meta, pairs = _build(tmp_path, candidates=[sparse, sparse_rejected])

    assert len(pairs) == 2
    metadata = _metadata(pairs[0])
    assert metadata["critic_detail"] is None
    assert metadata["solver"] is None
    assert metadata["rejection_reasons"] == []
    assert metadata["scores"] == {}
    assert metadata["difficulty"] == {
        "requested_tier": None,
        "served_band": None,
        "tier_matches": None,
        "requested_skill": None,
        "served_skill": None,
        "skill_matches": None,
        "supported_band": None,
        "accepted": None,
        "blocking_codes": [],
        "axes": None,
    }
    normalization = metadata["answer_normalization"]
    assert normalization["canonical_type"] is None
    assert normalization["normalized_th"] is None
    assert normalization["round_trip_ok"] is None
    assert "no answer_th" in normalization["round_trip_reason"]
    # The selected candidate was matched to a QA row, whose call record supplies the usage.
    assert metadata["usage"]["solver"]["tokens_in"] == 731
    assert metadata["usage"]["solver"]["calls"] == 1
    assert metadata["usage"]["generation"]["tokens_in"] == 3200
    assert metadata["cost_usd"] == pytest.approx(0.0006)
    # A rejected candidate with no call evidence reports None instead of an invented call.
    rejected_metadata = _metadata(pairs[1])
    assert rejected_metadata["usage"]["solver"] is None
    assert rejected_metadata["usage"]["critic"] is None
    assert rejected_metadata["selection"]["automated_selected"] is False
    assert "ratings" not in meta


def test_explicit_answer_contract_normalization_wins_over_derived(tmp_path: Path) -> None:
    candidate = _candidate(
        answer_contract={
            "normalization": {
                "canonical_type": "direction",
                "canonical_value": "left",
                "normalized_th": "ซ้าย",
                "round_trip_ok": True,
                "round_trip_reason": "contract round trip passed",
            }
        }
    )
    _, pairs = _build(tmp_path, candidates=[candidate])

    normalization = _metadata(pairs[0])["answer_normalization"]
    assert normalization["source"] == "artifact"
    assert normalization["canonical_value"] == "left"
    assert normalization["normalized_th"] == "ซ้าย"
    assert normalization["round_trip_ok"] is True
    assert normalization["round_trip_reason"] == "contract round trip passed"
    assert _metadata(pairs[0])["answer_contract"] == candidate["answer_contract"]


def test_ratings_csv_is_joined_by_pair_id_and_review_is_not_invented(tmp_path: Path) -> None:
    ratings = _write_ratings_csv(
        tmp_path / "ratings.csv",
        [
            {
                "pair_id": f"candidates_6::{IMAGE_ID}::0",
                "image_id": IMAGE_ID,
                "config": "candidates_6",
                "old_question": OLD_QUESTION,
                "new_question": NEW_QUESTION,
                "old_rating": 2,
                "new_rating": 5,
                "preference": "new",
                "flags": "thai_wording",
                "comment": "better question",
                "updated_at": "2026-12-09T10:00:00+00:00",
                "status": "selected",
            },
            {
                "pair_id": f"candidates_6::{IMAGE_ID}::1",
                "image_id": IMAGE_ID,
                "config": "candidates_6",
                "old_question": OLD_QUESTION,
                "new_question": REJECTED_QUESTION,
                "status": "rejected",
            },
        ],
    )
    rejected = _candidate(
        question=REJECTED_QUESTION,
        status="rejected",
        candidate_index=1,
        rejection_codes=("critic_rejected",),
        critic=_failing_critic(),
    )
    meta, pairs = _build(tmp_path, candidates=[_candidate(), rejected], ratings_path=ratings)

    assert meta["ratings"]["format"] == "csv"
    assert meta["ratings"]["rows"] == 2
    assert meta["ratings"]["matched_pairs"] == 2
    assert meta["ratings"]["unmatched_pairs"] == 0
    assert meta["ratings"]["reviewed_rows"] == 1

    selected_review = _metadata(pairs[0])["human_review"]
    assert selected_review["match"] == "config_pair_id"
    assert selected_review["reviewed"] is True
    assert selected_review["old_rating"] == 2
    assert selected_review["new_rating"] == 5
    assert selected_review["preference"] == "new"
    assert selected_review["human_acceptance"] == "accepted"
    assert selected_review["automated_status"] == "selected"
    assert selected_review["automated_matches_human"] is True
    assert selected_review["flags"] == ["thai_wording"]
    assert selected_review["comment"] == "better question"

    # The rejected candidate's row has no ratings yet: report that truthfully.
    rejected_review = _metadata(pairs[1])["human_review"]
    assert rejected_review["reviewed"] is False
    assert rejected_review["old_rating"] is None
    assert rejected_review["new_rating"] is None
    assert rejected_review["preference"] is None
    assert rejected_review["human_acceptance"] is None
    assert rejected_review["automated_matches_human"] is None


def test_ratings_jsonl_matches_config_prefixed_pair_id(tmp_path: Path) -> None:
    ratings = _write_jsonl(
        tmp_path / "ratings.jsonl",
        [
            {
                "pair_id": f"candidates_6::{IMAGE_ID}::0",
                "kind": "comparison",
                "rating_old": 3,
                "rating_new": 4,
                "preference": "new",
                "flags": [],
                "comment": "",
                "updated_at": "2026-12-09T10:00:00+00:00",
            },
            {
                "pair_id": f"candidates_9::{IMAGE_ID}::0",
                "kind": "comparison",
                "rating_old": 1,
                "rating_new": 1,
                "preference": "equal",
                "flags": [],
                "comment": "",
                "updated_at": "2026-12-09T10:00:00+00:00",
            },
        ],
    )
    meta, pairs = _build(tmp_path, ratings_path=ratings, config_label="candidates_6")

    assert meta["ratings"]["format"] == "jsonl"
    review = _metadata(pairs[0])["human_review"]
    assert review["match"] == "config_pair_id"
    assert review["old_rating"] == 3
    assert review["new_rating"] == 4
    assert review["preference"] == "new"
    # A review of another configuration never leaks into this export.
    assert review["pair_id"] == f"candidates_6::{IMAGE_ID}::0"


def test_ratings_map_by_image_and_question_when_the_pair_id_changed(tmp_path: Path) -> None:
    ratings = _write_ratings_csv(
        tmp_path / "ratings.csv",
        [
            {
                "pair_id": "rebuilt-1",
                "image_id": IMAGE_ID,
                "config": "",
                "old_question": OLD_QUESTION,
                "new_question": NEW_QUESTION,
                "old_rating": 1,
                "new_rating": 5,
                "preference": "new",
                "updated_at": "2026-12-09T10:00:00+00:00",
            }
        ],
    )
    _, pairs = _build(tmp_path, ratings_path=ratings)

    review = _metadata(pairs[0])["human_review"]
    assert review["match"] == "image_question"
    assert review["new_rating"] == 5
    assert review["automated_matches_human"] is True


def test_ambiguous_question_match_adds_no_review(tmp_path: Path) -> None:
    ratings = _write_ratings_csv(
        tmp_path / "ratings.csv",
        [
            {
                "pair_id": f"first::{IMAGE_ID}::0",
                "image_id": IMAGE_ID,
                "new_question": NEW_QUESTION,
                "new_rating": 5,
                "updated_at": "2026-12-09T10:00:00+00:00",
            },
            {
                "pair_id": f"second::{IMAGE_ID}::0",
                "image_id": IMAGE_ID,
                "new_question": NEW_QUESTION,
                "new_rating": 2,
                "updated_at": "2026-12-09T10:00:00+00:00",
            },
        ],
    )
    meta, pairs = _build(tmp_path, ratings_path=ratings)

    assert "human_review" not in _metadata(pairs[0])
    assert meta["ratings"]["matched_pairs"] == 0
    assert meta["ratings"]["unmatched_pairs"] == 1


def test_invalid_rating_fails_loud(tmp_path: Path) -> None:
    ratings = _write_ratings_csv(
        tmp_path / "ratings.csv",
        [{"pair_id": f"candidates_6::{IMAGE_ID}::0", "image_id": IMAGE_ID, "old_rating": 9}],
    )
    with pytest.raises(ValueError, match="outside 1-5"):
        _build(tmp_path, ratings_path=ratings)


def test_missing_ratings_file_fails_loud(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _build(tmp_path, ratings_path=tmp_path / "does-not-exist.csv")


def test_meta_without_ratings_keeps_the_original_keys(tmp_path: Path) -> None:
    meta, pairs = _build(tmp_path)

    assert {"pairs", "images", "old_records", "new_records", "comparison"} <= set(meta)
    assert meta["pairs"] == 1
    assert meta["images"] == 1
    assert "ratings" not in meta
    assert Path(str(meta["comparison"])).is_file()
    variant = pairs[0]["variant_b"]
    assert variant["status"] == "selected"
    assert variant["label"] == "new (candidates_6)"
    assert pairs[0]["variant_a"]["label"] == "old (deterministic)"


def test_cli_accepts_ratings_and_prints_meta(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pilot_dir = _pilot(tmp_path)
    old_qa = _write_jsonl(tmp_path / "old_qa.jsonl", [{"image_id": IMAGE_ID, "question_th": OLD_QUESTION}])
    new_qa = _write_jsonl(tmp_path / "new_qa.jsonl", [_new_qa()])
    candidates = _write_jsonl(tmp_path / "candidates.jsonl", [_candidate()])
    ratings = _write_ratings_csv(
        tmp_path / "ratings.csv",
        [
            {
                "pair_id": f"candidates_6::{IMAGE_ID}::0",
                "image_id": IMAGE_ID,
                "config": "candidates_6",
                "new_rating": 4,
                "preference": "new",
                "updated_at": "2026-12-09T10:00:00+00:00",
            }
        ],
    )
    out_dir = tmp_path / "out"

    assert (
        main(
            [
                "--pilot-dir",
                str(pilot_dir),
                "--old-qa",
                str(old_qa),
                "--new-qa",
                str(new_qa),
                "--candidates",
                str(candidates),
                "--config-label",
                "candidates_6",
                "--ratings",
                str(ratings),
                "--out-dir",
                str(out_dir),
            ]
        )
        == 0
    )
    printed = json.loads(capsys.readouterr().out)
    assert printed["pairs"] == 1
    assert printed["ratings"]["matched_pairs"] == 1
    assert (out_dir / "comparison.jsonl").is_file()
    assert (out_dir / "comparison_meta.json").is_file()
