"""Pair deterministic (old) and VLM-first (new) questions for the QC comparison UI.

Reads the pilot bundle, the old QA rows for the reviewed images and the new VLM QA
rows, writes a comparison JSONL against the format `scripts.build_qc_kit
--comparison` consumes: shared image previews plus an old and a new variant per pair.

Every new variant from a candidate artifact carries machine-readable evidence besides
the prose: rejection codes mapped to the pipeline stage that raised them, critic
dimension verdicts, blind-solver agreement/confidence/ambiguity, the answer
normalization round trip, requested-versus-served difficulty and skill, per-call
generation/solver/critic token and cost accounting, and the automated candidate
status. `--ratings` joins a review export (the comparison CSV or the review server's
JSONL log) so automated selection can be compared with the human ratings already in
that file; a pair the log does not cover gets no review block rather than a default.

    python -m scripts.vlm_build_comparison --pilot-dir data_store/vlm_pilot \\
        --old-qa data_store/vlm_pilot/reviewed_old_qa.jsonl \\
        --new-qa data_store/vlm_pilot_out/vlm_qa.jsonl \\
        --candidates data_store/vlm_pilot_out/vlm_candidates.jsonl \\
        --out-dir data_store/qc_compare
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from thai_spatial.rewards.normalization import answers_equal, clean_surface, parse_answer
from thai_spatial.schemas import AnswerType, ImageRecord, SymbolicAnswer
from thai_spatial.vlm.solver import LOW_CONFIDENCE_THRESHOLD

#: The pipeline stage that raises each candidate rejection code.
_REJECTION_AXES: dict[str, str] = {
    "missing_operation_steps": "structure",
    "existence_question": "structure",
    "recognition_only": "structure",
    "unconstrained_counting": "structure",
    "answer_leakage": "structure",
    "tautological": "structure",
    "difficulty_operation_mismatch": "difficulty",
    "solver_disagreement": "solver",
    "solver_unverified": "solver",
    "solver_failed": "solver",
    "solver_ambiguity": "solver",
    "solver_low_confidence": "solver",
    "secondary_solver_failed": "solver",
    "secondary_solver_disagreement": "solver",
    "secondary_solver_unverified": "solver",
    "secondary_solver_ambiguity": "solver",
    "secondary_solver_low_confidence": "solver",
    "critic_rejected": "critic",
    "critic_failed": "critic",
    "critic_missing": "critic",
    "critic_ambiguity": "critic",
    "exact_geometry_mismatch": "crosscheck",
    "exact_geometry_unverified": "crosscheck",
    "object_frame_without_reference": "reference_frame",
    "record_invalid": "schema",
    "not_selected": "selection",
    "skill_not_requested": "skill",
    "skill_not_supported_by_any_requested": "skill",
}

#: Rejection codes whose `prefix:code` form names the stage and the specific rule.
_REJECTION_PREFIX_AXES: dict[str, str] = {
    "answer_contract": "answer_contract",
    "difficulty": "difficulty",
    "skill": "skill",
}

#: One-line explanation per rejection code that needs no candidate-specific detail.
_REJECTION_DETAILS: dict[str, str] = {
    "missing_operation_steps": "the candidate records no typed spatial operation",
    "existence_question": "an existence question is recognition, not spatial reasoning",
    "recognition_only": "the operation chain only identifies entities",
    "unconstrained_counting": "the count has no spatial constraint or grouping",
    "answer_leakage": "the natural answer is literally present in the question",
    "tautological": "the question repeats the same clause",
    "answer_contract": "the answer does not satisfy the question's answer contract",
    "solver_unverified": "the blind solver answer does not match the expected answer shape",
    "solver_failed": "the blind solver call failed",
    "secondary_solver_failed": "the secondary blind solver call failed",
    "secondary_solver_unverified": "the secondary blind solver answer does not match the expected answer shape",
    "solver_ambiguity": "the blind solver reported ambiguity flags",
    "solver_low_confidence": "the blind solver confidence is below the policy threshold",
    "secondary_solver_ambiguity": "the secondary blind solver reported ambiguity flags",
    "secondary_solver_low_confidence": "the secondary blind solver confidence is below the policy threshold",
    "critic_rejected": "the critic's overall verdict is fail",
    "critic_failed": "the critic call failed",
    "critic_missing": "the critic was required but returned no verdict",
    "critic_ambiguity": "the critic's ambiguity axis failed",
    "object_frame_without_reference": "an object-relative frame is used without naming the reference object",
    "exact_geometry_mismatch": "the exact deterministic cross-check contradicts the candidate",
    "exact_geometry_unverified": "the rendered domain requires an exact cross-check that was not available",
    "not_selected": "the candidate passed its checks but per-tier selection kept another one",
    "skill_not_requested": "the question's spatial skill is outside the requested skill set",
    "skill_not_supported_by_any_requested": "no requested spatial skill supports the question's structure",
}

#: Candidate-artifact keys that may carry an explicit answer-normalization result.
_NORMALIZATION_KEYS = ("normalization", "answer_normalization", "answer_normalization_result")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _preview(image_record: dict[str, Any], pilot_dir: Path, out_dir: Path, image_id: str) -> dict[str, str]:
    """Copy thumb/full previews into the comparison bundle; fall back to pilot copies."""
    paths: dict[str, str] = {}
    for name, longest, quality in (("thumb", 420, 82), ("full", 1400, 86)):
        existing = pilot_dir / ("images" if name == "thumb" else "full") / f"{image_id}.jpg"
        target = out_dir / name / f"{image_id}.jpg"
        target.parent.mkdir(parents=True, exist_ok=True)
        if existing.is_file():
            if not target.exists():
                target.write_bytes(existing.read_bytes())
            paths[name] = f"{name}/{target.name}"
            continue
        record = ImageRecord.from_dict(image_record)
        source = Path(record.content.storage_path)
        if source.is_file():
            with Image.open(source) as picture:
                picture = ImageOps.exif_transpose(picture).convert("RGB")
                picture.thumbnail((longest, longest))
                picture.save(target, "JPEG", quality=quality)
            paths[name] = f"{name}/{target.name}"
    return paths


def _mapping(value: object) -> dict[str, Any]:
    """Return a JSON object as a dict, or an empty one for a missing/malformed field."""
    return value if isinstance(value, dict) else {}


def _string(value: object) -> str | None:
    """A non-empty JSON string, or None."""
    if isinstance(value, str) and value:
        return value
    return None


def _string_list(value: object) -> list[str]:
    """The non-empty string entries of a JSON array."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item]


def _integer(value: object) -> int | None:
    """A JSON integer; booleans are not integers here."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _number(value: object) -> float | None:
    """A JSON number as a float; booleans are not numbers here."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _cost(value: object) -> float | None:
    """A provider-reported cost rounded to a micro-dollar."""
    cost = _number(value)
    return round(cost, 6) if cost is not None else None


def _boolean(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _question_key(value: object) -> str:
    """Whitespace-collapsed question text, the key review rows are joined on."""
    text = value if isinstance(value, str) else ""
    return " ".join(text.split())


def _describe_symbolic(symbolic: object) -> str:
    """Render one symbolic answer as "type=value" for a human-readable reason."""
    answer = _mapping(symbolic)
    answer_type = _string(answer.get("type")) or "unknown"
    return f"{answer_type}={answer.get('value')!r}"


def _placeholder_qa(image_id: str, reason: str) -> dict[str, Any]:
    return {
        "qa_id": "qa_" + "0" * 16,
        "image_id": image_id,
        "domain": "thai_real",
        "split": "train",
        "question_th": "—",
        "answer_th": "—",
        "reasoning_th": reason,
        "answer_symbolic": {"type": "boolean", "value": False},
        "program": "none",
        "task_type": "existence",
        "difficulty": {"band": "easy", "overall": 0.0, "compositional": 0.0, "perceptual": 0.0, "linguistic": 0.0},
        "reference_frame": "image",
        "verification": {"status": "pending", "verifier": "none", "checks": []},
        "generation": {
            "method": "manual",
            "generator_version": "none",
            "created_at": "2026-12-09T00:00:00Z",
            "config_hash": "0",
        },
        "schema_version": "qa/1.0",
        "vlm": None,
    }


def _text_variant(question_th: str, reason: str, label: str) -> dict[str, Any]:
    """A QA-shaped placeholder carrying a rejected question or a rejected image reason."""
    return {
        "qa": {
            "qa_id": "qa_" + "0" * 16,
            "image_id": "",
            "domain": "thai_real",
            "split": "train",
            "question_th": question_th,
            "answer_th": "—",
            "reasoning_th": reason,
            "answer_symbolic": {"type": "boolean", "value": False},
            "program": "none",
            "task_type": "existence",
            "difficulty": {
                "band": "easy",
                "overall": 0.0,
                "compositional": 0.0,
                "perceptual": 0.0,
                "linguistic": 0.0,
            },
            "reference_frame": "image",
            "verification": {"status": "rejected", "verifier": "llm", "checks": []},
            "generation": {
                "method": "vlm_first",
                "generator_version": "vlm-first/1.0",
                "created_at": "2026-12-09T00:00:00Z",
                "config_hash": "0",
            },
            "schema_version": "qa/1.0",
            "vlm": None,
        },
        "label": label,
    }


def _candidate_qa(candidate: dict[str, Any], image_id: str) -> dict[str, Any]:
    return {
        "qa_id": "qa_" + "0" * 16,
        "image_id": image_id,
        "domain": candidate.get("domain") or "thai_real",
        "split": "train",
        "question_th": candidate.get("question_th", ""),
        "answer_th": candidate.get("answer_th", "—"),
        "reasoning_th": candidate.get("reasoning_th", ""),
        "answer_symbolic": candidate.get("answer_symbolic"),
        "program": "vlm_first",
        "task_type": candidate.get("task_type", "relative_position"),
        "difficulty": {
            "band": candidate.get("difficulty_band", "easy"),
            "overall": 0.0,
            "compositional": 0.0,
            "perceptual": 0.0,
            "linguistic": 0.0,
        },
        "reference_frame": candidate.get("reference_frame", "image"),
        "verification": {"status": "rejected", "verifier": "llm", "checks": []},
        "generation": {
            "method": "vlm_first",
            "generator_version": "vlm-first/2.0",
            "created_at": "2026-12-09T00:00:00Z",
            "config_hash": "0",
        },
        "schema_version": "qa/1.0",
        "vlm": None,
    }


def _rejection_label(codes: list[str], failed: list[str]) -> str:
    parts = list(dict.fromkeys([*failed, *codes]))[:3]
    if not parts:
        return "new (rejected)"
    return "new (rejected: " + ", ".join(parts) + ")"


def _placeholder_qa_variant() -> dict[str, Any]:
    return _text_variant(
        "—",
        "VLM pipeline rejected this image or produced no accepted question",
        "new (no accepted question)",
    )


# ---------------------------------------------------------------------------
# Candidate evidence: rejection axes, critic verdicts, solver doubt, normalization
# ---------------------------------------------------------------------------


def _critic_dimensions(critic: dict[str, Any]) -> dict[str, dict[str, Any]]:
    dimensions = _mapping(critic.get("dimensions"))
    return {
        name: {
            "passed": _boolean(dimension.get("passed")),
            "score": _number(dimension.get("score")),
            "reason": _string(dimension.get("reason")) or "",
        }
        for name, dimension in dimensions.items()
        if isinstance(dimension, dict)
    }


def _critic_detail(critic: object) -> dict[str, Any] | None:
    """Normalize a candidate's critic verdict into per-dimension pass/score/reason."""
    verdict = _mapping(critic)
    if not verdict:
        return None
    dimensions = _critic_dimensions(verdict)
    scores = [dimension["score"] for dimension in dimensions.values() if dimension["score"] is not None]
    return {
        "overall_pass": _boolean(verdict.get("overall_pass")),
        "rejection_codes": _string_list(verdict.get("rejection_codes")),
        "dimensions": dimensions,
        "failed_dimensions": [name for name, dimension in dimensions.items() if dimension["passed"] is False],
        "mean_score": round(sum(scores) / len(scores), 4) if scores else None,
    }


def _rejection_axis(code: str) -> str:
    """Which pipeline stage raised one rejection code, including `prefix:code` families."""
    if code in _REJECTION_AXES:
        return _REJECTION_AXES[code]
    prefix = code.split(":", 1)[0]
    if prefix in _REJECTION_PREFIX_AXES and prefix != code:
        return _REJECTION_PREFIX_AXES[prefix]
    if code.startswith("skill_"):
        return "skill"
    return "other"


def _solver_run(candidate: dict[str, Any], role: str) -> dict[str, Any] | None:
    """One role's blind-solver run from the verification policy record, when present."""
    runs = _mapping(candidate.get("verification")).get("solver_runs")
    if not isinstance(runs, list):
        return None
    return next(
        (run for run in runs if isinstance(run, dict) and _string(run.get("role")) == role),
        None,
    )


def _contract_finding(candidate: dict[str, Any], code: str) -> str:
    """The detail of one `answer_contract:<code>` finding."""
    findings = _mapping(candidate.get("answer_contract")).get("findings")
    if isinstance(findings, list):
        for finding in findings:
            if isinstance(finding, dict) and _string(finding.get("code")) == code:
                return _string(finding.get("detail")) or ""
    return ""


def _difficulty_violation(candidate: dict[str, Any], code: str) -> str:
    """The detail of one `difficulty:<code>` violation."""
    violations = _mapping(candidate.get("difficulty_axes")).get("violations")
    if isinstance(violations, list):
        for violation in violations:
            if isinstance(violation, dict) and _string(violation.get("code")) == code:
                return _string(violation.get("detail")) or ""
    return ""


def _rejection_detail(code: str, candidate: dict[str, Any], critic_detail: dict[str, Any] | None) -> str:
    """The candidate-specific reason behind one rejection code, "" when generic."""
    if code == "solver_disagreement":
        expected = _mapping(candidate.get("answer_symbolic"))
        solver = _mapping(_mapping(candidate.get("solver_answer")).get("answer_symbolic"))
        return f"expected {_describe_symbolic(expected)} but the blind solver answered {_describe_symbolic(solver)}"
    if code == "secondary_solver_disagreement":
        expected = _mapping(candidate.get("answer_symbolic"))
        run = _solver_run(candidate, "secondary")
        answered = _mapping(_mapping(run).get("answer_symbolic"))
        return (
            f"expected {_describe_symbolic(expected)} but the secondary blind solver "
            f"answered {_describe_symbolic(answered)}"
        )
    if code in ("solver_ambiguity", "secondary_solver_ambiguity"):
        role = "secondary" if code.startswith("secondary") else "primary"
        flags = _string_list(_mapping(_solver_run(candidate, role)).get("ambiguity_flags"))
        return "ambiguity flags: " + ", ".join(flags) if flags else _REJECTION_DETAILS[code]
    if code in ("solver_low_confidence", "secondary_solver_low_confidence"):
        role = "secondary" if code.startswith("secondary") else "primary"
        confidence = _number(_mapping(_solver_run(candidate, role)).get("confidence"))
        return (
            f"confidence {confidence} is below the policy threshold"
            if confidence is not None
            else _REJECTION_DETAILS[code]
        )
    if code == "difficulty_operation_mismatch":
        steps = candidate.get("operation_steps")
        count = len(steps) if isinstance(steps, list) else 0
        band = _string(candidate.get("difficulty_band")) or "declared"
        return f"{count} operation step(s) do not satisfy the {band} difficulty contract"
    if code.startswith("answer_contract:"):
        return _contract_finding(candidate, code.split(":", 1)[1]) or _REJECTION_DETAILS["answer_contract"]
    if code.startswith("difficulty:"):
        return _difficulty_violation(candidate, code.split(":", 1)[1])
    if code.startswith("skill:"):
        return f"the question fails the requested spatial skill: {code.split(':', 1)[1]}"
    if code == "critic_rejected" and critic_detail is not None:
        failed = critic_detail["failed_dimensions"]
        return "critic failed " + ", ".join(failed) if failed else "the critic's overall verdict is fail"
    if code in ("exact_geometry_mismatch", "exact_geometry_unverified"):
        crosscheck = _mapping(candidate.get("crosscheck"))
        return _string(crosscheck.get("reason")) or _REJECTION_DETAILS[code]
    if code == "record_invalid":
        recorded = _string(_mapping(candidate.get("scores")).get("record_invalid"))
        return recorded or "the QA record failed schema validation"
    return _REJECTION_DETAILS.get(code, "")


def _rejection_reasons(candidate: dict[str, Any], critic_detail: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Every machine-readable reason this candidate was rejected, one per code/axis.

    Codes the pipeline recorded are listed first, then the critic's failing dimensions
    (which carry the prose the critic wrote for each axis), then a contradiction the
    exact cross-check found without adding its own code.
    """
    reasons: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def add(code: str, axis: str, detail: str = "", **extra: Any) -> None:
        if not code or (code, axis) in seen:
            return
        seen.add((code, axis))
        reason: dict[str, Any] = {"code": code, "axis": axis, "detail": detail}
        reason.update({key: value for key, value in extra.items() if value is not None})
        reasons.append(reason)

    for code in _string_list(candidate.get("rejection_codes")):
        add(code, _rejection_axis(code), _rejection_detail(code, candidate, critic_detail))
    if critic_detail is not None:
        for name, dimension in critic_detail["dimensions"].items():
            if dimension["passed"] is False:
                add(
                    f"critic_{name}",
                    "critic",
                    dimension["reason"],
                    score=dimension["score"],
                )
    crosscheck = _mapping(candidate.get("crosscheck"))
    if crosscheck.get("checked") is True and crosscheck.get("passed") is False:
        add("crosscheck_failed", "crosscheck", _string(crosscheck.get("reason")) or "")
    if not reasons and _string(candidate.get("status")) == "rejected":
        add("not_selected", "selection", _REJECTION_DETAILS["not_selected"])
    return reasons


def _solver_detail(candidate: dict[str, Any]) -> dict[str, Any] | None:
    """Blind-solver agreement, doubt, answer(s) and per-role runs from the candidate artifact."""
    solver = _mapping(candidate.get("solver_answer"))
    agreement = _string(candidate.get("agreement"))
    verification = _mapping(candidate.get("verification"))
    solver_runs = verification.get("solver_runs")
    if not solver and agreement is None and not solver_runs:
        return None
    symbolic = _mapping(solver.get("answer_symbolic"))
    confidence = _number(solver.get("confidence"))
    ambiguity_flags = _string_list(solver.get("ambiguity_flags"))
    ambiguous: bool | None = None
    if confidence is not None or ambiguity_flags:
        ambiguous = bool(ambiguity_flags) or (confidence is not None and confidence < LOW_CONFIDENCE_THRESHOLD)
    answers = {"agree": True, "disagree": False}
    runs = []
    for run in solver_runs if isinstance(solver_runs, list) else []:
        if not isinstance(run, dict):
            continue
        run_answer = _mapping(run.get("answer_symbolic"))
        runs.append(
            {
                "role": _string(run.get("role")),
                "provider": _string(run.get("provider")),
                "model": _string(run.get("model")),
                "agreement": _string(run.get("agreement")),
                "agreement_reason": _string(run.get("agreement_reason")),
                "confidence": _number(run.get("confidence")),
                "ambiguity_flags": _string_list(run.get("ambiguity_flags")),
                "answer_th": _string(run.get("answer_th")),
                "answer_type": _string(run_answer.get("type")),
                "answer_value": run_answer.get("value") if "value" in run_answer else None,
            }
        )
    return {
        "agreement": agreement,
        "agrees": answers.get(agreement or ""),
        "confidence": confidence,
        "ambiguity_flags": ambiguity_flags,
        "ambiguous": ambiguous,
        "answer_th": _string(solver.get("answer_th")),
        "answer_symbolic": solver.get("answer_symbolic") if "answer_symbolic" in solver else None,
        "answer_type": _string(symbolic.get("type")),
        "answer_value": symbolic.get("value") if "value" in symbolic else None,
        "reasoning_th": _string(solver.get("reasoning_th")),
        "runs": runs,
    }


def _artifact_normalization(candidate: dict[str, Any]) -> dict[str, Any] | None:
    """An explicit normalization result the artifact already carries, when it does."""
    for key in _NORMALIZATION_KEYS:
        block = _mapping(candidate.get(key))
        if block:
            return block
    contract = _mapping(candidate.get("answer_contract"))
    if not contract:
        return None
    nested = _mapping(contract.get("normalization")) or _mapping(contract.get("round_trip"))
    if nested:
        return nested
    if any(key in contract for key in ("canonical_type", "canonical_value", "round_trip_ok", "normalized_th")):
        return contract
    if "roundtrip_ok" not in contract and "roundtrip_detail" not in contract and "normalized" not in contract:
        return None
    normalized = _mapping(contract.get("normalized"))
    symbolic = _mapping(normalized.get("answer_symbolic"))
    return {
        "canonical_type": _string(symbolic.get("type")),
        "canonical_value": symbolic.get("value") if "value" in symbolic else None,
        "normalized_th": _string(normalized.get("answer_th")),
        "round_trip_ok": _boolean(contract.get("roundtrip_ok")),
        "round_trip_reason": _string(contract.get("roundtrip_detail")),
        "normalized": normalized or None,
        "source": "answer_contract",
    }


def _derived_normalization(answer_th: object, symbolic: object) -> dict[str, Any]:
    """Round-trip the candidate's Thai answer through the deterministic normalizer."""
    answer = _mapping(symbolic)
    symbolic_type = _string(answer.get("type"))
    block: dict[str, Any] = {
        "canonical_type": symbolic_type,
        "canonical_value": answer.get("value") if "value" in answer else None,
        "normalized_th": clean_surface(answer_th) if isinstance(answer_th, str) and answer_th.strip() else None,
        "parsed": None,
        "round_trip_ok": None,
        "round_trip_reason": "",
        "source": "derived",
    }
    if not isinstance(answer_th, str) or not answer_th.strip():
        block["round_trip_reason"] = "the candidate carries no answer_th to normalize"
        return block
    try:
        answer_type = AnswerType(str(symbolic_type))
    except ValueError:
        block["round_trip_reason"] = f"the answer type {symbolic_type!r} is not in the answer ontology"
        return block
    try:
        parsed = parse_answer(answer_th, answer_type)
    except (TypeError, ValueError) as error:
        block["round_trip_reason"] = f"normalization failed: {error}"
        return block
    if parsed is None:
        block["round_trip_ok"] = False
        block["round_trip_reason"] = f"answer_th {answer_th!r} does not normalize to a {answer_type.value} answer"
        return block
    decoded = parsed.to_dict()
    block["parsed"] = decoded
    block["canonical_type"] = decoded["type"]
    block["canonical_value"] = decoded["value"]
    gold = SymbolicAnswer(
        type=answer_type,
        value=answer.get("value"),
        label_th=_string(answer.get("label_th")),
    )
    try:
        equal = answers_equal(parsed, gold)
    except (TypeError, ValueError):
        equal = False
    block["round_trip_ok"] = bool(equal)
    block["round_trip_reason"] = (
        "the Thai answer normalizes to the artifact symbolic answer"
        if equal
        else f"the Thai answer normalizes to {decoded} but the artifact answer is {dict(answer)}"
    )
    return block


def _answer_normalization(candidate: dict[str, Any]) -> dict[str, Any]:
    """The answer-normalization round trip, explicit when recorded, derived otherwise."""
    derived = _derived_normalization(candidate.get("answer_th"), candidate.get("answer_symbolic"))
    explicit = _artifact_normalization(candidate)
    if explicit is None:
        return derived
    round_trip_ok = _boolean(explicit.get("round_trip_ok"))
    if round_trip_ok is None:
        round_trip_ok = _boolean(explicit.get("round_trip"))
    canonical_value = explicit["canonical_value"] if "canonical_value" in explicit else explicit.get("value")
    if canonical_value is None:
        canonical_value = derived["canonical_value"]
    return {
        "canonical_type": _string(explicit.get("canonical_type"))
        or _string(explicit.get("expected_type"))
        or derived["canonical_type"],
        "canonical_value": canonical_value,
        "normalized_th": _string(explicit.get("normalized_th"))
        or _string(explicit.get("normalized"))
        or derived["normalized_th"],
        "parsed": explicit.get("parsed", derived["parsed"]),
        "round_trip_ok": round_trip_ok,
        "round_trip_reason": _string(explicit.get("round_trip_reason"))
        or _string(explicit.get("reason"))
        or _string(explicit.get("detail"))
        or derived["round_trip_reason"],
        "source": _string(explicit.get("source")) or "artifact",
    }


# ---------------------------------------------------------------------------
# Candidate evidence: usage accounting
# ---------------------------------------------------------------------------


def _call_usage(payload: object, *, calls: int | None = None) -> dict[str, Any] | None:
    """Token/cost accounting of one provider call, or None when the payload has none."""
    call = _mapping(payload)
    tokens_in = _integer(call.get("tokens_in"))
    tokens_out = _integer(call.get("tokens_out"))
    cost_usd = _cost(call.get("cost_usd"))
    if tokens_in is None and tokens_out is None and cost_usd is None:
        return None
    return {
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": cost_usd,
        "cost_estimated": cost_usd is not None,
        "calls": calls,
        "provider": _string(call.get("provider")),
        "model": _string(call.get("model")),
        "prompt_version": _string(call.get("prompt_version")),
    }


def _candidate_stage_usage(candidate: dict[str, Any], stage: str, fallback: object = None) -> dict[str, Any] | None:
    """Per-candidate solver/critic usage: the artifact's own split first, the QA call after."""
    usage = _call_usage(fallback, calls=1 if fallback else None)
    tokens_in = _integer(candidate.get(f"{stage}_tokens_in"))
    tokens_out = _integer(candidate.get(f"{stage}_tokens_out"))
    cost_usd = _cost(candidate.get(f"{stage}_cost_usd"))
    if tokens_in is None and tokens_out is None and cost_usd is None:
        return usage
    if usage is None:
        usage = {"provider": None, "model": None, "prompt_version": None}
    usage.update(
        {
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": cost_usd,
            "cost_estimated": cost_usd is not None,
            "calls": 1,
        }
    )
    return usage


def _candidate_generation_usage(candidate: dict[str, Any]) -> dict[str, Any] | None:
    """A generation call the candidate artifact may carry itself (image-scoped call)."""
    usage = _call_usage(candidate.get("generator_call")) or _call_usage(candidate.get("generation"))
    if usage is not None:
        return usage
    tokens_in = _integer(candidate.get("generator_tokens_in"))
    tokens_out = _integer(candidate.get("generator_tokens_out"))
    cost_usd = _cost(candidate.get("generator_cost_usd"))
    if tokens_in is None and tokens_out is None and cost_usd is None:
        return None
    return {
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_usd": cost_usd,
        "cost_estimated": cost_usd is not None,
        "calls": None,
        "provider": None,
        "model": None,
        "prompt_version": None,
    }


def _sum_usage(parts: Sequence[object], *, scope: str | None = None) -> dict[str, Any] | None:
    """Sum token/cost accounting over usage blocks; None when no part carries any."""
    present = [part for part in parts if isinstance(part, dict)]
    if not present:
        return None

    def total(key: str) -> float | int | None:
        values = [
            part[key]
            for part in present
            if isinstance(part.get(key), int | float) and not isinstance(part.get(key), bool)
        ]
        return sum(values) if values else None

    cost = total("cost_usd")
    calls = total("calls")
    return {
        "tokens_in": total("tokens_in"),
        "tokens_out": total("tokens_out"),
        "cost_usd": round(cost, 6) if isinstance(cost, float) else cost,
        "cost_estimated": cost is not None,
        "calls": int(calls) if calls is not None else None,
        "scope": scope,
    }


def _candidate_usage(candidate: dict[str, Any], matched_record: dict[str, Any] | None) -> dict[str, Any]:
    """The candidate's solver/critic accounting, from the artifact then the matched QA call."""
    vlm = _mapping(_mapping(matched_record).get("vlm"))
    solver = _candidate_stage_usage(candidate, "solver", _mapping(vlm.get("solver")).get("call"))
    critic = _candidate_stage_usage(candidate, "critic", _mapping(vlm.get("critic")).get("call"))
    verification_calls = _integer(_mapping(candidate.get("verification")).get("calls"))
    if solver is not None and verification_calls is not None:
        solver = {**solver, "calls": verification_calls}
    return {"solver": solver, "critic": critic, "candidate_total": _sum_usage([solver, critic], scope="candidate")}


def _image_usage(
    new_records: Sequence[dict[str, Any]],
    candidates: Sequence[dict[str, Any]],
    candidate_usages: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Image-scoped generation plus every candidate's solver/critic calls for one image."""
    generation = None
    for record in new_records:
        generation = _call_usage(_mapping(_mapping(record).get("vlm")).get("generator"))
        if generation is not None:
            break
    if generation is None:
        for candidate in candidates:
            generation = _candidate_generation_usage(candidate)
            if generation is not None:
                break
    if generation is not None:
        generation = {**generation, "scope": "image"}
    solver = _sum_usage([usage.get("solver") for usage in candidate_usages], scope="candidate")
    critic = _sum_usage([usage.get("critic") for usage in candidate_usages], scope="candidate")
    total = _sum_usage([generation, solver, critic], scope="image")
    return {
        "generation": generation,
        "solver": solver,
        "critic": critic,
        "candidate_total": _sum_usage([solver, critic], scope="candidate"),
        "total": total,
        "candidates": len(candidates),
    }


# ---------------------------------------------------------------------------
# Candidate metadata
# ---------------------------------------------------------------------------


def _difficulty_metadata(candidate: dict[str, Any]) -> dict[str, Any]:
    """Requested difficulty tier and skill against the difficulty actually served."""
    request = _mapping(candidate.get("request"))
    requested_tier = _string(candidate.get("requested_difficulty")) or _string(request.get("difficulty"))
    requested_skill = _string(candidate.get("requested_skill")) or _string(request.get("skill"))
    served_band = _string(candidate.get("difficulty_band"))
    served_skill = _string(candidate.get("task_type"))
    axes = candidate.get("difficulty_axes")
    axis_record = axes if isinstance(axes, dict) else None
    return {
        "requested_tier": requested_tier,
        "served_band": served_band,
        "tier_matches": None if requested_tier is None or served_band is None else requested_tier == served_band,
        "requested_skill": requested_skill,
        "served_skill": served_skill,
        "skill_matches": None if requested_skill is None or served_skill is None else requested_skill == served_skill,
        "supported_band": _string(_mapping(axis_record).get("supported_band")),
        "accepted": _boolean(_mapping(axis_record).get("accepted")),
        "blocking_codes": _string_list(_mapping(axis_record).get("blocking_codes")),
        "axes": axis_record,
    }


def _selection_metadata(candidate: dict[str, Any], rejection_reasons: list[dict[str, Any]]) -> dict[str, Any]:
    """Automated selection outcome: status, generation index and the selection score."""
    status = _string(candidate.get("status"))
    scores = _mapping(candidate.get("scores"))
    return {
        "status": status,
        "automated_selected": status == "selected",
        "candidate_index": _integer(candidate.get("candidate_index")),
        "candidates_generated": _integer(candidate.get("candidates_generated")),
        "rank_score": _number(scores.get("rank_score")),
        "rejection_reason_count": len(rejection_reasons),
    }


def _candidate_metadata(
    candidate: dict[str, Any],
    image: dict[str, Any],
    config_label: str,
    *,
    usage: dict[str, Any] | None = None,
    image_usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Machine-readable candidate evidence for one new QC variant.

    The original candidate keys stay first and unchanged; the enrichment block adds
    rejection axes, critic dimensions, solver doubt, the normalization round trip,
    per-stage usage, requested-vs-served difficulty and the automated selection status.
    Missing artifact fields stay None/empty instead of being guessed.
    """
    content = _mapping(image.get("content"))
    critic = candidate.get("critic")
    critic_detail = _critic_detail(critic)
    reasons = _rejection_reasons(candidate, critic_detail)
    usage_block = {
        "generation": _mapping(image_usage).get("generation"),
        "solver": _mapping(usage).get("solver"),
        "critic": _mapping(usage).get("critic"),
        "candidate_total": _mapping(_mapping(usage).get("candidate_total")),
        "image": image_usage,
    }
    candidate_cost = _cost(candidate.get("cost_usd"))
    if candidate_cost is None:
        candidate_cost = _number(_mapping(usage_block["candidate_total"]).get("cost_usd")) or 0.0
    return {
        "config": candidate.get("config_label", config_label),
        "generator_model": candidate.get("generator_model"),
        "solver_model": candidate.get("solver_model"),
        "critic_model": candidate.get("critic_model"),
        "domain": candidate.get("domain") or image.get("domain"),
        "task_type": candidate.get("task_type"),
        "difficulty_band": candidate.get("difficulty_band"),
        "reasoning_primitives": list(candidate.get("reasoning_primitives") or []),
        "operation_steps": list(candidate.get("operation_steps") or []),
        "generator_reasoning": candidate.get("reasoning_th", ""),
        "answer_symbolic": candidate.get("answer_symbolic"),
        "solver_answer": candidate.get("solver_answer"),
        "critic": candidate.get("critic"),
        "deterministic_checks": {
            "crosscheck": candidate.get("crosscheck"),
            "rejection_codes": list(candidate.get("rejection_codes") or []),
            "style_flags": list(candidate.get("style_flags") or []),
        },
        "candidate_rank": candidate.get("candidate_index"),
        "candidates_generated": candidate.get("candidates_generated"),
        "cost_usd": candidate_cost,
        "image_path": candidate.get("image_path") or content.get("storage_path"),
        "source_url": image.get("source_url") or content.get("source_url"),
        "rejection_reasons": reasons,
        "critic_detail": critic_detail,
        "solver": _solver_detail(candidate),
        "answer_normalization": _answer_normalization(candidate),
        "answer_contract": (
            candidate.get("answer_contract") if isinstance(candidate.get("answer_contract"), dict) else None
        ),
        "verification": (candidate.get("verification") if isinstance(candidate.get("verification"), dict) else None),
        "scores": dict(candidate.get("scores") or {}),
        "difficulty": _difficulty_metadata(candidate),
        "selection": _selection_metadata(candidate, reasons),
        "uncertainty_flags": list(candidate.get("uncertainty_flags") or []),
        "reference_frame": candidate.get("reference_frame"),
        "reasoning_depth": _integer(candidate.get("reasoning_depth")),
        "grounded_labels": list(candidate.get("grounded_labels") or []),
        "visual_evidence": list(candidate.get("visual_evidence") or []),
        "usage": usage_block,
    }


# ---------------------------------------------------------------------------
# Human review: ratings CSV / JSONL join
# ---------------------------------------------------------------------------


def _read_rating(value: object, field: str, where: str) -> int | None:
    """A 1-5 rating from a review export; None when the cell is empty."""
    if value is None or value == "":
        return None
    rating: int
    if isinstance(value, bool):
        raise ValueError(f"{where}: {field} {value!r} is not a 1-5 rating")
    if isinstance(value, int):
        rating = value
    elif isinstance(value, str) and value.strip().isdigit():
        rating = int(value.strip())
    else:
        raise ValueError(f"{where}: {field} {value!r} is not a 1-5 rating")
    if rating not in range(1, 6):
        raise ValueError(f"{where}: {field} {rating} is outside 1-5")
    return rating


def _read_preference(value: object, where: str) -> str | None:
    """The old/new/equal preference of a review row, or None when unreviewed."""
    if value is None or value == "":
        return None
    if value not in ("old", "new", "equal"):
        raise ValueError(f"{where}: preference {value!r} is not old/new/equal")
    return str(value)


def _read_flags(value: object) -> list[str]:
    if isinstance(value, list):
        return [flag for flag in value if isinstance(flag, str) and flag]
    if isinstance(value, str):
        return [flag.strip() for flag in value.replace(",", ";").split(";") if flag.strip()]
    return []


def _rating_record(row: dict[str, Any], *, source: str, where: str) -> dict[str, Any] | None:
    """Normalize one CSV or JSONL review row; None for a row that rates no pair."""
    pair_id = _string(row.get("pair_id"))
    if pair_id is None:
        return None
    old_rating = _read_rating(row.get("old_rating", row.get("rating_old")), "old_rating", where)
    new_rating = _read_rating(row.get("new_rating", row.get("rating_new")), "new_rating", where)
    preference = _read_preference(row.get("preference"), where)
    flags = _read_flags(row.get("flags"))
    comment = row.get("comment") if isinstance(row.get("comment"), str) else ""
    updated_at = _string(row.get("updated_at"))
    reviewed = bool(updated_at or old_rating or new_rating or preference or flags or comment.strip())
    return {
        "pair_id": pair_id,
        "image_id": _string(row.get("image_id")),
        "config": _string(row.get("config")),
        "question": _string(row.get("new_question")),
        "old_question": _string(row.get("old_question")),
        "status": _string(row.get("status")),
        "old_rating": old_rating,
        "new_rating": new_rating,
        "preference": preference,
        "flags": flags,
        "comment": comment.strip(),
        "updated_at": updated_at,
        "reviewed": reviewed,
        "source": source,
    }


def _read_ratings_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [field for field in ("pair_id",) if field not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: ratings CSV is missing column(s) {missing}")
        records = []
        for line_number, row in enumerate(reader, start=2):
            record = _rating_record(dict(row), source="csv", where=f"{path}:{line_number}")
            if record is not None:
                records.append(record)
    return records


def _read_ratings_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON ({error.msg})") from error
        if not isinstance(payload, dict):
            continue
        record = _rating_record(payload, source="jsonl", where=f"{path}:{line_number}")
        if record is not None:
            records.append(record)
    return records


class RatingsLog:
    """A loaded review export, joined to comparison pairs without inventing a default."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"ratings file {path} does not exist")
        self.path = path
        self.format = "csv" if path.suffix.lower() == ".csv" else "jsonl"
        rows = _read_ratings_csv(path) if self.format == "csv" else _read_ratings_jsonl(path)
        # Append-only logs keep the last write for one pair; a CSV has one row per pair.
        self.rows = rows
        self._by_pair_id: dict[str, dict[str, Any]] = {}
        self._by_suffix: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._by_question: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self._by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            self._by_pair_id[row["pair_id"]] = row
            parts = row["pair_id"].split("::")
            if len(parts) > 1:
                self._by_suffix["::".join(parts[1:])].append(row)
            if row["image_id"]:
                self._by_image[row["image_id"]].append(row)
            if row["image_id"] and row["question"]:
                self._by_question[(row["image_id"], _question_key(row["question"]))].append(row)

    def summary(self) -> dict[str, Any]:
        """What the review export holds, before any pair is joined to it."""
        return {
            "path": str(self.path),
            "format": self.format,
            "rows": len(self.rows),
            "reviewed_rows": sum(1 for row in self.rows if row["reviewed"]),
        }

    def _config_matches(self, row: dict[str, Any], config_label: str) -> bool:
        config = row["config"]
        return config is None or not config_label or config == config_label

    @staticmethod
    def _unique(rows: Sequence[dict[str, Any]]) -> dict[str, Any] | None:
        """One row when the match is unambiguous; None when several rows claim it."""
        return rows[0] if len(rows) == 1 else None

    def match(
        self,
        *,
        pair_id: str,
        image_id: str,
        config_label: str,
        new_question: str,
        old_question: str,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Find the review row for one pair: pair id, then image + question, then image."""
        row = self._by_pair_id.get(pair_id)
        if row is not None:
            return row, "pair_id"
        if config_label:
            row = self._by_pair_id.get(f"{config_label}::{pair_id}")
            if row is not None:
                return row, "config_pair_id"
        by_suffix = [row for row in self._by_suffix.get(pair_id, []) if self._config_matches(row, config_label)]
        row = self._unique(by_suffix)
        if row is not None:
            return row, "config_pair_id"
        if image_id and new_question:
            key = (image_id, _question_key(new_question))
            candidates = [row for row in self._by_question.get(key, []) if self._config_matches(row, config_label)]
            row = self._unique(candidates)
            if row is not None:
                return row, "image_question"
        if image_id and old_question:
            candidates = [
                row
                for row in self._by_image.get(image_id, [])
                if row["old_question"]
                and _question_key(row["old_question"]) == _question_key(old_question)
                and self._config_matches(row, config_label)
            ]
            row = self._unique(candidates)
            if row is not None:
                return row, "image_old_question"
        if image_id:
            rejected = [
                row
                for row in self._by_image.get(image_id, [])
                if row["status"] in ("image_rejected", None) and self._config_matches(row, config_label)
            ]
            row = self._unique(rejected)
            if row is not None:
                return row, "image"
        return None, None


def _human_review(
    row: dict[str, Any],
    match_kind: str | None,
    *,
    automated_status: str | None,
) -> dict[str, Any]:
    """The review fields one pair actually has, with acceptance derived from preference only."""
    preference = row["preference"]
    acceptance = {"new": "accepted", "old": "rejected", "equal": "equal"}.get(preference or "")
    matches: bool | None = None
    if automated_status in ("selected", "rejected") and preference in ("old", "new"):
        automated_selected = automated_status == "selected"
        matches = automated_selected == (preference == "new")
    return {
        "source": row["source"],
        "match": match_kind,
        "pair_id": row["pair_id"],
        "reviewed": row["reviewed"],
        "old_rating": row["old_rating"],
        "new_rating": row["new_rating"],
        "preference": preference,
        "flags": list(row["flags"]),
        "comment": row["comment"],
        "updated_at": row["updated_at"],
        "human_acceptance": acceptance,
        "automated_status": automated_status,
        "automated_matches_human": matches,
    }


def _attach_human_review(
    variant: dict[str, Any],
    row: dict[str, Any] | None,
    match_kind: str | None,
) -> None:
    """Put a matched review under the new variant's metadata; leave the variant alone when unmatched."""
    if row is None:
        return
    metadata = variant.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    metadata["human_review"] = _human_review(row, match_kind, automated_status=_string(variant.get("status")))
    variant["metadata"] = metadata


# ---------------------------------------------------------------------------
# Comparison assembly
# ---------------------------------------------------------------------------


def _match_new_records(
    new_records: Sequence[dict[str, Any]], selected_candidates: Sequence[dict[str, Any]]
) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Pair each new QA row with the selected candidate it was built from, by question text."""
    matched: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    used: set[int] = set()
    for new_record in new_records:
        candidate = None
        for position, selected in enumerate(selected_candidates):
            if position in used:
                continue
            if selected.get("question_th") == new_record.get("question_th"):
                candidate = selected
                used.add(position)
                break
        matched.append((new_record, candidate))
    return matched


def build_comparison(
    *,
    pilot_dir: Path,
    old_qa_path: Path,
    new_qa_path: Path,
    out_dir: Path,
    all_pilot_images: bool = False,
    outputs_dir: Path | None = None,
    candidates_path: Path | None = None,
    config_label: str = "vlm_first",
    ratings_path: Path | None = None,
) -> dict[str, Any]:
    pilot_rows = _load_jsonl(pilot_dir / "pilot_images.jsonl")
    if not pilot_rows:
        raise FileNotFoundError(f"{pilot_dir}/pilot_images.jsonl is missing")
    image_rows = {row["image_id"]: row for row in pilot_rows}
    old_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _load_jsonl(old_qa_path):
        old_by_image[row["image_id"]].append(row)
    new_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _load_jsonl(new_qa_path):
        new_by_image[row["image_id"]].append(row)
    question_rejections: dict[str, list[dict[str, Any]]] = defaultdict(list)
    image_rejections: dict[str, dict[str, Any]] = {}
    if outputs_dir is not None:
        for row in _load_jsonl(outputs_dir / "vlm_question_rejections.jsonl"):
            question_rejections[row.get("image_id", "")].append(row)
        for row in _load_jsonl(outputs_dir / "vlm_image_rejections.jsonl"):
            image_rejections[row.get("image_id", "")] = row
    candidates_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if candidates_path is not None:
        for candidate in _load_jsonl(candidates_path):
            candidates_by_image[str(candidate.get("image_id", ""))].append(candidate)
    ratings = RatingsLog(ratings_path) if ratings_path is not None else None
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs: list[dict[str, Any]] = []
    image_usages: dict[str, dict[str, Any]] = {}
    ratings_matched = 0
    ratings_unmatched = 0
    candidate_variants = 0
    pair_image_ids = set(old_by_image) | set(new_by_image) if all_pilot_images else set(old_by_image)
    for image_id in sorted(pair_image_ids):
        row = image_rows.get(image_id)
        if row is None:
            continue
        previews = _preview(row["image"], pilot_dir, out_dir, image_id)
        if not previews:
            continue
        old_records = old_by_image.get(image_id, [])[:1]
        candidates = candidates_by_image.get(image_id, [])
        selected_candidates = [candidate for candidate in candidates if candidate.get("status") == "selected"]
        rejected_candidates = [candidate for candidate in candidates if candidate.get("status") == "rejected"][:3]
        new_records = new_by_image.get(image_id, [])[:3]
        matched_records = _match_new_records(new_records, selected_candidates)
        record_by_candidate = {id(match): record for record, match in matched_records if match is not None}
        candidate_usages = [
            _candidate_usage(candidate, record_by_candidate.get(id(candidate))) for candidate in candidates
        ]
        usage_by_candidate = {
            id(candidate): candidate_usages[position] for position, candidate in enumerate(candidates)
        }
        image_usage = _image_usage(new_records, candidates, candidate_usages) if candidates else None
        new_variants: list[dict[str, Any]] = []
        for new_record, match in matched_records:
            variant: dict[str, Any] = {
                "qa": new_record,
                "label": f"new ({config_label})",
                "status": "selected",
            }
            if match is not None:
                variant["metadata"] = _candidate_metadata(
                    match,
                    row["image"],
                    config_label,
                    usage=usage_by_candidate[id(match)],
                    image_usage=image_usage,
                )
            new_variants.append(variant)
        for candidate in rejected_candidates:
            codes = list(candidate.get("rejection_codes") or [])
            new_variants.append(
                {
                    "qa": _candidate_qa(candidate, image_id),
                    "label": _rejection_label(codes, []),
                    "status": "rejected",
                    "metadata": _candidate_metadata(
                        candidate,
                        row["image"],
                        config_label,
                        usage=usage_by_candidate[id(candidate)],
                        image_usage=image_usage,
                    ),
                }
            )
        if not new_variants:
            rejected = question_rejections.get(image_id, [])[:1]
            for rejection in rejected:
                new_variants.append(
                    _text_variant(
                        str(rejection.get("question_th", "—")),
                        "rejected by the VLM pipeline: " + str(rejection.get("code", "rejected")),
                        _rejection_label(
                            [str(code) for code in rejection.get("rejection_codes", [])],
                            [str(name) for name in rejection.get("failed_dimensions", [])],
                        ),
                    )
                )
        if not new_variants:
            image_rejection = image_rejections.get(image_id)
            if image_rejection is not None:
                variant = _text_variant(
                    "—",
                    str(image_rejection.get("detail", "image rejected")),
                    f"new (image {image_rejection.get('code', 'rejected')})",
                )
                variant["status"] = "image_rejected"
                new_variants.append(variant)
        if not new_variants:
            new_variants.append(_placeholder_qa_variant())
        if image_usage is not None:
            image_usages[image_id] = image_usage
        if not old_records:
            old_records = [_placeholder_qa(image_id, "no deterministic question for this image")]
        for position, new_variant in enumerate(new_variants):
            pair_id = f"{image_id}::{position}"
            variant_qa = _mapping(new_variant.get("qa"))
            if ratings is not None:
                review, match_kind = ratings.match(
                    pair_id=pair_id,
                    image_id=image_id,
                    config_label=config_label,
                    new_question=str(variant_qa.get("question_th") or ""),
                    old_question=str(old_records[0].get("question_th") or ""),
                )
                _attach_human_review(new_variant, review, match_kind)
                if review is None:
                    ratings_unmatched += 1
                else:
                    ratings_matched += 1
            if isinstance(new_variant.get("metadata"), dict):
                candidate_variants += 1
            pairs.append(
                {
                    "pair_id": pair_id,
                    "image_id": image_id,
                    "image": row["image"],
                    "thumb": previews["thumb"],
                    "full": previews.get("full", previews["thumb"]),
                    "stratum": row.get("stratum"),
                    "variant_a": {"qa": old_records[0], "label": "old (deterministic)"},
                    "variant_b": new_variant,
                }
            )
    comparison_path = out_dir / "comparison.jsonl"
    comparison_path.write_text(
        "".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs), encoding="utf-8"
    )
    loaded_candidates = [candidate for candidates in candidates_by_image.values() for candidate in candidates]
    meta: dict[str, Any] = {
        "pairs": len(pairs),
        "images": len({pair["image_id"] for pair in pairs}),
        "old_records": sum(len(value) for value in old_by_image.values()),
        "new_records": sum(len(value) for value in new_by_image.values()),
        "comparison": str(comparison_path),
        "candidates": {
            "loaded": len(loaded_candidates),
            "selected": sum(1 for candidate in loaded_candidates if candidate.get("status") == "selected"),
            "rejected": sum(1 for candidate in loaded_candidates if candidate.get("status") == "rejected"),
            "pair_variants": candidate_variants,
        },
        "usage": {
            "generation": _sum_usage([usage.get("generation") for usage in image_usages.values()], scope="image"),
            "solver": _sum_usage([usage.get("solver") for usage in image_usages.values()], scope="candidate"),
            "critic": _sum_usage([usage.get("critic") for usage in image_usages.values()], scope="candidate"),
            "total": _sum_usage([usage.get("total") for usage in image_usages.values()], scope="image"),
        },
    }
    if ratings is not None:
        meta["ratings"] = {
            **ratings.summary(),
            "matched_pairs": ratings_matched,
            "unmatched_pairs": ratings_unmatched,
        }
    (out_dir / "comparison_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--old-qa", type=Path, required=True)
    parser.add_argument("--new-qa", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=None,
        help="vlm_generate output dir for rejection diagnostics",
    )
    parser.add_argument("--candidates", type=Path, default=None, help="vlm_candidates.jsonl from the run")
    parser.add_argument("--config-label", default="vlm_first", help="configuration label shown in QC")
    parser.add_argument(
        "--ratings",
        type=Path,
        default=None,
        help="comparison review export (CSV) or review server ratings JSONL to join by pair id/image/question",
    )
    parser.add_argument(
        "--all-pilot-images",
        action="store_true",
        help="pair every pilot image too, not only the images with deterministic reference questions",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    meta = build_comparison(
        pilot_dir=args.pilot_dir.resolve(),
        old_qa_path=args.old_qa.resolve(),
        new_qa_path=args.new_qa.resolve(),
        out_dir=args.out_dir.resolve(),
        all_pilot_images=args.all_pilot_images,
        outputs_dir=args.outputs_dir.resolve() if args.outputs_dir else None,
        candidates_path=args.candidates.resolve() if args.candidates else None,
        config_label=args.config_label,
        ratings_path=args.ratings.resolve() if args.ratings else None,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
