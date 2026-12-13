"""Independent multi-model silver assessment of VLM QA candidates.

Assessment is intentionally blind: each assessor sees the image and the Thai question
only, never the generator answer, solver output, critic verdict or production validator
decision. Multiple independent model families answer and rate the candidate; majority
agreement forms a confidence-qualified silver label, and split/low-confidence cases are
adjudicated by one more fresh model or quarantined. Silver labels are automated review
evidence, not human ground truth.

    python -m scripts.silver_assess --candidates data_store/qc_validator/candidates.json \
        --images-dir data_store/qc_validator --out-dir data_store/silver_assessment \
        --assessors qwen,gemini,deepseek --concurrency 4
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thai_spatial.rewards.normalization import answers_equal, parse_answer
from thai_spatial.schemas.qa import AnswerType, SymbolicAnswer
from thai_spatial.vlm.contracts import VisionRequest
from thai_spatial.vlm.providers import ProviderConfig, build_client

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_ENV_PATH = _PROJECT_ROOT / ".secrets" / "vlm.env"

#: Candidate answer shapes shown to assessors (shape only; never the answer value).
_ANSWER_SHAPE = {
    "boolean": '{"type": "boolean", "value": true|false}',
    "count": '{"type": "count", "value": <non-negative integer>}',
    "direction": '{"type": "direction", "value": "left|right|front|behind|above|below"}',
    "label": '{"type": "label", "value": "<Thai label>", "label_th": "<Thai surface>"}',
    "ordered": '{"type": "ordered", "value": ["<Thai item>", "..."]}',
    "set": '{"type": "set", "value": ["<Thai item>", "..."]}',
}

DEFAULT_ASSESSORS: dict[str, dict[str, Any]] = {
    "qwen": {
        "provider": "openrouter",
        "model": "qwen/qwen4-35b-a3b",
        "reasoning_enabled": False,
        "max_tokens": 1600,
        "price_input_per_mtok": 0.024,
        "price_output_per_mtok": 0.144,
    },
    "gemini": {
        "provider": "openrouter",
        "model": "google/gemini-4-carbon",
        "reasoning_enabled": None,
        "max_tokens": 6000,
        "price_input_per_mtok": 4.0,
        "price_output_per_mtok": 20.0,
    },
    "deepseek": {
        "provider": "nebius",
        "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "reasoning_enabled": False,
        "max_tokens": 2500,
        "price_input_per_mtok": 0.3,
        "price_output_per_mtok": 1.2,
    },
    "glm": {
        "provider": "openrouter",
        "model": "z-ai/glm-5.3-flash",
        "reasoning_enabled": None,
        "max_tokens": 3000,
        "price_input_per_mtok": 0.06,
        "price_output_per_mtok": 0.36,
    },
}

_ADJUDICATOR = {
    "provider": "openrouter",
    "model": "qwen/qwen4-35b-a3b",
    "reasoning_enabled": False,
    "max_tokens": 2000,
}


def _load_env() -> None:
    if _ENV_PATH.is_file():
        for line in _ENV_PATH.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def _load_candidates(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("candidates") or []
    if not isinstance(payload, list):
        raise ValueError("candidate bundle must be a list or an object with a candidates list")
    return payload


def _answer_hint(candidate: dict[str, Any]) -> str:
    symbolic = candidate.get("answer_symbolic")
    if not isinstance(symbolic, dict):
        symbolic = (candidate.get("csv") or {}).get("new_answer_symbolic")
        if isinstance(symbolic, str):
            try:
                symbolic = json.loads(symbolic)
            except json.JSONDecodeError:
                symbolic = None
    answer_type = str((symbolic or {}).get("type") or "label")
    return _ANSWER_SHAPE.get(answer_type, _ANSWER_SHAPE["label"])


_SYSTEM = """You are a strict independent visual assessor for a Thai spatial-reasoning dataset.
You receive one image and one Thai question. You have NOT been told any proposed answer.
First solve the question from the image, then assess the question itself.

RULES:
- The answer must come only from the image. Do not assume a proposed answer exists.
- For all textual fields use Thai script; never insert other languages.
- Reason only about visible evidence; do not infer brands, identities or unseen objects.
- If the image cannot support the question, say so and lower visual_grounding_ok.
- ambiguity_flags: short codes for any second plausible reading (e.g. left_right_ambiguous,
  reference_not_visible, size_vs_depth_confusion). Use [] when the question is unambiguous.
- referenced_entities: every object you resolved, each
  {"label_th": "<Thai noun>", "attributes": ["<Thai qualifier>"]}; [] if none.
- reasoning_complexity must be easy, medium or hard based on the operations actually needed,
  not on rare vocabulary or sentence length.
- thai_naturalness is 1 (unnatural) to 5 (native, concise, correct classifier).
Return ONE JSON object, no markdown, no prose:
{"answer_th": "...", "answer_symbolic": <shape>, "confidence": 0.0-1.0,
 "ambiguity_flags": ["..."], "referenced_entities": [...],
 "visual_grounding_ok": true|false, "unsupported_claims": ["..."],
 "thai_naturalness": 1-5, "cultural_vocabulary_ok": true|false,
 "reasoning_complexity": "easy|medium|hard", "reasoning_operations": ["..."],
 "notes": "..."}"""


def _assessment_prompt(candidate: dict[str, Any]) -> str:
    question = candidate.get("question") or (candidate.get("csv") or {}).get("new_question")
    task_type = candidate.get("task_type") or (candidate.get("csv") or {}).get("task_type") or "relative_position"
    return (
        f"Thai question: {question}\n"
        f"Task type: {task_type}\n"
        f"Required answer_symbolic shape: {_answer_hint(candidate)}\n"
        "Solve it from the attached image and return the JSON assessment."
    )


def _extract_json(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, re.S)
        if match is None:
            raise ValueError("assessment response is not JSON") from None
        payload = json.loads(match.group(0))
    if not isinstance(payload, dict):
        raise ValueError("assessment JSON is not an object")
    return payload


def _unwrap(payload: dict[str, Any]) -> dict[str, Any]:
    """Unwrap a single-object wrapper some models add around the requested object."""
    if "answer_th" in payload:
        return payload
    nested = [value for value in payload.values() if isinstance(value, dict) and "answer_th" in value]
    return nested[0] if len(nested) == 1 else payload


def _string(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _flags(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _entities(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    result = []
    for item in value:
        if isinstance(item, dict) and isinstance(item.get("label_th"), str):
            result.append({"label_th": item["label_th"].strip(), "attributes": _flags(item.get("attributes"))})
    return result


def _parse_answer(answer_th: str, answer_type: str) -> SymbolicAnswer | None:
    try:
        return parse_answer(answer_th, AnswerType(answer_type))
    except (ValueError, TypeError):
        return None


def _matches_generator(payload: dict[str, Any], candidate: dict[str, Any]) -> bool | None:
    generator = candidate.get("answer_symbolic")
    if not isinstance(generator, dict):
        return None
    answer_type = str(generator.get("type") or "label")
    answer_th = _string(payload.get("answer_th"))
    if not answer_th:
        return None
    parsed = _parse_answer(answer_th, answer_type)
    if parsed is None:
        return None
    try:
        expected = SymbolicAnswer.from_dict(generator)
    except (ValueError, TypeError):
        return None
    try:
        return bool(answers_equal(parsed, expected))
    except (ValueError, TypeError):
        return None


@dataclass(frozen=True)
class AssessorCall:
    name: str
    ok: bool
    payload: dict[str, Any] | None
    error: str | None
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_seconds: float


def _run_assessor(
    name: str,
    config: dict[str, Any],
    candidate: dict[str, Any],
    image_path: Path,
    client: Any,
) -> AssessorCall:
    started = 0.0
    try:
        import time

        started = time.time()
        response = client.complete(
            VisionRequest(
                model=str(config["model"]),
                system_prompt=_SYSTEM,
                user_prompt=_assessment_prompt(candidate),
                image_path=str(image_path),
                temperature=0.0,
                max_tokens=int(config["max_tokens"]),
                metadata={"stage": "silver_assessment", "assessor": name},
            )
        )
        payload = _unwrap(_extract_json(response.text))
        return AssessorCall(
            name=name,
            ok=True,
            payload=payload,
            error=None,
            tokens_in=response.tokens_in,
            tokens_out=response.tokens_out,
            cost_usd=response.cost_usd,
            latency_seconds=time.time() - started,
        )
    except Exception as error:  # provider/parse failure is recorded, not fatal
        import time

        return AssessorCall(
            name=name,
            ok=False,
            payload=None,
            error=f"{type(error).__name__}: {str(error)[:300]}",
            tokens_in=0,
            tokens_out=0,
            cost_usd=0.0,
            latency_seconds=time.time() - started if started else 0.0,
        )


def _build_assessors(names: Sequence[str]) -> tuple[list[tuple[str, dict[str, Any], Any]], list[str]]:
    calls: list[tuple[str, dict[str, Any], Any]] = []
    errors: list[str] = []
    for name in names:
        config = DEFAULT_ASSESSORS.get(name)
        if config is None:
            errors.append(f"unknown assessor {name}")
            continue
        try:
            client = build_client(
                ProviderConfig(
                    name=str(config["provider"]),
                    model=str(config["model"]),
                    reasoning_enabled=config.get("reasoning_enabled"),
                    timeout_seconds=240.0,
                    max_retries=2,
                    price_input_per_mtok=float(config.get("price_input_per_mtok", 0.0)),
                    price_output_per_mtok=float(config.get("price_output_per_mtok", 0.0)),
                )
            )
        except Exception as error:
            errors.append(f"{name}: {error}")
            continue
        calls.append((name, config, client))
    return calls, errors


def _adjudicate(
    candidate: dict[str, Any],
    image_path: Path,
    assessments: list[AssessorCall],
) -> AssessorCall | None:
    """Ask one fresh model which independent answer is visually correct (no generator answer)."""
    observations = []
    for call in assessments:
        if call.ok and call.payload:
            observations.append(
                {
                    "answer_th": _string(call.payload.get("answer_th")),
                    "confidence": _float(call.payload.get("confidence")),
                    "ambiguity_flags": _flags(call.payload.get("ambiguity_flags")),
                }
            )
    if not observations:
        return None
    try:
        client = build_client(
            ProviderConfig(
                name=str(_ADJUDICATOR["provider"]),
                model=str(_ADJUDICATOR["model"]),
                reasoning_enabled=_ADJUDICATOR.get("reasoning_enabled"),
                timeout_seconds=240.0,
                max_retries=1,
                price_input_per_mtok=0.024,
                price_output_per_mtok=0.144,
            )
        )
        question = candidate.get("question") or (candidate.get("csv") or {}).get("new_question")
        prompt = (
            "You are a fresh adjudicator. Inspect the image and the Thai question. "
            "These are independent answers from other assessors (they did not see each other):\n"
            f"{json.dumps(observations, ensure_ascii=False)}\n"
            f"Question: {question}\n"
            "Decide the visually correct answer yourself. Return ONLY JSON: "
            '{"answer_th":"...","confidence":0.0-1.0,"ambiguous":true|false,'
            '"reason":"...","correct_independent_index":<index or null>}'
        )
        response = client.complete(
            VisionRequest(
                model=str(_ADJUDICATOR["model"]),
                system_prompt="You are a careful visual adjudicator for Thai spatial questions.",
                user_prompt=prompt,
                image_path=str(image_path),
                temperature=0.0,
                max_tokens=int(_ADJUDICATOR["max_tokens"]),
                metadata={"stage": "silver_adjudication"},
            )
        )
        payload = _unwrap(_extract_json(response.text))
        return AssessorCall(
            name="adjudicator",
            ok=True,
            payload=payload,
            error=None,
            tokens_in=response.tokens_in,
            tokens_out=response.tokens_out,
            cost_usd=response.cost_usd,
            latency_seconds=response.latency_seconds,
        )
    except Exception as error:
        return AssessorCall(
            name="adjudicator",
            ok=False,
            payload=None,
            error=f"{type(error).__name__}: {str(error)[:300]}",
            tokens_in=0,
            tokens_out=0,
            cost_usd=0.0,
            latency_seconds=0.0,
        )


def _silver_label(
    candidate: dict[str, Any],
    assessments: list[AssessorCall],
    adjudicator: AssessorCall | None,
) -> dict[str, Any]:
    valid = [call for call in assessments if call.ok and call.payload]
    matches = [_matches_generator(call.payload or {}, candidate) for call in valid]
    usable = [value for value in matches if value is not None]
    correct_votes = sum(1 for value in usable if value)
    incorrect_votes = sum(1 for value in usable if value is False)
    if correct_votes >= 2 and correct_votes > incorrect_votes:
        verdict = "correct"
    elif incorrect_votes >= 2 and incorrect_votes > correct_votes:
        verdict = "incorrect"
    else:
        verdict = "unsure"
    adjudicated = None
    if adjudicator is not None and adjudicator.ok and adjudicator.payload:
        adjudicated = _matches_generator(adjudicator.payload, candidate)
        if verdict == "unsure" and adjudicated is not None:
            verdict = "correct" if adjudicated else "incorrect"
    ambiguity_votes = sum(1 for call in valid if _flags((call.payload or {}).get("ambiguity_flags")))
    ambiguous = ambiguity_votes >= max(2, (len(valid) + 1) // 2)
    thai_scores = [_float((call.payload or {}).get("thai_naturalness"), 0.0) for call in valid]
    thai_scores = [score for score in thai_scores if score > 0]
    grounding_votes = sum(1 for call in valid if (call.payload or {}).get("visual_grounding_ok") is True)
    grounding_ok = bool(valid) and grounding_votes >= max(2, (len(valid) + 1) // 2)
    complexity = (
        Counter(str((call.payload or {}).get("reasoning_complexity") or "unknown") for call in valid).most_common(1)[
            0
        ][0]
        if valid
        else "unknown"
    )
    unsupported = sorted({claim for call in valid for claim in _flags((call.payload or {}).get("unsupported_claims"))})
    split = correct_votes > 0 and incorrect_votes > 0
    disagreement = split
    unresolved_split = split and adjudicated is None
    quarantine = (
        verdict == "unsure" or len(usable) < 2 or unresolved_split or bool(unsupported) or (valid and not grounding_ok)
    )
    return {
        "candidate_id": candidate.get("candidate_id") or candidate.get("pair_id"),
        "image_id": candidate.get("image_id"),
        "config": candidate.get("config"),
        "status": candidate.get("status"),
        "question": candidate.get("question") or (candidate.get("csv") or {}).get("new_question"),
        "generator_answer_th": candidate.get("answer_th") or (candidate.get("csv") or {}).get("new_answer_th"),
        "generator_answer_symbolic": candidate.get("answer_symbolic"),
        "verdict": verdict,
        "correct": True if verdict == "correct" else False if verdict == "incorrect" else None,
        "ambiguous": ambiguous,
        "thai_quality": round(sum(thai_scores) / len(thai_scores), 2) if thai_scores else None,
        "actual_difficulty": complexity,
        "grounding_ok": grounding_ok if valid else None,
        "unsupported_claims": unsupported,
        "disagreement": disagreement,
        "quarantine": quarantine,
        "valid_assessors": len(valid),
        "assessor_matches": {
            call.name: match for call, match in zip(valid, matches, strict=True) if match is not None
        },
        "assessors": [
            {
                "name": call.name,
                "ok": call.ok,
                "error": call.error,
                "answer_th": _string((call.payload or {}).get("answer_th")),
                "confidence": _float((call.payload or {}).get("confidence")),
                "ambiguity_flags": _flags((call.payload or {}).get("ambiguity_flags")),
                "thai_naturalness": (call.payload or {}).get("thai_naturalness"),
                "visual_grounding_ok": (call.payload or {}).get("visual_grounding_ok"),
                "reasoning_complexity": (call.payload or {}).get("reasoning_complexity"),
                "tokens_in": call.tokens_in,
                "tokens_out": call.tokens_out,
                "cost_usd": round(call.cost_usd, 6),
                "latency_seconds": round(call.latency_seconds, 2),
            }
            for call in [*assessments, *([adjudicator] if adjudicator is not None else [])]
            if call is not None
        ],
        "adjudicated": adjudicated,
        "cost_usd": round(
            sum(call.cost_usd for call in [*assessments, *([adjudicator] if adjudicator is not None else [])]),
            6,
        ),
    }


def _image_path(candidate: dict[str, Any], images_dir: Path) -> Path | None:
    image_id = str(candidate.get("image_id") or "")
    for suffix in (".jpg", ".jpeg", ".png", ".webp"):
        path = images_dir / f"{image_id}{suffix}"
        if path.is_file():
            return path
    image = candidate.get("image") or {}
    preview = image.get("preview") if isinstance(image, dict) else None
    if preview:
        path = (images_dir / str(preview)).resolve()
        if path.is_file():
            return path
    return None


def run_assessment(args: argparse.Namespace) -> dict[str, Any]:
    _load_env()
    candidates = _load_candidates(args.candidates.resolve())
    if args.limit is not None:
        candidates = candidates[: args.limit]
    relevant = [c for c in candidates if c.get("question") and c.get("status") in ("selected", "rejected")]
    images_dir = args.images_dir.resolve()
    assessors, errors = _build_assessors(args.assessors.split(","))
    if not assessors:
        raise SystemExit("no assessor clients could be built: " + "; ".join(errors))
    calls_lock = threading.Lock()
    total = {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0}
    results: list[dict[str, Any]] = []

    def task(candidate: dict[str, Any]) -> dict[str, Any] | None:
        image_path = _image_path(candidate, images_dir)
        if image_path is None:
            return None
        assessments = [
            _run_assessor(name, config, candidate, image_path, client) for name, config, client in assessors
        ]
        valid = [assessment for assessment in assessments if assessment.ok]
        adjudicator = None
        matches = [_matches_generator(assessment.payload or {}, candidate) for assessment in valid]
        usable = [match for match in matches if match is not None]
        split = any(usable) and not all(usable)
        if split or len(usable) < 2:
            adjudicator = _adjudicate(candidate, image_path, assessments)
        record = _silver_label(candidate, assessments, adjudicator)
        with calls_lock:
            for call in [*assessments, *([adjudicator] if adjudicator is not None else [])]:
                if call is None:
                    continue
                total["calls"] += 1
                total["tokens_in"] += call.tokens_in
                total["tokens_out"] += call.tokens_out
                total["cost_usd"] += call.cost_usd
        return record

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as executor:
        futures = {executor.submit(task, candidate): candidate for candidate in relevant}
        for future in as_completed(futures):
            try:
                record = future.result()
            except Exception as error:
                record = {
                    "candidate_id": futures[future].get("candidate_id"),
                    "quarantine": True,
                    "verdict": "unsure",
                    "error": f"{type(error).__name__}: {str(error)[:300]}",
                }
            if record is not None:
                results.append(record)
    results.sort(key=lambda row: str(row.get("candidate_id")))
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for record in results:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    label_rows = [record for record in results if not record.get("quarantine")]
    with (out_dir / "silver_labels.jsonl").open("w", encoding="utf-8") as handle:
        for record in label_rows:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    verdicts = Counter(record.get("verdict") for record in results)
    summary = {
        "candidates": len(results),
        "assessors": [name for name, _, _ in assessors],
        "verdicts": dict(verdicts),
        "quarantined": sum(1 for record in results if record.get("quarantine")),
        "disagreements": sum(1 for record in results if record.get("disagreement")),
        "uncertainty": {
            "correct": verdicts.get("correct", 0),
            "incorrect": verdicts.get("incorrect", 0),
            "unsure": verdicts.get("unsure", 0),
        },
        "calls": total["calls"],
        "tokens_in": total["tokens_in"],
        "tokens_out": total["tokens_out"],
        "cost_usd": round(total["cost_usd"], 6),
        "assessor_errors": errors,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", type=Path, default=_PROJECT_ROOT / "data_store/qc_validator/candidates.json")
    parser.add_argument("--images-dir", type=Path, default=_PROJECT_ROOT / "data_store/qc_validator")
    parser.add_argument("--out-dir", type=Path, default=_PROJECT_ROOT / "data_store/silver_assessment")
    parser.add_argument("--assessors", default="qwen,deepseek")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _load_env()
    candidates = _load_candidates(args.candidates.resolve())
    relevant = [c for c in candidates if c.get("question") and c.get("status") in ("selected", "rejected")]
    if args.limit is not None:
        relevant = relevant[: args.limit]
    missing = [c for c in relevant if _image_path(c, args.images_dir.resolve()) is None]
    if args.dry_run:
        print(
            json.dumps(
                {
                    "candidates": len(relevant),
                    "missing_images": len(missing),
                    "assessors": args.assessors.split(","),
                    "planned_calls": len(relevant) * len(args.assessors.split(",")),
                    "concurrency": args.concurrency,
                },
                ensure_ascii=False,
                indent=1,
            )
        )
        return 0
    summary = run_assessment(args)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
