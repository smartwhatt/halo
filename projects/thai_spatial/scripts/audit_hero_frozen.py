"""Audit the frozen hero partition: distributions, duplicates, confidence and verifier round-trip."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from thai_spatial.rewards.normalization import answers_equal, parse_answer
from thai_spatial.schemas import AnswerType, SymbolicAnswer


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def gold(typed: dict[str, Any]) -> SymbolicAnswer | None:
    try:
        return SymbolicAnswer(type=AnswerType(typed["type"]), value=typed.get("value"), label_th=typed.get("label_th"))
    except Exception:
        return None


def roundtrip(record: dict[str, Any]) -> tuple[bool, str]:
    typed = record.get("typed_answer")
    if not typed:
        return False, "no_typed_answer"
    answer = gold(typed)
    if answer is None:
        return False, "invalid_gold"
    surfaces = record.get("symbolic_surfaces") or {}
    aliases = [answer.label_th] if answer.label_th else None
    parsed = parse_answer(str(record.get("answer_th") or ""), answer.type, aliases=aliases, symbolic_surfaces=surfaces)
    if parsed is None:
        return False, "parse_none"
    return (True, "ok") if answers_equal(parsed, answer, symbolic_surfaces=surfaces) else (False, "mismatch")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=Path("data/hero_frozen/questions.jsonl"))
    parser.add_argument("--images", type=Path, default=Path("data/images.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/hero_frozen/audit.json"))
    args = parser.parse_args()
    rows = read_jsonl(args.questions)
    source = {}
    for row in read_jsonl(args.images):
        source[str(row["image_id"])] = row
    labels = Counter((source.get(r["image_id"], {}).get("thai_relevance") or {}).get("label", "unknown") for r in rows)
    domains = Counter(source.get(r["image_id"], {}).get("domain", "unknown") for r in rows)
    bands = Counter(r.get("structural_difficulty", {}).get("band", "unknown") for r in rows)
    confidence = Counter(r.get("confidence_tier", "unknown") for r in rows)
    verdicts = Counter((r.get("verification") or {}).get("status", "unknown") for r in rows)
    exact_q = Counter(str(r["question_th"]).strip() for r in rows)
    image_q = Counter((r["image_id"], str(r["question_th"]).strip()) for r in rows)
    contradictions = defaultdict(set)
    for r in rows:
        contradictions[(r["image_id"], str(r["question_th"]).strip())].add(
            json.dumps(r.get("symbolic"), sort_keys=True)
        )
    contradictory = {key: values for key, values in contradictions.items() if len(values) > 1}
    rt = Counter()
    for r in rows:
        _ok, reason = roundtrip(r)
        rt[reason] += 1
    per_image = Counter(r["image_id"] for r in rows)
    summary = {
        "questions": len(rows),
        "unique_images_with_qa": len(per_image),
        "qa_per_image": round(len(rows) / max(1, len(per_image)), 3),
        "questions_per_image": dict(Counter(per_image.values())),
        "source_labels": dict(labels),
        "domains": dict(domains),
        "program_kinds": dict(Counter((r.get("program") or {}).get("kind") for r in rows)),
        "structural_difficulty": dict(bands),
        "empirical_difficulty": "unavailable (no policy rollouts)",
        "confidence_tiers": dict(confidence),
        "verification_status": dict(verdicts),
        "grounding_confidence_mean": round(
            sum(float(r["grounding"]["grounding_confidence_mean"] or 0) for r in rows) / max(1, len(rows)), 4
        ),
        "duplicate_exact_question_rows": sum(count - 1 for count in exact_q.values() if count > 1),
        "duplicate_image_question_rows": sum(count - 1 for count in image_q.values() if count > 1),
        "contradictory_image_question_groups": len(contradictory),
        "contradictory_examples": [
            {"image_id": key[0], "question_th": key[1], "answers": sorted(values)}
            for key, values in list(contradictory.items())[:5]
        ],
        "symbolic_roundtrip": dict(rt),
        "contract_status": dict(Counter(r.get("contract_status", "unknown") for r in rows)),
        "contract_invalid_excluded_from_training": sum(r.get("contract_status") != "ok" for r in rows),
        "typed_answer_types": dict(Counter((r.get("typed_answer") or {}).get("type") for r in rows)),
        "answer_distribution": dict(Counter(str(r.get("symbolic")) for r in rows).most_common(12)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
