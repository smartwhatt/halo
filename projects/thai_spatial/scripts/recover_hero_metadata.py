"""Recover per-question grounding, verification, confidence and structural metadata.

Reads only completed shard artifacts: final.jsonl plus the four stage output files.
It does not call a provider and does not modify the source artifacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.hybrid_grounded import answer_text, bbox_valid, programs_for, render_program
from thai_spatial.rewards.normalization import answers_equal, parse_answer
from thai_spatial.schemas import AnswerType, SymbolicAnswer


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def content(row: dict[str, Any]) -> str:
    response = row.get("response") or {}
    body = response.get("body") or {}
    choices = body.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    value = message.get("content")
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(str(block.get("text", "")) for block in value if isinstance(block, dict))
    return ""


def parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0] if "\n" in text else text
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}


def stage_index(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    return {str(row.get("custom_id")): content(row) for row in read_jsonl(path)}


def object_confidence(objects: list[dict[str, Any]]) -> tuple[float | None, float | None]:
    values = [float(o["confidence"]) for o in objects if isinstance(o.get("confidence"), int | float)]
    if not values:
        return None, None
    return round(sum(values) / len(values), 4), round(min(values), 4)


def structural(program: dict[str, Any], objects: list[dict[str, Any]]) -> dict[str, Any]:
    kind = str(program.get("kind"))
    count = len(objects)
    if kind == "relation":
        constraints, refs, ops = 1, 1, ["locate", "compare_" + str(program.get("axis"))]
    elif kind == "between":
        constraints, refs, ops = 2, 2, ["locate", "compare_" + str(program.get("axis")), "select_between"]
    elif kind == "ordering":
        length = len(program.get("objects") or [])
        constraints, refs, ops = max(1, length - 1), length, ["locate", "order_" + str(program.get("axis"))]
    elif kind == "size":
        constraints, refs, ops = 1, 1, ["locate", "compare_area"]
    else:
        constraints, refs, ops = 1, 1, ["locate"]
    score = min(1.0, 0.20 * constraints + 0.05 * max(0, count - 3))
    if score < 0.35:
        band = "elementary"
    elif score < 0.60:
        band = "intermediate"
    else:
        band = "compositional"
    return {
        "band": band,
        "score": round(score, 4),
        "object_count": count,
        "spatial_constraint_count": constraints,
        "reference_count": refs,
        "reasoning_operations": ops,
        "axis_count": 1 if kind in {"relation", "between", "ordering"} else 0,
    }


def typed_answer(
    program: dict[str, Any], objects: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, dict[str, list[str]]]:
    kind = str(program.get("kind"))
    by_id = {str(o["id"]): o for o in objects}
    if kind == "relation":
        return {"type": "direction", "value": str(program.get("answer"))}, {}
    if kind == "size":
        return {"type": "boolean", "value": True}, {}
    if kind == "between":
        oid = str(program.get("subject"))
        label = str(by_id.get(oid, {}).get("label_th") or program.get("answer") or "")
        if not label:
            return None, {}
        return {"type": "label", "value": oid, "label_th": label}, {oid: [label]}
    if kind == "ordering":
        ids = [str(item) for item in (program.get("objects") or [])]
        surfaces = {oid: [str(by_id[oid]["label_th"])] for oid in ids if oid in by_id}
        if len(surfaces) != len(ids):
            return None, {}
        return {"type": "ordered", "value": ids}, surfaces
    return None, {}


def heuristic_confidence(mean: float | None, minimum: float | None, verdict: dict[str, Any]) -> float | None:
    if mean is None:
        return None
    semantic = 1.0 if verdict.get("valid") and verdict.get("answer_consistent") else 0.0
    confidence = 0.6 * mean + 0.2 * (minimum if minimum is not None else mean) + 0.2 * semantic
    return round(max(0.0, min(1.0, confidence)), 4)


def contract_check(record: dict[str, Any]) -> tuple[str, str]:
    typed = record.get("typed_answer")
    if not typed:
        return "invalid", "no_typed_answer"
    try:
        answer = SymbolicAnswer(
            type=AnswerType(typed["type"]), value=typed.get("value"), label_th=typed.get("label_th")
        )
        surfaces = record.get("symbolic_surfaces") or {}
        aliases = [answer.label_th] if answer.label_th else None
        parsed = parse_answer(
            str(record.get("answer_th") or ""), answer.type, aliases=aliases, symbolic_surfaces=surfaces
        )
    except Exception as error:
        return "invalid", f"contract_error:{type(error).__name__}"
    if parsed is None:
        return "invalid", "parse_none"
    if not answers_equal(parsed, answer, symbolic_surfaces=surfaces):
        return "invalid", "roundtrip_mismatch"
    return "ok", ""


def recover_shard(shard_dir: Path, manifest_path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(manifest_path)
    final_rows = read_jsonl(shard_dir / "final.jsonl") if (shard_dir / "final.jsonl").is_file() else []
    localize = stage_index(shard_dir / "localize-outputs.jsonl")
    verbalize = stage_index(shard_dir / "verbalize-outputs.jsonl")
    semantic = stage_index(shard_dir / "semantic_verify-outputs.jsonl")

    # Rebuild the pipeline's verified object lists exactly: bbox_valid clamps and rejects
    # tiny boxes, and the confidence values stay beside the objects for later recovery.
    verified: dict[str, list[dict[str, Any]]] = {}
    confidence: dict[str, dict[str, float]] = {}
    for i, _row in enumerate(rows):
        objects = []
        confidences = {}
        for item in parse_json(localize.get(str(i), "")).get("objects", []):
            if not item.get("valid", True):
                continue
            box = bbox_valid(item.get("bbox"))
            if box is None or not item.get("label_th"):
                continue
            object_id = str(item.get("id") or f"o{len(objects) + 1}")
            objects.append({"id": object_id, "label_th": str(item["label_th"]), "bbox": box})
            if isinstance(item.get("confidence"), int | float):
                confidences[object_id] = float(item["confidence"])
        if len(objects) >= 3:
            verified[str(i)] = objects
            confidence[str(i)] = confidences

    # The semantic verifier custom_id is the index into this list. That list is built
    # in verbalize-batch output order, not image order, because ``for key in verbal``
    # follows the batch output file's line order. Keying by identity afterwards prevents
    # a permuted batch output from attaching one question's verdict to another.
    selected_rows: list[dict[str, Any]] = []
    for key in verbalize:
        if key not in verified:
            continue
        objects = verified[key]
        programs = programs_for(objects)[:12]
        if not programs:
            continue
        for item in parse_json(verbalize.get(key, "")).get("selected", [])[:2]:
            try:
                program = programs[int(item["program_index"])]
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            question = str(item.get("question_th") or "").strip()
            if not question:
                continue
            selected_rows.append(
                {
                    "image_index": int(key),
                    "question": question,
                    "program": program,
                    "objects": objects,
                    "confidences": confidence.get(key, {}),
                    "answer": answer_text(program, objects),
                }
            )

    accepted: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for idx, item in enumerate(selected_rows):
        verdict = parse_json(semantic.get(str(idx), "{}"))
        if not (verdict.get("valid") and verdict.get("answer_consistent")):
            continue
        image = rows[item["image_index"]].get("image") or rows[item["image_index"]]
        image_id = str(image["image_id"])
        accepted.setdefault((image_id, item["question"]), []).append({**item, "verdict": verdict})

    final_counts: dict[tuple[str, str], int] = {}
    for final in final_rows:
        image_id = str((final.get("image") or final).get("image_id"))
        question = str(final.get("question_th") or "").strip()
        final_counts[(image_id, question)] = final_counts.get((image_id, question), 0) + 1

    output = []
    for key, items in accepted.items():
        if final_counts.get(key, 0) != len(items):
            raise RuntimeError(
                f"{shard_dir}: recovered {len(items)} accepted rows for {key}, "
                f"final.jsonl has {final_counts.get(key, 0)}"
            )
        for item in items:
            image_id, question = key
            objects = item["objects"]
            object_confidences = [
                item["confidences"][str(o["id"])] for o in objects if str(o["id"]) in item["confidences"]
            ]
            mean = round(sum(object_confidences) / len(object_confidences), 4) if object_confidences else None
            minimum = round(min(object_confidences), 4) if object_confidences else None
            typed, surfaces = typed_answer(item["program"], objects)
            structural_info = structural(item["program"], objects)
            verdict = item["verdict"]
            heuristic = heuristic_confidence(mean, minimum, verdict)
            output.append(
                {
                    "image_id": image_id,
                    "question_th": question,
                    "answer_th": item["answer"],
                    "legacy_symbolic": item["program"].get("answer"),
                    "symbolic": item["program"].get("answer"),
                    "program": item["program"],
                    "program_text": render_program(item["program"]),
                    "objects": objects,
                    "typed_answer": typed,
                    "symbolic_surfaces": surfaces,
                    "grounding": {
                        "objects": objects,
                        "grounding_confidence_mean": mean,
                        "grounding_confidence_min": minimum,
                        "source": "localize_verified",
                    },
                    "verification": {
                        "status": "llm_verified",
                        "valid": bool(verdict.get("valid")),
                        "answer_consistent": bool(verdict.get("answer_consistent")),
                        "reason": str(verdict.get("reason") or ""),
                        "verifier": "mistral-large-2512",
                    },
                    "heuristic_confidence": heuristic,
                    "confidence_tier": "high"
                    if (heuristic or 0) >= 0.8 and (minimum or 0) >= 0.5
                    else "medium"
                    if (heuristic or 0) >= 0.65
                    else "low",
                    "structural_difficulty": structural_info,
                    "empirical_difficulty": None,
                    "reasoning_operations": structural_info["reasoning_operations"],
                }
            )
    missing = set(final_counts) - {key for key, items in accepted.items() if len(items) == final_counts[key]}
    if missing:
        raise RuntimeError(f"{shard_dir}: final rows without accepted evidence: {sorted(missing)[:3]}")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=Path("data/hero_hybrid/state.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/hero_frozen"))
    args = parser.parse_args()
    state = json.loads(args.state.read_text())
    done = [shard for shard in state["shards"] if shard.get("status") == "done"]
    records = []
    for shard in sorted(done, key=lambda item: item["index"]):
        records.extend(
            recover_shard(
                Path(shard["out_dir"])
                if shard.get("out_dir")
                else Path(f"data/hero_hybrid/shard-{shard['index']:03d}"),
                Path(shard["manifest"]),
            )
        )
    seen: set[tuple[str, str]] = set()
    deduped = []
    removed = 0
    for record in records:
        key = (record["image_id"], record["question_th"].strip())
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        status, reason = contract_check(record)
        record["contract_status"] = status
        record["contract_reason"] = reason
        deduped.append(record)
    records = deduped
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "questions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8"
    )
    print(
        json.dumps(
            {"done_shards": len(done), "questions": len(records), "images": len({r["image_id"] for r in records})},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
