"""Hybrid VLM semantic grounding + deterministic spatial question programs."""

from __future__ import annotations

import argparse
import base64
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from mistralai.client import Mistral

TEACHER = "mistral-large-2512"
VERIFIER = "mistral-large-2512"
MARGIN = 0.14


def load_env() -> None:
    path = Path(".secrets/vlm.env")
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        if all(isinstance(block, str) for block in content):
            return "".join(str(block) for block in content)
        for block in reversed(content):
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                return block["text"]
            if getattr(block, "type", None) == "text" and isinstance(getattr(block, "text", None), str):
                return block.text
    return ""


def json_from_text(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0] if "\n" in text else text
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in provider response: " + text[:500].replace("\n", " "))
    return json.loads(text[start : end + 1])


def image_url(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def chat(client: Mistral, model: str, prompt: str, path: Path, *, effort: str | None = None) -> str:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": image_url(path)},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": 5000,
        "response_format": {"type": "json_object"},
    }
    if effort:
        kwargs["reasoning_effort"] = effort
    last_error: Exception | None = None
    for attempt in range(5):
        try:
            response = client.chat.complete(**kwargs)
            return content_text(response.choices[0].message.content)
        except Exception as error:  # transient provider/rate-limit errors
            last_error = error
            time.sleep(2 + attempt * 3)
    raise RuntimeError(f"provider failed after retries: {last_error}")


GROUND_PROMPT = """Inspect the photograph. Return ONLY JSON:
{"objects":[{"id":"o1","label_th":"...","label_en":"...","bbox":[x1,y1,x2,y2],"attributes":["..."],"confidence":0.0}]}
List 3-10 visually distinguishable physical objects that a person can point to.
bbox is normalized [left, top, right, bottom] in 0..1 of the image. Use tight boxes.
Labels must be natural Thai nouns with appropriate classifiers when useful; keep unique ids.
Do not list tiny, occluded, or uncertain objects. Do not infer hidden objects."""

LOCALIZE_PROMPT = """Inspect the photograph and the proposed object list below. Return ONLY JSON:
{"objects":[{"id":"o1","label_th":"...","label_en":"...","bbox":[x1,y1,x2,y2],"attributes":["..."],"valid":true,"confidence":0.0}]}
Correct a box if it is loose or wrong. Set valid=false if the object is not clearly visible or the label is wrong.
bbox is normalized [left, top, right, bottom] in 0..1.
Proposed objects:
"""

VERBALIZE_PROMPT = """You are writing Thai spatial questions for a dataset. Inspect the image and the
verified object list and computed programs below. Select up to 2 programs whose relation is
visually meaningful. Do not change the program or answer. Return ONLY JSON:
{"selected":[{"program_index":0,"question_th":"natural Thai question"}]}
Every question must ask exactly what the program asks; do not reveal the answer. Use natural
Thai and correct classifiers. The image and objects are authoritative.
Objects:
{objects}
Programs:
{programs}"""

VERIFY_PROMPT = """Inspect the image, object list, program, question and computed answer. Return ONLY JSON:
{"valid": true, "answer_consistent": true, "reason": "short reason"}
valid means the question is natural Thai, unambiguous, and asks exactly the program relation.
answer_consistent means the computed answer is correct for the image/program.
Objects:{objects}
Program:{program}
Question:{question}
Computed answer:{answer}"""


def bbox_valid(value: Any) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        box = [max(0.0, min(1.0, float(x))) for x in value]
    except (TypeError, ValueError):
        return None
    if box[2] - box[0] < 0.02 or box[3] - box[1] < 0.02:
        return None
    return box


def iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def overlap(a1: float, a2: float, b1: float, b2: float) -> float:
    return max(0.0, min(a2, b2) - max(a1, b1))


def programs_for(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    programs: list[dict[str, Any]] = []
    for i, a in enumerate(objects):
        for j, b in enumerate(objects):
            if i == j:
                continue
            ca, cb = center(a["bbox"]), center(b["bbox"])
            vo = overlap(a["bbox"][1], a["bbox"][3], b["bbox"][1], b["bbox"][3])
            ho = overlap(a["bbox"][0], a["bbox"][2], b["bbox"][0], b["bbox"][2])
            if abs(ca[0] - cb[0]) > MARGIN and vo > 0.15:
                programs.append(
                    {
                        "kind": "relation",
                        "axis": "x",
                        "subject": a["id"],
                        "reference": b["id"],
                        "predicate": "left_of" if ca[0] < cb[0] else "right_of",
                        "answer": "left" if ca[0] < cb[0] else "right",
                    }
                )
            if abs(ca[1] - cb[1]) > MARGIN and ho > 0.15:
                programs.append(
                    {
                        "kind": "relation",
                        "axis": "y",
                        "subject": a["id"],
                        "reference": b["id"],
                        "predicate": "above" if ca[1] < cb[1] else "below",
                        "answer": "above" if ca[1] < cb[1] else "below",
                    }
                )
    # ordering by x or y with adequate separation
    for axis, index in (("x", 0), ("y", 1)):
        ordered = sorted(objects, key=lambda o: center(o["bbox"])[index])
        if len(ordered) >= 3 and all(
            abs(center(ordered[k]["bbox"])[index] - center(ordered[k + 1]["bbox"])[index]) > 0.08 for k in range(2)
        ):
            programs.append(
                {
                    "kind": "ordering",
                    "axis": axis,
                    "objects": [o["id"] for o in ordered[:3]],
                    "answer": [o["label_th"] for o in ordered[:3]],
                }
            )
    # between on x/y
    for axis, index in (("x", 0), ("y", 1)):
        ordered = sorted(objects, key=lambda o: center(o["bbox"])[index])
        for k in range(1, len(ordered) - 1):
            left, mid, right = ordered[k - 1], ordered[k], ordered[k + 1]
            if (
                abs(center(mid["bbox"])[index] - center(left["bbox"])[index]) > 0.08
                and abs(center(right["bbox"])[index] - center(mid["bbox"])[index]) > 0.08
            ):
                programs.append(
                    {
                        "kind": "between",
                        "axis": axis,
                        "anchor_a": left["id"],
                        "subject": mid["id"],
                        "anchor_b": right["id"],
                        "answer": mid["label_th"],
                    }
                )
    # apparent size comparisons
    for i, a in enumerate(objects):
        for j, b in enumerate(objects):
            if i >= j:
                continue
            aa = (a["bbox"][2] - a["bbox"][0]) * (a["bbox"][3] - a["bbox"][1])
            bb = (b["bbox"][2] - b["bbox"][0]) * (b["bbox"][3] - b["bbox"][1])
            ratio = max(aa, bb) / max(1e-9, min(aa, bb))
            if ratio > 1.35:
                larger, smaller = (a, b) if aa > bb else (b, a)
                programs.append({"kind": "size", "subject": larger["id"], "reference": smaller["id"], "answer": "yes"})
    return programs


def label_of(objects: list[dict[str, Any]], oid: str) -> str:
    return next(str(o["label_th"]) for o in objects if o["id"] == oid)


def render_program(program: dict[str, Any]) -> str:
    kind = program["kind"]
    if kind == "relation":
        return f"{program['subject']} {program['predicate']} {program['reference']} (direction={program['answer']})"
    if kind == "ordering":
        return f"order {program['objects']} along {program['axis']}"
    if kind == "between":
        return (
            f"{program['subject']} lies between {program['anchor_a']} and {program['anchor_b']} on {program['axis']}"
        )
    if kind == "size":
        return f"{program['subject']} appears larger than {program['reference']}"
    return json.dumps(program, ensure_ascii=False)


def answer_text(program: dict[str, Any], objects: list[dict[str, Any]]) -> str:
    kind = program["kind"]
    if kind == "relation":
        return {"left": "ด้านซ้าย", "right": "ด้านขวา", "above": "ด้านบน", "below": "ด้านล่าง"}[program["answer"]]
    if kind == "ordering":
        return " → ".join(program["answer"])
    if kind == "between":
        return str(program["answer"])
    if kind == "size":
        return "ใช่"
    return ""


def process_image(client: Mistral, row: dict[str, Any], data_root: Path) -> dict[str, Any]:
    image = row.get("image") or row
    path = data_root / str((image.get("content") or {}).get("storage_path"))
    image_id = str(image["image_id"])
    raw_ground = chat(client, TEACHER, GROUND_PROMPT, path)
    print("STAGE ground", repr(raw_ground[:200]), flush=True)
    grounding = json_from_text(raw_ground)
    proposed = [o for o in grounding.get("objects", []) if bbox_valid(o.get("bbox"))]
    localized_text = chat(client, VERIFIER, LOCALIZE_PROMPT + json.dumps(proposed, ensure_ascii=False), path)
    localized = json_from_text(localized_text).get("objects", [])
    verified = []
    for item in localized:
        if not item.get("valid", True):
            continue
        box = bbox_valid(item.get("bbox"))
        if box is None or not item.get("label_th"):
            continue
        verified.append(
            {
                "id": str(item.get("id") or f"o{len(verified) + 1}"),
                "label_th": str(item["label_th"]),
                "label_en": str(item.get("label_en") or ""),
                "bbox": box,
            }
        )
    if len(verified) < 3:
        return {
            "image_id": image_id,
            "accepted": False,
            "reason": "fewer_than_three_verified_objects",
            "objects": verified,
            "qa": [],
        }
    programs = programs_for(verified)[:12]
    if not programs:
        return {"image_id": image_id, "accepted": False, "reason": "no_safe_program", "objects": verified, "qa": []}
    verbal_prompt = VERBALIZE_PROMPT.replace("{objects}", json.dumps(verified, ensure_ascii=False)).replace(
        "{programs}", json.dumps(programs, ensure_ascii=False)
    )
    verbal_text = chat(client, TEACHER, verbal_prompt, path)
    selected = json_from_text(verbal_text).get("selected", [])[:2]
    qa = []
    for item in selected:
        try:
            program = programs[int(item["program_index"])]
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        question = str(item.get("question_th") or "").strip()
        if not question:
            continue
        answer = answer_text(program, verified)
        verify_prompt = (
            VERIFY_PROMPT.replace("{objects}", json.dumps(verified, ensure_ascii=False))
            .replace("{program}", render_program(program))
            .replace("{question}", question)
            .replace("{answer}", answer)
        )
        try:
            verdict = json_from_text(chat(client, VERIFIER, verify_prompt, path))
        except Exception:
            continue
        if not verdict.get("valid") or not verdict.get("answer_consistent"):
            continue
        qa.append(
            {
                "question_th": question,
                "answer_th": answer,
                "program": program,
                "answer_symbolic": {"type": "program", "value": program.get("answer")},
                "tier": "A",
            }
        )
    return {
        "image_id": image_id,
        "accepted": bool(qa),
        "reason": "ok" if qa else "verification_rejected",
        "objects": verified,
        "programs": len(programs),
        "qa": qa,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    load_env()
    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
    rows = [json.loads(line) for line in args.pilot_file.read_text().splitlines() if line.strip()][: args.limit]
    results = []
    lock = threading.Lock()

    def work(row: dict[str, Any]) -> None:
        try:
            record = process_image(client, row, args.data_root)
        except Exception as error:
            record = {
                "image_id": str((row.get("image") or row).get("image_id")),
                "accepted": False,
                "reason": f"{type(error).__name__}: {str(error)[:300]}",
                "qa": [],
            }
        with lock:
            results.append(record)
            print(
                json.dumps(
                    {
                        "image_id": record["image_id"],
                        "accepted": record["accepted"],
                        "qa": len(record.get("qa", [])),
                        "reason": record.get("reason"),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(work, rows))
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    qa = [q for result in results for q in result.get("qa", [])]
    summary = {
        "images": len(results),
        "accepted_images": sum(result["accepted"] for result in results),
        "qa": len(qa),
        "objects": sum(len(result.get("objects", [])) for result in results),
        "reasons": {},
    }
    for result in results:
        summary["reasons"][result.get("reason", "?")] = summary["reasons"].get(result.get("reason", "?"), 0) + 1
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
