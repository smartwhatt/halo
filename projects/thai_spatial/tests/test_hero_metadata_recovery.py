"""Regression tests for identity-based recovery of semantic verdicts."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.recover_hero_metadata import recover_shard


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _objects() -> list[dict]:
    return [
        {"id": "o1", "label_th": "ต้นไม้", "bbox": [0.05, 0.45, 0.3, 0.9], "valid": True, "confidence": 0.9},
        {"id": "o2", "label_th": "เรือ", "bbox": [0.65, 0.45, 0.9, 0.9], "valid": True, "confidence": 0.9},
        {"id": "o3", "label_th": "เสา", "bbox": [0.35, 0.05, 0.55, 0.4], "valid": True, "confidence": 0.9},
    ]


def _stage(custom_id: str, objects: list[dict]) -> dict:
    return {
        "custom_id": custom_id,
        "response": {"body": {"choices": [{"message": {"content": json.dumps({"objects": objects})}}]}},
    }


def _verdict(custom_id: str, reason: str) -> dict:
    content = json.dumps({"valid": True, "answer_consistent": True, "reason": reason})
    return {"custom_id": custom_id, "response": {"body": {"choices": [{"message": {"content": content}}]}}}


def test_verdicts_follow_verbalize_output_order_not_image_order(tmp_path: Path) -> None:
    rows = [{"image": {"image_id": "img_0000000000000001"}}, {"image": {"image_id": "img_0000000000000002"}}]
    _write(tmp_path / "manifest.jsonl", rows)
    _write(tmp_path / "localize-outputs.jsonl", [_stage("0", _objects()), _stage("1", _objects())])
    # Batch outputs are not request-ordered: image 1's verbalization is the first line.
    _write(
        tmp_path / "verbalize-outputs.jsonl",
        [
            {
                "custom_id": "1",
                "response": {
                    "body": {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {"selected": [{"program_index": 0, "question_th": "คำถามของภาพสอง"}]}
                                    )
                                }
                            }
                        ]
                    }
                },
            },
            {
                "custom_id": "0",
                "response": {
                    "body": {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {"selected": [{"program_index": 0, "question_th": "คำถามของภาพหนึ่ง"}]}
                                    )
                                }
                            }
                        ]
                    }
                },
            },
        ],
    )
    _write(
        tmp_path / "semantic_verify-outputs.jsonl",
        [_verdict("0", "verdict for image two"), _verdict("1", "verdict for image one")],
    )
    _write(
        tmp_path / "final.jsonl",
        [
            {
                "image_id": "img_0000000000000001",
                "question_th": "คำถามของภาพหนึ่ง",
                "answer_th": "ด้านซ้าย",
                "program": {
                    "kind": "relation",
                    "axis": "x",
                    "subject": "o1",
                    "reference": "o2",
                    "predicate": "left_of",
                    "answer": "left",
                },
                "symbolic": "left",
            },
            {
                "image_id": "img_0000000000000002",
                "question_th": "คำถามของภาพสอง",
                "answer_th": "ด้านซ้าย",
                "program": {
                    "kind": "relation",
                    "axis": "x",
                    "subject": "o1",
                    "reference": "o2",
                    "predicate": "left_of",
                    "answer": "left",
                },
                "symbolic": "left",
            },
        ],
    )
    recovered = recover_shard(tmp_path, tmp_path / "manifest.jsonl")
    by_question = {row["question_th"]: row for row in recovered}
    assert by_question["คำถามของภาพหนึ่ง"]["verification"]["reason"] == "verdict for image one"
    assert by_question["คำถามของภาพสอง"]["verification"]["reason"] == "verdict for image two"
