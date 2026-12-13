"""The split builder refuses an image without an explicit near-duplicate group."""

import pytest

from scripts.hero_groups import group_for


def test_missing_group_raises() -> None:
    with pytest.raises(KeyError, match="no near-duplicate group"):
        group_for("img_missing", {})


def test_hf_qa_row_uses_group_map_and_member_file(tmp_path, monkeypatch) -> None:
    import json

    from scripts import build_hf_real_dataset

    qa_row, read_member_set = build_hf_real_dataset.qa_row, build_hf_real_dataset.read_member_set
    seen_groups: list[str] = []

    def fake_split(group: str) -> str:
        seen_groups.append(group)
        return "train"

    monkeypatch.setattr(build_hf_real_dataset, "split_for", fake_split)

    member = tmp_path / "qa.jsonl"
    member.write_text(
        json.dumps({"image_id": "img_a", "question_th": "question a"}) + "\n",
        encoding="utf-8",
    )
    assert read_member_set(member) == {"img_a::question a"}

    record = {
        "image_id": "img_a",
        "question_th": "question a",
        "answer_th": "ด้านซ้าย",
        "typed_answer": {"type": "direction", "value": "left"},
        "contract_status": "ok",
        "program": {"kind": "relation"},
        "verification": {"valid": True, "answer_consistent": True},
        "structural_difficulty": {"band": "elementary", "score": 0.2},
    }
    groups = {"img_a": "nd_same", "img_b": "nd_same"}
    first = qa_row(record, {"image_id": "img_a"}, groups, {"img_a::question a"}, set(), set(), set())
    second = qa_row(
        {**record, "image_id": "img_b", "question_th": "question b"},
        {"image_id": "img_b"},
        groups,
        set(),
        set(),
        set(),
        set(),
    )
    assert first["split"] == second["split"] == "train"
    assert seen_groups == ["nd_same", "nd_same"]
    assert first["heuristic_high_confidence"] is True
    (tmp_path / "missing.jpg").write_bytes(b"not-an-image")
    image = build_hf_real_dataset.image_row(
        {
            "image_id": "img_a",
            "content": {"storage_path": "missing.jpg"},
            "license": {},
            "attribution": {},
            "geo": {},
            "thai_relevance": {},
            "categories": [],
            "provenance": {},
        },
        tmp_path,
        groups,
    )
    assert image["near_duplicate_group"] == "nd_same"
