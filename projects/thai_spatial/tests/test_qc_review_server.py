"""Interactive QC review server: rating persistence, validation and CSV export."""

from __future__ import annotations

import csv
import io
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import pytest

from scripts.qc_review_server import (
    FLAGS,
    PREFERENCES,
    RatingStore,
    _Handler,
    _load_bundle,
    comparison_filter_values,
)

SINGLE_CSV_FIELDS = [
    "qa_id",
    "image_id",
    "domain",
    "task_type",
    "difficulty_band",
    "split",
    "question_th",
    "answer_th",
    "reasoning_th",
    "rating",
    "verdict",
    "flags",
    "comment",
    "updated_at",
    "license",
    "attribution",
    "source_url",
]
COMPARISON_CSV_FIELDS = [
    "pair_id",
    "image_id",
    "config",
    "domain",
    "task_type",
    "difficulty_band",
    "skill",
    "old_question",
    "new_question",
    "new_answer_th",
    "new_answer_symbolic",
    "reasoning_primitives",
    "operation_steps",
    "generator_reasoning",
    "solver_answer",
    "old_rating",
    "new_rating",
    "preference",
    "status",
    "flags",
    "comment",
    "updated_at",
    "license",
    "attribution",
    "generator_model",
    "solver_model",
    "critic_model",
    "image_path",
    "source_url",
]


def _write_bundle(directory: Path) -> list[dict[str, object]]:
    items = [
        {
            "qa_id": "qa_a",
            "qa": {"image_id": "img_a", "domain": "thai_real", "task_type": "existence"},
            "image": {
                "license": {"id": "cc-by-4.0"},
                "attribution": {"author": "Alice"},
                "source_url": "https://example.org/a",
            },
            "thumb": "images/a.jpg",
            "full": "full/a.jpg",
        }
    ]
    directory.joinpath("records.json").write_text(json.dumps({"items": items}), encoding="utf-8")
    return items


def _single_item() -> dict[str, Any]:
    return {
        "qa_id": "qa_a",
        "qa": {
            "image_id": "img_a",
            "domain": "thai_real",
            "task_type": "existence",
            "difficulty": {"band": "easy"},
            "split": "train",
            "question_th": "มีต้นไม้หรือไม่",
            "answer_th": "ใช่",
            "reasoning_th": "เห็นลำต้นในภาพ",
        },
        "image": {
            "license": {"id": "cc-by-4.0"},
            "attribution": {"author": "Alice"},
            "source_url": "https://example.org/a",
        },
        "thumb": "images/a.jpg",
        "full": "full/a.jpg",
    }


def _candidate_metadata(**overrides: Any) -> dict[str, Any]:
    """One candidate's evidence exactly as the revised VLM pipeline records it."""
    metadata: dict[str, Any] = {
        "config": "candidates_3",
        "generator_model": "openai/gpt-4o",
        "solver_model": "qwen/qwen3-vl-8b-instruct",
        "critic_model": "anthropic/claude-sonnet-4",
        "domain": "thai_real",
        "task_type": "existence",
        "difficulty_band": "medium",
        "reasoning_primitives": ["LOCATE", "RELATE"],
        "operation_steps": [
            {"step": 1, "primitive": "LOCATE", "target": "ต้นไม้", "depends_on": [], "detail": "find the tree"},
            {"step": 2, "primitive": "RELATE", "target": "บ้าน", "depends_on": [1], "detail": "tree is left of house"},
        ],
        "generator_reasoning": "Find the tree, then relate it to the house.",
        "answer_symbolic": {"type": "label", "value": "left"},
        "solver_answer": {
            "answer_th": "ซ้าย",
            "answer_symbolic": {"type": "label", "value": "left"},
            "confidence": 0.82,
            "reasoning_th": "ต้นไม้อยู่ทางซ้ายของบ้าน",
        },
        "critic": {
            "overall_pass": True,
            "dimensions": {"grounding": {"passed": True, "score": 0.9, "reason": "tree is visible"}},
            "rejection_codes": [],
        },
        "deterministic_checks": {"grounded": True},
        "candidate_rank": 1,
        "candidates_generated": 3,
        "cost_usd": 0.0123,
        "image_path": "data/images/thai/abc.jpg",
        "source_url": "https://example.org/candidate/pair_a",
    }
    metadata.update(overrides)
    return metadata


def _pair_item(
    pair_id: str = "pair_a",
    image_id: str = "img_pair",
    *,
    status: str | None = "selected",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    def variant(name: str, question: str) -> dict[str, Any]:
        return {
            "variant": name,
            "label": name,
            "qa": {
                "image_id": image_id,
                "domain": "thai_real",
                "task_type": "existence",
                "difficulty": {"band": "easy"},
                "split": "train",
                "question_th": question,
                "answer_th": "ใช่",
                "reasoning_th": "เหตุผล",
            },
        }

    new_variant = variant("new", "คำถามใหม่")
    if status is not None:
        new_variant["status"] = status
    if metadata is not None:
        new_variant["metadata"] = metadata

    return {
        "pair_id": pair_id,
        "image_id": image_id,
        "image": {
            "license": {"id": "cc-by-4.0"},
            "attribution": {"author": "Bob"},
            "source_url": "https://example.org/pair",
        },
        "thumb": "images/pairs/pair_a.jpg",
        "full": "full/pairs/pair_a.jpg",
        "variants": [variant("old", "คำถามเก่า"), new_variant],
    }


def _write_records(directory: Path, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    directory.joinpath("records.json").write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")
    return items


class _ReviewServer:
    """Run the real HTTP handler on a loopback port for one test."""

    def __init__(self, directory: Path, items: list[dict[str, Any]]) -> None:
        if not directory.joinpath("records.json").exists():
            _write_records(directory, items)
        handler = type("ReviewHandler", (_Handler,), {})
        handler.bundle_dir = directory
        handler.items = items
        handler.store = RatingStore(directory / "ratings.jsonl")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> _ReviewServer:
        self.thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def request(self, path: str, payload: dict[str, Any] | None = None) -> tuple[int, bytes]:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(self.base_url + path, data=body, headers={"Content-Type": "application/json"})
        try:
            with urlopen(request) as response:
                return response.status, response.read()
        except HTTPError as error:
            return error.code, error.read()

    def get_json(self, path: str) -> dict[str, Any]:
        status, body = self.request(path)
        assert status == 200
        return json.loads(body)

    def post_json(self, path: str, payload: dict[str, Any]) -> tuple[int, Any]:
        status, body = self.request(path, payload)
        try:
            return status, json.loads(body)
        except json.JSONDecodeError:
            return status, body.decode("utf-8")


def _csv_rows(body: bytes) -> tuple[list[str], list[dict[str, str]]]:
    reader = csv.DictReader(io.StringIO(body.decode("utf-8-sig")))
    return list(reader.fieldnames or []), list(reader)


def test_rating_store_upserts_and_reloads(tmp_path: Path) -> None:
    path = tmp_path / "ratings.jsonl"
    store = RatingStore(path)
    store.upsert("qa_a", rating=4, verdict="accept", flags=["thai_wording"], comment="ok")
    store.upsert("qa_a", rating=2, verdict="reject", flags=[], comment="second thought")

    reloaded = RatingStore(path).snapshot()
    assert reloaded["qa_a"]["rating"] == 2
    assert reloaded["qa_a"]["verdict"] == "reject"
    assert reloaded["qa_a"]["comment"] == "second thought"
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_rating_store_rejects_invalid_values(tmp_path: Path) -> None:
    store = RatingStore(tmp_path / "ratings.jsonl")
    with pytest.raises(ValueError):
        store.upsert("qa_a", rating=9, verdict=None, flags=[], comment="")
    with pytest.raises(ValueError):
        store.upsert("qa_a", rating=None, verdict="maybe", flags=[], comment="")
    with pytest.raises(ValueError):
        store.upsert("qa_a", rating=None, verdict=None, flags=["not-a-flag"], comment="")
    assert set(FLAGS) == {"thai_wording", "wrong_answer", "wrong_reasoning", "ambiguous", "image_issue", "other"}


def test_rating_store_upserts_comparison_entry(tmp_path: Path) -> None:
    path = tmp_path / "ratings.jsonl"
    store = RatingStore(path)
    store.upsert_comparison(
        "pair_a",
        rating_old=2,
        rating_new=5,
        preference="new",
        flags=["thai_wording"],
        comment="ใหม่ดีกว่า",
    )
    store.upsert_comparison("pair_a", rating_old=3, rating_new=4, preference="equal", flags=[], comment="")

    reloaded = RatingStore(path).snapshot()
    entry = reloaded["pair_a"]
    assert entry["kind"] == "comparison"
    assert entry["pair_id"] == "pair_a"
    assert (entry["rating_old"], entry["rating_new"], entry["preference"]) == (3, 4, "equal")
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["pair_id"] == "pair_a" and "qa_id" not in lines[0]
    assert lines[0]["kind"] == "comparison"


def test_rating_store_rejects_invalid_comparison_values(tmp_path: Path) -> None:
    store = RatingStore(tmp_path / "ratings.jsonl")
    for bad in (0, 6, 9, "4", True, 3.5):
        with pytest.raises(ValueError, match="rating_old"):
            store.upsert_comparison("pair_a", rating_old=bad, rating_new=None, preference=None, flags=[], comment="")
    with pytest.raises(ValueError, match="rating_new"):
        store.upsert_comparison("pair_a", rating_old=None, rating_new=7, preference=None, flags=[], comment="")
    with pytest.raises(ValueError, match="preference"):
        store.upsert_comparison("pair_a", rating_old=None, rating_new=None, preference="maybe", flags=[], comment="")
    with pytest.raises(ValueError, match="unknown flag"):
        store.upsert_comparison(
            "pair_a", rating_old=None, rating_new=None, preference=None, flags=["not-a-flag"], comment=""
        )
    assert PREFERENCES == ("old", "new", "equal")


def test_comparison_csv_export(tmp_path: Path) -> None:
    pair = _pair_item()
    unrated = _pair_item(pair_id="pair_b", image_id="img_b")
    store = RatingStore(tmp_path / "ratings.jsonl")
    store.upsert_comparison(
        "pair_a",
        rating_old=2,
        rating_new=5,
        preference="new",
        flags=["thai_wording", "ambiguous"],
        comment="ใหม่ดีกว่า, ชัดเจน",
    )

    fields, rows = _csv_rows(store.export_comparison_csv([pair, unrated]).encode("utf-8"))

    assert fields == COMPARISON_CSV_FIELDS
    assert len(rows) == 2
    first = rows[0]
    assert first["pair_id"] == "pair_a" and first["image_id"] == "img_pair"
    assert first["domain"] == "thai_real" and first["task_type"] == "existence"
    assert first["old_question"] == "คำถามเก่า" and first["new_question"] == "คำถามใหม่"
    assert first["old_rating"] == "2" and first["new_rating"] == "5" and first["preference"] == "new"
    assert first["flags"] == "ambiguous;thai_wording"
    assert first["comment"] == "ใหม่ดีกว่า, ชัดเจน"
    assert first["license"] == "cc-by-4.0" and first["attribution"] == "Bob"
    assert rows[1]["pair_id"] == "pair_b" and rows[1]["old_rating"] == ""
    assert first["updated_at"]


def test_csv_export_joins_latest_rating(tmp_path: Path) -> None:
    items = _write_bundle(tmp_path)
    store = RatingStore(tmp_path / "ratings.jsonl")
    store.upsert("qa_a", rating=5, verdict="accept", flags=["ambiguous"], comment="note, with comma")
    csv_text = store.export_csv(items)
    header, row = csv_text.splitlines()[:2]
    assert header.startswith("qa_id,image_id,domain")
    assert header.split(",") == SINGLE_CSV_FIELDS
    assert "qa_a" in row and "note, with comma" in row and "cc-by-4.0" in row


def test_load_bundle_requires_items(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _load_bundle(tmp_path)
    tmp_path.joinpath("records.json").write_text('{"items": []}', encoding="utf-8")
    with pytest.raises(ValueError):
        _load_bundle(tmp_path)


def test_api_bundle_passes_comparison_items_through(tmp_path: Path) -> None:
    items = [_pair_item()]
    _write_records(tmp_path, items)
    with _ReviewServer(tmp_path, items) as server:
        body = server.get_json("/api/bundle")
        _status, page = server.request("/")

    assert body["items"] == items
    assert body["ratings"] == {}
    page_text = page.decode("utf-8")
    assert "__FLAGS__" not in page_text and "__VERDICTS__" not in page_text and "__PREFERENCES__" not in page_text
    assert 'const PREFERENCES = ["old", "new", "equal"];' in page_text
    assert 'id="compare-view"' in page_text
    assert 'class="compare"' in page_text and 'class="variant old"' in page_text and 'class="variant new"' in page_text
    assert 'id="variant-new-stars"' in page_text
    assert 'value="prefer_new"' in page_text
    assert "/api/export_comparison.csv" in page_text


def test_api_rate_comparison_persists(tmp_path: Path) -> None:
    items = [_pair_item()]
    _write_records(tmp_path, items)
    payload = {
        "pair_id": "pair_a",
        "rating_old": 2,
        "rating_new": 5,
        "preference": "new",
        "flags": ["thai_wording"],
        "comment": "ใหม่ดีกว่า",
    }
    with _ReviewServer(tmp_path, items) as server:
        status, body = server.post_json("/api/rate", payload)
        bundle = server.get_json("/api/bundle")
        ratings = server.get_json("/api/ratings")

    assert status == 200
    entry = body["entry"]
    assert entry["kind"] == "comparison"
    assert (entry["rating_old"], entry["rating_new"], entry["preference"]) == (2, 5, "new")
    assert entry["flags"] == ["thai_wording"]
    assert entry["comment"] == "ใหม่ดีกว่า"
    assert bundle["ratings"]["pair_a"] == entry
    assert ratings["pair_a"] == entry
    assert json.loads((tmp_path / "ratings.jsonl").read_text(encoding="utf-8").splitlines()[-1]) == entry


def test_api_rate_comparison_validation(tmp_path: Path) -> None:
    items = [_pair_item()]
    _write_records(tmp_path, items)
    base = {
        "pair_id": "pair_a",
        "rating_old": None,
        "rating_new": None,
        "preference": None,
        "flags": [],
        "comment": "",
    }
    invalid = [
        {**base, "pair_id": "missing"},
        {**base, "rating_old": 9},
        {**base, "rating_new": "4"},
        {**base, "preference": "maybe"},
        {**base, "flags": ["not-a-flag"]},
        {**base, "flags": "thai_wording"},
        {**base, "comment": 3},
    ]
    with _ReviewServer(tmp_path, items) as server:
        for payload in invalid:
            status, body = server.post_json("/api/rate", payload)
            assert status == 400, payload
        status, body = server.post_json("/api/rate", base)
        assert status == 200
        assert body["entry"]["rating_old"] is None and body["entry"]["preference"] is None


def test_api_single_mode_unchanged(tmp_path: Path) -> None:
    items = [_single_item()]
    _write_records(tmp_path, items)
    with _ReviewServer(tmp_path, items) as server:
        status, body = server.post_json(
            "/api/rate",
            {"qa_id": "qa_a", "rating": 4, "verdict": "accept", "flags": ["ambiguous"], "comment": "ok"},
        )
        bad_status, _ = server.post_json("/api/rate", {"qa_id": "qa_a", "rating": 9, "verdict": None, "flags": []})
        unknown_status, _ = server.post_json("/api/rate", {"qa_id": "missing", "rating": 3, "flags": []})
        export_status, export_body = server.request("/api/export.csv")
        comparison_status, comparison_body = server.request("/api/export_comparison.csv")
        _page_status, page = server.request("/")

    assert status == 200
    entry = body["entry"]
    assert entry["qa_id"] == "qa_a" and entry["rating"] == 4 and entry["verdict"] == "accept"
    assert "kind" not in entry
    assert bad_status == 400 and unknown_status == 400
    assert export_status == 200
    fields, rows = _csv_rows(export_body)
    assert fields == SINGLE_CSV_FIELDS
    assert rows[0]["qa_id"] == "qa_a" and rows[0]["rating"] == "4" and rows[0]["verdict"] == "accept"
    assert comparison_status == 200
    comparison_fields, comparison_rows = _csv_rows(comparison_body)
    assert comparison_fields == COMPARISON_CSV_FIELDS
    assert comparison_rows == []
    page_text = page.decode("utf-8")
    assert 'id="single-view"' in page_text and 'id="compare-view"' in page_text


def test_api_comparison_only_export_csv_returns_comparison_csv(tmp_path: Path) -> None:
    items = [_pair_item()]
    _write_records(tmp_path, items)
    with _ReviewServer(tmp_path, items) as server:
        server.post_json(
            "/api/rate",
            {"pair_id": "pair_a", "rating_old": 1, "rating_new": 5, "preference": "new", "flags": [], "comment": ""},
        )
        status, body = server.request("/api/export.csv")
        pairs_status, pairs_body = server.request("/api/export_comparison.csv")

    assert status == 200 and pairs_status == 200
    fields, rows = _csv_rows(body)
    assert fields == COMPARISON_CSV_FIELDS
    assert rows[0]["pair_id"] == "pair_a" and rows[0]["old_rating"] == "1" and rows[0]["new_rating"] == "5"
    pair_fields, pair_rows = _csv_rows(pairs_body)
    assert pair_fields == COMPARISON_CSV_FIELDS
    assert pair_rows == rows


def test_api_mixed_bundle_exports_each_kind(tmp_path: Path) -> None:
    items = [_single_item(), _pair_item()]
    _write_records(tmp_path, items)
    with _ReviewServer(tmp_path, items) as server:
        single_status, single_body = server.request("/api/export.csv")
        pair_status, pair_body = server.request("/api/export_comparison.csv")

    assert single_status == 200 and pair_status == 200
    single_fields, single_rows = _csv_rows(single_body)
    pair_fields, pair_rows = _csv_rows(pair_body)
    assert single_fields == SINGLE_CSV_FIELDS and [row["qa_id"] for row in single_rows] == ["qa_a"]
    assert pair_fields == COMPARISON_CSV_FIELDS and [row["pair_id"] for row in pair_rows] == ["pair_a"]


def test_comparison_filter_values_cover_metadata_and_qa() -> None:
    values = comparison_filter_values(_pair_item(metadata=_candidate_metadata()))

    assert values["config"] == {"candidates_3"}
    assert values["model"] == {"openai/gpt-4o"}
    assert values["status"] == {"selected"}
    assert values["domain"] == {"thai_real"}
    assert {"existence", "LOCATE", "RELATE"} <= values["skill"]
    assert {"easy", "medium"} <= values["difficulty"]


def test_api_bundle_passes_candidate_metadata_through(tmp_path: Path) -> None:
    items = [_pair_item(metadata=_candidate_metadata())]
    _write_records(tmp_path, items)
    with _ReviewServer(tmp_path, items) as server:
        body = server.get_json("/api/bundle")

    assert body["items"] == items
    old_variant, new_variant = body["items"][0]["variants"]
    assert new_variant["status"] == "selected"
    metadata = new_variant["metadata"]
    assert metadata["config"] == "candidates_3"
    assert metadata["candidate_rank"] == 1 and metadata["candidates_generated"] == 3
    assert metadata["operation_steps"][1]["depends_on"] == [1]
    assert metadata["critic"]["dimensions"]["grounding"]["passed"] is True
    assert "status" not in old_variant and "metadata" not in old_variant


def test_comparison_csv_exports_candidate_metadata(tmp_path: Path) -> None:
    pair = _pair_item(metadata=_candidate_metadata())
    store = RatingStore(tmp_path / "ratings.jsonl")
    store.upsert_comparison("pair_a", rating_old=2, rating_new=4, preference="new", flags=[], comment="ok")

    fields, rows = _csv_rows(store.export_comparison_csv([pair]).encode("utf-8"))

    assert fields == COMPARISON_CSV_FIELDS
    row = rows[0]
    assert row["config"] == "candidates_3"
    assert row["domain"] == "thai_real" and row["task_type"] == "existence"
    assert row["difficulty_band"] == "medium"
    assert row["skill"] == "existence"
    assert row["old_question"] == "คำถามเก่า" and row["new_question"] == "คำถามใหม่"
    assert row["new_answer_th"] == "ใช่"
    assert row["new_answer_symbolic"] == '{"type":"label","value":"left"}'
    assert row["reasoning_primitives"] == "LOCATE;RELATE"
    assert row["operation_steps"] == "1 LOCATE ต้นไม้: find the tree | 2 RELATE บ้าน <- 1: tree is left of house"
    assert row["generator_reasoning"] == "Find the tree, then relate it to the house."
    assert row["solver_answer"].startswith('{"answer_th":"ซ้าย"')
    assert row["status"] == "selected"
    assert row["old_rating"] == "2" and row["new_rating"] == "4" and row["preference"] == "new"
    assert row["generator_model"] == "openai/gpt-4o"
    assert row["solver_model"] == "qwen/qwen3-vl-8b-instruct"
    assert row["critic_model"] == "anthropic/claude-sonnet-4"
    assert row["image_path"] == "data/images/thai/abc.jpg"
    assert row["source_url"] == "https://example.org/candidate/pair_a"
    assert row["updated_at"]


def test_comparison_csv_tolerates_missing_metadata(tmp_path: Path) -> None:
    pair = _pair_item(status=None, metadata={})
    store = RatingStore(tmp_path / "ratings.jsonl")

    fields, rows = _csv_rows(store.export_comparison_csv([pair]).encode("utf-8"))

    assert fields == COMPARISON_CSV_FIELDS
    row = rows[0]
    assert row["config"] == "" and row["status"] == ""
    assert row["difficulty_band"] == "easy" and row["skill"] == "existence"
    assert row["reasoning_primitives"] == "" and row["operation_steps"] == ""
    assert row["generator_reasoning"] == "" and row["solver_answer"] == ""
    assert row["generator_model"] == "" and row["image_path"] == ""
    assert row["source_url"] == "https://example.org/pair"


def test_comparison_export_honours_query_filters(tmp_path: Path) -> None:
    selected = _pair_item(metadata=_candidate_metadata())
    rejected = _pair_item(
        "pair_b",
        "img_b",
        status="rejected",
        metadata={
            "config": "candidates_6",
            "generator_model": "google/gemini-2.5-pro",
            "task_type": "counting",
            "difficulty_band": "hard",
            "reasoning_primitives": ["COUNT"],
            "operation_steps": [{"step": 1, "primitive": "COUNT", "target": "ต้นไม้", "depends_on": []}],
        },
    )
    items = [selected, rejected]
    _write_records(tmp_path, items)
    cases = {
        "": ["pair_a", "pair_b"],
        "?status=selected": ["pair_a"],
        "?status=rejected": ["pair_b"],
        "?status=image_rejected": [],
        "?config=candidates_3": ["pair_a"],
        "?config=candidates_9": [],
        "?model=" + quote("google/gemini-2.5-pro"): ["pair_b"],
        "?domain=thai_real": ["pair_a", "pair_b"],
        "?difficulty=hard": ["pair_b"],
        "?skill=COUNT": ["pair_b"],
        "?skill=LOCATE": ["pair_a"],
        "?skill=counting": ["pair_b"],
        "?status=all": ["pair_a", "pair_b"],
    }
    with _ReviewServer(tmp_path, items) as server:
        for query, expected in cases.items():
            status, body = server.request("/api/export_comparison.csv" + query)
            assert status == 200, query
            fields, rows = _csv_rows(body)
            assert fields == COMPARISON_CSV_FIELDS, query
            assert [row["pair_id"] for row in rows] == expected, query
        fallback_status, fallback_body = server.request("/api/export.csv?status=rejected")
        _fields, fallback_rows = _csv_rows(fallback_body)

    assert fallback_status == 200
    assert [row["pair_id"] for row in fallback_rows] == ["pair_b"]


def test_filtered_export_keeps_latest_ratings(tmp_path: Path) -> None:
    items = [
        _pair_item(metadata=_candidate_metadata()),
        _pair_item("pair_b", "img_b", status="rejected", metadata={"config": "candidates_6"}),
    ]
    _write_records(tmp_path, items)
    with _ReviewServer(tmp_path, items) as server:
        post_status, _body = server.post_json(
            "/api/rate",
            {"pair_id": "pair_a", "rating_old": 3, "rating_new": 5, "preference": "new", "flags": [], "comment": ""},
        )
        export_status, export_body = server.request("/api/export_comparison.csv?status=selected")

    assert post_status == 200 and export_status == 200
    _fields, rows = _csv_rows(export_body)
    assert len(rows) == 1
    assert rows[0]["pair_id"] == "pair_a"
    assert rows[0]["old_rating"] == "3" and rows[0]["new_rating"] == "5"
    assert rows[0]["preference"] == "new" and rows[0]["updated_at"]


def test_comparison_page_renders_evidence_and_filters(tmp_path: Path) -> None:
    items = [_pair_item(metadata=_candidate_metadata())]
    _write_records(tmp_path, items)
    with _ReviewServer(tmp_path, items) as server:
        _status, page = server.request("/")

    text = page.decode("utf-8")
    for marker in (
        'id="compare-filters"',
        'id="filter-config"',
        'id="filter-model"',
        'id="filter-domain"',
        'id="filter-difficulty"',
        'id="filter-skill"',
        'id="filter-status"',
        'id="variant-old-evidence"',
        'id="variant-new-evidence"',
        "function statusBadge",
        "function stepsHtml",
        "function solverHtml",
        "function criticHtml",
        "function evidenceMarkup",
        "function filterValues",
        "function populateCompareFilters",
        "variant.status",
        "metadata.reasoning_primitives",
        "metadata.operation_steps",
        "metadata.answer_symbolic",
        "metadata.generator_reasoning",
        "metadata.solver_answer",
        "metadata.critic",
        "metadata.generator_model",
        "metadata.solver_model",
        "metadata.critic_model",
        "metadata.cost_usd",
        "metadata.image_path",
        "metadata.source_url",
        "depends_on",
    ):
        assert marker in text, marker
