"""Human-labeling validator QC bundle: build, label persistence, export and rendering.

The fixtures reproduce the shapes the real pool has: an accepted candidate with full
stage evidence, a rejected candidate with a solver disagreement, a CSV-only row whose
run artifact was never merged, an image-level rejection, an old revision with no stage
evidence, and a row whose image cannot be resolved. Every test drives the public build
or server API, so a broken stage decision, label write or CSV join fails the suite.
"""

from __future__ import annotations

import csv
import io
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from PIL import Image

from scripts.validator_qc import (
    CSV_REQUIRED_COLUMNS,
    EXPORT_FIELDS,
    LABELS_FILE,
    LabelStore,
    _Handler,
    _label_payload,
    build_bundle,
    load_bundle,
    load_pool,
    load_run_artifacts,
    main,
    render_export_csv,
)

POOL_COLUMNS = [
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

CONFIGS = ("cfg_a", "cfg_b", "cfg_c", "cfg_old")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_image(path: Path, color: tuple[int, int, int] = (150, 110, 70)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (48, 32), color).save(path, "JPEG")
    return path


def _candidate_record(
    *,
    image_id: str,
    question: str,
    answer_th: str,
    symbolic: dict[str, Any],
    status: str,
    candidate_index: int = 0,
    rejection_codes: list[str] | None = None,
    solver_answer: dict[str, Any] | None = None,
    agreement: str | None = None,
    critic: dict[str, Any] | None = None,
    answer_contract: dict[str, Any] | None = None,
    difficulty_axes: dict[str, Any] | None = None,
    verification: dict[str, Any] | None = None,
    crosscheck: dict[str, Any] | None = None,
    requested_skill: str | None = "relative_position",
    requested_difficulty: str | None = "easy",
    image_path: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "candidate_index": candidate_index,
        "candidates_generated": 2,
        "status": status,
        "image_id": image_id,
        "question_th": question,
        "answer_th": answer_th,
        "answer_symbolic": symbolic,
        "task_type": "relative_position",
        "difficulty_band": "easy",
        "reference_frame": "image",
        "reasoning_primitives": ["RELATE"],
        "operation_steps": [
            {"step": 1, "primitive": "RELATE", "target": "cup-jar", "depends_on": [], "detail": "compare"}
        ],
        "reasoning_depth": 1,
        "reasoning_th": "the cup sits left of the jar in the photo",
        "grounded_labels": ["cup", "jar"],
        "uncertainty_flags": [],
        "solver_answer": solver_answer,
        "agreement": agreement,
        "critic": critic,
        "crosscheck": crosscheck,
        "answer_contract": answer_contract,
        "difficulty_axes": difficulty_axes,
        "verification": verification,
        "reference_grounding": None,
        "affordance": None,
        "repair": None,
        "soft_quality": None,
        "reclassified": None,
        "solver_tokens_in": 100,
        "solver_tokens_out": 20,
        "solver_cost_usd": 0.0002,
        "critic_tokens_in": 80,
        "critic_tokens_out": 15,
        "critic_cost_usd": 0.0001,
        "rejection_codes": list(rejection_codes or []),
        "style_flags": [],
        "scores": {"reasoning_depth": 1.0},
        "model_config": "test",
        "generator_model": "test/generator",
        "solver_model": "test/solver",
        "critic_model": "test/critic",
        "domain": "thai_real",
        "requested_skill": requested_skill,
        "requested_difficulty": requested_difficulty,
        "image_path": image_path,
    }
    record.update(extra)
    return record


def _critic(passed: bool = True) -> dict[str, Any]:
    names = ("meaningfulness", "thai_quality", "ambiguity", "cultural_grounding", "spatial_difficulty")
    return {
        "overall_pass": passed,
        "rejection_codes": [] if passed else ["critic_rejected"],
        "dimensions": {
            name: {
                "passed": passed,
                "score": 4 if passed else 2,
                "reason": f"{name} {'looks right' if passed else 'is not convincing'}",
            }
            for name in names
        },
    }


def _symbolic_boolean(value: bool) -> dict[str, Any]:
    return {"type": "boolean", "value": value, "schema_version": "qa/1.0", "label_th": None}


def _base_row(
    *,
    candidate_id: str,
    image_id: str,
    config: str,
    status: str,
    question: str,
    answer_th: str = "ใช่",
    symbolic: dict[str, Any] | None = None,
    image_path: str = "",
    solver_answer: dict[str, Any] | None = None,
    task_type: str = "relative_position",
    difficulty_band: str = "easy",
) -> dict[str, str]:
    row = {column: "" for column in POOL_COLUMNS}
    row.update(
        {
            "pair_id": candidate_id,
            "image_id": image_id,
            "config": config,
            "domain": "thai_real",
            "task_type": task_type,
            "difficulty_band": difficulty_band,
            "skill": task_type,
            "old_question": "ในภาพมีถ้วยหรือไม่?",
            "new_question": question,
            "new_answer_th": answer_th,
            "new_answer_symbolic": json.dumps(symbolic if symbolic is not None else _symbolic_boolean(True)),
            "reasoning_primitives": "RELATE",
            "operation_steps": "1 RELATE cup-jar",
            "generator_reasoning": "เห็นถ้วยอยู่ทางซ้ายของจาน",
            "solver_answer": json.dumps(solver_answer) if solver_answer else "",
            "status": status,
            "license": "cc-by-4.0",
            "attribution": "Test Author",
            "generator_model": "test/generator",
            "solver_model": "test/solver",
            "critic_model": "test/critic",
            "image_path": image_path,
            "source_url": "https://example.org/photo",
        }
    )
    return row


def _write_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=POOL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
    return path


def _fixture(tmp_path: Path) -> dict[str, Any]:
    """Write the pool CSV, three run artifact directories and a small image set."""
    images = tmp_path / "images"
    image_a = _make_image(images / "img_a.jpg")
    image_b = _make_image(images / "img_b.jpg", (70, 120, 150))
    _make_image(images / "img_b2.jpg", (120, 60, 60))
    rows = [
        _base_row(
            candidate_id="cfg_a::img_a::0",
            image_id="img_a",
            config="cfg_a",
            status="selected",
            question="ถ้วยอยู่ซ้ายของจานหรือไม่",
            image_path=str(image_a),
            solver_answer={"answer_th": "ใช่", "answer_symbolic": _symbolic_boolean(True), "confidence": 0.91},
        ),
        _base_row(
            candidate_id="cfg_a::img_a::1",
            image_id="img_a",
            config="cfg_a",
            status="rejected",
            question="ถ้วยใหญ่กว่าจานหรือไม่",
            symbolic=_symbolic_boolean(False),
            image_path=str(image_a),
            solver_answer={"answer_th": "ไม่ใช่", "answer_symbolic": _symbolic_boolean(True), "confidence": 0.62},
        ),
        _base_row(
            candidate_id="cfg_b::img_b::0",
            image_id="img_b",
            config="cfg_b",
            status="rejected",
            question="แก้วอยู่บนจานหรือไม่",
            symbolic=_symbolic_boolean(True),
            image_path=str(image_b),
        ),
        _base_row(
            candidate_id="cfg_b::img_b2::0",
            image_id="img_b2",
            config="",
            status="image_rejected",
            question="—",
            answer_th="—",
            symbolic=_symbolic_boolean(False),
        ),
        _base_row(
            candidate_id="cfg_old::img_a::0",
            image_id="img_a",
            config="cfg_old",
            status="selected",
            question="จานอยู่ใต้ถ้วยหรือไม่",
            image_path=str(image_a),
        ),
        _base_row(
            candidate_id="cfg_a::img_missing::0",
            image_id="img_missing",
            config="cfg_a",
            status="selected",
            question="วัตถุสีแดงอยู่ใกล้วัตถุสีน้ำเงินหรือไม่",
            task_type="comparison",
            image_path="",
        ),
        _base_row(
            candidate_id="cfg_c::img_b::0",
            image_id="img_b",
            config="cfg_c",
            status="rejected",
            question="จานอยู่ด้านหน้าถ้วยหรือไม่",
            symbolic=_symbolic_boolean(True),
            image_path=str(image_b),
        ),
    ]
    pool_path = _write_csv(tmp_path / "pool.csv", rows)

    run_a = tmp_path / "run_a"
    _write_jsonl(
        run_a / "vlm_candidates.jsonl",
        [
            _candidate_record(
                image_id="img_a",
                question="ถ้วยอยู่ซ้ายของจานหรือไม่",
                answer_th="ใช่",
                symbolic=_symbolic_boolean(True),
                status="selected",
                candidate_index=0,
                solver_answer={"answer_th": "ใช่", "answer_symbolic": _symbolic_boolean(True), "confidence": 0.91},
                agreement="agree",
                critic=_critic(True),
                answer_contract={
                    "clean": True,
                    "roundtrip_ok": True,
                    "findings": [],
                    "expected_answer_types": ["boolean"],
                },
                difficulty_axes={"declared_band": "easy", "supported_band": "easy", "accepted": True, "axes": {}},
                verification={
                    "accepted": True,
                    "solver_runs": [{"role": "primary", "model": "test/solver", "agreement": "agree"}],
                },
                crosscheck={"checked": False, "passed": None, "reason": "no scene graph available"},
                image_path=str(image_a),
            ),
            _candidate_record(
                image_id="img_a",
                question="ถ้วยใหญ่กว่าจานหรือไม่",
                answer_th="ใช่",
                symbolic=_symbolic_boolean(False),
                status="rejected",
                candidate_index=1,
                rejection_codes=["solver_disagreement"],
                solver_answer={"answer_th": "ไม่ใช่", "answer_symbolic": _symbolic_boolean(True), "confidence": 0.62},
                agreement="disagree",
                critic=_critic(True),
                answer_contract={
                    "clean": True,
                    "roundtrip_ok": True,
                    "findings": [],
                    "expected_answer_types": ["boolean"],
                },
                difficulty_axes={"declared_band": "easy", "supported_band": "easy", "accepted": True, "axes": {}},
                verification={
                    "accepted": False,
                    "solver_runs": [{"role": "primary", "model": "test/solver", "agreement": "disagree"}],
                },
                image_path=str(image_a),
            ),
            _candidate_record(
                image_id="img_missing",
                question="วัตถุสีแดงอยู่ใกล้วัตถุสีน้ำเงินหรือไม่",
                answer_th="ใช่",
                symbolic=_symbolic_boolean(True),
                status="selected",
                candidate_index=0,
                critic=_critic(True),
                answer_contract={"clean": True, "roundtrip_ok": True, "findings": []},
                difficulty_axes={"declared_band": "easy", "supported_band": "easy", "accepted": True, "axes": {}},
                task_type="comparison",
                image_path=None,
            ),
        ],
    )
    run_b = tmp_path / "run_b"
    _write_jsonl(run_b / "vlm_candidates.jsonl", [])
    _write_jsonl(
        run_b / "vlm_image_rejections.jsonl",
        [
            {
                "image_id": "img_b2",
                "code": "image_unsuitable",
                "detail": "the photo is a postcard back with no spatial scene",
                "cultural_relevance": "thai_context",
            }
        ],
    )
    run_old = tmp_path / "run_old"
    _write_jsonl(
        run_old / "vlm_candidates.jsonl",
        [
            _candidate_record(
                image_id="img_a",
                question="จานอยู่ใต้ถ้วยหรือไม่",
                answer_th="ใช่",
                symbolic=_symbolic_boolean(True),
                status="selected",
                candidate_index=0,
                answer_contract=None,
                difficulty_axes=None,
                critic=None,
                solver_answer=None,
                agreement=None,
                verification=None,
                crosscheck=None,
                image_path=str(image_a),
            )
        ],
    )
    index_path = _write_jsonl(
        tmp_path / "index.jsonl",
        [{"image_id": "img_b2", "thumb": "images/img_b2.jpg", "full": "images/img_b2.jpg", "image": {}}],
    )
    return {
        "pool": pool_path,
        "images": images,
        "run_a": run_a,
        "run_b": run_b,
        "run_old": run_old,
        "index": index_path,
    }


def _build(tmp_path: Path, fixture: dict[str, Any], **kwargs: Any) -> tuple[Path, dict[str, Any]]:
    runs = {
        "cfg_a": load_run_artifacts("cfg_a", fixture["run_a"]),
        "cfg_b": load_run_artifacts("cfg_b", fixture["run_b"]),
        "cfg_old": load_run_artifacts("cfg_old", fixture["run_old"]),
    }
    out = tmp_path / "bundle"
    manifest = build_bundle(
        fixture["pool"],
        out,
        runs=runs,
        image_roots=[fixture["images"]],
        image_indexes=[fixture["index"]],
        **kwargs,
    )
    return out, manifest


def _load_candidates(bundle: Path) -> list[dict[str, Any]]:
    candidates, _manifest = load_bundle(bundle)
    return candidates


def _by_id(candidates: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {candidate["candidate_id"]: candidate for candidate in candidates}


def _stages(candidate: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {stage["stage"]: stage for stage in candidate["stages"]}


class _ValidatorServer:
    """Run the real label handler on a loopback port for one test."""

    def __init__(self, bundle: Path) -> None:
        candidates, manifest = load_bundle(bundle)
        page = (bundle / "index.html").read_bytes()
        handler = type("TestValidatorHandler", (_Handler,), {})
        handler.bundle_dir = bundle
        handler.candidates = candidates
        handler.manifest = manifest
        handler.store = LabelStore(bundle / LABELS_FILE)
        handler.page = page
        self.bundle = bundle
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> _ValidatorServer:
        self.thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def get(self, path: str) -> tuple[int, bytes, str]:
        try:
            with urlopen(self.base_url + path) as response:
                return response.status, response.read(), response.headers.get("Content-Type", "")
        except HTTPError as error:
            return error.code, error.read(), error.headers.get("Content-Type", "")

    def get_json(self, path: str) -> dict[str, Any]:
        status, body, _content_type = self.get(path)
        assert status == 200
        return json.loads(body)

    def post(self, path: str, payload: Any) -> tuple[int, Any]:
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        request = Request(self.base_url + path, data=body, headers={"Content-Type": "application/json"})
        try:
            with urlopen(request) as response:
                return response.status, json.loads(response.read())
        except HTTPError as error:
            return error.code, error.read().decode("utf-8")


# ---------------------------------------------------------------------------
# Bundle build
# ---------------------------------------------------------------------------


def test_build_bundle_records_accepted_and_rejected(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    bundle, manifest = _build(tmp_path, fixture)
    candidates = _load_candidates(bundle)
    assert len(candidates) == 7
    assert manifest["counts"] == {
        "pool": 7,
        "candidates": 7,
        "selected": 3,
        "rejected": 3,
        "image_rejected": 1,
        "configs": 4,
        "by_config": {"cfg_a": 3, "cfg_b": 2, "cfg_c": 1, "cfg_old": 1},
        "images": 4,
        "previews": 3,
    }
    assert (bundle / "index.html").is_file()
    assert (bundle / "README.md").is_file()
    assert (bundle / "manifest.json").is_file()
    assert manifest["missing"]["images"][0]["image_id"] == "img_missing"
    assert manifest["missing"]["csv_only"] == ["cfg_c::img_b::0"]
    assert manifest["missing"]["unmatched"] == ["cfg_b::img_b::0"]

    accepted = _by_id(candidates)["cfg_a::img_a::0"]
    assert accepted["status"] == "selected"
    assert accepted["automated"]["accepted"] is True
    assert accepted["automated"]["deciding_stage"] == ""
    assert accepted["automated"]["cost_usd"] == pytest.approx(0.0003)
    accepted_stages = _stages(accepted)
    assert len(accepted["stages"]) == 10
    assert accepted_stages["answer_contract"]["decision"] == "passed"
    assert accepted_stages["solver_disagreement"]["decision"] == "passed"
    assert "blind solver agree" in accepted_stages["solver_disagreement"]["reason"]

    rejected = _by_id(candidates)["cfg_a::img_a::1"]
    assert rejected["status"] == "rejected"
    rejected_stages = _stages(rejected)
    assert rejected["automated"]["deciding_stage"] == "solver_disagreement"
    assert rejected_stages["solver_disagreement"]["decision"] == "rejected"
    assert rejected_stages["solver_disagreement"]["codes"] == ["solver_disagreement"]
    assert "expected boolean=False" in rejected_stages["solver_disagreement"]["reason"]
    assert rejected_stages["answer_contract"]["decision"] == "passed"
    assert rejected_stages["final_selection"]["decision"] == "not_reached"
    assert rejected["rejection"]["reasons"][0]["recoverable"] is False


def test_build_keeps_stage_placeholders_for_old_revisions_and_csv_only(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    bundle, _manifest = _build(tmp_path, fixture)
    candidates = _by_id(_load_candidates(bundle))

    old = candidates["cfg_old::img_a::0"]
    old_stages = _stages(old)
    assert old["status"] == "selected"
    assert old_stages["generation_schema"]["decision"] == "passed"
    assert old_stages["answer_contract"]["decision"] == "not_recorded"
    assert old_stages["difficulty"]["decision"] == "not_recorded"
    assert old_stages["solver_disagreement"]["decision"] == "not_recorded"
    assert old_stages["critic_rejection"]["decision"] == "not_recorded"
    assert old_stages["final_selection"]["decision"] == "passed"
    assert "does not record" in old_stages["answer_contract"]["reason"]
    assert old["merge"]["source"] == "artifact:cfg_old"
    assert old["merge"]["capabilities"]["answer_contract"] is False

    csv_only = candidates["cfg_c::img_b::0"]
    csv_stages = _stages(csv_only)
    assert csv_only["merge"]["source"] == "csv"
    assert csv_only["merge"]["matched_by"] is None
    assert csv_stages["answer_contract"]["decision"] == "not_recorded"
    assert "no candidate artifact was merged" in csv_stages["answer_contract"]["reason"]
    assert csv_stages["final_selection"]["decision"] == "rejected"
    assert "CSV records status" in csv_stages["final_selection"]["reason"]

    unmatched = candidates["cfg_b::img_b::0"]
    assert unmatched["merge"]["source"] == "artifact-unmatched"
    assert _stages(unmatched)["generation_schema"]["decision"] == "not_recorded"


def test_build_image_rejection_merges_image_artifact(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    bundle, _manifest = _build(tmp_path, fixture)
    image_rejected = _by_id(_load_candidates(bundle))["cfg_b::img_b2::0"]
    assert image_rejected["status"] == "image_rejected"
    assert image_rejected["config"] == "cfg_b"
    assert image_rejected["merge"]["image_rejection"] == "artifact:cfg_b"
    stages = _stages(image_rejected)
    assert stages["generation_schema"]["decision"] == "rejected"
    assert stages["generation_schema"]["codes"] == ["image_unsuitable"]
    assert "postcard back" in stages["generation_schema"]["reason"]
    assert stages["final_selection"]["decision"] == "not_reached"
    assert image_rejected["rejection"]["deciding_stage"] == "generation_schema"
    assert image_rejected["image"]["preview"] == "images/img_b2.jpg"


def test_build_missing_image_and_missing_fields_are_safe(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    pool = fixture["pool"]
    rows = load_pool(pool)
    broken = dict(rows[5])
    broken["new_answer_symbolic"] = "not-json"
    broken["generator_reasoning"] = ""
    broken["task_type"] = ""
    broken["difficulty_band"] = ""
    _write_csv(pool, [*rows[:5], broken, *rows[6:]])
    bundle, _manifest = _build(tmp_path, fixture)
    candidate = _by_id(_load_candidates(bundle))["cfg_a::img_missing::0"]
    assert candidate["image"]["preview"] is None
    assert "no readable image" in candidate["image"]["missing_reason"]
    assert candidate["answer_symbolic"] is None
    assert "unparseable JSON cell" in candidate["answer_symbolic_error"]
    assert candidate["question"]
    assert len(candidate["stages"]) == 10
    page = (bundle / "index.html").read_text(encoding="utf-8")
    assert "image not available in this bundle" in page
    assert "not_recorded" in page


def test_build_refuses_overwrite_and_preserves_labels(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    bundle, _manifest = _build(tmp_path, fixture)
    labels = bundle / LABELS_FILE
    labels.write_text('{"candidate_id": "cfg_a::img_a::0", "verdict": "correct"}\n', encoding="utf-8")
    with pytest.raises(FileExistsError):
        _build(tmp_path, fixture)
    _build(tmp_path, fixture, force=True)
    assert labels.is_file()
    assert "cfg_a::img_a::0" in labels.read_text(encoding="utf-8")


def test_pool_validation_rejects_bad_csv(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    bad_columns = tmp_path / "bad_columns.csv"
    bad_columns.write_text("pair_id,image_id\nx,y\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lacks required columns"):
        load_pool(bad_columns)
    assert "new_question" in CSV_REQUIRED_COLUMNS
    rows = load_pool(fixture["pool"])
    duplicate = tmp_path / "duplicate.csv"
    _write_csv(duplicate, [*rows, rows[0]])
    with pytest.raises(ValueError, match="duplicate pair_id"):
        load_pool(duplicate)
    bad_status = tmp_path / "bad_status.csv"
    changed = dict(rows[0])
    changed["status"] = "accepted?"
    _write_csv(bad_status, [changed])
    with pytest.raises(ValueError, match="status"):
        load_pool(bad_status)


def test_stratified_sample_keeps_accepted_and_rejected(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    limited, manifest = _build(tmp_path, fixture, limit=4)
    candidates = _load_candidates(limited)
    assert len(candidates) == 4
    statuses = {candidate["status"] for candidate in candidates}
    assert "selected" in statuses
    assert "rejected" in statuses
    assert manifest["sampling"]["selected"] == 4
    assert manifest["sampling"]["pool_size"] == 7
    strata = manifest["sampling"]["strata"]
    assert sum(entry["selected"] for entry in strata.values()) == 4
    full, full_manifest = _build(tmp_path, fixture, limit=None, force=True)
    assert len(_load_candidates(full)) == 7
    assert full_manifest["sampling"]["requested_limit"] is None


# ---------------------------------------------------------------------------
# Label store and validation
# ---------------------------------------------------------------------------


def test_label_store_is_append_only_and_latest_wins(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    store = LabelStore(path)
    first = store.append({"candidate_id": "c1", "verdict": "correct", "thai_quality": 4})
    assert first["updated_at"].endswith("Z")
    store.append({"candidate_id": "c1", "verdict": "incorrect", "thai_quality": 2})
    store.append({"candidate_id": "c2", "verdict": "unsure", "thai_quality": 3})
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3
    assert store.total() == 3
    snapshot = LabelStore(path).snapshot()
    assert snapshot["c1"]["verdict"] == "incorrect"
    assert snapshot["c1"]["thai_quality"] == 2
    assert snapshot["c2"]["verdict"] == "unsure"


def test_label_payload_validation(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    bundle, _manifest = _build(tmp_path, fixture)
    candidates = {candidate["candidate_id"]: candidate for candidate in _load_candidates(bundle)}
    good = {
        "candidate_id": "cfg_a::img_a::0",
        "verdict": "correct",
        "ambiguous": "no",
        "thai_quality": 4,
        "actual_difficulty": "easy",
        "grounding_ok": "yes",
        "reference_ok": "",
        "notes": "answer matches the photo",
    }
    entry = _label_payload(good, candidates)
    assert entry["ambiguous"] == 0
    assert entry["thai_quality"] == 4
    assert entry["grounding_ok"] == 1
    assert entry["reference_ok"] is None
    assert entry["pair_id"] == "cfg_a::img_a::0"
    assert entry["status"] == "selected"
    with pytest.raises(ValueError, match="unknown candidate_id"):
        _label_payload({**good, "candidate_id": "nope"}, candidates)
    for field, value, message in (
        ("verdict", "great", "verdict"),
        ("ambiguous", "maybe", "ambiguous"),
        ("thai_quality", 9, "thai_quality"),
        ("actual_difficulty", "extreme", "actual_difficulty"),
        ("grounding_ok", "perhaps", "grounding_ok"),
        ("notes", "x" * 9000, "notes"),
    ):
        with pytest.raises(ValueError, match=message):
            _label_payload({**good, field: value}, candidates)
    with pytest.raises(ValueError, match="integer 1-5"):
        _label_payload({**good, "thai_quality": True}, candidates)


# ---------------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------------


def test_api_candidates_page_and_static_files(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    bundle, _manifest = _build(tmp_path, fixture)
    with _ValidatorServer(bundle) as server:
        status, page, content_type = server.get("/")
        assert status == 200
        assert content_type.startswith("text/html")
        text = page.decode("utf-8")
        assert "Validator QC" in text
        assert "validation stages" in text
        assert "not_recorded" in text
        assert 'id="verdictGroup"' in text
        payload = server.get_json("/api/candidates")
        assert payload["label_rows"] == 0
        assert len(payload["candidates"]) == 7
        accepted = _by_id(payload["candidates"])["cfg_a::img_a::0"]
        rejected = _by_id(payload["candidates"])["cfg_a::img_a::1"]
        assert accepted["status"] == "selected"
        assert rejected["status"] == "rejected"
        assert accepted["stages"][0]["decision"] == "passed"
        assert rejected["stages"][5]["decision"] == "rejected"
        status, image, image_type = server.get("/images/img_a.jpg")
        assert status == 200
        assert image_type == "image/jpeg"
        assert image[:2] == b"\xff\xd8"
        status, _body, _content_type = server.get("/images/../../../../etc/passwd")
        assert status == 404
        status, _body, _content_type = server.get("/missing.jpg")
        assert status == 404


def test_api_label_post_persists_and_validates(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    bundle, _manifest = _build(tmp_path, fixture)
    with _ValidatorServer(bundle) as server:
        payload = {
            "candidate_id": "cfg_a::img_a::1",
            "verdict": "incorrect",
            "ambiguous": "yes",
            "thai_quality": 2,
            "actual_difficulty": "medium",
            "grounding_ok": "",
            "reference_ok": "no",
            "notes": "the validator rejected a question with two readings",
        }
        status, body = server.post("/api/labels", payload)
        assert status == 200
        assert body["entry"]["verdict"] == "incorrect"
        assert body["entry"]["ambiguous"] == 1
        assert body["entry"]["updated_at"].endswith("Z")
        assert len((bundle / LABELS_FILE).read_text(encoding="utf-8").splitlines()) == 1
        again = {**payload, "verdict": "correct"}
        status, body = server.post("/api/labels", again)
        assert status == 200
        assert len((bundle / LABELS_FILE).read_text(encoding="utf-8").splitlines()) == 2
        labels = server.get_json("/api/labels")
        assert labels["label_rows"] == 2
        assert labels["labels"]["cfg_a::img_a::1"]["verdict"] == "correct"
        for bad, message in (
            ({**payload, "thai_quality": 0}, "thai_quality"),
            ({**payload, "verdict": "nope"}, "verdict"),
            ({**payload, "candidate_id": "unknown"}, "unknown candidate_id"),
        ):
            status, body = server.post("/api/labels", bad)
            assert status == 400
            assert message in (body if isinstance(body, str) else body.decode("utf-8"))
        status, body = server.post("/api/labels", b"not json")
        assert status == 400
        status, body = server.post("/api/rate", payload)
        assert status == 404


def test_api_export_csv_joins_latest_label(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    bundle, _manifest = _build(tmp_path, fixture)
    with _ValidatorServer(bundle) as server:
        status, _body = server.post(
            "/api/labels",
            {
                "candidate_id": "cfg_a::img_a::1",
                "verdict": "incorrect",
                "ambiguous": "yes",
                "thai_quality": 2,
                "actual_difficulty": "medium",
            },
        )
        assert status == 200
        server.post(
            "/api/labels",
            {
                "candidate_id": "cfg_a::img_a::0",
                "verdict": "correct",
                "ambiguous": "no",
                "thai_quality": 5,
                "actual_difficulty": "easy",
            },
        )
        status, export, content_type = server.get("/api/export.csv")
        assert status == 200
        assert content_type.startswith("text/csv")
        reader = csv.DictReader(io.StringIO(export.decode("utf-8-sig")))
        rows = list(reader)
        assert tuple(reader.fieldnames or ()) == EXPORT_FIELDS
        assert len(rows) == 7
        by_id = {row["candidate_id"]: row for row in rows}
        labeled = by_id["cfg_a::img_a::1"]
        assert labeled["verdict"] == "incorrect"
        assert labeled["ambiguous"] == "1"
        assert labeled["thai_quality"] == "2"
        assert labeled["actual_difficulty"] == "medium"
        assert labeled["automated_status"] == "rejected"
        assert labeled["automated_deciding_stage"] == "solver_disagreement"
        assert labeled["automated_stage_codes"] == "solver_disagreement"
        assert "expected boolean=False" in labeled["automated_rejection_reasons"]
        assert labeled["solver_agreement"] == "disagree"
        assert labeled["critic_overall_pass"] == "true"
        assert labeled["difficulty_supported_band"] == "easy"
        assert labeled["difficulty_accepted"] == "true"
        assert labeled["answer_contract_clean"] == "true"
        assert labeled["cost_usd"] == "0.0003"
        unlabeled = by_id["cfg_c::img_b::0"]
        assert unlabeled["verdict"] == ""
        assert unlabeled["ambiguous"] == ""
        assert unlabeled["thai_quality"] == ""
        assert unlabeled["updated_at"] == ""
        assert unlabeled["automated_status"] == "rejected"
        assert unlabeled["automated_deciding_stage"] == "final_selection"
        assert unlabeled["automated_stage_codes"] == "not_selected"
        accepted = by_id["cfg_a::img_a::0"]
        assert accepted["verdict"] == "correct"
        assert accepted["automated_status"] == "selected"
        assert accepted["automated_deciding_stage"] == ""


def test_render_export_csv_labeled_only_and_offline_cli(tmp_path: Path) -> None:
    fixture = _fixture(tmp_path)
    bundle, _manifest = _build(tmp_path, fixture)
    candidates = _load_candidates(bundle)
    labels = {
        "cfg_a::img_a::0": {"verdict": "correct", "ambiguous": 0, "thai_quality": 4, "actual_difficulty": "easy"}
    }
    csv_text = render_export_csv(candidates, labels, labeled_only=True)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 1
    assert rows[0]["candidate_id"] == "cfg_a::img_a::0"
    store = LabelStore(bundle / LABELS_FILE)
    store.append(
        {
            "candidate_id": "cfg_a::img_a::0",
            "pair_id": "cfg_a::img_a::0",
            "config": "cfg_a",
            "image_id": "img_a",
            "status": "selected",
            "verdict": "correct",
            "ambiguous": 0,
            "thai_quality": 4,
            "actual_difficulty": "easy",
            "grounding_ok": None,
            "reference_ok": None,
            "notes": "",
        }
    )
    out = tmp_path / "labels.csv"
    assert main(["export", "--bundle", str(bundle), "--out", str(out)]) == 0
    exported = out.read_text(encoding="utf-8-sig")
    assert exported.splitlines()[0].split(",")[0] == "candidate_id"
    assert "cfg_a::img_a::0" in exported
