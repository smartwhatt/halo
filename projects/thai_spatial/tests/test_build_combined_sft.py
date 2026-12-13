"""Tests for the combined real+rendered SFT builder and its CLI.

Every fixture is synthetic and offline: one records directory of native ``ImageRecord``/``QARecord``
JSONL with tiny PNG payloads, and two curated Thai conversation files. The fixtures carry enough
rows to exercise each selection rule exactly (proportional rendered strata, the real include-all
types plus a stratified direction fill, and the proportional text allocation), a rendered row without
a reasoning trace, repeated ``(image_id, question_th)`` questions, a curated row whose leading system
turn must be replaced, and rows from the val/test splits that must never be selected.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from scripts.build_combined_sft import main as cli_main
from thai_spatial.data.export.combined_sft import (
    DEFAULT_PROMPT_VERSION,
    SCHEMA_VERSION,
    CombinedSft,
    SftTargets,
    build_combined_sft,
    write_combined_sft,
)
from thai_spatial.data.export.halo_rows import ExportError
from thai_spatial.schemas import (
    AnswerType,
    Attribution,
    ContentInfo,
    Difficulty,
    DifficultyBand,
    Domain,
    GenerationInfo,
    ImageRecord,
    ImageSource,
    LicenseDecision,
    LicenseInfo,
    Provenance,
    QARecord,
    ReferenceFrame,
    SymbolicAnswer,
    TaskType,
    VerificationCheck,
    VerificationInfo,
    VerificationStatus,
    VerifierKind,
    write_jsonl,
)

#: A real 1x1 PNG, so the "image path must exist" check never needs Pillow.
PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)

TIMESTAMP = "2026-12-12T00:00:00Z"

SYSTEM_PROMPT = "คุณเป็นผู้ช่วยวิเคราะห์ภาพและตอบคำถามเชิงพื้นที่เป็นภาษาไทย แล้วเขียนคำตอบใน <answer>...</answer>"

#: 12 rendered + 8 rare real + 12 direction real + 5 text = 37 rows; see the fixture for the strata.
TARGETS = SftTargets(rendered_rows=12, real_rows=20, text_rows=5, seed=7)

TASK_TYPES = (TaskType.RELATIVE_POSITION, TaskType.MULTI_HOP, TaskType.ORDERING)
BANDS = (DifficultyBand.EASY, DifficultyBand.MEDIUM, DifficultyBand.HARD)
BAND_SCORES = {DifficultyBand.EASY: 0.25, DifficultyBand.MEDIUM: 0.5, DifficultyBand.HARD: 0.75}


@dataclass
class Fixture:
    """One fully built synthetic combined-SFT input tree and the ids its tests assert on."""

    records_dir: Path
    curated_reasoning: Path
    curated_replay: Path
    qa_by_id: dict[str, QARecord]
    rendered_duplicate_pair: tuple[str, str]
    real_duplicate_pair: tuple[str, str]
    replay_system_user: str


def _sha16(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def _image(export_dir: Path, index: int, domain: Domain) -> ImageRecord:
    """One accepted image record whose file exists under the export root the records dir sits in."""
    image_id = "img_" + _sha16("image", domain.value, str(index))
    storage_path = f"images/{image_id}.png"
    target = export_dir / storage_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(PNG_BYTES)
    rendered = domain is Domain.RENDERED
    return ImageRecord(
        image_id=image_id,
        domain=domain,
        source=ImageSource.RENDERED if rendered else ImageSource.WIKIMEDIA_COMMONS,
        source_key=f"test:{domain.value}:{index}",
        source_url="https://example.org/page",
        file_url="https://example.org/file.png",
        license=LicenseInfo(
            id="cc-by-4.0",
            name="Creative Commons Attribution 4.0",
            decision=LicenseDecision.ALLOW,
            decision_reason="allowlisted",
            verified=True,
            verification_method="source_api",
            verified_at=TIMESTAMP,
        ),
        attribution=Attribution(
            attribution_text="Example Author, CC BY 4.0",
            source_page_url="https://example.org/page",
        ),
        content=ContentInfo(
            sha256=hashlib.sha256(PNG_BYTES).hexdigest(),
            width=1,
            height=1,
            format="PNG",
            bytes=len(PNG_BYTES),
            storage_path=storage_path,
        ),
        provenance=Provenance(retrieved_at=TIMESTAMP, pipeline_version="test", config_hash="deadbeefdeadbeef"),
    )


def _symbolic(answer_type: AnswerType) -> tuple[SymbolicAnswer, str]:
    """The stored answer type and its Thai surface form."""
    if answer_type is AnswerType.BOOLEAN:
        return SymbolicAnswer(type=AnswerType.BOOLEAN, value=True), "ใช่"
    if answer_type is AnswerType.DIRECTION:
        return SymbolicAnswer(type=AnswerType.DIRECTION, value="left"), "ทางซ้าย"
    if answer_type is AnswerType.LABEL:
        return SymbolicAnswer(type=AnswerType.LABEL, value="cup", label_th="ถ้วย"), "ถ้วย"
    if answer_type is AnswerType.ORDERED:
        return SymbolicAnswer(type=AnswerType.ORDERED, value=["cup", "plate"]), "ถ้วย -> จาน"
    if answer_type is AnswerType.COUNT:
        return SymbolicAnswer(type=AnswerType.COUNT, value=2), "สอง"
    raise AssertionError(f"the fixture does not build {answer_type}")


def _qa(
    image: ImageRecord,
    *,
    index: int,
    answer_type: AnswerType = AnswerType.BOOLEAN,
    task_type: TaskType = TaskType.RELATIVE_POSITION,
    band: DifficultyBand = DifficultyBand.EASY,
    split: str = "train",
    reasoning: str | None = None,
    question: str | None = None,
) -> QARecord:
    """One validated QA record for an image; only rendered rows normally carry a reasoning trace."""
    symbolic, answer_th = _symbolic(answer_type)
    score = BAND_SCORES[band]
    return QARecord(
        qa_id="qa_" + _sha16("qa", image.image_id, str(index)),
        image_id=image.image_id,
        domain=image.domain,
        split=split,  # type: ignore[arg-type]
        question_th=question or f"คำถามข้อ {index}: วัตถุนี้อยู่ทางซ้ายหรือไม่",
        answer_th=answer_th,
        answer_symbolic=symbolic,
        program=f"(answer {index})",
        task_type=task_type,
        difficulty=Difficulty(
            band=band,
            overall=score,
            compositional=score,
            perceptual=0.0,
            linguistic=score,
        ),
        reference_frame=ReferenceFrame.IMAGE,
        verification=VerificationInfo(
            status=VerificationStatus.VERIFIED,
            verifier=VerifierKind.DETERMINISTIC,
            checks=[VerificationCheck(name="program_executes", passed=True)],
            verified_at=TIMESTAMP,
        ),
        generation=GenerationInfo(
            method="program_first",
            generator_version="test",
            created_at=TIMESTAMP,
            config_hash="deadbeefdeadbeef",
        ),
        reasoning_th=reasoning,
    )


def _write_conversations(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _conversation(user: str, assistant: str) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]}


def build_fixture(root: Path) -> Fixture:
    """Build the synthetic input tree; its strata are chosen so every selection rule reports counts."""
    export_dir = root / "export"
    records_dir = export_dir / "records"
    records_dir.mkdir(parents=True)
    images: list[ImageRecord] = []
    qa: list[QARecord] = []
    image_index = 0

    def new_image(domain: Domain) -> ImageRecord:
        nonlocal image_index
        image = _image(export_dir, image_index, domain)
        image_index += 1
        images.append(image)
        return image

    def add(record: QARecord) -> QARecord:
        qa.append(record)
        return record

    # 36 rendered candidates, one per answer_type x task_type x band stratum, each with a trace.
    rendered_rows: list[QARecord] = []
    for answer_type, task_type, band in (
        (answer_type, task_type, band)
        for answer_type in (AnswerType.BOOLEAN, AnswerType.LABEL, AnswerType.ORDERED, AnswerType.DIRECTION)
        for task_type in TASK_TYPES
        for band in BANDS
    ):
        image = new_image(Domain.RENDERED)
        rendered_rows.append(
            add(
                _qa(
                    image,
                    index=len(qa),
                    answer_type=answer_type,
                    task_type=task_type,
                    band=band,
                    reasoning=f"วัตถุอยู่ในตำแหน่งที่กำหนด (เหตุผลข้อ {len(qa)})",
                )
            )
        )

    # Two rendered train rows without a trace: their reasoning trace is the supervision, so both are
    # skipped and counted rather than exported answer-only.
    for band in (DifficultyBand.EASY, DifficultyBand.HARD):
        image = new_image(Domain.RENDERED)
        add(_qa(image, index=len(qa), task_type=TaskType.MULTI_HOP, band=band, reasoning=None))

    # A repeated (image_id, question_th) of one always-selected boolean rendered row, and of one
    # always-included rare real row: each pair keeps exactly one record.
    rendered_source = rendered_rows[0]
    rendered_duplicate = add(
        _qa(
            next(image for image in images if image.image_id == rendered_source.image_id),
            index=len(qa),
            answer_type=AnswerType.BOOLEAN,
            task_type=rendered_source.task_type,
            band=rendered_source.difficulty.band,
            reasoning=rendered_source.reasoning_th,
            question=rendered_source.question_th,
        )
    )

    # Eight rare real rows: every include-all type is admitted in full.
    rare_specs = (
        (AnswerType.BOOLEAN, TaskType.MULTI_HOP, DifficultyBand.EASY),
        (AnswerType.BOOLEAN, TaskType.MULTI_HOP, DifficultyBand.MEDIUM),
        (AnswerType.BOOLEAN, TaskType.MULTI_HOP, DifficultyBand.HARD),
        (AnswerType.LABEL, TaskType.MULTI_HOP, DifficultyBand.EASY),
        (AnswerType.LABEL, TaskType.MULTI_HOP, DifficultyBand.MEDIUM),
        (AnswerType.LABEL, TaskType.MULTI_HOP, DifficultyBand.HARD),
        (AnswerType.ORDERED, TaskType.DEPTH_ORDER, DifficultyBand.EASY),
        (AnswerType.ORDERED, TaskType.DEPTH_ORDER, DifficultyBand.MEDIUM),
    )
    rare_rows: list[QARecord] = []
    for answer_type, task_type, band in rare_specs:
        image = new_image(Domain.THAI_REAL if len(rare_rows) % 2 == 0 else Domain.GENERAL_REAL)
        rare_rows.append(add(_qa(image, index=len(qa), answer_type=answer_type, task_type=task_type, band=band)))

    real_duplicate = add(
        _qa(
            next(image for image in images if image.image_id == rare_rows[0].image_id),
            index=len(qa),
            answer_type=AnswerType.BOOLEAN,
            task_type=rare_rows[0].task_type,
            band=rare_rows[0].difficulty.band,
            question=rare_rows[0].question_th,
        )
    )

    # Twenty direction rows over difficulty band x image domain: the fill's six strata.
    for position in range(20):
        domain = Domain.THAI_REAL if position % 2 == 0 else Domain.GENERAL_REAL
        band = BANDS[position % len(BANDS)]
        image = new_image(domain)
        add(
            _qa(
                image,
                index=len(qa),
                answer_type=AnswerType.DIRECTION,
                task_type=TaskType.RELATIVE_POSITION,
                band=band,
            )
        )

    # One train row of a type the real arm never samples (count), so it must stay out of the mix.
    count_image = new_image(Domain.THAI_REAL)
    add(_qa(count_image, index=len(qa), answer_type=AnswerType.COUNT))

    # Val/test rows with traces: the split filter must keep every one of them out.
    for split in ("val", "test"):
        image = new_image(Domain.RENDERED)
        add(
            _qa(
                image,
                index=len(qa),
                task_type=TaskType.MULTI_HOP,
                split=split,
                reasoning=f"แถว{split}ต้องไม่ถูกเลือก",
            )
        )
        real_image = new_image(Domain.THAI_REAL)
        add(
            _qa(
                real_image,
                index=len(qa),
                answer_type=AnswerType.LABEL,
                split=split,
                reasoning=f"แถว{split}ต้องไม่ถูกเลือก",
            )
        )

    write_jsonl(records_dir / "images.jsonl", images)
    write_jsonl(records_dir / "qa.jsonl", qa)

    # Six valid reasoned rows plus one malformed row; five rows are sampled proportionally (3 + 2).
    reasoning_rows = [
        _conversation(f"โจทย์เหตุผลข้อ {position}", f"คำอธิบายเหตุผลข้อ {position}")
        for position in range(6)
    ]
    reasoning_rows.append({"messages": [{"role": "user", "content": "ข้อความที่ไม่มีคำตอบ"}]})
    curated_reasoning = root / "curated_reasoning.jsonl"
    _write_conversations(curated_reasoning, reasoning_rows)

    replay_system_user = "รีเพลย์พิเศษที่มีคำสั่งเดิม"
    replay_rows = [
        {
            "messages": [
                {"role": "system", "content": "คำสั่งเดิมที่ต้องถูกแทนที่"},
                {"role": "user", "content": replay_system_user},
                {"role": "assistant", "content": "คำตอบรีเพลย์พิเศษ"},
            ]
        },
        *[
            _conversation(f"โจทย์รีเพลย์ข้อ {position}", f"คำตอบรีเพลย์ข้อ {position}")
            for position in range(3)
        ],
    ]
    curated_replay = root / "curated_replay.jsonl"
    _write_conversations(curated_replay, replay_rows)

    return Fixture(
        records_dir=records_dir,
        curated_reasoning=curated_reasoning,
        curated_replay=curated_replay,
        qa_by_id={record.qa_id: record for record in qa},
        rendered_duplicate_pair=(rendered_source.qa_id, rendered_duplicate.qa_id),
        real_duplicate_pair=(rare_rows[0].qa_id, real_duplicate.qa_id),
        replay_system_user=replay_system_user,
    )


def build(fixture: Fixture) -> CombinedSft:
    """Build the combined SFT over the fixture with the shared targets and system prompt."""
    return build_combined_sft(
        fixture.records_dir,
        fixture.curated_reasoning,
        fixture.curated_replay,
        SYSTEM_PROMPT,
        TARGETS,
    )


def image_rows(sft: Any) -> list[dict[str, Any]]:
    return [row for row in sft.rows if "qa_id" in row]


def text_rows(sft: Any) -> list[dict[str, Any]]:
    return [row for row in sft.rows if "qa_id" not in row]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def line_count(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def manifest_keys(value: Any) -> list[str]:
    """Every key in a nested JSON value, so the sealed manifest can prove it carries no timestamp."""
    if isinstance(value, dict):
        return [str(key) for key in value] + [key for item in value.values() for key in manifest_keys(item)]
    if isinstance(value, list):
        return [key for item in value for key in manifest_keys(item)]
    return []


# --- 1. Selection counts, determinism, skipped rows ------------------------------------------------


def test_selection_counts_are_exact_and_deterministic(tmp_path: Path) -> None:
    """Rendered/real/text counts are the targets, both builds are equal, and skips are counted."""
    fixture = build_fixture(tmp_path)
    first = build(fixture)
    second = build(fixture)

    assert len(first.rows) == TARGETS.rendered_rows + TARGETS.real_rows + TARGETS.text_rows == 37
    realized = first.manifest["realized"]
    assert realized["rows"] == 37
    assert realized["image_rows"] == 32
    assert realized["text_rows"] == 5
    assert realized["by_source"] == {
        "rendered": 12,
        "real": 20,
        "text_reasoning": 3,
        "text_replay": 2,
    }
    # 12 rendered rows: the 9 boolean strata plus the 3 direction/multi_hop strata (band-sorted);
    # 20 real rows: 3 boolean + 3 label + 2 ordered included, plus a 12-row direction fill.
    assert realized["by_answer_type"] == {"boolean": 12, "direction": 15, "label": 3, "ordered": 2}
    assert realized["by_band"] == {"easy": 11, "hard": 10, "medium": 11}

    skipped = first.manifest["skipped"]
    assert skipped["rendered_without_reasoning"] == 2
    # One repeated question in the rendered pool and one in the real pool are each dropped.
    assert skipped["duplicate_questions"] == 2
    assert skipped["text_rows_dropped"] == 1
    assert skipped["text_rows_beyond_target"] == 5
    assert skipped["real_include_rows_beyond_target"] == 0

    assert first.rows == second.rows
    assert first.manifest == second.manifest
    # The split filter keeps val/test rows out even though they carry reasoning traces.
    for row in image_rows(first):
        assert fixture.qa_by_id[row["qa_id"]].split == "train"


# --- 2. Answer contract and row shape --------------------------------------------------------------


def test_image_rows_render_the_expected_assistant_target(tmp_path: Path) -> None:
    """Rendered rows reason then answer; real rows answer only; every row opens with the system turn."""
    fixture = build_fixture(tmp_path)
    sft = build(fixture)
    rendered_seen = 0
    real_seen = 0
    for row in sft.rows:
        assert row["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
        if "qa_id" not in row:
            assert row["images"] == []
            continue
        assert len(row["images"]) == 1
        assert Path(row["images"][0]).is_file()
        record = fixture.qa_by_id[row["qa_id"]]
        assistant = row["messages"][-1]
        assert assistant["role"] == "assistant"
        if record.domain is Domain.RENDERED:
            rendered_seen += 1
            expected = (
                f"คำอธิบาย: {record.reasoning_th.strip()}\n\n"
                f"<answer>{record.answer_th.strip()}</answer>"
            )
        else:
            real_seen += 1
            expected = f"<answer>{record.answer_th.strip()}</answer>"
            assert "คำอธิบาย:" not in assistant["content"]
        assert assistant["content"] == expected
    assert rendered_seen == 12
    assert real_seen == 20


# --- 3. Mix validation ----------------------------------------------------------------------------


def test_duplicate_questions_keep_one_record(tmp_path: Path) -> None:
    """A repeated (image_id, question_th) keeps exactly one record and is counted."""
    fixture = build_fixture(tmp_path)
    sft = build(fixture)
    selected = {row["qa_id"] for row in image_rows(sft)}
    for original, duplicate in (fixture.rendered_duplicate_pair, fixture.real_duplicate_pair):
        assert (original in selected) != (duplicate in selected), (original, duplicate)
    assert sft.manifest["skipped"]["duplicate_questions"] == 2


def test_missing_image_file_refuses_the_build(tmp_path: Path) -> None:
    """A selected row whose image file is absent stops the build instead of exporting a dead path."""
    fixture = build_fixture(tmp_path)
    sft = build(fixture)
    victim = Path(image_rows(sft)[0]["images"][0])
    victim.unlink()
    with pytest.raises(ExportError, match="missing"):
        build(fixture)


def test_curated_leading_system_turn_is_replaced_not_duplicated(tmp_path: Path) -> None:
    """A curated row that already opens with a system turn keeps one turn, carrying the combined prompt."""
    fixture = build_fixture(tmp_path)
    sft = build(fixture)
    all_text = text_rows(sft)
    replay_rows = all_text[3:]
    assert len(replay_rows) == 2
    special = next(
        row for row in replay_rows if row["messages"][1]["content"] == fixture.replay_system_user
    )
    assert special["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": fixture.replay_system_user},
        {"role": "assistant", "content": "คำตอบรีเพลย์พิเศษ"},
    ]
    assert sum(message["role"] == "system" for message in special["messages"]) == 1
    for row in all_text:
        assert "คำสั่งเดิมที่ต้องถูกแทนที่" not in json.dumps(row, ensure_ascii=False)


def test_text_rows_keep_their_conversation_unchanged(tmp_path: Path) -> None:
    """The curated messages survive verbatim after the leading system turn is added."""
    fixture = build_fixture(tmp_path)
    sft = build(fixture)
    reasoning_rows = text_rows(sft)[:3]
    assert [row["messages"][1]["content"] for row in reasoning_rows] == [
        "โจทย์เหตุผลข้อ 0",
        "โจทย์เหตุผลข้อ 1",
        "โจทย์เหตุผลข้อ 2",
    ]
    assert all(row["messages"][2]["role"] == "assistant" for row in reasoning_rows)


# --- 4. Manifest sealing --------------------------------------------------------------------------


def test_manifest_and_output_hash_are_deterministic(tmp_path: Path) -> None:
    """Counts, input hashes and the output SHA-256 are stable across builds and match the written file."""
    fixture = build_fixture(tmp_path)
    first = build(fixture)
    second = build(fixture)
    assert first.manifest == second.manifest
    output_path = tmp_path / "sft" / "combined_train.jsonl"
    entry = write_combined_sft(output_path, first)

    assert entry["rows"] == 37 == TARGETS.rendered_rows + TARGETS.real_rows + TARGETS.text_rows
    assert entry["bytes"] == output_path.stat().st_size
    assert entry["sha256"] == sha256_file(output_path)
    assert first.manifest["output"] == {
        "rows": entry["rows"],
        "bytes": entry["bytes"],
        "sha256": entry["sha256"],
    }
    assert write_combined_sft(tmp_path / "again.jsonl", second)["sha256"] == entry["sha256"]

    manifest = first.manifest
    assert manifest["schema_version"] == SCHEMA_VERSION
    assert manifest["seed"] == TARGETS.seed
    assert manifest["targets"] == {
        "rendered_rows": 12,
        "real_rows": 20,
        "text_rows": 5,
        "seed": 7,
        "real_include_all_types": ["boolean", "label", "ordered"],
    }
    assert manifest["system_prompt"] == {
        "sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "prompt_version": DEFAULT_PROMPT_VERSION,
    }
    images_path = fixture.records_dir / "images.jsonl"
    qa_path = fixture.records_dir / "qa.jsonl"
    assert manifest["inputs"]["images"] == {
        "path": str(images_path),
        "rows": 71,
        "bytes": images_path.stat().st_size,
        "sha256": sha256_file(images_path),
    }
    assert line_count(images_path) == 71
    assert manifest["inputs"]["qa"]["rows"] == 73 == line_count(qa_path)
    assert manifest["inputs"]["curated_reasoning"]["rows"] == 7
    assert manifest["inputs"]["curated_replay"]["rows"] == 4
    for name in ("images", "qa", "curated_reasoning", "curated_replay"):
        assert manifest["inputs"][name]["sha256"] == sha256_file(Path(manifest["inputs"][name]["path"]))
    # Sealed and timestamp-free: no build-time field can make two builds differ across hosts.
    assert {"created_at", "generated_at", "timestamp", "built_at"} & set(manifest_keys(manifest)) == set()
    assert json.loads(json.dumps(manifest, ensure_ascii=False)) == manifest


# --- 5. CLI ---------------------------------------------------------------------------------------


def cli_arguments(fixture: Fixture, output: Path, manifest_out: Path) -> list[str]:
    return [
        "--records-dir",
        str(fixture.records_dir),
        "--curated-reasoning",
        str(fixture.curated_reasoning),
        "--curated-replay",
        str(fixture.curated_replay),
        "--output",
        str(output),
        "--manifest-out",
        str(manifest_out),
        "--rendered-rows",
        str(TARGETS.rendered_rows),
        "--real-rows",
        str(TARGETS.real_rows),
        "--text-rows",
        str(TARGETS.text_rows),
        "--seed",
        str(TARGETS.seed),
    ]


def test_cli_writes_the_jsonl_and_manifest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The CLI writes both artifacts, prints the summary JSON, and matches the library build."""
    fixture = build_fixture(tmp_path)
    output = tmp_path / "sft" / "combined_train.jsonl"
    manifest_out = tmp_path / "sft" / "combined_train.manifest.json"
    prompt_file = tmp_path / "system_prompt.txt"
    prompt_file.write_text(f"{SYSTEM_PROMPT}\n", encoding="utf-8")

    argv = [*cli_arguments(fixture, output, manifest_out), "--system-prompt-file", str(prompt_file)]
    assert cli_main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["rows"] == 37
    assert summary["realized"]["by_source"]["rendered"] == 12
    assert summary["system_prompt"]["sha256"] == hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()
    assert summary["output"]["path"] == str(output)

    assert len(output.read_text(encoding="utf-8").splitlines()) == 37
    manifest = json.loads(manifest_out.read_text(encoding="utf-8"))
    assert manifest["output"]["path"] == str(output)
    assert manifest["output"]["sha256"] == sha256_file(output)
    assert manifest["output"]["rows"] == 37

    # The combined-config route reads the same prompt and produces the same bytes.
    combined_config = tmp_path / "combined.yaml"
    combined_config.write_text(
        f"system_prompt: '{SYSTEM_PROMPT}'\nprompt_version: combined_system_th/2\n",
        encoding="utf-8",
    )
    second_output = tmp_path / "sft" / "from_config.jsonl"
    second_manifest = tmp_path / "sft" / "from_config.manifest.json"
    second_argv = [
        *cli_arguments(fixture, second_output, second_manifest),
        "--combined-config",
        str(combined_config),
    ]
    assert cli_main(second_argv) == 0
    capsys.readouterr()
    assert second_output.read_bytes() == output.read_bytes()
    assert json.loads(second_manifest.read_text(encoding="utf-8"))["system_prompt"] == {
        "sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "prompt_version": "combined_system_th/2",
    }


def test_cli_refuses_a_missing_prompt_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A refused input exits 2 and names the missing prompt file."""
    fixture = build_fixture(tmp_path)
    argv = [
        *cli_arguments(fixture, tmp_path / "out.jsonl", tmp_path / "out.json"),
        "--system-prompt-file",
        str(tmp_path / "absent.txt"),
    ]
    assert cli_main(argv) == 2
    assert "does not exist" in capsys.readouterr().err


def test_cli_requires_one_prompt_source(tmp_path: Path) -> None:
    """Neither prompt source is refused by the parser with the conventional exit code."""
    fixture = build_fixture(tmp_path)
    with pytest.raises(SystemExit) as excinfo:
        cli_main(cli_arguments(fixture, tmp_path / "out.jsonl", tmp_path / "out.json"))
    assert excinfo.value.code == 2


def test_targets_refuse_a_negative_count() -> None:
    """A negative target is a configuration error, not an empty selection."""
    with pytest.raises(ExportError, match="non-negative"):
        SftTargets(rendered_rows=-1)
    with pytest.raises(ExportError, match="unknown answer types"):
        SftTargets(real_include_all_types=("boolean", "colour"))
