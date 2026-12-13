"""End-to-end pipeline test across the agent-owned modules.

Synthetic scene graphs stand in for annotation output; the test then runs question
generation, verifies every record, round-trips each rendered Thai answer through the
reward normalizer (including ORDERED/SET with per-item surfaces), scores completions,
exports Halo SFT/offline-GRPO rows and a HuggingFace dataset, and finally runs the
evaluation CLI on perfect predictions. It fails if any two stages disagree about the
data contract.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image as PILImage

from scripts.evaluate import main as evaluate_main
from tests import support
from thai_spatial.config import load_config
from thai_spatial.data.export.halo_offline_grpo import build_offline_grpo_rows
from thai_spatial.data.export.halo_sft import build_sft_rows
from thai_spatial.data.export.hf_dataset import export_dataset
from thai_spatial.data.generation.generate import GenerationSettings, generate_scene
from thai_spatial.paths import CONFIG_DIR
from thai_spatial.rewards.components import RewardConfig
from thai_spatial.rewards.composite import score_completion
from thai_spatial.rewards.extraction import ExtractionConfig, extract_final_answer
from thai_spatial.rewards.normalization import answers_equal, parse_answer
from thai_spatial.schemas import (
    AnswerType,
    ContentInfo,
    DifficultyBand,
    Domain,
    ImageRecord,
    ImageSource,
    LicenseDecision,
    LicenseInfo,
    Provenance,
    QARecord,
    VerificationStatus,
    write_jsonl,
)
from thai_spatial.synthetic import build_scene
from thai_spatial.thai_lexicon import DIRECTION_CANONICAL_TH, render_count_th

TIMESTAMP = "2026-12-09T00:00:00Z"


def _image_record(scene, data_root: Path) -> ImageRecord:
    target = data_root / "images" / f"{scene.image_id}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    image = PILImage.new("RGB", (scene.image_size[0], scene.image_size[1]))
    pixels = image.load()
    for x in range(0, scene.image_size[0], 8):
        for y in range(0, scene.image_size[1], 8):
            pixels[x, y] = (x % 256, y % 256, (x + y) % 256)
    image.save(target, format="PNG")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    return ImageRecord(
        image_id=scene.image_id,
        domain=Domain.RENDERED,
        source=ImageSource.RENDERED,
        source_key=scene.image_id,
        source_url="https://example.org/rendered",
        file_url="https://example.org/rendered",
        license=LicenseInfo(
            id="cc0-1.0",
            name="CC0",
            decision=LicenseDecision.ALLOW,
            decision_reason="synthetic render owned by the project",
            verified=True,
            verification_method="manual",
            verified_at=TIMESTAMP,
        ),
        attribution=support.make_attribution(source_url="https://example.org/rendered"),
        content=ContentInfo(
            sha256=digest,
            width=scene.image_size[0],
            height=scene.image_size[1],
            format="PNG",
            bytes=target.stat().st_size,
            storage_path=f"images/{target.name}",
            dhash="0123456789abcdef",
        ),
        provenance=Provenance(
            retrieved_at=TIMESTAMP,
            pipeline_version="0.1.0",
            config_hash="endtoend",
        ),
    )


def _wrong_answer(record: QARecord) -> str:
    """A parseable wrong answer of the same answer type where possible."""
    answer = record.answer_symbolic
    if answer.type is AnswerType.BOOLEAN:
        return "ไม่ใช่" if answer.value is True else "ใช่"
    if answer.type is AnswerType.COUNT:
        return render_count_th(int(answer.value) + 1)
    if answer.type is AnswerType.DIRECTION:
        other = next(direction for direction in DIRECTION_CANONICAL_TH if direction.value != answer.value)
        return DIRECTION_CANONICAL_TH[other]
    if answer.type is AnswerType.LABEL:
        return "ไม่ใช่คำตอบนี้"
    if isinstance(answer.value, list) and len(answer.value) > 1:
        return ", ".join(reversed(answer.value))
    return "ไม่ทราบ"


def _completion(record: QARecord, answer_text: str, *, delimited: bool = True) -> str:
    reasoning = record.reasoning_th or "พิจารณาตำแหน่งของวัตถุในภาพ"
    if delimited:
        return f"{reasoning} <answer>{answer_text}</answer>"
    return f"{reasoning}\nคำตอบ: {answer_text}"


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory) -> dict:
    tmp_path = tmp_path_factory.mktemp("endtoend")
    data_root = tmp_path / "data"
    scenes = [build_scene(seed) for seed in range(1, 9)]
    images = [_image_record(scene, data_root) for scene in scenes]
    settings = GenerationSettings.from_resolved(
        load_config(CONFIG_DIR / "data" / "generation.yaml", ["generator.per_scene_max_questions=6"])
    )
    records: list[QARecord] = []
    for scene in scenes:
        generation = generate_scene(scene, settings=settings, created_at=TIMESTAMP, split="test")
        records.extend(generation.records)
    return {
        "tmp_path": tmp_path,
        "data_root": data_root,
        "scenes": scenes,
        "images": images,
        "records": records,
    }


def test_generation_produces_verified_records_covering_several_tasks(pipeline) -> None:
    records = pipeline["records"]
    scene_ids = {scene.image_id for scene in pipeline["scenes"]}
    assert len(records) >= 6
    assert {record.image_id for record in records} <= scene_ids
    assert len({record.task_type for record in records}) >= 3
    assert all(record.verification.status is VerificationStatus.VERIFIED for record in records)
    assert {record.difficulty.band for record in records} <= set(DifficultyBand)
    assert all(record.reasoning_th for record in records)


def test_every_rendered_answer_round_trips_through_the_reward_normalizer(pipeline) -> None:
    extraction = ExtractionConfig()
    for record in pipeline["records"]:
        result = extract_final_answer(_completion(record, record.answer_th), extraction)
        assert result.compliant and result.text == record.answer_th, record.qa_id
        predicted = parse_answer(
            result.text or "",
            record.answer_symbolic.type,
            symbolic_surfaces=record.symbolic_surfaces,
        )
        assert answers_equal(predicted, record.answer_symbolic, symbolic_surfaces=record.symbolic_surfaces), (
            record.qa_id,
            record.answer_symbolic.to_dict(),
            record.answer_th,
            record.symbolic_surfaces,
        )


def test_list_answers_keep_language_independent_ids_and_thai_surfaces(pipeline) -> None:
    list_records = [
        record for record in pipeline["records"] if record.answer_symbolic.type in (AnswerType.SET, AnswerType.ORDERED)
    ]
    assert list_records, "generation must exercise at least one ordered or set answer"
    for record in list_records:
        items = list(record.answer_symbolic.value)
        assert all(item.startswith("o") for item in items)
        assert set(record.symbolic_surfaces) == set(items)
        assert record.answer_th


def test_reward_prefers_correct_delimited_answers_and_punishes_wrong_ones(pipeline) -> None:
    reward_config = RewardConfig.from_mapping(load_config(CONFIG_DIR / "rl" / "rewards.yaml").data)
    correct_scores: list[float] = []
    wrong_scores: list[float] = []
    for record in pipeline["records"]:
        correct = score_completion(_completion(record, record.answer_th), record, reward_config)
        wrong = score_completion(_completion(record, _wrong_answer(record)), record, reward_config)
        assert correct.correct and correct.compliant
        assert not wrong.correct
        assert correct.total > wrong.total
        correct_scores.append(correct.total)
        wrong_scores.append(wrong.total)
    assert min(correct_scores) > 0.7
    assert max(wrong_scores) < 0.3


def test_natural_answer_scores_under_lenient_extraction_but_not_strict(pipeline) -> None:
    reward_config = RewardConfig.from_mapping(load_config(CONFIG_DIR / "rl" / "rewards.yaml").data)
    lenient = ExtractionConfig(require_single=False, allow_fallbacks=True, fallbacks_compliant=True)
    for record in pipeline["records"][:6]:
        completion = _completion(record, record.answer_th, delimited=False)
        strict = score_completion(completion, record, reward_config)
        assert not strict.correct, "training reward must require the delimited final answer"
        assert not strict.compliant
        extracted = extract_final_answer(completion, lenient)
        assert extracted.compliant and extracted.text
        predicted = parse_answer(
            extracted.text or "",
            record.answer_symbolic.type,
            symbolic_surfaces=record.symbolic_surfaces,
        )
        assert answers_equal(predicted, record.answer_symbolic, symbolic_surfaces=record.symbolic_surfaces)


def test_export_sft_rows_match_halo_conversation_contract(pipeline) -> None:
    rows = build_sft_rows(pipeline["images"], pipeline["records"], data_root=pipeline["data_root"])
    assert len(rows) == len(pipeline["records"])
    for row in rows:
        messages = row["messages"]
        assert [message["role"] for message in messages] == ["user", "assistant"]
        parts = messages[0]["content"]
        assert parts[0] == {"type": "image"}
        assert parts[1]["type"] == "text" and parts[1]["text"]
        assert isinstance(messages[1]["content"], str)
        assert "<answer>" in messages[1]["content"]
        image_path = Path(row["images"][0])
        assert image_path.is_absolute() and image_path.is_file()


def test_export_offline_grpo_rows_are_valid_and_grouped(pipeline) -> None:
    records: list[QARecord] = pipeline["records"]
    completions: list[dict] = []
    rewards: list[dict] = []
    for record in records:
        for sample_index in range(4):
            answer = record.answer_th if sample_index == 0 else _wrong_answer(record)
            completions.append(
                {
                    "qa_id": record.qa_id,
                    "sample_index": sample_index,
                    "completion": _completion(record, answer),
                }
            )
            rewards.append(
                {
                    "qa_id": record.qa_id,
                    "sample_index": sample_index,
                    "reward": 1.0 if sample_index == 0 else 0.0,
                }
            )
    export = build_offline_grpo_rows(
        pipeline["images"],
        records,
        completions,
        rewards,
        data_root=pipeline["data_root"],
        seed=0,
        val_ratio=0.0,
        test_ratio=0.0,
    )
    assert export.total_rows == len(records)
    for row in export.rows_by_split["train"]:
        assert set(row) >= {"prompt", "completions", "rewards", "images"}
        assert row["images"] and Path(row["images"][0]).is_file()
        assert len(row["completions"]) == len(row["rewards"]) == 4
        assert row["rewards"][0] == pytest.approx(1.0)


def test_hf_export_writes_dataset_with_attribution(pipeline) -> None:
    out_dir = pipeline["tmp_path"] / "hf"
    manifest = export_dataset(
        pipeline["images"],
        pipeline["records"],
        out_dir,
        "thai_spatial-test-v0",
        seed=0,
        config_hashes={"generation": "abc123"},
        data_root=pipeline["data_root"],
    )
    assert manifest.total_qa == len(pipeline["records"])
    assert manifest.total_images == len(pipeline["images"])
    assert sum(manifest.qa_by_split.values()) == manifest.total_qa
    assert (out_dir / "README.md").is_file()
    card = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "White Circle Halo Competition" in card
    assert "cc0-1.0" in card
    assert list((out_dir / "data").glob("*.parquet"))
    assert (out_dir / "dataset_manifest.json").is_file()


def test_evaluation_cli_scores_perfect_predictions(pipeline) -> None:
    tmp_path: Path = pipeline["tmp_path"]
    qa_path = tmp_path / "qa.jsonl"
    images_path = tmp_path / "images.jsonl"
    predictions_path = tmp_path / "predictions.jsonl"
    write_jsonl(qa_path, pipeline["records"])
    write_jsonl(images_path, pipeline["images"])
    predictions_path.write_text(
        "".join(
            json.dumps(
                {"qa_id": record.qa_id, "sample_index": 0, "completion": _completion(record, record.answer_th)},
                ensure_ascii=False,
            )
            + "\n"
            for record in pipeline["records"]
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "eval"
    exit_code = evaluate_main(
        [
            "--model",
            "demo-model",
            "--qa",
            str(qa_path),
            "--images",
            str(images_path),
            "--split",
            "test",
            "--seed",
            "0",
            "--predictions",
            str(predictions_path),
            "--output-dir",
            str(output_dir),
        ]
    )
    assert exit_code == 0
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["overall"]["accuracy"] == pytest.approx(1.0)
    assert metrics["overall"]["compliance_rate"] == pytest.approx(1.0)
    assert (output_dir / "per_row.jsonl").is_file()
    assert (output_dir / "run_record.json").is_file()
