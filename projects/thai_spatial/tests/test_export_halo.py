"""Export and rollout tests: Halo SFT-VLM rows, offline-GRPO groups, split invariants and the mock server.

The fixtures are local (the package's ``tests/support.py`` builders are frozen and shared with other
agents) and write real image files under a temporary data root, so the exporters prove the path
resolution and existence checks rather than only the row dictionaries.
"""

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from scripts import generate_rollouts as rollouts_module
from scripts.export_halo import main as export_halo_main
from scripts.generate_rollouts import (
    DEFAULT_PROMPT_VERSION,
    RolloutError,
    SamplingConfig,
    build_chat_request,
    generate_rollouts,
    image_data_uri,
    policy_stamp,
    request_completion,
)
from scripts.generate_rollouts import (
    main as rollouts_main,
)
from thai_spatial.config import content_hash
from thai_spatial.data.export.halo_offline_grpo import (
    OFFLINE_GRPO_ROW_KEYS,
    build_offline_grpo_rows,
    split_for_group,
    validate_offline_grpo_row,
    write_halo_offline_grpo_jsonl,
)
from thai_spatial.data.export.halo_rows import AnswerFormat, ExportError
from thai_spatial.data.export.halo_sft import (
    SFT_ROW_KEYS,
    build_sft_rows,
    validate_halo_sft_row,
    write_halo_sft_jsonl,
)
from thai_spatial.schemas import (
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
    VerificationMethod,
    VerificationStatus,
    VerifierKind,
    read_jsonl,
    write_jsonl,
)

TIMESTAMP = "2026-12-09T00:00:00Z"


def make_license() -> LicenseInfo:
    return LicenseInfo(
        id="cc-by-4.0",
        name="Creative Commons Attribution 4.0",
        decision=LicenseDecision.ALLOW,
        decision_reason="cc-by-4.0 is on the allowlist",
        verified=True,
        verification_method=VerificationMethod.SOURCE_API,
        verified_at=TIMESTAMP,
        url="https://creativecommons.org/licenses/by/4.0/",
        raw="CC BY 4.0",
    )


def make_image(
    index: int = 0,
    *,
    near_duplicate_group: str | None = None,
    domain: Domain = Domain.THAI_REAL,
    source: ImageSource = ImageSource.WIKIMEDIA_COMMONS,
) -> ImageRecord:
    """A valid image record whose storage path is ``images/img_<index>.jpg`` under the data root."""
    image_id = f"img_{index:016x}"
    return ImageRecord(
        image_id=image_id,
        domain=domain,
        source=source,
        source_key=f"commons:File:Example{index}.jpg",
        source_url=f"https://commons.wikimedia.org/wiki/File:Example{index}.jpg",
        file_url=f"https://upload.wikimedia.org/example{index}.jpg",
        license=make_license(),
        attribution=Attribution(
            attribution_text=f"Example Author {index}, CC BY 4.0, via Wikimedia Commons",
            source_page_url=f"https://commons.wikimedia.org/wiki/File:Example{index}.jpg",
            author=f"Example Author {index}",
            license_url="https://creativecommons.org/licenses/by/4.0/",
        ),
        content=ContentInfo(
            sha256=f"{index:064x}",
            width=1024,
            height=768,
            format="JPEG",
            bytes=1234,
            storage_path=f"images/{image_id}.jpg",
            dhash=f"{index:016x}",
        ),
        provenance=Provenance(retrieved_at=TIMESTAMP, pipeline_version="0.1.0", config_hash=f"{index:016x}"),
        near_duplicate_group=near_duplicate_group,
    )


def make_qa(
    index: int,
    image: ImageRecord,
    *,
    qa_id: str | None = None,
    split: str = "train",
    task_type: TaskType = TaskType.RELATIVE_POSITION,
    band: DifficultyBand = DifficultyBand.EASY,
    reasoning_th: str | None = None,
    answer_th: str = "ใช่",
) -> QARecord:
    """A valid QA record for ``image``; val/test records carry a reasoning trace as the schema requires."""
    if reasoning_th is None and split in ("val", "test"):
        reasoning_th = "ถ้วยอยู่ทางซ้ายของจานในภาพ"
    return QARecord(
        qa_id=qa_id or f"qa_{index:016x}",
        image_id=image.image_id,
        domain=image.domain,
        split=split,
        question_th=f"ถ้วยอยู่ทางซ้ายของจานหรือไม่ ข้อ {index}",
        answer_th=answer_th,
        answer_symbolic=SymbolicAnswer(type="boolean", value=True),
        program="(relation left_of (ref o1) (ref o2))",
        task_type=task_type,
        difficulty=Difficulty(
            band=band,
            overall=0.3,
            compositional=0.2,
            perceptual=0.2,
            linguistic=0.5,
            features={"hops": 1.0},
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
            generator_version="0.1.0",
            created_at=TIMESTAMP,
            config_hash="deadbeefdeadbeef",
        ),
        reasoning_th=reasoning_th,
    )


def make_data_root(root: Path, images: list[ImageRecord]) -> Path:
    """Create the data root and a small file at every record's storage path."""
    (root / "images").mkdir(parents=True, exist_ok=True)
    for image in images:
        target = root / image.content.storage_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"\xff\xd8\xff\xe0 not-really-a-jpeg but a stored file")
    return root


def make_group_rows(records: list[QARecord], samples: int) -> tuple[list[dict], list[dict]]:
    """Completions and rewards for every QA record, with a distinct reward per sample index."""
    completions: list[dict] = []
    rewards: list[dict] = []
    for record in records:
        for sample_index in range(samples):
            completions.append(
                {
                    "qa_id": record.qa_id,
                    "sample_index": sample_index,
                    "completion": f"คำอธิบาย: ตรวจภาพ\n\n<answer>{record.answer_th}</answer>",
                }
            )
            rewards.append({"qa_id": record.qa_id, "sample_index": sample_index, "reward": float(sample_index)})
    return completions, rewards


def one_sft_row(tmp_path: Path) -> dict:
    image = make_image()
    root = make_data_root(tmp_path / "root", [image])
    rows = build_sft_rows([image], [make_qa(1, image, reasoning_th="ถ้วยอยู่ทางซ้ายของจานในภาพ")], data_root=root)
    return rows[0]


# --- Halo SFT-VLM rows -----------------------------------------------------------------------------------


def test_sft_row_has_the_halo_contract_shape(tmp_path: Path) -> None:
    """Messages + images columns, one bare placeholder, reasoning and a delimited answer block."""
    row = one_sft_row(tmp_path)
    assert set(row) == SFT_ROW_KEYS
    assert row["qa_id"] == "qa_" + f"{1:016x}"
    assert row["image_id"] == "img_" + f"{0:016x}"
    assert row["task_type"] == "relative_position"
    assert row["difficulty"] == "easy"
    assert row["domain"] == "thai_real"
    images = row["images"]
    assert len(images) == 1 and Path(images[0]).is_absolute() and Path(images[0]).is_file()
    user, assistant = row["messages"]
    assert user["role"] == "user" and assistant["role"] == "assistant"
    assert user["content"][0] == {"type": "image"}, "the placeholder must be bare so the images column fills it"
    assert user["content"][1]["type"] == "text" and "ถ้วย" in user["content"][1]["text"]
    content = assistant["content"]
    assert content.startswith("คำอธิบาย: ") and content.endswith("<answer>ใช่</answer>")
    assert "\n\n<answer>" in content


def test_sft_rows_are_deterministic_and_unique(tmp_path: Path) -> None:
    """Rows sort by qa_id and a shuffled input builds the same rows."""
    images = [make_image(index) for index in range(3)]
    root = make_data_root(tmp_path / "root", images)
    records = [make_qa(10 + index, image) for index, image in enumerate(images)]
    first = build_sft_rows(images, records, data_root=root)
    second = build_sft_rows(list(reversed(images)), list(reversed(records)), data_root=root)
    assert [row["qa_id"] for row in first] == sorted(record.qa_id for record in records)
    assert first == second


def test_sft_split_filter_and_missing_image(tmp_path: Path) -> None:
    """The split filter selects QA records; a missing image file fails with the qa id named."""
    image = make_image()
    root = make_data_root(tmp_path / "root", [image])
    records = [make_qa(1, image), make_qa(2, image, split="val"), make_qa(3, image, split="test")]
    assert [row["qa_id"] for row in build_sft_rows([image], records, data_root=root, splits=frozenset({"val"}))] == [
        records[1].qa_id
    ]
    missing = make_image(9)
    with pytest.raises(ExportError, match="missing"):
        build_sft_rows([image, missing], [make_qa(4, missing)], data_root=root)
    row = build_sft_rows([image, missing], [make_qa(4, missing)], data_root=root, check_image_paths=False)[0]
    assert validate_halo_sft_row(row, check_image_paths=False) is None


def test_sft_rejected_and_duplicate_qa_are_refused(tmp_path: Path) -> None:
    """A verifier-rejected answer and a repeated qa id never reach the export."""
    image = make_image()
    root = make_data_root(tmp_path / "root", [image])
    record = make_qa(1, image)
    rejected = QARecord(
        **{
            **record.__dict__,
            "verification": VerificationInfo(
                status=VerificationStatus.REJECTED,
                verifier=VerifierKind.DETERMINISTIC,
                checks=[VerificationCheck(name="program_executes", passed=False)],
                verified_at=TIMESTAMP,
            ),
        }
    )
    with pytest.raises(ExportError, match="rejected"):
        build_sft_rows([image], [rejected], data_root=root)
    with pytest.raises(ExportError, match="more than once"):
        build_sft_rows([image], [record, record], data_root=root)


def test_sft_answer_format_is_configurable_and_recorded() -> None:
    """A custom delimited answer format renders, validates and serialises into the manifest."""
    image = make_image()
    records = [make_qa(1, image, reasoning_th="ถ้วยอยู่ทางซ้ายของจานในภาพ")]
    root = Path("/tmp")  # only needs to exist: the image path check is off
    answer_format = AnswerFormat(reasoning_prefix="เหตุผล:", answer_open="[[ตอบ]]", answer_close="[[/ตอบ]]")
    row = build_sft_rows([image], records, data_root=root, answer_format=answer_format, check_image_paths=False)[0]
    content = row["messages"][1]["content"]
    assert content.startswith("เหตุผล: ") and content.endswith("[[ตอบ]]ใช่[[/ตอบ]]")
    assert answer_format.to_dict() == {
        "reasoning_prefix": "เหตุผล:",
        "answer_open": "[[ตอบ]]",
        "answer_close": "[[/ตอบ]]",
    }
    with pytest.raises(ExportError, match="delimited answer block"):
        validate_halo_sft_row(row, check_image_paths=False)  # default format does not match
    validate_halo_sft_row(row, answer_format=answer_format, check_image_paths=False)


def test_sft_without_reasoning_renders_the_answer_alone(tmp_path: Path) -> None:
    """A train record without a reasoning trace ends in just the answer block."""
    image = make_image()
    root = make_data_root(tmp_path / "root", [image])
    row = build_sft_rows([image], [make_qa(1, image)], data_root=root)[0]
    assert row["messages"][1]["content"] == "<answer>ใช่</answer>"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda row: row["messages"][0]["content"][0].update({"image": "/abs/file.jpg"}),
        lambda row: row["messages"][0]["content"].append({"type": "image"}),
        lambda row: row["messages"][1].update({"content": [{"type": "image"}]}),
        lambda row: row["messages"].reverse(),
        lambda row: row["messages"][0]["content"][1].update({"text": "  "}),
        lambda row: row["messages"][1].update({"content": "no answer block here"}),
        lambda row: row.update({"images": ["relative/path.jpg"]}),
        lambda row: row.update({"images": []}),
        lambda row: row.update({"difficulty": "impossible"}),
        lambda row: row.update({"unexpected": True}),
        lambda row: row.pop("qa_id"),
    ],
)
def test_validate_halo_sft_row_rejects_broken_rows(tmp_path: Path, mutate) -> None:
    """Each broken row shape fails with `ExportError` before a GPU run sees it."""
    row = one_sft_row(tmp_path)
    mutate(row)
    with pytest.raises(ExportError):
        validate_halo_sft_row(row)


def test_write_sft_jsonl_round_trips(tmp_path: Path) -> None:
    """Written rows are UTF-8 JSONL that read back verbatim, and each line is validated first."""
    row = one_sft_row(tmp_path)
    path = tmp_path / "sft" / "train.jsonl"
    assert write_halo_sft_jsonl(path, [row]) == 1
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0]) == row

    broken = json.loads(lines[0])
    broken["messages"][1]["content"] = "missing answer tags"
    with pytest.raises(ExportError):
        write_halo_sft_jsonl(path, [broken])


# --- Halo offline-GRPO rows ------------------------------------------------------------------------------


def test_offline_grpo_row_shape(tmp_path: Path) -> None:
    """One group row: prompt with the image, paired completions/rewards, answer provenance."""
    images = [make_image(index) for index in range(3)]
    root = make_data_root(tmp_path / "root", images)
    records = [make_qa(10 + index, image) for index, image in enumerate(images)]
    completions, rewards = make_group_rows(records, 4)
    export = build_offline_grpo_rows(
        images, records, completions, rewards, data_root=root, seed=7, val_ratio=0.0, test_ratio=0.0
    )
    total = export.total_rows
    assert total == 3 and export.group_size == 4 and export.dropped_degenerate == 0
    rows = export.rows_by_split["train"]
    assert len(rows) == 3
    for row in rows:
        assert set(row) == OFFLINE_GRPO_ROW_KEYS
        assert row["prompt"][0]["role"] == "user"
        assert [part["type"] for part in row["prompt"][0]["content"]] == ["image", "text"]
        assert len(row["completions"]) == len(row["rewards"]) == 4
        assert row["rewards"] == [0.0, 1.0, 2.0, 3.0]
        assert all(completion[0]["role"] == "assistant" for completion in row["completions"])
        for completion in row["completions"]:
            content = completion[0]["content"]
            assert isinstance(content, list) and len(content) == 1
            assert content[0]["type"] == "text" and content[0]["text"].strip()
        assert isinstance(row["answer_symbolic"], dict) and row["answer_symbolic"]["type"] == "boolean"
        assert row["answer"] == "ใช่"
        assert Path(row["images"][0]).is_file()


def test_offline_grpo_missing_and_non_finite_rewards_raise(tmp_path: Path) -> None:
    """A completion without a reward, a NaN reward and a stray reward all fail loudly."""
    image = make_image()
    root = make_data_root(tmp_path / "root", [image])
    record = make_qa(1, image)
    completions, rewards = make_group_rows([record], 3)
    with pytest.raises(ExportError, match="no reward"):
        build_offline_grpo_rows([image], [record], completions, rewards[:-1], data_root=root)
    nan = [dict(row) for row in rewards]
    nan[1]["reward"] = float("nan")
    with pytest.raises(ExportError, match="not finite"):
        build_offline_grpo_rows([image], [record], completions, nan, data_root=root)
    stray = [*rewards, {"qa_id": record.qa_id, "sample_index": 9, "reward": 0.0}]
    with pytest.raises(ExportError, match="absent completion"):
        build_offline_grpo_rows([image], [record], completions, stray, data_root=root)


def test_offline_grpo_group_sizes_must_match_and_fit_the_bounds(tmp_path: Path) -> None:
    """An uneven group, an explicit wrong size and an out-of-bounds size all raise."""
    images = [make_image(index) for index in range(2)]
    root = make_data_root(tmp_path / "root", images)
    records = [make_qa(10 + index, image) for index, image in enumerate(images)]
    completions, rewards = make_group_rows(records, 3)
    uneven = [*completions, {"qa_id": records[0].qa_id, "sample_index": 3, "completion": "x"}]
    uneven_rewards = [*rewards, {"qa_id": records[0].qa_id, "sample_index": 3, "reward": 1.0}]
    with pytest.raises(ExportError, match="differ in size"):
        build_offline_grpo_rows(images, records, uneven, uneven_rewards, data_root=root)
    with pytest.raises(ExportError, match="while the rest hold"):
        build_offline_grpo_rows(images, records, completions, rewards, data_root=root, group_size=2)
    with pytest.raises(ExportError, match="outside the configured"):
        build_offline_grpo_rows(images, records, completions, rewards, data_root=root, min_group_size=4)
    with pytest.raises(ExportError, match="while the rest hold"):
        build_offline_grpo_rows(images, records, completions, rewards, data_root=root, group_size=5)


def test_offline_grpo_refuses_unknown_and_duplicate_samples(tmp_path: Path) -> None:
    """Completions for an unknown QA id, or a repeated sample index, never become groups."""
    image = make_image()
    root = make_data_root(tmp_path / "root", [image])
    record = make_qa(1, image)
    completions, rewards = make_group_rows([record], 2)
    unknown = [*completions, {"qa_id": "qa_" + "f" * 16, "sample_index": 0, "completion": "x"}]
    with pytest.raises(ExportError, match="absent from the QA input"):
        build_offline_grpo_rows([image], [record], unknown, rewards, data_root=root)
    with pytest.raises(ExportError, match="repeats"):
        build_offline_grpo_rows([image], [record], [*completions, completions[0]], rewards, data_root=root)


def test_offline_grpo_split_never_straddles_a_near_duplicate_group(tmp_path: Path) -> None:
    """Every QA record of one near-duplicate group lands in one split, whatever the seed."""
    images = [make_image(index, near_duplicate_group=f"scene-{index // 3}") for index in range(12)]
    root = make_data_root(tmp_path / "root", images)
    records = [
        make_qa(
            image_index * 2 + repeat,
            image,
            qa_id=f"qa_{(image_index * 2 + repeat):016x}",
            split="train",
        )
        for image_index, image in enumerate(images)
        for repeat in range(2)
    ]
    completions, rewards = make_group_rows(records, 2)
    for seed in range(8):
        export = build_offline_grpo_rows(
            images, records, completions, rewards, data_root=root, seed=seed, val_ratio=0.2, test_ratio=0.2
        )
        split_by_qa: dict[str, str] = {}
        for split, rows in export.rows_by_split.items():
            for row in rows:
                assert row["qa_id"] not in split_by_qa, "a QA record may not appear in two splits"
                split_by_qa[row["qa_id"]] = split
        assert len(split_by_qa) == len(records)
        group_splits: dict[str, set[str]] = {}
        for record in records:
            image_index = records.index(record) // 2
            group_splits.setdefault(images[image_index].near_duplicate_group or "", set()).add(
                split_by_qa[record.qa_id]
            )
        assert all(len(splits) == 1 for splits in group_splits.values()), group_splits
        assert export.rows_by_split["train"], "a 60% train fraction must keep train rows at this size"
    assert len({split_for_group("scene-0", seed=seed, val_ratio=0.2, test_ratio=0.2) for seed in range(8)}) > 1


def test_offline_grpo_split_is_order_independent(tmp_path: Path) -> None:
    """The same seed assigns the same split to a group however the inputs are ordered."""
    images = [make_image(index, near_duplicate_group=f"scene-{index}") for index in range(6)]
    root = make_data_root(tmp_path / "root", images)
    records = [make_qa(10 + index, image) for index, image in enumerate(images)]
    completions, rewards = make_group_rows(records, 2)

    def assignments(images_in, records_in, completions_in, rewards_in):
        export = build_offline_grpo_rows(
            images_in, records_in, completions_in, rewards_in, data_root=root, seed=3, val_ratio=0.2, test_ratio=0.2
        )
        return {row["qa_id"]: split for split, rows in export.rows_by_split.items() for row in rows}

    forward = assignments(images, records, completions, rewards)
    backward = assignments(
        list(reversed(images)), list(reversed(records)), list(reversed(completions)), list(reversed(rewards))
    )
    assert forward == backward
    assert all(split_for_group(f"scene-{index}", seed=3, val_ratio=0.2, test_ratio=0.2) for index in range(6))


def test_offline_grpo_drop_degenerate(tmp_path: Path) -> None:
    """An all-equal reward group is dropped and counted only when asked; the other group stays."""
    images = [make_image(index) for index in range(2)]
    root = make_data_root(tmp_path / "root", images)
    records = [make_qa(10 + index, image) for index, image in enumerate(images)]
    completions: list[dict] = []
    rewards: list[dict] = []
    for index, record in enumerate(records):
        for sample_index in range(3):
            completions.append({"qa_id": record.qa_id, "sample_index": sample_index, "completion": "x"})
            rewards.append(
                {"qa_id": record.qa_id, "sample_index": sample_index, "reward": float(sample_index if index else 0)}
            )
    kept = build_offline_grpo_rows(
        images, records, completions, rewards, data_root=root, seed=0, val_ratio=0.0, test_ratio=0.0
    )
    assert kept.total_rows == 2 and kept.dropped_degenerate == 0
    dropped = build_offline_grpo_rows(
        images,
        records,
        completions,
        rewards,
        data_root=root,
        seed=0,
        val_ratio=0.0,
        test_ratio=0.0,
        drop_degenerate=True,
    )
    assert dropped.total_rows == 1 and dropped.dropped_degenerate == 1


def test_offline_grpo_ratios_and_empty_train_are_refused(tmp_path: Path) -> None:
    """Bad ratios and an assignment that leaves no train group raise instead of writing an untrainable split."""
    image = make_image()
    root = make_data_root(tmp_path / "root", [image])
    record = make_qa(1, image)
    completions, rewards = make_group_rows([record], 2)
    with pytest.raises(ExportError, match="leaves no train fraction"):
        build_offline_grpo_rows([image], [record], completions, rewards, data_root=root, val_ratio=0.6, test_ratio=0.6)
    with pytest.raises(ExportError, match="train split empty"):
        build_offline_grpo_rows(
            [image], [record], completions, rewards, data_root=root, val_ratio=0.0, test_ratio=0.99
        )


def test_offline_grpo_row_carries_the_system_prompt_before_the_user_turn(tmp_path: Path) -> None:
    """An offline-GRPO group can train under the same instruction its evaluation and rollouts used."""
    image = make_image()
    root = make_data_root(tmp_path / "root", [image])
    record = make_qa(1, image)
    completions, rewards = make_group_rows([record], 2)
    prompt = "คุณเป็นผู้ช่วยตอบคำถามเชิงพื้นที่ ตอบด้วยคำบอกทิศทางใน <answer>"
    export = build_offline_grpo_rows(
        [image], [record], completions, rewards, data_root=root, seed=0, val_ratio=0.0, test_ratio=0.0,
        system_prompt=prompt,
    )
    row = export.rows_by_split["train"][0]
    assert [message["role"] for message in row["prompt"]] == ["system", "user"]
    assert row["prompt"][0]["content"] == prompt
    assert row["prompt"][1]["content"][0]["type"] == "image"
    assert row["prompt"][1]["content"][1]["type"] == "text"
    validate_offline_grpo_row(row)
    plain = build_offline_grpo_rows(
        [image], [record], completions, rewards, data_root=root, seed=0, val_ratio=0.0, test_ratio=0.0
    )
    assert [message["role"] for message in plain.rows_by_split["train"][0]["prompt"]] == ["user"]
    with pytest.raises(ExportError, match="system_prompt"):
        build_offline_grpo_rows(
            [image], [record], completions, rewards, data_root=root, seed=0, val_ratio=0.0, test_ratio=0.0,
            system_prompt="   ",
        )


def test_offline_grpo_row_rejects_extra_prompt_turns(tmp_path: Path) -> None:
    """A group keeps exactly one user turn (one optional system turn), so extra turns are refused."""
    image = make_image()
    root = make_data_root(tmp_path / "root", [image])
    record = make_qa(1, image)
    completions, rewards = make_group_rows([record], 2)
    export = build_offline_grpo_rows(
        [image], [record], completions, rewards, data_root=root, seed=0, val_ratio=0.0, test_ratio=0.0,
        system_prompt="ระบบ",
    )
    row = export.rows_by_split["train"][0]
    row["prompt"].append({"role": "user", "content": [{"type": "text", "text": "เพิ่ม"}]})
    with pytest.raises(ExportError):
        validate_offline_grpo_row(row)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda row: row["completions"][0].__setitem__(0, {"role": "assistant", "content": [{"type": "image"}]}),
        lambda row: row["completions"][0][0].__setitem__("content", "plain-string-completion"),
        lambda row: row["rewards"].pop(),
        lambda row: row["rewards"].__setitem__(0, float("inf")),
        lambda row: row.update({"prompt": [{"role": "user", "content": ["not a part"]}]}),
        lambda row: row.update({"images": ["relative/path.jpg"]}),
        lambda row: row.update({"answer": "  "}),
        lambda row: row.update({"answer_symbolic": "not-a-mapping"}),
        lambda row: row.update({"unexpected": 1}),
    ],
)
def test_validate_offline_grpo_row_rejects_broken_rows(tmp_path: Path, mutate) -> None:
    """Each broken group row fails before Halo's tokenizer would raise on it."""
    image = make_image()
    root = make_data_root(tmp_path / "root", [image])
    record = make_qa(1, image)
    completions, rewards = make_group_rows([record], 2)
    export = build_offline_grpo_rows(
        [image], [record], completions, rewards, data_root=root, seed=0, val_ratio=0.0, test_ratio=0.0
    )
    row = export.rows_by_split["train"][0]
    mutate(row)
    with pytest.raises(ExportError):
        validate_offline_grpo_row(row)


def test_write_offline_grpo_jsonl_round_trips(tmp_path: Path) -> None:
    """Written groups are UTF-8 JSONL and read back through the Halo schema helpers."""
    image = make_image()
    root = make_data_root(tmp_path / "root", [image])
    record = make_qa(1, image)
    completions, rewards = make_group_rows([record], 2)
    export = build_offline_grpo_rows(
        [image], [record], completions, rewards, data_root=root, seed=0, val_ratio=0.0, test_ratio=0.0
    )
    path = tmp_path / "grpo" / "train.jsonl"
    assert write_halo_offline_grpo_jsonl(path, export.rows_by_split["train"]) == 1
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows == export.rows_by_split["train"]


# --- Rollout generator (no network: a local mock HTTP server) -------------------------------------------


class MockVisionServer:
    """A local OpenAI-compatible server that records each request body and can fail the first ones."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.fail_first = 0
        self.fail_status = 500
        state = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                state.requests.append(body)
                if state.fail_first > 0:
                    state.fail_first -= 1
                    self.send_error(state.fail_status, "transient")
                    return
                payload = {
                    "choices": [{"message": {"content": "คำอธิบาย: ตรวจภาพ\n\n<answer>ใช่</answer>"}}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7},
                }
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args: object) -> None:
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> MockVisionServer:
        self.thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def vision_server():
    with MockVisionServer() as server:
        yield server


def rollout_inputs(tmp_path: Path, *, records: int = 2) -> tuple[Path, list[ImageRecord], list[QARecord]]:
    images = [make_image(index) for index in range(records)]
    root = make_data_root(tmp_path / "root", images)
    qa = [make_qa(10 + index, image) for index, image in enumerate(images)]
    write_jsonl(tmp_path / "image.jsonl", images)
    write_jsonl(tmp_path / "qa.jsonl", qa)
    return root, images, qa


def test_image_data_uri_honours_the_stored_format(tmp_path: Path) -> None:
    """The MIME type comes from the record's stored format, else the file suffix; an unknown one refuses."""
    path = tmp_path / "pic.jpg"
    path.write_bytes(b"jpeg-bytes")
    uri = image_data_uri(path, "JPEG")
    assert uri.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(uri.split(",", 1)[1]) == b"jpeg-bytes"
    assert image_data_uri(path, None).startswith("data:image/jpeg;base64,")
    png = tmp_path / "pic.png"
    png.write_bytes(b"png-bytes")
    assert image_data_uri(png, "PNG").startswith("data:image/png;base64,")
    with pytest.raises(RolloutError, match="MIME type"):
        image_data_uri(tmp_path / "pic.bin", "BIN")


def test_build_chat_request_has_one_user_turn_and_the_sampling(tmp_path: Path) -> None:
    """The request carries a system turn, ONE user turn with image_url then text, and the sampling knobs."""
    sampling = SamplingConfig(model="qwen3.5-vl", temperature=0.7, top_p=0.9, max_tokens=64, seed=5, num_samples=2)
    body = build_chat_request(
        sampling=sampling,
        system_prompt="ตอบตามรูปแบบ",
        question="ถ้วยอยู่ทางซ้ายหรือไม่",
        image_url="data:image/jpeg;base64,abc",
        sample_index=1,
    )
    assert body["model"] == "qwen3.5-vl"
    assert body["temperature"] == 0.7 and body["top_p"] == 0.9 and body["max_tokens"] == 64
    assert body["seed"] == 6
    assert [message["role"] for message in body["messages"]] == ["system", "user"]
    parts = body["messages"][1]["content"]
    assert parts[0] == {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}}
    assert parts[1] == {"type": "text", "text": "ถ้วยอยู่ทางซ้ายหรือไม่"}


def test_generate_rollouts_against_a_mock_server(vision_server, tmp_path: Path) -> None:
    """Every sample is requested once, with the image data URI and the Thai question, and written once."""
    _root, _images, qa = rollout_inputs(tmp_path)
    sampling = SamplingConfig(model="mock-vl", num_samples=2, retry_base_delay=0.0)
    seen_before = len(vision_server.requests)
    output = tmp_path / "completions.jsonl"
    summary = generate_rollouts(
        base_url=vision_server.url,
        qa=qa,
        images=list(read_jsonl(tmp_path / "image.jsonl", ImageRecord)),
        output=output,
        system_prompt="ตอบภาษาไทย",
        sampling=sampling,
        concurrency=2,
        data_root=tmp_path / "root",
    )
    assert summary.completed == 4 and summary.errors == 0 and summary.requested == 4
    assert summary.prompt_tokens == 44 and summary.completion_tokens == 28
    assert len(vision_server.requests) == seen_before + 4
    body = vision_server.requests[-1]
    assert body["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert "ถ้วย" in body["messages"][1]["content"][1]["text"]
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4
    assert {(row["qa_id"], row["sample_index"]) for row in rows} == {
        (record.qa_id, sample_index) for record in qa for sample_index in range(2)
    }
    expected_policy = policy_stamp(sampling, "ตอบภาษาไทย", DEFAULT_PROMPT_VERSION)
    assert all(set(row) == {"qa_id", "sample_index", "completion", "policy"} for row in rows)
    assert all(row["policy"] == expected_policy for row in rows)
    assert expected_policy["model"] == "mock-vl" and expected_policy["num_samples"] == 2


def test_generate_rollouts_resumes_and_skips_written_keys(vision_server, tmp_path: Path) -> None:
    """A resumed run requests only the keys missing from disk, and refuses to append without --resume."""
    _root, _images, qa = rollout_inputs(tmp_path)
    images = list(read_jsonl(tmp_path / "image.jsonl", ImageRecord))
    sampling = SamplingConfig(model="mock-vl", num_samples=2, retry_base_delay=0.0)
    output = tmp_path / "completions.jsonl"
    stamped = {
        "qa_id": qa[0].qa_id,
        "sample_index": 0,
        "completion": "x",
        "policy": policy_stamp(sampling, "s", DEFAULT_PROMPT_VERSION),
    }
    output.write_text(json.dumps(stamped) + "\n")
    with pytest.raises(RolloutError, match="--resume"):
        generate_rollouts(
            base_url=vision_server.url,
            qa=qa,
            images=images,
            output=output,
            system_prompt="s",
            sampling=sampling,
            data_root=tmp_path / "root",
        )
    before = len(vision_server.requests)
    summary = generate_rollouts(
        base_url=vision_server.url,
        qa=qa,
        images=images,
        output=output,
        system_prompt="s",
        sampling=sampling,
        resume=True,
        data_root=tmp_path / "root",
    )
    assert summary.skipped == 1 and summary.completed == 3 and summary.requested == 3
    assert len(vision_server.requests) == before + 3


def test_policy_stamp_pins_the_model_sampling_and_prompt() -> None:
    """The stamp names every knob and both prompt hashes, and rejects an empty prompt version."""
    sampling = SamplingConfig(
        model="qwen3.5-vl", model_revision="rev-7", temperature=0.7, top_p=0.9, max_tokens=64, seed=5, num_samples=2
    )
    stamp = policy_stamp(sampling, "ตอบภาษาไทย", "prompt-v2")
    assert stamp["model"] == "qwen3.5-vl" and stamp["model_revision"] == "rev-7"
    assert stamp["seed"] == 5 and stamp["num_samples"] == 2
    assert stamp["temperature"] == 0.7 and stamp["top_p"] == 0.9 and stamp["max_tokens"] == 64
    assert stamp["prompt_version"] == "prompt-v2"
    assert stamp["system_prompt_sha256"] == policy_stamp(sampling, "ตอบภาษาไทย", "prompt-v9")["system_prompt_sha256"]
    assert stamp["prompt_sha256"] != stamp["system_prompt_sha256"]
    assert policy_stamp(SamplingConfig(model="m"), "same", "v1")["prompt_sha256"] != stamp["prompt_sha256"]
    with pytest.raises(RolloutError, match="prompt_version"):
        policy_stamp(sampling, "ตอบภาษาไทย", " ")


def test_generate_rollouts_writes_the_manifest_sidecar(vision_server, tmp_path: Path) -> None:
    """--manifest-out records the run's git revision, server model and the exact policy stamp it wrote."""
    _root, _images, qa = rollout_inputs(tmp_path, records=1)
    sampling = SamplingConfig(model="mock-vl", model_revision="rev-1", num_samples=1, retry_base_delay=0.0)
    output = tmp_path / "completions.jsonl"
    manifest_path = tmp_path / "run.json"
    generate_rollouts(
        base_url=vision_server.url,
        qa=qa,
        images=list(read_jsonl(tmp_path / "image.jsonl", ImageRecord)),
        output=output,
        system_prompt="s",
        sampling=sampling,
        concurrency=1,
        data_root=tmp_path / "root",
        manifest_out=manifest_path,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema"] == "rollout_run/1"
    assert manifest["server"] == {"base_url": vision_server.url, "model": "mock-vl", "model_revision": "rev-1"}
    assert manifest["git_sha"] is None or len(manifest["git_sha"]) == 40
    assert manifest["rows"]["completed"] == 1 and manifest["rows"]["requested"] == 1
    assert manifest["system_prompt"]["sha256"] == manifest["policy"]["system_prompt_sha256"]
    written = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert written["policy"] == manifest["policy"]


def test_generate_rollouts_resume_refuses_a_different_policy(vision_server, tmp_path: Path) -> None:
    """A resumed file generated under other sampling or prompt settings is refused with the differing keys."""
    _root, _images, qa = rollout_inputs(tmp_path, records=1)
    images = list(read_jsonl(tmp_path / "image.jsonl", ImageRecord))
    output = tmp_path / "completions.jsonl"
    generate_rollouts(
        base_url=vision_server.url,
        qa=qa,
        images=images,
        output=output,
        system_prompt="ส",
        sampling=SamplingConfig(model="mock-vl", num_samples=1, temperature=0.7, retry_base_delay=0.0),
        concurrency=1,
        data_root=tmp_path / "root",
    )
    before = len(vision_server.requests)
    with pytest.raises(RolloutError, match="policy stamp differs"):
        generate_rollouts(
            base_url=vision_server.url,
            qa=qa,
            images=images,
            output=output,
            system_prompt="ส",
            sampling=SamplingConfig(model="mock-vl", num_samples=1, temperature=1.0, retry_base_delay=0.0),
            concurrency=1,
            resume=True,
            data_root=tmp_path / "root",
        )
    with pytest.raises(RolloutError, match="policy stamp differs"):
        generate_rollouts(
            base_url=vision_server.url,
            qa=qa,
            images=images,
            output=output,
            system_prompt="ตอบต่าง",
            sampling=SamplingConfig(model="mock-vl", num_samples=1, temperature=0.7, retry_base_delay=0.0),
            concurrency=1,
            resume=True,
            data_root=tmp_path / "root",
        )
    assert len(vision_server.requests) == before, "a refused resume must not spend server requests"


def test_generate_rollouts_resume_refuses_an_unstamped_row(vision_server, tmp_path: Path) -> None:
    """A row written before policy stamping has no provenance, so a resumed run refuses it."""
    _root, _images, qa = rollout_inputs(tmp_path, records=1)
    sampling = SamplingConfig(model="mock-vl", num_samples=1, retry_base_delay=0.0)
    output = tmp_path / "completions.jsonl"
    output.write_text(json.dumps({"qa_id": qa[0].qa_id, "sample_index": 0, "completion": "x"}) + "\n")
    with pytest.raises(RolloutError, match=r"missing \['policy'\]"):
        generate_rollouts(
            base_url=vision_server.url,
            qa=qa,
            images=list(read_jsonl(tmp_path / "image.jsonl", ImageRecord)),
            output=output,
            system_prompt="s",
            sampling=sampling,
            concurrency=1,
            resume=True,
            data_root=tmp_path / "root",
        )


def test_generate_rollouts_retries_transient_failures(vision_server, tmp_path: Path) -> None:
    """A 5xx retries with backoff and the completion still lands; the exhausted case is counted, not raised."""
    _root, _images, qa = rollout_inputs(tmp_path, records=1)
    images = list(read_jsonl(tmp_path / "image.jsonl", ImageRecord))
    sampling = SamplingConfig(model="mock-vl", num_samples=1, max_retries=3, retry_base_delay=0.0)
    output = tmp_path / "retry.jsonl"
    vision_server.fail_first = 2
    summary = generate_rollouts(
        base_url=vision_server.url,
        qa=qa,
        images=images,
        output=output,
        system_prompt="s",
        sampling=sampling,
        data_root=tmp_path / "root",
    )
    assert summary.completed == 1 and summary.errors == 0
    failed = tmp_path / "failed.jsonl"
    vision_server.fail_first = 10
    summary = generate_rollouts(
        base_url=vision_server.url,
        qa=qa,
        images=images,
        output=failed,
        system_prompt="s",
        sampling=sampling,
        data_root=tmp_path / "root",
    )
    assert summary.completed == 0 and summary.errors == 1
    assert "HTTP 500" in summary.error_messages[0]


def test_request_retries_then_raises_on_a_permanent_error(vision_server, tmp_path: Path) -> None:
    """A non-retryable status raises immediately, and no message repeats the API key."""
    sampling = SamplingConfig(model="mock-vl", max_retries=0, retry_base_delay=0.0)
    body = build_chat_request(
        sampling=sampling, system_prompt="s", question="q", image_url="data:image/jpeg;base64,abc", sample_index=0
    )
    vision_server.fail_first = 1
    vision_server.fail_status = 400
    with pytest.raises(RolloutError, match="HTTP 400") as error:
        request_completion(base_url=vision_server.url, payload=body, api_key="super-secret-token", sampling=sampling)
    assert "super-secret-token" not in str(error.value)


def test_rollout_cli_never_leaks_the_api_key(vision_server, tmp_path: Path, monkeypatch, capsys) -> None:
    """The CLI's summary and errors carry no API key, and a run with failures exits non-zero."""
    root, _images, _qa = rollout_inputs(tmp_path, records=1)
    vision_server.fail_first = 100
    monkeypatch.setenv("OPENAI_API_KEY", "hf-do-not-print-me")
    code = rollouts_main(
        [
            "--base-url",
            vision_server.url,
            "--model",
            "mock-vl",
            "--qa",
            str(tmp_path / "qa.jsonl"),
            "--images",
            str(tmp_path / "image.jsonl"),
            "--output",
            str(tmp_path / "out.jsonl"),
            "--num-samples",
            "1",
            "--max-retries",
            "0",
            "--retry-base-delay",
            "0",
            "--data-root",
            str(root),
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "hf-do-not-print-me" not in captured.out + captured.err


def test_rollout_cli_sends_the_evaluation_system_prompt(vision_server, tmp_path: Path, capsys) -> None:
    """The rollout server receives the eval config's system message and prompt version, so all three agree."""
    from scripts.generate_rollouts import DEFAULT_SYSTEM_PROMPT_CONFIG
    from thai_spatial.evaluation.config import load_eval_config

    expected = load_eval_config(DEFAULT_SYSTEM_PROMPT_CONFIG)
    root, _images, _qa = rollout_inputs(tmp_path, records=1)
    output = tmp_path / "completions.jsonl"
    manifest_path = tmp_path / "run.json"
    code = rollouts_main(
        [
            "--base-url",
            vision_server.url,
            "--model",
            "mock-vl",
            "--qa",
            str(tmp_path / "qa.jsonl"),
            "--images",
            str(tmp_path / "image.jsonl"),
            "--output",
            str(output),
            "--num-samples",
            "1",
            "--max-retries",
            "0",
            "--retry-base-delay",
            "0",
            "--data-root",
            str(root),
            "--manifest-out",
            str(manifest_path),
        ]
    )
    assert code == 0
    capsys.readouterr()
    body = vision_server.requests[-1]
    assert body["messages"][0] == {"role": "system", "content": expected.system_prompt}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["policy"]["prompt_version"] == expected.prompt_version
    assert manifest["policy"]["system_prompt_sha256"] == content_hash(expected.system_prompt)


def test_rollout_cli_refuses_two_system_prompt_sources(vision_server, tmp_path: Path, capsys) -> None:
    """A run cannot take both the eval config prompt and an explicit file: they could silently disagree."""
    root, _images, _qa = rollout_inputs(tmp_path, records=1)
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text("ตอบภาษาไทย", encoding="utf-8")
    code = rollouts_main(
        [
            "--base-url",
            vision_server.url,
            "--model",
            "mock-vl",
            "--qa",
            str(tmp_path / "qa.jsonl"),
            "--images",
            str(tmp_path / "image.jsonl"),
            "--output",
            str(tmp_path / "out.jsonl"),
            "--num-samples",
            "1",
            "--data-root",
            str(root),
            "--system-prompt-config",
            str(tmp_path / "missing.yaml"),
            "--system-prompt-file",
            str(prompt_file),
        ]
    )
    assert code == 2
    assert "only one of" in capsys.readouterr().err


# --- Export CLI ------------------------------------------------------------------------------------------


def test_export_cli_writes_every_artifact(tmp_path: Path, capsys) -> None:
    """The CLI writes the SFT JSONL, the offline-GRPO JSONL, the dataset repo and both manifests."""
    images = [make_image(index) for index in range(3)]
    root = make_data_root(tmp_path / "root", images)
    records = [
        make_qa(1, images[0], split="train"),
        make_qa(2, images[1], split="train"),
        make_qa(3, images[2], split="val"),
    ]
    write_jsonl(tmp_path / "image.jsonl", images)
    write_jsonl(tmp_path / "qa.jsonl", records)
    completions, rewards = make_group_rows(records, 2)
    (tmp_path / "completions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in completions), encoding="utf-8"
    )
    (tmp_path / "rewards.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rewards), encoding="utf-8")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "recipe.yaml").write_text("seed: 1\n", encoding="utf-8")
    out = tmp_path / "export"
    argv = [
        "--images",
        str(tmp_path / "image.jsonl"),
        "--qa",
        str(tmp_path / "qa.jsonl"),
        "--completions",
        str(tmp_path / "completions.jsonl"),
        "--rewards",
        str(tmp_path / "rewards.jsonl"),
        "--out-dir",
        str(out),
        "--dataset-version",
        "v1",
        "--seed",
        "1",
        "--val-ratio",
        "0.2",
        "--test-ratio",
        "0.2",
        "--data-root",
        str(root),
        "--config-snapshot",
        str(snapshot),
    ]
    assert export_halo_main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["dataset"]["qa_by_split"] == {"train": 2, "val": 1}
    assert summary["halo_sft"]["rows_by_split"] == {"train": 2, "val": 1}
    assert summary["answer_format"]["answer_close"] == "</answer>"
    for relative in (
        "halo/sft/train.jsonl",
        "halo/sft/val.jsonl",
        "halo/offline_grpo/train.jsonl",
        "data/train-00000-of-00001.parquet",
        "data/val-00000-of-00001.parquet",
        "README.md",
        "dataset_manifest.json",
        "halo_export_manifest.json",
    ):
        assert (out / relative).is_file(), relative
    exported = json.loads((out / "halo_export_manifest.json").read_text(encoding="utf-8"))
    assert exported["answer_format"]["reasoning_prefix"] == "คำอธิบาย:"
    assert exported["config_hashes"]["recipe.yaml"]
    assert exported["halo_offline_grpo"]["group_size"] == 2
    assert exported["inputs"]["qa"]["sha256"]
    sft_rows = [json.loads(line) for line in (out / "halo/sft/train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["qa_id"] for row in sft_rows] == ["qa_" + f"{1:016x}", "qa_" + f"{2:016x}"]
    assert export_halo_main(argv) == 2, "a second export without --overwrite must be refused"
    capsys.readouterr()
    partial = [argument for argument in argv if argument not in ("--rewards", str(tmp_path / "rewards.jsonl"))]
    assert export_halo_main(partial) == 2, "--completions without --rewards must be refused"
    assert "go together" in capsys.readouterr().err


def test_keyboard_interrupt_leaves_a_resumable_prefix(vision_server, tmp_path: Path, monkeypatch) -> None:
    """An interrupt while writing keeps the already-fsynced rows, so a resumed run continues from them."""
    _root, _images, qa = rollout_inputs(tmp_path, records=2)
    images = list(read_jsonl(tmp_path / "image.jsonl", ImageRecord))
    sampling = SamplingConfig(model="mock-vl", num_samples=2, retry_base_delay=0.0)
    output = tmp_path / "interrupted.jsonl"
    real_append = rollouts_module._append_row
    calls = {"count": 0}

    def interrupt_on_second_write(handle, row):
        real_append(handle, row)
        calls["count"] += 1
        if calls["count"] == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(rollouts_module, "_append_row", interrupt_on_second_write)
    summary = generate_rollouts(
        base_url=vision_server.url,
        qa=qa,
        images=images,
        output=output,
        system_prompt="s",
        sampling=sampling,
        concurrency=1,
        data_root=tmp_path / "root",
    )
    assert summary.interrupted is True
    assert len(output.read_text(encoding="utf-8").splitlines()) == 2, "the fsynced prefix survives the interrupt"
    monkeypatch.setattr(rollouts_module, "_append_row", real_append)
    resumed = generate_rollouts(
        base_url=vision_server.url,
        qa=qa,
        images=images,
        output=output,
        system_prompt="s",
        sampling=sampling,
        concurrency=1,
        resume=True,
        data_root=tmp_path / "root",
    )
    assert resumed.skipped == 2 and resumed.completed == 2
    keys = [json.loads(line)["qa_id"] for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(keys) == 4 and len(set(keys)) == 2
