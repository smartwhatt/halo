"""Halo SFT-VLM JSONL: one image-bearing QA record per training row.

The row shape is verified against the Halo checkout rather than the docs alone:

- A run declares its conversation column with ``conversation_field`` (default ``prompt``,
  ``halo/configs/sft.py:30-32``); this exporter writes ``messages`` and the recipes set
  ``conversation_field: messages``.
- The row's image column is named by ``images_field`` (``halo/configs/sft.py:33-40``), and a column
  already spelled ``images``/``image`` is read as if named (``halo/data/vlm_detection.py:24,289-301``).
  This exporter writes ``images``.
- ``normalize_vlm_conversation`` fills each bare ``{"type": "image"}`` content part from the images
  column in order, and refuses a placeholder/image count mismatch
  (``halo/data/pipeline/vlm_rows.py:57-88``); an ``image``/``path``/``base64``/``url`` key instead
  makes the part its own payload carrier, which this exporter never writes
  (``agent-docs/data/dataset-formats.md:170-214``).
- The row map drops every column outside the collator signature, so the provenance columns this
  exporter adds (``qa_id``, ``image_id``, ``task_type``, ``difficulty``, ``domain``) are carried for
  tracing and are not rendered into the batch.
- A row may open with one ``system`` turn carrying the run's system instruction, so training sends the
  same prompt the evaluation and rollout server send; without it the conversation is user/assistant.

The assistant turn carries the Thai reasoning (when the record has one) and a delimited final answer
block, so a reward parser and the model agree where the answer starts and ends.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from thai_spatial.schemas import (
    DifficultyBand,
    Domain,
    ImageRecord,
    QARecord,
    TaskType,
    VerificationStatus,
)

from .halo_rows import (
    DEFAULT_ANSWER_FORMAT,
    AnswerFormat,
    ExportError,
    image_part,
    index_images,
    require_prompt_with_images,
    resolve_data_root,
    resolve_image_path,
    text_part,
)

#: The conversation column the recipes that consume this file set (``conversation_field``).
SFT_CONVERSATION_FIELD = "messages"

#: The image column the recipes name (``images_field``, read without it because ``images`` is a raw spelling).
SFT_IMAGES_FIELD = "images"

#: Every key an exported SFT row carries: the two Halo columns plus the provenance columns.
SFT_ROW_KEYS = frozenset(
    {SFT_CONVERSATION_FIELD, SFT_IMAGES_FIELD, "qa_id", "image_id", "task_type", "difficulty", "domain"}
)


def build_sft_rows(
    images: list[ImageRecord],
    qa: list[QARecord],
    *,
    data_root: str | Path | None = None,
    answer_format: AnswerFormat = DEFAULT_ANSWER_FORMAT,
    splits: frozenset[str] | None = None,
    check_image_paths: bool = True,
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """Build validated SFT-VLM rows, one per QA record, in deterministic ``qa_id`` order.

    ``splits`` keeps only records whose ``QARecord.split`` is in the set. A non-empty ``system_prompt``
    opens every row with one system turn, so training sees the instruction the server sends. A QA
    record that names an absent image, repeats an id, or was rejected by verification raises
    `ExportError`; the last would train an answer the verifier already refused.
    """
    root = resolve_data_root(data_root)
    image_index = index_images(images)
    seen: set[str] = set()
    system_turn = _system_turn(system_prompt)
    if system_turn and (not isinstance(system_prompt, str) or not system_prompt.strip()):
        raise ExportError("system_prompt must be a non-empty string when given")
    rows: list[dict[str, Any]] = []
    for record in sorted(qa, key=lambda item: item.qa_id):
        if record.qa_id in seen:
            raise ExportError(f"QA record {record.qa_id} appears more than once in the QA input")
        seen.add(record.qa_id)
        if record.verification.status is VerificationStatus.REJECTED:
            raise ExportError(
                f"QA record {record.qa_id} is rejected by its verifier; exporting it would train an answer "
                "the verifier already refused"
            )
        if splits is not None and record.split not in splits:
            continue
        image = image_index.get(record.image_id)
        if image is None:
            raise ExportError(f"QA record {record.qa_id} names image {record.image_id}, absent from the image input")
        path = resolve_image_path(image, root, check_exists=check_image_paths)
        messages = [
            *system_turn,
            {"role": "user", "content": [image_part(), text_part(record.question_th)]},
            {"role": "assistant", "content": answer_format.render(record.reasoning_th, record.answer_th)},
        ]
        row = {
            SFT_CONVERSATION_FIELD: messages,
            SFT_IMAGES_FIELD: [str(path)],
            "qa_id": record.qa_id,
            "image_id": record.image_id,
            "task_type": record.task_type.value,
            "difficulty": record.difficulty.band.value,
            "domain": record.domain.value,
        }
        validate_halo_sft_row(row, answer_format=answer_format, check_image_paths=check_image_paths)
        rows.append(row)
    return rows


def _system_turn(system_prompt: str | None) -> list[dict[str, str]]:
    """The optional leading system turn a row carries; an absent prompt adds no turn."""
    if system_prompt is None:
        return []
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ExportError("a system prompt must be a non-empty string when given")
    return [{"role": "system", "content": system_prompt}]


def validate_halo_sft_row(
    row: Any,
    *,
    answer_format: AnswerFormat = DEFAULT_ANSWER_FORMAT,
    check_image_paths: bool = True,
) -> None:
    """Raise `ExportError` unless ``row`` is the SFT-VLM row shape Halo's VLM map renders.

    Checks every requirement the map and collator can reject, before a GPU run pays for loading them:
    exactly the expected keys, one absolute existing image path, two alternating turns (optionally after
    one system turn) whose user turn carries the bare image placeholder followed by the question text, an
    assistant turn ending in the delimited answer block, and the provenance columns the count reads.
    """
    if not isinstance(row, dict):
        raise ExportError(f"an SFT row must be a mapping, got {type(row).__name__}")
    missing = sorted(SFT_ROW_KEYS - set(row))
    unknown = sorted(set(row) - SFT_ROW_KEYS)
    if missing or unknown:
        raise ExportError(f"SFT row keys are wrong: missing {missing}, unknown {unknown}")
    images = row["images"]
    if not isinstance(images, list) or len(images) != 1:
        raise ExportError(f"QA row {row['qa_id']}: images must be a one-element list, got {images!r}")
    path = images[0]
    if not isinstance(path, str) or not path:
        raise ExportError(f"QA row {row['qa_id']}: image path must be a non-empty string")
    resolved = Path(path)
    if not resolved.is_absolute():
        raise ExportError(f"QA row {row['qa_id']}: image path {path!r} must be absolute for Halo to read it")
    if check_image_paths and not resolved.is_file():
        raise ExportError(f"QA row {row['qa_id']}: image file {path!r} does not exist")
    for name, enum in (("task_type", TaskType), ("difficulty", DifficultyBand), ("domain", Domain)):
        try:
            enum(row[name])
        except (TypeError, ValueError) as exc:
            raise ExportError(f"QA row {row['qa_id']}: {name} {row[name]!r} is not a known value") from exc
    if not isinstance(row["qa_id"], str) or not row["qa_id"]:
        raise ExportError("QA row qa_id must be a non-empty string")
    if not isinstance(row["image_id"], str) or not row["image_id"]:
        raise ExportError(f"QA row {row['qa_id']}: image_id must be a non-empty string")
    messages = row["messages"]
    if not isinstance(messages, list) or len(messages) not in (2, 3):
        raise ExportError(
            f"QA row {row['qa_id']}: messages must be one user turn and one assistant turn, optionally "
            "after one system turn"
        )
    require_prompt_with_images(messages, 1, f"QA row {row['qa_id']}", single_user_turn=False)
    assistant = messages[-1]
    if assistant.get("role") != "assistant":
        raise ExportError(f"QA row {row['qa_id']}: the second turn must be the assistant turn")
    content = assistant.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ExportError(f"QA row {row['qa_id']}: the assistant turn must carry non-empty string content")
    if not content.rstrip().endswith(answer_format.answer_close):
        raise ExportError(
            f"QA row {row['qa_id']}: the assistant turn must end with the delimited answer block "
            f"{answer_format.answer_open}...{answer_format.answer_close}"
        )
    if answer_format.answer_open not in content:
        raise ExportError(f"QA row {row['qa_id']}: the assistant turn has no {answer_format.answer_open} answer block")


def write_halo_sft_jsonl(
    path: str | Path,
    rows: list[dict[str, Any]],
    *,
    answer_format: AnswerFormat = DEFAULT_ANSWER_FORMAT,
    check_image_paths: bool = True,
) -> int:
    """Write validated SFT rows as UTF-8 JSONL in the given order; returns the row count."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            validate_halo_sft_row(row, answer_format=answer_format, check_image_paths=check_image_paths)
            handle.write(json_line(row))
    return len(rows)


def json_line(row: dict[str, Any]) -> str:
    """One deterministic JSONL line: sorted keys, UTF-8, no ASCII escaping (Thai stays readable)."""
    return json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
