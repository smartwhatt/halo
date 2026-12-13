"""Row primitives shared by the Halo SFT-VLM and offline-GRPO exporters.

Both exports write Halo's conversation shape, verified against the Halo checkout:

- A conversation is a list of ``{"role", "content"}`` messages. The image carrier is a content part
  ``{"type": "image"}`` with no payload (``IMAGE_PART_TYPE`` / ``is_image_placeholder``,
  ``halo/data/conversation.py:9-20`` and ``:112-119``), which the SFT/GRPO row map fills from the row's
  image column by order; the placeholder count must equal the image count
  (``halo/data/pipeline/vlm_rows.py:57-88``). An ``image``/``path``/``base64``/``url`` key on the part is a
  different carrier, and an ``http(s)`` URL there is refused (``agent-docs/data/dataset-formats.md:170-214``).
- Only a ``{"type": "text", "text": str}`` part or a plain string is text; other parts, ``image_url``
  included, are refused by every Halo collator (``halo/data/conversation.py:15-16``).

This module also owns the delimited answer format the assistant turn ends with and the data-root image path
resolution every exporter uses.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thai_spatial.paths import data_root as default_data_root
from thai_spatial.schemas import ImageRecord

#: The assistant turn opens its reasoning with this Thai label by default.
DEFAULT_REASONING_PREFIX = "คำอธิบาย:"

#: The default tags around the final answer, so a reward parser can delimit it unambiguously.
DEFAULT_ANSWER_OPEN = "<answer>"
DEFAULT_ANSWER_CLOSE = "</answer>"

#: Content-part types Halo renders as text; any other non-image part would be dropped or refused.
TEXT_PART_TYPE = "text"
IMAGE_PART_TYPE = "image"

#: Keys that make an image part a payload carrier rather than the bare placeholder a row's images column fills.
IMAGE_PAYLOAD_KEYS = ("image", "path", "base64", "url")

#: Roles the exporters write in a conversation; a Halo chat template renders each of them.
MESSAGE_ROLES = frozenset({"user", "assistant"})

#: The role allowed only as a single leading turn, carrying the run's system instruction.
SYSTEM_ROLE = "system"


class ExportError(ValueError):
    """An input record cannot become a Halo row, or a row breaks Halo's verified row contract."""


@dataclass(frozen=True)
class AnswerFormat:
    """The delimited final-answer block the assistant turn carries.

    The default renders ``คำอธิบาย: <reasoning>\n\n<answer><answer_th></answer>``; a run without a reasoning
    trace renders the answer block alone. The format is language material, so it is configurable, and the
    export records it in its manifest.
    """

    reasoning_prefix: str = DEFAULT_REASONING_PREFIX
    answer_open: str = DEFAULT_ANSWER_OPEN
    answer_close: str = DEFAULT_ANSWER_CLOSE

    def __post_init__(self) -> None:
        for name in ("reasoning_prefix", "answer_open", "answer_close"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ExportError(f"AnswerFormat.{name} must be a non-empty string, got {value!r}")
        if self.answer_open == self.answer_close:
            raise ExportError("AnswerFormat.answer_open and answer_close must differ so the answer is delimited")
        if self.answer_open in self.answer_close or self.answer_close in self.answer_open:
            raise ExportError(
                f"AnswerFormat tags {self.answer_open!r}/{self.answer_close!r} overlap, so no parser can delimit "
                "the answer; use tags that do not contain each other, such as <answer> and </answer>"
            )

    def render(self, reasoning_th: str | None, answer_th: str) -> str:
        """The assistant content for one QA record: optional Thai reasoning, then the delimited answer."""
        answer = answer_th.strip()
        if not answer:
            raise ExportError("AnswerFormat.render needs a non-empty answer_th")
        blocks = []
        reasoning = (reasoning_th or "").strip()
        if reasoning:
            blocks.append(f"{self.reasoning_prefix} {reasoning}")
        blocks.append(f"{self.answer_open}{answer}{self.answer_close}")
        return "\n\n".join(blocks)

    def to_dict(self) -> dict[str, str]:
        """The format as JSON-safe primitives, for the export manifest."""
        return {
            "reasoning_prefix": self.reasoning_prefix,
            "answer_open": self.answer_open,
            "answer_close": self.answer_close,
        }


#: The answer format every exporter and validator defaults to.
DEFAULT_ANSWER_FORMAT = AnswerFormat()


def image_part() -> dict[str, str]:
    """The bare image placeholder a row's images column fills."""
    return {"type": IMAGE_PART_TYPE}


def text_part(text: str) -> dict[str, str]:
    """A text content part; a blank text would render an empty turn."""
    if not isinstance(text, str) or not text.strip():
        raise ExportError("text_part needs a non-empty string")
    return {"type": TEXT_PART_TYPE, "text": text}


def resolve_data_root(path: str | Path | None) -> Path:
    """The resolved data root holding the stored images (`thai_spatial.paths.data_root` when unset)."""
    root = Path(path).expanduser().resolve() if path is not None else default_data_root()
    if not root.is_dir():
        raise ExportError(f"data root {root} is not a directory; pass --data-root or set THAI_SPATIAL_DATA_ROOT")
    return root


def resolve_image_path(image: ImageRecord, data_root: Path, *, check_exists: bool = True) -> Path:
    """The absolute path of ``image``'s file: ``data_root`` joined with the record's relative storage path."""
    data_root = Path(data_root).resolve()
    storage_path = image.content.storage_path
    relative = Path(storage_path)
    if relative.is_absolute():
        raise ExportError(
            f"image {image.image_id} has storage_path {storage_path!r}, which is absolute; the schema stores it "
            "relative to the data root"
        )
    target = (data_root / relative).resolve()
    if not target.is_relative_to(data_root):
        raise ExportError(
            f"image {image.image_id} storage_path {storage_path!r} resolves outside the data root {data_root}"
        )
    if check_exists and not target.is_file():
        raise ExportError(
            f"image {image.image_id} is missing at {target}; run collection/download first, or pass "
            "--no-check-images to export paths alone"
        )
    return target


def index_images(images: list[ImageRecord]) -> dict[str, ImageRecord]:
    """Index image records by id; a repeated id makes every join ambiguous."""
    index: dict[str, ImageRecord] = {}
    for image in images:
        if image.image_id in index:
            raise ExportError(f"image record {image.image_id} appears more than once in the image input")
        index[image.image_id] = image
    return index


def require_prompt_with_images(prompt: Any, image_count: int, where: str, *, single_user_turn: bool) -> None:
    """A prompt whose user turns carry exactly ``image_count`` bare image placeholders.

    Each user turn's content must be a part list; the placeholders must be bare (no payload), sit in user
    turns only, and every user turn must end on a non-empty text part. A full conversation (not a
    single-GRPO-group prompt) may open with one ``system`` turn carrying a non-empty string, so a training
    row can hold the same instruction the evaluation and rollout server send. Graph-shaped content is
    refused, as Halo reads only ``image`` and ``text`` parts.
    """
    if not isinstance(prompt, list) or not prompt:
        raise ExportError(f"{where}: prompt must be a non-empty message list")
    if single_user_turn:
        first = prompt[0]
        if len(prompt) != 1 or not isinstance(first, dict) or first.get("role") != "user":
            raise ExportError(f"{where}: prompt must be exactly one user turn for an offline-GRPO group")
    start = 0
    if not single_user_turn and isinstance(prompt[0], Mapping) and prompt[0].get("role") == SYSTEM_ROLE:
        content = prompt[0].get("content")
        if not isinstance(content, str) or not content.strip():
            raise ExportError(f"{where}.prompt[0]: a system turn must carry a non-empty string")
        start = 1
        if len(prompt) < 2:
            raise ExportError(f"{where}.prompt[0]: a system turn must be followed by the conversation")
    placeholders = 0
    for position, message in enumerate(prompt[start:], start=start):
        where_message = f"{where}.prompt[{position}]"
        offset = position - start
        if not isinstance(message, dict) or message.get("role") not in MESSAGE_ROLES:
            raise ExportError(f"{where_message}: expected a message mapping with role user or assistant")
        if not single_user_turn and offset % 2 == 0 and message["role"] != "user":
            raise ExportError(f"{where_message}: role {message['role']!r} breaks alternation")
        if not single_user_turn and offset % 2 == 1 and message["role"] != "assistant":
            raise ExportError(f"{where_message}: role {message['role']!r} breaks alternation")
        content = message.get("content")
        if message["role"] == "assistant":
            if isinstance(content, str) and content.strip():
                continue
            raise ExportError(f"{where_message}: an assistant turn must carry a non-empty string")
        if not isinstance(content, list) or not content:
            raise ExportError(f"{where_message}: a prompt user turn must be a non-empty content-part list")
        if not _is_text_part(content[-1]):
            raise ExportError(f"{where_message}: the image placeholder must be followed by the question text")
        for part_position, part in enumerate(content):
            where_part = f"{where_message}.content[{part_position}]"
            if not isinstance(part, dict):
                raise ExportError(f"{where_part}: content part is not a mapping")
            part_type = part.get("type")
            if part_type == IMAGE_PART_TYPE:
                payload = sorted(key for key in IMAGE_PAYLOAD_KEYS if key in part)
                if payload or len(part) != 1:
                    raise ExportError(
                        f"{where_part}: an image part in a row with an images column must be the bare placeholder "
                        f'{{"type": "image"}} so the column fills it; found keys {sorted(part)}'
                    )
                placeholders += 1
            elif part_type == TEXT_PART_TYPE:
                text = part.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ExportError(f"{where_part}: a text part must carry a non-empty text")
            else:
                raise ExportError(
                    f"{where_part}: content-part type {part_type!r} is not rendered by Halo's VLM collator; "
                    "use only image and text parts"
                )
    if placeholders != image_count:
        raise ExportError(
            f"{where}: prompt carries {placeholders} image placeholders but the row's images column holds "
            f"{image_count}; Halo pairs them by order and refuses a mismatch"
        )


def require_completion_message(completion: Any, where: str) -> None:
    """A completion is one assistant turn holding exactly one non-empty text part.

    Halo's image-GRPO path renders a completion through the same content-part reader as a prompt, and a
    plain-string content silently produces no advantage/gradient in that path, so the parts form is
    required here; an image part in a completion would raise at tokenization.
    """
    if not isinstance(completion, list) or len(completion) != 1:
        raise ExportError(f"{where}: a completion must be a single-message list")
    message = completion[0]
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ExportError(f"{where}: a completion must be one assistant turn")
    content = message.get("content")
    if not isinstance(content, list) or len(content) != 1:
        raise ExportError(f"{where}: a completion must carry exactly one content part list")
    part = content[0]
    if not isinstance(part, dict) or part.get("type") != TEXT_PART_TYPE:
        raise ExportError(f"{where}: a completion part must be a text part, got {part!r}")
    if not isinstance(part.get("text"), str) or not part["text"].strip():
        raise ExportError(f"{where}: a completion text part must carry non-empty text")


def require_finite_reward(reward: Any, where: str) -> float:
    """A reward as a finite float; Halo raises on a non-finite one and so does the export."""
    if isinstance(reward, bool) or not isinstance(reward, int | float):
        raise ExportError(f"{where}: reward must be a number, got {type(reward).__name__}")
    value = float(reward)
    if not math.isfinite(value):
        raise ExportError(f"{where}: reward {reward!r} is not finite")
    return value


def _is_text_part(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") == TEXT_PART_TYPE and isinstance(part.get("text"), str)
