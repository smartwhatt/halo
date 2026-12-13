"""Combined real+rendered SFT JSONL: image rows plus curated Thai text rows in one Halo file.

The combined arm cold-starts from one deterministic training file. Rendered image rows carry the Thai
reasoning trace their 3D generation produced and exact geometry supervision; real image rows carry the
answer convention of the competition's photographs and are answer-only, because their train records
carry no reasoning trace and none is fabricated; the curated Thai reasoning/replay conversations keep
the text behaviour. Every row is a Halo SFT-VLM row (``messages`` + ``images``) opened with the one
combined system prompt, and the selection is timestamp-free, so two builds are byte-identical.

Rendered rows are sampled proportionally over answer type x task type x structural band, scored by a
SHA-256 rank per question id; real rows take every boolean/label/ordered train row and a direction fill
stratified over difficulty band x image domain; text rows are allocated proportionally across the two
curated files. A rendered row without a reasoning trace and a repeated ``(image_id, question_th)`` are
skipped and counted in the sealed manifest.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thai_spatial.schemas import AnswerType, Domain, ImageRecord, QARecord, read_jsonl

from .halo_rows import DEFAULT_ANSWER_FORMAT, SYSTEM_ROLE, ExportError, index_images
from .halo_sft import build_sft_rows, json_line, validate_halo_sft_row

#: Version of the combined dataset layout, stamped into every manifest.
SCHEMA_VERSION = "combined-sft/1.0"

#: The prompt revision the combined config names; a caller may override it.
DEFAULT_PROMPT_VERSION = "combined_system_th/2"

#: Record files the recovery writes under the records directory this builder reads.
IMAGES_FILE = "images.jsonl"
QA_FILE = "qa.jsonl"

#: The only split the combined SFT trains on.
TRAIN_SPLIT = "train"

#: The keys a converted curated text row carries; the empty image list keeps Halo's VLM reader happy.
TEXT_ROW_KEYS = frozenset({"messages", "images"})

#: Roles one curated conversation may use; a system turn is allowed only leading.
MESSAGE_ROLES = frozenset({"user", "assistant"})

#: Realized-by-source buckets; the two text buckets follow the two curated files.
SOURCE_RENDERED = "rendered"
SOURCE_REAL = "real"
SOURCE_TEXT_REASONING = "text_reasoning"
SOURCE_TEXT_REPLAY = "text_replay"

#: The text buckets in curated-file order, which is the order their rows enter the mix.
CURATED_REASONING = SOURCE_TEXT_REASONING
CURATED_REPLAY = SOURCE_TEXT_REPLAY

#: Every skip counter a manifest reports, so the sealed shape stays the same across inputs.
SKIP_KEYS: tuple[str, ...] = (
    "rendered_without_reasoning",
    "duplicate_questions",
    "qa_without_image_record",
    "real_include_rows_beyond_target",
    "text_rows_dropped",
    "text_rows_beyond_target",
)


class CombinedSftError(ExportError):
    """The combined SFT inputs, targets or selection cannot produce the row file they describe."""


@dataclass(frozen=True)
class SftTargets:
    """How many rows of each source the combined SFT should hold.

    ``text_rows`` is capped by the curated files themselves (621 Thai reasoning + 498 instruction
    replay rows when the known revision is used), so a larger target realises the full curated set.
    ``real_include_all_types`` names the rare real answer types admitted in full before the direction
    fill, which is what keeps a 3,000-row real arm balanced instead of near-all direction.
    """

    rendered_rows: int = 8000
    real_rows: int = 3000
    text_rows: int = 1119
    seed: int = 42
    real_include_all_types: tuple[str, ...] = ("boolean", "label", "ordered")

    def __post_init__(self) -> None:
        for name in ("rendered_rows", "real_rows", "text_rows"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise CombinedSftError(f"SftTargets.{name} must be a non-negative integer, got {value!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise CombinedSftError(f"SftTargets.seed must be an integer, got {self.seed!r}")
        if not isinstance(self.real_include_all_types, tuple) or any(
            not isinstance(item, str) for item in self.real_include_all_types
        ):
            raise CombinedSftError("SftTargets.real_include_all_types must be a tuple of answer-type names")
        known = {answer.value for answer in AnswerType}
        unknown = sorted(set(self.real_include_all_types) - known)
        if unknown:
            raise CombinedSftError(f"SftTargets.real_include_all_types names unknown answer types {unknown}")

    def to_dict(self) -> dict[str, Any]:
        """The targets as JSON-safe primitives, for the sealed manifest."""
        return {
            "rendered_rows": self.rendered_rows,
            "real_rows": self.real_rows,
            "text_rows": self.text_rows,
            "seed": self.seed,
            "real_include_all_types": list(self.real_include_all_types),
        }


@dataclass(frozen=True)
class CombinedSft:
    """One built combined SFT: the row list, its sealed manifest and the CLI summary.

    ``manifest["output"]`` seals the exact JSONL payload (row count, byte size and SHA-256) the rows
    serialize to; the path it is written at is bound by `write_combined_sft`, which returns the full
    file entry.
    """

    rows: list[dict[str, Any]]
    manifest: dict[str, Any]
    summary: dict[str, Any]


def build_combined_sft(
    records_dir: str | Path,
    curated_reasoning: str | Path,
    curated_replay: str | Path,
    system_prompt: str,
    targets: SftTargets = SftTargets(),
    *,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
) -> CombinedSft:
    """Build the combined SFT rows and their sealed manifest from the recovered records.

    Raises `ExportError` for an unusable input (a missing records directory or record file, a
    non-string prompt, a malformed curated line, an image file Halo would not find) and `SchemaError`
    for a record that does not validate. A QA row whose image record is absent is skipped and counted
    rather than selected, because the recovery writes both tables together.
    """
    prompt = _require_prompt(system_prompt)
    revision = _require_prompt_version(prompt_version)
    if not isinstance(targets, SftTargets):
        raise CombinedSftError(f"targets must be SftTargets, got {type(targets).__name__}")
    records = Path(records_dir).expanduser()
    if not records.is_dir():
        raise CombinedSftError(f"records directory {records} is not a directory")
    images_path = records / IMAGES_FILE
    qa_path = records / QA_FILE
    for path in (images_path, qa_path):
        if not path.is_file():
            raise CombinedSftError(f"records directory {records} holds no {path.name}")
    reasoning_path = _require_file(curated_reasoning, "curated reasoning")
    replay_path = _require_file(curated_replay, "curated replay")

    images = list(read_jsonl(images_path, ImageRecord))
    qa = list(read_jsonl(qa_path, QARecord))
    image_index = index_images(images)
    _index_qa(qa)
    train_qa = [record for record in qa if record.split == TRAIN_SPLIT]
    skipped: Counter[str] = Counter(dict.fromkeys(SKIP_KEYS, 0))

    rendered = _select_rendered(train_qa, targets, skipped)
    real = _select_real(train_qa, image_index, targets, skipped)
    image_qa = rendered + real
    image_rows = build_sft_rows(
        images,
        image_qa,
        data_root=records.parent,
        answer_format=DEFAULT_ANSWER_FORMAT,
        splits=frozenset({TRAIN_SPLIT}),
        system_prompt=prompt,
        check_image_paths=True,
    )
    reasoning_rows, reasoning_lines, reasoning_dropped = _load_curated(reasoning_path, "curated reasoning", prompt)
    replay_rows, replay_lines, replay_dropped = _load_curated(replay_path, "curated replay", prompt)
    skipped["text_rows_dropped"] = reasoning_dropped + replay_dropped
    text_reasoning, text_replay = _select_text(
        reasoning_rows, replay_rows, targets.text_rows, skipped
    )
    text_rows = text_reasoning + text_replay
    rows = image_rows + text_rows
    if not rows:
        raise CombinedSftError("the combined SFT selection is empty; check the train split and the targets")

    output = _payload_entry(rows)
    realized = _realized_counts(rendered, real, text_reasoning, text_replay)
    shortfall = {
        SOURCE_RENDERED: max(targets.rendered_rows - len(rendered), 0),
        SOURCE_REAL: max(targets.real_rows - len(real), 0),
        "text": max(targets.text_rows - len(text_rows), 0),
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "seed": targets.seed,
        "targets": targets.to_dict(),
        "shortfall": shortfall,
        "system_prompt": {"sha256": _sha256_text(prompt), "prompt_version": revision},
        "sampling": _sampling_description(targets),
        "realized": realized,
        "skipped": dict(sorted(skipped.items())),
        "inputs": {
            "images": _input_entry(images_path, rows=len(images)),
            "qa": _input_entry(qa_path, rows=len(qa)),
            "curated_reasoning": _input_entry(reasoning_path, rows=reasoning_lines),
            "curated_replay": _input_entry(replay_path, rows=replay_lines),
        },
        "output": output,
        "notes": _notes(),
    }
    summary = {
        "schema_version": SCHEMA_VERSION,
        "rows": len(rows),
        "realized": realized,
        "shortfall": shortfall,
        "skipped": manifest["skipped"],
        "system_prompt": manifest["system_prompt"],
        "output": output,
    }
    return CombinedSft(rows=rows, manifest=manifest, summary=summary)


def write_combined_sft(path: str | Path, sft: CombinedSft) -> dict[str, Any]:
    """Write ``sft.rows`` as UTF-8 JSONL in their built order; returns the file entry.

    Every row is re-validated against its Halo shape first, so a tampered row list cannot reach a GPU
    run; the written bytes are hashed and compared with the sealed ``manifest["output"]``, and a
    disagreement raises instead of publishing a file the manifest does not describe.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for row in sft.rows:
            _validate_row(row)
            line = json_line(row)
            payload = line.encode("utf-8")
            handle.write(line)
            digest.update(payload)
            size += len(payload)
    entry = {"path": str(target), "rows": len(sft.rows), "bytes": size, "sha256": digest.hexdigest()}
    sealed = sft.manifest.get("output")
    if not isinstance(sealed, Mapping):
        raise CombinedSftError("the manifest carries no sealed output entry; rebuild the dataset")
    mismatched = {
        name: (sealed.get(name), entry[name])
        for name in ("rows", "bytes", "sha256")
        if sealed.get(name) != entry[name]
    }
    if mismatched:
        raise CombinedSftError(
            f"the written {target} disagrees with the sealed manifest output entry: {mismatched}"
        )
    return entry


def validate_text_sft_row(row: Any) -> None:
    """Raise `ExportError` unless ``row`` is a text-only Halo conversation row.

    The row carries exactly ``messages`` + an empty ``images`` list, opens with one non-empty system
    turn, then alternates user/assistant turns starting on user and ending on a non-empty assistant.
    """
    if not isinstance(row, Mapping):
        raise ExportError(f"a text SFT row must be a mapping, got {type(row).__name__}")
    if set(row) != TEXT_ROW_KEYS:
        missing = sorted(TEXT_ROW_KEYS - set(row))
        unknown = sorted(set(row) - TEXT_ROW_KEYS)
        raise ExportError(f"text SFT row keys are wrong: missing {missing}, unknown {unknown}")
    images = row["images"]
    if not isinstance(images, list) or images:
        raise ExportError(f"a text SFT row must carry an empty images list, got {images!r}")
    messages = row["messages"]
    if not isinstance(messages, list) or len(messages) < 3:
        raise ExportError("a text SFT row needs a system turn, a user turn and an assistant turn")
    first = messages[0]
    if not isinstance(first, Mapping) or first.get("role") != SYSTEM_ROLE:
        raise ExportError("a text SFT row must open with one system turn")
    if not isinstance(first.get("content"), str) or not first["content"].strip():
        raise ExportError("a text SFT row's system turn must carry a non-empty string")
    for position, message in enumerate(messages[1:], start=1):
        where = f"text SFT row message[{position}]"
        if not isinstance(message, Mapping) or message.get("role") not in MESSAGE_ROLES:
            raise ExportError(f"{where}: expected a message mapping with role user or assistant")
        expected = "user" if position % 2 == 1 else "assistant"
        if message["role"] != expected:
            raise ExportError(f"{where}: role {message['role']!r} breaks alternation; expected {expected!r}")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ExportError(f"{where}: a text turn must carry a non-empty string")
    if messages[-1]["role"] != "assistant":
        raise ExportError("a text SFT row must end on a non-empty assistant turn")


# --- Selection ------------------------------------------------------------------------------------


def _select_rendered(train_qa: Sequence[QARecord], targets: SftTargets, skipped: Counter[str]) -> list[QARecord]:
    """The stratified rendered selection: reasoning-bearing, deduplicated, proportionally allocated."""
    candidates: list[QARecord] = []
    for record in train_qa:
        if record.domain is not Domain.RENDERED:
            continue
        if not (record.reasoning_th or "").strip():
            skipped["rendered_without_reasoning"] += 1
            continue
        candidates.append(record)
    deduplicated = _dedupe_questions(candidates, seed=targets.seed, skipped=skipped)
    selected, _allocation = _select_stratified(
        deduplicated,
        _rendered_stratum,
        min(targets.rendered_rows, len(deduplicated)),
        seed=targets.seed,
    )
    return selected


def _select_real(
    train_qa: Sequence[QARecord],
    image_index: Mapping[str, ImageRecord],
    targets: SftTargets,
    skipped: Counter[str],
) -> list[QARecord]:
    """Every include-all-type real row, then a direction fill stratified by band x image domain."""
    candidates: list[QARecord] = []
    for record in train_qa:
        if record.domain is Domain.RENDERED:
            continue
        if record.image_id not in image_index:
            skipped["qa_without_image_record"] += 1
            continue
        candidates.append(record)
    deduplicated = _dedupe_questions(candidates, seed=targets.seed, skipped=skipped)
    include_types = set(targets.real_include_all_types)
    ranked = sorted(deduplicated, key=lambda record: _rank_key(targets.seed, record.qa_id))
    included = [record for record in ranked if record.answer_symbolic.type.value in include_types]
    direction = [
        record
        for record in ranked
        if record.answer_symbolic.type is AnswerType.DIRECTION
        and record.answer_symbolic.type.value not in include_types
    ]
    target = min(targets.real_rows, len(included) + len(direction))
    if len(included) >= target:
        skipped["real_include_rows_beyond_target"] += len(included) - target
        return included[:target]
    need = target - len(included)
    stratum = _real_direction_stratum(image_index)
    fill, _allocation = _select_stratified(direction, stratum, need, seed=targets.seed)
    return included + fill


def _select_text(
    reasoning_rows: Sequence[dict[str, Any]],
    replay_rows: Sequence[dict[str, Any]],
    text_rows: int,
    skipped: Counter[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Allocate ``text_rows`` proportionally across the two curated files, in file order within each."""
    counts = {CURATED_REASONING: len(reasoning_rows), CURATED_REPLAY: len(replay_rows)}
    target = min(text_rows, len(reasoning_rows) + len(replay_rows))
    allocation = _proportional_allocation(counts, target)
    skipped["text_rows_beyond_target"] = len(reasoning_rows) + len(replay_rows) - target
    return (
        list(reasoning_rows[: allocation[CURATED_REASONING]]),
        list(replay_rows[: allocation[CURATED_REPLAY]]),
    )


def _dedupe_questions(
    records: Sequence[QARecord], *, seed: int, skipped: Counter[str]
) -> list[QARecord]:
    """One record per ``(image_id, question_th)`` in hash-rank order; a repeat is skipped and counted."""
    seen: set[tuple[str, str]] = set()
    kept: list[QARecord] = []
    for record in sorted(records, key=lambda item: _rank_key(seed, item.qa_id)):
        key = (record.image_id, record.question_th)
        if key in seen:
            skipped["duplicate_questions"] += 1
            continue
        seen.add(key)
        kept.append(record)
    return kept


def _select_stratified(
    records: Sequence[QARecord],
    stratum: Callable[[QARecord], str],
    target: int,
    *,
    seed: int,
) -> tuple[list[QARecord], dict[str, int]]:
    """Proportionally allocate ``target`` rows over strata, taking the hash-ranked head of each."""
    strata: dict[str, list[QARecord]] = {}
    for record in sorted(records, key=lambda item: _rank_key(seed, item.qa_id)):
        strata.setdefault(stratum(record), []).append(record)
    counts = {key: len(value) for key, value in strata.items()}
    allocation = _proportional_allocation(counts, min(target, len(records)))
    selected = [record for key in sorted(strata) for record in strata[key][: allocation[key]]]
    return selected, allocation


def _proportional_allocation(counts: Mapping[str, int], target: int) -> dict[str, int]:
    """Largest-remainder proportional allocation of ``target`` rows over the strata ``counts``.

    Every stratum's exact share is ``target * count / total``, so a share can never exceed its count
    when ``target < total``; floors plus largest-remainder rounding then sum to exactly ``target``.
    """
    keys = sorted(counts)
    total = sum(counts.values())
    if target >= total:
        return {key: counts[key] for key in keys}
    if target <= 0:
        return dict.fromkeys(keys, 0)
    shares = {key: target * counts[key] / total for key in keys}
    allocation = {key: min(counts[key], math.floor(shares[key])) for key in keys}
    remaining = target - sum(allocation.values())
    order = sorted(keys, key=lambda key: (-(shares[key] - math.floor(shares[key])), key))
    while remaining > 0:
        for key in order:
            if remaining == 0:
                break
            if allocation[key] < counts[key]:
                allocation[key] += 1
                remaining -= 1
    return allocation


def _rank_key(seed: int, qa_id: str) -> tuple[str, str]:
    """The deterministic per-question rank: a seed-salted SHA-256, with the id as the tie-break."""
    return hashlib.sha256(f"{seed}:{qa_id}".encode()).hexdigest(), qa_id


def _rendered_stratum(record: QARecord) -> str:
    """The rendered strata: answer type x task type x structural band."""
    return "|".join(
        (record.answer_symbolic.type.value, record.task_type.value, record.difficulty.band.value)
    )


def _real_direction_stratum(image_index: Mapping[str, ImageRecord]) -> Callable[[QARecord], str]:
    """The real direction strata: difficulty band x image domain."""

    def stratum(record: QARecord) -> str:
        return "|".join((record.difficulty.band.value, image_index[record.image_id].domain.value))

    return stratum


# --- Inputs ---------------------------------------------------------------------------------------


def _index_qa(qa: Sequence[QARecord]) -> dict[str, QARecord]:
    """Index QA records by id; a repeated id would make the row set ambiguous."""
    index: dict[str, QARecord] = {}
    for record in qa:
        if record.qa_id in index:
            raise CombinedSftError(f"the QA input repeats qa_id {record.qa_id}")
        index[record.qa_id] = record
    return index


def _load_curated(path: Path, label: str, system_prompt: str) -> tuple[list[dict[str, Any]], int, int]:
    """Validated text-only Halo rows in file order, plus the line count and the dropped-row count."""
    rows: list[dict[str, Any]] = []
    lines = 0
    dropped = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            lines += 1
            where = f"{path}:{line_number}"
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CombinedSftError(f"{where}: not valid JSON: {exc}") from exc
            try:
                rows.append(_text_row(payload, system_prompt, where=where))
            except ExportError:
                dropped += 1
    return rows, lines, dropped


def _text_row(payload: Any, system_prompt: str, *, where: str) -> dict[str, Any]:
    """Convert one curated conversation to a Halo text row, replacing any leading system turn."""
    if not isinstance(payload, Mapping):
        raise ExportError(f"{where}: a curated row must be a JSON object")
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ExportError(f"{where}: a curated row must hold a non-empty messages list")
    turns: list[dict[str, str]] = []
    for position, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise ExportError(f"{where}: message[{position}] is not a JSON object")
        role = message.get("role")
        content = message.get("content")
        if role not in MESSAGE_ROLES | {SYSTEM_ROLE}:
            raise ExportError(f"{where}: message[{position}] role {role!r} is not a chat role")
        if not isinstance(content, str) or not content.strip():
            raise ExportError(f"{where}: message[{position}] content must be a non-empty string")
        turns.append({"role": role, "content": content})
    if turns[0]["role"] == SYSTEM_ROLE:
        turns = turns[1:]
    if any(turn["role"] == SYSTEM_ROLE for turn in turns):
        raise ExportError(f"{where}: only the leading turn may be a system turn")
    row = {"messages": [{"role": SYSTEM_ROLE, "content": system_prompt}, *turns], "images": []}
    validate_text_sft_row(row)
    return row


def _require_prompt(system_prompt: Any) -> str:
    """The combined system prompt: a non-empty string the builder hashes into the manifest."""
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise CombinedSftError("system_prompt must be a non-empty string")
    return system_prompt


def _require_prompt_version(prompt_version: Any) -> str:
    """The prompt revision recorded beside the prompt hash; a non-empty identifier."""
    if not isinstance(prompt_version, str) or not prompt_version.strip():
        raise CombinedSftError("prompt_version must be a non-empty string")
    return prompt_version


def _require_file(path: str | Path, label: str) -> Path:
    """A curated input file that exists; an absent path names the label."""
    target = Path(path).expanduser()
    if not target.is_file():
        raise CombinedSftError(f"the {label} file {target} does not exist")
    return target


# --- Manifest -------------------------------------------------------------------------------------


def _validate_row(row: Any) -> None:
    """Validate one row by its kind: a provenance-carrying image row or a text-only conversation row."""
    if not isinstance(row, Mapping):
        raise ExportError(f"an SFT row must be a mapping, got {type(row).__name__}")
    if "qa_id" in row:
        validate_halo_sft_row(row, answer_format=DEFAULT_ANSWER_FORMAT, check_image_paths=True)
        return
    validate_text_sft_row(row)


def _payload_entry(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The sealed JSONL payload description: exact row count, byte size and SHA-256."""
    digest = hashlib.sha256()
    size = 0
    for row in rows:
        payload = json_line(dict(row)).encode("utf-8")
        digest.update(payload)
        size += len(payload)
    return {"rows": len(rows), "bytes": size, "sha256": digest.hexdigest()}


def _realized_counts(
    rendered: Sequence[QARecord],
    real: Sequence[QARecord],
    text_reasoning: Sequence[Mapping[str, Any]],
    text_replay: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """The realized mix by source, answer type, task type and structural band."""
    image_qa = [*rendered, *real]
    by_source = {
        SOURCE_RENDERED: len(rendered),
        SOURCE_REAL: len(real),
        SOURCE_TEXT_REASONING: len(text_reasoning),
        SOURCE_TEXT_REPLAY: len(text_replay),
    }
    return {
        "rows": len(image_qa) + len(text_reasoning) + len(text_replay),
        "image_rows": len(image_qa),
        "text_rows": len(text_reasoning) + len(text_replay),
        "by_source": by_source,
        "by_answer_type": _counted(record.answer_symbolic.type.value for record in image_qa),
        "by_task_type": _counted(record.task_type.value for record in image_qa),
        "by_band": _counted(record.difficulty.band.value for record in image_qa),
    }


def _counted(values: Iterable[str]) -> dict[str, int]:
    """A category count as a key-sorted mapping, so two builds compare equal."""
    return dict(sorted(Counter(values).items()))


def _sampling_description(targets: SftTargets) -> dict[str, Any]:
    """The sealed description of how each source was sampled and in what order the rows are mixed."""
    return {
        "rank": 'sha256(f"{seed}:{qa_id}") ascending, qa_id as tie-break',
        "deduplication": "one row per (image_id, question_th); the highest-ranked duplicate is kept",
        "rendered_strata": "answer_type x task_type x structural difficulty band, proportional",
        "real_include_all_types": list(targets.real_include_all_types),
        "real_fill_strata": "direction rows over difficulty band x image domain, proportional",
        "text_allocation": "proportional across the two curated files, first rows in file order",
        "mix_order": "image rows by qa_id, then reasoned text rows, then replay rows; no shuffle",
    }


def _notes() -> list[str]:
    """The facts a reader of the manifest needs to interpret the mix correctly."""
    return [
        "Rendered image rows carry the Thai reasoning trace their 3D generation produced, so the "
        "assistant target is 'คำอธิบาย: ...' followed by the delimited answer block.",
        "Real image rows are answer-only: the frozen real train records carry no reasoning trace and "
        "none is fabricated, so the assistant target is the answer block alone.",
        "Text rows are the curated Thai reasoning and instruction-replay conversations, text-only "
        "(images: []), each opened with the combined system prompt.",
        "Row order is deterministic: image rows sorted by qa_id, then text rows in curated-file order; "
        "nothing is shuffled, so two builds over the same inputs are byte-identical.",
        "Text rows are capped by the curated files (621 reasoning + 498 replay at the known revision); "
        "a larger text_rows target realises the full curated set and the shortfall above it.",
        "The realized answer-type, task-type and band counts cover the image rows; the text rows carry "
        "no answer or task type, so they appear under by_source only.",
        "No timestamp, host name or network read is recorded, so the manifest seals the selection "
        "alone and can be compared across hosts.",
    ]


# --- Files ----------------------------------------------------------------------------------------


def _sha256_text(text: str) -> str:
    """SHA-256 of a UTF-8 string, used for the prompt hash."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    """SHA-256 of a file, streamed so a large record table never has to fit in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _input_entry(path: Path, *, rows: int) -> dict[str, Any]:
    """One manifest input entry: the path, row count, byte size and SHA-256."""
    return {
        "path": str(path),
        "rows": rows,
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
    }
