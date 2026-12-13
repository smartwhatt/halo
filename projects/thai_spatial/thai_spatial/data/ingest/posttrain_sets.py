"""Deterministic post-training sets built from the recovered frozen records.

Builds the frozen artifacts the Halo runs consume: the 3,000-row SFT-VLM training sample, the fixed
500-question stratified validation set, the 1,500-question RL calibration pool with its documented
main-pool selection hook, and the mixed file that adds the curated Thai reasoning and replay rows. Every
set is stratified through `frozen_selection` and sealed with a manifest naming its dataset revision,
config hash, seed, code revision and exact question and image ids.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from thai_spatial.config import canonical_json
from thai_spatial.data.export.frozen_selection import (
    allocate_proportional,
    count_strata,
    select_stratified,
    stratum_label,
)
from thai_spatial.data.export.halo_offline_grpo import (
    OFFLINE_GRPO_CONVERSATION_FIELD,
    OFFLINE_GRPO_IMAGES_FIELD,
    build_offline_grpo_rows,
    write_halo_offline_grpo_jsonl,
)
from thai_spatial.data.export.halo_rows import (
    DEFAULT_ANSWER_CLOSE,
    DEFAULT_ANSWER_OPEN,
    SYSTEM_ROLE,
    index_images,
)
from thai_spatial.data.export.halo_sft import build_sft_rows, json_line, write_halo_sft_jsonl
from thai_spatial.schemas import AnswerType, ImageRecord, QARecord, write_jsonl

from .errors import IngestError
from .manifests import code_revision, file_entry, output_entries, write_manifest

#: The manifest format every post-training artifact carries.
MANIFEST_VERSION = 1

#: What the Halo side can assume about the mixed file; sealed in the manifests for the training runs.
HALO_COMPATIBILITY = {
    "mixed_batches": "supported: an image row carries one bare placeholder filled from images, a text-only "
    "row carries images: [] and no placeholder, and one Arrow schema covers both",
    "collator": "every row goes through Halo's VLM collator (the project validates text rows for it)",
    "image_paths": "absolute in the SFT rows Halo reads; data-root-relative inside ImageRecord.storage_path",
}

#: Why a curated text row cannot be trained: its content string is itself JSON, so Halo's Json column
#: decodes it to a dict/list and the message row map refuses it.
CONTENT_DECODES_AS_JSON = "content_decodes_as_json"

#: How a fill-type question is stratified: its structural band crossed with the image's domain.
FILL_STRATA = ("band", "domain")

#: How the RL calibration pool is stratified: answer type crossed with band and image domain.
POOL_STRATA = ("answer_type", "band", "domain")

#: The documented rule for the not-yet-frozen 1,000-question main RL pool.
MAIN_POOL_RULE = (
    "after the calibration rollouts, rank the pool by |empirical success rate - 0.5| ascending "
    "(questions with learning signal) and take the first main_rows; ties break on sha256(seed + qa_id)"
)

#: A frozen set name becomes a path segment, so it may only hold file-name characters.
SET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")

#: The uniform completion count Halo's offline image-GRPO recipe requires per group.
GRPO_GROUP_SIZE = 8

#: The offline-GRPO JSONL the Halo recipe reads, relative to the export root.
GRPO_OUTPUT = "rl/offline_grpo/train.jsonl"

#: The Halo recipe that consumes the offline-GRPO groups built here.
GRPO_RECIPE = "configs/rl/offline_grpo-qwen3.5-4b.yaml"

#: Thai yes/no question endings; a label-answer question ending on one cannot be answered with a label.
YESNO_LABEL_MARKERS = ("หรือไม่", "ไหม", "หรือเปล่า", "ใช่หรือไม่")

#: The deterministic exclusion rule that turns those ill-posed rows out of every training/eval set.
YESNO_LABEL_RULE = "yesno_label_question"

#: Anchored at the question's end so an ordinary label question naming "ผ้าไหม" (silk) is not matched.
YESNO_LABEL_RE = re.compile(
    "(?:" + "|".join(re.escape(marker) for marker in YESNO_LABEL_MARKERS) + r")\s*[?？]?\s*$"
)


@dataclass(frozen=True, kw_only=True)
class PosttrainTargets:
    """The frozen sizes and deliberate answer-type mixes of every post-training set."""

    seed: int
    sft_rows: int
    sft_include_all_types: tuple[str, ...]
    sft_fill_type: str
    eval_name: str
    eval_rows: int
    eval_include_all_types: tuple[str, ...]
    eval_fill_type: str
    rl_pool_rows: int
    rl_main_rows: int
    exclude_yesno_label: bool = False

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> PosttrainTargets:
        """Build the targets from the YAML `posttrain` section, refusing unknown or missing keys."""
        known = set(cls.__dataclass_fields__)
        unknown_sections = sorted(set(mapping) - {"seed", "exclude_yesno_label", "sft", "eval", "rl_pool"})
        if unknown_sections:
            raise IngestError(f"posttrain config has unknown key(s) {unknown_sections}")
        flat: dict[str, Any] = {
            "seed": mapping.get("seed"),
            "exclude_yesno_label": mapping.get("exclude_yesno_label", False),
        }
        for section in ("sft", "eval", "rl_pool"):
            value = mapping.get(section)
            if not isinstance(value, Mapping):
                raise IngestError(f"posttrain config must hold a '{section}' mapping")
            for key, item in value.items():
                field = f"{section}_{key}"
                flat["rl_main_rows" if field == "rl_pool_main_rows" else field] = item
        unknown = sorted(set(flat) - known)
        if unknown:
            raise IngestError(f"posttrain config has unknown key(s) {unknown}")
        missing = sorted(known - set(flat))
        if missing:
            raise IngestError(f"posttrain config is missing key(s) {missing}")
        for name in ("sft_include_all_types", "eval_include_all_types"):
            flat[name] = tuple(flat[name])
        targets = cls(**flat)
        targets.validate()
        return targets

    def validate(self) -> None:
        """Refuse a target set whose sizes, type mixes or names cannot describe a frozen set."""
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise IngestError("posttrain seed must be a non-negative integer")
        for name in ("sft_rows", "eval_rows", "rl_pool_rows", "rl_main_rows"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise IngestError(f"posttrain {name} must be a positive integer")
        if self.rl_main_rows > self.rl_pool_rows:
            raise IngestError("the main RL pool cannot hold more rows than the calibration pool")
        if not isinstance(self.exclude_yesno_label, bool):
            raise IngestError("posttrain exclude_yesno_label must be a boolean")
        known_types = {answer_type.value for answer_type in AnswerType}
        for name in ("sft_include_all_types", "eval_include_all_types"):
            types = getattr(self, name)
            if not types or len(set(types)) != len(types):
                raise IngestError(f"posttrain {name} must name distinct answer types")
            for answer_type in types:
                if answer_type not in known_types:
                    raise IngestError(f"posttrain {name} names unknown answer type {answer_type!r}")
        for name in ("sft_fill_type", "eval_fill_type"):
            answer_type = getattr(self, name)
            if answer_type not in known_types:
                raise IngestError(f"posttrain {name} names unknown answer type {answer_type!r}")
            all_types = self.sft_include_all_types if name == "sft_fill_type" else self.eval_include_all_types
            if answer_type in all_types:
                raise IngestError(f"posttrain {name} repeats an include-all type, so rows would be double counted")
        if not SET_NAME_RE.fullmatch(self.eval_name):
            raise IngestError(f"posttrain eval name {self.eval_name!r} must hold only lowercase file-name characters")

    def to_mapping(self) -> dict[str, Any]:
        """The targets as JSON-safe primitives, for the preparation manifests."""
        return {
            "seed": self.seed,
            "exclude_yesno_label": self.exclude_yesno_label,
            "sft": {
                "rows": self.sft_rows,
                "include_all_types": list(self.sft_include_all_types),
                "fill_type": self.sft_fill_type,
            },
            "eval": {
                "name": self.eval_name,
                "rows": self.eval_rows,
                "include_all_types": list(self.eval_include_all_types),
                "fill_type": self.eval_fill_type,
            },
            "rl_pool": {"rows": self.rl_pool_rows, "main_rows": self.rl_main_rows},
        }


@dataclass(frozen=True, kw_only=True)
class GrpoInputs:
    """The calibration rollouts one offline-GRPO export joins, and where its Halo JSONL is written."""

    completions: Path
    rewards: Path
    qa_selection: Path
    out: Path


@dataclass
class CuratedText:
    """The readable rows of one curated source and the rows dropped with their rejection reasons."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    rejected: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class SelectedSet:
    """One stratified selection plus the type mix and strata an audit of it needs."""

    qa: list[QARecord]
    requested_by_type: dict[str, int]
    actual_by_type: dict[str, int]
    strata: dict[str, int]
    fill_strata: dict[str, int]

    @property
    def targets_met(self) -> bool:
        """Whether every requested row and type target was reachable in the candidate pool."""
        return self.requested_by_type == self.actual_by_type


def select_answer_set(
    qa: Sequence[QARecord],
    *,
    split: str,
    rows: int,
    include_all_types: Sequence[str],
    fill_type: str,
    seed: int,
) -> SelectedSet:
    """Select ``rows`` questions of ``split``: every requested rare type, then a stratified fill.

    The rare types are taken whole, so their target is "all available"; the remainder is filled from
    ``fill_type`` questions in proportion to their band-by-domain strata, with every non-empty stratum
    represented. A fill type that cannot reach the remainder is reported as a shortfall in the actual
    counts instead of being padded with another type.
    """
    candidates = [record for record in qa if record.split == split]
    if not candidates:
        raise IngestError(f"the {split} split holds no questions, so the {rows}-row sample cannot exist")
    by_type: dict[str, list[QARecord]] = {}
    for record in candidates:
        by_type.setdefault(record.answer_symbolic.type.value, []).append(record)
    selected: list[QARecord] = []
    requested_by_type: dict[str, int] = {}
    for answer_type in include_all_types:
        available = by_type.get(answer_type, [])
        requested_by_type[answer_type] = len(available)
        selected.extend(available)
    remainder = rows - len(selected)
    if remainder < 0:
        raise IngestError(
            f"the {rows}-row sample cannot hold all {len(selected)} rare-type questions; raise the row target"
        )
    fill_candidates = sorted(by_type.get(fill_type, []), key=lambda record: record.qa_id)
    requested_by_type[fill_type] = remainder
    fill_selected: list[QARecord] = []
    if remainder > 0:
        if not fill_candidates:
            raise IngestError(f"the {split} split holds no {fill_type} questions to fill the sample")
        if remainder >= len(fill_candidates):
            fill_selected = list(fill_candidates)
        else:
            counts = count_strata(fill_candidates, _fill_stratum)
            allocation = allocate_proportional(counts, remainder, minimum_one=True)
            fill_selected = select_stratified(
                fill_candidates,
                stratum=_fill_stratum,
                allocation=allocation,
                seed=seed,
                key=lambda record: record.qa_id,
            )
    selected.extend(fill_selected)
    selected.sort(key=lambda record: record.qa_id)
    actual_by_type = dict(sorted(Counter(record.answer_symbolic.type.value for record in selected).items()))
    return SelectedSet(
        qa=selected,
        requested_by_type={name: count for name, count in sorted(requested_by_type.items()) if count > 0},
        actual_by_type=actual_by_type,
        strata=dict(sorted(Counter(_stratum(record, POOL_STRATA) for record in selected).items())),
        fill_strata=dict(sorted(Counter(_fill_stratum(record) for record in fill_selected).items())),
    )


def select_pool_set(qa: Sequence[QARecord], *, split: str, rows: int, seed: int) -> SelectedSet:
    """Select the RL calibration pool: ``rows`` questions spread over type, band and domain.

    The allocation is proportional to the candidate strata with every non-empty stratum represented,
    so rare answer types and difficulty bands are present instead of rounded away; a short pool is a
    configuration error, not a reason to lower the target silently.
    """
    candidates = [record for record in qa if record.split == split]
    if len(candidates) < rows:
        raise IngestError(f"the {split} split holds {len(candidates)} questions, fewer than the {rows}-row pool")
    counts = count_strata(candidates, lambda record: _stratum(record, POOL_STRATA))
    allocation = allocate_proportional(counts, rows, minimum_one=True)
    selected = select_stratified(
        candidates,
        stratum=lambda record: _stratum(record, POOL_STRATA),
        allocation=allocation,
        seed=seed,
        key=lambda record: record.qa_id,
    )
    actual = dict(sorted(Counter(record.answer_symbolic.type.value for record in selected).items()))
    return SelectedSet(
        qa=selected,
        requested_by_type=actual,
        actual_by_type=actual,
        strata=dict(sorted(Counter(_stratum(record, POOL_STRATA) for record in selected).items())),
        fill_strata={},
    )


def natural_type_weights(population: Sequence[QARecord], sample: Sequence[QARecord]) -> dict[str, dict[str, Any]]:
    """Per-answer-type reweighting factors that turn a stratified sample back into the population mix.

    A sampled row of type t counts ``weight`` times when accuracy is averaged, so the reweighted
    accuracy estimates the split's natural accuracy instead of the deliberately balanced sample's.
    """
    if not population or not sample:
        raise IngestError("natural type weights need a non-empty population and sample")
    population_counts = Counter(record.answer_symbolic.type.value for record in population)
    sample_counts = Counter(record.answer_symbolic.type.value for record in sample)
    weights: dict[str, dict[str, Any]] = {}
    for answer_type in sorted(set(population_counts) | set(sample_counts)):
        population_share = population_counts.get(answer_type, 0) / len(population)
        sample_share = sample_counts.get(answer_type, 0) / len(sample)
        weights[answer_type] = {
            "population": population_counts.get(answer_type, 0),
            "population_share": round(population_share, 6),
            "sample": sample_counts.get(answer_type, 0),
            "sample_share": round(sample_share, 6),
            "weight": round(population_share / sample_share, 6) if sample_share else 0.0,
        }
    return weights


class TextRowRejection(IngestError):
    """A curated text row Halo cannot render, carrying the machine-readable rejection reason.

    A content string that is itself JSON would be decoded by Halo's `Json(decode=True)` messages column
    into a dict or list, which the message row map refuses; the row is dropped and counted, never trained.
    """

    def __init__(self, reason: str, detail: str) -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}")


def _decodes_as_json_value(text: str) -> bool:
    """Whether a content string is itself valid JSON for a non-string value (a dict, list or scalar)."""
    stripped = text.strip()
    if not stripped:
        return False
    try:
        decoded = json.loads(stripped)
    except json.JSONDecodeError:
        return False
    return not isinstance(decoded, str)


def validate_text_sft_row(row: Any, *, require_answer_block: bool, where: str) -> list[dict[str, str]]:
    """The normalized messages of one text-only Halo SFT row, or `IngestError` naming the defect."""
    if not isinstance(row, Mapping):
        raise IngestError(f"{where}: a text SFT row must be a mapping, got {type(row).__name__}")
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise IngestError(f"{where}: a text SFT row needs a messages list of at least two turns")
    normalized: list[dict[str, str]] = []
    for position, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise IngestError(f"{where}.messages[{position}]: a turn must be a mapping")
        role, content = message.get("role"), message.get("content")
        expected = "user" if position % 2 == 0 else "assistant"
        if role != expected:
            raise IngestError(f"{where}.messages[{position}]: role {role!r} breaks alternation, expected {expected!r}")
        if not isinstance(content, str) or not content.strip():
            raise IngestError(f"{where}.messages[{position}]: content must be a non-empty string")
        if _decodes_as_json_value(content):
            raise TextRowRejection(
                CONTENT_DECODES_AS_JSON,
                f"{where}.messages[{position}]: the {role} content decodes as JSON, which Halo's messages "
                "column would turn into a dict/list; wrap such structured answers as plain Thai text",
            )
        normalized.append({"role": role, "content": content})
    if normalized[0]["role"] != "user" or normalized[-1]["role"] != "assistant":
        raise IngestError(f"{where}: the conversation must start with a user turn and end with an assistant turn")
    assistant = normalized[-1]["content"]
    if require_answer_block:
        opens, closes = assistant.count(DEFAULT_ANSWER_OPEN), assistant.count(DEFAULT_ANSWER_CLOSE)
        if opens != 1 or closes != 1:
            raise IngestError(
                f"{where}: the final assistant turn must carry exactly one "
                f"{DEFAULT_ANSWER_OPEN}...{DEFAULT_ANSWER_CLOSE} block, found {opens} open and {closes} close tags"
            )
        if not assistant.rstrip().endswith(DEFAULT_ANSWER_CLOSE):
            raise IngestError(f"{where}: the final assistant turn must end on {DEFAULT_ANSWER_CLOSE}")
    return normalized


def is_ill_posed_label(record: QARecord) -> bool:
    """Whether a label-answer question ends as a yes/no question, which the object label cannot answer."""
    return record.answer_symbolic.type.value == "label" and bool(YESNO_LABEL_RE.search(record.question_th))


def read_text_sft_rows(path: str | Path, *, source: str) -> CuratedText:
    """Read one curated text SFT JSONL file into canonical rows, counting the rows Halo cannot render.

    A row rejected for `content_decodes_as_json` is dropped and counted; every other defect raises,
    because a broken conversation is a curation bug rather than a known limitation of the frozen data.
    """
    target = Path(path)
    if not target.is_file():
        raise IngestError(f"the {source} input {target} does not exist")
    curated = CuratedText()
    seen: set[str] = set()
    require_answer_block = source == "thai_reasoning"
    with target.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise IngestError(f"{target}:{line_number}: not valid JSON: {exc}") from exc
            try:
                messages = validate_text_sft_row(
                    raw, require_answer_block=require_answer_block, where=f"{target}:{line_number}"
                )
            except TextRowRejection as rejected:
                curated.rejected.setdefault(rejected.reason, []).append(f"{target}:{line_number}")
                continue
            row = {"messages": messages}
            row_id = _text_row_id(row)
            if row_id in seen:
                raise IngestError(f"{target}:{line_number}: the row repeats an earlier {source} row ({row_id})")
            seen.add(row_id)
            curated.rows.append({"row_id": row_id, "messages": messages})
    return curated


def build_posttrain_sets(
    images: Sequence[ImageRecord],
    qa: Sequence[QARecord],
    *,
    data_root: str | Path,
    export_dir: str | Path,
    targets: PosttrainTargets,
    dataset: Mapping[str, Any],
    config_hash: str,
    system_prompt: str,
    prompt_version: str,
    prompt_source: str,
    thai_reasoning: str | Path | None = None,
    thai_replay: str | Path | None = None,
    grpo: GrpoInputs | None = None,
) -> dict[str, Any]:
    """Build and seal every post-training artifact under ``export_dir``; returns the run summary.

    Refuses a selection that would leak a near-duplicate group between train and the validation set,
    or put a test-split question into either. Every emitted conversation opens with ``system_prompt``,
    the instruction the evaluation and rollout server send, and its hash is sealed in each manifest. An
    optional missing Thai input only drops that component from the mixed file and is recorded as absent;
    ``grpo`` additionally joins one calibration rollout set into Halo offline-GRPO image groups.
    """
    root = Path(data_root).expanduser().resolve()
    export = Path(export_dir).expanduser().resolve()
    _require_system_prompt(system_prompt, prompt_version, prompt_source)
    usable_qa, exclusion = _exclude_ill_posed(qa, enabled=targets.exclude_yesno_label)
    image_by_id = index_images(list(images))
    header = _manifest_header(
        dataset,
        config_hash=config_hash,
        seed=targets.seed,
        code=code_revision(),
        system_prompt=system_prompt,
        prompt_version=prompt_version,
        prompt_source=prompt_source,
    )
    written: dict[str, dict[str, Any]] = {}

    sft_set = select_answer_set(
        usable_qa,
        split="train",
        rows=targets.sft_rows,
        include_all_types=targets.sft_include_all_types,
        fill_type=targets.sft_fill_type,
        seed=targets.seed,
    )
    eval_set = select_answer_set(
        usable_qa,
        split="val",
        rows=targets.eval_rows,
        include_all_types=targets.eval_include_all_types,
        fill_type=targets.eval_fill_type,
        seed=targets.seed,
    )
    _require_split_isolation(usable_qa, sft_set.qa, eval_set.qa, image_by_id)

    sft_rows = build_sft_rows(
        [image_by_id[image_id] for image_id in sorted({record.image_id for record in sft_set.qa})],
        sft_set.qa,
        data_root=root,
        splits=frozenset({"train"}),
        system_prompt=system_prompt,
    )
    if len(sft_rows) != targets.sft_rows:
        raise IngestError(
            f"the SFT sample holds {len(sft_rows)} rows, not the requested {targets.sft_rows}; the rare-type "
            f"mix {sft_set.actual_by_type} cannot reach the target without padding"
        )
    written["sft/train.jsonl"] = _write_sft(export / "sft" / "train.jsonl", sft_rows)
    write_manifest(
        export / "sft" / "train.manifest.json",
        {
            **header,
            "output": {"path": "sft/train.jsonl", **written["sft/train.jsonl"]},
            "selection": _selection_block("train", sft_set),
            "strata": {"answer_type_band_domain": sft_set.strata, "fill_band_domain": sft_set.fill_strata},
            "exclusion": _exclusion_block(exclusion, "train", enabled=targets.exclude_yesno_label),
            "qa_ids": [record.qa_id for record in sft_set.qa],
            "image_ids": sorted({record.image_id for record in sft_set.qa}),
        },
    )

    eval_set_dir = export / "eval" / targets.eval_name
    evaluation_qa = list(eval_set.qa)
    val_population = [record for record in usable_qa if record.split == "val"]
    written[f"eval/{targets.eval_name}/qa.jsonl"] = _write_jsonl_entries(eval_set_dir / "qa.jsonl", evaluation_qa)
    referenced_images = [image_by_id[image_id] for image_id in sorted({r.image_id for r in evaluation_qa})]
    written[f"eval/{targets.eval_name}/images.jsonl"] = _write_jsonl_entries(
        eval_set_dir / "images.jsonl", referenced_images
    )
    write_manifest(
        eval_set_dir / "manifest.json",
        {
            **header,
            "name": targets.eval_name,
            "outputs": {
                "qa": {"path": f"eval/{targets.eval_name}/qa.jsonl", **written[f"eval/{targets.eval_name}/qa.jsonl"]},
                "images": {
                    "path": f"eval/{targets.eval_name}/images.jsonl",
                    **written[f"eval/{targets.eval_name}/images.jsonl"],
                },
            },
            "selection": _selection_block("val", eval_set),
            "strata": {"answer_type_band_domain": eval_set.strata, "fill_band_domain": eval_set.fill_strata},
            "natural_type_weights": natural_type_weights(val_population, evaluation_qa),
            "population": {
                "split": "val",
                "qa": len(val_population),
                "by_type": dict(sorted(Counter(r.answer_symbolic.type.value for r in val_population).items())),
                "excluded": _exclusion_block(exclusion, "val", enabled=targets.exclude_yesno_label),
            },
            "exclusion": _exclusion_block(exclusion, "val", enabled=targets.exclude_yesno_label),
            "qa_ids": [record.qa_id for record in evaluation_qa],
            "image_ids": [image.image_id for image in referenced_images],
        },
    )

    pool_set = select_pool_set(usable_qa, split="train", rows=targets.rl_pool_rows, seed=targets.seed)
    pool_name = f"pool_{targets.rl_pool_rows}"
    written[f"rl/{pool_name}.jsonl"] = _write_jsonl_entries(export / "rl" / f"{pool_name}.jsonl", list(pool_set.qa))
    write_manifest(
        export / "rl" / f"{pool_name}.manifest.json",
        {
            **header,
            "output": {"path": f"rl/{pool_name}.jsonl", **written[f"rl/{pool_name}.jsonl"]},
            "selection": {
                "split": "train",
                "strata": pool_set.strata,
                "rule": "proportional allocation over answer-type/band/domain strata with every non-empty "
                "stratum represented, ranked by sha256(seed + qa_id)",
            },
            "ordering": "qa_id ascending",
            "exclusion": _exclusion_block(exclusion, "train", enabled=targets.exclude_yesno_label),
            "qa_ids": [record.qa_id for record in pool_set.qa],
            "image_ids": sorted({record.image_id for record in pool_set.qa}),
            "main_pool": {
                "status": "not_frozen",
                "rows": targets.rl_main_rows,
                "rule": MAIN_POOL_RULE,
                "hook": "thai_spatial.data.export.frozen_selection.select_main_pool",
                "input": "one empirical success rate per pool qa_id, measured by calibration rollouts",
            },
        },
    )

    mixed = _build_mixed(
        export,
        header=header,
        image_rows=sft_rows,
        train_entry=written["sft/train.jsonl"],
        system_prompt=system_prompt,
        exclusion=_exclusion_block(exclusion, "train", enabled=targets.exclude_yesno_label),
        thai_reasoning=thai_reasoning,
        thai_replay=thai_replay,
    )
    written["sft/mixed_train.jsonl"] = mixed["output"]
    manifest_paths = [
        "sft/train.manifest.json",
        f"eval/{targets.eval_name}/manifest.json",
        f"rl/{pool_name}.manifest.json",
        "sft/mixed_train.manifest.json",
    ]
    thai_text = mixed["thai_text"]
    if thai_text is not None:
        written["sft/thai_text_train.jsonl"] = thai_text["output"]
        manifest_paths.append(thai_text["relative_manifest"])
    grpo_summary: dict[str, Any] | None = None
    if grpo is not None:
        grpo_summary = build_offline_grpo_set(
            images,
            qa,
            export_dir=export,
            inputs=grpo,
            data_root=root,
            dataset=dataset,
            config_hash=config_hash,
            seed=targets.seed,
            system_prompt=system_prompt,
            prompt_version=prompt_version,
            prompt_source=prompt_source,
        )
        if not Path(grpo_summary["relative_output"]).is_absolute():
            written[grpo_summary["relative_output"]] = grpo_summary["output"]
            manifest_paths.append(grpo_summary["relative_manifest"])
    write_manifest(
        export / "manifests" / "prepare_manifest.json",
        {
            **header,
            "targets": targets.to_mapping(),
            "artifacts": output_entries(export, [*sorted(written), *manifest_paths]),
            "counts": {
                "sft_train": len(sft_rows),
                "eval": len(evaluation_qa),
                "rl_pool": len(pool_set.qa),
                "mixed_train": mixed["rows"],
                "thai_text_train": thai_text["rows"] if thai_text is not None else 0,
                "offline_grpo": grpo_summary["rows"] if grpo_summary is not None else 0,
            },
            "mixed_sources": mixed["sources"],
            "system_prompt": header["system_prompt"],
            "exclusion": {
                "rule": YESNO_LABEL_RULE,
                "regex": YESNO_LABEL_RE.pattern,
                "applied": targets.exclude_yesno_label,
                "by_split": exclusion["counts_by_split"],
            },
            "halo_inputs": _halo_inputs(export, targets),
            "halo_compatibility": HALO_COMPATIBILITY,
        },
    )
    return {
        "export_dir": str(export),
        "paths": _halo_inputs(export, targets),
        "system_prompt": header["system_prompt"],
        "halo_compatibility": HALO_COMPATIBILITY,
        "counts": {
            "sft_train": len(sft_rows),
            "sft_train_by_type": sft_set.actual_by_type,
            "eval": len(evaluation_qa),
            "eval_by_type": eval_set.actual_by_type,
            "rl_pool": len(pool_set.qa),
            "rl_pool_by_type": pool_set.actual_by_type,
            "mixed_train": mixed["rows"],
            "thai_text_train": thai_text["rows"] if thai_text is not None else 0,
            "offline_grpo": grpo_summary["rows"] if grpo_summary is not None else 0,
        },
        "targets_met": {"sft": sft_set.targets_met, "eval": eval_set.targets_met},
        "thai_text": thai_text,
        "exclusion": {
            "rule": YESNO_LABEL_RULE,
            "regex": YESNO_LABEL_RE.pattern,
            "applied": targets.exclude_yesno_label,
            "by_split": exclusion["counts_by_split"],
        },
        "offline_grpo": grpo_summary,
        "manifests": ["manifests/prepare_manifest.json", *manifest_paths],
    }


def _build_mixed(
    export: Path,
    *,
    header: Mapping[str, Any],
    image_rows: list[dict[str, Any]],
    train_entry: Mapping[str, Any],
    system_prompt: str,
    exclusion: Mapping[str, Any],
    thai_reasoning: str | Path | None,
    thai_replay: str | Path | None,
) -> dict[str, Any]:
    """Write the mixed file: the SFT image rows, then each present curated Thai text source.

    Every row opens with the system instruction; image rows carry ``images`` with one absolute path,
    text-only rows carry ``images: []`` and no placeholder, so one Arrow schema covers both and Halo's
    VLM collator renders a batch that mixes them.
    """
    sources: dict[str, dict[str, Any]] = {
        "image_sft": {
            "present": True,
            "source": "sft/train.jsonl",
            "sha256": train_entry["sha256"],
            "count": len(image_rows),
            "qa_ids": [row["qa_id"] for row in image_rows],
            "image_ids": sorted({row["image_id"] for row in image_rows}),
        }
    }
    rows: list[dict[str, Any]] = [dict(row) for row in image_rows]
    curated: list[dict[str, Any]] = []
    for source, path in (("thai_reasoning", thai_reasoning), ("thai_replay", thai_replay)):
        if path is None:
            sources[source] = {"present": False, "count": 0, "row_ids": []}
            continue
        text = read_text_sft_rows(path, source=source)
        sources[source] = {
            "present": True,
            "path": str(Path(path)),
            "sha256": file_entry(path)["sha256"],
            "count": len(text.rows),
            "row_ids": [row["row_id"] for row in text.rows],
            "rejected": {reason: len(where) for reason, where in text.rejected.items()},
        }
        curated.extend(
            {"messages": [{"role": SYSTEM_ROLE, "content": system_prompt}, *row["messages"]], "images": []}
            for row in text.rows
        )
    rows.extend(curated)
    seen: set[str] = set()
    for row in rows:
        row_id = _text_row_id(row)
        if row_id in seen:
            raise IngestError(f"the mixed training file would repeat row {row_id}; deduplicate the sources")
        seen.add(row_id)
    target = export / "sft" / "mixed_train.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json_line(row))
    entry = _write_entry(target)
    write_manifest(
        export / "sft" / "mixed_train.manifest.json",
        {
            **header,
            "output": {"path": "sft/mixed_train.jsonl", **entry},
            "sources": sources,
            "rows": len(rows),
            "by_source": {name: source["count"] for name, source in sources.items()},
            "exclusion": dict(exclusion),
            "thai_text_train": {
                "path": "sft/thai_text_train.jsonl",
                "present": bool(curated),
                "rows": len(curated),
            },
            "halo_compatibility": HALO_COMPATIBILITY,
        },
    )
    thai_text = _write_thai_text_arm(
        export,
        header=header,
        rows=curated,
        sources=sources,
    )
    return {
        "output": entry,
        "rows": len(rows),
        "sources": {name: source["count"] for name, source in sources.items()},
        "thai_text": thai_text,
    }


def _write_thai_text_arm(
    export: Path,
    *,
    header: Mapping[str, Any],
    rows: list[dict[str, Any]],
    sources: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Write the text-only Thai arm (curated reasoning + replay) its own file and manifest, or None."""
    if not rows:
        return None
    target = export / "sft" / "thai_text_train.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json_line(row))
    entry = _write_entry(target)
    manifest_path = target.with_name(f"{target.stem}.manifest.json")
    manifest = {
        **header,
        "output": {"path": "sft/thai_text_train.jsonl", **entry},
        "rows": len(rows),
        "sources": {
            name: {
                "present": source["present"],
                "path": source.get("path"),
                "sha256": source.get("sha256"),
                "rows": source["count"],
                "row_ids": source["row_ids"],
                "rejected": dict(source.get("rejected") or {}),
            }
            for name, source in sources.items()
            if name != "image_sft"
        },
        "frozen_qa_exclusion": {
            "applied": False,
            "reason": "curated Thai rows are not frozen label-answer questions",
        },
        "halo_compatibility": HALO_COMPATIBILITY,
    }
    write_manifest(manifest_path, manifest)
    return {
        "rows": len(rows),
        "output": entry,
        "relative_output": _relative_path(export, target),
        "manifest": str(manifest_path),
        "relative_manifest": _relative_path(export, manifest_path),
        "sources": {name: source.get("sha256") for name, source in sources.items() if name != "image_sft"},
    }


def build_offline_grpo_set(
    images: Sequence[ImageRecord],
    qa: Sequence[QARecord],
    *,
    export_dir: str | Path,
    inputs: GrpoInputs,
    data_root: str | Path,
    dataset: Mapping[str, Any],
    config_hash: str,
    seed: int,
    system_prompt: str,
    prompt_version: str,
    prompt_source: str,
) -> dict[str, Any]:
    """Join one calibration rollout set into Halo offline-GRPO image groups and seal its manifest.

    ``inputs.qa_selection`` names the questions to train on, either a calibration manifest holding
    ``qa_ids`` or a JSONL of QA records. Every selected question must have exactly ``GRPO_GROUP_SIZE``
    completions and every completion must belong to the selection; one behaviour-policy stamp must
    cover the completions file. The groups keep Halo's image-GRPO row shape, with each completion's text
    carried as one text part, and all groups land in train because RL has no held-out split.
    """
    export = Path(export_dir).expanduser().resolve()
    out = Path(inputs.out).expanduser().resolve()
    selected_ids = _read_qa_selection(inputs.qa_selection)
    qa_by_id = {record.qa_id: record for record in qa}
    unknown_selection = [qa_id for qa_id in selected_ids if qa_id not in qa_by_id]
    if unknown_selection:
        raise IngestError(
            f"the QA selection names {len(unknown_selection)} unknown question(s), first {unknown_selection[0]!r}"
        )
    selected = [qa_by_id[qa_id] for qa_id in selected_ids]
    completions = _read_jsonl_rows(inputs.completions, "completions")
    rewards = _read_jsonl_rows(inputs.rewards, "rewards")
    policy = _require_one_policy(completions, inputs.completions)
    completion_ids = {str(row.get("qa_id") or "") for row in completions}
    unknown = sorted(completion_ids - set(selected_ids))
    if unknown:
        raise IngestError(f"completions name {len(unknown)} question(s) outside the selection, first {unknown[0]!r}")
    missing = [qa_id for qa_id in selected_ids if qa_id not in completion_ids]
    if missing:
        raise IngestError(f"{len(missing)} selected question(s) have no completions, first {missing[0]!r}")
    offline = build_offline_grpo_rows(
        list(images),
        selected,
        completions,
        rewards,
        data_root=data_root,
        seed=seed,
        val_ratio=0.0,
        test_ratio=0.0,
        group_size=GRPO_GROUP_SIZE,
        min_group_size=GRPO_GROUP_SIZE,
        max_group_size=GRPO_GROUP_SIZE,
        drop_degenerate=False,
        system_prompt=system_prompt,
    )
    rows = offline.rows_by_split["train"]
    count = write_halo_offline_grpo_jsonl(out, rows)
    output = {"path": _display_path(export, out), **_write_entry(out)}
    manifest_path = out.with_name(f"{out.stem}.manifest.json")
    manifest = {
        **_manifest_header(
            dataset,
            config_hash=config_hash,
            seed=seed,
            code=code_revision(),
            system_prompt=system_prompt,
            prompt_version=prompt_version,
            prompt_source=prompt_source,
        ),
        "output": output,
        "qa_ids": selected_ids,
        "policy": policy,
        "group_size": GRPO_GROUP_SIZE,
        "splits": {split: len(split_rows) for split, split_rows in offline.rows_by_split.items()},
        "groups": count,
        "dropped_degenerate": offline.dropped_degenerate,
        "inputs": {
            "completions": {"path": str(inputs.completions), **file_entry(inputs.completions)},
            "rewards": {"path": str(inputs.rewards), **file_entry(inputs.rewards)},
            "qa_selection": {"path": str(inputs.qa_selection), **file_entry(inputs.qa_selection)},
        },
        "halo_recipe": {
            "file": GRPO_RECIPE,
            "conversation_field": OFFLINE_GRPO_CONVERSATION_FIELD,
            "images_field": OFFLINE_GRPO_IMAGES_FIELD,
            "uniform_group_size": GRPO_GROUP_SIZE,
            "completion_content": "one assistant turn holding one text part",
            "system_prompt": "the evaluation/rollout instruction as one system turn",
        },
    }
    write_manifest(manifest_path, manifest)
    return {
        "rows": count,
        "splits": manifest["splits"],
        "policy": policy,
        "output": output,
        "relative_output": _relative_path(export, out),
        "manifest": str(manifest_path),
        "relative_manifest": _relative_path(export, manifest_path),
    }


def _read_qa_selection(path: str | Path) -> list[str]:
    """The selected qa_ids from a calibration manifest (a JSON object with qa_ids) or a QA JSONL file."""
    target = Path(path)
    if not target.is_file():
        raise IngestError(f"the QA selection input {target} does not exist")
    text = target.read_text(encoding="utf-8")
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        document = None
    ids: list[str] = []
    if isinstance(document, Mapping):
        if isinstance(document.get("qa_ids"), list):
            ids = [str(qa_id) for qa_id in document["qa_ids"]]
        elif isinstance(document.get("qa_id"), str):
            ids = [document["qa_id"]]
        else:
            raise IngestError(f"{target} must hold a qa_ids list when it is a JSON object")
    else:
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise IngestError(f"{target}:{line_number}: not valid JSON: {exc}") from exc
            if not isinstance(row, Mapping) or not isinstance(row.get("qa_id"), str):
                raise IngestError(f"{target}:{line_number}: a QA record needs a string qa_id")
            ids.append(row["qa_id"])
    if not ids:
        raise IngestError(f"the QA selection input {target} names no questions")
    duplicates = sorted({qa_id for qa_id in ids if ids.count(qa_id) > 1})
    if duplicates:
        raise IngestError(f"the QA selection repeats question(s) {duplicates[:3]}")
    return ids


def _read_jsonl_rows(path: str | Path, name: str) -> list[dict[str, Any]]:
    """Read one JSONL input of completion or reward rows, naming the offending line."""
    target = Path(path)
    if not target.is_file():
        raise IngestError(f"the {name} input {target} does not exist")
    rows: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise IngestError(f"{target}:{line_number}: not valid JSON: {exc}") from exc
            if not isinstance(row, Mapping):
                raise IngestError(f"{target}:{line_number}: a {name} row must be a mapping")
            rows.append(dict(row))
    if not rows:
        raise IngestError(f"the {name} input {target} holds no rows")
    return rows


def _require_one_policy(completions: Sequence[Mapping[str, Any]], path: str | Path) -> dict[str, Any]:
    """The single behaviour-policy stamp the completions carry; a stamp-less or mixed file is refused."""
    stamps = [row.get("policy") for row in completions]
    for position, stamp in enumerate(stamps):
        if not isinstance(stamp, Mapping):
            raise IngestError(f"{path}: completion row {position} carries no policy stamp; regenerate the rollouts")
    first = dict(stamps[0])
    for position, stamp in enumerate(stamps[1:], start=1):
        if dict(stamp) != first:
            differing = sorted(key for key in set(stamp) | set(first) if stamp.get(key) != first.get(key))
            raise IngestError(
                f"{path}: completion row {position} carries another policy stamp (differs in {differing}); one "
                "offline-GRPO export joins completions from one behaviour policy only"
            )
    return first


def _display_path(export: Path, path: Path) -> str:
    """The output's path as the manifest records it: export-relative when possible, absolute otherwise."""
    try:
        return path.relative_to(export).as_posix()
    except ValueError:
        return str(path)


def _relative_path(export: Path, path: Path) -> str:
    """The export-relative path when the output lives under the export root, else its absolute path."""
    try:
        return path.relative_to(export).as_posix()
    except ValueError:
        return str(path)


def _selection_block(split: str, selected: SelectedSet) -> dict[str, Any]:
    """The selection description every answer-set manifest repeats."""
    return {
        "split": split,
        "requested_by_type": selected.requested_by_type,
        "actual_by_type": selected.actual_by_type,
        "targets_met": selected.targets_met,
        "rule": "all include-all types, then fill_type in proportion to band-by-domain strata, ranked by "
        "sha256(seed + qa_id)",
    }


def _require_split_isolation(
    qa: Sequence[QARecord],
    train_rows: Sequence[QARecord],
    eval_rows: Sequence[QARecord],
    image_by_id: Mapping[str, ImageRecord],
) -> None:
    """Refuse a sample whose train groups overlap the validation set's or that holds a test question."""
    test_ids = {record.qa_id for record in qa if record.split == "test"}
    for name, rows in (("train", train_rows), ("eval", eval_rows)):
        leaked = sorted(record.qa_id for record in rows if record.qa_id in test_ids)
        if leaked:
            raise IngestError(f"test-split question(s) {leaked[:3]} reached the {name} sample")
    train_groups = {image_by_id[record.image_id].near_duplicate_group for record in train_rows}
    eval_groups = {image_by_id[record.image_id].near_duplicate_group for record in eval_rows}
    overlap = sorted(group for group in train_groups & eval_groups if group)
    if overlap:
        raise IngestError(f"near-duplicate group(s) {overlap[:3]} appear in both the train and eval samples")


def _stratum(record: QARecord, fields: Sequence[str]) -> str:
    """The canonical stratum name of one record over the named fields."""
    values: list[str] = []
    for name in fields:
        if name == "answer_type":
            values.append(record.answer_symbolic.type.value)
        elif name == "band":
            values.append(record.difficulty.band.value)
        elif name == "domain":
            values.append(record.domain.value)
        else:
            raise ValueError(f"unknown stratification field {name!r}")
    return stratum_label(*values)


def _fill_stratum(record: QARecord) -> str:
    """The band-by-domain stratum a fill-type question is selected in."""
    return _stratum(record, FILL_STRATA)


def _text_row_id(row: Mapping[str, Any]) -> str:
    """A stable content id for one mixed-training row."""
    return "row_" + hashlib.sha256(canonical_json(row).encode()).hexdigest()[:16]


def _manifest_header(
    dataset: Mapping[str, Any],
    *,
    config_hash: str,
    seed: int,
    code: Mapping[str, Any],
    system_prompt: str,
    prompt_version: str,
    prompt_source: str,
) -> dict[str, Any]:
    """The block every manifest repeats: dataset identity, config hash, seed, code and behaviour prompt."""
    return {
        "manifest_version": MANIFEST_VERSION,
        "dataset": dict(dataset),
        "config_hash": config_hash,
        "seed": seed,
        "code": dict(code),
        "system_prompt": {
            "sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
            "prompt_version": prompt_version,
            "source": prompt_source,
        },
    }


def _exclude_ill_posed(qa: Sequence[QARecord], *, enabled: bool) -> tuple[list[QARecord], dict[str, Any]]:
    """Split the records into usable ones and the deterministic exclusion ledger every manifest records."""
    flagged = [record for record in qa if is_ill_posed_label(record)] if enabled else []
    ids_by_split: dict[str, list[str]] = {}
    for record in flagged:
        ids_by_split.setdefault(record.split, []).append(record.qa_id)
    ids_by_split = {split: sorted(ids) for split, ids in sorted(ids_by_split.items())}
    usable = [record for record in qa if not is_ill_posed_label(record)] if enabled else list(qa)
    return usable, {
        "rule": YESNO_LABEL_RULE,
        "regex": YESNO_LABEL_RE.pattern,
        "markers": list(YESNO_LABEL_MARKERS),
        "applied": enabled,
        "counts_by_split": {split: len(ids) for split, ids in ids_by_split.items()},
        "ids_by_split": ids_by_split,
    }


def _exclusion_block(ledger: Mapping[str, Any], split: str, *, enabled: bool) -> dict[str, Any]:
    """One set's share of the exclusion ledger: the rule, its regex, this split's count and ids."""
    ids = ledger["ids_by_split"].get(split, []) if enabled else []
    return {
        "rule": ledger["rule"],
        "regex": ledger["regex"],
        "applied": enabled,
        "excluded": len(ids),
        "qa_ids": ids,
    }


def _require_system_prompt(system_prompt: str, prompt_version: str, prompt_source: str) -> None:
    """Every frozen row must carry the evaluation server's instruction; a blank prompt would train nothing."""
    for name, value in (
        ("system_prompt", system_prompt),
        ("prompt_version", prompt_version),
        ("prompt_source", prompt_source),
    ):
        if not isinstance(value, str) or not value.strip():
            raise IngestError(f"{name} must be a non-empty string; the evaluation config is the prompt's home")


def _halo_inputs(export: Path, targets: PosttrainTargets) -> dict[str, Any]:
    """The exact export-relative paths the Halo runs read, and the layout note for the records."""
    return {
        "sft_train": "sft/train.jsonl",
        "sft_mixed_train": "sft/mixed_train.jsonl",
        "sft_thai_text_train": "sft/thai_text_train.jsonl",
        "sft_thai_text_train_note": "written only when --thai-reasoning or --thai-replay is given",
        "eval_qa": f"eval/{targets.eval_name}/qa.jsonl",
        "eval_images": f"eval/{targets.eval_name}/images.jsonl",
        "rl_pool": f"rl/pool_{targets.rl_pool_rows}.jsonl",
        "records_images": "records/images.jsonl",
        "records_qa": "records/qa.jsonl",
        "records_image_storage_paths": "data-root-relative (images/<sha256>.<ext>), so --data-root moves the tree",
    }


def _write_sft(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Write validated Halo SFT-VLM rows and return their row count, byte size and hash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = write_halo_sft_jsonl(path, rows)
    if count != len(rows):
        raise IngestError(f"{path} holds {count} rows after writing {len(rows)}")
    return _write_entry(path)


def _write_jsonl_entries(path: Path, records: Sequence[Any]) -> dict[str, Any]:
    """Write validated records as JSONL and return their row count, byte size and hash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = write_jsonl(path, records)
    if count != len(records):
        raise IngestError(f"{path} holds {count} rows after writing {len(records)}")
    return _write_entry(path)


def _write_entry(path: Path) -> dict[str, Any]:
    """The row count, byte size and hash of one JSONL output file."""
    with path.open("rb") as handle:
        rows = sum(1 for line in handle if line.strip())
    return {"rows": rows, "bytes": path.stat().st_size, "sha256": file_entry(path)["sha256"]}
