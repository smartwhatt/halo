"""Streaming builder of the unified dataset package from the two frozen source partitions.

The builder reads each source partition shard by shard (deleting a consumed source shard
when asked, because the partitions and the package together do not fit on the build host),
maps every row through its source adapter into the unified contract, validates it, and
quarantines records that fail instead of dropping them silently. It writes the image, QA,
scene and quarantine tables and returns the counts and distributions the package metadata
and the dataset card publish.

The output is deterministic: source order is preserved, canonical JSON is sorted, and no
timestamp enters a table, so a rebuild from the same pinned revisions reproduces the
Parquet bytes.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from . import contract
from .real_source import SOURCE_REPO as REAL_REPO
from .real_source import SOURCE_REVISION as REAL_REVISION
from .real_source import build_image_row as build_real_image_row
from .real_source import build_qa_row as build_real_qa_row
from .real_source import (
    program_agreement,
    read_audit_table,
    read_image_shard,
    read_qa_table,
    summarize_program_agreement,
)
from .rendered_source import SOURCE_REPO as RENDERED_REPO
from .rendered_source import SOURCE_REVISION as RENDERED_REVISION
from .rendered_source import build_image_row as build_rendered_image_row
from .rendered_source import build_qa_rows as build_rendered_qa_rows
from .rendered_source import build_scene_row as build_rendered_scene_row
from .rendered_source import read_rendered_shard

#: Package version written into every manifest.
DEFAULT_DATASET_VERSION = "unified-v1.0.0"

#: Target size of one published Parquet shard. The tables hold already-compressed images,
#: so this bounds peak write memory without creating an unreasonable file count.
DEFAULT_SHARD_BYTES = 256 * 1024 * 1024

#: Staged source directory layout (the layout the Hugging Face snapshots were saved in).
REAL_IMAGES_DIR = "images"
REAL_QA_DIR = "qa"
REAL_AUDIT_DIR = "audit"
RENDERED_DATA_DIR = "data"

#: Rendered shard filename prefix -> canonical split.
_RENDERED_FILENAME_SPLITS = (("train-", "train"), ("validation-", "val"), ("test-", "test"))

#: Rows buffered per source shard before the phase writes a batch.
_SOURCE_BATCH_ROWS = 200

#: Perceptual near-duplicate comparison: a seeded sample per source and a Hamming threshold.
NEAR_DUP_SAMPLE = 6000
NEAR_DUP_HAMMING = 6


@dataclass
class BuildConfig:
    """One build invocation: staged sources in, a package directory out."""

    real_root: Path
    rendered_root: Path
    out_dir: Path
    dataset_version: str = DEFAULT_DATASET_VERSION
    shard_bytes: int = DEFAULT_SHARD_BYTES
    seed: int = 42
    delete_consumed_sources: bool = True
    limit_rendered_files: int | None = None
    limit_real_image_shards: int | None = None

    def validate(self) -> None:
        """Raise unless every input path the build reads exists and the target is fresh."""
        for name in (REAL_IMAGES_DIR, REAL_QA_DIR, REAL_AUDIT_DIR):
            if not (self.real_root / name).is_dir():
                raise FileNotFoundError(f"real source directory {self.real_root / name} is missing")
        if not (self.rendered_root / RENDERED_DATA_DIR).is_dir():
            raise FileNotFoundError(f"rendered source directory {self.rendered_root / RENDERED_DATA_DIR} is missing")
        if self.shard_bytes < 1024 * 1024:
            raise ValueError(f"shard_bytes must be at least 1 MiB, got {self.shard_bytes}")
        if self.out_dir.exists() and any(self.out_dir.iterdir()):
            raise FileExistsError(f"output directory {self.out_dir} is not empty; choose a fresh package directory")


@dataclass
class BuildResult:
    """Counts, distributions and file locations the package writer and tests consume."""

    out_dir: Path
    dataset_version: str
    counts: dict[str, int]
    splits: dict[str, dict[str, int]]
    quarantined: dict[str, int]
    table_files: dict[str, list[Path]]
    stats: dict[str, Any]
    exclusions_file: Path | None
    sources: dict[str, dict[str, str]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-safe summary (paths as strings) for CLI output."""
        return {
            "out_dir": str(self.out_dir),
            "dataset_version": self.dataset_version,
            "counts": self.counts,
            "splits": self.splits,
            "quarantined": self.quarantined,
            "stats": self.stats,
            "sources": self.sources,
        }


class _ParquetShards:
    """Collects canonical rows and writes them as size-bounded Parquet shards."""

    def __init__(self, directory: Path, prefix: str, schema: pa.Schema, target_bytes: int) -> None:
        self.directory = directory
        self.prefix = prefix
        self.schema = schema
        self.target_bytes = target_bytes
        self._tables: list[pa.Table] = []
        self._buffered_bytes = 0
        self._index = 0
        self.paths: list[Path] = []
        directory.mkdir(parents=True, exist_ok=True)

    def write(self, rows: list[dict[str, Any]]) -> None:
        """Append rows and flush a shard whenever the buffer crosses the target size."""
        if not rows:
            return
        table = pa.Table.from_pylist(rows, schema=self.schema)
        self._tables.append(table)
        self._buffered_bytes += table.nbytes
        if self._buffered_bytes >= self.target_bytes:
            self.flush()

    def flush(self) -> None:
        """Write every buffered table as one shard."""
        if not self._tables:
            return
        table = pa.concat_tables(self._tables) if len(self._tables) > 1 else self._tables[0]
        path = self.directory / f"{self.prefix}-{self._index:05d}.parquet"
        pq.write_table(table, path, compression="snappy")
        self.paths.append(path)
        self._index += 1
        self._tables = []
        self._buffered_bytes = 0

    def close(self) -> list[Path]:
        """Flush and return every shard path written."""
        self.flush()
        return list(self.paths)


def build_unified_dataset(config: BuildConfig) -> BuildResult:
    """Build the unified package under ``config.out_dir`` and return its report."""
    config.validate()
    for name in ("images", "qa", "scenes", "quarantine", "metadata"):
        (config.out_dir / name).mkdir(parents=True, exist_ok=True)
    state = _BuildState(config)
    _build_real(state)
    _build_rendered(state)
    state.close()
    state.counters.finalize(state.image_meta)
    result = BuildResult(
        out_dir=config.out_dir,
        dataset_version=config.dataset_version,
        counts={
            "images": state.counters.images,
            "qa": state.counters.qa,
            "scenes": state.counters.scenes,
            "quarantined": state.counters.quarantined,
        },
        splits={split: dict(state.counters.split_counts(split)) for split in contract.SPLITS},
        quarantined=dict(sorted(state.counters.quarantine_reasons.items())),
        table_files=state.table_files,
        stats=state.counters.stats(state.image_meta),
        exclusions_file=state.exclusions_file,
        sources={
            contract.SOURCE_REAL: {"repo": REAL_REPO, "revision": REAL_REVISION},
            contract.SOURCE_RENDERED: {"repo": RENDERED_REPO, "revision": RENDERED_REVISION},
        },
    )
    print(
        f"[build] wrote {result.counts['images']} images, {result.counts['qa']} qa, "
        f"{result.counts['scenes']} scenes, {result.counts['quarantined']} quarantined",
        flush=True,
    )
    return result


class _BuildState:
    """Mutable state shared by the two source phases: writers, indexes and counters."""

    def __init__(self, config: BuildConfig) -> None:
        self.config = config
        self.counters = _Counters(seed=config.seed)
        self.image_sha: dict[str, str] = {}
        self.dhash_index: dict[str, list[tuple[str, str]]] = {}
        self.image_meta: dict[str, dict[str, Any]] = {}
        self.group_splits: dict[str, dict[str, set[str]]] = {source: {} for source in contract.SOURCES}
        self.images = _ParquetShards(
            config.out_dir / "images", "images", contract.image_table_schema(), config.shard_bytes
        )
        self.qa = {
            split: _ParquetShards(config.out_dir / "qa", split, contract.qa_table_schema(), config.shard_bytes)
            for split in contract.SPLITS
        }
        self.scenes = _ParquetShards(
            config.out_dir / "scenes", "scenes", contract.scene_table_schema(), config.shard_bytes
        )
        self.excluded = _ParquetShards(
            config.out_dir / "quarantine", "excluded", contract.exclusion_table_schema(), config.shard_bytes
        )
        self.exclusions_file: Path | None = None
        self.table_files: dict[str, list[Path]] = {}

    def close(self) -> None:
        """Flush every writer and record the file lists."""
        self.table_files = {
            "images": self.images.close(),
            "qa": [path for split in contract.SPLITS for path in self.qa[split].close()],
            "scenes": self.scenes.close(),
            "quarantine": self.excluded.close(),
        }
        self.counters.record_duplicates(self.image_sha, self.dhash_index, self.image_meta)
        self.counters.record_group_isolation(self.group_splits)
        self.exclusions_file = self.table_files["quarantine"][0] if self.table_files["quarantine"] else None

    def quarantine(self, source: str, record_id: str, kind: str, reason: str, detail: Any) -> None:
        """Count and publish one quarantined record."""
        self.counters.quarantine(source, record_id, kind, reason, detail)
        self.excluded.write([_exclusion_row(source, record_id, kind, reason, detail)])


def _build_real(state: _BuildState) -> None:
    """Process the frozen real partition: image shards first, then the QA table."""
    config = state.config
    real_root = config.real_root
    qa_path = real_root / REAL_QA_DIR / "train-00000-of-00001.parquet"
    audit_path = real_root / REAL_AUDIT_DIR / "excluded_symbolic_invalid.parquet"
    qa_rows = read_qa_table(qa_path)
    audit_rows = read_audit_table(audit_path)
    split_by_image = _real_split_by_image(state, qa_rows)

    shard_paths = sorted((real_root / REAL_IMAGES_DIR).glob("*.parquet"))
    if config.limit_real_image_shards is not None:
        shard_paths = shard_paths[: config.limit_real_image_shards]
    for shard_index, shard in enumerate(shard_paths, start=1):
        print(f"[build] real image shard {shard_index}/{len(shard_paths)}: {shard.name}", flush=True)
        rows: list[dict[str, Any]] = []
        for image in _retry_io(lambda shard=shard: list(read_image_shard(shard)), f"real image shard {shard.name}"):
            raw = image.row
            source_image_id = str(raw["image_id"])
            split = split_by_image.get(source_image_id)
            row = build_real_image_row(raw, split=split, source_split=split)
            if image.problems:
                for problem in image.problems:
                    state.quarantine("real", source_image_id, "image", problem.code, {"detail": problem.detail})
                continue
            try:
                contract.validate_image_row(row)
            except contract.ContractError as exc:
                state.quarantine("real", source_image_id, "image", "contract_invalid", {"detail": str(exc)})
                continue
            _register_image(state, row)
            rows.append(row)
        state.images.write(rows)
        _consume(shard, config)

    pending: dict[str, list[dict[str, Any]]] = {split: [] for split in contract.SPLITS}
    for raw in qa_rows:
        source_image_id = str(raw["image_id"])
        meta = state.image_meta.get(f"real:{source_image_id}")
        if meta is None:
            state.quarantine("real", str(raw["qa_id"]), "qa", "image_missing", {"image_id": source_image_id})
            continue
        problem = program_agreement(raw)
        if problem is not None:
            state.quarantine(
                "real",
                str(raw["qa_id"]),
                "qa",
                problem.code,
                {
                    "detail": problem.detail,
                    "question_th": raw.get("question_th"),
                    "answer_th": raw.get("answer_th"),
                    "symbolic_type": raw.get("symbolic_type"),
                },
            )
            continue
        state.counters.agreement_rows.append(raw)
        row = build_real_qa_row(raw, image_row=meta["row"])
        try:
            contract.validate_qa_row(row)
        except contract.ContractError as exc:
            state.quarantine("real", str(raw["qa_id"]), "qa", "contract_invalid", {"detail": str(exc)})
            continue
        state.counters.add_qa(row)
        state.group_splits["real"].setdefault(row["scene_group_id"], set()).add(row["split"])
        pending[row["split"]].append(row)
        if sum(len(rows) for rows in pending.values()) >= _SOURCE_BATCH_ROWS:
            for split, rows in pending.items():
                state.qa[split].write(rows)
                rows.clear()
    for split, rows in pending.items():
        state.qa[split].write(rows)
    state.counters.program_agreement = summarize_program_agreement(state.counters.agreement_rows)

    for audit in audit_rows:
        state.quarantine(
            "real",
            str(audit["qa_id"]),
            "qa_audit",
            "source_audit_excluded",
            {
                "question_th": audit.get("question_th"),
                "answer_th": audit.get("answer_th"),
                "contract_status": audit.get("contract_status"),
                "contract_reason": audit.get("contract_reason"),
            },
        )
    _consume(qa_path, config)
    _consume(audit_path, config)


def _build_rendered(state: _BuildState) -> None:
    """Process the rendered partition one shard at a time."""
    config = state.config
    data_root = config.rendered_root / RENDERED_DATA_DIR
    shard_paths = sorted(data_root.glob("*.parquet"))
    if config.limit_rendered_files is not None:
        shard_paths = shard_paths[: config.limit_rendered_files]
    if not shard_paths:
        raise FileNotFoundError(f"no rendered parquet shards under {data_root}")
    for shard_index, shard in enumerate(shard_paths, start=1):
        source_split = _rendered_split_from_name(shard.name)
        print(f"[build] rendered shard {shard_index}/{len(shard_paths)}: {shard.name}", flush=True)
        records = _retry_io(
            lambda shard=shard, source_split=source_split: list(read_rendered_shard(shard, split_hint=source_split)),
            f"rendered shard {shard.name}",
        )
        image_rows: list[dict[str, Any]] = []
        scene_rows: list[dict[str, Any]] = []
        qa_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in contract.SPLITS}
        for record in records:
            qa_rows = build_rendered_qa_rows(record)
            if record.problems:
                for problem in record.problems:
                    state.quarantine(
                        "rendered", record.source_image_id, "qa", problem.code, {"detail": problem.detail}
                    )
                continue
            image_row = build_rendered_image_row(record)
            scene_row = build_rendered_scene_row(record)
            try:
                contract.validate_image_row(image_row)
                contract.validate_scene_row(scene_row)
                for row in qa_rows:
                    contract.validate_qa_row(row)
            except contract.ContractError as exc:
                state.quarantine(
                    "rendered",
                    record.source_image_id,
                    "qa",
                    "contract_invalid",
                    {"detail": str(exc), "question_ids": [row["question_id"] for row in qa_rows]},
                )
                continue
            _register_image(state, image_row)
            image_rows.append(image_row)
            scene_rows.append(scene_row)
            state.counters.scenes += 1
            for row in qa_rows:
                qa_by_split[row["split"]].append(row)
                state.counters.add_qa(row)
                state.group_splits["rendered"].setdefault(row["scene_group_id"], set()).add(row["split"])
        state.images.write(image_rows)
        state.scenes.write(scene_rows)
        for split in contract.SPLITS:
            state.qa[split].write(qa_by_split[split])
        _consume(shard, config)


def _register_image(state: _BuildState, row: dict[str, Any]) -> None:
    """Register one validated image row in the dedup indexes and the counters."""
    image_id = row["image_id"]
    state.image_sha.setdefault(row["sha256"], image_id)
    if row.get("dhash"):
        state.dhash_index.setdefault(row["dhash"], []).append((image_id, row["sha256"]))
    # Keep every column except the encoded image bytes: the rendered partition alone would
    # otherwise hold 13 GB of image payload in memory for the QA phase's image/domain/group join.
    slim_row = {column: value for column, value in row.items() if column != "image"}
    state.image_meta[image_id] = {
        "row": slim_row,
        "split": row["split"],
        "domain": row["domain"],
        "scene_group_id": row["scene_group_id"],
        "sha256": row["sha256"],
        "dhash": row.get("dhash"),
    }
    state.counters.add_image(row)


def _real_split_by_image(state: _BuildState, qa_rows: list[dict[str, Any]]) -> dict[str, str]:
    """Map every QA-bearing real image to its split; refuse images whose QA rows disagree."""
    splits: dict[str, set[str]] = {}
    for raw in qa_rows:
        splits.setdefault(str(raw["image_id"]), set()).add(str(raw["split"]))
    resolved: dict[str, str] = {}
    for source_image_id, values in sorted(splits.items()):
        if len(values) != 1:
            state.quarantine("real", source_image_id, "image", "split_conflict", {"splits": sorted(values)})
            continue
        resolved[source_image_id] = next(iter(values))
    return resolved


class _Counters:
    """Accumulates the distributions the statistics, manifest and quality report publish."""

    def __init__(self, *, seed: int) -> None:
        self.seed = seed
        self.images = 0
        self.qa = 0
        self.scenes = 0
        self.quarantined = 0
        self.images_by_split = dict.fromkeys(contract.SPLITS, 0)
        self.qa_by_split = dict.fromkeys(contract.SPLITS, 0)
        self.quarantine_reasons: dict[str, int] = {}
        self.images_by_source = dict.fromkeys(contract.SOURCES, 0)
        self.qa_by_source = dict.fromkeys(contract.SOURCES, 0)
        self.images_by_domain: dict[str, int] = {}
        self.qa_by_domain: dict[str, int] = {}
        self.qa_by_task_type: dict[str, int] = {}
        self.qa_by_answer_type: dict[str, int] = {}
        self.qa_by_reference_frame: dict[str, int] = {}
        self.qa_by_structural_difficulty: dict[str, int] = {}
        self.qa_by_confidence_tier: dict[str, int] = {}
        self.qa_by_ground_truth_method: dict[str, int] = {}
        self.qa_by_skill: dict[str, int] = {}
        self.qa_by_quality_tag: dict[str, int] = {}
        self.qa_by_quality_tag_by_source: dict[str, dict[str, int]] = {source: {} for source in contract.SOURCES}
        self.qa_by_source_and_split: dict[str, dict[str, int]] = {source: {} for source in contract.SOURCES}
        self.qa_by_structural_difficulty_by_source: dict[str, dict[str, int]] = {
            source: {} for source in contract.SOURCES
        }
        self.qa_with_reasoning_trace = 0
        self.qa_with_program = 0
        self.qa_with_empirical_difficulty = 0
        self.images_by_format: dict[str, int] = {}
        self.images_by_license: dict[str, int] = {}
        self.image_bytes = 0
        self.image_dimensions: dict[str, int] = {}
        self.images_without_qa: list[str] = []
        self.qa_question_ids: dict[str, list[str]] = {source: [] for source in contract.SOURCES}
        self.agreement_rows: list[dict[str, Any]] = []
        self.program_agreement: dict[str, int] = {}
        self.duplicate_sha_across_sources: list[dict[str, Any]] = []
        self.duplicate_sha_within_source: list[dict[str, Any]] = []
        self.near_duplicate_pairs: list[dict[str, Any]] = []
        self.group_isolation_violations: list[str] = []
        self.images_with_qa: set[str] = set()

    def quarantine(self, source: str, record_id: str, kind: str, reason: str, detail: Any) -> None:
        """Count one quarantined record by source and reason."""
        self.quarantined += 1
        key = f"{source}:{reason}"
        self.quarantine_reasons[key] = self.quarantine_reasons.get(key, 0) + 1

    def add_image(self, row: dict[str, Any]) -> None:
        """Count one published image row."""
        self.images += 1
        self.image_bytes += len(row["image"]["bytes"])
        self.images_by_source[row["source"]] += 1
        self.images_by_domain[row["domain"]] = self.images_by_domain.get(row["domain"], 0) + 1
        if row["split"] is not None:
            self.images_by_split[row["split"]] += 1
        self.images_by_format[row["image_format"]] = self.images_by_format.get(row["image_format"], 0) + 1
        if row.get("license_id"):
            self.images_by_license[row["license_id"]] = self.images_by_license.get(row["license_id"], 0) + 1
        key = f"{row['width']}x{row['height']}"
        self.image_dimensions[key] = self.image_dimensions.get(key, 0) + 1

    def add_qa(self, row: dict[str, Any]) -> None:
        """Count one published QA row."""
        self.qa += 1
        self.qa_by_split[row["split"]] += 1
        self.qa_by_source[row["source"]] += 1
        self.qa_by_domain[row["domain"]] = self.qa_by_domain.get(row["domain"], 0) + 1
        _increment(self.qa_by_task_type, row["task_type"])
        _increment(self.qa_by_answer_type, row["answer_type"])
        _increment(self.qa_by_reference_frame, row["reference_frame"])
        _increment(self.qa_by_structural_difficulty, row["structural_difficulty"])
        _increment(self.qa_by_structural_difficulty_by_source[row["source"]], row["structural_difficulty"])
        _increment(self.qa_by_source_and_split[row["source"]], row["split"])
        _increment(self.qa_by_confidence_tier, row["confidence_tier"])
        _increment(self.qa_by_ground_truth_method, row["ground_truth_method"])
        for skill in json_list(row["spatial_skills_json"]):
            _increment(self.qa_by_skill, skill)
        for tag in json_list(row["quality_tags_json"]):
            _increment(self.qa_by_quality_tag, tag)
            _increment(self.qa_by_quality_tag_by_source[row["source"]], tag)
        if row.get("reasoning_trace_th"):
            self.qa_with_reasoning_trace += 1
        if row.get("reasoning_program"):
            self.qa_with_program += 1
        if row.get("empirical_difficulty") is not None:
            self.qa_with_empirical_difficulty += 1
        self.qa_question_ids[row["source"]].append(row["question_id"])
        self.images_with_qa.add(row["image_id"])

    def finalize(self, image_meta: dict[str, dict[str, Any]]) -> None:
        """Derive the counts that are only known once every image has been seen."""
        self.images_without_qa = sorted(set(image_meta) - self.images_with_qa)

    def split_counts(self, split: str) -> dict[str, int]:
        """Image and QA counts for one split."""
        return {"images": self.images_by_split[split], "qa": self.qa_by_split[split]}

    def stats(self, image_meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """The full statistics block the package publishes."""
        group_split_counts: dict[str, dict[str, int]] = {}
        for source in contract.SOURCES:
            counts: dict[str, int] = {}
            for row in image_meta.values():
                if not row["row"]["image_id"].startswith(f"{source}:"):
                    continue
                counts[row["split"] or "unassigned"] = counts.get(row["split"] or "unassigned", 0) + 1
            group_split_counts[source] = counts
        return {
            "seed": self.seed,
            "images": self.images,
            "qa": self.qa,
            "scenes": self.scenes,
            "quarantined": self.quarantined,
            "image_bytes": self.image_bytes,
            "images_by_source": dict(sorted(self.images_by_source.items())),
            "qa_by_source": dict(sorted(self.qa_by_source.items())),
            "images_by_split": dict(sorted(self.images_by_split.items())),
            "qa_by_split": dict(sorted(self.qa_by_split.items())),
            "images_by_domain": dict(sorted(self.images_by_domain.items())),
            "qa_by_domain": dict(sorted(self.qa_by_domain.items())),
            "qa_by_task_type": dict(sorted(self.qa_by_task_type.items())),
            "qa_by_answer_type": dict(sorted(self.qa_by_answer_type.items())),
            "qa_by_reference_frame": dict(sorted(self.qa_by_reference_frame.items())),
            "qa_by_structural_difficulty": dict(sorted(self.qa_by_structural_difficulty.items())),
            "qa_by_structural_difficulty_by_source": {
                source: dict(sorted(bands.items()))
                for source, bands in sorted(self.qa_by_structural_difficulty_by_source.items())
            },
            "qa_by_source_and_split": {
                source: dict(sorted(counts.items())) for source, counts in sorted(self.qa_by_source_and_split.items())
            },
            "qa_by_confidence_tier": dict(sorted(self.qa_by_confidence_tier.items())),
            "qa_by_ground_truth_method": dict(sorted(self.qa_by_ground_truth_method.items())),
            "qa_by_skill": dict(sorted(self.qa_by_skill.items())),
            "qa_by_quality_tag": dict(sorted(self.qa_by_quality_tag.items())),
            "qa_by_quality_tag_by_source": {
                source: dict(sorted(tags.items())) for source, tags in sorted(self.qa_by_quality_tag_by_source.items())
            },
            "qa_with_reasoning_trace": self.qa_with_reasoning_trace,
            "qa_with_program": self.qa_with_program,
            "qa_with_empirical_difficulty": self.qa_with_empirical_difficulty,
            "images_by_format": dict(sorted(self.images_by_format.items())),
            "images_by_license": dict(sorted(self.images_by_license.items())),
            "image_dimensions": dict(sorted(self.image_dimensions.items())),
            "images_without_qa": len(self.images_without_qa),
            "program_agreement": dict(sorted(self.program_agreement.items())),
            "quarantine_reasons": dict(sorted(self.quarantine_reasons.items())),
            "duplicate_sha_across_sources": self.duplicate_sha_across_sources,
            "duplicate_sha_within_source": self.duplicate_sha_within_source,
            "near_duplicate_pairs": self.near_duplicate_pairs[:200],
            "near_duplicate_pair_count": len(self.near_duplicate_pairs),
            "group_isolation_violations": self.group_isolation_violations,
            "images_by_source_and_split": group_split_counts,
        }

    def record_duplicates(
        self,
        image_sha: dict[str, str],
        dhash_index: dict[str, list[tuple[str, str]]],
        image_meta: dict[str, dict[str, Any]],
    ) -> None:
        """Detect exact and perceptual duplicate images, sampling the perceptual check.

        Exact duplicates compare every published image's sha256. The perceptual check is a
        sampled 8-band locality-sensitive hash comparison: comparing all ~65,000 x 65,000
        pairs is not affordable and near-duplicates of different photographs or different
        rendered scenes would be a source-contract violation worth flagging, so a seeded
        sample of up to ``NEAR_DUP_SAMPLE`` images per source is compared exactly with
        Hamming distance <= 6. Cross-source perceptual comparison is not run: a
        photograph and a Blender render cannot be two copies of one source image, so a
        match would be a structural coincidence, not a duplicate.
        """
        records_by_sha: dict[str, list[str]] = {}
        for image_id, meta in image_meta.items():
            records_by_sha.setdefault(meta["sha256"], []).append(image_id)
        for digest, image_ids in sorted(records_by_sha.items()):
            if len(image_ids) < 2:
                continue
            sources = {image_id.split(":", 1)[0] for image_id in image_ids}
            entry = {"sha256": digest, "image_ids": sorted(image_ids)}
            if len(sources) > 1:
                self.duplicate_sha_across_sources.append(entry)
            else:
                self.duplicate_sha_within_source.append(entry)
        pairs: set[tuple[str, str]] = set()
        for source in contract.SOURCES:
            sample = [
                image_id
                for image_id in sorted(image_meta)
                if image_id.startswith(f"{source}:") and image_meta[image_id]["dhash"]
            ]
            rng = random.Random(hash((self.seed, source)) & 0xFFFFFFFF)
            if len(sample) > NEAR_DUP_SAMPLE:
                sample = rng.sample(sample, NEAR_DUP_SAMPLE)
            buckets: dict[tuple[int, int], list[str]] = {}
            for image_id in sample:
                digest = image_meta[image_id]["dhash"]
                for band, value in _dhash_bands(digest):
                    buckets.setdefault((band, value), []).append(image_id)
            for image_ids in buckets.values():
                if len(image_ids) < 2:
                    continue
                for index, image_id in enumerate(image_ids):
                    for other_id in image_ids[index + 1 :]:
                        if image_meta[image_id]["scene_group_id"] == image_meta[other_id]["scene_group_id"]:
                            continue
                        distance = hamming(image_meta[image_id]["dhash"], image_meta[other_id]["dhash"])
                        if distance <= NEAR_DUP_HAMMING:
                            pairs.add(tuple(sorted((image_id, other_id))))
        self.near_duplicate_pairs = [
            {
                "image_id": left,
                "other_image_id": right,
                "hamming": hamming(image_meta[left]["dhash"], image_meta[right]["dhash"]),
            }
            for left, right in sorted(pairs)
        ]

    def record_group_isolation(self, group_splits: dict[str, dict[str, set[str]]]) -> None:
        """Flag any scene group whose questions land in more than one split."""
        for source, groups in group_splits.items():
            for group, split_names in sorted(groups.items()):
                if len(split_names) > 1:
                    self.group_isolation_violations.append(f"{source}:{group} in {sorted(split_names)}")


def _dhash_bands(digest: str) -> list[tuple[int, int]]:
    """Eight non-overlapping 8-bit bands of a 64-bit dHash, the locality-sensitive index keys."""
    return [(index, int(digest[index * 2 : index * 2 + 2], 16)) for index in range(8)]


def _retry_io(reader: Any, what: str, *, attempts: int = 4) -> Any:
    """Run one source-shard reader, retrying a transient filesystem timeout.

    A stalled local filesystem can raise ``TimeoutError``/``OSError`` while a Parquet reader
    opens; the shard is re-read from the start so a partially consumed iterator never leaks
    half a shard into the package.
    """
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return reader()
        except (TimeoutError, OSError) as exc:
            last = exc
            if attempt == attempts:
                break
            print(f"[build] retrying {what} after I/O error {exc} (attempt {attempt}/{attempts})", flush=True)
            time.sleep(10 * attempt)
    raise RuntimeError(f"cannot read {what} after {attempts} attempts: {last}") from last


def _rendered_split_from_name(name: str) -> str:
    """The canonical split of a rendered shard from its filename."""
    for prefix, split in _RENDERED_FILENAME_SPLITS:
        if name.startswith(prefix):
            return split
    raise ValueError(f"rendered shard {name!r} does not start with a known split prefix")


def _exclusion_row(source: str, record_id: str, kind: str, reason: str, detail: Any) -> dict[str, Any]:
    """One quarantine-table row."""
    return {
        "source": source,
        "source_record_id": record_id,
        "record_kind": kind,
        "reason": reason,
        "detail_json": json.dumps(detail, ensure_ascii=False, sort_keys=True, default=str),
        "provenance_json": json.dumps(
            {
                "source": source,
                "source_repo": REAL_REPO if source == contract.SOURCE_REAL else RENDERED_REPO,
                "source_revision": REAL_REVISION if source == contract.SOURCE_REAL else RENDERED_REVISION,
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
    }


def _increment(counter: dict[str, int], key: str) -> None:
    """Increment one bucket of a string-keyed counter."""
    counter[key] = counter.get(key, 0) + 1


def json_list(value: str | None) -> list[str]:
    """Decode a JSON list column, tolerating null."""
    if not value:
        return []
    return [str(item) for item in json.loads(value)]


def hamming(left: str, right: str) -> int:
    """Hamming distance between two equal-length hex digests."""
    return bin(int(left, 16) ^ int(right, 16)).count("1")


def _consume(path: Path, config: BuildConfig) -> None:
    """Delete one consumed source file when the build was told to free disk as it goes."""
    if config.delete_consumed_sources and path.is_file():
        path.unlink()
