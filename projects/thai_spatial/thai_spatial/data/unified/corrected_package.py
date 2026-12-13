"""Build the v1.1.0 question-semantics-corrected package from a published v1.0.0 package.

The v1.0.0 audit found questions phrased as yes/no confirmations whose gold answer is a
direction, label or ordered chain, so a literal answer scored zero. This builder streams the
published QA tables through `thai_spatial.data.unified.corrections`, publishes the repaired
rows plus six audit columns, appends one exclusion row per question the repair cannot rebuild,
and rebases every metadata document on the new version and counts. Image and scene shards are
copied verbatim so the publisher skips them, and no timestamp enters a file, so two builds of
one source package are byte-identical.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from . import contract, corrections, dataset_card, package
from .build import json_list

#: Package version this builder writes.
DATASET_VERSION = "unified-v1.1.0"

#: Contract version written into every v1.1.0 metadata document.
SCHEMA_VERSION = corrections.SCHEMA_VERSION

#: The published release this builder upgrades; recorded in `supersedes`.
SOURCE_DATASET_VERSION = "unified-v1.0.0"

#: Rows per written QA shard, matching the split-prefixed naming of the v1.0.0 build.
QA_SHARD_ROWS = 60_000

#: Source QA rows corrected per batch: bounds the corrected rows held in memory.
QA_BATCH_ROWS = 8_192

#: Table directories every unified package carries.
TABLE_DIRS = ("images", "qa", "scenes", "quarantine")

#: Metadata the rewrite reads; a v1.0.0 package writes all of them.
_READ_METADATA_FILES = (
    "stats.json",
    "source_membership.json",
    "schema.json",
    "schema.md",
    "quality_report.md",
    "halo_adapter.md",
    "licenses.json",
    "loading_example.py",
)

#: The audit rule the correction summary and every report restates.
AUDIT_RULE = (
    "A Thai question is yes/no-phrased when it ends with หรือไม่, ไหม, หรือเปล่า or ใช่หรือไม่. "
    "Its gold answer shape decides the question contract the row requires: boolean → yes_no, "
    "direction → direction_seeking, label → label, ordered → ordering. A yes/no-phrased "
    "question whose answer type is direction, label or ordered is semantically inconsistent, "
    "because the literal yes/no answer can never equal the gold answer."
)

#: One-line meaning of each correction column, for the schema and quality documents.
_CORRECTION_COLUMN_NOTES: dict[str, str] = {
    "question_th_original": "The v1.0.0 question text, kept only on a repaired row; null on an untouched row.",
    "question_correction_method": "The deterministic fill-in template that produced the repaired question.",
    "question_correction_reason": "The audit rule the v1.0.0 wording violated.",
    "question_contract": (
        "The question contract its answer type requires: yes_no, direction_seeking, label or ordering."
    ),
    "question_semantics_consistent": "True on every published row: the question now matches the answer shape.",
    "well_posed_original": "True when the v1.0.0 wording already matched its answer type; false when repaired.",
}

#: Where the correction section sits in a freshly rendered dataset card.
_CARD_ANCHOR = "\n## What is inside\n"

#: Heading of the card section this release inserts near the top.
_CARD_HEADING = "## Version 1.1.0 — question-semantics correction"

#: The exclusion-table file the new question-semantics rows are written to.
_CORRECTION_QUARANTINE_FILE = "question_semantics-00000.parquet"


@dataclass(frozen=True)
class CorrectedPackage:
    """What one corrected build wrote: its directory, counts and the two manifest paths."""

    out_dir: Path
    counts: dict[str, int]
    corrected: dict[str, int]
    quarantined: dict[str, int]
    manifest_path: Path
    corrections_manifest: Path


@dataclass(frozen=True)
class _SourceMetadata:
    """The v1.0.0 metadata documents the corrected release rewrites from."""

    stats: dict[str, Any]
    membership: dict[str, Any]
    schema: dict[str, Any]
    schema_markdown: str
    quality_report: str
    halo_adapter: str
    licenses: dict[str, Any]
    licenses_bytes: bytes
    loading_example: bytes

    @classmethod
    def read(cls, metadata_dir: Path) -> _SourceMetadata:
        """Read every metadata document the rewrite needs; a missing one refuses the build."""
        documents = {name: _read_json(metadata_dir / name) for name in _READ_METADATA_FILES if name.endswith(".json")}
        texts = {name: _read_text(metadata_dir / name) for name in _READ_METADATA_FILES if name.endswith(".md")}
        return cls(
            stats=documents["stats.json"],
            membership=documents["source_membership.json"],
            schema=documents["schema.json"],
            schema_markdown=texts["schema.md"],
            quality_report=texts["quality_report.md"],
            halo_adapter=texts["halo_adapter.md"],
            licenses=documents["licenses.json"],
            licenses_bytes=(metadata_dir / "licenses.json").read_bytes(),
            loading_example=(metadata_dir / "loading_example.py").read_bytes(),
        )


@dataclass(frozen=True)
class _QaResult:
    """The corrected QA tables and everything the metadata documents derive from them."""

    read_rows: int
    rows_by_split: dict[str, int]
    summary: dict[str, Any]
    quarantine: list[corrections.Quarantine]
    exclusion_rows: list[dict[str, Any]]
    files: dict[str, dict[str, Any]]
    counters: _QaCounters


@dataclass
class _QaCounters:
    """Accumulates the QA distributions the corrected statistics republish."""

    def __init__(self) -> None:
        self.qa = 0
        self.qa_by_split: dict[str, int] = dict.fromkeys(contract.SPLITS, 0)
        self.qa_by_source: dict[str, int] = dict.fromkeys(contract.SOURCES, 0)
        self.qa_by_domain: dict[str, int] = {}
        self.qa_by_task_type: dict[str, int] = {}
        self.qa_by_answer_type: dict[str, int] = {}
        self.qa_by_reference_frame: dict[str, int] = {}
        self.qa_by_structural_difficulty: dict[str, int] = {}
        self.qa_by_structural_difficulty_by_source: dict[str, dict[str, int]] = {
            source: {} for source in contract.SOURCES
        }
        self.qa_by_source_and_split: dict[str, dict[str, int]] = {source: {} for source in contract.SOURCES}
        self.qa_by_confidence_tier: dict[str, int] = {}
        self.qa_by_ground_truth_method: dict[str, int] = {}
        self.qa_by_skill: dict[str, int] = {}
        self.qa_by_quality_tag: dict[str, int] = {}
        self.qa_by_quality_tag_by_source: dict[str, dict[str, int]] = {source: {} for source in contract.SOURCES}
        self.qa_with_reasoning_trace = 0
        self.qa_with_program = 0
        self.qa_with_empirical_difficulty = 0
        self.image_ids: set[str] = set()
        self.question_ids: dict[str, list[str]] = {source: [] for source in contract.SOURCES}
        self.repair_examples: dict[str, tuple[str, str, str]] = {}

    def add(self, row: Mapping[str, Any]) -> None:
        """Count one published corrected QA row."""
        self.qa += 1
        self.qa_by_split[row["split"]] += 1
        self.qa_by_source[row["source"]] += 1
        _increment(self.qa_by_domain, row["domain"])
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
        self.question_ids[row["source"]].append(row["question_id"])
        self.image_ids.add(row["image_id"])
        if row.get("well_posed_original") is False:
            example = self.repair_examples.get(row["answer_type"])
            if example is None or row["question_id"] < example[0]:
                self.repair_examples[row["answer_type"]] = (
                    row["question_id"],
                    row["question_th"],
                    row["question_correction_method"],
                )

    def stats(self) -> dict[str, Any]:
        """The QA distribution keys the corrected statistics republish."""
        return {
            "qa": self.qa,
            "qa_by_source": dict(sorted(self.qa_by_source.items())),
            "qa_by_split": dict(sorted(self.qa_by_split.items())),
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
        }


class _QaShardWriter:
    """Writes corrected QA rows as split-prefixed Parquet shards of at most `QA_SHARD_ROWS`."""

    def __init__(self, directory: Path, split: str, schema: pa.Schema) -> None:
        self.directory = directory
        self.split = split
        self.schema = schema
        self.paths: list[Path] = []
        self._chunks: list[pa.Table] = []
        self._pending_rows = 0
        self._index = 0
        directory.mkdir(parents=True, exist_ok=True)

    def add(self, rows: list[dict[str, Any]]) -> None:
        """Append one corrected batch, flushing whole shards as they fill."""
        if not rows:
            return
        chunk = pa.Table.from_pylist(rows, schema=self.schema)
        self._chunks.append(chunk)
        self._pending_rows += chunk.num_rows
        if self._pending_rows < QA_SHARD_ROWS:
            return
        buffered = pa.concat_tables(self._chunks)
        self._write(buffered.slice(0, QA_SHARD_ROWS))
        remainder = buffered.slice(QA_SHARD_ROWS)
        self._chunks = [remainder] if remainder.num_rows else []
        self._pending_rows = remainder.num_rows

    def close(self) -> list[Path]:
        """Flush the remainder and return every shard path written."""
        if self._chunks:
            self._write(pa.concat_tables(self._chunks))
            self._chunks = []
            self._pending_rows = 0
        return list(self.paths)

    def _write(self, table: pa.Table) -> None:
        path = self.directory / f"{self.split}-{self._index:05d}.parquet"
        pq.write_table(table, path, compression="snappy")
        self.paths.append(path)
        self._index += 1


class _CorrectionSummary:
    """Merges the per-batch `corrections.correct_rows` summaries into one streaming pass summary."""

    def __init__(self) -> None:
        self.rows_in = 0
        self.rows_out = 0
        self.untouched = 0
        self._corrected_by_answer_type: Counter[str] = Counter()
        self._corrected_by_source: Counter[str] = Counter()
        self._quarantined_by_reason: Counter[str] = Counter()
        self._by_source: dict[str, dict[str, int]] = {}
        self._by_split: dict[str, dict[str, int]] = {}

    def merge(self, summary: Mapping[str, Any]) -> None:
        """Fold one batch summary into the pass summary."""
        self.rows_in += int(summary["rows_in"])
        self.rows_out += int(summary["rows_out"])
        self.untouched += int(summary["untouched"])
        corrected = summary["corrected"]
        unknown = set(corrected) - set(contract.ANSWER_TYPES) - set(contract.SOURCES) - {"total"}
        if unknown:
            raise ValueError(f"correction summary names unknown key(s) {sorted(unknown)}")
        self._corrected_by_answer_type.update(
            {key: value for key, value in corrected.items() if key in contract.ANSWER_TYPES}
        )
        self._corrected_by_source.update({key: value for key, value in corrected.items() if key in contract.SOURCES})
        quarantined = summary["quarantined"]
        _merge_outcomes(self._by_source, summary["by_source"])
        _merge_outcomes(self._by_split, summary["by_split"])
        reasons = {key: value for key, value in quarantined.items() if key != "total"}
        if int(quarantined["total"]) != sum(reasons.values()):
            raise ValueError("correction summary quarantined total does not match its reason counts")
        self._quarantined_by_reason.update(reasons)

    def finalize(self) -> dict[str, Any]:
        """The pass summary, shaped exactly like one `corrections.correct_rows` call."""
        corrected: dict[str, Any] = {"total": sum(self._corrected_by_answer_type.values())}
        corrected.update({key: self._corrected_by_answer_type[key] for key in sorted(self._corrected_by_answer_type)})
        corrected.update({key: self._corrected_by_source[key] for key in sorted(self._corrected_by_source)})
        quarantined: dict[str, Any] = {"total": sum(self._quarantined_by_reason.values())}
        quarantined.update({key: self._quarantined_by_reason[key] for key in sorted(self._quarantined_by_reason)})
        return {
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "corrected": corrected,
            "quarantined": quarantined,
            "untouched": self.untouched,
            "by_source": {key: dict(sorted(counts.items())) for key, counts in sorted(self._by_source.items())},
            "by_split": {key: dict(sorted(counts.items())) for key, counts in sorted(self._by_split.items())},
        }


def _read_json(path: Path) -> dict[str, Any]:
    """Read one JSON object document, refusing a missing or malformed file."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must hold a JSON object")
    return payload


def _read_text(path: Path) -> str:
    """Read one UTF-8 metadata document, refusing a missing file."""
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing")
    return path.read_text(encoding="utf-8")


def _write_json(path: Path, payload: Any) -> None:
    """Write deterministic UTF-8 JSON with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _file_sha256(path: Path) -> str:
    """Stream one file's sha256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _increment(counter: dict[str, int], key: str) -> None:
    """Increment one bucket of a string-keyed counter."""
    counter[key] = counter.get(key, 0) + 1


def _merge_outcomes(total: dict[str, dict[str, int]], part: Mapping[str, Mapping[str, int]]) -> None:
    """Add one batch's per-source or per-split correction outcomes into the pass totals."""
    for key, counts in part.items():
        bucket = total.setdefault(key, {"rows_in": 0, "corrected": 0, "untouched": 0, "quarantined": 0})
        for name, value in counts.items():
            bucket[name] += int(value)


def _table_rows(directory: Path) -> int:
    """Row count across the Parquet shards of one table directory."""
    return sum(pq.ParquetFile(path).metadata.num_rows for path in sorted(directory.glob("*.parquet")))


def _table_file_entry(
    out_dir: Path, path: Path, table: str, *, sha256: str | None = None
) -> dict[str, Any]:
    """One manifest `files` entry: package-relative path, rows, bytes and sha256."""
    return {
        "path": path.relative_to(out_dir).as_posix(),
        "table": table,
        "rows": pq.ParquetFile(path).metadata.num_rows,
        "bytes": path.stat().st_size,
        "sha256": sha256 or _file_sha256(path),
    }


def _copy_verbatim(source_path: Path, target_path: Path, *, expected_sha256: str | None) -> str:
    """Copy one shard byte-for-byte; refuse a copy whose hash or size disagrees with the source."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_path, target_path)
    digest = _file_sha256(target_path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"copy {target_path} has sha256 {digest}, source recorded {expected_sha256}")
    if target_path.stat().st_size != source_path.stat().st_size:
        raise ValueError(f"copy {target_path} has a different byte size than {source_path}")
    return digest


def _copy_table_shards(
    source: Path, out: Path, table: str, recorded: Mapping[str, str] | None
) -> dict[str, dict[str, Any]]:
    """Copy one table's shards verbatim into the corrected package and describe them."""
    entries: dict[str, dict[str, Any]] = {}
    shard_paths = sorted((source / table).glob("*.parquet"))
    for index, path in enumerate(shard_paths, start=1):
        if table != "quarantine":
            print(f"[corrected] copy {table} shard {index}/{len(shard_paths)}: {path.name}", flush=True)
        target = out / table / path.name
        digest = _copy_verbatim(path, target, expected_sha256=(recorded or {}).get(f"{table}/{path.name}"))
        entries[f"{table}/{path.name}"] = _table_file_entry(out, target, table, sha256=digest)
    return entries


def _source_table_entries(source_manifest: Mapping[str, Any], tables: Iterable[str]) -> dict[str, dict[str, Any]]:
    """The source manifest's file entries for the requested tables, re-keyed by package path."""
    wanted = set(tables)
    entries: dict[str, dict[str, Any]] = {}
    for entry in source_manifest.get("files", []):
        table = entry.get("table")
        if table not in wanted:
            continue
        entries[str(entry["path"])] = {
            "path": str(entry["path"]),
            "table": str(table),
            "rows": int(entry["rows"]),
            "bytes": int(entry["bytes"]),
            "sha256": str(entry["sha256"]),
        }
    return entries


def _image_ids_from_shards(directory: Path) -> set[str]:
    """Every published image id, read with a column projection so no image bytes are decoded."""
    image_ids: set[str] = set()
    for path in sorted(directory.glob("*.parquet")):
        table = pq.read_table(path, columns=["image_id"])
        image_ids.update(str(value) for value in table.column("image_id").to_pylist())
    return image_ids


def _verify_source_package(source: Path) -> tuple[dict[str, Any], dict[str, str] | None]:
    """Verify the source package's layout, checksums and (for an older package) recorded sizes.

    A package with `metadata/checksums.json` is verified by recomputing every recorded hash. A
    package older than that convention is checked by recomputing its table file list, row counts
    and byte sizes against the manifest; it returns no trusted hashes, so the copy check falls
    back to sizes.
    """
    if not source.is_dir():
        raise FileNotFoundError(f"source package {source} is not a directory")
    for name in TABLE_DIRS:
        if not (source / name).is_dir():
            raise FileNotFoundError(f"source package {source} is missing its {name}/ directory")
    manifest_path = source / package.METADATA_DIR / "manifest.json"
    manifest = _read_json(manifest_path)
    checksums_path = source / package.METADATA_DIR / "checksums.json"
    if checksums_path.is_file():
        return manifest, package.verify_package_files(source)
    _verify_legacy_source(source, manifest)
    return manifest, None


def _verify_legacy_source(source: Path, manifest: Mapping[str, Any]) -> None:
    """Refuse a pre-checksum package whose recorded file list, row counts or sizes disagree."""
    recorded_entries = manifest.get("files")
    if not isinstance(recorded_entries, list) or not recorded_entries:
        raise ValueError(f"source package {source} records no file list and holds no metadata/checksums.json")
    recorded = {str(entry["path"]): entry for entry in recorded_entries}
    actual = {
        path.relative_to(source).as_posix(): path
        for table in TABLE_DIRS
        for path in sorted((source / table).glob("*.parquet"))
    }
    missing = sorted(set(recorded) - set(actual))
    unexpected = sorted(set(actual) - set(recorded))
    if missing or unexpected:
        raise ValueError(f"source package file list disagrees: missing {missing[:5]}, unexpected {unexpected[:5]}")
    for relative, entry in sorted(recorded.items()):
        path = actual[relative]
        rows = pq.ParquetFile(path).metadata.num_rows
        if rows != int(entry["rows"]):
            raise ValueError(f"source {relative} holds {rows} rows, manifest records {entry['rows']}")
        if path.stat().st_size != int(entry["bytes"]):
            raise ValueError(f"source {relative} has {path.stat().st_size} bytes, manifest records {entry['bytes']}")


def _require_source_version(manifest: Mapping[str, Any], source_dataset_version: str) -> None:
    """Refuse a source on another contract or release than the one this builder upgrades."""
    schema_version = manifest.get("schema_version")
    if schema_version != contract.UNIFIED_SCHEMA_VERSION:
        raise ValueError(
            f"source package schema_version {schema_version!r} is not {contract.UNIFIED_SCHEMA_VERSION!r}; "
            "this builder upgrades a v1.0.0 package"
        )
    dataset_version = manifest.get("dataset_version")
    if dataset_version != source_dataset_version:
        raise ValueError(
            f"source package dataset_version {dataset_version!r} is not {source_dataset_version!r}; "
            "pass --source-dataset-version if this is the intended base release"
        )


def _refuse_non_empty_package(out: Path) -> None:
    """Refuse an output directory that already holds files."""
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output directory {out} is not empty; choose a fresh package directory")


def _create_package_dirs(out: Path) -> None:
    """Create the table and metadata directories the corrected package carries."""
    for name in (*TABLE_DIRS, package.METADATA_DIR):
        (out / name).mkdir(parents=True, exist_ok=True)


def _exclusion_row(
    item: corrections.Quarantine, original_questions: Mapping[str, str], source_manifest: Mapping[str, Any]
) -> dict[str, Any]:
    """One question-semantics exclusion row, with the source question and the audit explanation."""
    question = original_questions.get(item.question_id)
    if question is None:
        raise ValueError(f"quarantined question {item.question_id!r} is absent from its read batch")
    sources = source_manifest.get("sources", {})
    source_info = sources.get(item.source)
    if not isinstance(source_info, Mapping):
        raise ValueError(f"source manifest records no repo/revision for source {item.source!r}")
    detail = {
        "question_id": item.question_id,
        "question_th": question,
        "reason": item.reason,
        "detail": item.detail,
    }
    provenance = {
        "source": item.source,
        "source_repo": source_info.get("repo"),
        "source_revision": source_info.get("revision"),
    }
    return {
        "source": item.source,
        "source_record_id": item.question_id,
        "record_kind": "qa",
        "reason": f"question_semantics:{item.reason}",
        "detail_json": json.dumps(detail, ensure_ascii=False, sort_keys=True),
        "provenance_json": json.dumps(provenance, ensure_ascii=False, sort_keys=True),
    }


def _write_corrected_qa(source: Path, out: Path, source_manifest: Mapping[str, Any]) -> _QaResult:
    """Stream the source QA tables through the corrections and write the corrected shards."""
    schema = corrections.corrected_table_schema(contract.qa_table_schema())
    writers = {split: _QaShardWriter(out / "qa", split, schema) for split in contract.SPLITS}
    counters = _QaCounters()
    summary = _CorrectionSummary()
    quarantine: list[corrections.Quarantine] = []
    exclusion_rows: list[dict[str, Any]] = []
    read_by_split = dict.fromkeys(contract.SPLITS, 0)
    rows_by_split = dict.fromkeys(contract.SPLITS, 0)
    source_split_counts = source_manifest.get("splits", {})
    for split in contract.SPLITS:
        expected = int(source_split_counts.get(split, {}).get("qa", 0))
        shard_paths = sorted((source / "qa").glob(f"{split}-*.parquet"))
        if not shard_paths and expected:
            raise ValueError(f"source package holds no {split} QA shard although the manifest records {expected} rows")
        for path in shard_paths:
            parquet = pq.ParquetFile(path)
            if tuple(parquet.schema_arrow.names) != contract.QA_COLUMNS:
                raise ValueError(
                    f"source QA shard {path} does not carry exactly the {contract.UNIFIED_SCHEMA_VERSION} columns"
                )
            for batch in parquet.iter_batches(batch_size=QA_BATCH_ROWS):
                batch_rows = batch.to_pylist()
                read_by_split[split] += len(batch_rows)
                original_questions = {row["question_id"]: row["question_th"] for row in batch_rows}
                corrected, batch_quarantine, batch_summary = corrections.correct_rows(batch_rows)
                summary.merge(batch_summary)
                for item in batch_quarantine:
                    quarantine.append(item)
                    exclusion_rows.append(_exclusion_row(item, original_questions, source_manifest))
                writers[split].add(corrected)
                for row in corrected:
                    if row["split"] not in contract.SPLITS:
                        raise ValueError(
                            f"corrected question {row['question_id']!r} has unknown split {row['split']!r}"
                        )
                    counters.add(row)
                    rows_by_split[split] += 1
        print(
            f"[corrected] qa split {split}: {read_by_split[split]} read, {rows_by_split[split]} published",
            flush=True,
        )
        if read_by_split[split] != expected:
            raise ValueError(
                f"source {split} QA shards hold {read_by_split[split]} rows, the manifest records {expected}"
            )
    files = {
        path.relative_to(out).as_posix(): _table_file_entry(out, path, "qa")
        for split in contract.SPLITS
        for path in writers[split].close()
    }
    exclusion_rows.sort(key=lambda row: (row["source"], row["source_record_id"]))
    return _QaResult(
        read_rows=sum(read_by_split.values()),
        rows_by_split=rows_by_split,
        summary=summary.finalize(),
        quarantine=quarantine,
        exclusion_rows=exclusion_rows,
        files=files,
        counters=counters,
    )


def _append_correction_quarantine(out: Path, rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Append the question-semantics exclusion rows as one new quarantine shard."""
    if not rows:
        return {}
    path = out / "quarantine" / _CORRECTION_QUARANTINE_FILE
    table = pa.Table.from_pylist(rows, schema=contract.exclusion_table_schema())
    pq.write_table(table, path, compression="snappy")
    return {path.relative_to(out).as_posix(): _table_file_entry(out, path, "quarantine")}


def _verify_package_counts(
    source: Path, out: Path, source_manifest: Mapping[str, Any], qa: _QaResult, *, copy_images: bool
) -> None:
    """Refuse a build whose published table row counts disagree with the source manifest."""
    counts = source_manifest.get("counts", {})
    image_root = out / "images" if copy_images else source / "images"
    scene_root = out / "scenes" if copy_images else source / "scenes"
    for table, expected, root in (
        ("images", int(counts.get("images", 0)), image_root),
        ("scenes", int(counts.get("scenes", 0)), scene_root),
    ):
        found = _table_rows(root) if root.is_dir() else 0
        if found != expected:
            raise ValueError(f"source {table} shards hold {found} rows, the manifest records {expected}")
    quarantine_rows = _table_rows(out / "quarantine")
    expected_quarantine = int(counts.get("quarantined", 0)) + len(qa.exclusion_rows)
    if quarantine_rows != expected_quarantine:
        raise ValueError(f"corrected quarantine holds {quarantine_rows} rows, expected {expected_quarantine}")
    if qa.read_rows != int(counts.get("qa", 0)):
        raise ValueError(f"source QA shards hold {qa.read_rows} rows, the manifest records {counts.get('qa')}")
    published_qa = sum(qa.rows_by_split.values())
    if published_qa != qa.read_rows - len(qa.quarantine):
        raise ValueError(
            f"corrected QA holds {published_qa} rows, expected {qa.read_rows} read minus "
            f"{len(qa.quarantine)} quarantined"
        )


def _merged_quarantine_counts(
    source_manifest: Mapping[str, Any], exclusion_rows: Iterable[Mapping[str, Any]]
) -> dict[str, int]:
    """The source quarantine reasons plus the question-semantics reasons, keyed `source:reason`."""
    merged = {str(key): int(value) for key, value in source_manifest.get("quarantined", {}).items()}
    for row in exclusion_rows:
        key = f"{row['source']}:{row['reason']}"
        merged[key] = merged.get(key, 0) + 1
    return dict(sorted(merged.items()))


def _question_corrections_block(
    summary: Mapping[str, Any], *, dataset_version: str, source_dataset_version: str
) -> dict[str, Any]:
    """The `question_corrections` metadata block shared by the manifest and the statistics."""
    return {
        "dataset_version": dataset_version,
        "source_dataset_version": source_dataset_version,
        "schema_version": SCHEMA_VERSION,
        "audit_rule": AUDIT_RULE,
        "module": "thai_spatial.data.unified.corrections",
        "columns": list(corrections.CORRECTION_COLUMNS),
        "summary": dict(summary),
        "manifest": "metadata/corrections.manifest.json",
    }


def _correction_note(summary: Mapping[str, Any], dataset_version: str) -> str:
    """The manifest note paragraph describing the question-semantics repair."""
    corrected = int(summary["corrected"]["total"])
    quarantined = int(summary["quarantined"]["total"])
    untouched = int(summary["untouched"])
    return (
        f"{dataset_version} repairs the question wording of {corrected} published question(s) whose v1.0.0 text was "
        f"a yes/no confirmation while the answer type is direction, label or ordered; question_th holds the "
        f"repaired text and question_th_original the source wording. {quarantined} unrepairable question(s) moved "
        f"to the quarantine table instead of being published, and {untouched} question(s) were left unchanged. "
        "See metadata/corrections.manifest.json and metadata/quality_report.md."
    )


def _supersede_reason(summary: Mapping[str, Any], source_dataset_version: str) -> str:
    """The manifest `supersedes.reason` statement."""
    return (
        f"{source_dataset_version} asked {int(summary['corrected']['total'])} real-partition direction/label/ordered "
        "questions as yes/no confirmations, so a literal answer scored zero against the gold; this release repairs "
        "the wording deterministically, preserves the source text in question_th_original, and quarantines rows the "
        "repair cannot rebuild."
    )


def _corrected_stats(
    source_stats: Mapping[str, Any],
    counters: _QaCounters,
    *,
    counts: Mapping[str, int],
    splits: Mapping[str, Any],
    quarantined: Mapping[str, int],
    images_without_qa: int,
    dataset_version: str,
    corrections_block: Mapping[str, Any],
) -> dict[str, Any]:
    """The v1.1.0 statistics: every v1.0.0 key, with the QA counts and versions recomputed."""
    stats = dict(source_stats)
    stats.update(counters.stats())
    stats.update(
        {
            "images": counts["images"],
            "qa": counts["qa"],
            "scenes": counts["scenes"],
            "quarantined": counts["quarantined"],
            "quarantine_reasons": dict(sorted(quarantined.items())),
            "images_without_qa": images_without_qa,
            "package": {
                "dataset_version": dataset_version,
                "schema_version": SCHEMA_VERSION,
                "counts": dict(counts),
                "splits": {split: dict(block) for split, block in splits.items()},
            },
            "question_corrections": dict(corrections_block),
        }
    )
    return stats


def _corrected_membership(
    source_manifest: Mapping[str, Any],
    source_metadata: _SourceMetadata,
    counters: _QaCounters,
    *,
    dataset_version: str,
    quarantined: Mapping[str, int],
) -> dict[str, Any]:
    """The v1.1.0 source-membership manifest: per-source counts and new question-id hashes."""
    sources = source_manifest.get("sources", {})
    source_blocks = source_metadata.membership.get("sources", {})
    source_images = source_metadata.stats.get("images_by_source", {})
    membership: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_version": dataset_version,
        "sources": {},
        "quarantine_reasons": dict(sorted(quarantined.items())),
        "duplicate_images_across_sources": source_metadata.stats.get("duplicate_sha_across_sources", []),
        "duplicate_images_within_source": source_metadata.stats.get("duplicate_sha_within_source", []),
        "near_duplicate_pairs_not_in_one_scene_group": {
            "count": source_metadata.stats.get("near_duplicate_pair_count", 0),
            "sample": source_metadata.stats.get("near_duplicate_pairs", [])[:50],
        },
    }
    for source in contract.SOURCES:
        source_info = sources.get(source)
        recorded = source_blocks.get(source)
        if not isinstance(source_info, Mapping) or not isinstance(recorded, Mapping):
            raise ValueError(f"the source package records no membership block for source {source!r}")
        membership["sources"][source] = {
            "repo": source_info["repo"],
            "revision": source_info["revision"],
            "images": int(source_images.get(source, 0)),
            "qa": int(counters.qa_by_source.get(source, 0)),
            "images_by_split": dict(recorded.get("images_by_split", {})),
            "ground_truth_method": recorded["ground_truth_method"],
            "quality_tags": dict(sorted(counters.qa_by_quality_tag_by_source[source].items())),
            "question_id_set_sha256": _question_id_set_sha256(counters.question_ids[source]),
        }
    return membership


def _question_id_set_sha256(question_ids: Iterable[str]) -> str:
    """A stable hash over a source's published question ids, sorted."""
    return hashlib.sha256("\n".join(sorted(question_ids)).encode("utf-8")).hexdigest()


def _corrected_manifest(
    source_manifest: Mapping[str, Any],
    *,
    dataset_version: str,
    source_dataset_version: str,
    counts: Mapping[str, int],
    splits: Mapping[str, Any],
    quarantined: Mapping[str, int],
    files: list[dict[str, Any]],
    corrections_block: Mapping[str, Any],
    summary: Mapping[str, Any],
    notes: list[str],
) -> dict[str, Any]:
    """The v1.1.0 release manifest."""
    source_code = source_manifest.get("code", {})
    return {
        "dataset_version": dataset_version,
        "schema_version": SCHEMA_VERSION,
        "dataset_name": source_manifest.get("dataset_name", "thai-spatial-unified"),
        "created_for": source_manifest.get("created_for"),
        "seed": source_manifest.get("seed"),
        "sources": dict(source_manifest.get("sources", {})),
        "counts": dict(counts),
        "splits": {split: dict(block) for split, block in splits.items()},
        "quarantined": dict(sorted(quarantined.items())),
        "files": files,
        "totals": {
            "files": len(files),
            "bytes": sum(int(entry["bytes"]) for entry in files),
            "rows": sum(int(entry["rows"]) for entry in files),
        },
        "split_policy": source_manifest.get("split_policy"),
        "code": {
            "builder": "thai_spatial.data.unified.corrected_package.build_corrected_package",
            "contract_version": SCHEMA_VERSION,
            "code_version": (
                source_code.get("code_version", "unknown") if isinstance(source_code, Mapping) else "unknown"
            ),
        },
        "checksums_file": "metadata/checksums.json",
        "notes": notes,
        "supersedes": {
            "dataset_version": source_dataset_version,
            "reason": _supersede_reason(summary, source_dataset_version),
        },
        "question_corrections": dict(corrections_block),
    }


def _schema_document(
    source_schema: Mapping[str, Any], *, dataset_version: str, source_dataset_version: str
) -> dict[str, Any]:
    """The v1.1.0 machine schema: the v1.0.0 document plus the six correction columns."""
    document = dict(source_schema)
    document["schema_version"] = SCHEMA_VERSION
    tables = {name: dict(block) for name, block in document.get("tables", {}).items()}
    qa_block = dict(tables["qa"])
    notes = str(qa_block.get("notes", "")).rstrip()
    qa_block["columns"] = [*contract.QA_COLUMNS, *corrections.CORRECTION_COLUMNS]
    qa_block["notes"] = (
        f"{notes} The six trailing question-correction columns record the v1.1.0 repair: question_th is the "
        "corrected text and question_th_original keeps the v1.0.0 wording on a repaired row."
    ).strip()
    tables["qa"] = qa_block
    document["tables"] = tables
    document["question_corrections"] = {
        "dataset_version": dataset_version,
        "source_dataset_version": source_dataset_version,
        "audit_rule": AUDIT_RULE,
        "columns": {column: _CORRECTION_COLUMN_NOTES[column] for column in corrections.CORRECTION_COLUMNS},
        "methods": list(corrections.CORRECTION_METHODS),
    }
    return document


def _schema_markdown_section() -> str:
    """The v1.1.0 note appended to the human schema page."""
    rows = "\n".join(
        f"| `{column}` | {_column_type(column)} | {_CORRECTION_COLUMN_NOTES[column]} |"
        for column in corrections.CORRECTION_COLUMNS
    )
    return f"""## Question-semantics correction (v1.1.0)

Version 1.1.0 appends six audit columns to the `qa` table. They record whether the v1.0.0
question wording matched its answer type and, when it did not, how the wording was repaired.
`question_th` is what a model sees; `question_th_original` keeps the v1.0.0 wording on a
repaired row and is null on an untouched row.

| column | type | meaning |
|---|---|---|
{rows}
"""


def _column_type(column: str) -> str:
    """The Arrow type name of one correction column, matching `corrected_table_schema`."""
    return "bool" if column in ("question_semantics_consistent", "well_posed_original") else "string"


def _quality_report_section(
    summary: Mapping[str, Any], counters: _QaCounters, *, dataset_version: str
) -> str:
    """The question-semantics section appended to the quality and exclusion report."""
    corrected = summary["corrected"]
    quarantined = summary["quarantined"]
    lines = [
        "## Question-semantics correction",
        "",
        f"Dataset version `{dataset_version}` corrects a question-semantics defect in the published v1.0.0 "
        "wording. Image and scene payloads, splits, scene-group isolation, answers and source metadata are "
        "unchanged; only a question's Thai wording and its audit trail can differ.",
        "",
        "### Audit rule",
        "",
        AUDIT_RULE,
        "",
        "### Counts",
        "",
        "| outcome | questions |",
        "|---|---:|",
        f"| read from the source QA tables | {int(summary['rows_in']):,} |",
        f"| repaired | {int(corrected['total']):,} |",
    ]
    for answer_type in contract.ANSWER_TYPES:
        if int(corrected.get(answer_type, 0)) > 0:
            lines.append(f"| repaired — {answer_type} | {int(corrected[answer_type]):,} |")
    lines += [
        f"| left unchanged | {int(summary['untouched']):,} |",
        f"| quarantined | {int(quarantined['total']):,} |",
        "",
    ]
    if int(quarantined["total"]):
        lines += ["| quarantine reason | questions |", "|---|---:|"]
        lines += [
            f"| `{reason}` | {int(count):,} |" for reason, count in quarantined.items() if reason != "total"
        ]
        lines.append("")
    lines += [
        "By source: "
        + "; ".join(
            f"{source} — {int(counts['corrected']):,} repaired, {int(counts['untouched']):,} unchanged, "
            f"{int(counts['quarantined']):,} quarantined"
            for source, counts in summary["by_source"].items()
        )
        + ".",
        "",
    ]
    lines += [
        "Every published QA row carries `well_posed_original` (true when the v1.0.0 wording already matched its "
        "answer type) and `question_semantics_consistent` (true on every published row); a repaired row also keeps "
        "the source wording in `question_th_original`. The `question_contract` column names the contract the answer "
        "type requires.",
        "",
        "### Repair templates",
        "",
    ]
    if counters.repair_examples:
        lines.append(
            "Each repair fills one deterministic Thai template from the row's recorded answer entities and axis; "
            "the example below is the lexicographically first repaired question of that answer type."
        )
        lines.append("")
        for answer_type in sorted(counters.repair_examples):
            _, question, method = counters.repair_examples[answer_type]
            lines.append(f"- `{answer_type}` (`{method}`): {question}")
    else:
        lines.append("No row needed a repair in this build, so no template was applied.")
    lines += [
        "",
        "### Quarantine rules",
        "",
        "A row whose recorded answer cannot carry its answer type's template — no subject/reference Thai label, "
        "no usable axis, no two between-anchors, or fewer than two ordered items — is moved to the quarantine "
        "table with the machine reason `question_semantics:<reason>` and the original question in its "
        "`detail_json`; it is not published as a QA row. A rendered-partition inconsistency would be quarantined "
        "the same way rather than silently repaired, because the rendered partition was expected to be well "
        "formed.",
        "",
        "The original v1.0.0 wording of every repaired question is preserved in `question_th_original`, so the "
        "repair is auditable and reversible.",
        "",
    ]
    return "\n".join(lines)


def _halo_adapter_paragraph() -> str:
    """The corrected-question paragraph appended to the Halo adapter reference."""
    return (
        "Corrected release: Halo training rows and evaluation prompts read `question_th`, which holds the "
        "v1.1.0 corrected wording for a repaired row and the unchanged wording otherwise. `question_th_original` "
        "keeps the v1.0.0 source text for audit only and must never be rendered into a prompt."
    )


def _append_section(document: str, section: str) -> str:
    """Append one markdown section after an existing document, separated by one blank line."""
    return f"{document.rstrip()}\n\n{section}"


def _card_section(
    summary: Mapping[str, Any], *, dataset_version: str, source_dataset_version: str, copy_images: bool
) -> str:
    """The clearly marked correction section inserted near the top of the dataset card."""
    corrected = summary["corrected"]
    quarantined = summary["quarantined"]
    by_type = ", ".join(
        f"{answer_type} {int(corrected[answer_type]):,}"
        for answer_type in contract.ANSWER_TYPES
        if answer_type in corrected and answer_type != "total"
    )
    if int(quarantined["total"]):
        quarantine_line = (
            f"- **Quarantined:** {int(quarantined['total']):,} question(s) the deterministic repair could not "
            "rebuild; they are no longer QA rows and are preserved in the `quarantine` table."
        )
    else:
        quarantine_line = "- **Quarantined:** none; every inconsistent question was rebuilt deterministically."
    inspection_note = (
        ""
        if copy_images
        else (
            "\n\n**Inspection build:** this package did not copy the image and scene payloads "
            "(`copy_images=False`); `metadata/images_not_copied.json` lists what must be copied before publishing."
        )
    )
    return f"""{_CARD_HEADING}

{dataset_version} repairs a question-semantics defect in {source_dataset_version}: {int(corrected['total']):,}
real-partition question(s) were phrased as yes/no confirmations while the gold answer is a direction, label or
ordered chain, so a literal answer scored zero against the gold.

- **Repaired:** {int(corrected['total']):,} question(s) ({by_type or 'none'}), rewritten into the Thai question
  their answer type requires.
- **Unchanged:** {int(summary['untouched']):,} question(s) whose {source_dataset_version} wording already matched
  the answer type; the rendered partition needed no repair.
{quarantine_line}
- **Source text preserved:** `question_th_original` keeps the original {source_dataset_version} wording on every
  repaired row, and `question_th` is the text a model sees.

Nothing else changed: image and scene shards are byte-identical to {source_dataset_version}, splits and
scene-group isolation are untouched, and the QA tables keep their columns plus six question-correction audit
columns. See `metadata/corrections.manifest.json`, `metadata/quality_report.md`, and the Question-semantics
correction section of `metadata/schema.md`.{inspection_note}"""


def _insert_card_section(card_path: Path, section: str) -> None:
    """Insert the correction section above the card's first content section."""
    text = _read_text(card_path)
    if not text.startswith("---\n"):
        raise ValueError(f"{card_path} does not start with YAML frontmatter")
    if _CARD_HEADING in text:
        raise ValueError(f"{card_path} already carries the {_CARD_HEADING!r} section")
    if _CARD_ANCHOR not in text:
        raise ValueError(f"{card_path} holds no '## What is inside' section to insert the correction note above")
    card_path.write_text(text.replace(_CARD_ANCHOR, f"\n{section}\n{_CARD_ANCHOR}", 1), encoding="utf-8")


def _images_not_copied_marker(
    source_manifest: Mapping[str, Any], *, dataset_version: str
) -> dict[str, Any]:
    """The marker a `copy_images=False` build writes instead of copying the payload shards."""
    entries = _source_table_entries(source_manifest, ("images", "scenes"))
    counts = source_manifest.get("counts", {})
    for table in ("images", "scenes"):
        expected = int(counts.get(table, 0))
        recorded = [path for path in entries if entries[path]["table"] == table]
        if expected and not recorded:
            raise ValueError(f"source manifest records {expected} {table} rows but no {table} file entries")
    return {
        "dataset_version": dataset_version,
        "copied": False,
        "reason": "the build ran with copy_images=False; copy these shards from the source package before publishing",
        "files": [entries[path] for path in sorted(entries)],
    }


def build_corrected_package(
    source_package: str | Path,
    out_dir: str | Path,
    *,
    source_dataset_version: str = SOURCE_DATASET_VERSION,
    dataset_version: str = DATASET_VERSION,
    copy_images: bool = True,
) -> CorrectedPackage:
    """Build the corrected v1.1.0 package from a published v1.0.0 package directory.

    The source package is verified against its recorded checksums (or, for a package older
    than that convention, against its manifest's recorded file list and sizes) and the output
    directory must be fresh. Image and scene shards are copied byte-for-byte when
    ``copy_images`` is true; when it is false the build writes `metadata/images_not_copied.json`
    instead, which is useful for tests and inspection only.

    Raises `FileNotFoundError` for missing source pieces, `FileExistsError` for a non-empty
    target, and `ValueError` for a checksum, count or contract mismatch.
    """
    source = Path(source_package).expanduser().resolve()
    out = Path(out_dir).expanduser().resolve()
    source_manifest, recorded = _verify_source_package(source)
    _require_source_version(source_manifest, source_dataset_version)
    _refuse_non_empty_package(out)
    _create_package_dirs(out)
    metadata = _SourceMetadata.read(source / package.METADATA_DIR)
    print(f"[corrected] source {source} verified; writing {out}", flush=True)

    if copy_images:
        reused = _copy_table_shards(source, out, "images", recorded)
        reused.update(_copy_table_shards(source, out, "scenes", recorded))
    else:
        reused = _source_table_entries(source_manifest, ("images", "scenes"))
    quarantine_entries = _copy_table_shards(source, out, "quarantine", recorded)
    qa = _write_corrected_qa(source, out, source_manifest)
    quarantine_entries.update(_append_correction_quarantine(out, qa.exclusion_rows))
    _verify_package_counts(source, out, source_manifest, qa, copy_images=copy_images)

    counts = {
        "images": int(source_manifest["counts"]["images"]),
        "qa": sum(qa.rows_by_split.values()),
        "scenes": int(source_manifest["counts"]["scenes"]),
        "quarantined": _table_rows(out / "quarantine"),
    }
    source_splits = source_manifest.get("splits", {})
    splits = {
        split: {
            "images": int(source_splits.get(split, {}).get("images", 0)),
            "qa": qa.rows_by_split[split],
        }
        for split in contract.SPLITS
    }
    quarantined = _merged_quarantine_counts(source_manifest, qa.exclusion_rows)
    images_without_qa = len(_image_ids_from_shards(source / "images") - qa.counters.image_ids)
    corrections_block = _question_corrections_block(
        qa.summary, dataset_version=dataset_version, source_dataset_version=source_dataset_version
    )

    table_entries = {**reused, **qa.files, **quarantine_entries}
    files = [table_entries[path] for path in sorted(table_entries)]
    notes = list(source_manifest.get("notes", []))
    notes.append(_correction_note(qa.summary, dataset_version))
    if not copy_images:
        notes.append(
            "This build did not copy the image and scene payloads (copy_images=False); the manifest file entries "
            "for them come from the source package and metadata/images_not_copied.json records what to copy "
            "before publishing."
        )
    manifest = _corrected_manifest(
        source_manifest,
        dataset_version=dataset_version,
        source_dataset_version=source_dataset_version,
        counts=counts,
        splits=splits,
        quarantined=quarantined,
        files=files,
        corrections_block=corrections_block,
        summary=qa.summary,
        notes=notes,
    )
    stats = _corrected_stats(
        metadata.stats,
        qa.counters,
        counts=counts,
        splits=splits,
        quarantined=quarantined,
        images_without_qa=images_without_qa,
        dataset_version=dataset_version,
        corrections_block=corrections_block,
    )
    membership = _corrected_membership(
        source_manifest, metadata, qa.counters, dataset_version=dataset_version, quarantined=quarantined
    )
    schema_document = _schema_document(
        metadata.schema, dataset_version=dataset_version, source_dataset_version=source_dataset_version
    )

    metadata_dir = out / package.METADATA_DIR
    for name, payload in (
        ("manifest.json", manifest),
        ("stats.json", stats),
        ("source_membership.json", membership),
        ("schema.json", schema_document),
    ):
        _write_json(metadata_dir / name, payload)
    (metadata_dir / "schema.md").write_text(
        _append_section(metadata.schema_markdown, _schema_markdown_section()), encoding="utf-8"
    )
    (metadata_dir / "quality_report.md").write_text(
        _append_section(
            metadata.quality_report,
            _quality_report_section(qa.summary, qa.counters, dataset_version=dataset_version),
        ),
        encoding="utf-8",
    )
    (metadata_dir / "halo_adapter.md").write_text(
        _append_section(metadata.halo_adapter, _halo_adapter_paragraph()), encoding="utf-8"
    )
    (metadata_dir / "licenses.json").write_bytes(metadata.licenses_bytes)
    (metadata_dir / "loading_example.py").write_bytes(metadata.loading_example)
    if not copy_images:
        _write_json(
            metadata_dir / "images_not_copied.json",
            _images_not_copied_marker(source_manifest, dataset_version=dataset_version),
        )
    dataset_card.write_dataset_card(
        out, manifest=manifest, stats=stats, membership=membership, licenses=metadata.licenses
    )
    _insert_card_section(
        out / "README.md",
        _card_section(
            qa.summary,
            dataset_version=dataset_version,
            source_dataset_version=source_dataset_version,
            copy_images=copy_images,
        ),
    )

    corrections_manifest = metadata_dir / "corrections.manifest.json"
    corrections.write_correction_manifest(
        qa.summary,
        qa.quarantine,
        corrections_manifest,
        dataset_version=dataset_version,
        source_revisions={
            source: str(source_manifest["sources"][source]["revision"]) for source in contract.SOURCES
        },
    )
    checksums = package.write_package_checksums(out)
    verified = package.verify_package_files(out)
    if verified != checksums["files"]:
        raise RuntimeError("the corrected package failed its own checksum re-read")
    print(
        f"[corrected] wrote {counts['images']} images, {counts['qa']} qa, {counts['scenes']} scenes, "
        f"{counts['quarantined']} quarantined; corrected {qa.summary['corrected']['total']} question(s)",
        flush=True,
    )
    corrected = {
        key: int(qa.summary["corrected"][key])
        for key in ("total", *contract.ANSWER_TYPES)
        if key in qa.summary["corrected"]
    }
    return CorrectedPackage(
        out_dir=out,
        counts=counts,
        corrected=corrected,
        quarantined={key: int(value) for key, value in qa.summary["quarantined"].items()},
        manifest_path=metadata_dir / "manifest.json",
        corrections_manifest=corrections_manifest,
    )
