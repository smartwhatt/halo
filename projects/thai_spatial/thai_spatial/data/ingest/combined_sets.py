"""Deterministic combined real+rendered post-training sets.

Builds the mixed 75/25 RL prompt pool, the fixed stratified validation selection and the sealed
test selection from one verified unified package, then seals every artifact in a timestamp-free
manifest naming the package revision, both configs, the Thai system prompt and the hashes of the
files it wrote. Two preparations of one package are byte-identical, so a training run can be
traced to exactly the data and prompt wording it consumed.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from thai_spatial.config import ConfigError, content_hash, load_yaml
from thai_spatial.data.ingest.unified_package import (
    MANIFEST_FILE,
    UnifiedDatasetConfig,
    download_package,
    iter_row_batches,
    qa_table_paths,
    verify_package,
)
from thai_spatial.data.ingest.unified_recovery import RecoveredUnified
from thai_spatial.data.unified import contract
from thai_spatial.data.unified.evaluation import (
    MAX_PER_SOURCE,
    MIN_PER_SOURCE,
    build_eval_manifest,
    verify_manifest,
)
from thai_spatial.data.unified.sampling import (
    CURRICULA,
    SamplingConfig,
    curriculum_ratios,
    sample_prompts,
)
from thai_spatial.evaluation.combined import EVAL_MANIFEST_FILE_SCHEMA_VERSION
from thai_spatial.paths import CONFIG_DIR
from thai_spatial.schemas import ImageRecord, QARecord, write_jsonl

#: Version of the combined preparation layout, recorded in every manifest it writes.
PREPARATION_VERSION = "combined-preparation/1.1.0"

#: Manifest format version; bump when a manifest field changes meaning.
MANIFEST_VERSION = 1

#: Combined-config file the preparation CLI and the GRPO exporter read when no path is given.
DEFAULT_COMBINED_CONFIG = CONFIG_DIR / "posttrain" / "combined.yaml"

#: Directory and file names the preparation writes under the export root.
RECORDS_DIR = "records"
RL_DIR = "rl"
EVAL_DIR = "eval"
PROMPT_DIR = "prompts"
PROMPT_FILE = "system_th.txt"
POOL_STEM = "pool_combined"
PREPARATION_MANIFEST = "preparation.manifest.json"

#: The export-relative prompt file the rollout and evaluation stages send verbatim.
PROMPT_RELATIVE = f"{PROMPT_DIR}/{PROMPT_FILE}"

#: The sidecar beside a raw-cache package directory that records the revision it holds.
SNAPSHOT_RECORD_SUFFIX = ".snapshot.json"

#: The mutable publication record the publish step writes (its owner is `unified.publish`); kept
#: local so this module imports no Hub client unless a download actually runs.
PUBLICATION_FILE = "metadata/publication.json"

#: Prefix of the native question id the recovery derives from a unified question id.
_QA_ID_PREFIX = "qa_"

#: Every key a preparation manifest's dataset block carries.
_DATASET_BLOCK_KEYS = frozenset(
    {"repo_id", "revision", "revision_source", "dataset_version", "schema_version", "private", "package"}
)

#: Every key the combined config and each of its sections must or may carry.
_COMBINED_KEYS = frozenset({"system_prompt", "prompt_version", "rollout", "rl_pool", "eval", "test"})
_ROLLOUT_KEYS = frozenset({"num_samples", "temperature", "top_p", "max_tokens", "concurrency"})
_POOL_KEYS = frozenset({"rows", "curriculum", "seed"})
_EVAL_REQUIRED_KEYS = frozenset({"name", "split", "per_source", "seed"})

#: A set name becomes a path segment, so it may only hold file-name characters.
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")

#: A pinned revision is a git commit hash, never a branch or a tag.
_REVISION_RE = re.compile(r"^[0-9a-f]{7,64}$")

#: A prompt version names a prompt revision, e.g. ``combined_system_th/1``.
_PROMPT_VERSION_RE = re.compile(r"^[a-z][a-z0-9_]*/\d+$")

#: Thai script; the combined prompt must be written in Thai.
_THAI_RE = re.compile(r"[\u0e00-\u0e7f]")


class CombinedPreparationError(ValueError):
    """A combined preparation input, config or artifact cannot be used as asked."""


# --- Value validation ------------------------------------------------------------------------------


def _require_mapping(value: Any, *, where: str) -> Mapping[str, Any]:
    """A mapping, or `CombinedPreparationError` naming the section."""
    if not isinstance(value, Mapping):
        raise CombinedPreparationError(f"{where} must be a mapping, got {type(value).__name__}")
    return value


def _require_keys(
    section: Mapping[str, Any],
    required: frozenset[str],
    *,
    where: str,
    optional: frozenset[str] = frozenset(),
) -> None:
    """Refuse a section that misses a required key or carries an undeclared one."""
    missing = sorted(required - set(section))
    unknown = sorted(set(section) - required - optional)
    if missing or unknown:
        raise CombinedPreparationError(f"{where} keys are wrong: missing {missing}, unknown {unknown}")


def _require_text(value: Any, *, where: str) -> str:
    """A non-blank string, or `CombinedPreparationError` naming the field."""
    if not isinstance(value, str) or not value.strip():
        raise CombinedPreparationError(f"{where} must be a non-empty string")
    return value


def _require_bool(value: Any, *, where: str) -> bool:
    """A boolean, or `CombinedPreparationError` naming the field."""
    if not isinstance(value, bool):
        raise CombinedPreparationError(f"{where} must be a boolean, got {value!r}")
    return value


def _require_int(value: Any, *, where: str, minimum: int, maximum: int | None = None) -> int:
    """An integer within the inclusive bounds, or `CombinedPreparationError` naming the field."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise CombinedPreparationError(f"{where} must be an integer, got {value!r}")
    if value < minimum:
        raise CombinedPreparationError(f"{where} must be at least {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise CombinedPreparationError(f"{where} must be at most {maximum}, got {value}")
    return value


def _require_number(value: Any, *, where: str, low_open: float, high: float) -> float:
    """A finite number above ``low_open`` and at most ``high``, or `CombinedPreparationError`."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise CombinedPreparationError(f"{where} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number <= low_open:
        raise CombinedPreparationError(f"{where} must be finite and greater than {low_open:g}, got {value!r}")
    if number > high:
        raise CombinedPreparationError(f"{where} must be at most {high:g}, got {value:g}")
    return number


# --- Config types ----------------------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class RolloutSettings:
    """The behaviour-policy rollout knobs the generation stage inherits."""

    num_samples: int
    temperature: float
    top_p: float
    max_tokens: int
    concurrency: int

    @classmethod
    def from_mapping(cls, section: Mapping[str, Any], *, where: str) -> RolloutSettings:
        """Build the settings from one config section, refusing a malformed knob."""
        _require_keys(section, _ROLLOUT_KEYS, where=where)
        return cls(
            num_samples=_require_int(section["num_samples"], where=f"{where}.num_samples", minimum=2),
            temperature=_require_number(section["temperature"], where=f"{where}.temperature", low_open=0.0, high=2.0),
            top_p=_require_number(
                section["top_p"], where=f"{where}.top_p", low_open=0.0, high=1.0
            ),
            max_tokens=_require_int(section["max_tokens"], where=f"{where}.max_tokens", minimum=1),
            concurrency=_require_int(section["concurrency"], where=f"{where}.concurrency", minimum=1),
        )

    def to_mapping(self) -> dict[str, Any]:
        """The settings as JSON-safe primitives, for the manifests and the config hash."""
        return {
            "num_samples": self.num_samples,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "concurrency": self.concurrency,
        }


@dataclass(frozen=True, kw_only=True)
class PoolSettings:
    """The mixed RL prompt pool's size and curriculum."""

    rows: int
    curriculum: str
    seed: int

    @classmethod
    def from_mapping(cls, section: Mapping[str, Any], *, where: str) -> PoolSettings:
        """Build the pool settings, refusing an unknown curriculum or a non-positive size."""
        _require_keys(section, _POOL_KEYS, where=where)
        curriculum = _require_text(section["curriculum"], where=f"{where}.curriculum")
        if curriculum not in CURRICULA:
            raise CombinedPreparationError(
                f"{where}.curriculum {curriculum!r} is not one of {sorted(CURRICULA)}"
            )
        return cls(
            rows=_require_int(section["rows"], where=f"{where}.rows", minimum=1),
            curriculum=curriculum,
            seed=_require_int(section["seed"], where=f"{where}.seed", minimum=0),
        )

    def to_mapping(self) -> dict[str, Any]:
        """The settings as JSON-safe primitives, for the manifests and the config hash."""
        return {"rows": self.rows, "curriculum": self.curriculum, "seed": self.seed}


@dataclass(frozen=True, kw_only=True)
class EvalSettings:
    """One fixed evaluation selection's name, split, size and seed."""

    name: str
    split: str
    per_source: int
    seed: int
    sealed: bool = False

    @classmethod
    def from_mapping(cls, section: Mapping[str, Any], *, where: str, sealed_required: bool) -> EvalSettings:
        """Build one selection's settings; ``sealed_required`` marks the final test section."""
        _require_keys(section, _EVAL_REQUIRED_KEYS, where=where, optional=frozenset({"sealed"}))
        name = _require_text(section["name"], where=f"{where}.name")
        if not _NAME_RE.fullmatch(name):
            raise CombinedPreparationError(f"{where}.name {name!r} must hold only lowercase file-name characters")
        split = _require_text(section["split"], where=f"{where}.split")
        if split not in contract.SPLITS:
            raise CombinedPreparationError(f"{where}.split {split!r} is not one of {contract.SPLITS}")
        sealed = _require_bool(section.get("sealed", False), where=f"{where}.sealed")
        if sealed_required and not sealed:
            raise CombinedPreparationError(f"{where}.sealed must be true: the final test selection is sealed")
        if sealed and split != "test":
            raise CombinedPreparationError(f"{where}: a sealed selection must use the test split, got {split!r}")
        if not sealed_required and split == "test":
            raise CombinedPreparationError(f"{where}: a model-selection split cannot be the sealed test split")
        return cls(
            name=name,
            split=split,
            per_source=_require_int(
                section["per_source"],
                where=f"{where}.per_source",
                minimum=MIN_PER_SOURCE,
                maximum=MAX_PER_SOURCE,
            ),
            seed=_require_int(section["seed"], where=f"{where}.seed", minimum=0),
            sealed=sealed,
        )

    def to_mapping(self) -> dict[str, Any]:
        """The settings as JSON-safe primitives, for the manifests and the config hash."""
        return {
            "name": self.name,
            "split": self.split,
            "per_source": self.per_source,
            "seed": self.seed,
            "sealed": self.sealed,
        }


@dataclass(frozen=True, kw_only=True)
class CombinedConfig:
    """The Thai system prompt and the rollout, pool, validation and test settings."""

    system_prompt: str
    prompt_version: str
    rollout: RolloutSettings
    rl_pool: PoolSettings
    eval: EvalSettings
    test: EvalSettings

    @classmethod
    def from_mapping(cls, document: Mapping[str, Any]) -> CombinedConfig:
        """Build and validate the combined config from its YAML mapping."""
        _require_keys(document, _COMBINED_KEYS, where="combined config")
        prompt_version = _require_text(document["prompt_version"], where="combined config.prompt_version")
        if not _PROMPT_VERSION_RE.fullmatch(prompt_version):
            raise CombinedPreparationError(
                f"combined config.prompt_version {prompt_version!r} must look like '<name>/<number>'"
            )
        evaluation = EvalSettings.from_mapping(
            _require_mapping(document["eval"], where="combined config.eval"),
            where="combined config.eval",
            sealed_required=False,
        )
        test = EvalSettings.from_mapping(
            _require_mapping(document["test"], where="combined config.test"),
            where="combined config.test",
            sealed_required=True,
        )
        if evaluation.name == test.name:
            raise CombinedPreparationError("combined config.eval.name and test.name must differ")
        config = cls(
            system_prompt=_require_prompt(document["system_prompt"]),
            prompt_version=prompt_version,
            rollout=RolloutSettings.from_mapping(
                _require_mapping(document["rollout"], where="combined config.rollout"),
                where="combined config.rollout",
            ),
            rl_pool=PoolSettings.from_mapping(
                _require_mapping(document["rl_pool"], where="combined config.rl_pool"),
                where="combined config.rl_pool",
            ),
            eval=evaluation,
            test=test,
        )
        return config

    def to_mapping(self) -> dict[str, Any]:
        """The config as JSON-safe primitives, for the config hash and the manifests."""
        return {
            "system_prompt": self.system_prompt,
            "prompt_version": self.prompt_version,
            "rollout": self.rollout.to_mapping(),
            "rl_pool": self.rl_pool.to_mapping(),
            "eval": self.eval.to_mapping(),
            "test": self.test.to_mapping(),
        }


def _require_prompt(value: Any) -> str:
    """The Thai system prompt, refusing one that cannot delimit exactly one final answer."""
    prompt = _require_text(value, where="combined config.system_prompt")
    if not _THAI_RE.search(prompt):
        raise CombinedPreparationError("combined config.system_prompt must be written in Thai")
    opens = prompt.count("<answer>")
    closes = prompt.count("</answer>")
    if opens != 1 or closes != 1:
        raise CombinedPreparationError(
            "combined config.system_prompt must carry exactly one <answer> and one </answer> block"
        )
    if prompt.index("</answer>") < prompt.index("<answer>"):
        raise CombinedPreparationError("combined config.system_prompt closes </answer> before it opens <answer>")
    return prompt


def load_combined_config(path: str | Path = DEFAULT_COMBINED_CONFIG) -> CombinedConfig:
    """Read and validate the combined YAML config; a missing or malformed file raises."""
    try:
        document = load_yaml(path)
    except ConfigError as exc:
        raise CombinedPreparationError(str(exc)) from exc
    return CombinedConfig.from_mapping(document)


def configuration_hash(config: UnifiedDatasetConfig, combined: CombinedConfig) -> str:
    """The 16-hex content hash of both preparation configs, recorded in every manifest."""
    return content_hash({"dataset": asdict(config), "combined": combined.to_mapping()})


# --- Files and manifests ---------------------------------------------------------------------------


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file, streamed so a multi-gigabyte image never has to fit in memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    """SHA-256 of a UTF-8 string, used for the stable ids and prompt hashes."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_manifest(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write one deterministic JSON manifest (sorted keys, UTF-8, one trailing newline)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    target.write_text(text, encoding="utf-8")
    return target


def _ids_sha256(ids: Sequence[str]) -> str:
    """A stable hash over sorted ids, so two preparations of one selection can be compared."""
    return sha256_text("\n".join(sorted(ids)))


def _relative(export_dir: Path, path: Path) -> str:
    """The export-relative spelling of one output path."""
    return Path(path).resolve().relative_to(Path(export_dir).resolve()).as_posix()


def file_entry(export_dir: str | Path, path: str | Path, *, rows: int | None = None) -> dict[str, Any]:
    """One manifest file entry: export-relative path, byte size, SHA-256 and optional row count."""
    target = Path(path)
    entry: dict[str, Any] = {
        "path": _relative(Path(export_dir), target),
        "bytes": target.stat().st_size,
        "sha256": sha256_file(target),
    }
    if rows is not None:
        entry["rows"] = rows
    return entry


def _write_records(
    export_dir: Path, path: Path, records: Sequence[QARecord | ImageRecord], *, what: str
) -> dict[str, Any]:
    """Write validated records as JSONL and return the file entry with its row count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = write_jsonl(path, records)
    if count != len(records):
        raise CombinedPreparationError(f"{path} holds {count} rows after writing {len(records)} {what} record(s)")
    return file_entry(export_dir, path, rows=count)


# --- Pinned package snapshot -----------------------------------------------------------------------


def snapshot_record_path(package_dir: str | Path) -> Path:
    """The sidecar beside the raw-cache package directory that records its revision."""
    package = Path(package_dir)
    return package.parent / f"{package.name}{SNAPSHOT_RECORD_SUFFIX}"


def read_snapshot_record(package_dir: str | Path) -> dict[str, Any] | None:
    """The recorded snapshot identity, or ``None`` when the sidecar is absent; malformed JSON raises."""
    path = snapshot_record_path(package_dir)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CombinedPreparationError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise CombinedPreparationError(f"{path} must hold a JSON object")
    return payload


def read_snapshot_revision(package_dir: str | Path) -> str | None:
    """The revision the raw-cache snapshot was downloaded at, or ``None`` when it is unrecorded."""
    record = read_snapshot_record(package_dir)
    if record is None:
        return None
    revision = record.get("revision")
    if not isinstance(revision, str) or not _REVISION_RE.fullmatch(revision):
        raise CombinedPreparationError(
            f"{snapshot_record_path(package_dir)} records no commit-hash revision; delete it and repin the download"
        )
    return revision


def read_publication_revision(package_dir: str | Path) -> str | None:
    """The revision the package's own publication record names, or ``None`` when it has none."""
    path = Path(package_dir) / PUBLICATION_FILE
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CombinedPreparationError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise CombinedPreparationError(f"{path} must hold a JSON object")
    revision = payload.get("revision")
    if not isinstance(revision, str) or not _REVISION_RE.fullmatch(revision):
        raise CombinedPreparationError(f"{path} records no commit-hash revision")
    return revision


def resolve_pinned_revision(config: UnifiedDatasetConfig, package_dir: str | Path) -> tuple[str, str]:
    """The immutable revision a run may use, with where it came from.

    The config's pin wins; otherwise the package's publication record, then the raw-cache sidecar
    records the revision. A run with none of them is refused rather than downloading the head.
    """
    if config.revision:
        if not _REVISION_RE.fullmatch(config.revision):
            raise CombinedPreparationError(
                f"dataset.revision {config.revision!r} is not a commit hash; pin the published commit, not a branch"
            )
        return config.revision, "config"
    published = read_publication_revision(package_dir)
    if published is not None:
        return published, "publication_record"
    recorded = read_snapshot_revision(package_dir)
    if recorded is not None:
        return recorded, "snapshot_record"
    raise CombinedPreparationError(
        f"dataset.revision is empty and {package_dir} records no revision; publish the package, copy "
        f"{PUBLICATION_FILE}'s revision into dataset.revision, and rerun with --download"
    )


def write_snapshot_record(
    package_dir: str | Path, *, dataset_version: str, repo_id: str, revision: str
) -> Path:
    """Record the revision a downloaded raw-cache snapshot holds, without a timestamp."""
    if not _REVISION_RE.fullmatch(revision):
        raise CombinedPreparationError(f"cannot record revision {revision!r}: not a commit hash")
    return write_manifest(
        snapshot_record_path(package_dir),
        {"dataset_version": dataset_version, "repo_id": repo_id, "revision": revision, "verified": True},
    )


def _read_package_manifest(package: Path) -> dict[str, Any]:
    """Read the package's own metadata manifest after ``download_package`` verified the snapshot."""
    path = package / MANIFEST_FILE
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CombinedPreparationError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise CombinedPreparationError(f"{path} must hold a JSON object")
    return payload


def snapshot_package(
    config: UnifiedDatasetConfig, package_dir: str | Path, *, download: bool
) -> tuple[str, str, dict[str, Any]]:
    """Verify the pinned package snapshot (downloading only when asked) and return its identity.

    Returns ``(revision, revision_source, package_manifest)``. Without ``download`` the raw cache
    must already hold a verified snapshot whose recorded revision matches the pin.
    """
    package = Path(package_dir).expanduser().resolve()
    if download:
        revision, source = resolve_pinned_revision(config, package)
        if package.name != config.dataset_version:
            raise CombinedPreparationError(
                f"package directory {package} must end with the dataset version {config.dataset_version!r}"
            )
        recorded = read_snapshot_revision(package)
        if recorded is not None and recorded != revision:
            raise CombinedPreparationError(
                f"the raw cache at {package} was downloaded at revision {recorded}, but this run pins {revision}; "
                f"delete {package} and {snapshot_record_path(package).name} before downloading the new revision"
            )
        pinned = replace(config, revision=revision)
        download_package(pinned, raw_cache=package.parent)
        write_snapshot_record(
            package, dataset_version=config.dataset_version, repo_id=config.repo_id, revision=revision
        )
        return revision, source, _read_package_manifest(package)
    if not (package / MANIFEST_FILE).is_file():
        raise CombinedPreparationError(
            f"the raw cache holds no unified package snapshot at {package}; seed a verified snapshot or run "
            "with --download after pinning dataset.revision"
        )
    revision, source = resolve_pinned_revision(config, package)
    recorded = read_snapshot_revision(package)
    if recorded is not None and recorded != revision:
        raise CombinedPreparationError(
            f"the raw cache at {package} was downloaded at revision {recorded}, but this run pins {revision}; "
            "run with --download to refresh the cache or repin dataset.revision"
        )
    return revision, source, verify_package(package, replace(config, revision=revision))


# --- Package and record joins ----------------------------------------------------------------------


def read_package_qa_rows(package_dir: str | Path) -> list[dict[str, Any]]:
    """Every unified QA row of the package, across its Parquet shards, in table order."""
    package = Path(package_dir)
    tables = qa_table_paths(package)
    if not tables:
        raise CombinedPreparationError(f"{package} holds no QA table under qa/*.parquet")
    rows: list[dict[str, Any]] = []
    for path in tables:
        for batch in iter_row_batches(path, batch_size=512):
            rows.extend(batch)
    return rows


def native_qa_id(unified_question_id: str) -> str:
    """The native question id the recovery derives: ``qa_`` plus the question id's hash prefix."""
    if not isinstance(unified_question_id, str) or not unified_question_id:
        raise CombinedPreparationError("a unified question id must be a non-empty string")
    return _QA_ID_PREFIX + sha256_text(unified_question_id)[:16]


def _index_qa(qa: Sequence[QARecord]) -> dict[str, QARecord]:
    """Index the recovered QA records by id; a repeated id makes every join ambiguous."""
    index: dict[str, QARecord] = {}
    for record in qa:
        if record.qa_id in index:
            raise CombinedPreparationError(f"QA record {record.qa_id} appears more than once in the record file")
        index[record.qa_id] = record
    return index


def _index_images(images: Sequence[ImageRecord]) -> dict[str, ImageRecord]:
    """Index the recovered image records by id; a repeated id makes every join ambiguous."""
    index: dict[str, ImageRecord] = {}
    for image in images:
        if image.image_id in index:
            raise CombinedPreparationError(f"image record {image.image_id} appears more than once in the record file")
        index[image.image_id] = image
    return index


def _join_package_rows(
    qa: Sequence[QARecord], unified_qa: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The unified rows whose native question was recovered, plus the native-to-unified id map.

    Refuses two unified questions that map to one native id and a recovered record with no
    unified row, so a set can never be built from a partial join.
    """
    qa_by_id = _index_qa(qa)
    unified_by_native: dict[str, str] = {}
    eligible: list[dict[str, Any]] = []
    for row in unified_qa:
        question_id = row.get("question_id")
        if not isinstance(question_id, str) or not question_id:
            raise CombinedPreparationError("a unified QA row carries no question_id")
        native = native_qa_id(question_id)
        previous = unified_by_native.get(native)
        if previous is not None and previous != question_id:
            raise CombinedPreparationError(
                f"unified questions {previous!r} and {question_id!r} both map to the native id {native}"
            )
        unified_by_native[native] = question_id
        if native in qa_by_id:
            eligible.append(dict(row))
    missing = sorted(set(qa_by_id) - set(unified_by_native))
    if missing:
        raise CombinedPreparationError(
            f"{len(missing)} recovered QA record(s) have no unified QA row, first {missing[0]}"
        )
    if not eligible:
        raise CombinedPreparationError("the recovered package holds no QA row to build the combined sets from")
    return eligible, unified_by_native


def _records_for_rows(
    rows: Sequence[Mapping[str, Any]], qa_by_id: Mapping[str, QARecord], *, where: str
) -> list[QARecord]:
    """The recovered QA records one unified selection names, sorted by native id."""
    records: list[QARecord] = []
    for row in rows:
        question_id = row["question_id"]
        record = qa_by_id.get(native_qa_id(question_id))
        if record is None:
            raise CombinedPreparationError(f"{where}: selected question {question_id!r} has no recovered QA record")
        records.append(record)
    records.sort(key=lambda record: record.qa_id)
    return records


def _images_for_records(
    records: Sequence[QARecord], image_by_id: Mapping[str, ImageRecord], *, where: str
) -> list[ImageRecord]:
    """The recovered image records a QA selection references, sorted by native id."""
    images: list[ImageRecord] = []
    for image_id in sorted({record.image_id for record in records}):
        image = image_by_id.get(image_id)
        if image is None:
            raise CombinedPreparationError(f"{where}: selected QA record names image {image_id}, absent from records")
        images.append(image)
    return images


# --- Manifest blocks -------------------------------------------------------------------------------


def prompt_file_text(combined: CombinedConfig) -> str:
    """The prompt file's content: exactly the config text, so the file and prompt hashes agree.

    Rollout and evaluation both trim the edges of the text they read, so a trailing newline would only
    make the two recorded hashes disagree for no behavioral gain.
    """
    return combined.system_prompt


def _prompt_block(combined: CombinedConfig) -> dict[str, Any]:
    """The prompt identity every manifest repeats: the file, its hashes and its version."""
    return {
        "path": PROMPT_RELATIVE,
        "sha256": sha256_text(combined.system_prompt),
        "file_sha256": sha256_text(prompt_file_text(combined)),
        "prompt_version": combined.prompt_version,
    }


def _write_prompt_file(export: Path, combined: CombinedConfig) -> dict[str, Any]:
    """Write the one prompt file the rollout and evaluation stages send verbatim."""
    path = export / PROMPT_RELATIVE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(prompt_file_text(combined), encoding="utf-8")
    return file_entry(export, path)


def _manifest_header(
    *,
    dataset: Mapping[str, Any],
    config_path: str,
    config_sha256: str,
    combined_config_path: str,
    combined_config_sha256: str,
    config_hash: str,
    combined: CombinedConfig,
) -> dict[str, Any]:
    """The block every combined manifest repeats: dataset, both configs, the hash and the prompt."""
    return {
        "manifest_version": MANIFEST_VERSION,
        "preparation_version": PREPARATION_VERSION,
        "dataset": dict(dataset),
        "config": {"path": config_path, "sha256": config_sha256},
        "combined_config": {"path": combined_config_path, "sha256": combined_config_sha256},
        "config_hash": config_hash,
        "system_prompt": _prompt_block(combined),
        "rollout": combined.rollout.to_mapping(),
    }


def _record_entries(export_dir: Path, recovered: RecoveredUnified) -> dict[str, dict[str, Any]]:
    """The manifest entries of the recovered record files and their own recovery manifest."""
    return {
        "images": file_entry(export_dir, recovered.records_dir / "images.jsonl", rows=recovered.images),
        "qa": file_entry(export_dir, recovered.records_dir / "qa.jsonl", rows=recovered.qa),
        "manifest": file_entry(export_dir, recovered.records_dir / "recovery.manifest.json"),
    }


def _source_split_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    """Per-source, per-split counts of a unified selection, with every split present."""
    counts: dict[str, Counter[str]] = {source: Counter() for source in contract.SOURCES}
    for row in rows:
        source = row["source"]
        if source not in counts:
            raise CombinedPreparationError(f"a unified QA row carries unknown source {source!r}")
        split = row["split"]
        if split not in contract.SPLITS:
            raise CombinedPreparationError(f"a unified QA row carries unknown split {split!r}")
        counts[source][split] += 1
    return {source: {split: counts[source].get(split, 0) for split in contract.SPLITS} for source in contract.SOURCES}


def _images_block(images: Sequence[ImageRecord]) -> dict[str, Any]:
    """A compact digest of every extracted image file (content hashes and sizes)."""
    lines = sorted(f"{image.content.sha256}:{image.content.bytes}" for image in images)
    return {
        "count": len(images),
        "bytes": sum(image.content.bytes for image in images),
        "hashes_sha256": sha256_text("\n".join(lines)),
    }


def _require_dataset_block(dataset: Mapping[str, Any]) -> None:
    """Refuse a dataset block that cannot identify the pinned package."""
    _require_keys(dataset, _DATASET_BLOCK_KEYS, where="preparation dataset block")
    for name in ("repo_id", "revision", "revision_source", "dataset_version", "schema_version"):
        _require_text(dataset[name], where=f"preparation dataset.{name}")
    _require_bool(dataset["private"], where="preparation dataset.private")
    package = _require_mapping(dataset["package"], where="preparation dataset.package")
    _require_keys(package, frozenset({"manifest_sha256", "checksums_sha256"}), where="preparation dataset.package")


# --- Set builders ----------------------------------------------------------------------------------


def _pool_ratios(settings: PoolSettings) -> dict[str, float]:
    """The requested source mix of the pool's curriculum stage."""
    return dict(curriculum_ratios(settings.curriculum))


def _build_pool(
    eligible: Sequence[Mapping[str, Any]],
    qa_by_id: Mapping[str, QARecord],
    *,
    export: Path,
    settings: PoolSettings,
    rows: int,
    header: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Sample and write the mixed RL prompt pool, its manifest and its ids."""
    ratios = _pool_ratios(settings)
    sampling = SamplingConfig(source_ratios=ratios, seed=settings.seed, split="train")
    try:
        result = sample_prompts(eligible, rows, sampling)
    except ValueError as exc:
        raise CombinedPreparationError(f"the package QA rows cannot be sampled into the RL pool: {exc}") from exc
    if len(result.rows) != rows:
        raise CombinedPreparationError(
            f"the {settings.curriculum} pool selected {len(result.rows)} of {rows} requested prompts "
            f"(warnings: {result.report.get('warnings')}); the package lacks enough distinct scenes for this pool"
        )
    realized = result.report["rows_by_source"]
    for source in contract.SOURCES:
        if abs(realized[source] - rows * ratios[source]) > 1:
            raise CombinedPreparationError(
                f"the pool realized {realized[source]} {source} prompt(s) for {rows} rows, off the "
                f"{ratios[source]:.2f} target; one row may drift by at most one"
            )
    selected = _records_for_rows(result.rows, qa_by_id, where="the RL pool")
    path = export / RL_DIR / f"{POOL_STEM}_{rows}.jsonl"
    output = _write_records(export, path, selected, what="QA")
    manifest_path = path.with_name(f"{path.stem}.manifest.json")
    manifest = {
        **dict(header),
        "name": f"{POOL_STEM}_{rows}",
        "request": {
            "rows": rows,
            "curriculum": settings.curriculum,
            "source_ratios": ratios,
            "seed": settings.seed,
            "split": "train",
        },
        "sampler": dict(result.report),
        "output": output,
        "qa_ids": [record.qa_id for record in selected],
        "qa_ids_sha256": _ids_sha256([record.qa_id for record in selected]),
        "unified_question_ids_sha256": result.report["question_id_sha256"],
        "records": dict(records),
        "media": "QA records only; the rollout stage reads records/images.jsonl and passes --data-root <export>",
    }
    write_manifest(manifest_path, manifest)
    return {
        "rows": rows,
        "rows_by_source": {source: realized[source] for source in contract.SOURCES},
        "records": selected,
        "entry": output,
        "manifest_path": manifest_path,
        "manifest_entry": file_entry(export, manifest_path),
    }


def _build_eval_set(
    eligible: Sequence[Mapping[str, Any]],
    qa_by_id: Mapping[str, QARecord],
    image_by_id: Mapping[str, ImageRecord],
    *,
    export: Path,
    settings: EvalSettings,
    per_source: int,
    header: Mapping[str, Any],
) -> dict[str, Any]:
    """Freeze and write one evaluation selection, its images and its self-contained manifest."""
    try:
        selection = build_eval_manifest(
            eligible,
            per_source=per_source,
            seed=settings.seed,
            split=settings.split,
            test_seal=settings.sealed,
        )
        verify_manifest(selection, eligible)
    except ValueError as exc:
        raise CombinedPreparationError(
            f"the package QA rows cannot form the {settings.name} selection: {exc}"
        ) from exc
    realized = selection.manifest["realized"]
    short = {source: (per_source, realized[source]) for source in contract.SOURCES if realized[source] != per_source}
    if short:
        raise CombinedPreparationError(
            f"the {settings.name} selection froze {realized} of {per_source} questions per source; "
            f"shortfall {short}"
        )
    selected = _records_for_rows(selection.rows, qa_by_id, where=f"the {settings.name} selection")
    images = _images_for_records(selected, image_by_id, where=f"the {settings.name} selection")
    scene_groups = sorted({str(row["scene_group_id"]) for row in selection.rows})
    directory = export / EVAL_DIR / settings.name
    qa_output = _write_records(export, directory / "qa.jsonl", selected, what="QA")
    image_output = _write_records(export, directory / "images.jsonl", images, what="image")
    manifest_path = directory / "manifest.json"
    document = {
        **dict(header),
        "file_schema_version": EVAL_MANIFEST_FILE_SCHEMA_VERSION,
        "name": settings.name,
        "split": settings.split,
        "sealed": settings.sealed,
        "final_only": settings.sealed,
        "per_source": per_source,
        "seed": settings.seed,
        "usage": "final_evaluation_after_model_selection" if settings.sealed else "model_selection_diagnostics",
        "manifest": selection.manifest,
        "rows": [dict(row) for row in selection.rows],
        "native_qa_ids": {
            row["question_id"]: native_qa_id(row["question_id"]) for row in selection.rows
        },
        "outputs": {"qa": qa_output, "images": image_output},
        "ids_sha256": {
            "qa": _ids_sha256([record.qa_id for record in selected]),
            "image": _ids_sha256([image.image_id for image in images]),
            "scene_group": _ids_sha256(scene_groups),
        },
        "eval_input": "rows carry the unified question ids; qa.jsonl carries the native QARecord ids",
    }
    write_manifest(manifest_path, document)
    return {
        "settings": settings,
        "selection": selection,
        "records": selected,
        "images": images,
        "scene_groups": set(scene_groups),
        "manifest_path": manifest_path,
        "qa_entry": qa_output,
        "images_entry": image_output,
        "manifest_entry": file_entry(export, manifest_path),
    }


def _halo_inputs(pool_file: str, combined: CombinedConfig) -> dict[str, Any]:
    """The export-relative paths each Halo stage reads, and the data root they need."""
    return {
        "records_images": f"{RECORDS_DIR}/images.jsonl",
        "records_qa": f"{RECORDS_DIR}/qa.jsonl",
        "rl_pool": f"{RL_DIR}/{pool_file}",
        "eval_val": f"{EVAL_DIR}/{combined.eval.name}/qa.jsonl",
        "eval_val_images": f"{EVAL_DIR}/{combined.eval.name}/images.jsonl",
        "eval_val_manifest": f"{EVAL_DIR}/{combined.eval.name}/manifest.json",
        "eval_test": f"{EVAL_DIR}/{combined.test.name}/qa.jsonl",
        "eval_test_images": f"{EVAL_DIR}/{combined.test.name}/images.jsonl",
        "eval_test_manifest": f"{EVAL_DIR}/{combined.test.name}/manifest.json",
        "system_prompt": PROMPT_RELATIVE,
        "data_root": "pass this export directory as --data-root; ImageRecord.storage_path is export-relative",
    }


def build_combined_sets(
    images: Sequence[ImageRecord],
    qa: Sequence[QARecord],
    unified_qa: Sequence[Mapping[str, Any]],
    *,
    recovered: RecoveredUnified,
    export_dir: str | Path,
    dataset: Mapping[str, Any],
    combined: CombinedConfig,
    config_path: str,
    config_sha256: str,
    combined_config_path: str,
    combined_config_sha256: str,
    config_hash: str,
    limit_qa: int | None = None,
    pool_rows: int | None = None,
    eval_per_source: int | None = None,
) -> dict[str, Any]:
    """Build every combined set under ``export_dir`` and seal the preparation manifest.

    The recovered records must already live under ``export_dir`` (the recovery's data root).
    ``pool_rows`` and ``eval_per_source`` override the config for debug runs and are recorded;
    the evaluation sets are frozen from the package's own val and test splits.
    """
    export = Path(export_dir).expanduser().resolve()
    export.mkdir(parents=True, exist_ok=True)
    if Path(recovered.records_dir).resolve() != (export / RECORDS_DIR).resolve():
        raise CombinedPreparationError(
            f"the recovered records live at {recovered.records_dir}, not under {export / RECORDS_DIR}; "
            "recover them with this export directory as the data root"
        )
    if len(images) != recovered.images or len(qa) != recovered.qa:
        raise CombinedPreparationError(
            f"the record inputs hold {len(images)} image(s) and {len(qa)} QA row(s), but recovery wrote "
            f"{recovered.images} and {recovered.qa}; reread the recovered record files"
        )
    _require_dataset_block(dataset)
    prompt_entry = _write_prompt_file(export, combined)
    header = _manifest_header(
        dataset=dataset,
        config_path=config_path,
        config_sha256=config_sha256,
        combined_config_path=combined_config_path,
        combined_config_sha256=combined_config_sha256,
        config_hash=config_hash,
        combined=combined,
    )
    eligible, _ = _join_package_rows(qa, unified_qa)
    qa_by_id = _index_qa(qa)
    image_by_id = _index_images(images)
    record_entries = _record_entries(export, recovered)
    rows = combined.rl_pool.rows if pool_rows is None else pool_rows
    _require_int(rows, where="the RL pool size", minimum=1)
    if eval_per_source is not None:
        _require_int(
            eval_per_source,
            where="--eval-per-source",
            minimum=MIN_PER_SOURCE,
            maximum=MAX_PER_SOURCE,
        )
    pool = _build_pool(
        eligible,
        qa_by_id,
        export=export,
        settings=combined.rl_pool,
        rows=rows,
        header=header,
        records=record_entries,
    )
    eval_sets = []
    for settings in (combined.eval, combined.test):
        eval_sets.append(
            _build_eval_set(
                eligible,
                qa_by_id,
                image_by_id,
                export=export,
                settings=settings,
                per_source=settings.per_source if eval_per_source is None else eval_per_source,
                header=header,
            )
        )
    validation, final = eval_sets
    overlap = sorted(validation["scene_groups"] & final["scene_groups"])
    if overlap:
        raise CombinedPreparationError(
            f"{len(overlap)} scene group(s) appear in both the {validation['settings'].name} and the "
            f"{final['settings'].name} selections, first {overlap[0]!r}; the package splits leak scenes"
        )
    halo_inputs = _halo_inputs(Path(pool["entry"]["path"]).name, combined)
    counts = {
        "records": dict(recovered.manifest["counts"]),
        "qa_by_source_split": _source_split_counts(eligible),
        "pool": {
            "rows": pool["rows"],
            "rows_by_source": pool["rows_by_source"],
            "rows_by_split": {"train": pool["rows"]},
        },
        "eval": {
            entry["settings"].name: {
                "rows": len(entry["selection"].rows),
                "rows_by_source": dict(entry["selection"].manifest["realized"]),
                "split": entry["settings"].split,
                "sealed": entry["settings"].sealed,
            }
            for entry in eval_sets
        },
    }
    ids_sha256 = {
        "pool_qa": _ids_sha256([record.qa_id for record in pool["records"]]),
        "eval": {
            entry["settings"].name: {
                "qa": _ids_sha256([record.qa_id for record in entry["records"]]),
                "image": _ids_sha256([image.image_id for image in entry["images"]]),
                "scene_group": _ids_sha256(sorted(entry["scene_groups"])),
            }
            for entry in eval_sets
        },
        "records_qa": recovered.manifest.get("qa_ids_sha256"),
        "records_images": recovered.manifest.get("image_ids_sha256"),
    }
    artifacts = sorted(
        [
            prompt_entry,
            record_entries["images"],
            record_entries["qa"],
            record_entries["manifest"],
            pool["entry"],
            pool["manifest_entry"],
            *[entry["qa_entry"] for entry in eval_sets],
            *[entry["images_entry"] for entry in eval_sets],
            *[entry["manifest_entry"] for entry in eval_sets],
        ],
        key=lambda entry: entry["path"],
    )
    preparation = {
        **header,
        "limit_qa": limit_qa,
        "overrides": {"pool_rows": pool_rows, "eval_per_source": eval_per_source},
        "counts": counts,
        "ids_sha256": ids_sha256,
        "images": _images_block(images),
        "artifacts": artifacts,
        "halo_inputs": halo_inputs,
    }
    preparation_path = export / PREPARATION_MANIFEST
    write_manifest(preparation_path, preparation)
    manifests = [
        PREPARATION_MANIFEST,
        _relative(export, pool["manifest_path"]),
        *[_relative(export, entry["manifest_path"]) for entry in eval_sets],
    ]
    return {
        "counts": counts,
        "ids_sha256": ids_sha256,
        "paths": halo_inputs,
        "system_prompt": dict(header["system_prompt"]),
        "artifacts": artifacts,
        "manifests": manifests,
        "preparation_manifest": preparation_path,
    }
