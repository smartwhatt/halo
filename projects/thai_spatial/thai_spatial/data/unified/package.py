"""Package metadata writer for the unified dataset.

Takes the builder's report and writes the files a published dataset owes its users:
the version manifest, per-file checksums, statistics, the source membership manifest,
the machine and human schema documentation, the licensing summary, the quality and
exclusion report, the loading example and the Halo-adapter reference. The dataset card
is written separately by `dataset_card.write_dataset_card`, after these files exist.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from . import contract
from .build import BuildResult

#: The package-relative directory holding the generated metadata.
METADATA_DIR = "metadata"

#: Files this writer owns; the checksum pass covers every package file except itself.
METADATA_FILES = (
    "manifest.json",
    "checksums.json",
    "stats.json",
    "source_membership.json",
    "schema.json",
    "schema.md",
    "quality_report.md",
    "licenses.json",
    "loading_example.py",
    "halo_adapter.md",
)


@dataclass
class PackageMetadata:
    """The computed metadata blocks other steps (card, publication, tests) read."""

    manifest: dict[str, Any]
    checksums: dict[str, Any]
    stats: dict[str, Any]
    membership: dict[str, Any]
    licenses: dict[str, Any]


def write_package_metadata(result: BuildResult, *, code_version: str | None = None) -> PackageMetadata:
    """Write every metadata file and return the blocks it wrote."""
    out = result.out_dir
    metadata_dir = out / METADATA_DIR
    metadata_dir.mkdir(parents=True, exist_ok=True)
    files = _describe_table_files(out, result.table_files)
    membership = _source_membership(result)
    licenses = _license_block(result.stats)
    stats = dict(result.stats)
    stats["package"] = {
        "dataset_version": result.dataset_version,
        "schema_version": contract.UNIFIED_SCHEMA_VERSION,
        "counts": result.counts,
        "splits": result.splits,
    }
    manifest = {
        "dataset_version": result.dataset_version,
        "schema_version": contract.UNIFIED_SCHEMA_VERSION,
        "dataset_name": "thai-spatial-unified",
        "created_for": "White Circle Halo Competition — post-training track (Thai spatial reasoning)",
        "seed": result.stats.get("seed"),
        "sources": result.sources,
        "counts": result.counts,
        "splits": result.splits,
        "quarantined": result.quarantined,
        "files": files,
        "totals": {
            "files": len(files),
            "bytes": sum(entry["bytes"] for entry in files),
            "rows": sum(entry["rows"] for entry in files),
        },
        "split_policy": _split_policy(),
        "code": {
            "builder": "thai_spatial.data.unified.build.build_unified_dataset",
            "contract_version": contract.UNIFIED_SCHEMA_VERSION,
            "code_version": code_version or "unknown",
        },
        "checksums_file": "metadata/checksums.json",
        "notes": [
            "Real-image QA are automated Tier B verifier accepts, not human-verified ground truth.",
            "Rendered-image answers are computed from the 3D scene, so they are exact geometry, not human labels.",
            "empirical_difficulty is null until policy rollouts calibrate it; "
            "structural difficulty is not empirical difficulty.",
            "Training-time source ratios are chosen by the sampler, not baked into this dataset.",
        ],
    }
    _write_json(metadata_dir / "manifest.json", manifest)
    _write_json(metadata_dir / "stats.json", stats)
    _write_json(metadata_dir / "source_membership.json", membership)
    _write_json(metadata_dir / "licenses.json", licenses)
    _write_json(metadata_dir / "schema.json", _schema_document())
    (metadata_dir / "schema.md").write_text(_schema_markdown(), encoding="utf-8")
    (metadata_dir / "quality_report.md").write_text(_quality_report(result, stats), encoding="utf-8")
    (metadata_dir / "loading_example.py").write_text(_loading_example(), encoding="utf-8")
    (metadata_dir / "halo_adapter.md").write_text(_halo_adapter_reference(), encoding="utf-8")
    checksums = write_package_checksums(out)
    return PackageMetadata(
        manifest=manifest, checksums=checksums, stats=stats, membership=membership, licenses=licenses
    )


def verify_package_files(out_dir: Path) -> dict[str, str]:
    """Recompute the package checksums and raise if ``checksums.json`` disagrees."""
    recorded = json.loads((out_dir / METADATA_DIR / "checksums.json").read_text(encoding="utf-8"))
    actual = write_package_checksums(out_dir, write=False)
    recorded_files = recorded["files"]
    missing = sorted(set(recorded_files) - set(actual["files"]))
    extra = sorted(set(actual["files"]) - set(recorded_files))
    changed = sorted(
        path for path in set(recorded_files) & set(actual["files"]) if recorded_files[path] != actual["files"][path]
    )
    if missing or extra or changed:
        raise ValueError(f"checksum mismatch: missing {missing}, unexpected {extra}, changed {changed}")
    return recorded_files


def _describe_table_files(out: Path, table_files: dict[str, list[Path]]) -> list[dict[str, Any]]:
    """Relative path, rows, bytes and sha256 for every table shard."""
    files: list[dict[str, Any]] = []
    for table in sorted(table_files):
        for path in sorted(table_files[table]):
            parquet = pq.ParquetFile(path)
            files.append(
                {
                    "path": str(path.relative_to(out)),
                    "table": table,
                    "rows": parquet.metadata.num_rows,
                    "bytes": path.stat().st_size,
                    "sha256": _file_sha256(path),
                }
            )
    return files


def write_package_checksums(out_dir: Path, *, write: bool = True) -> dict[str, Any]:
    """Hash every immutable package file, and optionally write ``metadata/checksums.json``.

    The checksum file and the post-verification publication record are excluded: neither can
    hash itself, and the publication record is written after the checksums are verified.
    """
    files: dict[str, str] = {}
    for path in sorted(out_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = str(path.relative_to(out_dir))
        if relative in (f"{METADATA_DIR}/checksums.json", f"{METADATA_DIR}/publication.json"):
            continue
        files[relative] = _file_sha256(path)
    canonical = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload = {
        "algorithm": "sha256",
        "package_sha256": hashlib.sha256(canonical).hexdigest(),
        "files": files,
    }
    if write:
        _write_json(out_dir / METADATA_DIR / "checksums.json", payload)
    return payload


def _source_membership(result: BuildResult) -> dict[str, Any]:
    """Per-source counts, split counts, quality tags and a hash of the published question ids."""
    stats = result.stats
    membership: dict[str, Any] = {
        "schema_version": contract.UNIFIED_SCHEMA_VERSION,
        "dataset_version": result.dataset_version,
        "sources": {},
    }
    for source, source_info in result.sources.items():
        split_counts = dict(stats["images_by_source_and_split"].get(source, {}))
        membership["sources"][source] = {
            "repo": source_info["repo"],
            "revision": source_info["revision"],
            "images": stats["images_by_source"].get(source, 0),
            "qa": stats["qa_by_source"].get(source, 0),
            "images_by_split": split_counts,
            "ground_truth_method": _source_ground_truth(source),
            "quality_tags": _tags_for_source(stats, source),
            "question_id_set_sha256": _question_id_hash(result, source),
        }
    membership["quarantine_reasons"] = dict(sorted(stats["quarantine_reasons"].items()))
    membership["duplicate_images_across_sources"] = stats["duplicate_sha_across_sources"]
    membership["duplicate_images_within_source"] = stats["duplicate_sha_within_source"]
    membership["near_duplicate_pairs_not_in_one_scene_group"] = {
        "count": stats["near_duplicate_pair_count"],
        "sample": stats["near_duplicate_pairs"][:50],
    }
    return membership


def _question_id_hash(result: BuildResult, source: str) -> str:
    """A stable hash over the source's published question ids, sorted."""
    ids = sorted(_question_ids_for(result.out_dir, source))
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def _question_ids_for(out_dir: Path, source: str) -> list[str]:
    """Read the published question ids of one source, split by split, without loading images."""
    ids: list[str] = []
    for path in sorted((out_dir / "qa").glob("*.parquet")):
        table = pq.read_table(path, columns=["source", "question_id"])
        for row_source, question_id in zip(
            table.column("source").to_pylist(), table.column("question_id").to_pylist(), strict=True
        ):
            if row_source == source:
                ids.append(str(question_id))
    return ids


def _source_ground_truth(source: str) -> str:
    """The ground-truth construction of one source."""
    return {
        contract.SOURCE_REAL: "automated_vlm_verification_tier_b",
        contract.SOURCE_RENDERED: "deterministic_scene_geometry",
    }[source]


def _tags_for_source(stats: dict[str, Any], source: str) -> dict[str, int]:
    """Quality-tag counts for one source."""
    return dict(stats.get("qa_by_quality_tag_by_source", {}).get(source, {}))


def _license_block(stats: dict[str, Any]) -> dict[str, Any]:
    """The licensing summary and the redistribution obligations of the package."""
    return {
        "package_license": "other",
        "package_license_reason": (
            "Per-row image licenses: the real-image partition mixes CC BY, CC BY-SA, CC0 and public-domain "
            "sources, and the rendered partition derives from CC0 Poly Haven assets. Redistribution must keep "
            "each row's license_id, license_url, attribution_text and source_page_url."
        ),
        "image_licenses": stats["images_by_license"],
        "real_image_attribution_columns": [
            "license_id",
            "license_name",
            "license_url",
            "license_decision",
            "attribution_text",
            "author",
            "credit",
            "source_page_url",
        ],
        "rendered_image_terms": (
            "Generated with Blender/Cycles from Poly Haven CC0 models, HDRI backgrounds and floor textures. "
            "Credit Gal1leo2425/Thai-Spatial-3D for the rendered partition."
        ),
        "share_alike_obligation": (
            "CC BY-SA rows make any external redistribution of the real-image partition share-alike; the "
            "repository is private and the competition submission discloses this."
        ),
    }


def _schema_document() -> dict[str, Any]:
    """A machine-readable description of the three public tables and their value domains."""
    return {
        "schema_version": contract.UNIFIED_SCHEMA_VERSION,
        "tables": {
            "images": {
                "path": "images/*.parquet",
                "key": "image_id",
                "columns": list(contract.IMAGE_COLUMNS),
                "notes": "One row per unique image, stored once; image bytes live only here.",
            },
            "qa": {
                "path": "qa/{train,val,test}-*.parquet",
                "key": "question_id",
                "columns": list(contract.QA_COLUMNS),
                "notes": "One row per eligible question; join to images on image_id.",
            },
            "scenes": {
                "path": "scenes/*.parquet",
                "key": "scene_id",
                "columns": list(contract.SCENE_COLUMNS),
                "notes": "Rendered scenes only: exact camera, environment and object geometry.",
            },
            "quarantine": {
                "path": "quarantine/*.parquet",
                "key": None,
                "columns": list(contract.EXCLUSION_COLUMNS),
                "notes": "Excluded records with the check that failed; nothing is dropped silently.",
            },
        },
        "value_domains": {
            "source": list(contract.SOURCES),
            "split": list(contract.SPLITS),
            "answer_type": list(contract.ANSWER_TYPES),
            "reference_frame": list(contract.REFERENCE_FRAMES),
            "task_type": list(contract.TASK_TYPES),
            "structural_difficulty": list(contract.STRUCTURAL_BANDS),
            "ground_truth_method": list(contract.GROUND_TRUTH_METHODS),
            "confidence_tier": list(contract.CONFIDENCE_TIERS),
            "domain": list(contract.DOMAINS),
        },
        "id_conventions": {
            "image_id": "<source>:<source image id>",
            "question_id": "<source>:<source question id>",
            "scene_group_id": "<source>:<near-duplicate group or scene id>",
        },
        "symbolic_answer": {
            "direction": (
                "{kind: direction, value: left|right|above|below|front|behind, frame: image_plane|scene_depth|object}"
            ),
            "ordered": "{kind: ordered, frame, axis, items: [{symbolic, label_th}, ...], direction?}",
            "set": "{kind: set, frame, items: [{symbolic, label_th}, ...]}",
            "label": "{kind: label, value: <symbolic id>, label_th}",
            "boolean": "{kind: boolean, value: bool}",
            "count": "{kind: count, value: int}",
        },
    }


def _schema_markdown() -> str:
    """The human schema page, one fact per line."""
    return """# Unified schema

The package holds one canonical schema for two source partitions, plus a quarantine table
for records that failed a validation check. Nothing source-specific is normalized away:
each table keeps its original identifiers and fields in `provenance_json` and
`source_metadata_json`.

## Tables

| table | path | key | notes |
|---|---|---|---|
| images | `images/*.parquet` | `image_id` | one row per unique image; image bytes live only here |
| qa | `qa/<split>-*.parquet` | `question_id` | one row per eligible question; join `images` on `image_id` |
| scenes | `scenes/*.parquet` | `scene_id` | rendered scenes only: camera, environment and object geometry |
| quarantine | `quarantine/*.parquet` | — | excluded records and the check that failed |

## Identifiers

- `image_id` = `<source>:<source image id>` (`real:img_…`, `rendered:sp3d_…`).
- `question_id` = `<source>:<source question id>` (`rendered:sp3d_…:easy`).
- `scene_group_id` = `<source>:<near-duplicate group or scene id>`; splits are assigned per
  scene group, so a group never crosses splits.

## Keeping semantics apart

| column | what it distinguishes |
|---|---|
| `reference_frame` | `image_plane` (the picture) vs `scene_depth` (camera-space front/behind) vs `object` vs `mixed` |
| `answer_type` | `ordered` compares a sequence; `set` compares unordered items |
| `task_type` | `relative_position`, `ordering`, `depth_order`, `multi_hop`, … |
| `structural_difficulty` | complexity of the question, never empirical success |
| `empirical_difficulty` | policy-success calibration; null until rollout calibration runs |
| `ground_truth_method` | `deterministic_scene_geometry` (rendered) vs `automated_vlm_verification_tier_b` (real) |
| `confidence_tier` | `exact` (geometry-derived) vs heuristic VLM tiers, never human-verified confidence |

`answer_symbolic` is a JSON object whose `kind` matches `answer_type`; item surfaces are
Thai labels in `label_th`, and the symbolic ids are language-independent (object indices
for rendered scenes, grounding object ids for real photos). `answer_entities_json` records
the question-local subject/reference anchors when the annotator kept them.

## Source metadata

`source_metadata_json` is lossless source passthrough: the real partition keeps its
`program_json`, `verification_json`, `symbolic_surfaces_json`, grounding confidences and
subset membership booleans; the rendered partition keeps `answer_parts`, the scene level
and the question template type. Do not parse it as a stable API beyond the fields the
source's own card documents.
"""


def _quality_report(result: BuildResult, stats: dict[str, Any]) -> str:
    """The human validation, exclusion and leakage report."""
    program = stats["program_agreement"]
    lines = [
        "# Quality, validation and exclusion report",
        "",
        f"Dataset version `{result.dataset_version}`, contract `{contract.UNIFIED_SCHEMA_VERSION}`.",
        "",
        "## Counts",
        "",
        f"- Published images: **{result.counts['images']}** (real {stats['images_by_source'].get('real', 0)}, "
        f"rendered {stats['images_by_source'].get('rendered', 0)}).",
        f"- Published questions: **{result.counts['qa']}** (real {stats['qa_by_source'].get('real', 0)}, "
        f"rendered {stats['qa_by_source'].get('rendered', 0)}).",
        f"- Rendered scenes: {result.counts['scenes']}.",
        f"- Quarantined records: {result.counts['quarantined']}.",
        f"- Real images without any eligible question: {stats['images_without_qa']}.",
        "",
        "## Validation performed on every eligible record",
        "",
        "- image bytes decode, dimensions match the source record and content hash matches;",
        "- QA joins to a published image; `question_id`/`image_id` are unique and namespaced;",
        "- symbolic answer validates against its declared `answer_type` shape;",
        "- Thai answer text and question are non-empty and script-checked by the source adapters;",
        "- real records: the functional program re-executes against the published grounding boxes and agrees "
        "with the stored symbolic answer;",
        "- rendered records: the answer re-derives from the exact 3D scene geometry and the gold Thai answer "
        "text matches the object chain and relation word;",
        "- split isolation: no scene group crosses splits (see below);",
        "- duplicate and near-duplicate image detection within and across sources.",
        "",
        "Real-image program re-execution:",
        "",
        "| checked | executed | agreed | disagreement | not executable | symbolic invalid |",
        "|---|---|---|---|---|---|",
        (
            f"| {program.get('total', 0)} | {program.get('executed', 0)} | {program.get('agreed', 0)} | "
            f"{program.get('disagreement', 0)} | {program.get('not_executable', 0)} | "
            f"{program.get('symbolic_invalid', 0)} |"
        ),
        "",
        "Agreement between executable programs and stored answers is a consistency check, not independent "
        "evidence of correctness: the boxes and the program come from the same automated annotation stage.",
        "",
        "## Exclusions and quarantine",
        "",
        "Quarantined records are preserved in `quarantine/*.parquet` with the failed check and the record's own "
        "question/answer where available. They are not silently dropped.",
        "",
    ]
    reasons = stats["quarantine_reasons"]
    if reasons:
        lines += ["| source:reason | records |", "|---|---|"]
        lines += [f"| {reason} | {count} |" for reason, count in reasons.items()]
        lines.append("")
    else:
        lines += ["No record was quarantined.", ""]
    lines += [
        "## Leakage prevention",
        "",
        _split_policy(),
        "",
        f"- Scene groups crossing splits: {len(stats['group_isolation_violations'])} "
        f"({stats['group_isolation_violations'] or 'none'}).",
        f"- Exact duplicate images across sources: {len(stats['duplicate_sha_across_sources'])}.",
        f"- Exact duplicate images within a source: {len(stats['duplicate_sha_within_source'])}.",
        f"- Perceptual near-duplicate pairs outside one declared scene group: {stats['near_duplicate_pair_count']}.",
        "",
        "## What this report does not establish",
        "",
        "- It is not a human-verified accuracy figure. Real-image QA are automated verifier accepts; no "
        "calibrated accuracy exists for the frozen real partition.",
        "- Rendered answers are exact for the generated scene, but that does not make every generated "
        "question a good training question; the source card's template caveats still apply.",
        "- Schema validity is not annotation correctness.",
        "",
    ]
    return "\n".join(lines)


def _split_policy() -> str:
    """The split policy statement shared by manifest and report."""
    return (
        "Splits are preserved from each source partition where they are scene-group isolated. The real "
        "partition assigns splits by near-duplicate group; the rendered partition splits by scene index, so "
        "every rendered scene family sits in one split. The dataset publishes no rebuilt split; the two "
        "independent partitions cannot leak into each other because their scenes are disjoint. Evaluation "
        "manifests are fixed separately and never tuned on this package."
    )


def _loading_example() -> str:
    """A runnable example that joins the tables and casts images."""
    return '''"""Load the unified dataset and join QA rows to their images."""

from datasets import Image, load_dataset

REPO = "SmartWhatt/thai-spatial-unified"


def load_tables() -> tuple:
    images = load_dataset(REPO, "images", split="train")
    if not isinstance(images.features["image"], Image):
        images = images.cast_column("image", Image())
    qa_train = load_dataset(REPO, "qa", split="train")
    qa_val = load_dataset(REPO, "qa", split="validation")
    qa_test = load_dataset(REPO, "qa", split="test")
    return images, qa_train, qa_val, qa_test


def main() -> None:
    images, qa_train, qa_val, qa_test = load_tables()
    by_id = {row["image_id"]: row for row in images}
    print({"images": len(images), "train": len(qa_train), "val": len(qa_val), "test": len(qa_test)})
    for row in qa_train.select(range(3)):
        image = by_id[row["image_id"]]["image"]
        print(row["source"], row["question_id"], row["question_th"], image.size)


if __name__ == "__main__":
    main()
'''


def _halo_adapter_reference() -> str:
    """How to turn these tables into Halo training rows."""
    return """# Halo adapter reference

The unified tables are the source of truth; Halo training rows are built from them, never
stored twice.

- SFT image rows: `projects/thai_spatial/thai_spatial/data/export/halo_sft.py` builds
  `{"messages": [...], "images": [path]}` rows, one `{"type": "image"}` placeholder per image.
- Offline-GRPO image rows: `projects/thai_spatial/thai_spatial/data/export/halo_offline_grpo.py`
  builds `{"prompt": [...], "completions": [...], "rewards": [...], "images": [path]}` groups.
  Halo's offline image path fills the prompt's bare image placeholder from the one-element
  `images` list, and a completion carrying an image is refused.
- The combined source-aware sampler selects question ids from these tables at training time
  (`thai_spatial/data/unified/sampling.py`); the published package deliberately bakes in no
  rendered/real ratio.
- Evaluation manifests are built by `thai_spatial/data/unified/evaluation.py` from the fixed
  `val` split; the `test` split stays sealed for the final evaluation after model selection.

Answer contract to train against: a visible Thai reasoning trace, then the final answer in
`<answer>…</answer>`. Real-image questions answer a direction/boolean/label/ordered value;
rendered questions answer a direction (optionally with the object chain) or an ordered chain
of object names, and the reward normalizes the arrow, bracket and sentence forms
(`thai_spatial/rewards/rendered.py`, `thai_spatial/rewards/normalization.py`).
"""


def _write_json(path: Path, payload: Any) -> None:
    """Write deterministic UTF-8 JSON with a trailing newline."""
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _file_sha256(path: Path) -> str:
    """Stream one file's sha256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
