"""Dataset card generator for the unified package.

The card is the human entry point: it states the two source partitions, their exact
counts, how each ground truth was built, what the numbers do and do not establish, the
licensing obligations, the structural-difficulty definitions, the schema pointer and how
to load the tables. Every number comes from the generated manifest and statistics, and
no rendered/real training ratio is baked in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def write_dataset_card(
    out_dir: Path,
    *,
    manifest: dict[str, Any],
    stats: dict[str, Any],
    membership: dict[str, Any],
    licenses: dict[str, Any],
) -> Path:
    """Write ``README.md`` (the dataset card) at the package root and return its path."""
    path = out_dir / "README.md"
    path.write_text(
        _render_card(manifest=manifest, stats=stats, membership=membership, licenses=licenses),
        encoding="utf-8",
    )
    return path


def _render_card(
    *,
    manifest: dict[str, Any],
    stats: dict[str, Any],
    membership: dict[str, Any],
    licenses: dict[str, Any],
) -> str:
    sources = manifest["sources"]
    real = membership["sources"]["real"]
    rendered = membership["sources"]["rendered"]
    counts = manifest["counts"]
    real_qa = stats["qa_by_source"].get("real", 0)
    rendered_qa = stats["qa_by_source"].get("rendered", 0)
    real_images = stats["images_by_source"].get("real", 0)
    rendered_images = stats["images_by_source"].get("rendered", 0)
    real_splits = real["images_by_split"]
    rendered_splits = rendered["images_by_split"]
    real_qa_by_split = _qa_by_split(stats, "real")
    rendered_qa_by_split = _qa_by_split(stats, "rendered")
    program = stats.get("program_agreement", {})
    quarantined = counts["quarantined"]
    real_tiers = stats.get("qa_by_confidence_tier", {})
    real_bands = _source_bands(stats, "real")
    rendered_bands = _source_bands(stats, "rendered")
    return f"""---
language:
  - th
license: other
task_categories:
  - visual-question-answering
tags:
  - thai
  - spatial-reasoning
  - visual-question-answering
  - synthetic-annotations
  - private
  - halo-competition
pretty_name: Thai Spatial Reasoning — Unified Real + Rendered
size_categories:
  - 10K<n<100K
configs:
  - config_name: images
    data_files: images/*.parquet
  - config_name: qa
    data_files:
      - split: train
        path: qa/train-*.parquet
      - split: validation
        path: qa/val-*.parquet
      - split: test
        path: qa/test-*.parquet
  - config_name: scenes
    data_files: scenes/*.parquet
  - config_name: quarantine
    data_files: quarantine/*.parquet
---

# Thai Spatial Reasoning — Unified Real + Rendered

A **private** unified dataset for post-training a Thai-native vision-language model on
spatial reasoning. It merges two independently completed image/QA workstreams into one
canonical schema: a frozen **real-photo** partition whose questions were accepted by an
automated vision/verifier pipeline, and a **rendered 3D-scene** partition whose answers
are computed from exact scene geometry. Images are stored once, QA rows carry a typed,
language-independent symbolic answer, and every source-specific field is preserved
verbatim per row.

Built for the White Circle Halo Competition post-training track. Private repository;
no model or dataset is published publicly from it.

## What is inside

| | images | questions |
|---|---:|---:|
| real photos | {real_images:,} | {real_qa:,} |
| rendered 3D scenes | {rendered_images:,} | {rendered_qa:,} |
| **total** | **{counts["images"]:,}** | **{counts["qa"]:,}** |

Rendered scenes carry exact camera, environment and object geometry in the `scenes`
table ({counts["scenes"]:,} rows). {quarantined:,} records that failed a validation check
are preserved in the `quarantine` table with the check that failed; nothing is dropped
silently.

## Source partitions

### Real photos — {sources["real"]["repo"]} @ `{sources["real"]["revision"]}`

- {real_images:,} unique real photographs, {real_qa:,} training-eligible questions
  ({real_qa / max(real_images, 1):.2f} per image), collected from Wikimedia Commons,
  YFCC100M, iNaturalist, Openverse and Open Images under a license allowlist.
- Exact counts by split: train {real_qa_by_split["train"]:,} / validation
  {real_qa_by_split["val"]:,} / test {real_qa_by_split["test"]:,} questions
  ({real_splits.get("train", 0):,} / {real_splits.get("val", 0):,} / {real_splits.get("test", 0):,}
  images).
- Ground truth construction: a frozen four-stage automated pipeline — visual object
  grounding with Thai labels and boxes, independent localization verification,
  deterministic functional-program construction and Thai verbalization, then semantic
  answer verification. Symbolic answers were never overridden by the verbalizer.
- **The real-image questions are automated verifier accepts, not human-verified ground
  truth.** No annotation-accuracy percentage is claimed, and the published heuristic
  confidence tier (`high` on {real_tiers.get("high", 0):,} questions) is not a calibrated
  probability of correctness. The silver assessments in the source card are small,
  abstention-heavy and do not establish an accuracy figure.
- Program re-execution against the published grounding boxes as a consistency check:
  {program.get("agreed", 0):,} of {program.get("executed", 0):,} executable programs agree
  with their stored answer; disagreements were quarantined and are reported in
  `metadata/quality_report.md`. This is consistency, not independent truth.
- The partition is Thai-heavy; it was not balanced after the freeze. Conditional
  counting, logical exclusion and metric depth are not part of it.

### Rendered 3D scenes — {sources["rendered"]["repo"]} @ `{sources["rendered"]["revision"]}`

- {rendered_images:,} Blender/Cycles renders of 3–7 objects on a ground plane,
  {rendered_qa:,} questions (one easy and one hard per image), 512×512.
- Split by scene index (the source's own rule), so every scene sits in exactly one split:
  train {rendered_qa_by_split["train"]:,} / validation {rendered_qa_by_split["val"]:,} /
  test {rendered_qa_by_split["test"]:,} questions
  ({rendered_splits.get("train", 0):,} / {rendered_splits.get("val", 0):,} / {rendered_splits.get("test", 0):,}
  images).
- Ground truth construction: **deterministic**. The scene description fixes every object's
  position, pixel centre and camera depth; the answer, the arrow chain and the Thai
  answer text were re-derived from that geometry for every published row, and the chain
  order, relation word and object names had to match. Rendered answers are exact for the
  generated scene.
- The images are rendered, not photographed: no real-world depth or camera calibration of
  a photographed scene is implied, and the photographic background is a CC0 HDRI.
- Thai reasoning traces are available for every rendered question. The real partition has
  no Thai reasoning trace; `reasoning_trace_th` is null for it and must not be invented
  from the answer.

## Schema in one page

Full documentation: `metadata/schema.md` (human) and `metadata/schema.json` (machine).

| table | path | key |
|---|---|---|
| images | `images/*.parquet` | `image_id` |
| qa | `qa/train-*.parquet`, `qa/val-*.parquet`, `qa/test-*.parquet` | `question_id` |
| scenes | `scenes/*.parquet` | `scene_id` |
| quarantine | `quarantine/*.parquet` | — |

Rows keep these distinctions explicit, because merging the two pipelines otherwise
conflates them:

- **Reference frame** — `image_plane` means the viewer's left/right/up/down in the
  picture; `scene_depth` means camera-space front/behind; `object` and `mixed` are also
  possible. A rendered front/behind answer is `scene_depth`; a real above/below answer is
  `image_plane`.
- **Ordered vs set** — `ordered` compares a sequence (order is the answer); `set` compares
  unordered items (two independent facts).
- **2D ordering vs 3D depth order** — real ordering is image-plane vertical/horizontal
  order; rendered ordering is explicitly on the image x axis or on camera depth.
- **Apparent size vs physical size** — real size comparisons are apparent bbox area in the
  picture, never claimed physical size.
- **Structural vs empirical difficulty** — see below.
- **Deterministic geometry vs heuristic annotation** — `ground_truth_method` is
  `deterministic_scene_geometry` for rendered rows and
  `automated_vlm_verification_tier_b` for real rows, and `confidence_tier` marks
  `exact` only for geometry-derived answers.

`answer_symbolic` is a JSON object whose `kind` matches `answer_type`; object labels are
Thai surfaces in `label_th`, and the symbolic ids are language-independent. Source-specific
metadata (`program_json`, `verification_json`, grounding confidences, `answer_parts`, scene
level, …) is kept in `source_metadata_json` and must not be assumed stable.

## Structural difficulty

`structural_difficulty` is the complexity of the question, **not** how often a model gets
it right.

- Real rows keep the source's own computed band (`elementary` / `intermediate` /
  `compositional`) from object-search size and spatial-constraint count:
  {_render_counts(real_bands)}.
- Rendered rows derive the band from the question's operation count:
  `elementary` for one relation, `intermediate` for a two-hop reference or a two-axis
  answer, `compositional` for ordering all objects:
  {_render_counts(rendered_bands)}.

`empirical_difficulty` is null in this release. It is filled from about eight policy
rollouts per question during training calibration; until then the rendered/real reliability
asymmetry above is the only quality signal, and real-image all-zero reward groups may
reflect annotation errors rather than difficulty.

## Source ratios are not baked in

The package deliberately contains no rendered/real training ratio. The combined training
pipeline samples from these tables at training time (75/25 rendered/real is the initial
hypothesis, with 90/10 and 60/40 curriculum variants), and reports the realized
distributions. Do not read this card as prescribing a mixture.

## Splits and leakage

Both partitions keep scene-level isolation. Real splits are assigned per near-duplicate
group before questions are flattened, so one photo group cannot appear in two splits.
Rendered splits follow the scene index, so every rendered scene sits in one split. The
two partitions cannot leak into each other: their scenes are disjoint. Scene groups
crossing splits in this release: {len(stats.get("group_isolation_violations", []))}.
Fixed evaluation manifests are built separately from the `val` split and the `test` split
stays sealed for the final evaluation after model selection.

## Licensing and attribution

The package is **not** under a blanket permissive license (`license: other`); each image
row carries its own terms.

- Real photos: CC BY 2.0/2.5/3.0/4.0, CC BY-SA 2.0/3.0/4.0, CC0 and public domain.
  Every row keeps `license_id`, `license_name`, `license_url`, `license_decision`,
  `attribution_text`, `author`, `credit` and `source_page_url`. Redistribution must keep
  them. {licenses.get("share_alike_obligation", "")}
- Rendered scenes: generated from Poly Haven CC0 models, HDRI backgrounds and floor
  textures; credit {sources["rendered"]["repo"]} for the rendered partition.
- Image license counts: {_render_counts(stats.get("images_by_license", {}))}.

## Intended use and limitations

Intended: SFT and offline GRPO for Thai spatial reasoning, and evaluation of the same.
The unified tables are the single home of the data; Halo training rows are exported from
them (`metadata/halo_adapter.md`). See `metadata/quality_report.md` for the full
validation and exclusion report.

Do not use this dataset as a human-verified spatial-reasoning benchmark, as a claim of
real-image annotation accuracy, or as evidence of real-world metric depth. Schema validity
is not annotation correctness. The real partition carries automated-verifier noise; the
rendered partition tests template-generated composition on synthetic scenes.

## Load it

```python
from datasets import Image, load_dataset

REPO = "SmartWhatt/thai-spatial-unified"
images = load_dataset(REPO, "images", split="train").cast_column("image", Image())
qa = load_dataset(REPO, "qa", split="validation")
by_id = {{row["image_id"]: row for row in images}}
row = qa[0]
print(row["source"], row["question_th"], by_id[row["image_id"]]["image"].size)
```

`metadata/loading_example.py` is the runnable version; QA tables are small, so load a QA
split first and only the images you need when bandwidth matters. `metadata/checksums.json`
pins every file; `metadata/manifest.json` holds the source revisions, counts and version.

## Version

- Dataset version: `{manifest["dataset_version"]}`
- Schema version: `{manifest["schema_version"]}`
- Sources: real `{sources["real"]["revision"]}`, rendered `{sources["rendered"]["revision"]}`
- Private repository, built for the White Circle Halo Competition; nothing here is a
  public benchmark or a human-verified ground truth.
"""


def _qa_by_split(stats: dict[str, Any], source: str) -> dict[str, int]:
    """Per-split QA counts of one source (the build reports split counts combined)."""
    by_source = stats.get("qa_by_source_and_split", {}).get(source, {})
    if by_source:
        return {"train": by_source.get("train", 0), "val": by_source.get("val", 0), "test": by_source.get("test", 0)}
    return {"train": 0, "val": 0, "test": 0}


def _source_bands(stats: dict[str, Any], source: str) -> dict[str, int]:
    """Structural bands of one source."""
    return stats.get("qa_by_structural_difficulty_by_source", {}).get(source, {})


def _render_counts(counts: dict[str, int]) -> str:
    """Render a count map as ``name count`` pairs."""
    if not counts:
        return "none"
    return ", ".join(f"{name} {count:,}" for name, count in counts.items())
