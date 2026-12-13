---
license: other
language:
  - th
task_categories:
  - visual-question-answering
size_categories:
  - 10K<n<100K
pretty_name: Thai Spatial Reasoning — Frozen Real-Image Partition
tags:
  - thai
  - spatial-reasoning
  - visual-question-answering
  - synthetic-annotations
  - private
configs:
  - config_name: images
    data_files: images/*.parquet
  - config_name: qa
    data_files: qa/*.parquet
  - config_name: audit
    data_files: audit/*.parquet
  - config_name: medium_hard_train
    data_files: eval/medium_hard_train.parquet
  - config_name: medium_hard_test
    data_files: eval/medium_hard_test.parquet
---

# Thai Spatial Reasoning — Frozen Real-Image Partition

This is a **private, synthetically annotated** real-image dataset for Thai spatial
reasoning. It is the frozen real-image deliverable for the Halo competition work:
no further paid image grounding or bulk annotation was performed after the freeze.

The questions were accepted by an automated Mistral vision/verifier pipeline. They
**are not human-verified ground truth**, and no annotation-accuracy percentage is
claimed. Heuristic confidence scores are not calibrated probabilities of correctness.

## Scope

- **Annotated images:** 15,843 unique real photographs; 15,840 have at least one training-eligible QA
- **Accepted questions:** 30,340 total
- **Default training-eligible questions:** 30,340
- **Audit-only excluded questions:** 34 invalid symbolic/ambiguous-answer records
- **Questions per question-bearing image:** 1.92
- **Source split:** 28,446 Thai / 1,828 general / 66 Thai-context questions
- **Image domains:** 14,856 Thai real / 987 general real
- **Near-duplicate-group splits:** train / validation / test, assigned before QA flattening

The unpublished full collection contains 50,172 images; only the annotated frozen
partition is published here, as requested.

## Collection and generation

Images were collected from Wikimedia Commons, YFCC100M, iNaturalist, Openverse,
and Open Images under the project's license allowlist. Per-image license,
attribution, source URL and provenance are preserved in the `images` table.

Generation used a frozen four-stage Mistral Batch pipeline:
(1) visual object grounding with Thai labels and normalized boxes,
(2) independent localization verification,
(3) deterministic functional-program construction and Thai verbalization,
(4) semantic answer verification. Symbolic answers were never overridden by the
verbalizer. The dataset was frozen after the Mistral credit limit was reached;
the remaining 32,672 images were not annotated.

No human annotation was performed. See the silver-assessment section for the
limited independent automated checks that exist and their abstention rates.

## Files

| path | content |
|---|---|
| `images/*.parquet` | one row per unique image, with encoded image bytes |
| `qa/*.parquet` | one row per training-eligible question |
| `audit/excluded_symbolic_invalid.parquet` | 34 questions excluded from default training |
| `metadata/manifest.json` | version, counts, split counts and file metadata |
| `metadata/subset_membership.json` | subset counts and overlap audit |

Images are stored once. QA rows link to images by `image_id`; there is no duplicate
image copy per question or per subset.

## Schemas

### Images

`image_id`, `sha256`, `width`, `height`, `source`, `domain`, `source_key`,
`source_url`, `file_url`, `license_id`, `license_name`, `license_url`,
`license_decision`, `attribution_text`, `author`, `credit`, `source_page_url`,
`geo_json`, `provenance_json`, `thai_label`, `thai_evidence_json`,
`near_duplicate_group`, `categories_json`, and the encoded `image` value.

### QA

`qa_id`, `image_id`, `split`, `question_th`, `answer_th`, `symbolic_type`,
`symbolic_value_json`, `symbolic_label_th`, `symbolic_legacy`,
`symbolic_surfaces_json`, `program_json`, `program_text`, `objects_json`,
`verification_json`, `structural_difficulty_json`,
`reasoning_operations_json`, grounding confidence fields,
`heuristic_confidence`, `heuristic_confidence_tier`, `empirical_difficulty`,
contract status, and subset-membership booleans.

`symbolic_type` is one of `direction`, `label`, `boolean`, `ordered`.
`symbolic_value_json` is the language-independent value; Thai surfaces are in
`symbolic_surfaces_json`. `empirical_difficulty` is null until policy rollouts exist.
The original automated Tier B status and verifier evidence are preserved in
`verification_json`; nothing here should be read as human correctness.

## Splits and leakage prevention

Splits are assigned by `near_duplicate_group`, not by question. A group cannot
appear in more than one of train, validation or test. The 34 contract-invalid
questions are placed in the audit artifact, not in train/val/test.

Split sizes are recorded in `metadata/manifest.json`.

## Training subsets

Subsets are **views**, stored as booleans on the QA table and repeated in
`metadata/subset_membership.json`; they do not duplicate images or questions.

| subset | rows | definition |
|---|---:|---|
| `heuristic_high_confidence` | 30,335 | contract-valid + high heuristic confidence; **not independently established correctness** |
| `elementary_balanced` | 775 | equalized direction-answer sample of elementary rows |
| `compositional` | 751 | between/ordering rows with contract-valid answers |
| `tier_b_ablation` | 30,340 | all contract-valid automated Tier B accepts; optional ablation, not default |

The former `high_confidence` name is retained only as an alias in the source
artifacts; the published name is `heuristic_high_confidence` to avoid implying
human-verified correctness. `heuristic_high_confidence` is a proper subset of
`tier_b_ablation`; the two differ by five rows and do **not** represent independent
quality regimes.

## Symbolic verifier and answer surfaces

Every training-eligible row has a typed symbolic answer and a Thai surface. The
production reward normalizer round-trips 30,340/30,340 rows. The 34 failures are
ordering answers whose item labels are duplicated and cannot be disambiguated;
they are excluded from training and preserved in the audit table.

## Answer and task distribution

Accepted training-eligible QA: direction 28,447; label 1,310; ordered 316; boolean 267. Program kinds: relation 28,447; between 1,310; size 267; ordering 316. The dominant answers are left (9,400), above (8,142), right
(6,427), below (4,478), and yes (267).

## Structural difficulty

Structural difficulty is computed from constraint count and object-search size,
not from program names. Elementary 5,459; intermediate 24,033; compositional 848.
This is **structural complexity only**. Empirical easy/medium/hard calibration is
unset until policy rollouts are available.

## Licensing and attribution

The images have heterogeneous source licenses. The dataset is **not** released
under a blanket permissive license. Each row carries its own `license_id`,
`license_url`, `attribution_text`, author/credit and source page. Redistribution
must preserve those terms, including attribution and any share-alike obligations
for CC BY-SA images. Private repository visibility does not remove these obligations.

The dataset card's `license: other` metadata means "per-image licenses"; consult
the image table and the upstream source page before redistributing.

## Known limitations

- Automated Mistral verifier acceptance is not human correctness.
- No calibrated accuracy estimate exists for this frozen partition.
- The real partition is Thai-heavy; it was not balanced after the freeze.
- Grounding inventory is not proven complete; conditional counting and logical
  exclusion are not included.
- Empirical difficulty and policy-success calibration are unavailable.
- 34 symbolic-contract failures are excluded from training.
- Images are real photographs; no metric depth or camera geometry is implied.

## Independent silver-assessment evidence

These small assessments came from earlier pilot/canary artifacts, **not** a
human-verified benchmark of this frozen partition:

- Earlier 10-image two-model smoke: 13 correct, 7 incorrect, 6 unsure; 20/26
  candidates quarantined.
- Earlier 90-candidate canary single-assessor sample: 12 correct, 17 incorrect,
  61 unsure; all 90 were quarantined because fewer than two assessors completed.
  The assessor also failed to complete a two-model canary run.

Abstentions are reported as abstentions; they are not counted as correct answers.
No 95% accuracy claim is made.

## Decontaminated medium/hard exploration split

An optional 200/200 medium/hard train/test manifest is included under `eval/`:

| table | questions | unique images | bands | source groups |
|---|---:|---:|---|---|
| `medium_hard_train` | 200 | 200 | 170 intermediate / 30 compositional | 160 Thai / 40 general |
| `medium_hard_test` | 200 | 194 | 170 intermediate / 30 compositional | 160 Thai / 40 general |

The train table is drawn only from the dataset's `train` split; the test table is
drawn only from `val`/`test`. They share **zero images and zero near-duplicate
groups**. Both are automated Tier B accepts, not human-verified benchmarks, and
medium/hard is structural rather than empirical difficulty.

```python
train = load_dataset(repo, "medium_hard_train", split="train")
test = load_dataset(repo, "medium_hard_test", split="train")
```

## Excluded prehero batch

The earlier 500-image prehero batch (919 QA over 480 images) used a different
pipeline configuration and is **not** part of this frozen partition; those images
were not reannotated. The frozen inventory starts from the 30,374-question hybrid
partition, of which 30,340 are training-eligible.

## Loading

```python
from datasets import load_dataset

images = load_dataset("SmartWhatt/thai-spatial-real-frozen", "images", split="train")
qa = load_dataset("SmartWhatt/thai-spatial-real-frozen", "qa", split="train")
audit = load_dataset("SmartWhatt/thai-spatial-real-frozen", "audit", split="train")

# Join by stable image_id.
by_id = {row["image_id"]: row for row in images}
for row in qa.select(range(5)):
    item = by_id[row["image_id"]]
    print(row["question_th"], row["answer_th"], item["image"].size)
```

The `image` column should be cast to `datasets.Image()` if the loader returns a
`{bytes, path}` struct. See `metadata/loading_example.py` for the exact adapter.

## Intended combination with rendered data

The rendered-image teammate's partition uses the same shared `ImageRecord` and
`QARecord` contracts. Merge on stable `image_id` / `qa_id`, keep a `rendered` vs
`real` domain column, deduplicate across near-duplicate groups, and use the
rendered partition for most medium/hard supervision. This real partition supplies
natural Thai visual and cultural grounding. No SFT or RL training was launched
from this repository.

## Version

`real-v1.0.0`, schema `hero_frozen/1.0`; generation configuration is recorded in
`metadata/manifest.json`.
