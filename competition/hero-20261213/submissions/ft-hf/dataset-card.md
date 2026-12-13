# Dataset card — Thai spatial reasoning, unified real + rendered (v1.1.0)

Draft for the public dataset card of `SmartWhatt/thai-spatial-unified` at revision
`6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (tag `v1.1.0`), prepared for the White Circle Halo
Competition's `ft-hf` track. The repository is private and nothing has been published; publication is the
participant's decision (`open_questions.md` #2).

**This dataset is for the White Circle Halo Competition — post-training track (Thai spatial reasoning).**
`metadata/manifest.json` records the same purpose (`created_for`).

## What it is

One canonical Thai spatial-reasoning package built from two independently completed partitions: a frozen
real-photo partition whose questions were accepted by an automated vision/verifier pipeline, and a rendered
3D-scene partition whose answers are computed from exact scene geometry. Images are stored once; every QA
row carries its image id, Thai question and gold answer.

| Fact | Value |
| --- | --- |
| Images | 65,843 (real 15,843 · rendered 50,000) |
| QA rows | 130,338 (train 114,927 · val 7,772 · test 7,639) |
| Rendered scenes | 50,000 |
| Quarantined | 36 (34 source-audit + 2 question-semantics) |
| Files / size | 47 Parquet files / 16,300,047,206 bytes (16.30 GB) |
| Schema | `unified/1.1.0` |
| Source revisions | real `SmartWhatt/thai-spatial-real-frozen` @ `0262f5c14eed9ffda4d4656513187aa7a73d41f9`; rendered `Gal1leo2425/Thai-Spatial-3D` @ `c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4` |

`v1.1.0` repairs the wording of 17,239 real-partition questions whose v1.0.0 text was a yes/no
confirmation against a direction (16,737), label (481) or ordered (21) answer, keeps the source text in
`question_th_original`, leaves 113,099 rows untouched, and quarantines 2 unrepairable rows instead of
publishing them (130,340 → 130,338). Rendered rows needed no repair. The six correction columns are
appended to the schema; every repaired row keeps its ids, image, gold answers, split and provenance
byte-identically.

**Dataset-record caveat:** `metadata/publication.json` in this release is stale — it still describes
`unified-v1.0.0` (130,340 QA, 34 quarantined, revision `0631ad72…`). The authority is
`metadata/manifest.json` at the same revision; the stale record must be corrected or annotated before the
dataset is published.

## Licences — exact image counts and obligations

Per-image licences are recorded per row (`metadata/licenses.json`); the dataset package itself is
`"other"` because the rows differ. All 65,843 images:

| Licence group | Images | Where |
| --- | ---: | --- |
| CC0-1.0 | 50,403 | rendered 50,000 + real 403 |
| Public domain | 100 | real 100 |
| CC BY (2.0, 2.5, 3.0, 4.0) | 10,705 | real 10,705 |
| CC BY-SA (2.0, 3.0, 4.0) | 4,635 | real 4,635 |
| **Total** | **65,843** | real 15,843 · rendered 50,000 |

The real partition (15,843 images) is therefore 403 CC0 + 100 public domain + 10,705 CC BY + 4,635
CC BY-SA; the rendered partition (50,000 images) was generated with Blender/Cycles from Poly Haven CC0
models, HDRIs and floor textures (credit Gal1leo2425/Thai-Spatial-3D).

Obligations for any redistribution:

- **Every real-image row keeps `license_id`, `license_name`, `license_url`, `license_decision`,
  `attribution_text`, `author`, `credit` and `source_page_url`.** The CC BY rows require that attribution
  wherever their images are redistributed, including a public evaluation subset.
- **The distributed real images are adapted copies.** Every upstream service serves a scaled rendition
  (Flickr `_b` 1024 px, iNaturalist `medium` 500 px, Wikimedia 1280 px thumbnail; 15,837/15,843 are JPEG),
  not the original file. A release must state that rendition fact as the modification indication the
  licences require.
- **CC BY-SA attaches to the 4,635 SA images and the renditions distributed, not to the whole package.**
  Each SA image and its rendition stays under its own version (2.0: 4,387 · 3.0: 61 · 4.0: 187), with
  attribution, a modification notice, the licence text and no additional restrictions. The Parquet
  collection and the team-authored QA text can carry a separate collection licence. A release that
  includes the SA rows is lawful when these conditions are met; it is not prohibited.
- Rendered images are reusable under CC0 (credit the renderer is courtesy, not a condition).
- The QA text and annotations are published for the competition's use.

Three pre-publication defects to fix (audited in
`competition/hero-20261213/diagnosis/license/LICENSE_AND_RELEASE_AUDIT.md`):

- 2,143 iNaturalist CC BY 4.0 rows carry `"© <author>, CC-BY, via iNaturalist"` in `attribution_text`
  without the licence version or URI. The columns are complete; publish a canonical composed line, or
  append `license_url` and `source_page_url`.
- No row marks the image as a rendition; add a dataset-level rendition notice or a `modification_note`.
- `credit` is empty on 3,404 rows and `author` on 284, all CC0/public-domain rows with no attribution
  obligation. The card must say so instead of implying every field is populated.

### Two publishable options (participant decision, not done here)

1. **Full licensed release (recommended)** — all 65,843 images with the per-row licence and attribution
   fields above, the rendition notice, the version-specific SA notices and a separate collection licence.
   Lawful and complete; it preserves the exact pool, the 800-row clean validation and test selections, and
   the 1,228 training groups.
2. **Non-SA public core** — 61,208 images: rendered 50,000 + real 11,208 (403 CC0 + 100 public domain +
   10,705 CC BY, attribution preserved). This is lawful but **not sufficient for the reported result**: it
   removes 4,635 images and 8,874 QA rows, which changes 127/400 clean-validation real rows, 123/400
   clean-test real rows and 177/500 pool real prompts (only 1,822/2,000 pool ids survive), and it leaves
   the removed SA rows private, which the rules judge as missing. If the participant chooses it, the
   scores must be re-measured on the public subset and the difference documented.
3. **Hybrid** — permissive core plus the SA-bearing evaluation and pool rows published under their BY-SA
   terms. It keeps the public copy lawful and the judged selections reproducible, at the cost of a
   share-alike subset.

The 1,228 training groups are not reproducible from the dataset alone: `train_base_gated.jsonl` contains
the sampled completions and rewards from a private rollout run, the training seed is unrecorded, and the
runtime YAML is a reconstruction. A public release must publish that gated export (or document that the
exact group set requires it) to reproduce the training, not only the evaluation.

The clean evaluation documents the submission scores with (`clean_combined_val`, `clean_combined_test`,
800 questions each, 400 real + 400 rendered) follow the same rule: a public copy can carry the rendered
rows and the CC0/PD/CC BY real rows, with the CC BY-SA rows handled as in option 2.

## Intended use and limits

- For the competition's Thai spatial-reasoning post-training and evaluation only (object position,
  direction, size, ordering, between-relations; Thai answers).
- Real-image references are automated verifier accepts, not human-verified ground truth; rendered answers
  are exact for the generated scene, not a human benchmark.
- The package carries no rebuild of the source splits: the two partitions are scene-disjoint and each
  source's split policy is preserved. Evaluation manifests are fixed separately and were not tuned on this
  package.
- `empirical_difficulty` is null until policy rollouts calibrate it; structural difficulty is not empirical
  difficulty.

## Reproduction of the submission

`competition/hero-20261213/submissions/ft-hf/reproduce.md` holds the commands that rebuild the clean
evaluation documents from this package and score the checkpoint; `open_questions.md` holds the publication
decision and the two licence options above.
