# Examples — all outputs are stored, none invented

Seven real cases with the question, the gold answer, and the actual base/trained
completions recorded during the runs. Copy the completions from `examples.json` (one object
per example) rather than from a screenshot, and never hand-write a completion.

| File | What it shows | Contract |
| --- | --- | --- |
| `01_real_image_success.md` | real photo, direction: base right, checkpoint left | clean val 800, official repeat, native evaluator, greedy |
| `02_rendered_compositional.md` | rendered 3D scene, four-object ordering: base emits no answer, checkpoint returns the correct order | clean val 800, official repeat, native evaluator, greedy |
| `03_malformed_question_correction.md` | the v1.0.0 yes/no wording vs the v1.1.0 repaired wording, with the stored legacy-contract answer `ไม่ใช่` that scores zero | legacy contract for the stored output; repaired wording shown |
| `03b_malformed_question_repaired_row_outputs.md` | supplementary: stored base and adapter outputs on a repaired row | Mistral fixed 200-row legacy contract |
| `04_qwen_successful_answer.md` | checkpoint turns a hedged answer into the requested single direction | clean val 800, official repeat, native evaluator, greedy |
| `05_mistral_output_drift.md` | the same below-relation answer, bare vs subject-anchored, strict-wrong vs semantically equal | Mistral diagnostic sample, legacy wording |
| `06_representative_failure.md` | checkpoint flips a correct left/right answer | clean val 800, official repeat, native evaluator, greedy |

## Where each output came from

- `01`, `02`, `04`, `06` (Qwen base vs combined checkpoint): the official 3-repeat run
  `6b1e701c83f78225c4a2675d`, uploaded under
  `SmartWhatt/thai-spatial-hfjobs/repro/repeat-eval-20261213T1014Z/`. The completions are in
  `{base,trained}-repeat0/predictions_combined.jsonl`; the per-row correctness flags are in
  `{base,trained}-repeat0/evaluate/per_row.jsonl`. Questions, golds and image ids are from
  the pinned dataset `SmartWhatt/thai-spatial-unified@6c696f3c` (`qa/val` parquet).
- `03`: stored completion from `competition/handoff/combined-corrected/examples.md`; question
  wording and gold from the pinned `qa/test` parquet.
- `03b`, `05`: stored Mistral outputs from
  `SmartWhatt/thai-spatial-hfjobs/artifacts/ministral-diagnose-bbd60530/outcome/`
  (`{base,trained}_predictions.jsonl`, `drift.json`); question wording from the run manifest
  as recorded in `drift.json`, mapped to the unified row by question text.

The only transformation applied here is quoting and whitespace at the edges of the stored
strings. No trace was generated, filtered for a nicer example, or paraphrased.

## Fetch instructions

Dataset QA metadata (small; enough for every question and gold in this directory):

```bash
export HF_TOKEN=<token with access to the private dataset>   # private at run time
hf download SmartWhatt/thai-spatial-unified --repo-type dataset \
  --revision 6c696f3c3265b225f703a565cf9c71a3e2cdf5d5 \
  --include "qa/val-00000.parquet" "qa/test-00000.parquet" --local-dir /tmp/thai-spatial-qa
# read with pyarrow: columns include question_id, image_id, question_th,
# question_th_original, answer_th, answer_symbolic, question_correction_method,
# question_correction_reason, well_posed_original, split
```

Rendered images (public, CC0). The partition is `Gal1leo2425/Thai-Spatial-3D` at
`c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4`. The image is keyed by the scene id in the
question id: `rendered:sp3d_easy_015361:hard` → scene `sp3d_easy_015361`:

```bash
hf download Gal1leo2425/Thai-Spatial-3D --repo-type dataset \
  --revision c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4 --local-dir /tmp/thai-spatial-rendered
# find the row whose scene id column equals sp3d_easy_015361 (check the dataset README
# for the exact column name), then decode its image column.
```

Because the rendered partition is CC0, a rendered image may be embedded in the Space; keep
the credit "Rendered partition: Gal1leo2425/Thai-Spatial-3D (CC0; Poly Haven assets)".
Prefer this example for any embedded picture.

Real photographs. The dataset is a collection of per-row CC0 / public-domain / CC BY /
CC BY-SA works; do **not** embed an image unless the row's licence is checked and
compatible (CC0/PD/BY can be embedded with attribution; BY-SA is share-alike and about
half the real rows are BY-SA). Read the licence columns for the image id from the `images`
table (the payload is ~16 GB, so query the row rather than downloading everything):

```bash
# images/*.parquet, columns include image_id, sha256, license_id, license_name, license_url,
# attribution_text, author, credit, source_page_url, near_duplicate_group, image
# example ids: real:img_3318beb23547f79d, real:img_188f50ccacf0d361, real:img_08928a4f804b13b7
```

If the Space is built after the dataset is public, link the dataset card instead of embedding
real photos; the card carries the per-row terms and the rendition notice.

Official repeat evidence:

```bash
hf download SmartWhatt/thai-spatial-hfjobs --repo-type dataset \
  --include "repro/repeat-eval-20261213T1014Z/*" --local-dir /tmp/repeat-eval
```

Mistral diagnostic evidence:

```bash
hf download SmartWhatt/thai-spatial-hfjobs --repo-type dataset \
  --include "artifacts/ministral-diagnose-bbd60530/outcome/*" --local-dir /tmp/mistral-diag
```

Re-generating the Qwen outputs: run
`LIMIT=800 REPEATS=3 SEEDS=0,1,2 BATCH_SIZE=32 bash competition/hero-20261213/submissions/ft-hf/reproduce.sh`
(in-image, one GPU). Greedy decoding is deterministic within a generation stack, but a few
percent of answers move across stacks — the canonical Modal run puts the same checkpoint at
0.615 vs 0.59625 in the in-image repeat. Quote the repeat pair.

## Images not embedded

No image bytes are committed here: the real photos are private and licence-gated, and the
rendered scene is a public CC0 asset that the Space can fetch/encode directly. The example
files give every id needed to fetch both.

## Fetching the example images

Each example in `examples.json` carries an `image_id` (for example `real:img_…` or
`rendered:…`). The images are public in `SmartWhatt/thai-spatial-unified` @ `6c696f3c` but are not
copied here (the image shards are 13 GB). Fetch a row by streaming the dataset's `images` table and
filtering on `image_id`, then save the row's `license_id`, `attribution_text`, `author`, `credit`
and `source_page_url` beside the image. The rendered partition is CC0. A real image under CC BY or
CC BY-SA may be embedded only with that attribution and licence notice; do not strip it.
