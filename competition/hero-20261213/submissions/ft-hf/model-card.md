# Model card — Thai spatial reasoning, Qwen3.5-4B combined offline-GRPO checkpoint

Draft for the public model card of `SmartWhatt/thai-spatial-4b-rl-combined` at revision
`cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511`, prepared for the White Circle Halo Competition's `ft-hf`
track. The repository is private today; publishing it (and deleting the `private` flag) is the
participant's decision — the competition's judges cannot read a private Hub repository, so this card is
not live yet. The dataset card of `SmartWhatt/thai-spatial-unified` must carry the same competition
statement and the licence disclosure before publication.

**This model and dataset are for the White Circle Halo Competition.** They are not a general-purpose
spatial-reasoning model and must not be served as one.

## What it is

- Base model: `Qwen/Qwen3.5-4B` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (Apache-2.0), the
  vision-language Qwen3.5 4B release.
- Trained artifact: a LoRA r32 / alpha 64 delta on the text tower, merged once into the base BF16 weights.
  The vision tower and projector are the base model's, unchanged.
- Method: Halo 1.3.1 native offline image GRPO (the only Halo-supported image-bearing RL path), with a
  correctness-gated reward: `R = correctness × (1 + 0.05·format + 0.05·Thai_reasoning +
  0.05·Thai_final_answer)`, where `correctness` is the exact symbolic answer. An incorrect answer scores 0.
- Training data: the `combined-v11` export of `SmartWhatt/thai-spatial-unified` @
  `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (tag `v1.1.0`), 75 % rendered / 25 % real-image prompt
  mixture: 2,000 prompts × 8 completions sampled from the base policy (seed 42, temperature 1.0, top-p
  1.0, max 768 tokens); 1,228 non-saturated groups were trained on.
- Run: `corrected-20261213-grpo-base-gated`, 1,166 optimizer steps, one epoch, bf16, KL 0, chunked
  log-probs, quantile-normalised advantages, one H100, 67.5 minutes, peak 10,942 MiB.
- Output contract: Thai reasoning inside the Qwen3.5 thinking block, one Thai `<answer>…</answer>` block.

## Evaluation

Fixed evaluation documents, greedy decoding (temperature 0.0, seed 0, max 1,024 new tokens), prompt
`combined_system_th/2`. "Clean" sets exclude every original question whose phrasing did not match its
answer type; the "legacy" sets keep them, so a literal answer to a yes/no-phrased direction question scores
zero there by construction.

| Evaluation set | n | strict | lenient | format compliance | Thai reasoning |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean combined test (sealed, one-shot) | 800 | 0.59125 | 0.62125 | 0.9875 | 1.000 |
| clean combined validation | 800 | 0.620 | 0.650 | 0.98875 | 1.000 |
| legacy combined test | 800 | 0.40625 | 0.565 | 0.990 | 1.000 |
| independent real-image test sample (legacy contract, its own prompt) | 500 | 0.300 | 0.558 | 0.974 | 0.996 |

Scored by one shared paired harness on the identical 800 items, three seed-labelled passes per side with
byte-identical greedy completions, the base model and this checkpoint are: clean validation **0.44875 →
0.59625** strict (+0.1475; 142 checkpoint-only vs 24 base-only items; McNemar chi-square 82.46, p about
1e-19; H200, job 6b1e701c83f78225c4a2675d). The original canonical Modal single run on the same 800 items —
a different generation stack, kept as the original run rather than the repeat measurement — measured clean
validation 0.455 → 0.615 (+0.160), clean test 0.4225 → 0.5713 (146 candidate-only vs 27 base-only items) and
legacy test 0.2825 → 0.39. The native table above is this checkpoint's own frozen evaluation; the two
protocols are labelled and never mixed. Image-free control on clean validation: 0.000 strict / 0.319
lenient against 0.620 / 0.650 with images — the accuracy depends on the image.

**The references are automated verifier accepts (real images) and exact generated-scene geometry
(rendered images), not human-verified labels.** Every accuracy number is agreement with those references.

## Intended use and limits

- Intended for the competition's Thai spatial-reasoning evaluation only: object positions, directions,
  sizes, ordering and between-relations in an image, answered in Thai.
- Weak slices on the sealed clean test: ordered answers (0.188 strict) and label/between questions
  (0.097); set-type answers are scored by the rendered comparator in the paired harness.
- The legacy contract's yes/no-phrased direction rows are not a fair test of this checkpoint; use the
  clean documents.
- The 75/25 mixture did not beat a 100 %-rendered control on the fixed validation sets (within noise in
  the narrative record's Experiment B); the checkpoint is kept for real-photo prompt coverage, not for a
  measured mixture gain.
- Not safety-tuned, not instruction-tuned beyond this task, and not evaluated outside Thai spatial
  reasoning.

## Files

- `model-*.safetensors` — merged BF16 weights (~9.3 GB in two shards; `config.json` sha256
  `ddc63e1c…`, index `a493d125…`).
- `adapter/adapter_model.safetensors` — the LoRA delta, sha256
  `a4c2ee9437cf9b70baa11430ce5d35fd834f274ed9fe5fddbf6c8fc5e18b378d`, plus its `adapter_config.json`.
- `ancestry.json` — base revision, adapter checksum and the merge relationship.
- `training_manifest.json`, `evaluation_metrics.json` — the sealed training and evaluation records.
- Tokenizer, processor, chat template, config and the base model's licence.

Merge path (Halo):
`python scripts/after_training/merge_peft_adapters.py --adapter_dir <adapter> --output_dir <merged> --streaming`.

## Data, licence and attribution

- The base model is Apache-2.0; this derivative keeps the base licence file.
- The training corpus is `SmartWhatt/thai-spatial-unified` @ `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5`
  (tag `v1.1.0`, `metadata/manifest.json`): 65,843 images and 130,338 QA rows (train 114,927 / val 7,772 /
  test 7,639), 50,000 rendered scenes, 36 quarantined rows, 47 Parquet files,
  16.30 GB. The release repairs 17,239 real-partition questions whose v1.0.0 wording was a yes/no
  confirmation against a direction (16,737), label (481) or ordered (21) answer, leaves 113,099 untouched,
  and quarantines 2 unrepairable rows (130,340 → 130,338). Sources: real
  `SmartWhatt/thai-spatial-real-frozen` @ `0262f5c14eed9ffda4d4656513187aa7a73d41f9`, rendered
  `Gal1leo2425/Thai-Spatial-3D` @ `c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4`. The manifest records that the
  package was created for the White Circle Halo Competition's post-training track.
- Real rows carry per-row licence metadata — CC0 50,403, CC BY (2.0/2.5/3.0/4.0) 10,705, CC BY-SA
  (2.0/3.0/4.0) 4,635 and public-domain 100 images — and any redistribution must keep each row's
  `license_id`, `license_url`, `attribution_text` and `source_page_url`. The CC BY-SA rows make external
  redistribution of the real-image partition share-alike.
- Licence math: 65,843 images = CC0 50,403 + public domain 100 + CC BY 10,705 + CC BY-SA 4,635. The
  rendered 50,000 derive from CC0 Poly Haven assets; the real 15,843 are CC0 403 + public domain 100 +
  CC BY 10,705 + CC BY-SA 4,635. Two publishable options exist (participant decision): a full release of
  all 65,843 images under the per-row licences, which is share-alike; or a non-SA public core of
  **61,208 images** (rendered 50,000 + real 11,208: 403 CC0, 100 public domain, 10,705 CC BY) with the
  4,635 CC BY-SA rows kept private and offered to the organizers by access arrangement. See
  `dataset-card.md` for the full obligations and `open_questions.md` #2 for the decision.
- **Dataset-record caveat:** the v1.1.0 package's `metadata/publication.json` is stale — it still describes
  v1.0.0 (130,340 QA, 34 quarantined, revision `0631ad72…`). It must not be cited; the authority is
  `metadata/manifest.json` at the same revision. Correcting it is part of publishing the dataset.
- The rendered partition is generated with Blender/Cycles from Poly Haven CC0 models, HDRIs and textures;
  credit Gal1leo2425/Thai-Spatial-3D.
- The dataset is private and has not been published; its licence position is described in its own card and
  in the submission's `open_questions.md`.

## Reproduction

The dataset-card draft is `competition/hero-20261213/submissions/ft-hf/dataset-card.md`. The submission package
`competition/hero-20261213/submissions/ft-hf/` holds `reproduce.md` (exact commands), `reproduce.sh` (the
one-command scorer) and `validation.md` (numbers audit and known gaps). The scorer runs inside the public
Halo image: transformers generation with this model's own processor and chat template (greedy, max 1,024
new tokens), then the repository's evaluators. It is
`bash competition/hero-20261213/submissions/ft-hf/reproduce.sh all` for the base-vs-checkpoint pair, or
`… reproduce.sh eval` for this model alone.
