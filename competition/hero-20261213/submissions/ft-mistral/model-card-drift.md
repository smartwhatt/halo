---
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
base_model_relation: adapter
library_name: peft
pipeline_tag: image-text-to-text
tags:
- base_model:adapter:mistralai/Ministral-3-8B-Instruct-2512-BF16
- halo-competition
- thai
- spatial-reasoning
- lora
- offline-grpo
- research-artifact
- negative-result
---

# Ministral 3 8B — round-1 offline-GRPO adapter (output-contract drift)

This is a **research artifact, not a better model**. It is the round-1 LoRA adapter from the
ft-mistral track of the **White Circle Halo Competition**, kept so the negative result can be
reproduced and inspected. It is the *primary* artifact the submission diagnoses; it is **not**
submitted as a model that improves on its base.

It is a LoRA r=32 / alpha=64 adapter (89,128,960 parameters) on the text tower of
`mistralai/Ministral-3-8B-Instruct-2512-BF16` at revision
`fb3313d27dd71163eb24636a1845883489b542f2`. It was trained by Halo offline GRPO
(`scripts/training/grpo/offline.py`) for 304 optimizer steps at LR 1e-6 on 320 cached
image-conditioned Thai spatial prompts (240 rendered, 80 real photos), 8 rollouts per prompt. The
base model, the dataset revision and the training rows are recorded in `ancestry.json` and
`training_config.yaml`.

## What it does, and why it is a negative result

The adapter is small in weight space (LoRA `B` entries ≤ 9.7e-5) but behaviourally effective: on
greedy decoding it changes the *answer surface* the base model emits on real-image direction
questions. The base answers `<answer>ด้านบน</answer>`; the adapter answers
`<answer>เกาะอยู่ด้านบนของหาดทราย</answer>`. The second is semantically correct but the project's
strict symbolic comparator accepts only the instructed bare-direction surface, so it scores zero.
On the fixed 200-row mixed clean-validation contract (100 real + 100 rendered, greedy, seed 0) the
single-pass diagnosis measured:

| slice | base strict | adapter strict | base semantic | adapter semantic |
| --- | ---: | ---: | ---: | ---: |
| overall (200) | 0.445 | 0.265 | 0.460 | 0.435 |
| real (100) | 0.500 | 0.160 | 0.530 | 0.500 |
| rendered (100) | 0.390 | 0.370 | 0.390 | 0.370 |

Paired on the same ids: 44 rows correct only for the base, 8 only for the adapter, 45 both, 103
neither (McNemar χ² = 24.9). The real-slice collapse is a format regression, not lost visual
grounding: under the project's semantic answer policy the real slice is 0.53 → 0.50. The adapter
also lengthens answers (mean 180 → 259 characters) and drops answer-format compliance
0.935 → 0.89.

The measured 3-pass, 3-seed repeat of this comparison is in the next section; its machine-readable
record is `metrics/repeat_result.json` (base vs this adapter, same 200 rows, seeds 0,1,2). Every number
in this card is agreement with the project's automated symbolic/lenient references, not a human
benchmark.

## The measured 3-pass repeat (seeds 0,1,2)

One H200 job `6b1ea0aecc12545d6566afe2` generated and scored the untouched base and this
adapter three independent times each on the identical fixed 200-row contract (same manifest,
`selection_sha256 556f38ae7b52af957046a2531baf98ea908ee762c73bbe275c8ef8d6cc412b33`, same prompt and
greedy decoding). Per-pass numbers:

| pass seed | base strict | adapter strict | base semantic | adapter semantic | base-only rows | adapter-only rows |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.4400 | 0.2550 | 0.4600 | 0.4350 | 43 | 8 |
| 1 | 0.4400 | 0.2600 | 0.4600 | 0.4400 | 43 | 9 |
| 2 | 0.4400 | 0.2550 | 0.4600 | 0.4350 | 43 | 8 |

Aggregate over the three passes: strict symbolic **0.4400 -> 0.2567**
(base real 0.4900 -> adapter real 0.1633; rendered
0.3900 -> 0.3500), semantic answer policy
**0.4600 -> 0.4367** (real 0.5300 -> 0.5033),
lenient 0.4850 -> 0.4233,
answer-format compliance 0.9350 -> 0.8900.
Paired per pass on average: 43.0 base-only, 8.3 adapter-only,
45.0 both, 103.7 neither.

Per-pass completion hashes: base passes byte-identical = False, adapter passes byte-identical =
False. Greedy decoding makes the passes expected to agree; the recorded hashes say whether
they did, and the full per-pass evidence is in `metrics/repeat_result.json` with the predictions in `repeat/`.

## Intended use

Inspection, reproducibility and teaching: load the adapter over the base with PEFT
(`PeftModel.from_pretrained`) and compare its answer blocks with the base model's on the fixed
manifest. Do not use it as an accuracy improvement.

## Training data and code

- Data: `SmartWhatt/thai-spatial-unified` at revision
  `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (image-conditioned Thai spatial reasoning; real photos
  and rendered scenes; per-row licences kept in the dataset card).
- Code: White Circle Halo competition checkout, `projects/thai_spatial/` (`hfjobs/ministral_*`),
  Halo 1.3.1. Reproduce commands are in the submission package
  `competition/hero-20261213/submissions/ft-mistral/reproduce.md`.

## Limitations

This checkpoint was trained once at a budget that was too aggressive for the recipe; the
submission's contribution is the diagnosis of why. It was not tuned, early-stopped or selected on
clean validation. Its own training distribution is not a reliable measure of its quality (16
training rows replayed base-vs-adapter: 7/16 → 3/16 under the native reward).

Team lead: @smartwhatt. Prepared for the White Circle Halo Competition.
