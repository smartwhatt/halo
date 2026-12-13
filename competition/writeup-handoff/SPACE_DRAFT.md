# Thai spatial reasoning: teaching Qwen3.5-4B to answer spatial questions — and three honest negatives

White Circle Halo Competition, post-training track `ft-hf`.

> **Draft status.** This is the Space content drafted from `competition/writeup-handoff/` alone.
> `[[LEAD …]]` marks a decision the handoff does not supply (see the build notes at the end;
> remove this block and the build notes before publishing). Every result number below carries
> its evaluation contract; the provenance appendix maps each to a `results.json` record id.
> Nothing here is rounded up, and no two contracts are mixed in one comparison.

## What we did and why

We post-trained **Qwen/Qwen3.5-4B** (Apache-2.0) with Halo-native offline image GRPO on a
Thai spatial-reasoning task: one image, one Thai question about where objects are, and a short
Thai answer inside a machine-checkable `<answer>…</answer>` block. On the fixed clean
800-question validation set — measured in a single job, three greedy passes per side — strict
symbolic accuracy rises from **0.44875 to 0.59625** (+0.1475, i.e. +14.75 percentage points;
142 questions answered correctly only by the checkpoint vs 24 only by the base model; McNemar
p ≈ 1.1e-19). The same checkpoint scores **0.59125** strict on a sealed 800-question test set
it never saw during selection (native evaluator, single model — a different contract from the
0.59625 paired result; both are labelled in the results section).

That is not the whole result. Three other model families were trained on the same task contract,
and their outcomes are negative or not significant. We report them as findings, because the
useful question is which part of the recipe transfers — not whether one model can be made to
look good.
`[[LEAD: the handoff intro says “four other model families” but only three appear in the
records — confirm the count before publishing; see the stress-test report.]]`

Why Thai spatial VQA: there is little public, licence-clean, machine-checkable data for it, so
we built one task contract — prompt, answer convention and scorer — and reused it across model
families. The entry is the Halo-native method, the corrected dataset, the evaluation contract
and the reproduction package.

## The task and the answer contract

The model sees a single image and a Thai question: left/right, above/below, near/far, which
object is between two others, order several objects left-to-right, a yes/no, or what an object
is. It must answer with short Thai reasoning and **exactly one** final answer inside
`<answer>…</answer>`; correctness is an exact symbolic match, so no judge model is needed.

Two evaluation protocols exist and are never mixed:

| Contract | Data | n | Decoding | Evaluator |
| --- | --- | ---: | --- | --- |
| **C1 — reported result** | `clean_combined_val` | 800 (400 real + 400 rendered) | greedy, 3 passes/side | combined paired harness |
| **C2 — same job, native** | `clean_combined_val` | 800 | same completions | native evaluator |
| **C3 — frozen, single model** | `clean_combined_val` | 800 | greedy, one pass | native evaluator |
| **C4 — frozen, sealed test** | `clean_combined_test` | 800 | greedy, scored once | native evaluator |
| C6 — legacy wording | legacy val/test | 800 | greedy | combined harness |

The clean documents are built only from rows whose original question wording already matched
its answer type, so the headline cannot be flattered by the question repair (see next section).
C1 is the competition result block. C3 and C4 are single-model values with no shipped base
counterpart, so they are **never** reported as a paired delta.

### Example 1 — a real photograph (stored greedy output)

- Question: **ไม้ดอกจันทน์นี้อยู่ทางด้านซ้ายหรือขวาของก้อนจันทน์หอม**
  (*is this sandalwood stick to the left or right of the sandalwood lump?*)
- Gold: **ด้านซ้าย** (*left*)

The base model answers `<answer>ทางขวา</answer>` (*right*) — strict-wrong. The checkpoint
answers `<answer>ทางซ้าย</answer>` (*left*) — strict-correct. Outputs are stored runs from the
official repeat job, not reconstructed. *The image itself is not embedded (the real-photo row
is licence-gated); it is identified by image id in the dataset card.*

### Example 2 — a rendered CC0 scene (stored greedy output)

- Question: **จงเรียงลำดับ ปริซึมสามเหลี่ยมสีชมพู, ทรงกลมสีน้ำตาล, โดนัทสีม่วง และ
  ปริซึมสามเหลี่ยมสีฟ้า จากซ้ายไปขวา** (*order the pink triangular prism, brown sphere,
  purple donut and blue triangular prism from left to right*)
- Gold: **โดนัทสีม่วง -> ทรงกลมสีน้ำตาล -> ปริซึมสามเหลี่ยมสีชมพู -> ปริซึมสามเหลี่ยมสีฟ้า**

The base model returns no usable answer on this row; the checkpoint returns exactly the gold
order in its `<answer>` block. The scene is CC0 (rendered partition, credit below), so its
image may be embedded. `[[LEAD: add the rendered scene PNG (scene sp3d_easy_015361) — see
build notes.]]`

**The malformed-question example that motivated the dataset repair.** v1.0.0 asked
**แม่น้ำอยู่ทางด้านซ้ายของหมู่บ้านนี้หรือไม่?** (*is the river on the left of this village?* — a
literal yes/no) while the gold answer was the direction **ด้านซ้าย** (*left*). The stored
model answer **ไม่ใช่** (*no*) is literally correct and scores zero. 17,239 real questions
(13.2 % of all QA) had this defect; v1.1.0 repairs the wording deterministically from each
row's own functional program, keeping ids, gold, split and provenance byte-identical.

## The data

Release: **`SmartWhatt/thai-spatial-unified` @ `6c696f3c`, tag `v1.1.0`** — a corrected unified
real + rendered Thai spatial-reasoning dataset.

| Fact | Value |
| --- | ---: |
| Images | 65,843 (15,843 real photographs + 50,000 rendered scenes) |
| QA rows | 130,338 (train 114,927 · val 7,772 · test 7,639) |
| Repaired questions | 17,239 (direction 16,737 · label 481 · ordered 21) |
| Quarantined rows | 36 |
| Image licences | 50,403 CC0 · 100 public domain · 10,705 CC BY · 4,635 CC BY-SA |

The real partition (15,843 photographs from Wikimedia Commons, YFCC100M, iNaturalist,
Openverse and Open Images, under a licence allowlist) kept per-image licence, attribution and
source URL. Its QA came from a frozen four-stage Mistral Batch pipeline: visual object grounding
with Thai labels and boxes, independent localization verification, deterministic program
construction and Thai verbalization, then semantic answer verification (generation, critic and
final model `mistral-large-2512`). **The references are automated verifier accepts, not human
annotations.**

The rendered partition is 50,000 Blender/Cycles scenes from CC0 Poly Haven assets, built by the
teammate's `Gal1leo2425/Thai-Spatial-3D` pipeline; its answers derive from exact scene geometry.

The correction is load-bearing, and measured: on the untouched base model the same 800 clean
validation rows score **0.465 strict vs 0.321** on the legacy wording (real-photo rows 0.571 vs
0.288; native evaluator, n=800 each, single pass on the selection stack). The clean contract is
what every headline number uses; legacy sets are kept separate and never mixed.

![Figure a — dataset composition and correction counts](figures/a_dataset_composition.png)

*Figure (a). Dataset v1.1.0 counts, re-counted from the pinned release metadata and QA tables:
65,843 images and 130,338 QA rows; the 17,239 repaired questions and 36 quarantined rows; the
image licence mix. Record: `dataset_contract`.*

## Method

- **Framework:** Halo 1.3.1, offline image GRPO (`scripts/training/grpo/offline.py`), one H100.
- **Adapter:** LoRA r32 / alpha 64 on the text tower; the vision tower is frozen; bf16.
- **Optimization:** no KL term (`kl_beta: 0`), LR 1e-6 cosine, one epoch, 1,166 optimizer steps,
  4,047 s wall, peak 10,942 MiB.
- **Rollouts:** 2,000 prompts (75 % rendered / 25 % real) × 8 cached completions sampled from
  the base policy; 772 reward-saturated groups dropped, leaving 1,228 groups. Each step
  consumes 8 completion rows from ~8 distinct prompts, not 8 whole groups.
- **Reward:** `R = correctness × (1 + 0.05·format + 0.05·Thai_reasoning + 0.05·Thai_final_answer)`,
  clipped to [0, 1], where `correctness` is the exact symbolic match of the `<answer>` block.

The **correctness gate** is the key design change: the auxiliary terms are multiplied by the
correctness indicator, so an incorrect answer scores exactly zero and rank advantages cannot pay
a tidy but wrong completion. An earlier additive mixed reward paid for format and Thai alone, and
the optimizer traded correctness for it. A matched ablation isolates the gate — same init, LR
and system turn, 475 steps per arm — on a real-image 500-row contract (**not** the combined
contract, n=500, one run per arm):

| Arm | Strict | Compliance | Thai reasoning |
| --- | ---: | ---: | ---: |
| Correctness-only reward | 0.740 | 0.86 | 0.102 |
| Correctness-gated auxiliary reward | **0.788** | **0.92** | **0.469** |

![Figure c — reward shaping](figures/c_reward_shaping.png)

*Figure (c). Reward-shape ablation on the real-image 500-row contract (not the combined
contract): strict accuracy 0.740 → 0.788, format compliance 0.86 → 0.92, Thai reasoning
0.102 → 0.469. Record: `r2_reward_shape_ablation`; class: preliminary (single run per arm).*

## Results

### Headline

| Protocol | Base | Checkpoint | Δ | Paired |
| --- | ---: | ---: | ---: | --- |
| **C1 — official repeated evaluation, combined paired harness (reported)** | 0.44875 | **0.59625** | **+0.1475 (+14.75 pp)** | 142 checkpoint-only / 24 base-only; McNemar χ² 82.46, p ≈ 1.1e-19 |
| C2 — native evaluator, same completions | 0.4675 | 0.615 | +0.1475 | same 142 / 24 |
| C3 — frozen native, clean validation (single model) | — | 0.620 | — | no base counterpart |
| C4 — frozen native, sealed clean test (single model) | — | 0.59125 | — | one shot; 95 % CI 0.5575–0.62375 |

C1/C2 are one H200 job (5,231 s, $7.27), greedy decoding (temperature 0.0, max 1,024 new
tokens, prompt `combined_system_th/2`), three passes per side at seeds 0/1/2. The passes are
byte-identical, so the spread is 0.0: the three repeats demonstrate determinism, not three
independent noise draws — and we say so rather than implying a confidence interval.

On C1, lenient accuracy is 0.5775 → 0.6175, answer-format compliance 0.725 → 0.99, and Thai
reasoning consistency 0.775 → 1.000. Both extractors agree on the discordant pairs, so the gain
is not an artifact of one scoring contract; the two absolute rates differ by 15 questions.

![Figure b — official 3-repeat evaluation](figures/b_qwen_official_repeat.png)

*Figure (b). Qwen3.5-4B base vs combined checkpoint, official 3-repeat 800-row clean validation
evaluation: strict 0.44875 → 0.59625 (combined harness, reported), 0.4675 → 0.615 (native
evaluator on the same completions). Records: `hf_official_repeat_combined`,
`hf_official_repeat_native`.*

### Where it works and where it does not

Frozen native evaluation of the checkpoint (C3/C4, single model):

| Slice | Clean validation (C3) | Sealed clean test (C4) |
| --- | ---: | ---: |
| Thai-real photos | 0.719 (385) | 0.667 (369) |
| Rendered scenes | 0.530 (400) | 0.525 (400) |
| General-real | 0.467 (15) | 0.548 (31) |
| Direction | 0.756 (622) | 0.738 (602) |
| Ordered | 0.144 (111) | 0.188 (117) |
| Label / between | 0.235 (17) | 0.097 (31) |
| Set (native extractor) | 0.000 (44) | 0.000 (43) |
| Boolean | 1.000 (6) | 0.571 (7) |
| Easy / medium / hard | 0.769 (264) / 0.640 (447) / 0.079 (89) | — |

Weak slices are reported, not hidden: ordered answers and label/between questions remain near
chance, hard rows are 0.079, and the native generic extractor scores rendered set orders 0 by
design (the rendered comparator scores the same rows 0.628 — an extractor limitation, not a
spatial failure). There is no truncation at the 1,024-token budget.

### Is the accuracy actually about the image?

An image-free control (question text only) scores **0.0 strict / 0.319 lenient** against
**0.620 / 0.650** with images. The lenient 0.319 is a format prior, not spatial accuracy; the
strict 0.0 shows the metric rewards looking at the image. The accuracy is image-conditioned, not
an answer prior.

### Cross-family outcomes

Only Qwen beat its base. The other three direct post-training attempts are negative or not
significant, each on its own contract; only the direction of change is comparable across
families.

![Figure d — cross-model outcomes](figures/d_cross_model_outcomes.png)

*Figure (d). Base → trained strict accuracy per family, each on its own contract (contracts
differ in n, data and evaluator; only the direction of change is comparable). Records:
`hf_official_repeat_combined`, `mistral_diagnostic`, `gemma_recovery`, `muse_fixed`.*

## Negative findings

### Ministral-3-8B: strict accuracy collapsed, but mostly as answer-format drift

Round 1 (offline image GRPO, 304 steps, one pass) fixed 200-row legacy contract: strict
**0.440 → 0.255** (−0.185; real photos 0.490 → 0.160); 44 base-only correct vs 7 trained-only
(McNemar p ≈ 4.7e-7); answers lengthened from 180 to 260 mean characters.

A paired diagnostic re-run on the same 200 ids shows this is mostly a **format** change, not
lost spatial ability. Under the project's semantic answer policy, overall accuracy moves only
**0.460 → 0.435** and real-photo accuracy **0.530 → 0.500** (vs −0.34 strict-real). The adapter
moved the answer block from a bare direction surface to a subject-anchored relation phrase; of
the 37 real base-only strict rows, 32 carry a relation phrase and 18 are semantically identical
to the base answer. Parity is not the cause: 2,560/2,560 completions re-render verbatim and
stored rewards replay exactly.

Measured recipe conditions behind the drift: 42.5 % of the 2,560 completion rows carry exactly
zero advantage (136/320 all-equal groups) while still dividing the loss; only 168/320 groups
carry correctness variance; only 80/320 groups are real photos. A bounded KL-anchored recovery
restored the base answer style but gained nothing: on a 60-row clean selection base scores
0.5167, and checkpoints at 30/60/90/120 steps score 0.5000 / 0.4833 / 0.5000 / 0.5000.

**What we do not claim:** that the model lost spatial reasoning, or that we proved the causal
mechanism. The format drift is measured; the explanation (rank-skewed advantage, rendered-heavy
mix, no KL) is a hypothesis from the run's data shape, not an isolated ablation. The track is
dropped.

![Figure e — strict vs semantic answer policy](figures/e_mistral_strict_semantic.png)

*Figure (e). Mistral round-1 adapter, 200-row legacy contract: strict falls 0.445 → 0.265
overall and 0.500 → 0.160 on real photos, while the semantic policy falls only 0.460 → 0.435 and
0.530 → 0.500. Record: `mistral_diagnostic`.*

![Figure f — answer-block form](figures/f_mistral_answer_form.png)

*Figure (f). Answer-block form on the 100 real rows: base 69 bare/short, 17 relation phrase,
14 arrow; adapter 26 bare/short, 60 relation phrase, 13 arrow, 1 missing. Record:
`mistral_diagnostic`.*

### Gemma-4-E4B-it: a powered null, bounded by rollout saturation

After applying exposure fixes (degenerate-group dropping, no unused test carve, completion cap
774, one LR-3e-7 pass over 514 genuinely mixed groups from 1,800 fresh prompts), the best
checkpoint ties the base on the 200-row selection (0.6700 vs 0.6700; paired delta 0.0000, 2 vs 2
discordant) and moves one question of 800 on the full clean validation set:
**0.5350 → 0.53625** (+0.00125; 5 checkpoint-only vs 4 base-only; McNemar p = 1.0).

The binding constraint is rollout saturation, not optimization: of 1,800 prompts × 8 samples
(14,400 completions), 740 are all-wrong (41.1 %), 546 all-correct (30.3 %), and only 514 are
mixed (28.6 %) — 71.4 % of prompts carry no correctness gradient. This is why more steps on this
pool cannot add signal. The null bounds a conservative direct-RL round at this budget; it does
not prove a larger or KL-anchored round could not help.

![Figure g — Gemma rollout saturation](figures/g_gemma_saturation.png)

*Figure (g). Gemma-4-E4B rollout saturation: 740 all-wrong (41.1 %), 546 all-correct (30.3 %),
514 mixed (28.6 %) of 1,800 prompts. Record: `gemma_recovery`.*

### Muse-Glimmer-30B: small, non-significant gain

After fixing two parity defects (a double-BOS served prompt and fabricated answers for truncated
turns), the base itself rises 0.330 → 0.355, and checkpoint-134 reaches **0.375** (+2.0 pp;
9 checkpoint-only vs 5 base-only; exact McNemar p = 0.42; real 0.320 → 0.330, rendered 0.390 →
0.420). Not significant at 200 rows, the checkpoint was selected on the same rows it reports,
and Thai reasoning consistency is 0.06. The pre-fix comparison (0.330 → 0.325) is invalid and is
not cited as a trained effect.

### Two more negatives

- **Combined SFT is not a viable starting point.** 12,119 rows at LR 5e-5 reach clean strict
  0.102 (compliance 0.400, Thai 0.799); a corrective LR 1e-5 run reaches 0.046 (0.685, 0.015) —
  both far below the untouched base (0.465 strict / 0.734 compliance / 0.776 Thai). The long
  rendered reasoning traces teach the policy to reason past the 1,024-token evaluation budget.
  Reported as negative evidence; the RL starts from base.
- **The 75/25 real+rendered mixture has no measured accuracy advantage.** The same base policy,
  gated reward and budget with 100 % rendered prompts scores clean validation 0.630 strict
  against the combined arm's stored 0.620 (and legacy 0.4375 vs 0.435). The combined checkpoint
  is chosen for real-photo prompt coverage, not for a mixture gain; we do not claim mixture
  superiority. (The narrative report prints 0.630 for both arms; the stored metrics files are the
  reference used here.)

### A continuation that is not the submission

Continuing the already-RL'd checkpoint for 537 steps gives validation 0.6025 → 0.6200 (+1.75 pp,
29/15, p ≈ 0.05 — at the boundary) and sealed test 0.5775 → 0.5925 (+1.5 pp, 25/13, p ≈ 0.073).
Direction-consistent, not significant on the sealed test, and not the submission artifact; we
do not headline it.

## How to reproduce

**Pinned artifacts (the measured revisions — use these, not `main`):**

| Artifact | Revision |
| --- | --- |
| Base model `Qwen/Qwen3.5-4B` (Apache-2.0) | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Checkpoint `SmartWhatt/thai-spatial-4b-rl-combined` (merged BF16 + `adapter/`) | `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511` |
| Dataset `SmartWhatt/thai-spatial-unified` | `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (tag `v1.1.0`) |
| Eval documents `SmartWhatt/thai-spatial-eval` | `8322038f4498e8ed242bd4bf46c95e9e9e737c23` |

The eval documents are the frozen `clean_combined_val` and `clean_combined_test`, 800 questions
each (400 real + 400 rendered), rebuilt deterministically from the pinned dataset
(`--per-source 400 --seed 42`, selection SHA-256 published in the eval bundle).

**Evaluation command** (inside the public Halo 1.3.1 image, one GPU, no token once the model
and dataset are public; writes only under `$WORK`):

```bash
LIMIT=800 REPEATS=3 SEEDS=0,1,2 BATCH_SIZE=32 \
  bash competition/hero-20261213/submissions/ft-hf/reproduce.sh
```

It downloads the pinned checkpoint and dataset QA tables plus the image shards the frozen
selection needs, rebuilds the 800-row clean-validation document, generates one greedy completion
per question on both sides, scores both with the two project evaluators, and prints the paired
comparison. `[[LEAD: confirm the public fork branch that carries `reproduce.sh` and
`projects/thai_spatial/`, and replace this line with its link — the handoff marks that branch
PENDING.]]`

**Training** used Halo's offline image-GRPO entry point with a reconstructed runtime config:
`scripts/training/grpo/offline.py` + the run's YAML (Qwen3.5-4B, one epoch, LR 1e-6 cosine,
`max_completion_length` 768, per-device batch 1 with gradient accumulation 8, bf16, gradient
checkpointing, LoRA r32/α64 on the text tower). `[[LEAD: link the exact config file in the
public fork — the handoff does not include it.]]`

**Compute and cost.** Training: 1× H100 on Modal, 1,166 steps, 4,047 s, peak 10,942 MiB,
≈ $24.91 across the combined arm's Modal stages (the project's earlier real-image arm adds 2.93
H100-hours and $12.56; recorded project total about 8.7 H100-hours and $37.47). The 800-row
three-pass measurement: 1× H200 HF Jobs job, 5,231 s, $7.27. (Per-platform detail under
“Platforms used”.)

## Third-party materials

| Material | Version / revision | Licence | Use |
| --- | --- | --- | --- |
| `Qwen/Qwen3.5-4B` | `851bf6e8…` | Apache-2.0 | base model (the submitted fine-tune) |
| `google/gemma-4-E4B-it` | `4ecc2ba6…` | Gemma licence | negative-result family |
| `mistralai/Ministral-3-8B-Instruct-2512-BF16` | **not pinned in any run artifact** — the base revision is recorded as a gap | Mistral licence | negative-result family |
| `meta-models/Muse-Glimmer-30B` | `1297fd7d…` | per model card | negative-result family |
| `SmartWhatt/thai-spatial-unified` (`v1.1.0`) | `6c696f3c…` | per-row image licences; package `other` | training and evaluation corpus |
| `SmartWhatt/thai-spatial-real-frozen` | `0262f5c1…` | per-row (CC0 / PD / CC BY / CC BY-SA) | real-photo source partition |
| `Gal1leo2425/Thai-Spatial-3D` | `c9a0e359…` | CC0 | rendered 3D-scene partition (50,000 scenes) |
| Wikimedia Commons · YFCC100M · iNaturalist · Openverse · Open Images | — | per image (allowlist) | real photographs |
| Poly Haven models, HDRIs and floor textures | — | CC0 | rendered scenes (Blender/Cycles) |
| `mistral-large-2512` via Mistral Batch | — | Mistral terms | frozen four-stage real-image QA generation and verification |
| `SmartWhatt/thai-spatial-eval` | `8322038f…` | `other` | frozen clean evaluation documents and metrics |

The real-image QA generation config names `mistral-large-2512` as the generation, critic and
final-generation model; the Qwen4/GLM entries in the same config are pilot/candidate settings,
not part of the frozen pipeline. Tools (not partner platforms): Halo 1.3.1 (base commit
`f46dfdbb0bd1217101ed308fd449485d0602d01e`), vLLM 0.32.0, Hugging Face Transformers 5.26,
Blender/Cycles.

Trained artifacts of the negative tracks — `SmartWhatt/thai-spatial-ministral-drift` and
`SmartWhatt/thai-spatial-ministral-recovery` — are public. The model and dataset cards state
that they are for the White Circle Halo Competition.

## Limitations

- **References are automated.** Real-image labels are verifier accepts; rendered labels are exact
  generated-scene geometry. Nothing here is human-verified and no annotation-accuracy percentage
  is claimed. The untouched base already scores 0.4675 strict on clean validation under the native
  evaluator (0.44875 under the combined harness), so label noise exists but the task is far from
  solved by a prior.
- **Legacy and clean contracts are incompatible** and never pooled. The legacy test strict value
  for the checkpoint (0.39) is not evidence against its clean 0.59125/0.620.
- **Three repeats of greedy decoding are deterministic, not statistical.** We do not report a
  confidence interval on the paired delta; the sealed-test interval is a 95 % bootstrap interval
  for a single-model value.
- **The sealed test is a single-model measurement** with no base counterpart shipped; it is not
  a paired delta.
- **One run per family at one budget.** Cross-family differences are not a controlled
  architecture comparison.
- **Known training residue:** 33 of 1,512 cached completions (2.2 %) carry a fabricated
  `</think>` in the training render (the model hit the 768-token cap before closing its thinking
  channel). These targets are wrong; they were 2.2 % of rows and did not prevent the gain, and
  they are a fix-before-next-round item.
- **Licence reality:** the dataset is a collection of separately licensed works; 4,635 real
  images are CC BY-SA and carry share-alike on redistribution, and the package itself may carry a
  separate licence. Per-row attribution and the rendition notice are in the dataset card.
- **No real application was tried.** This is a benchmark-only post-train. `[[LEAD: confirm —
  the handoff does not say whether any application was attempted.]]`

**Team lead: @smartwhatt**

## Platforms used

- **Modal** — the combined arm (the submission): dataset preparation (correction, clean
  evaluation-set build, RL-pool and SFT data builds), the reported training run (1× H100,
  1,166 optimizer steps, 67.5 minutes, peak 10,942 MiB), the control runs, rollouts and
  vLLM-served evaluations, plus checkpoint merge and publication. 58 Modal stages: 42 CPU
  data-preparation/publication stages and 16 on one H100 each (4 training, 12 serving); about
  5.8 H100-hours, ≈ $24.91 estimated. The project's earlier real-image arm ran on the same Modal
  app (2.93 H100-hours, ≈ $12.56 estimated), so the recorded project total is about 8.7
  H100-hours and ≈ $37.47.
- **Baseten** — the `zai-org/GLM-5.3-Flash` VLM teacher for the project's synthetic-question
  pilots and candidate comparisons: the reviewed-image pilot, the 3/6/9-candidate ablation, the
  controlled comparison and a 207-candidate blind-solver rerun; about $0.30 recorded across the
  runs (e.g. 11/14 reviewed images accepted, 21 questions, $0.021). These were pilot/candidate
  runs; the frozen real-image QA was generated with Mistral Batch.
- **OpenRouter** — `qwen/qwen4-35b-a3b` in the same synthetic-question pilot and as the blind
  solver: the 200-image pilot (815 calls, 969K input / 371K output tokens, $0.19, cap $5), a
  $0.157 full-set rerun and a $0.017 solver rerun, about $0.36 recorded. Pilot work, not the
  frozen dataset generator.
- **Hugging Face Jobs** — the Qwen hero continuation and the Gemma, Mistral and Muse recovery
  runs, and the official three-repeat measurement, 1× H200 at $5.00/GPU-hour (phase 1: 36 jobs,
  35,532 GPU-seconds, $49.37; phase 2 added $34.58; recorded total $83.94 of the
  participant-confirmed $150 credit pool; the repeat job took 5,231 s, $7.27).
- **Mistral Batch / Mistral API** — generation and verification of the real-image QA: a frozen
  four-stage `mistral-large-2512` pipeline (visual object grounding with Thai labels and boxes,
  independent localization verification, deterministic program construction and Thai
  verbalization, semantic answer verification). 15,843 images annotated and 30,340 questions
  accepted; the run stopped when the account's Mistral credit limit was reached, and the exact
  spend is not recorded in the repository.
- **Hugging Face Hub** — model and dataset repositories during the run (private), the public
  model/dataset releases required at submission, and this writeup Space.
- **GitHub** — code: a private competition repository; the public fork with the final code and
  the submission manifest.

*Platforms not used, so not claimed: Nebius Token Factory, Firecrawl, White Circle's API, Brev,
B200/B300, A100, GCP/AWS or any other GPU provider. Lovable only if this writeup had been hosted
there (it is not).*

## Provenance

Every result number above maps to a `results.json` record; contracts are labelled, never merged.

| Where it appears | Record id | Contract |
| --- | --- | --- |
| Headline 0.44875 → 0.59625; lenient/compliance/Thai | `hf_official_repeat_combined` | C1 |
| Native 0.4675 → 0.615 | `hf_official_repeat_native` | C2 |
| Frozen val 0.620 and slices; image-free control | `hf_frozen_native_val`, `hf_image_free_control` | C3 |
| Sealed test 0.59125 and slices | `hf_frozen_native_test` | C4 |
| Dataset counts | `dataset_contract` | published manifest |
| Reward ablation | `r2_reward_shape_ablation`, `r2_other_reward_arms` | C10 |
| Mistral strict/semantic drift | `mistral_diagnostic`; `mistral_original` | C7 |
| Mistral recovery | `mistral_recovery` | C7 (60-row clean selection) |
| Gemma null and saturation | `gemma_recovery` | C8 |
| Muse fixed-path result | `muse_fixed` | C9 |
| SFT negatives | `qwen_sft_combined_5e5`, `qwen_sft_combined_1e5` | C11 |
| Rendered-only control | `qwen_rendered_only_control` | C3 comparison |
| Hero continuation | `qwen_hero_cont` | C1 (incremental, not the submission) |
| Training/measurement compute | `hf_official_repeat_combined` (`compute`) | C1 |

The platform figures above are copied from the handoff's ready “Platforms used” block, which is
audited in the project's partner-track record; they are cost/usage figures, not evaluation
results.

---

# Build notes — not for publication

**Shape.** Static Space (no GPU, no Python): `README.md` = the content above, plus a `figures/`
directory. Total figure payload 544 KB (seven PNGs, largest 98 KB), well inside the Space limits;
do not upload model weights, datasets, logs or private links.

**Files to upload.**

- `figures/a_dataset_composition.png`, `b_qwen_official_repeat.png`,
  `c_reward_shaping.png`, `d_cross_model_outcomes.png`, `e_mistral_strict_semantic.png`,
  `f_mistral_answer_form.png`, `g_gemma_saturation.png` — the PNGs are 150 dpi and readable;
  the editable SVGs stay in the handoff.
- Captions to keep under each figure: `figures/captions.md` (already shortened above).
- Use the exact line `Team lead: @smartwhatt`.

**Open items where the handoff does not supply the Space, marked `[[LEAD …]]` above.**

1. Public code: the fork branch that carries `reproduce.sh`, `projects/thai_spatial/` and the
   training config is PENDING in `HANDOFF_LINKS.md`. Without it the reproduction section is not
   publishable as written.
2. Example image: no image bytes are in the handoff (`examples/README.md`). The rendered CC0
   scene `sp3d_easy_015361` may be embedded (fetch from `Gal1leo2425/Thai-Spatial-3D`); the real
   example cannot be embedded without checking its per-row licence.
3. “No real application was tried” — confirm, or name the application.
4. X post URL and Space URL are the participant's to publish. The team lead posts, then fills
   `competition/submission.yaml` `writeup` and `finetune.post`.
5. For the public card links, link the model/dataset repositories (current HEADs are public and
   the HEAD model card is relabelled); cite the pin only as the measured weights revision.
6. The judged manifest's `description` currently reports the superseded Modal pair
   (0.455 → 0.615) while its `result` block reports the repeat pair used above
   (0.44875 → 0.59625). The lead should align it before publishing so the Space and the manifest
   agree.
7. The handoff intro says “four other model families were trained”; the records contain three
   (Gemma, Ministral, Muse). Confirm the count and, if a fourth trained family exists, add its
   result; otherwise the title and this page say three.
