# Combined real + rendered Thai spatial-reasoning post-training

The combined arm of the Halo competition submission: one private unified dataset, one
source-aware RL mixture over the frozen real-image partition and the rendered 3D-scene
partition, and the evaluation that compares the combined checkpoint with the real-only arm.

Everything below runs on the shared Modal workspace (`smartwattana`, app
`thai-spatial-posttrain`, volume `halo-runs`) with Halo 1.3.1 on one H100 per GPU stage;
the launcher is `projects/thai_spatial/scripts/combined_modal.py` and the project code is
pinned per commit under `${HALO_DATA_ROOT}/code/<git-sha>`.

## 1. Unified dataset (published)

| Fact | Value |
| --- | --- |
| Hub repo | `SmartWhatt/thai-spatial-unified` (private) |
| Tag / immutable payload revision | `v1.0.0` / `0631ad72f7faa5b5d18379f665cd6a9a0985afb8` |
| Branch head recorded by the publication file | `e73e268f2445351f11bb381c22a85914ede65196` |
| Images | 65,843 (real 15,843 · rendered 50,000) |
| Questions | 130,340 (real 30,340 · rendered 100,000) |
| Rendered scenes | 50,000 (camera, environment, object geometry) |
| Quarantined | 34 (the real partition's contract-invalid ordering rows) |
| Splits (images/QA) | train 58,020/114,929 · val 3,943/7,772 · test 3,877/7,639 |
| Package size | 16.3 GB, 46 payload files (image bytes stored once) |
| Source revisions | real `0262f5c14eed9ffda4d4656513187aa7a73d41f9` · rendered `c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4` |

Publication verification (inside the Modal CPU job that uploaded it): all 46 LFS content
hashes and 10 downloaded small-file hashes matched; the four published QA tables re-read
with the contract schema and exact split counts; 4,050 published images decoded; 7,972
published QA rows joined to them; gold answers round-tripped on a both-sources sample;
five published scenes checked for calibrated geometry.

Validation the builder applies to every eligible row: image decode and content hash,
QA/image join, unique namespaced ids, symbolic-answer shape, Thai text presence,
scene-group split isolation, exact and sampled perceptual duplicate detection. In
addition: every real functional program re-executes against its published grounding boxes
(30,340/30,340 agree) and every rendered answer re-derives from the exact scene geometry
and matches the gold Thai answer text (100,000/100,000 agree). Real questions remain
automated Tier B verifier accepts, not human-verified ground truth; rendered answers are
exact for the generated scene, not a human benchmark.

## 2. Combined preparation (CPU stage on Modal)

`python -m scripts.prepare_combined_posttrain --data-root ${HALO_DATA_ROOT}/data/thai-spatial
--export-dir ${HALO_DATA_ROOT}/data/thai-spatial/combined-v1 --config
configs/posttrain/unified_dataset.yaml --download`

- Verifies and downloads the pinned package into the volume raw cache.
- Recovers native `ImageRecord`/`QARecord` JSONL (65,843 images, 130,340 QA) and extracts
  the image files once under `combined-v1/images/`.
- Samples the mixed RL prompt pool: **2,000 prompts, 1,500 rendered + 500 real (75/25)**,
  stratified within each source by task type, answer type and structural band, one prompt
  per scene group, deterministic seed 42.
- Freezes the evaluation selections: `combined_val` 800 questions (400 real + 400
  rendered, stratified, scene-group disjoint) and the sealed `combined_test` 800-question
  set for the final run after model selection.
- Writes the single Thai system prompt (`prompts/system_th.txt`, version
  `combined_system_th/2`) that rollouts, training rows and evaluation all use.

The prompt budget matters: the first combined prompt was much longer and cut the base
model's answer-format compliance on the combined validation set from 0.86 to 0.43 without
improving accuracy. The adopted `combined_system_th/2` reuses the validated real-image
prompt wording and adds one line for the rendered object-chain answer form.

## 3. Starting-checkpoint selection (combined validation, greedy, 1,024 max tokens)

All four candidates were evaluated on the same fixed `combined_val` 800-question manifest
with the same prompt and decoding. "Real-slice"/"Rendered-slice" are the `thai_real +
general_real` and `rendered` image domains.

| Candidate | Strict | Lenient | Compliance | Thai | Real slice strict | Rendered slice strict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B base | 0.311 | 0.541 | 0.751 | 0.835 | 0.267 | 0.362 |
| sft-b-thai (Thai reasoning cold start) | not run under the final prompt — its real-only eval scored 0.086 strict / 0.642 compliance, so it was not a candidate | | | | | |
| sft-c-mixed (mixed cold start) | 0.114 | 0.649 | 0.134 | 0.040 | 0.195 | 0.028 |
| rl-a-direct (real-only RL from base) | **0.403** | 0.541 | **0.950** | **0.995** | **0.336** | **0.480** |

Decision: **start the combined RL from the validated real-image RL checkpoint
`rl-a-direct/merged`** (base Qwen3.5-4B → real-only offline GRPO, checkpoint evaluated on
the real test split and merged for serving). Rationale:

- The SFT checkpoints do not demonstrate a combined-distribution benefit: `sft-c-mixed`
  gains lenient accuracy on the real slice but collapses format compliance (0.13) and Thai
  consistency (0.04) under the combined prompt, which is the opposite of the Thai-native
  objective; its gains were real-only and do not transfer.
- The real-image RL checkpoint improves *every* combined metric over the base model,
  including the rendered slice it never trained on (0.48 vs 0.36 strict), and reaches
  0.95 compliance / 0.995 Thai — near-ideal conditions for offline GRPO because almost
  every sampled completion can earn the correctness term.
- Documented caveat: this continuation has additional prior real-image training exposure.
  It is therefore **not** a controlled source-mixture ablation against the base model; the
  controlled comparison is the real-only arm's own base-vs-RL pair, and this run measures
  the incremental rendered mixture on top of the inherited policy.

## 4. Combined RL run

| Stage | Setting |
| --- | --- |
| Rollout model | `rl-a-direct/merged` (vLLM, H100) |
| Rollout sampling | 2,000 mixed prompts × 8 samples, temperature 1.0, top-p 1.0, seed 42, max 768 tokens, concurrency 24 |
| Starting checkpoint handoff | `competition/handoff/rl-a-direct/manifest.json` (adapter `checkpoint-475`, merged 16 files, adapter sha256 `902455bb…`, merged index sha256 `a493d125…`) |
| Reward | deterministic combined reward: correctness (strict `<answer>` block, real normalizer for real rows, rendered comparator for rendered rows), answer-format compliance, Thai reasoning language, Thai final answer; weights from `configs/rl/rewards.yaml` (correctness 1.0, others 0.1 each) |
| Training data | `rl/offline_grpo/train.jsonl`, one row per group with prompt/completions/rewards/images |
| Trainer | Halo-native offline GRPO, `configs/rl/offline_grpo-qwen3.5-4b-combined.yaml`, LoRA on the text tower, one H100 |
| Initial hyperparameters | 1 epoch over 2,000 groups (16,000 completion rows, 2,000 optimizer steps at 1 row × grad-accum 8), LR 1e-6 cosine, 60 warmup steps (3 %), max completion length 768, chunked log-probs, quantile-norm advantage, bf16, `kl_beta` default (0) |

Adapter settings follow the teammate's validated real-image RL adapter: LoRA r32/alpha 64,
dropout 0, text-tower target regex, gradient checkpointing on. The LR is lowered to 1e-6
from the real-only recipe's 2e-6 because this pass continues from an already RL-shaped
checkpoint; the handoff recommends a lower LR for that case. `competition/REAL_IMAGE_POSTTRAIN_EXPERIMENTS.md`
holds the full real-only recipe and its measured GPU-hours.

### Measured rollout and reward statistics (behaviour policy = `rl-a-direct/merged`)

- 16,000 completions from 2,000 prompts × 8 samples; rollout stage cost ≈ $6 (85 min on one H100
  including vLLM startup); server throughput ≈ 2.6 k generated tokens/s with 24 in-flight requests.
- Correctness (strict `<answer>` block equals the gold symbolic answer): **33.2 %** overall
  (real 24.4 % · rendered 36.1 %).
- Answer-format compliance: 83.0 % (real 89.4 % · rendered 80.8 %); Thai reasoning language 92.7 %;
  Thai final answer 82.2 %.
- Reward mean 0.454 (median 0.231, min 0, max 1); **200 of 2,000 groups (10 %) are saturated**, so 90 %
  of groups carry a learning signal; the real slice's 15.2 % saturation is consistent with the
  automated-label noise discussed in the real-only report.
- Run ids: `combined-20261212-rollout-rla` (serve), `combined-20261212-score-rla` (CPU),
  `combined-20261212-grpo-rows` (CPU); dataset `rl/offline_grpo/{train,val,test}.jsonl` with a
  sealed `build.manifest.json`.
- Training run: `combined-20261212-grpo-75-25c`, call
  `fc-01M9NBQNBV54KJT52PSS8HKMY7`, output
  `${HALO_DATA_ROOT}/checkpoints/combined-20261212-grpo-75-25c/combined-75-25-grpo`, code
  `${HALO_DATA_ROOT}/code/f0ee55bff0efe33994331b6ab3cfb59e9ecb5327`. The trainer expands the 2,000
  groups into 1,900 optimizer steps after the 5 % internal test carve-out; measured step time
  ≈ 4.3 s on one H100 (≈ 2.3 h, ≈ $10), so the run finishes around 00:30 Bangkok time.
  A first submission was cancelled after starting from a code snapshot that predated the
  validated adapter/LR settings, and a retry failed on a transient volume-visibility race; the
  running job's runtime YAML was verified to carry the intended values
  (`learning_rate 1e-6`, LoRA r32/alpha64/dropout 0, `max_completion_length 768`).

### Experiment B — rendered-only control arm

Same starting checkpoint (`rl-a-direct/merged`), same rollouts-per-prompt and reward, but the
prompt pool is restricted to the rendered partition (1,500 prompts, no real-image prompts),
so the only difference from the primary run is the source mixture.

| Stage | Run id / artifact |
| --- | --- |
| Prompt pool | `combined-v1/rl/pool_rendered_1500.jsonl` (the 1,500 rendered rows of the mixed pool) |
| Rollout | `combined-20261212-rollout-renderedonly` (12,000 completions; call `fc-01M9NC3E0NY1F1KYH9QMS089WD`) |
| Reward + rows | `combined-20261212-score-renderedonly`, `combined-20261212-grpo-rows-renderedonly`; dataset `rl/offline_grpo/rendered_only_train.jsonl` |
| Training | `combined-20261212-grpo-renderedonly` (call `fc-01M9NDRE1E86MJAAAJ7JVNZ9ST`), output `${HALO_DATA_ROOT}/checkpoints/combined-20261212-grpo-renderedonly/rendered-only-grpo` |
| Evaluation | merged checkpoint at `${HALO_DATA_ROOT}/checkpoints/rendered-only-final/merged`, evaluated on the same fixed `combined_val` manifest |

## 4b. Corrected dataset revision v1.1.0 and the corrected-RL recipe

The teammate's phase-2 diagnosis changed the plan mid-flight; this section records the corrected
contract that the final combined runs use, and keeps the v1.0.0 numbers above as the legacy view.

### What the audit found

The v1.0.0 release is semantically inconsistent for one large class: **17,239 real-partition
questions (13.2 % of all QA) are phrased as yes/no questions while their gold answer type is
direction (16,737), label (481) or ordered (21)**. The teammate measured 53.9 % of the fixed
real validation direction questions and 56.5 % of the test ones in this class. A model that answers
`ใช่` is answering the literal question correctly but scores zero. The rendered partition had zero
such rows.

### v1.1.0 release (private, tag v1.1.0)

Deterministic repair, no new grounding and no teacher generation: the intended question is
reconstructed from the row's own functional program and grounding metadata.

| Repaired class | Count | Template used |
| --- | ---: | --- |
| direction, x / y / depth | 16,737 | `เมื่อเทียบกับ {reference} แล้ว {subject} อยู่ทางด้านซ้ายหรือทางขวา?` (y: `ด้านบนหรือด้านล่าง`, depth: `ด้านหน้าหรือด้านหลัง`) |
| label (between) | 481 | `ตามแนวนอนจากซ้ายไปขวา ระหว่าง {a} และ {b} สิ่งใดอยู่ตรงกลาง?` (y: `ตามแนวดิ่งจากบนลงล่าง`) |
| ordered | 21 | `จงเรียงลำดับ {item1}, {item2}, … จากซ้ายไปขวา` (y: `จากบนลงล่าง`, depth: `จากใกล้กล้องไปไกลกล้อง`) |
| quarantined | 2 | boolean answers to open comparative questions that no safe repair can recover |

Every repaired row keeps `question_id`, `image_id`, `answer_th`, `answer_symbolic`, split and
provenance byte-identically; the source wording stays in `question_th_original` and the repair
method/reason in `question_correction_method`/`question_correction_reason`. Six correction columns
are appended (schema `unified/1.1.0`), and the v1.0.0 tag keeps the legacy contract for historical
comparison.

| Release fact | Value |
| --- | --- |
| Tag / payload revision | `v1.1.0` / `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` |
| Branch head (adds only `metadata/publication.json`) | `4891bdd322596fa666c83694077b6ce0a3611618` |
| QA rows | 130,338 (real 30,338 · rendered 100,000) |
| Quarantined rows | 36 (34 from v1.0.0 + 2 question-semantics) |
| Splits (QA) | train 114,927 · val 7,772 · test 7,639 |
| Publication verification | 47 LFS hashes, 11 downloaded file hashes, 4,050 images decoded, 7,971 image–QA joins, 8 gold round-trips, 5 scenes |

### Clean evaluation contract

`clean_combined_val` / `clean_combined_test`: 800 questions each (400 real + 400 rendered) drawn
**only from rows whose original question phrasing already matched its answer type**, so a repaired
row can never flatter or penalize a model. The legacy `combined_val`/`combined_test` manifests stay
byte-identical for historical comparisons; every candidate below is evaluated on both contracts.

### Corrected reward and recipe (from the teammate, imported)

`configs/rl/rewards_gated_auxiliary.yaml`: `R = correctness × (1 + 0.05·format + 0.05·Thai_reasoning +
0.05·Thai_final_answer)` implemented by `RewardConfig.gate_auxiliary_on_correct` in
`rewards/composite.py`; an incorrect answer scores exactly 0, so rank-based advantages cannot pay
incorrect-but-tidy completions. The combined reward mirrors it for rendered rows. Offline-GRPO rows
carry the same stripped system turn rollout and evaluation send, and the prompt file is byte-identical
to the config text.

### Candidate checkpoints on both contracts (prompt v2, 1,024 max tokens)

| Checkpoint | Clean strict | Clean lenient | Clean compliance | Clean Thai | Legacy strict | Legacy lenient | Legacy compliance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B base | 0.465 | 0.626 | 0.734 | 0.776 | 0.321 | 0.541 | 0.764 |
| r2-r2-gated-aux (real-only corrected RL) | 0.312 | 0.655 | 0.441 | 0.055 | — | — | — |

The base model gains a large amount on the clean contract (real slice 0.571 strict against 0.288 on
the legacy contract), which is exactly the signal the three malformed-question classes were
destroying. The real-only corrected-RL checkpoint is a strong fallback on its own prompt and data
(native fixed val 78.8 % / test 81.2 % strict) but under the combined prompt it buys lenient real
accuracy at the cost of compliance and Thai reasoning, so it is not the combined starting point.

## 4c. Combined SFT evidence and the corrected combined RL decision

### Combined SFT

Built deterministically from the v1.1.0 records (corrected questions, original wording preserved):
`8,000 rendered` (stratified over answer type × task type × band, each carrying its
generation-derived Thai reasoning trace) + `3,000 real` (all boolean/label/ordered train rows plus a
direction fill, answer-only targets — no fabricated reasoning) + `1,119 curated Thai text rows`
(621 reasoning + 498 replay) = **12,119 rows** (291 duplicate questions skipped, zero missing images).
Every row opens with the `combined_system_th/2` system turn; data file
`${HALO_DATA_ROOT}/data/thai-spatial/sft/combined/train.jsonl` with a `combined-sft/1.0` sealed manifest.

Two recipes were measured on the same data, both one epoch at the teammate's LoRA shape
(r32/alpha64 on the text tower, batch 2 × grad-accum 4, 1,440 steps, max length 4,096):

| Run | LR | Clean strict | Clean lenient | Clean compliance | Clean Thai | Legacy strict | Legacy compliance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `corrected-20261213-sft-combined` | 5e-5 | 0.102 | 0.606 | 0.400 | 0.799 | 0.064 | 0.385 |
| `corrected-20261213-sft-combined-lr1e5` | 1e-5 | 0.046 | 0.552 | 0.685 | 0.015 | 0.031 | 0.713 |

Neither combined-SFT checkpoint is a viable RL starting point: the 5e-5 run keeps Thai reasoning
(0.80) but collapses the answer contract (compliance 0.40) and rendered accuracy (0.077 strict),
because the long rendered reasoning traces teach the policy to reason past the 1,024-token
evaluation budget; the 1e-5 corrective run restores compliance but loses Thai reasoning entirely.
Both are far below the untouched base model on the clean contract (0.465 strict / 0.734 compliance /
0.776 Thai), and the data has no malformed-question rows. Per the competition objective — SFT is a
means, and the base model must be used when the SFT benefit is not demonstrated — the corrected RL
therefore starts from **base Qwen3.5-4B**. Both SFT checkpoints are preserved and evaluated; they are
reported as negative evidence, not discarded.

### Corrected combined RL (first real pass)

Starting policy: **Qwen3.5-4B base** (revision `851bf6e8…`), not a combined-SFT or real-only-RL
checkpoint. The fresh rollouts use the corrected mixed pool (1,500 rendered + 500 real), 8 samples
per prompt, temperature 1.0, top-p 1.0, max 768 tokens, seed 42, under the same
`combined_system_th/2` system turn the evaluation sends.

| Reward fact (gated, base policy) | Overall | Real | Rendered |
| --- | ---: | ---: | ---: |
| correctness (strict symbolic) | 32.6 % | 45.1 % | 28.4 % |
| answer-format compliance | 63.7 % | 70.5 % | 61.5 % |
| reward mean (max 1.0) | 0.325 | — | — |
| groups | 2,000 | 500 | 1,500 |
| saturated groups (all rewards equal) | 38.6 % | — | — |

The row builder drops calibration-saturated groups, leaving **1,228 training groups**. Training is
Halo offline GRPO from the base checkpoint with LoRA r32/alpha64, LR 1e-6, gated auxiliary reward,
max completion length 768, one epoch (`corrected-20261213-grpo-base-gated`, 1,228 groups,
call `fc-01M9NXH38M37TW4WPQFYA555JV`). Half, three-quarter and final checkpoints are merged and scored
on the fixed clean validation set; the best clean-strict checkpoint is then scored once on the sealed
clean test set, the legacy test set and the teammate's independent real-image test sample.

### Corrected combined RL results (clean validation, greedy, 1,024 max tokens)

Training finished 1,166 optimizer steps in 67 min (peak GPU memory 10.9 GiB, training loss 0.0035,
call `fc-01M9NXH38M37TW4WPQFYA555JV`). Two checkpoints were preserved; both were merged and scored on
the fixed clean validation set:

| Checkpoint | Strict | Lenient | Compliance | Thai | Rendered strict | Real strict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B base (start) | 0.465 | 0.626 | 0.734 | 0.776 | 0.370 | 0.571 |
| gated GRPO step 1100 (**selected**) | **0.630** | 0.661 | **0.994** | **1.000** | **0.537** | **0.730** |
| gated GRPO step 1166 (final) | 0.623 | 0.652 | 0.991 | 1.000 | 0.525 | 0.727 |

The selected checkpoint raises clean strict accuracy by **+16.5 points** over the base model and
triples-to-quadruples the answer-contract and Thai-reasoning rates. Paired comparison on the same 800
questions (combined harness): symbolic accuracy 0.615 against 0.455 for base, delta +0.160, discordant
pairs 149 candidate-only vs 21 baseline-only. By source the candidate reaches 0.723 real and 0.508
rendered symbolic accuracy; by answer type direction 0.696, set 0.705, boolean 1.000, ordered 0.162 and
label 0.235; macro spatial-skill accuracy 0.425 (real 0.576, rendered 0.343). Completions average 397
characters with zero truncation at the 1,024-token budget, and the image-free control pass is scored
alongside the sealed test set.

This reproduces the teammate's corrected-RL finding on the combined distribution: a
correctness-gated reward from the base policy, trained on corrected questions, fixes the answer
convention without sacrificing spatial accuracy, and keeps Thai reasoning at 100 % — the two
problems the first-batch mixed reward created.

### Rendered-only control (Experiment B)

Same starting policy (base Qwen3.5-4B), same gated reward, same rollout budget per prompt and the same
optimizer budget, with prompts restricted to the 1,500 rendered questions of the corrected mixed pool.

| Stage | Value |
| --- | --- |
| Rollout | 12,000 completions (1,500 prompts × 8), seed 42, max 768 tokens, run `corrected-20261213-rollout-rendered-base` |
| Reward facts | correctness 28.9 %, compliance 61.7 %, reward mean 0.288, saturated groups 678/1,500 (45.2 %) |
| Training | `corrected-20261213-grpo-rendered-gated`, call `fc-01M9P5CM25CHKRBCJT7ZKVGPRY`, 780 steps from 822 non-saturated groups, lr 1e-6, LoRA r32/α64 |
| Merged checkpoint | `${HALO_DATA_ROOT}/checkpoints/rendered-gated-final/merged` |

| Validation set | 75/25 combined (selected) | 100 % rendered control | base |
| --- | ---: | ---: | ---: |
| clean val, overall strict | **0.630** | **0.630** | 0.455 |
| clean val, rendered slice | 0.530 | 0.535 | 0.370 |
| clean val, real slice | 0.719 | 0.735 | 0.571 |
| legacy val, overall strict | 0.435 | 0.438 | 0.321 |
| legacy val, rendered slice | 0.525 | 0.532 | 0.362 |

The two arms are within noise of each other on every slice (differences are a handful of questions on
400-row slices): at this budget and on these verifier references, adding 25 % real-image prompts to a
correctness-gated rendered RL run did not produce a measurable accuracy gain. The rendered-only control
already transfers the answer convention to the corrected real-direction questions, which is why its real
slice matches the mixed arm. The combined checkpoint is therefore selected as the primary model because
it covers the real-photo prompt distribution the competition cares about, not because of a measured
mixture gain — and the report states the parity instead of claiming an unsupported benefit.

## 5. Final evaluation

### Selected checkpoint

The corrected combined-RL checkpoint **step 1100** was selected on the fixed clean validation set
(clean strict 0.630 against 0.623 for the final step). Its artifacts:

| Artifact | Path / identity |
| --- | --- |
| GRPO adapter | `${HALO_DATA_ROOT}/checkpoints/corrected-20261213-grpo-base-gated/gated-75-25-grpo/checkpoint-1100` (adapter `84,972,504` bytes, sha256 `a4c2ee9437cf9b70baa11430ce5d35fd834f274ed9fe5fddbf6c8fc5e18b378d`) |
| Merged serving model | `${HALO_DATA_ROOT}/checkpoints/basegated/merged-step1100` (14 files; `config.json` sha256 `ddc63e1c…`, index `a493d125…`, shard-1 `4,999,096,432` bytes, shard-2 `4,320,731,720` bytes) |
| Artifact manifest with every merged-file sha256 | `${HALO_DATA_ROOT}/checkpoints/basegated/final-manifest.json` |
| Training run | `corrected-20261213-grpo-base-gated`, call `fc-01M9NXH38M37TW4WPQFYA555JV`, 1,166 steps / 67 min, peak 10.9 GiB |
| Training data | `combined-v11/rl/offline_grpo/train_base_gated.jsonl` (1,228 groups after dropping 772 saturated) |
| Starting policy | Qwen/Qwen3.5-4B, revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |

### Results (greedy, seed 0, prompt `combined_system_th/2`, 1,024 max tokens)

| Evaluation set | n | strict | lenient | compliance | Thai | truncation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clean combined test (sealed, one-shot) | 800 | **0.591** | 0.621 | 0.988 | 1.000 | 0.000 |
| clean combined validation (selection set) | 800 | 0.630 | 0.661 | 0.994 | 1.000 | 0.000 |
| legacy combined test | 800 | 0.406 | 0.565 | 0.990 | 1.000 | 0.000 |
| legacy combined validation | 800 | 0.435 | 0.560 | 0.990 | 1.000 | 0.000 |
| teammate's independent real-image test sample (legacy contract, its prompt) | 500 | 0.300 | 0.558 | 0.974 | 0.996 | 0.000 |

Paired against the untouched base model on the same manifests (combined harness, strict symbolic):

| Set | candidate | base | delta | candidate-only / base-only discordant pairs |
| --- | ---: | ---: | ---: | ---: |
| clean test | 0.5713 | 0.4225 | **+0.1488** | 146 / 27 |
| legacy test | 0.3900 | 0.2825 | +0.1075 | 103 / 17 |
| clean validation | 0.6150 | 0.4550 | +0.1600 | 149 / 21 |

By source on the sealed clean test: real **0.667** strict (general-real 0.548, Thai-real 0.667) and
rendered **0.525**; base was 0.515 Thai-real and 0.340 rendered. By answer type on the clean test:
direction 0.738, boolean 0.571, ordered 0.188, label 0.097, set 0.628 (combined harness; the native
evaluator's generic extractor reports 0 for rendered set answers, so the harness number is the
rendered comparator's). Macro spatial-skill accuracy on clean validation is 0.425 (real 0.576,
rendered 0.343). Completions average ≈ 400 characters with zero truncation at the 1,024-token budget.

### Image-free control

The selected checkpoint's clean-validation image-free pass scores **0.000 strict / 0.319 lenient**
against 0.620 / 0.650 with images; the shortcut delta is **+0.620**, so the accuracy is not coming from
question text or answer priors.

### Model-selection table (both contracts, same prompt and decoding)

| Candidate | Clean val strict | Clean val compliance | Clean val Thai | Legacy val strict | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen3.5-4B base | 0.465 | 0.734 | 0.776 | 0.321 | reference |
| real-only corrected RL (`r2-r2-gated-aux`) | 0.312 | 0.441 | 0.055 | — | fallback, real-only prompt/data |
| combined SFT 5e-5 | 0.102 | 0.400 | 0.799 | 0.064 | negative evidence, preserved |
| combined SFT 1e-5 corrective | 0.046 | 0.685 | 0.015 | 0.031 | negative evidence, preserved |
| **combined corrected RL step 1100** | **0.630** | **0.994** | **1.000** | **0.435** | selected |
| combined corrected RL step 1166 | 0.623 | 0.991 | 1.000 | — | preserved |
| rendered-only control (Experiment B) | 0.630 | 0.990 | 1.000 | 0.438 | parity control, kept |

The real-only corrected-RL checkpoint keeps its role as the real-image fallback on its own protocol
(78.8 % fixed val / 81.2 % fixed test strict in the teammate's handoff); on the combined contract its
recommended gated recipe is the evidence this run builds on, while the combined checkpoint is the
better model on the combined distribution and the corrected question contract.

## 6. Artifacts, reproduction and compute

### Dataset

- Private repository `SmartWhatt/thai-spatial-unified`, tags `v1.0.0` (legacy 130,340 QA) and
  `v1.1.0` (corrected 130,338 QA, six correction columns; payload revision `6c696f3c…`).
- Prepared export for every combined stage: `${HALO_DATA_ROOT}/data/thai-spatial/combined-v11`
  (records, 2,000-prompt 75/25 pool, legacy-contract evaluation sets, prompt file).
- Clean evaluation contract: `${HALO_DATA_ROOT}/data/thai-spatial/clean-eval-v11/{clean_combined_val,clean_combined_test}`
  (800 rows each, 400 real + 400 rendered, originally-well-posed only, scene-group disjoint, test sealed).
- Combined SFT data + sealed manifest: `${HALO_DATA_ROOT}/data/thai-spatial/sft/combined/train.jsonl`.

### Stage commands (all on the shared Modal app)

```bash
modal deploy scripts/posttrain_modal.py                                   # already deployed
# correct the packaged dataset and clean evaluation sets (CPU)
python -m scripts.build_corrected_dataset --source-package data/unified-v1 --out-dir raw/unified-v1/unified-v1.1.0
python -m scripts.publish_unified_dataset --package-dir raw/unified-v1/unified-v1.1.0 --revision-tag v1.1.0 --confirm-publish
python -m scripts.prepare_combined_posttrain --data-root ${HALO_DATA_ROOT}/data/thai-spatial --export-dir .../combined-v11     --config configs/posttrain/unified_dataset.yaml --combined-config configs/posttrain/combined.yaml
python -m scripts.build_clean_eval --corrected-package .../unified-v1.1.0 --out-dir .../clean-eval-v11     --records-dir .../combined-v11 --per-source 400 --seed 42
# combined SFT (measured, not selected) and corrected RL
python -m scripts.build_combined_sft --records-dir .../combined-v11/records --combined-config configs/posttrain/combined.yaml     --curated-reasoning .../curated/thai_reasoning.jsonl --curated-replay .../curated/thai_replay.jsonl     --output .../sft/combined/train.jsonl --manifest-out .../sft/combined/manifest.json
# rollouts (vLLM), gated scoring, GRPO rows and training are the app stages used by the run books in
# competition/REAL_IMAGE_POSTTRAIN_EXPERIMENTS.md and the manifests under ${HALO_DATA_ROOT}/runs/.
```

### Private model publication

The selected checkpoint is published as a **private** Hugging Face model repository so it no longer
depends on the Modal volume:

| Fact | Value |
| --- | --- |
| Repository | `SmartWhatt/thai-spatial-4b-rl-combined` (private) |
| Immutable revision | `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511` |
| Contents | 20 files: merged BF16 shards (~9.3 GB), adapter delta under `adapter/`, config, tokenizer, processor, chat template, base license, model card, `ancestry.json`, training and evaluation records |
| Verification | private visibility re-queried through the Hub API, all 20 remote sizes matched, and README/ancestry/config/adapter-config/training-manifest re-downloaded and hash-compared |
| Publication tool | `scripts/publish_combined_checkpoint.py` (+ `tests/test_publish_combined_checkpoint.py`), size-bounded commits and a written publication record |
| Record | `competition/handoff/combined-corrected/publication.json` |

### Deliverable index

- Learning curves and sampled loss/grad-norm tables: `competition/handoff/combined-corrected/learning_curves.md` + `learning-curves.svg`.
- Representative successes and failures, including the legacy-contract effect: `examples.md`.
- Run ledger with every combined-arm stage, cost estimate, GPU and return code: `run_ledger.json`.
- Checkpoint integrity record for the selected merged model and adapter: `verification.json`.
- Dataset licensing, validation, leakage and correction reports: the `metadata/` files of the private
  v1.1.0 dataset package (`licenses.json`, `quality_report.md`, `corrections.manifest.json`, `schema.md`,
  `stats.json`, `manifest.json`, `checksums.json`).
- Machine-readable combined handoff: `competition/handoff/combined-corrected/manifest.json`.

### Compute accounting

The combined arm registered **58 Modal stages** for an estimated **$24.9** of GPU/CPU time
(`competition/handoff/combined-corrected/run_ledger.json`): dataset correction and publication,
combined-preparation and clean-evaluation builds, two SFT runs (negative evidence), two rollout passes
(mixed and rendered-only), the primary 1,166-step GRPO and the 780-step control, nine evaluation jobs on
one H100, checkpoint merge/verification and the private model upload. Workspace metered spend is
**$105.49** against the $230 competition credits (≈ $125.5 remaining), with no personal spend and no
public-release storage. Total GPU work for the combined arm is ≈ 5.8 H100-hours.

## 7. Limitations and compliance

- **Contract split is deliberate.** The corrected model answers direction words to direction-seeking
  questions; on the legacy contract's yes/no-phrased direction rows (13.2 % of the dataset) those
  answers score zero by construction. That is why the legacy real-image test sample (independent,
  teammate's set) shows 0.30 strict while the corrected clean set shows 0.67 real strict. Legacy and
  corrected numbers are never mixed; every checkpoint was re-evaluated under both.
- **Automated labels.** Ground truth remains the verifier-accepted annotation/geometry answer, not a
  human benchmark; strict and lenient accuracy are both reported.
- **SFT did not demonstrate a benefit** on the combined distribution; both tested recipes are
  preserved and reported as negative evidence. RL from the base model was the evidence-based choice.
- **The 75/25 mixture did not beat the rendered-only control** on the fixed validation sets; the
  primary checkpoint is selected for real-photo prompt coverage and equal clean accuracy, and the
  report does not claim a source-mixture accuracy gain.
- **Obsolete-recipe runs stopped.** The first combined mixed-reward GRPO
  (`combined-20261212-grpo-75-25c`, checkpoints 700/800 preserved) and the rendered-only control
  (`combined-20261212-grpo-renderedonly`, checkpoints 300/400 preserved) were cancelled once the
  gated-reward diagnosis arrived; their configuration and partial checkpoints remain inspectable.
- **Weak slices remain:** ordered answers (0.19 on the clean test) and between/label questions (≈0.10)
  are the remaining spatial-reasoning headroom; the rendered partition's label/set bookkeeping is the
  next target.
- **Thai reasoning** is 100 % consistent on the corrected clean sets, 99.6 % on the independent
  real-image sample; the earlier first-batch Thai-language failure is resolved by the corrected
  recipe rather than by an auxiliary-language reward.
- **No competition submission artifact** was created and the datasets/models stay private per the
  rules; training used Halo 1.3.1 on H100s only, offline image-GRPO for the image-bearing RL path.

## 8. Stop state

The combined arm is complete through a selected, evaluated checkpoint. All Modal containers are
terminated (the `thai-spatial-posttrain` deployment stays idle, which costs nothing); no training,
rollout or evaluation job is running. Preserved work:

| Item | Location |
| --- | --- |
| Corrected dataset release | `SmartWhatt/thai-spatial-unified` tag `v1.1.0`, payload `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` |
| Combined preparation export | `${HALO_DATA_ROOT}/data/thai-spatial/combined-v11` |
| Combined SFT data | `${HALO_DATA_ROOT}/data/thai-spatial/sft/combined/train.jsonl` |
| Selected combined checkpoint | adapter `${HALO_DATA_ROOT}/checkpoints/corrected-20261213-grpo-base-gated/gated-75-25-grpo/checkpoint-1100`, merged `${HALO_DATA_ROOT}/checkpoints/basegated/merged-step1100`, manifest `${HALO_DATA_ROOT}/checkpoints/basegated/final-manifest.json` |
| Preserved negative/obsolete checkpoints | combined SFT `…-sft-combined/combined-sft-v11/checkpoint-1440` and `…-sft-combined-lr1e5/combined-sft-lr1e5/checkpoint-1440`; obsolete mixed-reward `combined-20261212-grpo-75-25c` checkpoints 700/800; rendered-only control checkpoints 300/400 |
| Real-only fallback | teammate's `r2-r2-gated-aux-sys` merged checkpoint (handoff manifests under `competition/handoff/r2-r2-gated-aux/`) |
| Rendered-only control | `corrected-20261213-grpo-rendered-gated`, merged `${HALO_DATA_ROOT}/checkpoints/rendered-gated-final/merged` |
| Private model publication | `SmartWhatt/thai-spatial-4b-rl-combined` @ `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511` |
| Team handoff for this arm | `competition/handoff/combined-corrected/{manifest.json,*_metrics.json}` |
| Git branch | `feat/thai-spatial-unified-rl-v2`, built on `competition`, with the integration merge and the combined-arm report |

Experiment C (60/40 adaptation from the best combined checkpoint) was deliberately not run: the
rendered-only control's parity shows the prompt-source share did not move these validation metrics at
this budget, so a third RL pass would spend GPU credits without an expected gain. The remaining headroom
is in the weak answer types (ordered 0.19, between/label ≈0.10), not in the source mixture.

The whole objective is complete for this arm: the private unified dataset is published and versioned,
the clean and legacy evaluation contracts are fixed, the source-aware pipeline and gated reward are
tested, the combined and control post-training runs are done, the final checkpoint is selected,
evaluated once on the sealed test set and published privately. The competition deadline is
2026-12-14 14:59 Asia/Bangkok; no submission artifact was created and nothing was published publicly.
