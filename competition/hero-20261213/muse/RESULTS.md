# Muse Glimmer 30B — Thai spatial hero round (bounded, 2026-12-13)

Track `ft-meta`. Base model `meta-models/Muse-Glimmer-30B` at revision
`1297fd7dfeac4598948a5d15886968435c81c2b7` (Apache-2.0, 29.78B dense VLM: 50-layer vision tower,
projector, 52-layer decoder). Data: `SmartWhatt/thai-spatial-unified` at revision
`6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (v1.1.0). Compute: HF Jobs, one H200 (143,771 MiB), Halo
`public.ecr.aws/whitecircle/halo:hopper` image. Every training step ran in Halo's offline GRPO trainer.

## Outcome

**The round trained cleanly but did not beat its own base on the strict validation contract, so no
checkpoint was published.** The trained adapter and its 200-row evaluation are kept privately as
evidence only.

| Workload | Base | Trained (checkpoint-296) | Delta |
| --- | ---: | ---: | ---: |
| Strict accuracy, 200 validation rows | 0.330 | 0.325 | −0.005 |
| Lenient accuracy | 0.500 | 0.525 | +0.025 |
| Answer-format compliance | 0.610 | 0.610 | 0.000 |
| Thai reasoning consistency | 0.100 | 0.075 | −0.025 |
| Final answer Thai | 0.610 | 0.610 | 0.000 |
| Strict, real slice (100 rows) | 0.270 | 0.240 | −0.030 |
| Strict, rendered slice (100 rows) | 0.390 | 0.410 | +0.020 |

The differences are within one standard error on 200 rows (about ±0.033 for a 0.33 rate); this round
shows no measurable improvement, not a degradation either.

## Gate evidence (passed before the round)

One H200 job, 7 minutes, all on the pinned revision:

- LoRA r16 on the language model's seven projections (95,846,400 trainable parameters, 0.32 %); model
  memory 55.64 GB bf16, inference peak 70.26 GiB, training peak 58.52 GiB.
- Genuine image-conditioned Thai inference in Muse Glimmer's native format: `to=self` reasoning
  segments and a `to=user` answer segment carrying `<answer>…</answer>` (native reasoning rate 1.0,
  native answer rate 0.73, answered turns 0.71).
- Deterministic gated reward on a known row: gold completion reward 1.0 and correct, wrong completion
  exactly 0.0.
- One image-bearing offline-GRPO row through Halo's path: 8 image groups × 8 completions, 2 optimizer
  steps, finite grad norms 0.1748 and 0.1104, adapter checkpoint saved and reloaded, 8-row
  base-vs-trained evaluation 0.75 → 0.875 strict.
- Reward diagnosis on the 64 sampled turns: legacy extraction 0.000 correct, fixed extraction 0.234
  strict / 0.3125 semantic / 0.516 lenient — a reward-format mismatch, not a spatial or Thai failure.
  The model drafts `<answer>` blocks inside its reasoning; `NativeReply.clean_text` removes those drafts
  before extraction and correctness dispatches by source through the validated combined reward
  (`score_combined_completion`), so a rendered direction row accepts a bare direction while ordered and
  set rows keep the object-chain convention.

## Round configuration

- Rollout policy: the untouched base, in-process transformers, 150 prompts × 8 samples, temperature
  1.0, top-p 1.0, max 768 new tokens, seed 42. 1200 completions, 671.7 generated tokens/s batched at
  8 prompts × 8 samples per forward, 17 minutes.
- Prompt pool: 75/25 rendered/real (112 rendered + 38 real) from the unified v1.1.0 train split, the
  project's stratified sampler, one prompt per scene group. 33.7 % strict correctness, 60.5 %
  format compliance, 54.3 % lenient.
- Trainer: Halo offline GRPO, image groups, LoRA r16/alpha 32, LR 1e-6 cosine, warmup 6, grad
  accumulation 4, chunked log-probs, quantile-norm advantages, `grpo` loss, min-log-prob −3.0,
  gradient checkpointing, one epoch → 296 optimizer steps, 932 s training, peak 64.7 GiB.
- Reward: `projects/thai_spatial/configs/rl/rewards_gated_auxiliary.yaml` — correctness 1.0 plus
  correctness-gated 0.05 answer-format, 0.05 Thai reasoning, 0.05 Thai final answer; a wrong answer
  scores exactly 0.
- Evaluation: the same fixed 200-row validation selection (100 real + 100 rendered) for both models,
  greedy, the same prompt and pinned chat template, max 768 tokens.

## Why the checkpoint is not published

The brief's publication rule is to publish only when the trained model beats its own base on the same
contract. Strict accuracy fell by 0.5 points overall (rendered +2, real −3) and lenient rose 2.5
points, all inside the 200-row noise band, so the round produced no evidence of a better policy and the
adapter stays private.

## Artifacts (private)

HF dataset `SmartWhatt/thai-spatial-hfjobs`, run directory `hero/muse-20261213T071759Z/`:

- `checkpoint/` — `adapter_model.safetensors` (191,802,160 bytes), `adapter_config.json`, the Halo
  processor/tokenizer/chat-template files, `trainer_state.json`, scheduler state. This is the trained
  checkpoint-296, backed up immediately after training.
- `evidence/` — `eval_base.json`, `eval_trained.json`, `decision.json`, `rollout.stats.json`,
  `rollout.samples.jsonl` (all 1200 turns with raw text and every correctness policy's verdict),
  `selection.json`, `predictions_{base,trained}.jsonl`, `train.log`, `summary.txt`.
- `rl/offline_grpo/` — `train.jsonl` (150 image groups with completions and rewards),
  `rollout.stats.json`, `rollout.samples.jsonl`.
- Code bundle `code/muse.tgz`; branch `hero/muse` of the private copy.

## Reproduction

`bash projects/thai_spatial/hfjobs/pack_code.sh muse`, then submit
`bash /workspace/competition/hero-20261213/muse/run_hero.sh` on one H200 with the Halo Hopper image
(the earlier `run_gate.sh` reproduces the gate). Both scripts are in
`competition/hero-20261213/muse/`; the round config is
`competition/hero-20261213/muse/offline-grpo-muse-glimmer-30b-thai-spatial.yaml`.

## What was measured where

| Stage | Wall time | Job |
| --- | ---: | --- |
| Gate, 4 attempts (harness/reward fixes; attempt 4 passed) | 18 min total | see `ledger/muse.json` |
| Hero round v1 (trained 296 steps; checkpoint lost to a harness assertion) | 43 min | `6b1e3b3083f78225c4a23084` |
| Hero round v2 (trained + evaluated + backed up; no publish) | 59.7 min | `6b1e469fcc12545d65665141` |

Every job id, cost and metric is in `competition/hero-20261213/ledger/muse.json`. Total spend about
$10 of the $25 track cap.
