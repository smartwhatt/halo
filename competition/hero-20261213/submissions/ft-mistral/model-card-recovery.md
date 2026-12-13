---
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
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

# Ministral 3 8B — bounded recovery arm (mitigation evidence)

This repository preserves the **recovery arm** of the ft-mistral track of the **White Circle Halo
Competition**. It is a research artifact, not a submitted model.

**It carries no adapter weights.** The recovery run trained four LoRA checkpoints
(`checkpoint-30/60/90/120`) from the untouched base under a conservative recipe: the round-1 cached
rollouts filtered to 120 non-degenerate groups (68 real photos + 52 rendered), a real-heavy mix,
LR 2e-7, 120 steps, `kl_beta` 0.02 against the PEFT adapters-off base, and a pre-registered
selection rule — the earliest checkpoint not below the untouched base on a 60-row clean selection.
**No checkpoint reached that bar**, so the driver stopped by design, never chose a checkpoint, and
never copied a checkpoint into its uploaded outcome. The checkpoint weights were container-local
and are gone. This repository keeps everything else the run produced: its config, its per-checkpoint
predictions on the clean selection, and its metrics, so the mitigation claim is auditable.

## What the recovery arm showed

On the pre-registered 60-row selection (first 30 fixed-manifest ids per source; greedy):

| candidate | strict overall | strict real | strict rendered | semantic overall |
| --- | ---: | ---: | ---: | ---: |
| untouched base | **0.5167** | **0.5667** | 0.4667 | 0.5167 |
| round-1 drift adapter (same subset) | 0.2833 | 0.2000 | 0.3667 | 0.4000 |
| recovery checkpoint-30 | 0.5000 | 0.5667 | 0.4333 | 0.5000 |
| recovery checkpoint-60 | 0.4833 | 0.5333 | 0.4333 | 0.4833 |
| recovery checkpoint-90 | 0.5000 | 0.5333 | 0.4667 | 0.5000 |
| recovery checkpoint-120 | 0.5000 | 0.5333 | 0.4667 | 0.5000 |

Paired base vs checkpoint-120 on those 60 rows: 30 both correct, 1 base-only, **0 trained-only**,
29 neither.

The conservative recipe **prevented the format drift** (every checkpoint reproduces the base's
answer-style distribution; its semantic accuracy equals its strict accuracy) but did not gain on the
base. The mitigation conclusion is narrow and negative: under this recipe the policy is anchored to
the base's answer contract; there is no correctness gain to submit.

## Files

- `recovery_config.yaml` — the exact Halo offline-GRPO config the run used (its `dataset` path is
  the run's private container path; repoint it at the cached rows).
- `selection.json` — the 120-group filtered real-heavy mix the recipe trained on.
- `selection_checkpoint-*.jsonl` — each checkpoint's greedy predictions on the 60-row selection.
- `metrics/recovery_selection_metrics.json` — the measured table above.
- `ancestry.json` — job id, recipe, and why the adapter weights are absent.

## Limitations

- **The weights are not here.** Only the evidence of the selection decision is.
- The 60-row selection comparison is single-pass and small; a difference below ~0.08 is inside its
  noise. No recovery checkpoint beat the base, which is the only claim made.
- Higher-LR recovery under the same filtered mix was not tested (it was outside the authorized band
  of the recovery round). The next experiment should be a higher-LR pass guarded by the same
  format-aware early stop.

Team lead: @smartwhatt. Prepared for the White Circle Halo Competition.
