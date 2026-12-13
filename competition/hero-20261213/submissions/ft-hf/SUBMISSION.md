# Submission — ft-hf

<!-- One page at most. The handed-in description for the ft-hf track: it says in words what
competition/submission.yaml says in fields, so update both in the same commit and state no number here
that the manifest does not hold. competition/SUBMISSION.md and the package copy are byte-identical. -->

## Track

- Track: ft-hf
- Base model: `Qwen/Qwen3.5-4B` @ `851bf6e8` (Apache-2.0)
- Trained checkpoint: `SmartWhatt/thai-spatial-4b-rl-combined` @ `cd93beb6` (merged BF16 weights and the adapter)
- Dataset: `SmartWhatt/thai-spatial-unified` @ `6c696f3c` (tag `v1.1.0`)
- Evaluation bundle: `SmartWhatt/thai-spatial-eval` @ `8322038f`
- Best-use tracks: modal, baseten, openrouter
- Team lead: @smartwhatt
- Branch of the public fork that holds the final code: `submission/ft-hf`
- Write-up: https://huggingface.co/spaces/Gal1leo2425/halo-thai-spatial-qwen

## What changed and why

`projects/thai_spatial/` adds a corrected Thai spatial dataset contract (65,843 images, 130,338 QA rows;
17,239 malformed questions repaired; 36 quarantined), deterministic symbolic scoring with an
image-free control, and Halo-native offline image-GRPO recipes with a correctness-gated reward. The
model is Qwen3.5-4B post-trained with Halo 1.3.1 (LoRA r32/alpha 64 on the text tower, vision tower
frozen) to answer Thai spatial questions with Thai reasoning and exactly one `<answer>` block. The
reward pays 1.0 for the exact symbolic answer and only correctness-gated 0.05 terms for format, Thai
reasoning and Thai final answer, so a wrong answer earns nothing. The real-image questions were written
and verified by a frozen four-stage Mistral Batch pipeline on `mistral-large-2512`; the rendered answers
come from scene geometry. No Halo source file changed.

## Result

One HF Jobs H200 job measured both models on the same 800-row clean validation set (400 real + 400
rendered), greedy, three seed-labelled passes per side (seeds 0,1,2): **strict symbolic accuracy
0.44875 → 0.59625** (+0.1475; 142 checkpoint-only vs 24 base-only of 800; McNemar p ≈ 1.1e-19). The
passes are byte-identical, so the spread is 0 and the reported pair is the measured mean. The same
completions under the native evaluator: **0.4675 → 0.615**. The checkpoint alone scores **0.59125**
strict on the sealed clean test (95% CI 0.558-0.624) and 0.620 strict on clean validation in its frozen
native evaluation. Training: one H100 on Modal, 1,166 steps, 67.5 minutes, peak 10,942 MiB. The original
canonical Modal single run (0.455 → 0.615) is a different generation stack; it is kept in the manifest
notes, not reported as the result. Full tables, slices and the negative cross-model results (Gemma null,
Ministral drift, Muse not significant) are in the write-up.

## How to reproduce

```bash
# short pipeline check (run.command), measured 5 minutes on one H200
LIMIT=40 REPEATS=1 BATCH_SIZE=8 bash competition/hero-20261213/submissions/ft-hf/reproduce.sh
# the result measurement (finetune.eval_command), 800 rows x 3 passes (88 minutes)
LIMIT=800 REPEATS=3 SEEDS=0,1,2 BATCH_SIZE=32 bash competition/hero-20261213/submissions/ft-hf/reproduce.sh
```

The short command also ran from a scrubbed export of the submitted tree on one H200 (job `6b1eaa52`,
264 s; base 0.525 → checkpoint 0.700 strict on 40 rows). `reproduce.sh` downloads the pinned model and
dataset, rebuilds the frozen clean-validation document, generates and scores both sides, and prints the
paired comparison.

## What it builds on

`Qwen/Qwen3.5-4B` @ `851bf6e8` (Apache-2.0); `Gal1leo2425/Thai-Spatial-3D` @ `c9a0e359` (CC0 rendered
scenes, teammate); Poly Haven CC0 assets; Halo 1.3.1 (the competition branch; the work adds project
code, not framework changes).

## Limits

- References are automated verifier accepts and generated scene geometry, not human labels.
- The strict gain is real, but the answer form matters: the scorer accepts only the instructed bare
  direction on real photos, and it rejected at least one base answer written in the form of the system
  prompt's own example. A different convention would rank the models closer.
- The sealed test has no paired base score in this setup; 0.59125 is the checkpoint alone. The only
  paired sealed-test numbers come from the earlier Modal run (0.4225 → 0.5713), a different stack.
- Weak slices remain: ordered 0.188, label 0.097, hard 0.079 on the sealed clean test. The 75/25 mixture
  did not beat the 100%-rendered control (0.630 vs 0.620 under the same scorer); the checkpoint is kept
  for real-photo coverage, not a mixture gain.
- One run at one budget; no retraining with other seeds. Greedy decoding makes the evaluation
  repeatable, not noise-free.
- 33 of 1,512 checked training answers (2.2%) hit the 768-token cap with a fabricated closed thinking
  block; those targets are wrong and should be removed before another round.
- The runtime config is reconstructed; the original lived on the training volume and was not committed.
  The full `eval_command` clean-checkout run remains; the short `run_command` clean-export run passed.
- The dataset is a collection of separately licensed images: 10,705 CC BY, 4,635 CC BY-SA, 403 CC0 and
  100 public domain real photos, plus 50,000 CC0 rendered scenes; redistribution must keep each row's
  licence, attribution and source.

## Acknowledgment

- Rules read and accepted by: @smartwhatt, 2026-12-09
