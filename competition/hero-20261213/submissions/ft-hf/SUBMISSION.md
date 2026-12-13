# Submission

<!-- One page at most. The handed-in description for the ft-hf track: it says in words what
competition/submission.yaml says in fields, so update both in the same commit and state no number here
that the manifest does not hold. competition/SUBMISSION.md and this package copy are byte-identical. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-4B (base) → SmartWhatt/thai-spatial-4b-rl-combined @ cd93beb6 (trained)
- Category (optimization tracks): — (post-training track)
- Reference row (optimization tracks): — (post-training track)
- Best-use tracks: modal, baseten, openrouter
- Team lead: @smartwhatt
- Branch of the public fork that holds the final code: `submission/ft-hf`

## What changed and why

The repository gains `projects/thai_spatial/`: a Thai spatial-reasoning data and evaluation pipeline — a
corrected unified real+rendered dataset contract (license-carrying image rows, repaired question
semantics), deterministic symbolic-answer scoring, an image-free shortcut control — and Halo-native
offline image-GRPO recipes plus the commands that reproduce each stage. The model is Qwen3.5-4B
post-trained with Halo's existing VLM offline-GRPO trainer (LoRA r32/alpha 64 on the text tower, vision
tower frozen, one H100, 67.5 minutes, 1,166 steps) on 1,228 non-saturated image groups, with a
correctness-gated reward that pays only the exact symbolic answer plus small gated format and Thai-language
terms. The real-image questions were generated and verified by a frozen four-stage Mistral Batch pipeline
with `mistral-large-2512` (visual grounding, localization verification, deterministic program construction
with Thai verbalization, semantic answer verification); the offline-GRPO completions were sampled from the
base model itself. The point is that a small open VLM learns the benchmark's answer convention and Thai
reasoning without losing spatial accuracy. This work changes no Halo source file; it adds project code and
competition artifacts.

## Result

Measured by one shared paired harness on the fixed clean combined validation set (800 questions: 400 real,
400 rendered; greedy decoding, temperature 0.0, max 1,024 new tokens, prompt `combined_system_th/2`, one
H200): **strict symbolic accuracy 0.44875 for the base model → 0.59625 for the merged checkpoint**
(+0.1475; 142 checkpoint-only vs 24 base-only items of 800; McNemar chi-square 82.46, p about 1e-19). That
is the measured mean of three seed-labelled passes per side (seeds 0,1,2) in one HF Jobs run (job
6b1e701c83f78225c4a2675d); greedy decoding makes them byte-identical, so the spread is 0. The original
canonical Modal single run measured 0.455 → 0.615 (+0.160) on the same 800 items; it is
recorded in the manifest notes as a different generation stack and is not the repeat measurement. On the
sealed clean test set that original run measured 0.4225 → 0.5713 (146 candidate-only vs 27 base-only), and
on the legacy test set 0.2825 → 0.39. The checkpoint's separate frozen native evaluation scores 0.620
strict / 0.650 lenient / 0.98875 compliance / 1.000 Thai reasoning on clean validation and 0.59125 /
0.62125 / 0.9875 / 1.000 on the sealed clean test; those are single-model scores without a shipped base
counterpart and are never reported as a paired delta. Image-free control on clean validation: 0.000 strict
against 0.620 with images. `result.repeats` is 3 (see Limits).

## How to reproduce

```bash
# the short command from run.command in submission.yaml: inside the public Halo 1.3.1 image, download the
# pinned models and validation slice, rebuild the frozen clean-validation document (deterministic), generate
# greedy completions for 40 rows on both sides (one pass each), score both with both evaluators, and print
# the native and combined per-side values and the paired comparison. This is the pipeline check for the
# organizers' rerun budget, not the result measurement.
LIMIT=40 REPEATS=1 BATCH_SIZE=8 bash competition/hero-20261213/submissions/ft-hf/reproduce.sh
```

One H200, about 5 minutes (`run.minutes`) including both model downloads and the frozen-set rebuild. The
result block above is produced by `finetune.eval_command`, the full 800-row three-pass evaluation on the
same harness and image (job 6b1e701c83f78225c4a2675d). It reuses the reproduction tooling under
`competition/hero-20261213/repro/`.

## What it builds on

- Qwen/Qwen3.5-4B, Apache-2.0, revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` — the base model.
- `Gal1leo2425/Thai-Spatial-3D` @ `c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4` — a teammate's public
  rendered 3D-scene dataset, the source of the rendered image partition.
- Poly Haven CC0 models, HDRIs and floor textures — assets used to render that partition.
- Halo 1.3.1 (the competition branch) — the training, PEFT merge, evaluation and serving paths this work
  reuses; the work adds recipes and project code, not framework changes.

## Limits

- The references are automated verifier accepts (real images) and exact generated-scene geometry
  (rendered images), not human-verified labels; every accuracy number measures agreement with them.
- The pairing protocols are different and never mixed: the result block is the combined paired harness,
  measured three times per side (the original canonical Modal run is a different generation stack, kept in
  the manifest notes); the native evaluator's numbers are single-model values (checkpoint 0.620 / 0.59125
  canonical; the repeat run measured the checkpoint and the base natively at 0.4675 → 0.615, labelled
  separately).
- The legacy evaluation contract keeps yes/no-phrased questions whose gold answer is a direction word, so
  a literal answer scores zero there by construction (legacy test pair 0.2825 → 0.39, never compared with
  the clean contract).
- Weak slices remain: ordered answers (0.188) and label/between questions (0.097) on the sealed clean
  test. The 75/25 mixture did not beat the 100%-rendered control arm on the fixed validation sets (within
  noise), so the checkpoint is selected for real-photo prompt coverage, not a measured mixture gain.
  Combined SFT was tried and was not a viable starting point.
- The private training corpus mixes CC BY, CC BY-SA and CC0 images under per-row licences; redistribution
  must keep each row's licence and attribution, and the rendered partition derives from CC0 assets. The
  model, the dataset and the eval documents are private today: the organizers' pipelines cannot read a
  private Hub repository, so the training data, the model and the eval documents must be published (or a
  licence-compatible reproduction subset published) before this package can be judged — that decision is
  the participant's, not this agent's.
- `result.repeats` is 3: each side was measured three times (eval seeds 0,1,2) in one job; greedy decoding
  makes the three passes byte-identical, and the reported pair is the measured mean. Greedy completions
  are deterministic within one generation stack but not across stacks, so the canonical Modal single run
  (0.455 → 0.615) differs from the repeated in-image measurement and is kept, labelled, in the manifest
  notes. The reproduce chain has not been executed from a clean checkout on the base commit yet.

## Acknowledgment

- Rules read and accepted by: @smartwhatt, 2026-12-09
