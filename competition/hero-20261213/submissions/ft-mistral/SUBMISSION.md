# Submission — ft-mistral

<!-- One page at most. The handed-in description for the ft-mistral track: it says in words what
submission.yaml says in fields, so update both in the same commit and state no number here that the
manifest does not hold. The package copy and the root copy are byte-identical. -->

## Track

- Track: ft-mistral
- Base model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` @ `fb3313d2` (Apache-2.0)
- Trained adapter: `SmartWhatt/thai-spatial-ministral-drift` @ `a39d3aae`
- Recovery evidence (no weights): `SmartWhatt/thai-spatial-ministral-recovery` @ `7c82d547`
- Dataset: `SmartWhatt/thai-spatial-unified` @ `6c696f3c` (tag `v1.1.0`)
- Best-use tracks: none
- Team lead: @smartwhatt
- Branch of the public fork that holds the final code: `submission/ft-mistral`
- Write-up: https://huggingface.co/spaces/Gal1leo2425/halo-thai-spatial-ministral

## What changed and why

We post-train Ministral 3 8B with Halo on Thai spatial questions, and the round-1 recipe did not improve
on its base. The submission's contribution is the diagnosis: it publishes the round-1 adapter as a
research artifact and shows, with three passes per side on a frozen 200-row contract, that the measured
collapse is an answer-format regression, not lost visual grounding. The recipe was Halo offline GRPO on
320 image-conditioned prompts (75/25 rendered/real), LoRA r32/alpha 64 on the text tower, 304 steps at
LR 1e-6, no KL anchor, with a correctness-gated reward. The work adds the Ministral data-subset and
record recovery, Halo's VLM render path, the gated reward, the bounded recovery driver, the
diagnosis/evaluation drivers and the repeat driver. Halo source is untouched.

## Result

One H200 job measured both sides three independent times each on the fixed 200-row manifest (100 real +
100 rendered, greedy, seeds 0/1/2):

- Strict 0.4400 → 0.2567; semantic 0.4600 → 0.4367.
- Real strict 0.490 → 0.163; rendered 0.390 → 0.350.
- Answer form on the 100 real photos: bare/short 69 → 26, relation phrase 17 → 60, arrow 14 → 13, no
  block 0 → 1.
- Of the 37 real-photo questions only the base got right, 32 became relation phrases and 18 state the
  same relation and direction; 3 are real direction changes and 2 lost the answer block.
- Compliance 0.935 → 0.89.

What we ruled out: a broken reward (all 2,560 stored rewards reproduce exactly), a prompt mismatch
(2,560/2,560 re-render), lost images (the image tensor is present and removing it changes the answer),
and a dead training signal (168/320 prompts had both right and wrong answers; every step had a finite
gradient). The cause remains a hypothesis from the stored data: three quarters of the prompts were
rendered scenes whose reference answers accept a relation phrase, so the reward could not see the form
that breaks the real-photo half.

The bounded recovery (LR 2e-7, KL 0.02, 120 steps) prevents the drift but does not gain: no checkpoint
beat the pre-registered 60-row selection, and no adapter weights were retained.

## How to reproduce

```bash
# full 3-repeat 200-row measurement (finetune.eval_command)
bash competition/hero-20261213/submissions/ft-mistral/reproduce.sh
# short pipeline check (run.command)
SEEDS=0 LIMIT=40 STRIDE=5 NO_UPLOAD=1 bash competition/hero-20261213/submissions/ft-mistral/reproduce.sh
```

One H200 downloads the public base model, the public adapter and the pinned dataset release, verifies
the committed `eval_manifest.json` selection hash, generates and scores three passes per side, and
prints the strict and semantic numbers per source and the paired counts. Training: `finetune.command`
with `training-config.yaml`.

## What it builds on

`mistralai/Ministral-3-8B-Instruct-2512-BF16` @ `fb3313d2`; `SmartWhatt/thai-spatial-unified` @
`6c696f3c`; Halo 1.3.1's offline-GRPO trainer and VLM render path; Poly Haven CC0 assets for the
rendered partition. No other team's unpublished work was used.

## Limits

The result is negative: the track asks for a model that gets measurably better at something useful, and
this one does not. The package is a reproducible diagnosis on a fixed contract, not a claim of capability
loss; the semantic number says the capability is largely intact. Both references are automated, not
human labels. The real slice is 100 rows, so a difference of a couple of items is inside sampling noise.
The drift is measured under this project's prompt and strict comparator; a contract that accepted
relation phrases would score the adapter differently. The recovery is evidence-only: no checkpoint met
the pre-registered bar and no weights were retained. No human evaluation, no second seed for the answer
styles, and no fresh holdout beyond the frozen 200-row selection were run. The dataset is a collection
of separately licensed images; redistribution must keep each row's licence, attribution and source. The
model and dataset repositories are public, and `final_review` is true in the judged commit.

## Acknowledgment

- Rules read and accepted by: @smartwhatt, 2026-12-09
