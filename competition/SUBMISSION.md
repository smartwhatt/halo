# Submission — ft-mistral

<!-- One page at most. This file says in words what submission.yaml says in fields; keep the two in
step and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` @ `fb3313d2` (LoRA adapter on the text tower)
- Best-use tracks: none (Hugging Face Jobs was the compute platform; it is not one of the
  competition's partner platforms)
- Team lead: @smartwhatt
- Branch of the public fork that holds the final code: `submission/ft-mistral`

## What changed and why

We post-train Ministral 3 8B with Halo to answer Thai spatial-reasoning questions about real photos
and rendered scenes, and the round-1 recipe **did not improve on its base model**. The submission's
contribution is therefore the diagnosis, not a gain: it publishes the round-1 adapter as a research
artifact and shows, with three passes per side on a frozen 200-row contract, that the measured
collapse is an answer-format regression rather than lost visual grounding.

The recipe was Halo offline GRPO (`scripts/training/grpo/offline.py`) on 320 image-conditioned
prompts sampled from a 75/25 rendered/real curriculum, LoRA r32/α64 on the text tower, 304 optimizer
steps at LR 1e-6, no KL anchor, with a correctness-gated reward. The work adds
`projects/thai_spatial/hfjobs/`: the Ministral data-subset and record recovery, Halo's own VLM
render path for generation, the gated reward, row export, the bounded recovery driver, the
diagnosis/evaluation drivers and this package's repeat-evaluation driver. Halo source is untouched.

## Result

One H200 job generated and scored both sides three independent times each on the fixed 200-row mixed
clean-validation manifest (100 real + 100 rendered, greedy, seeds 0,1,2). Strict symbolic accuracy:
**0.4400 → 0.2567**. Under the project's semantic answer policy, on the same predictions:
**0.4600 → 0.4367**. The loss is concentrated on real photos (strict 0.49 → 0.1633; rendered 0.39 →
0.35) and is the answer surface: the adapter answers `<answer>เกาะอยู่ด้านบนของหาดทราย</answer>`
where the base answers `<answer>ด้านบน</answer>`. Paired per pass (seeds 0/1/2): 43/43/43 base-only,
8/9/8 adapter-only, 45/45/45 both, 104/103/104 neither. Answer-format compliance is 0.935 → 0.89.

The three passes are independent generation runs, not copies: greedy decoding on this bf16 vision
path does not reproduce byte-identical completions, so the adapter's strict accuracy varies by 0.005
across passes (the base's does not). The bounded recovery arm (LR 2e-7, KL 0.02, 120 steps) prevents
the drift but does not gain: on its pre-registered 60-row selection no checkpoint beats the base and
no adapter weights were retained.

## How to reproduce

```bash
# the full 3-repeat 200-row measurement (finetune.eval_command)
bash competition/hero-20261213/submissions/ft-mistral/reproduce.sh
# the short 30-minute pipeline check (run.command)
SEEDS=0 LIMIT=40 STRIDE=5 NO_UPLOAD=1 bash competition/hero-20261213/submissions/ft-mistral/reproduce.sh
```

One H200: downloads the public base model, the public adapter and the pinned dataset release,
verifies the committed `eval_manifest.json` selection hash, generates and scores three passes per
side, and prints `REPEAT_RESULT` with strict and semantic numbers per source and the paired
discordant counts. Training: `finetune.command` with `training-config.yaml`.

## What it builds on

`mistralai/Ministral-3-8B-Instruct-2512-BF16` (base model), `SmartWhatt/thai-spatial-unified` (data,
revision `6c696f3c`), Halo 1.3.1's offline-GRPO trainer and VLM render path, and Poly Haven CC0
assets for the rendered partition. No other team's unpublished work was used.

## Limits

The result is negative: the track asks for a model that gets measurably better at something useful,
and this one does not. The point of the package is a reproducible diagnosis on a fixed contract, not
a claim of capability loss (the semantic number says the capability is largely intact). The recovery
arm is evidence-only — its checkpoint weights were not retained, because no checkpoint met the
pre-registered selection bar. Both references are automated: the strict comparator is the project's
own symbolic matcher, not a human benchmark. The model and dataset repositories are private today
and must be made public by the participant; `final_review` stays false in this prepared commit.

## Acknowledgment

- Rules read and accepted by: @smartwhatt, 2026-12-09
