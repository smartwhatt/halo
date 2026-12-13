# Final hero runs — living report

Final status at 2026-12-13 17:05 ICT. Every number is measured; remaining authorizations
are listed in section 5. The immutable fallback is the published Qwen3.5-4B
combined checkpoint, which no hero outcome can invalidate.

**Update 2026-12-13 20:20 ICT — diagnosis and recovery phase.** The negative results were
audited and bounded recoveries ran. Final verdict: **submit ft-hf only**. Gemma is a
powered null, Mistral is dropped after a format-drift diagnosis, Muse is a
non-significant +0.020, Nemotron and Inkling stay infeasible. The phase report is
[DIAGNOSIS_AND_RECOVERY.md](hero-20261213/DIAGNOSIS_AND_RECOVERY.md); the phase-2 spend
brings the total to $83.94.

## 1. Deadline and compute reality

- Official cutoff: 2026-12-14 14:59 ICT (2026-12-13 23:59 PT, 07:59 UTC), verified against
  `AGENTS.md` on the official `competition` branch.
- Reachable compute: **HF Jobs only**, H200 (Hopper) at $5.00/hr, verified with a real job
  (`torch 2.11.0+cu130`, driver 595.112.13, `import halo` from the public image).
- Modal: no CLI, token or keychain entry on this host — not usable this session.
- Brev: CLI session invalid; interactive re-login required — not usable this session.
- HF credit balance has no queryable API; $150 is participant-confirmed. Spend is recorded
  per job as `seconds / 3600 * 5.00`.

## 2. Guaranteed fallback (already trained, evaluated, published)

`SmartWhatt/thai-spatial-4b-rl-combined`, private, revision
`cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511`. Halo-native offline image GRPO on Qwen3.5-4B,
LoRA r32/alpha 64, 1,166 steps, 67 minutes on one H100, 1,228 non-saturated groups.

| Contract | Base | Trained | Delta |
| --- | ---: | ---: | ---: |
| Clean validation, 800 rows, greedy, seed 0 (native evaluator) | 0.465 | 0.620 | +0.155 |
| Clean validation, paired harness | 0.455 | 0.615 | +0.160 |
| Clean test, sealed, 800 rows (native evaluator) | — | 0.59125 | — |
| Clean test, paired harness | 0.4225 | 0.5713 | +0.1488 |
| Legacy validation, 800 rows | 0.321 | 0.435 | +0.114 |

Compliance 0.98875, Thai consistency 1.000, zero truncation at 1,024 tokens on clean
validation. Image-free control 0.000 strict / 0.319 lenient against 0.620 / 0.650 with
images (shortcut delta +0.620). References are automated verifier accepts and generated
scene geometry, not a human benchmark.

### Dataset contract, verified from the pinned v1.1.0 manifest

Downloaded `metadata/manifest.json` at revision `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5`
and summed the declared row counts:

| Fact | Value |
| --- | ---: |
| Images | 65,843 |
| QA rows | 130,338 (train 114,927 · val 7,772 · test 7,639) |
| Quarantined | 36 (34 source-audit + 2 unrepairable question semantics) |
| Corrected questions | 17,239 real (16,737 direction · 481 label · 21 ordered), 0 rendered |
| Rows unchanged | 113,099 |
| Scenes | 50,000 |
| Payload | 47 files, 16.30 GB |

Source revisions the manifest pins: real `0262f5c14eed9ffda4d4656513187aa7a73d41f9`,
rendered `c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4`.

**Metadata defect found:** `metadata/publication.json` in the repository still describes
v1.0.0 (130,340 QA, 34 quarantined, revision `0631ad72`). The v1.1.0 `metadata/manifest.json`
is the accurate document; the submission must cite the manifest and the tag revision, and
the stale publication file must be called out rather than used.

The Qwen hero job independently rebuilt the frozen sets from this revision and reported the
same contract: recovery of 65,843 images and 130,338 QA (real 30,338 · rendered 100,000);
pool 2,000 rows (1,500 rendered + 500 real); `combined_val` 800 (400 + 400); sealed
`combined_test` 800 (400 + 400).

## 3. Track status

| Track | Model | State | Evidence | Spend |
| --- | --- | --- | --- | ---: |
| ft-hf | Qwen/Qwen3.5-4B | fallback complete; **hero continuation +0.0175 val / +0.0150 test**, published private | `thai-spatial-qwen-hero@234ea218` | $17.15 |
| ft-mistral | Ministral-3-8B-Instruct-2512-BF16 | **format drift, dropped**: strict real 0.50 → 0.16 but semantic 0.53 → 0.50; KL recovery prevents drift, no checkpoint beats base | `hero-20261213/diagnosis/recovery/mistral/` | $10.89 |
| ft-meta | Muse-Glimmer-30B | **parity fixed; not competitive**: base 0.355 → 0.375, +0.020, p=0.42; Thai reasoning 0.06 | `hero-20261213/diagnosis/recovery/muse/` | $19.09 |
| ft-gemma | google/gemma-4-E4B-it | **powered null, dropped**: 514 mixed groups; best checkpoint ties base; 800-row +0.00125 (5 vs 4, p=1.0) | `hero-20261213/diagnosis/recovery/gemma/` | $26.24 |
| ft-nemotron | NVIDIA-Nemotron-3.5-Super-VL-120B-A12B | **infeasible-now** | `hero-20261213/NEMOTRON_INKLING_FEASIBILITY.md` | $0.00 |
| ft-inkling | Inkling-2-Small | **infeasible-now** | same memo | $0.00 |

### Why the two infeasible tracks are infeasible

- **Nemotron.** Lightning is text-only. Super VL is the only image model, and its image recipe
  is a composite full fine-tune that reserved 184–188 GB per GPU on 8× B300; Halo documents
  that ep8 full fine-tuning needs more memory than an H100 or H200 has. Offline GRPO is
  documented text-only on the family. HF Jobs has no B300 and no 8×H200 path that fits the
  budget or the 26-hour clock.
- **Inkling.** Inkling-2-Small is multimodal, but no image-bearing training path exists in
  Halo (no recipe, config or GPU image test). Its trainable form is LoRA over frozen
  quantized experts, whose served expert-LoRA path is SM100-Blackwell-only; HF Jobs has no
  SM100. EP2 needs 181.8 GiB per rank on a 267.7 GiB B300, above an H200's 143.8 GB.

## 4. Submission state

- `competition/hero-20261213/submissions/ft-hf/` holds the official-template manifest,
  one-page description, model card, reproduce commands, validation and authorization
  questions. It is a draft, not the final submission.
- `base_commit` is now `f46dfdbb0bd1217101ed308fd449485d0602d01e` (Halo 1.3.1, on
  `halo/competition`, ancestor of the branch). The earlier `d1828363` was 1.3.0 and did not
  match the runtime the runs used.
- The reproduce command is in-image: transformers generation with the native processor and
  chat template plus `scripts/evaluate_combined.py` scoring. The vLLM Docker sidecar was
  removed; the repro tooling it needs is merged from `hero/repro`.
- The ft-hf manifest validates against the official template with **0 errors and 1 warning**
  (the warning is `result.repeats: 1` against the 3-repeat rule; see
  `hero-20261213/repro/ft_hf_manifest_validation.json`).
- The dataset and checkpoint are private. Organizer access or a license-compatible public
  reproduction subset is required before the final hand-in; nothing is published without
  the participant's explicit approval.
- The 3-repeat requirement is not met for the 800-row manifest result: one pass exists per
  side. A 100-row paired stability check ran three times per side and was byte-identical
  (base 0.510, trained 0.680, spread 0.000), but that is a different, smaller contract and is
  labelled as such, not claimed as three repeats of the manifest result.

## 5. Authorization still required

1. Approve the final `track` and the manifest's judged submission (`final_review`).
2. Approve moving `base_commit` to `f46dfdbb` (1.3.1).
3. Approve publishing the private dataset/checkpoint or the organizer-access procedure.
4. Approve the public fork push and the writeup/X post for the ft-* track.

## 6. Shared technical contribution

The competition entry is one task contract trained across model families, not one model:

- **Task.** Given one image and a Thai question, produce short Thai spatial reasoning and a
  single Thai final answer in a machine-checkable convention (yes/no, left/right, above/below,
  near/far, a count, an entity label, or a left-to-right / top-to-bottom order).
- **Data.** A corrected unified corpus of 65,843 images and 130,338 QA rows, built from a
  frozen real-photo partition (15,843 images, automated verifier accepts) and a rendered 3D
  partition (50,000 scenes, 100,000 QA, exact scene geometry). Every row carries its license,
  attribution and source page; 17,239 real questions were repaired from a yes/no phrasing that
  could not match their direction/label/ordered gold answer, with the original wording kept.
- **Evaluation contract.** A clean 800-question validation set and a sealed 800-question test
  set, 400 real + 400 rendered each, drawn only from rows whose original phrasing already
  matched the answer type, scene-group disjoint. Legacy malformed-reference metrics are kept
  separate and never mixed with the clean contract.
- **Reward.** `R = correctness × (1 + 0.05·format + 0.05·Thai_reasoning + 0.05·Thai_final_answer)`.
  An incorrect answer scores exactly zero, so rank advantages cannot pay a tidy but wrong
  completion. The symbolic parser, Thai normalizer and rendered comparator are the validated
  project implementations, not family-specific rewrites.
- **Training.** Halo's native offline image GRPO. Rollouts are generated fresh from the current
  complete policy, scored deterministically, filtered to groups with correctness variance, and
  trained with LoRA. No SFT stage is repeated per family.
- **Negative results preserved.** Broad VLM-generated annotations were unreliable; hybrid
  geometry improved answer consistency but not annotation quality; ungated auxiliary rewards
  reinforced incorrect completions; mixed SFT degraded Thai reasoning or combined spatial
  performance (clean strict 0.465 base → 0.102 / 0.046); rendered-only and 75/25 combined RL
  reached validation parity at the preliminary budget.

## 7. Per-family implementation findings (measured)

| Family | What Halo needed | Evidence |
| --- | --- | --- |
| Qwen3.5-4B | nothing beyond the existing recipe; a batched transformers rollout loop is enough in a single-container job (1,709 tok/s on one H200) | smoke: 2 real steps, reload identical, 0.375 → 0.625 on 8 held-out rows |
| Ministral 3 8B | drop `min_pixels`/`max_pixels` (Pixtral's processor is not smart-resize); batch size 1 for mixed-size images | ten-check gate passed, 281 s, adapter save/reload, 8-row eval |
| Gemma 4 E4B | nest one image list per prompt in the batched processor call; the dense checkpoint is the `gemma4` class, public and not gated | trainer gate passed: 3 Halo steps, loss 0.0056, reload byte-identical, 0.75 on 4 held-out rows |
| Muse Glimmer 30B | drop `min_pixels`/`max_pixels` (Muse processor is not smart-resize); rendered direction gold carries a chain, so extraction must read the model's native `to=user`/`<answer>` turns | gate viable at 0.3125 correctness after extraction fix, 2 real steps and reload passed |

These are compatibility facts, not spatial results. Each round measures its own base-vs-trained
delta on the same 800-question clean validation contract.

### ft-mistral: a recorded negative transfer

Ministral 3 8B passed all ten compatibility checks — native Pixtral processor, genuine image
inference, native template, deterministic gated reward, image-bearing offline-GRPO rows, two
finite optimizer steps (6.4 s/step, peak 58.4 GiB), adapter save/reload, 8-row eval — but the
image offline-GRPO round **degraded** it. On a fixed 200-row clean validation slice (100 real +
100 rendered, greedy, seed 42):

| Slice | Base strict | Trained strict | Delta |
| --- | ---: | ---: | ---: |
| Overall | 0.440 | 0.255 | −0.185 |
| Real | 0.490 | 0.160 | −0.330 |
| Rendered | 0.390 | 0.350 | −0.040 |

Compliance fell 0.935 → 0.890 and completions lengthened (mean 180 → 260 chars, max 573 →
1,926). 44 base-only correct answers against 7 trained-only (McNemar χ² 25.4). The adapter is
preserved but not published. This is an optimization/recipe failure, not a broken reward or
image path: gradients were finite on all 304 steps and 168 of 320 groups carried variance.

The model-specific constraints worth reusing: Pixtral refuses `min_pixels`/`max_pixels`, and
its block attention mask is quadratic in a batch's concatenated patch grid, so rollouts must
clamp image edges (≤1280 px) and budget patches per forward — an unclamped 64-image batch
attempted a 131 GiB allocation and OOM'd.

### ft-gemma: a strong base with almost no trainable groups

Gemma 4 E4B is the supported dense member of the `gemma4` class, public (not gated), and it
passed a real Halo offline-GRPO trainer gate on one H200: 3 optimizer steps, loss 0.0056,
adapter reload byte-identical, 0.750 on 4 held-out rows. Two bounded rounds then failed to beat
its own base on 200 clean-validation rows:

| Round | Prompts / completions | Variance groups | Steps | Base strict | Trained strict | Delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 600 / 4,800 | 154 | 146 | 0.670 | 0.650 | −0.020 |
| retry | 800 / 6,400 | 215 | 204 | 0.670 | 0.660 | −0.010 |

The decisive measurement is reward sparsity: **446/600 and then 585/800 groups were
saturated** at 8 samples, so only ~26 % of prompts carried a correctness gradient. Reaching
400–600 variance groups would need ~1,500–2,300 prompts (63+ min of rollout and 40 min of
training), beyond the remaining GPU-hour. Adding steps did not add signal.

Honest caveat: the retry job unpacked the code bundle from `HEAD` before the retry-runner
commit landed, so it exercised the LR 1e-6 / final-checkpoint contract, not the authorized
LR 5e-7 / checkpoint-selection contract. The latter is committed but was not run.

## 8. Results ledger

### Selected checkpoint (fallback, published and verified)

`SmartWhatt/thai-spatial-4b-rl-combined` @ `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511`.
Clean validation, 800 rows (400 real + 400 rendered), greedy, seed 0, prompt
`combined_system_th/2`, 1,024 max tokens:

| Slice | Rows | Strict | Lenient |
| --- | ---: | ---: | ---: |
| Overall | 800 | **0.620** | 0.650 |
| Thai real | 385 | 0.719 | — |
| Rendered | 400 | 0.530 | — |
| General real | 15 | 0.467 | — |

By task: relative position 0.754 (568 rows), multi-hop 0.778 (54), ordering 0.144 (111),
logical composition 0.066 (61), comparison 1.000 (6).
By answer type: direction 0.756 (622), ordered 0.144 (111), label 0.235 (17), set 0.000
under the native generic extractor (44 rows; the rendered comparator scores the same rows
0.628 — an extractor limitation, not a spatial failure), boolean 1.000 (6).
By difficulty: easy 0.769 (264), medium 0.640 (447), hard 0.079 (89).

Sealed clean test, 800 rows, one-shot: **0.591 strict / 0.621 lenient**; Thai real 0.667,
rendered 0.525, general real 0.548. Compliance 0.9875, Thai consistency 1.000, zero
truncation. The paired harness (base vs trained, same 800 rows) reports 0.455 → 0.615 on
validation and 0.4225 → 0.5713 on test. The independent 40-row clean rerun from a clean export
scored 0.700 strict / 0.725 lenient, and a paired 100-row real-prefix check scored base 0.510
→ trained 0.680, with three deterministic passes showing zero spread.

### Track outcomes

| Track | Outcome | Trained | Base → trained (same contract) | Published |
| --- | --- | --- | --- | --- |
| ft-hf (continuation) | **selected step 537** | 537-step LoRA on 189 groups | 0.6025 → 0.6200 val (+0.0175, 29/15); test 0.5775 → 0.5925 (+0.0150) | **yes, private** |
| ft-gemma | negative (2 rounds) | 146 / 204 steps | 0.670 → 0.650 / 0.660 on 200 rows | no |
| ft-mistral | negative transfer | 304 steps | 0.440 → 0.255 on 200 rows | no |
| ft-meta | neutral | 296 steps | 0.330 → 0.325 on 200 rows | no |
| ft-nemotron | infeasible | — | no image-GRPO path within H200 compute | no |
| ft-inkling | infeasible | — | no image path; Blackwell-only expert-LoRA serving | no |

### Compute

| Track | Jobs | GPU-seconds | Recorded spend |
| --- | ---: | ---: | ---: |
| ft-hf (Qwen) | 6 | 12,341 | $17.15 |
| ft-gemma | 6 | 8,394 | $11.66 |
| ft-mistral | 11 | 5,184 | $7.20 |
| ft-meta | 6 | 7,230 | $10.05 |
| ft-nemotron | 0 | 0 | $0.00 |
| repro | 7 | 2,383 | $3.31 |
| **Total, phase 1** | **36** | **35,532** | **$49.37** |

All jobs ran on HF Jobs `h200` at $5.00/GPU-hour. No Modal or Brev compute was used because
neither account was reachable from this host. Recorded spend is job-runtime arithmetic, not a
billing statement; the HF credit balance has no queryable API, so $150 remains
participant-confirmed. Phase 2 added $34.58 (Mistral $3.69, mandatory repeats $7.27,
Muse $9.04, Gemma $14.58; the three audits cost $0.00), so the combined total is
**$83.94** and about **$66** remains.

### Qwen continuation: a small, paired gain

The round continued the selected combined checkpoint with fresh rollouts from that policy:
500 prompts (375 rendered / 125 real) × 8 samples at 2,547 padded tok/s, 189 correctness-variance
groups after 311 saturated, 537 LoRA r32/α64 steps at LR 1e-6. Two candidates were evaluated
on all 800 clean-validation rows against base predictions from the same job:

| Candidate | Val strict | Paired delta | Discordant (cand/base) |
| --- | ---: | ---: | ---: |
| step 200 | 0.6075 | +0.0050 | 17 / 13 |
| **step 537 (selected)** | **0.6200** | **+0.0175** | **29 / 15** |

The selected checkpoint was then scored once on the sealed clean test: **0.5925 against the
base's 0.5775, paired +0.0150** (25 candidate-only / 13 base-only). McNemar with continuity
correction is χ² 3.84 (p ≈ 0.05 boundary) on validation and χ² 3.18 (p ≈ 0.07) on the sealed
test, so **the gain is direction-consistent but not statistically proven**. It is an incremental
gain over an already-RL'd checkpoint, not a base-model gain. The existing combined checkpoint
therefore remains the recommended submission artifact; this round is reported as a measured
continuation experiment.

Published privately as `SmartWhatt/thai-spatial-qwen-hero` @
`234ea21849c925dff300c0df0d8506a8734187a6` (25 files: adapter, ancestry, native processor,
tokenizer and chat template, both candidate metric sets, sealed-test metrics, training manifest).
The upload was verified by reloading the Hub adapter (weights identical) and generating one
image-conditioned Thai answer from the uploaded files (`greedy_equal=True`).

## 9. Deliverables, reproduction and access

### Git (private `smartwhatt/halo-private`)

- Integration branch: `hero/final-20261213` at `f0ece2e7`, branched from the validated
  `feat/thai-spatial-unified-rl-v2` head `60861921`.
- Per-track branches: `hero/qwen` `aa39d913`, `hero/gemma` `6e83d894`, `hero/ministral`
  `64cc80a8`, `hero/muse` `ff64bdeb`, `hero/nemotron` `a500141b`, `hero/submission`
  `a67c54d1`, `hero/repro` `bb3776c7`.
- Official base: `f46dfdbb0bd1217101ed308fd449485d0602d01e` on `halo/competition` (Halo 1.3.1).

### Hugging Face artifacts

| Artifact | Repository | Revision | Visibility |
| --- | --- | --- | --- |
| Unified dataset v1.1.0 | `SmartWhatt/thai-spatial-unified` | `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (tag `v1.1.0`) | private |
| Selected Qwen checkpoint | `SmartWhatt/thai-spatial-4b-rl-combined` | `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511` | private |
| Code bundles, logs, evidence | `SmartWhatt/thai-spatial-hfjobs` | branch `main` | private |
| Qwen hero continuation | `SmartWhatt/thai-spatial-qwen-hero` | `234ea21849c925dff300c0df0d8506a8734187a6` | private |

Muse's trained adapter (not published as a model) is preserved at
`thai-spatial-hfjobs@hero/muse-20261213T071759Z/checkpoint/`, with its full base/trained
evidence. Ministral's gate evidence and hero run are preserved under `evidence/` and
`artifacts/`, not published as a model.

### Reproduction commands

```bash
# Upload a track's worktree as its code bundle, then run one H200 job that unpacks it.
bash projects/thai_spatial/hfjobs/pack_code.sh <track>
bash projects/thai_spatial/hfjobs/submit_job.sh <track> <timeout> "<command>"

# Qwen smoke / round / select inside the job.
python projects/thai_spatial/hfjobs/hero_runner.py round --work-dir /workspace/work \
  --run-id <id> --rollout-prompts 500
python projects/thai_spatial/hfjobs/hero_runner.py select --work-dir /workspace/work \
  --run-id <id> --source-run <round-id> --candidates 2

# Score the published checkpoint (in-image, transformers only).
bash competition/hero-20261213/submissions/ft-hf/reproduce.sh

# Validate a candidate manifest against the official template.
UV_CACHE_DIR=/tmp/uv-cache uv run --no-project --with pyyaml python \
  competition/hero-20261213/repro/validate_manifest.py --git-repo . \
  --template-ref halo/competition --ancestor-ref hero/final-20261213 \
  --expected-release 1.3.1 --official-base f46dfdbb0bd1217101ed308fd449485d0602d01e \
  --candidate "ft-hf::file::competition/hero-20261213/submissions/ft-hf/submission.yaml" \
  --output /tmp/ft-hf-validation.json
```

### Submission drafts

- `competition/hero-20261213/submissions/ft-hf/` — complete package: manifest (0 errors, 1
  repeat warning), one-page description, model card, dataset card, reconstructed training
  config, reproduce script, validation and open questions.
- `competition/hero-20261213/submissions/ft-mistral/` and `ft-meta/` — skeletons with the
  template key set and pending results; the hero runs for both were negative/neutral, so
  neither is submission-ready.
- The official `competition/submission.yaml` and `competition/SUBMISSION.md` are untouched.
  Promoting the ft-hf package into them is a participant decision.

### Access and cleanup before any public fork

- The model and dataset are private; the ft-* rules judge private artifacts as missing. The
  participant must either publish the checkpoint and a licensed dataset release (option a:
  all 65,843 images with per-row terms and CC BY-SA share-alike) or a non-SA public core of
  61,208 images plus an organizer-access arrangement for the 4,635 SA rows (option b).
- The private tree carries 565 `${HALO_DATA_ROOT}/...` references and 2 `${HOME}` docstrings in
  handoff files. A public fork must use a scrubbed export of `projects/thai_spatial/` and
  `competition/hero-20261213/`, not the private history as-is.
- No secret was found: the only PEM-shaped hit is a deliberately fake TLS key in a test.
