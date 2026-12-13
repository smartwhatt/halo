# Diagnosis and recovery report

Status 2026-12-13 17:45 ICT. This phase keeps every earlier checkpoint, adapter, log and
draft. The combined Qwen checkpoint remains the submission fallback. The full audits are
`diagnosis/grpo/GRPO_EXPOSURE_AUDIT.md`, `diagnosis/parity/PROMPT_PARITY_AUDIT.md` and
`diagnosis/license/LICENSE_AND_RELEASE_AUDIT.md`.

## 1. Effective training exposure

Halo expands one group row into one row per completion and batches completion rows, not
groups. The sampler flattens rows group-by-group and shuffles the flat list, so 8
consecutive rows come from ~7.85–7.97 distinct prompts. Each prompt contributes 1 of its
8 completions per step; its total weight 1.0 accrues over 8 steps. The user's "≈8 groups"
is approximately right at prompt level, but the step holds 8 completion rows (about 1/8 of
each prompt), not 64 rows from 8 whole groups.

| Run | Groups | Rows/step | Steps | Carve | Passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen combined (published) | 1,228 | 8 | 1,166 | 62 groups | 1.00 |
| Qwen real-only | 500 | 8 | 475 | 25 | 1.00 |
| Qwen hero continuation | 189 | 8 | 537 | 10 | 2.83 |
| Gemma round 1 | 154 | 8 | 146 | 8 | 1.00 |
| Gemma retry | 215 | 8 | 204 | 11 | 1.00 |
| Ministral 3 | 320 | 8 | 304 | 16 | 1.00 |
| Muse Glimmer | 150 | 4 | 296 | 2 | 1.00 |

The 5 % `test_size` splits **groups** before tokenization, so no group straddles
train/test. With `eval_strategy: no` the carve is dead weight, a 5 % exposure tax.

### Zero-advantage dilution (actionable defect)

`drop_degenerate_groups` defaults off and no hero config set it. Mistral exported 136
all-equal groups of 320: **1,088/2,560 rows (42.5 %) carry exactly zero advantage**, yet
the `1/group_size` denominator still counts them, so live rows scale to ~57.5 % of the
filtered gradient. Muse: 656/1,200 zero rows (54.7 %) and 26/296 steps with
`grad_norm == 0`. Gemma: 446/600 and 585/800 saturated. Every recovery run sets
`drop_degenerate_groups: true`.

### Objective

No old-policy logprobs and no importance ratio: the loss is `−π_θ·A` with
`quantile_norm` advantages computed once at tokenization. `kl_beta` is 0 in every run, so
nothing anchors the policy to the base. The loss is completion-only and masked, image
tokens sit in the prompt and are never supervised, the correctness-gated reward is
applied once, and behavior-policy identity holds only at round start.

## 2. Prompt and token parity

| Track | Verbatim re-render | Cross-stage break | Verdict |
| --- | ---: | --- | --- |
| Qwen | 1,460/1,512 | 33 completions get a fabricated `</think>`; 19 whitespace-normalized | parity clean; 2.2 % target residue |
| Gemma | 16/16 sample | none | parity clean |
| Ministral | 2,560/2,560 | none (runner forces `add_special_tokens=False`) | parity clean |
| Muse | 550 answered verbatim + 203 whitespace | **double BOS** on every served prompt; 405 fabricated `to=user` answers for truncated turns | **two P0 defects** |

Cross-cutting F4: `max_completion_length=768` equals the sampling cap, but the rendered
completion carries the template prefix and terminator, so cap-hit completions lose tail
tokens (Qwen 39, Muse 447, Ministral 7). Give the margin in future rounds.

## 3. Root cause per model

- **Qwen.** The combined fallback is sound: +0.1488 on the sealed test (146/27
  discordant, p≈6e-21). The continuation is direction-consistent but thin: +0.0175 val
  (p=0.049) and +0.0150 sealed test (p=0.073), one 3-pass run over 179 groups. Not
  over-optimization; the 33 corrupted targets did not prevent the gain.
- **Gemma.** The powered, correctly-configured run is a **clean null**. 1,800 fresh
  prompts produced 14,400 completions and 515 variance groups (514 mixed); one pass of
  514 steps at LR 3e-7, `drop_degenerate` on, `test_size` unset, completion cap 774. The
  earlier −0.020 and −0.010 deltas did not reproduce (they were null, not damage). On the
  800-row confirm, step 200 scores 0.53625 against base 0.5350: +0.00125, 5 candidate-only
  vs 4 base-only, McNemar p=1.0. The binding constraint is saturation: 30.3 % all-correct
  and 41.1 % all-wrong groups carry no gradient.
- **Ministral.** The collapse is an **answer-format regression, not lost spatial
  ability**. On the fixed 200-row manifest, strict falls 0.445 → 0.265 (real 0.50 →
  0.16), but the project's semantic contract falls only 0.460 → 0.435 (real 0.53 →
  0.50). The adapter replaces bare direction blocks (`<answer>ด้านบน</answer>`) with
  relation phrases (`<answer>เกาะอยู่ด้านบนของหาดทราย</answer>`): real blocks go from
  69 bare / 17 relation to 26 bare / 60 relation, and 32 of the 37 base-only strict rows
  carry that phrase, 18 of them semantically identical to base. The trigger is the
  recipe, not a bug: one pass over 304 updates at LR 1e-6, 42.5 % zero-advantage rows,
  only 80 real groups, no KL, and the asymmetric rank advantage (+1.534 / −0.157).
  Parity is clean (2,560/2,560 verbatim), reward replay is exact, and the PEFT image
  probe passes, so this is instruction drift, not a broken stack.
- **Muse.** The original neutral result (0.330 → 0.325, 11/10, p=1.0) was measured on a
  malformed path: the adapter trained on a single-BOS prompt while rollouts and both
  evaluations used a double-BOS prompt, and 405/1,200 turn completions were fabricated.
  After the F1/F2/F4 fixes, the base itself rises 0.330 → 0.355 and the trained
  checkpoint-134 reaches 0.375 (+0.020, 9 vs 5, exact McNemar p=0.42 — not significant).
  The fixes are real and measured gone (one BOS both sides, 0 fabricated segments, 0 cap
  violations), but the track stays weak: Thai reasoning consistency 0.06–0.08 and an
  absolute strict score far below Qwen and Gemma.

## 4. Recovery experiments

| Track | Change | Budget | State |
| --- | --- | ---: | --- |
| Gemma | `drop_degenerate` on, 1,800 prompts for 514 mixed groups, LR 3e-7, 1 pass, 800-row decision | $14.58 | **complete, null** |
| Ministral | `drop_degenerate` on, quality-filtered groups, real-heavy mix, LR 2e-7, ≤120 steps, `kl_beta` 0.02 | $3.69 | **complete, dropped** |
| Muse | F1 single-BOS fix, F2 no fabricated answers, F4 cap margin, `drop_degenerate` on, LR 3e-7 | $9.04 | **complete, non-significant** |

None publishes without beating its own base on the same 800/200-row contract. A flat or
negative result is reported as such.

### Mistral recovery result

The recovery fixes the drift: every checkpoint restores the base answer-style
distribution, so semantic equals strict again. But no checkpoint beats base on the
60-row selection: base 0.5167, ckpt-30 0.5000, ckpt-60/90/120 0.4833–0.5000, and the
base-vs-ckpt-120 pair is 30 both / 1 base-only / **0 trained-only**. **ft-mistral is
dropped**; the round-1 adapter stays private for inspection. The round also fixed a
real project defect: `unified_recovery._qa_record` dropped `answer_entities_json`,
leaving `required_objects=[]`, so rendered multi-hop answers were unscoreable and entity
role checks were off. The fix has a regression test.

### Muse recovery result

The fixes changed the result and the measurement. The old comparison was invalid (double
BOS on the served prompt, fabricated no-answer turns); the fixed path gives base 0.355 and
checkpoint-134 0.375 strict, with rendered 0.39 → 0.42 and real 0.32 → 0.33. The +0.020 is
9 trained-only vs 5 base-only and **not significant at 200 rows** (p=0.42), and the
checkpoint was selected as best-of-two on the same rows it reports. It is published
privately at `SmartWhatt/thai-spatial-muse-hero@7ba08ef1`, but it is not a competitive
submission: the absolute score is low and Thai reasoning consistency is 0.06.

### Gemma recovery result

The base scores 0.670 on the 200-row selection and no checkpoint beats it: step 200 ties
at 0.670 (2/2); the other nine checkpoints sit between −0.010 and −0.035. On the full 800
rows, step 200 is +0.00125 (5 vs 4, p=1.0), with real 0.6500 → 0.6525 and rendered
0.4200 → 0.4200. One question of 800 is not a gain. The run is a valid, powered null:
514 groups, one pass, LR 3e-7, `drop_degenerate` on, exact token parity. Do not scale.

## 5. Mandatory evaluation repeats

The official rule requires at least three measurements per side. A full 800-row,
3-seed (0,1,2) run is in progress for the base and the combined checkpoint, separate
from the sealed test. First measured pass: trained seed 0 strict 0.615, lenient 0.64375,
compliance 0.99 on 800 rows, matching the paired harness. Remaining passes pending.

Completed. The rule is 3 passes per side on the same data plus the 3 eval seeds;
`relaxed_repeats.py` does not apply to an ft-* track. One H200 job measured both sides
on the 800-row clean validation set, greedy, prompt `combined_system_th/2`, seeds 0/1/2.
The three passes per side produced byte-identical completions, so every spread is 0.0.

| Side | Combined strict / lenient | Native strict / lenient | Compliance | Thai |
| --- | --- | --- | ---: | ---: |
| Base | 0.44875 / 0.5775 | 0.4675 / 0.63375 | 0.725 | 0.775 |
| Checkpoint | 0.59625 / 0.6175 | 0.615 / 0.64375 | 0.990 | 1.000 |

Paired +0.1475 (142 checkpoint-only / 24 base-only; McNemar χ² 82.46, p≈1.1e-19). The
manifest now reports the repeated combined-protocol pair, `repeats: 3`, `run.minutes: 88`,
and the exact 3-seed command. The canonical Modal run (0.455 → 0.615, +0.160) stays in
`notes` as a different generation stack. Validator: **0 errors, 0 warnings**. Cost $7.27.
The sealed test was not touched.

## 6. Licence and release

The real images are platform-scaled **renditions**, not originals. CC BY-SA attaches to
the 4,635 SA images and the renditions distributed, not to the whole package, so a full
public release is lawful with attribution, version-specific SA notices, a rendition
notice, no additional restrictions and a separate collection licence. The non-SA core
(61,208 images) is lawful but **cannot reproduce the reported numbers**: it changes
127/400 validation real rows, 123/400 test real rows and 177/500 pool prompts. The
recommendation is option A (full licensed release) with fixes D1–D3. Nothing is published.

The portable public export is built and verified: `public_export_scrub.py --mode export`
produced 3,936 files / 68 MB, and `--mode verify` returned PASS (no residual private path,
credential, oversized file or private image). The manifest is stored beside the audit; the
export stays outside the private history and is rebuilt from HEAD with the same command.

## 7. Recommendation

**Submit ft-hf only.** The combined checkpoint is the only model with a proven,
judge-reproducible gain: 0.44875 → 0.59625 on the combined clean-validation protocol,
+0.1475, 142 checkpoint-only vs 24 base-only (McNemar p≈1.1e-19), three byte-identical
passes per side, and a manifest that validates with 0 errors and 0 warnings.

Do not submit the other tracks:

- **ft-gemma**: null. Best checkpoint ties base on 200 rows and moves one question of 800
  (p=1.0). The recipe is sound and the run powered; the base is saturated.
- **ft-mistral**: dropped. The adapter drifts the answer format (strict real 0.50 → 0.16,
  semantic 0.53 → 0.50); the KL-anchored recovery prevents the drift but no checkpoint
  beats base.
- **ft-meta**: not competitive. The parity fixes are real, but the gain is +0.020 at
  p=0.42 and Thai reasoning consistency is 0.06.
- **ft-nemotron, ft-inkling**: infeasible on the available H200 compute.

The remaining upside is optional and not justified at this budget: a KL-anchored Gemma
round or a targeted Qwen weak-skill stage (ordering 0.188, label 0.097) would need new
rollouts and a full paired confirm. The submission decision does not depend on them.

### Spend

Phase 1 spent $49.36. This phase added $3.69 (Mistral), $7.27 (mandatory repeats), $9.04
(Muse), $14.58 (Gemma) and $0.00 (three audits): **$83.94 total** of the ~$150
participant-confirmed HF credits, leaving about **$66**. No personal spend; Modal and Brev
remained unreachable.
