# Ministral 3 8B Thai spatial — ft-mistral findings (2026-12-13)

**Status: negative result; the ten-check gate passed and the hero round ran, but the trained policy
did not beat its base, so no model was published.** Total spend $7.20 of the $35 track cap over
eleven HF Jobs runs (5,184 GPU-seconds on one H200).

## What was proven

| Stage | Evidence |
| --- | --- |
| Model loads whole (dense Mistral3 VLM: Pixtral tower + projector + Ministral3 text tower) | gate check 1, job `6b1e38b783f78225c4a22fa9`, 8.92B parameters |
| Genuine image-conditioned inference on Thai spatial prompts | 676-token prompt, `pixel_values` `[1,3,532,532]`, image answer differed from the text-only answer |
| Native Mistral template and the project's answer contract agree | rendered prompt carries `[SYSTEM_PROMPT]…[/SYSTEM_PROMPT][INST][IMG]…[/INST]`; strict extraction of the gold answer is compliant |
| Correctness-gated reward is deterministic | correct completion totals 1.0 (all four components 1.0), a wrong completion totals exactly 0.0 |
| Image-bearing Halo offline-GRPO rows are accepted | 320 groups × 8 completions built and trained; the trainer maps and collates them |
| Halo owns every training step | `scripts/training/grpo/offline.py`, LoRA r32/α64, LR 1e-6, 304 optimizer steps, all 304 logged grad norms finite |
| Rollouts are in-process transformers samples from the untouched base | 320 prompts × 8, T=1.0, top-p 1.0, max 768, seed 42; 20.2 min, 33.4% correct, 84.7% compliant, 168/320 groups mixed |

Gate evidence: `hf://datasets/SmartWhatt/thai-spatial-hfjobs/evidence/ministral_gate.json`.
No SFT, no second container, no endpoint: everything ran in one H200 container per job.

## The negative result

Fixed contract: clean combined validation, 200 rows (100 real + 100 rendered val split), fixed
manifest seed 42, greedy decoding, the project's combined evaluator (strict symbolic, lenient,
compliance). Trained = base + the final LoRA adapter at step 304.

| Slice | Base strict | Trained strict | Δ strict | Base lenient | Trained lenient | Base compliance | Trained compliance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| overall (200) | 0.440 | 0.255 | −0.185 | 0.485 | 0.425 | 0.935 | 0.890 |
| real (100) | 0.490 | 0.160 | −0.330 | 0.580 | 0.480 | 0.990 | 0.960 |
| rendered (100) | 0.390 | 0.350 | −0.040 | 0.390 | 0.370 | 0.880 | 0.820 |

Paired: 44 rows where only the base is right, 7 where only the trained policy is right, 44 both,
105 neither (McNemar χ² 25.4). Trained answers lengthened from 180 to 260 mean characters (max
573 → 1,926) while format compliance fell 0.935 → 0.89 and Thai reasoning-language rate rose to 1.0.

A first evaluation pass over a real-only manifest (100 rows) showed the same direction (0.52 → 0.19).
The mixed re-evaluation confirms it was not a manifest artefact. Metrics:
`hf://datasets/SmartWhatt/thai-spatial-hfjobs/evidence/ministral_eval_publish.json`.

## Diagnosis

The reward signal was alive: a third of the sampled completions were correct, 168 of 320 groups had
both outcomes, and every gradient step logged a finite norm (0.2–1.8). The failure is therefore an
optimization/recipe failure, not a dead reward or a broken image path. The policy drifted toward
longer free-form Thai reasoning with the final-answer block degrading, and the accuracy loss landed
almost entirely on real-image direction questions (−0.33) while rendered barely moved (−0.04).

Candidate contributors, not isolated at this budget: LR 1e-6 on an 89.1M-parameter adapter (the
Qwen-tuned recipe is tuned for a smaller model and a larger pool), no KL anchor, no early stopping on
clean validation, 15% of rollout completions non-compliant, and one pass over only 320 groups.

## Prepared, not run

A bounded retry (LR 2e-7, at most 100 steps, earliest checkpoint not below base on a 100-row clean
validation check) is implemented in `projects/thai_spatial/hfjobs/ministral_retrain.py` and was
stopped by the lead before submission to conserve budget. The first round's adapter and rows are
preserved under `hf://datasets/SmartWhatt/thai-spatial-hfjobs/artifacts/ministral-hero-87ac465b/`.
No checkpoint was published; `SmartWhatt/thai-spatial-ministral-hero` was never created.

## Code

Branch `hero/ministral` (worktree `.worktrees/ministral`):
`projects/thai_spatial/hfjobs/ministral_common.py` (data subset, recovery, native-template rendering,
image clamping, patch-budgeted rollout batching, gated reward, row export, trainer subprocess),
`ministral_gate.py` (the ten checks), `ministral_hero.py` (rollout → Halo offline GRPO → eval →
publication), `ministral_eval_publish.py` (fair mixed-manifest re-evaluation), `ministral_retrain.py`
(prepared retry), `run_*.sh`, and `pack_code.sh`/`submit_job.sh` from the shared transport.
Model-specific fixes found here and not in Halo: Ministral 3's Pixtral image processor refuses
`min_pixels`/`max_pixels`; its block attention mask is quadratic in a batch's concatenated patch grid,
so rollouts must clamp image edges and budget patches per forward.
