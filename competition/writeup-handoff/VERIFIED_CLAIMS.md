# Verified claims

Every row names the contract and n it belongs to, the stored evidence, and what may not be
concluded from it. "Class" is one of: strong, preliminary, negative, hypothesis,
do-not-claim. Machine-readable records: `results.json` (id in the Evidence column).
Evaluators differ; contracts are never merged. Percent vs percentage point: a change from
0.44875 to 0.59625 is +14.75 percentage points (0.1475 in fraction), not "14.75 %".

## Claims that are supported

| Claim | Measured support | Evaluation contract and n | Evidence file / immutable artifact | Caveat | Class |
| --- | --- | --- | --- | --- | --- |
| Qwen3.5-4B + combined LoRA checkpoint beats its base on the official repeated evaluation | Strict 0.44875 → 0.59625, lenient 0.5775 → 0.6175, compliance 0.725 → 0.99, Thai 0.775 → 1.0; 142 trained-only vs 24 base-only, McNemar χ² 82.46, p ≈ 1.1e-19 | clean_combined_val, combined evaluator, n=800 (400 real + 400 rendered), 3 passes/side seeds 0/1/2, one H200 job | `hf_official_repeat_combined`; `competition/hero-20261213/diagnosis/eval/repeat_eval.json`; job 6b1e701c83f78225c4a2675d | Three greedy passes are byte-identical: the 3-repeat rule is satisfied and the spread is 0, but this is determinism, not three independent noise draws | strong |
| The same gain appears under the native evaluator | 0.4675 → 0.615 strict, same 142/24 discordance | clean_combined_val, native evaluator, n=800, same job/completions | `hf_official_repeat_native`; `repeat_eval.json` | Only the absolute level moves (15 questions score differently between extractors) | strong |
| The checkpoint generalises to a sealed test set it never saw during selection | 0.59125 strict / 0.62125 lenient / 0.9875 compliance / 1.0 Thai, 95 % CI 0.5575–0.62375; real 0.667, rendered 0.525 | sealed clean_combined_test, native evaluator, n=800, one shot | `hf_frozen_native_test`; `competition/handoff/combined-corrected/clean_test_metrics.json` | Single-model value: the canonical file ships no base counterpart, so this is not a paired delta | strong |
| Accuracy is image-conditioned, not answer prior | 0.0 strict / 0.319 lenient without images vs 0.620 / 0.650 with images | clean_combined_val, native evaluator, n=800 | `hf_image_free_control`; `clean_val_metrics.json` | Lenient 0.319 is a format prior, not spatial accuracy | strong |
| The corrected question contract materially raises what the base model can score | Untouched base: 0.465 strict on clean validation vs 0.321 on legacy; real slice 0.571 vs 0.288 | clean_combined_val and legacy combined_val, both n=800, native evaluator | `COMBINED_UNIFIED_EXPERIMENTS.md` §4c and §4b; `qwen_canonical_legacy_test` | Clean rows exclude repaired questions by construction; the two contracts stay separate | strong |
| The dataset release has 130,338 QA rows and 17,239 repaired rows | Re-counted from the shipped parquet: 130,338 rows; split 114,927/7,772/7,639; 17,239 rows with a non-empty correction method (16,737 direction, 481 label, 21 ordered); 113,099 unchanged; 36 quarantined; 65,843 images (15,843 real + 50,000 rendered) | pinned release `SmartWhatt/thai-spatial-unified@6c696f3c`, tag v1.1.0 | `dataset_contract`; `metadata/manifest.json`, `metadata/stats.json`, `metadata/licenses.json`, re-count of `qa/*.parquet` | The real answers are automated verifier accepts, not human labels; `metadata/publication.json` is stale v1.0.0 and must not be cited | strong |
| The correctness gate changes optimization behaviour in the expected direction | `r2-r1b-correctness-sys` (correctness-only reward) strict 0.740 / compliance 0.86 / Thai 0.102 vs `r2-r2-gated-aux-sys` (correctness-gated auxiliary) 0.788 / 0.92 / 0.469 — same init sft-c-mixed step 490, same LR 1e-6, same system turn, 475 steps each; gated arm test 0.812 | real-image val500/test500, eval_system_th/1, n=500 per side, one run per arm | `r2_reward_shape_ablation`; `competition/handoff/r2-reward-shape-ablation.json` | Real-image contract, not the combined clean contract; single run per arm; correctness-only arm has no test number | preliminary |
| The checkpoint's Thai language behaviour is fixed | Thai reasoning consistency 0.775 (base) → 1.000 (checkpoint); compliance 0.725 → 0.99 | clean_combined_val, n=800, same job | `hf_official_repeat_combined` | Single-model values; Thai rate is a script-share rule, not human fluency judgement | strong |
| The Qwen continuation is direction-consistent but small | Val 0.6025 → 0.6200 (+1.75 pp, 29/15, p ≈ 0.049); sealed test 0.5775 → 0.5925 (+1.5 pp, 25/13, p ≈ 0.073) | clean_combined_val and sealed test, n=800, one pass per side | `qwen_hero_cont`; `competition/hero-20261213/qwen/paired_summary.json` | Incremental gain over an already-RL'd checkpoint; not significant on the sealed test; not the submission | preliminary |
| Weak slices remain after training | Direction 0.756 (622 rows), ordered 0.144 (111), label 0.235 (17), set 0.0 native (44), hard 0.079 (89) | clean_combined_val, native evaluator, n=800 | `hf_frozen_native_val`; `clean_val_metrics.json` | The set 0.0 is a native-extractor limitation (rendered comparator 0.628), not proof of spatial failure | strong |
| Mistral round 1 degraded strict accuracy | 0.440 → 0.255 overall (−18.5 pp); real 0.490 → 0.160; rendered 0.390 → 0.350; 44 base-only vs 7 trained-only; answers lengthened 180 → 260 mean chars | fixed 200-row mixed legacy contract (100 real + 100 rendered), greedy seed 42 | `mistral_original`; `FINDINGS-ministral.md`; `FINDINGS-mistral-recovery.md` | The first evaluation pass used a real-only manifest; the mixed re-evaluation is the recorded number | negative |
| Most of Mistral's strict real-photo collapse is answer-format drift, not lost spatial ability | Strict 0.445 → 0.265 overall / real 0.500 → 0.160; semantic 0.460 → 0.435 overall / real 0.530 → 0.500; real answer blocks 69 bare / 17 relation → 26 bare / 60 relation; 32 of 37 real base-only strict rows carry a relation phrase and 18 are semantically identical | same 200 rows, strict and semantic policies, stored completions | `mistral_diagnostic`; `FINDINGS-mistral-recovery.md` | Semantic policy is the project's own answer normalizer, not a human judgement; rendered slice is flat, which is consistent with the comparator explanation | strong (for the measured gap) |
| A conservative KL-anchored Mistral recovery prevents the drift but does not gain | Base 0.5167, ckpt-30 0.5000, ckpt-120 0.5000 on 60 rows; ckpt-120 paired 30 both / 1 base-only / 0 trained-only | 60-row clean selection (30 real + 30 rendered), strict | `mistral_recovery`; recovery job 6b1e776983f78225c4a270cf | 60 rows is small; a larger update was not tested | negative |
| Gemma-4-E4B is a powered null at this budget | 200-row selection: 0.6700 vs 0.6700 (2/2 discordant); 800-row: 0.5350 → 0.53625 (+0.00125, 5/4, p = 1.0); every other checkpoint at or below base | clean_combined_val, 200-row selection and 800-row confirmation, one H200 pass | `gemma_recovery`; `RECOVERY_GEMMA.md` | The selection is the first 200 rows of the same 800, so the confirm is mildly biased toward the candidate | negative |
| Gemma's binding constraint is rollout saturation | 1,800 prompts × 8 = 14,400 completions; all-wrong 740 (41.1 %), all-correct 546 (30.3 %), mixed 514 (28.6 %); zero-advantage groups also 446/600 and 585/800 in the two earlier rounds | same recovery rollout | `gemma_recovery`; figure (g); `RECOVERY_GEMMA.md` | Saturation is measured on the base policy at 8 samples, not an inherent model limit | strong (for this pool) |
| Muse's fixed-path result is a small non-significant gain | Base 0.355 → ckpt-134 0.375 (+2.0 pp, 9 trained-only vs 5 base-only, exact McNemar p = 0.42); real 0.320 → 0.330, rendered 0.390 → 0.420; Thai reasoning 0.08 → 0.06 | 200-row clean validation (100 real + 100 rendered), single-BOS fixed path | `muse_fixed`; `MUSE_RECOVERY.md` | Checkpoint selected as best of two on the same rows it reports; Thai consistency 0.06 makes the track non-competitive | preliminary |
| The combined SFT screens are negative evidence, not a starting point | 5e-5 run: clean strict 0.102, compliance 0.400, Thai 0.799; 1e-5 run: 0.046, 0.685, 0.015; base 0.465 / 0.734 / 0.776 | clean_combined_val, n=800, one pass per checkpoint | `qwen_sft_combined_5e5`, `qwen_sft_combined_1e5`; `COMBINED_UNIFIED_EXPERIMENTS.md` §4c | Narrative table only (no per-file metrics shipped); one pass, not repeated | negative |
| The 75/25 real+rendered mixture has no measured accuracy advantage over 100 % rendered prompts | Rendered-only control: clean val 0.630 strict vs combined arm's stored 0.620; legacy val 0.4375 vs 0.435; slice differences are a handful of questions on 400-row slices | clean_combined_val and legacy combined_val, n=800 each, native evaluator | `qwen_rendered_only_control`; `rendered_only_*_metrics.json` | Control and combined arms are separate runs; the report's narrative prints 0.630 for both, while the stored combined file says 0.620 — flagged, not resolved | negative |
| GRPO exposure accounting reconciles; zero-advantage rows diluted two runs | Mistral: 42.5 % of 2,560 rows zero-advantage, 136/320 all-equal groups, 168/320 correctness-variance; Muse: 54.7 % zero rows, 26/296 zero-gradient steps; Qwen combined: 772/2,000 saturated prompts, 1,166 trained groups | code audit + stored training JSONLs | `rollout_stats`; `GRPO_EXPOSURE_AUDIT.md` | No reported result changes from this audit except the caveats it lists (unused test carve, Muse accumulation 4 vs 8) | strong |
| Prompt/token parity is clean for Qwen, Gemma and Mistral; Muse had two P0 breaks | Qwen 1,460/1,512 completions re-render verbatim (33 fabricated `</think>`, 19 whitespace); Gemma 16/16; Mistral 2,560/2,560; Muse double BOS on every served prompt and 405/1,200 fabricated answer segments | CPU token-id reconstruction from pinned tokenizers/templates and stored artifacts; no GPU | `PROMPT_PARITY_AUDIT.md`; `competition/hero-20261213/diagnosis/parity/` | Gemma count is a 16-completion sample; Qwen's 33 corrupted targets are a known residue of the shipped recipe | strong |

## Base values are not interchangeable

Four different "base Qwen3.5-4B" numbers exist. Each belongs to a different evaluator or
generation stack; subtracting a trained value from the wrong one produces a wrong delta.

| Base value | Evaluator | Where it comes from | Correct trained counterpart |
| ---: | --- | --- | --- |
| 0.44875 | combined paired harness | official repeated in-image evaluation, `hf_official_repeat_combined` | 0.59625 (same record) |
| 0.4675 | native evaluator | same official repeated in-image job, `hf_official_repeat_native` | 0.615 (same record) |
| 0.465 | native evaluator | combined-arm selection table, `COMBINED_UNIFIED_EXPERIMENTS.md` §4c; one pass on the selection stack | 0.620 native frozen checkpoint value at most, and label it as a within-contract comparison; never 0.59625 |
| 0.455 | combined paired harness | canonical Modal single run, `hf_canonical_modal_paired`; different generation stack | 0.615 (same record, +0.160) |

The headline pair is 0.44875 → 0.59625. Do not report 0.465 → 0.59625 (+13.1 points) or
0.44875 → 0.62; both mix contracts.

## Claims that are not supported (do not claim)

| Claim | Why not | Evidence | Class |
| --- | --- | --- | --- |
| Any accuracy is human-verified, or the dataset has a measured annotation accuracy | Real labels are automated verifier accepts; rendered labels are exact scene geometry; no human annotation and no calibrated accuracy estimate exists | `dataset_contract`; dataset card quality-tags and silver-assessment sections | do-not-claim |
| The 75/25 real+rendered mixture is superior to rendered-only | The rendered-only control scores equal or higher on the stored metrics; the report itself states no measurable mixture benefit | `qwen_rendered_only_control`; `COMBINED_UNIFIED_EXPERIMENTS.md` §4c/§5 | do-not-claim |
| The method works universally across model families | Only Qwen beat its base; Gemma is a null, Mistral degraded, Muse is non-significant; the three negatives are different contracts | `gemma_recovery`, `mistral_diagnostic`, `muse_fixed`, `hf_official_repeat_combined` | do-not-claim |
| The Qwen hero continuation is a significant or submission-worthy gain | Val p ≈ 0.049 at the boundary, sealed test p ≈ 0.073; it continues an already-RL'd checkpoint; the combined checkpoint is the submission | `qwen_hero_cont`; `qwen/paired_summary.json` | do-not-claim |
| The Mistral regression has a proven causal mechanism | The format drift is measured, but the recipe explanation (rank-skewed advantage, rendered-heavy mix, no KL) is inferred from observed data shape, not an isolated ablation; no factor was varied alone | `mistral_diagnostic`; `GRPO_EXPOSURE_AUDIT.md` §6–7 | do-not-claim |
| "Mistral lost spatial reasoning" / lost visual grounding | The semantic answer policy moves only −2.5 pp overall and −3 pp on real photos; parity and image-path probes are clean; the strict collapse is mostly phrase-form rejection | `mistral_diagnostic`; `FINDINGS-mistral-recovery.md` | do-not-claim |
| The Mistral −0.020 / Gemma −0.020 / Gemma −0.010 rounds show the recipe damaged those models | Those deltas are inside the noise of a 200-row evaluation (p = 0.125 / 0.69) and were not reproduced; the powered Gemma rerun is a null | `gemma_round1`, `gemma_round2_retry`, `gemma_recovery` | do-not-claim |
| Muse's original 0.330 → 0.325 comparison shows a training effect | That comparison was measured on a double-BOS served prompt with fabricated answer segments; it is invalid, not a null | `muse_original`; `PROMPT_PARITY_AUDIT.md` F1/F2 | do-not-claim |
| The canonical Modal pair 0.455 → 0.615 (+0.160) is the repeat measurement | It is a different generation stack, one pass per side; the checkpoint reads 1.9 points higher there than in the in-image repeat. Use the repeat pair and keep this only as provenance | `hf_canonical_modal_paired`, `hf_official_repeat_combined` | do-not-claim |
| The selected checkpoint's clean-validation score is 0.630 | The stored canonical combined metrics file says 0.620; 0.630 appears in the narrative table and in the rendered-only control file. The model card cites 0.630/0.620/0.615 in different contexts and must be relabelled | `hf_frozen_native_val` vs `COMBINED_UNIFIED_EXPERIMENTS.md` §5 table vs `rendered_only_clean_val_metrics.json` | do-not-claim (use 0.620 with its contract) |
| The three seeds prove statistical robustness of the result | Greedy passes are byte-identical; the rule requires three passes and they were done, but the spread of 0.0 is determinism, not sampling variance | `hf_official_repeat_combined`; `REPEAT_EVAL.md` §3.2 | do-not-claim |
| The rendered-only control is worse than the mixed arm | It is equal or better on the stored metrics; no superiority claim either way beyond parity | `qwen_rendered_only_control` | do-not-claim |

## Numbers I could not verify or found inconsistent

1. Selected checkpoint's clean-validation strict: stored canonical file 0.620; narrative
   report and rendered-only comparison use 0.630; licence audit already flagged the
   0.630/0.620/0.615 spread. Use 0.620 with contract `C3_clean_val800_native_single`.
2. Qwen hero validation p: canonical record 0.049; exact two-sided McNemar on χ² 3.8409 is
   0.0500. Say "p ≈ 0.05"; do not print 0.049 and 0.05 as different measurements.
3. Qwen hero continuation "not significant" is defensible for the sealed test (p ≈ 0.073);
   validation is at the boundary, so call it direction-consistent, not significant.
4. Mistral original 0.440/0.485 → 0.255/0.425 (hero run) vs diagnostic 0.445/0.460 →
   0.265/0.435 (paired re-run). They are two runs on the same ids; do not average them or
   mix their numbers.
5. Mistral base revision: no run artifact pins the base commit; only the Hub model id. State
   that explicitly if the writeup lists revisions.
6. Rendered-only narrative table prints 0.630 for both arms, while the stored combined file
   says 0.620. The results file uses the stored files and flags the inconsistency.
7. Dataset `metadata/publication.json` inside the repo still describes v1.0.0 (130,340 QA,
   34 quarantined, revision 0631ad72). Cite `metadata/manifest.json` and tag v1.1.0.
8. The `PASS` claim for the portable public export is from the latest run recorded in
   `competition/hero-20261213/PUBLIC_CODE_PLAN.md` (3,953 files / 62.3 MB, PASS; the earlier
   licence-audit run was 3,936 files / 68 MB). The export does not make the artifacts public.

## Source hierarchy used here

1. `competition/hero-20261213/VERIFIED_RESULTS.json` @ `414726b6` (canonical 14 records).
2. Stored metric/evidence JSON under `competition/handoff/` and
   `competition/hero-20261213/diagnosis/` (each record's evidence path).
3. Narrative reports (`FINAL_HERO_REPORT.md`, `COMBINED_UNIFIED_EXPERIMENTS.md`,
   `REAL_IMAGE_POSTTRAIN_EXPERIMENTS.md`, the recovery memos) — used only where they match
   the stored files, and flagged where they do not.
4. The pinned dataset parquet and metadata readable at revision `6c696f3c` (counts re-run
   for this handoff; images themselves not redistributed here).
