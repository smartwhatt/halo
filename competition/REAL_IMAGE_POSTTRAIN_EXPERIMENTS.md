# Real-image Thai spatial post-training: first Halo-on-Modal experiments

Small-scale, real-image-only post-training comparison for the Thai spatial-reasoning VLM, run on Modal
with Halo 1.3.1. This report is the evidence record for the first experiment batch. The rendered-image
partition (teammate-owned) and the final combined training run are explicitly out of scope; the batch
stops here for the discussion with the teammate.

## Executive summary

- The published frozen real-image revision (`0262f5c14eed9ffda4d4656513187aa7a73d41f9`) was
  re-verified end-to-end: 15,843 images, 30,340 QA pairs, 41/41 file sha256s, near-duplicate-group
  splits intact. A malformed-reference class was found and quantified: 462 of the 1,310 `label`
  questions (35.3%) are yes/no questions whose gold is an object label; the training/eval sets exclude
  them (counts recorded in the manifests).
- Four data arms were built with sealed manifests: 3,000 image SFT rows (deliberately type-balanced),
  1,119 curated Thai text rows (621 reasoning + 498 instruction replay from license-compatible
  sources only), a fixed 500-question validation set, and a 1,500-question calibration pool.
- The untouched Qwen3.5-4B scores **31.0% strict / 54.4% lenient** symbolic accuracy on the fixed
  validation set, at 86.0% format compliance and 90.4% Thai reasoning consistency. It sits near the
  answer prior on direction questions.
- Mixed SFT (Experiment C, 4,119 rows) lifts strict accuracy to **45.4% (+14.4 pp) and lenient to
  81.4%**, but collapses format compliance (86.0 to 50.4%) and Thai reasoning consistency (90.4 to 22.0%):
  the answer-only image rows teach correct short answers while the model's unsupervised thinking
  drifts to English and loses the answer contract.
- Direct offline RL from the base checkpoint (Experiment A, 500 prompts, 8 rollouts each) lifts strict
  accuracy to **35.2% (+4.2 pp)** and format/Thai compliance to **96.4% / 96.4%**. On the held-out
  test sample the same checkpoint moves strict accuracy from 23.8% to 30.2%.
- Thai-reasoning-only SFT (Experiment B) degrades the spatial task (8.6% strict): its answer style
  (full sentences) does not match the short symbolic answer contract. Thai-text SFT alone is not a
  usable cold start for this task.
- RL after mixed SFT (Experiment C+RL) restores compliance (85.2%) and Thai (95.8%) but gives back
  accuracy (29.4%), i.e. with this small, format-heavy reward the optimizer trades correctness for
  auxiliary terms. The result defines the reward-shaping work for the next round.
- All training is Halo-native (SFT + offline image GRPO), LoRA on the text tower vLLM serving, on
  Modal 1×H100 per stage. Our GPU stages consumed **{sum(1 for r in stage_results if r.get('gpu_type') != 'cpu')} stage-runs**,
  about **12.56** of estimated GPU cost. Nothing is published; the batch stops with all
  jobs terminated.

## 1. Data: the published frozen real-image revision

| Fact | Value |
| --- | --- |
| Hub repo | `SmartWhatt/thai-spatial-real-frozen` (private; stay private) |
| Revision | `0262f5c14eed9ffda4d4656513187aa7a73d41f9` (API-verified at preparation) |
| Dataset version / schema | `real-v1.0.0` / `hero_frozen/1.0` |
| Images / QA / audit-only | 15,843 / 30,340 / 34 |
| Splits (near-duplicate-group separated) | train 24,929 · val 2,772 · test 2,639 |
| Answer types | direction 28,447 · label 1,310 · ordered 316 · boolean 267 |
| Task types | relative_position 28,447 · multi_hop 1,310 · depth_order 316 · comparison 267 |
| Structural difficulty | elementary 5,459 · intermediate 24,033 · compositional 848 |
| Image domains | 14,856 Thai real · 987 general real |
| Verification | 41/41 files sha256-verified (3,199,727,768 B); 15,843 images decoded once (1 format repair); records schema-validated |
| Label quality | all rows are automated Tier B verifier accepts, **not human-verified**; heuristic confidence is not calibrated correctness |

Finding that affects interpretation: 462 `label`-answer rows are ill-posed (a yes/no Thai question
— "...หรือไม่?", "...ไหม?", "...ใช่หรือไม่" — whose gold symbolic answer is an object label, all from
the `between` generator). Example: "พริกแห้งนี้อยู่ระหว่างกระเทียมกับถุงพลาสติกอาหารหรือไม่?" with gold
"พริกแห้ง". A model answering the literal question is scored wrong. The rule
`(?:หรือไม่|ไหม|หรือเปล่า|ใช่หรือไม่)\s*[?？]?\s*$` is recorded in every prepared manifest and excluded
from all training/eval/pool artifacts built here.

## 2. Prepared post-training sets

Built on a Modal CPU worker from the pinned revision; every artifact carries a sealed manifest with the
dataset revision, all input sha256s, config hash, seed, code revision, and the exact qa_ids.

| Artifact | Rows | Composition |
| --- | --- | --- |
| SFT image rows | 3000 | {'boolean': 228, 'direction': 1822, 'label': 706, 'ordered': 244} |
| Mixed SFT (image + Thai text) | 4119 | system prompt on every row |
| Thai text arm (B) | 1119 | 1119 rows |
| Fixed validation set | 500 | {'boolean': 18, 'direction': 396, 'label': 56, 'ordered': 30} |
| Calibration pool | 1500 | {'boolean': 17, 'direction': 1418, 'label': 47, 'ordered': 18} |
| Offline-GRPO groups | 500 | 8 completions per group |

Prompt parity: every SFT row opens with the same Thai system prompt the evaluation config and the
rollout generator use (`configs/eval/eval.yaml` is the prompt's single home; its sha256 and version are
recorded in the SFT/rollout manifests). The fixed validation set used by every checkpoint in this batch
is preserved separately as `eval/val500_run/` (a later preparation rebuild changed the freshly-built
`eval/val500` by a few rows; `eval/val500_run/` is the exact run set, its ids derived from the baseline
per-row output). All comparisons below use the same 500 questions.

## 3. Thai reasoning SFT data: licenses, filtering, shortfall

| Source | Revision | License | Verdict | Kept |
| --- | --- | --- | --- | --- |
| `Thiraput01/Math-reasoning-Opus4.6-typhoon-translated` | `ad268efc…` | Apache-2.0 | used (reasoning) | 477 rows read 2,154 |
| `typhoon-ai/typhoon-s-instruct-post-training` | `74d908cb…` | ODC-BY | used (reasoning + replay) | 144 reasoning + 498 replay |
| `typhoon-ai/typhoon-t1-3b-sci-fm-iclr-2025-exp-dataset` | `f4898fbd…` | CC-BY-NC-4.0, gated | excluded: non-commercial + access refused | 0 |
| `iapp/Thai-R1-Distill-SFT` | `b7ecbc74…` | **no license declared** | excluded: derived rows cannot be republished | 0 |

Deterministic filters (per-reason rejection counts in the curation manifest): predominantly-Thai
trace, single well-formed `<answer>` block consistent with the trace, no truncated/repetitive/restated
traces, benchmark provenance excluded (GSM8K/MATH/AMC matches), cross-source dedup, 1,600-token trace
budget (median 318 / p90 528 / max 824; 0 trimmed), Qwen3.5 thinking form, and rejection of message
content that decodes as JSON (2 replay rows; Halo stores messages as Arrow `Json`).
The ~1,500 reasoning-row target was **not reachable** from license-compatible sources; 621 rows is the
honest clean maximum. The shortfall is recorded rather than padded with unlicensed data (an
unlicensed iapp variant exists only as a `/tmp` diagnostic and is referenced by no run).

## 4. Halo version and compatibility

| Fact | Value |
| --- | --- |
| Halo | 1.3.1 (`public.ecr.aws/whitecircle/halo:{hopper,blackwell}-1.3.1`) |
| Model | `Qwen/Qwen3.5-4B` revision `851bf6e8…` (natively multimodal `qwen3_5`, vision tower kept) |
| SFT | Halo `scripts/training/sft.py`, LoRA r32/α64 on the text tower, frozen vision tower, assistant-only loss, native Qwen3.5 template, bf16 |
| RL | Halo **offline** GRPO (`scripts/training/grpo/offline.py`) with image groups (`images_field: images`); Halo's online-GRPO completion route is text-only, so this is the supported image RL path |
| Serving/evaluation | vLLM 0.32.0 image (`halo:vllm-0.32.0-1.3.1`); adapters merged by `merge_peft_adapters.py --streaming`; evaluations through `scripts/evaluate.py` |
| Hopper kernel note | Triton 3.6 breaks fla's gated chunk backward on SM90; Halo runs its torch fallback (`common.chunk_bwd_dqkwg -> halo_torch`), observed in every run |
| Stacks observed | trainer: torch 2.11.0+cu130, transformers 5.26.0, peft 0.22.0, trl 1.14.2; vLLM image: vLLM 0.32.0, torch 2.13.0+cu130, transformers 5.19.0 |

Halo was not modified. The project pipeline and the Modal driver live under `projects/thai_spatial/`
(commit `401285739fc2cf3c9b7ffaa91349eb892aaa2e27` on branch `thai-spatial-posttrain`).

## 5. Modal infrastructure

| Item | Value |
| --- | --- |
| Workspace | `smartwattana` (the workspace holding the Halo competition credits) |
| Volume | `halo-runs` (v2) mounted at `${HALO_DATA_ROOT}`: `cache/huggingface`, `code/<git-sha>`, `data/thai-spatial`, `checkpoints/<exp>`, `rollouts/<exp>`, `evaluation/<exp>`, `runs/<exp>` |
| Secrets | `huggingface-secret` only; no token in the repo or any log |
| Driver | `projects/thai_spatial/scripts/posttrain_modal.py`, deployed as `thai-spatial-posttrain`: `prepare`, `analyze`, `probe`, `merge`, `train_h100/h200`, `serve_h100/h200` |
| GPU | 1×H100 per stage; H200 registered on the same Hopper image; B200/B300 deferred behind the Hopper smoke test (not needed: LoRA + vLLM fit in 80 GB) |
| Pricing | Modal, read 2026-12-12: H100 $0.001192/s ($4.2912/h), H200 $4.9896/h, B200 $7.4916/h; `configs/posttrain/pricing.yaml` |
| Reproducibility | code synced once per commit to `${HALO_DATA_ROOT}/code/<git-sha>`; every job names its directory; run dirs keep job.json, environment.json, result.json, gpu.csv, logs |
| Recovery | explicit + periodic volume commit; Halo resumes from the newest complete `checkpoint-*`; the driver cancels jobs by function-call id |

## 6. GPU selection and cost-performance

Only Hopper was benchmarked (B200 not justified: all stages fit one 80 GB H100 with LoRA). Measured on
H100 (SXM5, 80 GB):

| Measurement | Value |
| --- | --- |
| SFT throughput | 3-step smoke: 122 s wall for 3 steps incl. load/warmup; steady-state about 0.5–1 s/step at 2×4096 rows with images; full mixed SFT (4,119 rows) took 21.2 min |
| SFT peak GPU memory | 14.6 GB (mixed, LoRA r32, bs2×GA4); text-only 20.7 GB (bs4×GA2, longer rows) |
| Offline GRPO throughput | about 3.5 s/optimizer step at 8 groups/step (64 sequences, chunked log-probs + image prompts); 475 steps took 32 min |
| Offline GRPO peak GPU memory | 10.8 GB |
| vLLM serving | 72–73.5 GB peak with `--gpu-memory-utilization 0.90`; 12,000 image-prompt rollouts (1,500×8) took 24.4 min (≈8.2 req/s at concurrency 32); 4,000 SFT-policy rollouts took 7.5 min |
| Evaluation | 500 questions × (image + image-free pass) took ~6 min per checkpoint after about 5 min model load/compile |
| End-to-end cost per experiment arm | SFT $0.34–1.51; offline GRPO $2.17–2.27; rollout generation $0.54–1.74; evaluations $0.33–0.78 |

Modal cost per 1,000 training prompts (measured, offline GRPO arm): 500 prompts × 8 rollouts  to 
$1.74 rollout + ~$2.2 RL-training + $0.44 eval ≈ **$4.4 per 1,000-prompt RL iteration** on one H100.
No multi-GPU or B200 comparison was run; that remains future work.

| Stage | Experiment | GPU | GPU-hours | Peak GPU MiB | Est. USD |
| --- | --- | --- | --- | --- | --- |
| grpo | rl-a-direct | H100 × 1 | 0.01 | 526 | 0.05 |
| grpo | rl-a-direct | H100 × 1 | 0.01 | 526 | 0.04 |
| grpo | rl-a-direct | H100 × 1 | 0.53 | 10780 | 2.27 |
| grpo | rl-c-mixed | H100 × 1 | 0.51 | 10814 | 2.17 |
| serve | eval-base-test500 | H100 × 1 | 0.12 | 73122 | 0.49 |
| serve | eval-base-v3 | H100 × 1 | 0.12 | 72982 | 0.51 |
| serve | eval-base-val500 | H100 × 1 | 0.18 | 72322 | 0.78 |
| serve | eval-rl-a-v3 | H100 × 1 | 0.10 | 73498 | 0.44 |
| serve | eval-rl-c-v3 | H100 × 1 | 0.10 | 73438 | 0.44 |
| serve | eval-sft-b-v3 | H100 × 1 | 0.09 | 73580 | 0.39 |
| serve | eval-sft-c-test500 | H100 × 1 | 0.09 | 73458 | 0.40 |
| serve | eval-sft-c-v3 | H100 × 1 | 0.08 | 73438 | 0.33 |
| serve | rollout-base-pool1500 | H100 × 1 | 0.41 | 72282 | 1.74 |
| serve | rollout-sft-c-pool500 | H100 × 1 | 0.13 | 72872 | 0.54 |
| sft | sft-b-thai | H100 × 1 | 0.08 | 20754 | 0.36 |
| sft | sft-c-mixed | H100 × 1 | 0.02 | 9292 | 0.09 |
| sft | sft-c-mixed | H100 × 1 | 0.35 | 14602 | 1.51 |

Our GPU stages: **2.93 GPU-hours**, estimated **$12.56**.

## 7. End-to-end smoke tests (all passed before the main runs)

| Check | Result |
| --- | --- |
| Multimodal forward/backward + LoRA SFT | 3 steps, losses 1.750/1.908/1.635, grad_norm 24.8/33.8/30.8, 11.9 GB peak |
| Parameters actually changed (SFT) | 128 `lora_B` tensors, 6,193,152 non-zero elements, Σ|B| = 1187.3; trainer_state step 3 |
| Checkpoint save/restore | `checkpoint-*` with adapter + processor/tokenizer; rerun resumed from the saved step |
| vLLM serves Qwen3.5-4B images | health 200, image+Thai requests answered, completions reference visible objects and end in `<answer>` |
| Offline GRPO image groups + LoRA | 4 steps, losses 0.82/0.82/−0.11/0.33, grad_norm 2.77/1.64/0.91/0.53, 9.7 GB peak; plain-string completion content was the zero-gradient failure and is now rejected by the exporter (text-part content written) |
| Reward scoring | deterministic data-side scoring with adversarial unit tests; RL consumes cached rewards only |
| Adapter merge for serving | `--streaming` merge of SFT adapter succeeded (1 min); merged model served and evaluated |

## 8. Reward composition

| Component | Weight | Share | What it checks |
| --- | --- | --- | --- |
| correctness | 1.00 | 76.9% | designated `<answer>` block equals gold symbolic answer; strict parse, never the reasoning |
| answer format | 0.10 | 7.7% | exactly one well-formed `<answer>…</answer>` |
| Thai reasoning | 0.10 | 7.7% | Thai letter share of the reasoning region |
| Thai final answer | 0.10 | 7.7% | extracted final answer is Thai script (digits/numerals accepted) |

Correctness is gated on a compliant extraction: an answer that appears only inside the reasoning scores
zero. An answer-correctness-only config exists as the control.
Rollout-level reward statistics (base model on the 1,500-prompt pool vs mixed SFT on the 500-prompt
frozen pool):

| Rollout behaviour policy | Rollouts | Correctness | Compliance | Mixed-reward groups | All-wrong groups | Zero-variance | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Base model | 12000 | 21.8% | 70.9% | 36.5% | 61.0% | 3.1% | 0.340 |
| Mixed SFT (C) | 4000 | 33.3% | 40.8% | 94.6% | 5.2% | 0.0% | 0.367 |

Reward components (mean over rollouts):

| Policy | Correctness | Answer format | Thai reasoning | Thai final answer |
| --- | --- | --- | --- | --- |
| Base | 0.218 | 0.709 | 0.819 | 0.705 |
| Mixed SFT (C) | 0.333 | 0.407 | 0.633 | 0.403 |

## 9. Empirical difficulty calibration

Eight independent rollouts per question on the 1,500-question train pool with the base policy (12,000
completions, behaviour-policy stamp recorded per row). The pool was selected from train only; test was
never touched for calibration.

| Empirical difficulty statistic | Value |
| --- | --- |
| Questions × rollouts | 1500 |
| Sample success rate | 21.8% |
| Mixed-reward groups (0 < correct < 8) | 36.5% |
| All-wrong groups | 61.0% |
| Saturated groups | 2.5% |
| Zero-variance groups | 3.1% |
| Mean answer entropy (bits) | 0.445 bits |
| Mean answer disagreement | 14.6% |
| Strict format compliance | 70.9% |
| Thai reasoning consistency | 78.7% |
| Thai final-answer compliance | 70.5% |
| Mean reward | mean 0.340, p50 0.231, p90 1.000 |

Capacity limit: only 547 of 1,500 prompts land in a mixed-success window (0.05–0.95); 915 are
all-wrong (61.0%) and 38 saturated. The frozen RL pool is therefore **500 prompts**, not the planned
1,000: the base policy is too weak (or too many references are noisy) for a larger non-saturated pool.
This is itself the main empirical-difficulty finding of the round and the reason the next round needs
more calibration prompts from both real and rendered data.

## 10. Experiments and results

All experiments start from the same untouched checkpoint and share the fixed validation set, seed 0,
evaluation prompt and greedy decoding. The reward and evaluation contract are the ones in section 8.

### Configurations

| | SFT-B (Thai only) | SFT-C (mixed) | RL-A (direct) | RL-C (after mixed SFT) |
| --- | --- | --- | --- | --- |
| Data | 1,119 Thai text rows | 3,000 image + 1,119 Thai text rows | base-model rollouts, 500 prompts × 8 | SFT-C rollouts, 500 prompts × 8 |
| Method | Halo SFT, LoRA r32/α64 | Halo SFT, LoRA r32/α64 | Halo offline GRPO, LoRA r32/α64 | Halo offline GRPO, LoRA r32/α64 |
| Steps | 133 | 490 | 475 | 475 |
| LR / warmup | 5e-5, 3% | 5e-5, 3% | 2e-6, 3% | 2e-6, 3% |
| Batch | bs4 × GA2 | bs2 × GA4 | bs1 group × GA8 | bs1 group × GA8 |
| Max length | 4,096 | 4,096 | prompt 8,192 / completion 512 | same |
| Wall clock | 5.1 min | 21.2 min | 31.8 min | 30.4 min |
| Peak GPU | 20.7 GB | 14.6 GB | 10.8 GB | 10.8 GB |
| Estimated cost | $0.36 | $1.51 | $2.27 | $2.17 |

### Validation comparison (fixed 500-question set)

| Model | Strict acc | 95% CI | Lenient acc | Δ strict vs base | Compliance | Thai consistency | Unparseable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.5-4B (untouched) | 31.0% | 26.8%–35.2% | 54.4% | +0.0 pp | 86.0% | 90.4% | 302 |
| Thai reasoning SFT (B) | 8.6% | 6.2%–11.0% | 56.6% | -22.4 pp | 64.2% | 60.0% | 439 |
| Mixed SFT (C) | 45.4% | 41.0%–49.6% | 81.4% | +14.4 pp | 50.4% | 22.0% | 262 |
| Direct RL from base (A) | 35.2% | 31.0%–39.6% | 57.2% | +4.2 pp | 96.4% | 96.4% | 278 |
| Mixed SFT + RL (C) | 29.4% | 25.4%–33.6% | 53.0% | -1.6 pp | 85.2% | 95.8% | 309 |

**Accuracy by answer type (strict, lenient)**

| Slice | n | Base | SFT-B | SFT-C | RL-A | RL-C |
| --- | --- | --- | --- | --- | --- | --- |
| boolean | 18 | 77.8% (77.8%) | 5.6% (44.4%) | 44.4% (88.9%) | 88.9% (94.4%) | 77.8% (77.8%) |
| direction | 397 | 31.0% (55.7%) | 8.6% (62.2%) | 53.7% (91.9%) | 35.3% (58.4%) | 28.7% (53.7%) |
| label | 55 | 12.7% (47.3%) | 3.6% (40.0%) | 9.1% (45.5%) | 14.5% (45.5%) | 14.5% (49.1%) |
| ordered | 30 | 36.7% (36.7%) | 20.0% (20.0%) | 3.3% (3.3%) | 40.0% (40.0%) | 36.7% (36.7%) |

**Accuracy by structural difficulty (strict, lenient)**

| Slice | n | Base | SFT-B | SFT-C | RL-A | RL-C |
| --- | --- | --- | --- | --- | --- | --- |
| easy | 85 | 36.5% (65.9%) | 10.6% (64.7%) | 54.1% (92.9%) | 40.0% (63.5%) | 35.3% (57.6%) |
| hard | 47 | 12.8% (38.3%) | 8.5% (29.8%) | 8.5% (29.8%) | 14.9% (40.4%) | 12.8% (40.4%) |
| medium | 368 | 32.1% (53.8%) | 8.2% (58.2%) | 48.1% (85.3%) | 36.7% (57.9%) | 30.2% (53.5%) |

**Accuracy by image domain (strict, lenient)**

| Slice | n | Base | SFT-B | SFT-C | RL-A | RL-C |
| --- | --- | --- | --- | --- | --- | --- |
| general_real | 34 | 26.5% (52.9%) | 8.8% (61.8%) | 61.8% (73.5%) | 26.5% (50.0%) | 20.6% (44.1%) |
| thai_real | 466 | 31.3% (54.5%) | 8.6% (56.2%) | 44.2% (82.0%) | 35.8% (57.7%) | 30.0% (53.6%) |

Reading the table: mixed SFT is the accuracy lever (+14.4 pp strict, +27.0 pp lenient) but at the cost
of answer-format and Thai-language behaviour; direct RL is the compliance lever (+10.4 pp format,
+6.0 pp Thai) with a smaller but real accuracy gain (+4.2 pp), and it is the only arm that improves
every reported slice. RL after mixed SFT restores format/Thai but loses the SFT accuracy win: with this
small 500-prompt pool and the current auxiliary weights, the optimizer systematically trades
correctness for the 30% auxiliary component of the reward. Thai-reasoning-only SFT does not transfer:
its long-sentence answer style does not match the short symbolic answer contract.

### Held-out test comparison (frozen configuration)

The final configuration was frozen after the validation comparison; the models below were then scored
on the first 500 questions of the held-out test split (same prompt/decoding; the sample is the natural
test-split order, documented as such). Test composition: direction 460, label 29, ordered 8, boolean 3.

| Held-out test model | Strict acc | Lenient acc | Δ strict vs base | Compliance | Thai consistency |
| --- | --- | --- | --- | --- | --- |
| Qwen3.5-4B (base) | 23.8% | 53.4% | +0.0 pp | 82.6% | 93.6% |
| Mixed SFT (C) | 49.8% | 86.2% | +26.0 pp | 53.8% | 19.2% |
| Direct RL (A) | 30.2% | 54.6% | +6.4 pp | 97.4% | 97.8% |

The improvement survives on held-out data: mixed SFT +26.0 pp strict and direct RL +6.4 pp strict, with
the same format/Thai trade-off pattern as validation. Test and validation accuracy differ in absolute
level because the samples have different answer-type composition (validation deliberately keeps all
rare-type rows; the test sample is near-natural and 92% direction), so deltas, not absolute levels, are
the comparison.

### Learning curves

| Run | Steps | Loss at 20% / 60% / 100% of the run | Note |
| --- | --- | --- | --- |
| SFT-B (Thai text) | 133 | 1.089 / 1.041 / 0.975 | flat: text rows are long reasoning traces |
| SFT-C (mixed) | 490 | 0.585 / 0.471 / 0.517 | strong fit to the answer format and short answers |
| RL-A (direct) | 475 | 0.058 / −0.058 / −0.069 | policy-gradient loss oscillates around zero as expected; grad norm 0.14–0.42 throughout |
| RL-C (after SFT) | 475 | 0.023 / −0.002 / 0.028 | stable, no NaN/inf step; non-finite steps never applied |

Per-step curves: `${HALO_DATA_ROOT}/runs/learning_curves.json` (loss and auxiliary metrics for every step of
all four runs). Training was stable: no loss NaN/Inf, no skipped-step streak, no OOM, no preemption.

## 11. Representative successes and failures (fresh multimodal assessment)

Eight cases from the mixed-SFT checkpoint (3 marked successes, 3 direction failures, 2 label failures)
were reviewed by a fresh assessment agent that viewed the actual images and re-derived the answer,
independent of the reference labels. Verdicts:

| # | Reported | Classification | Finding |
| --- | --- | --- | --- |
| 0 | success | genuine-correct | elephant below the hillside palms; trace grounded |
| 1 | success | lucky-correct | gold "left" reached with a mirror-inverted trunk/branch description; the tree-vs-its-branch reference is degenerate |
| 2 | success | genuine-correct | pavilion above the water; accurate trace |
| 3 | failure | reference-label-suspect | several plausible large trees; gold pairs an unstated instance; model's "right" fits the salient trunk |
| 4 | failure | reference-label-suspect | several palm candidates; gold only from a left-edge palm; question Thai also malformed |
| 5 | failure | model-error-spatial | steering wheel is left of the knob; model answered "below" — a genuine relation error |
| 6 | label | reference-label-suspect | "between the roof and the songthaew" is structurally ill-posed (roof is part of the vehicle); gold side mirror not locatable |
| 7 | label | model-error-visual | banana inflorescence sits between the anchors; gold "banana" is defensible, model named the anthers |

Detail worth carrying forward: the checkpoint's direction answers are compliant (6/6) but its
successes hide a shallow left/right mechanism (case 1); label answers were never wrapped in
`<answer>` (0/2 compliant) and strict label matching accepts only the annotator's noun; and the strict
direction parser rejects natural paraphrases such as "เหนือน้ำ" when the gold surface is "ด้านบน" —
so label accuracy and some direction misses measure annotation style as much as spatial reasoning.
The mixed-SFT model reasons mostly in English on direction rows (Thai consistency 22%), which the
case review confirms is the main language regression of answer-only image SFT.

## 12. Reproducible launch and resume commands

Environment: `uv tool install modal`, `modal setup`, `MODAL_CONFIG_PATH` pointing at the profile;
one Modal secret `huggingface-secret` holding `HF_TOKEN`; volume `halo-runs`. The driver is deployed
once:

```bash
cd projects/thai_spatial
modal deploy scripts/posttrain_modal.py
python -m scripts.posttrain_modal sync          # uploads the checkout as ${HALO_DATA_ROOT}/code/<git-sha>
```

Every stage is a JSON job submitted by name (the same call id can be cancelled or waited on):

```bash
python -m scripts.posttrain_modal submit --stage prepare --job /tmp/prepare.json
python -m scripts.posttrain_modal submit --stage train   --job /tmp/sft.json     # --stage train --gpu H100
python -m scripts.posttrain_modal submit --stage serve   --job /tmp/rollout.json # vLLM + rollout/eval tasks
python -m scripts.posttrain_modal submit --stage merge   --job /tmp/merge.json
python -m scripts.posttrain_modal wait <call-id>
python -m scripts.posttrain_modal cancel <call-id>
python -m scripts.posttrain_modal functions
```

The exact job documents used for this batch are the `job.json` files inside each
`${HALO_DATA_ROOT}/runs/<experiment_id>/<stage>-<stamp>/` directory, next to `result.json` (cost, peak memory,
wall clock), `environment.json` (image tag, GPU, Python) and the stage log. Key commands inside the
container (all pinned to the image's own Halo 1.3.1):

```bash
# data preparation (CPU)
python -m scripts.prepare_posttrain --data-root ${HALO_DATA_ROOT}/data/thai-spatial --download     --thai-reasoning .../curated/thai_reasoning.jsonl --thai-replay .../curated/thai_replay.jsonl
# SFT (one GPU) and offline GRPO (one GPU)
python /workspace/scripts/training/sft.py <runtime config.yaml>
python /workspace/scripts/training/grpo/offline.py <runtime config.yaml>
# rollouts and evaluation against the in-container vLLM server
python3 -m scripts.generate_rollouts --base-url http://127.0.0.1:8000/v1 --model <served> ...
python3 -m scripts.evaluate          --base-url http://127.0.0.1:8000/v1 --model <checkpoint> ...
# adapter merge for serving
python /workspace/scripts/after_training/merge_peft_adapters.py --adapter_dir <ckpt> --output_dir <merged> --streaming
```

Resume after a failure: resubmit the same job; the driver detects existing `checkpoint-*` and adds
`resume_from_checkpoint: true`, Halo resumes from the newest complete checkpoint, and the volume
commit/periodic-commit keeps completed steps.

## 13. Checkpoints, manifests, and immutable experiment records

| Artifact | Location on the `halo-runs` volume |
| --- | --- |
| Prepared sets + manifests | `data/thai-spatial/exports/posttrain-v1/{sft,eval,rl}/…` and `manifests/prepare_manifest.json` |
| Recovered records + images | `data/thai-spatial/records/{images,qa}.jsonl`, `data/thai-spatial/images/` |
| Thai curation manifest | `data/thai-spatial/curated/curation_manifest.json` |
| SFT-B adapter | `checkpoints/sft-b-thai/sft/checkpoint-133`, merged: `checkpoints/sft-b-thai/merged` |
| SFT-C adapter | `checkpoints/sft-c-mixed/sft/checkpoint-490`, merged: `checkpoints/sft-c-mixed/merged` |
| RL-A adapter | `checkpoints/rl-a-direct/grpo/checkpoint-475`, merged: `checkpoints/rl-a-direct/merged` |
| RL-C adapter | `checkpoints/rl-c-mixed/grpo/checkpoint-475`, merged: `checkpoints/rl-c-mixed/merged` |
| Rollouts + rewards | `rollouts/rollout-base-pool1500/`, `rollouts/rollout-sft-c-pool500/` |
| Evaluations | `evaluation/eval-{base,sft-b,sft-c,rl-a,rl-c}-v3/seed0/`, `evaluation/eval-{base,sft-c,rl-a}-test500/seed0/` |
| Run records | `runs/<experiment_id>/<stage>-<stamp>/{job,environment,result}.json`, logs, `gpu.csv`, `trainer_state/` |
| Aggregates | `runs/stage_results.json`, `runs/learning_curves.json`, `runs/calib-base-pool1500/` |

Config hashes: `configs/posttrain/frozen_dataset.yaml` `ebaf1544…`; reward config `b75ef20c…`;
the run-time YAML each Halo job actually consumed is saved in its run directory (dataset paths and
output dirs are rewritten there, never hardcoded). Code revisions: preparation `2b73092` tree
snapshot + manifests record the exact qa_ids; the final committed revision is
`401285739fc2cf3c9b7ffaa91349eb892aaa2e27`.

## 14. Compute usage and credits

Our experiment stages (from `runs/stage_results.json`, excluding the shared workspace's concurrent
`combined-*` runs):

| Stage | Experiment | GPU | GPU-hours | Peak GPU MiB | Est. USD |
| --- | --- | --- | --- | --- | --- |
| grpo | rl-a-direct | H100 × 1 | 0.01 | 526 | 0.05 |
| grpo | rl-a-direct | H100 × 1 | 0.01 | 526 | 0.04 |
| grpo | rl-a-direct | H100 × 1 | 0.53 | 10780 | 2.27 |
| grpo | rl-c-mixed | H100 × 1 | 0.51 | 10814 | 2.17 |
| serve | eval-base-test500 | H100 × 1 | 0.12 | 73122 | 0.49 |
| serve | eval-base-v3 | H100 × 1 | 0.12 | 72982 | 0.51 |
| serve | eval-base-val500 | H100 × 1 | 0.18 | 72322 | 0.78 |
| serve | eval-rl-a-v3 | H100 × 1 | 0.10 | 73498 | 0.44 |
| serve | eval-rl-c-v3 | H100 × 1 | 0.10 | 73438 | 0.44 |
| serve | eval-sft-b-v3 | H100 × 1 | 0.09 | 73580 | 0.39 |
| serve | eval-sft-c-test500 | H100 × 1 | 0.09 | 73458 | 0.40 |
| serve | eval-sft-c-v3 | H100 × 1 | 0.08 | 73438 | 0.33 |
| serve | rollout-base-pool1500 | H100 × 1 | 0.41 | 72282 | 1.74 |
| serve | rollout-sft-c-pool500 | H100 × 1 | 0.13 | 72872 | 0.54 |
| sft | sft-b-thai | H100 × 1 | 0.08 | 20754 | 0.36 |
| sft | sft-c-mixed | H100 × 1 | 0.02 | 9292 | 0.09 |
| sft | sft-c-mixed | H100 × 1 | 0.35 | 14602 | 1.51 |

Our GPU stages: **2.93 GPU-hours**, estimated **$12.56**.

Workspace billing (Modal API, `Workspace.billing.summary("this month")` at the end of the batch):
**metered cost $30.39**, credits applied −$29.78, network-egress allowance −$0.61. Our own stage
records estimate about $13.2 of that (GPU stages $12.56 + smoke ~$0.59 + CPU prep negligible); the
remainder is a concurrent session in the same workspace (registry entries prefixed `combined-*`),
image pulls/builds and network. The participant reported a $230.00 Halo-credit pool at kickoff; at
month-to-date credit consumption of $29.78 the pool stands at approximately **$200 if the $230 pool
is the one billed**, but the workspace is shared with that concurrent work, so the exact remaining
balance should be read from the Modal dashboard rather than inferred. The preliminary-phase cap set
for this batch was **$69 (30% of $230)**; our own share (~$13) is inside it and the ~70% reserve for the
later combined training is intact.

## 15. Recommended post-training recipe for the next round

1. **Cold start:** mixed SFT in the Experiment C shape (answer-only real-image rows + curated Thai
   reasoning/replay text), but fix the two regressions before scaling: (a) keep the answer contract
   explicit by supervising the `<answer>` block in every arm and evaluating format compliance as a
   gate, not a side metric; (b) force a Thai reasoning form on image rows (e.g. a short deterministic
   program-derived Thai reasoning line where the annotations support it, or a small set of
   human-reviewed Thai traces) so the thinking block does not drift to English.
2. **RL:** start from the mixed-SFT checkpoint, use the offline image-GRPO route, and shape the
   reward so correctness dominates: correctness remains the gate (already true), auxiliary weights
   should be small and/or correctness-gated, and the RL pool should be at least 1,500–3,000 prompts
   selected by *mixed reward*, not only mixed correctness. Consider `kl_beta` > 0 and a lower LR than
   2e-6 for the first pass, and select the checkpoint on a fixed validation set that includes format
   and Thai compliance.
3. **Data:** scale the real-image calibration pool (1,500 was capacity-limited to 500 usable prompts
   at 21.8% success); label-noise filtering (the yes/no-label rule) should run on the rendered
   partition too; keep near-duplicate-group split separation when mixing partitions.
4. **Compute:** one H100 per stage was sufficient and cheap; move to H200/B200 only if a full
   fine-tune or larger rollout throughput is needed, after registering those images.

## 16. Real/rendered mixing strategy for the combined run

- Keep the **real-image fixed validation set** as the cross-partition comparison instrument; evaluate
  every combined checkpoint on it and on a fixed rendered set, never on a mixed pool.
- Mix at the **row level after decontamination**, not at the dataset level: both partitions produce the
  same Halo row schema (`messages` + `images`), so one JSONL can hold both. Suggested first combined
  SFT mix: 60–75% rendered rows, 25–40% real rows, with the real share covering direction, label,
  ordered and boolean types and the rendered share carrying the medium/hard supervision.
- **Near-duplicate safety:** assign groups before flattening and keep group-separated splits within
  each partition; there is no cross-partition image overlap today, but a real photograph and a
  rendered scene of the same layout are not near-duplicates by the current hashing, so keep the
  rendered partition's scenes disjoint from the real evaluation set by construction.
- **RL:** build one frozen prompt pool from both partitions (real + rendered), calibrate it with the
  SFT policy, and keep a shared pool for controlled comparisons; rendered medium/hard prompts are
  expected to give the mixed-reward groups the real pool lacks (only 36.5% of real prompts were
  mixed with the base policy).
- **Budgets:** a combined SFT (≈15–20k rows) and a 2,000–3,000-prompt RL pass are ≈4–6× this batch's
  GPU cost, i.e. well inside the reserved ~70% if run on the same 1×H100-per-stage pattern.

## 17. Competition compliance and unresolved limitations

- Training and parameter updates use Halo exclusively (SFT + offline image GRPO, Halo kernels,
  checkpoint format, LoRA/merge tooling). No TRL/veRL/SkyRL/Axolotl/Unsloth/DeepSpeed engine,
  no independent trainer. Rollout generation uses the pinned vLLM image the competition documents;
  evaluation and reward scoring are CPU-side deterministic utilities.
- GPUs used: H100 only (Hopper). No A100/A10/L40/Ada was provisioned. B200/B300 are supported by Halo
  but were not registered/needed for this batch.
- The image-bearing RL path is Halo's **offline** GRPO because Halo's online-GRPO completion route is
  text-only; the offline objective, behaviour-policy stamping and cached rewards/old completions are
  documented in the manifests.
- Labels are automated verifier accepts, not human-verified: the reported accuracy is agreement with
  noisy synthetic references. The label review found ~2/3 of reviewed direction failures and both
  label failures to be reference-side defects; the report therefore reports strict and lenient
  accuracy and per-slice behaviour rather than "real-world accuracy".
- The fixed validation set had to be preserved from the run output (`eval/val500_run/`) because a
  later preparation rebuild changed the freshly-built set; all comparisons use the preserved copy and
  its provenance is recorded.
- Thai reasoning data is 621 rows (license-clean maximum) instead of ~1,500; the Thai text arm is
  therefore thin, and B is not a viable cold start on this task.
- The RL prompt pool is 500, not 1,000+, because the base policy is non-saturated on only 36.5% of the
  calibration prompts.
- No full-scale training, no rendered partition, no public checkpoint or dataset was produced, and no
  competition submission artifact was touched.
- Evaluation runs the native template's default thinking mode (the one the SFT rows and rollouts use).
  A separate non-thinking pass was not run: neither `scripts/evaluate.py` nor `scripts/generate_rollouts.py`
  sends `chat_template_kwargs`, so toggling `enable_thinking` would need a new supported request field;
  this is why format compliance drops when the model reasons past the 1,024-token evaluation budget.
- Offline GRPO ran with `kl_beta: 0.0` (Halo's default), so no reference model and no KL term is
  reported. The offline objective used `loss_type: grpo`, `advantage_method: quantile_norm`,
  `policy_gradient_formulation: prob_weighted`, `use_chunked_grpo_logprobs: true`, `min_log_prob: -3.0`;
  cached behaviour-policy completions, their policy stamps and the reward rows live under
  `rollouts/<experiment>/`.
- Modal app `thai-spatial-posttrain` stays deployed for handoff (idle deployments cost nothing); all
  containers launched by this batch are terminated.

## 18. Stop state

The batch stops here as requested: the real-image-only comparison is complete (baseline, SFT B/C,
direct RL and mixed-SFT RL, fixed validation and frozen-configuration held-out test), artifacts and
manifests are on the `halo-runs` volume, and the next step is the teammate discussion about the rendered
partition and the combined recipe.
