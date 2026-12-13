# Gemma track feasibility, 2026-12-13

**Verdict: partial — the image-grounded Halo training path is real and was executed end to end, but two bounded
offline-GRPO rounds did not beat the untouched base on the clean-validation contract, so nothing was published.**

The implementation question is answered yes: Halo's own loader and trainer run `google/gemma-4-E4B-it` on Thai
image rows with LoRA, save and reload an adapter, and hold the base at 0.670 strict accuracy on the 200-row
clean selection. The research question — does a bounded 8-sample offline-GRPO round over this 75/25 pool make it
measurably better — is answered no on both attempts (Δ −0.02 and Δ −0.01, neither significant). The cause is
structural, not a wiring failure: about 74 % of prompt groups carry no reward variance at 8 samples, so the
trainable group count is ~26 % of the prompt count.

**Spend: $11.66** of the $18 cap (2.33 of the 3 GPU-hours), across six H200 jobs; the last two rounds were 146
and 204 real Halo optimizer steps. Nothing was published: `SmartWhatt/thai-spatial-gemma-hero` does not exist.

**No gating error.** The Hub API reports `"gated": false` for `google/gemma-4-E4B-it` (Apache-2.0, repo sha
`4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`, 16.0 GB); the config reads anonymously and every job downloaded
all 16.0 GB of weights with no license prompt. Gemma repos that mattered here were not gated.

## The fact that decides it

The untouched base already scores **0.670 strict / 0.695 lenient** on the 200-row clean validation, and the
best adapter trained on 146 or 204 GRPO steps scored **0.650 and 0.660**. With 8 samples per prompt, 446 of 600
(74.3 %) and 585 of 800 (73.1 %) prompt groups have eight identical rewards and are dropped as degenerate. The
training signal available per prompt is a quarter of the prompt count, and it is not enough to move a 67 %
base at this budget.

## What was run

All jobs ran on HF Jobs `h200` in `public.ecr.aws/whitecircle/halo:hopper` (143,157 MiB, driver 595.112.13,
torch 2.11.0+cu130, transformers 5.26.0), code from `hero/gemma` unpacked at `/workspace` by the shared harness.
The runner is [`gemma_runner.py`](projects/thai_spatial/hfjobs/gemma_runner.py), a Gemma adaptation of the Qwen
track's single-container hero runner; it reuses the project's recovery, combined-set, reward, export and
evaluation modules.

| # | Job | Purpose | Seconds | Cost |
| --- | --- | --- | ---: | ---: |
| 1 | `6b1e351a83f78225c4a22d9e` | feasibility probe: load + processor + Thai image generate + LoRA image backward | 88 | $0.12 |
| 2 | `6b1e376acc12545d65664bce` | trainer-gate attempt 1: failed in the batched processor call | 111 | $0.15 |
| 3 | `6b1e3869cc12545d65664c5a` | **trainer gate: PASS** | 264 | $0.37 |
| 4 | `6b1e39bbcc12545d65664caf` | round 1: 600 prompts, 146 steps — negative | 3,537 | $4.91 |
| 5 | `6b1e47a1cc12545d656651a0` | round 2 attempt: canceled when the retry contract superseded it (~21 min) | ~1,264 | ~$1.76 |
| 6 | `6b1e4c7883f78225c4a239e8` | retry: 800 prompts, 204 steps — negative | 3,134 | $4.35 |

### PROBE — the model and its towers are genuinely image-grounded (job 1)

Halo's loader loaded `Gemma4ForConditionalGeneration` (7,941,100,832 params bf16, 14.79 GiB load peak) with
`Gemma4Processor` / `Gemma4ImageProcessor` / `GemmaTokenizer`; one 448×448 image expanded to 256 image-token ids
in a 280-token row with `pixel_values`, `image_position_ids` and `mm_token_type_ids`; a Thai prompt generated
`ภาพนี้มี พื้นหลังสีฟ้า, วงกลมสีแดง, สี่เหลี่ยมจัตุรัสสีเหลือง, และ แถบสีเขียว อยู่ด้านล่าง` — correct for the
synthetic scene — and swapping the image moved last-token logits by max 2.094. A PEFT LoRA backward on the image
row gave loss 4.49754, grad norm 3.81502, peak 18.09 GiB. Full log:
[`evidence/gemma-probe-6b1e351a.txt`](competition/hero-20261213/evidence/gemma-probe-6b1e351a.txt).

### TRAINER GATE — PASSED (job 3)

A real Halo offline-GRPO run on Thai image rows, not a PEFT side-step:

| Measured | Value |
| --- | --- |
| Halo load | 25.4 s (`load_distributed_model`) |
| Rollouts | 16 prompts × 8 samples = 128 completions, 12,304 tokens in 32.6 s (377 tok/s, grouped generation) |
| Reward (gated) | mean 0.367188, correctness 0.367188, compliance 1.000; 12/16 groups saturated and dropped |
| Halo training | returncode 0, 3 optimizer steps, `train_runtime` 24.91 s, `train_loss` 0.005646 |
| Adapter | `checkpoint-3`; two independent reloads produced byte-identical predictions |
| Held-out eval | correctness 0.750, compliance 1.000 on 4 clean-validation rows |

The failed first attempt (job 2) was my batched processor call, not Halo and not the JSONL row builder:
`ValueError: The number of <|image|> tokens in each prompt should be the same as the number of images passed.
Found [1, 1] <|image|> tokens and [2] images per sample.` `Gemma4Processor.validate_inputs` counts each
sample's images, so a multi-prompt call needs one image list per prompt; fixed by nesting, after which the gate
passed.

### ROUND 1 — negative (job 4)

| Measured | Value |
| --- | --- |
| Rollouts | 300 contracted + 300 extension prompts × 8 = 4,800 completions, 493,392 tokens in 1,896.9 s (260.1 tok/s) |
| Reward (gated) | mean 0.460833, correctness 0.460833, compliance 0.988541 |
| Groups | **154 variance groups; 446 of 600 groups saturated** and dropped |
| Halo training | returncode 0, **146 optimizer steps** in 578.5 s (3.96 s/step), checkpoints 51/102/146 |
| Loss / grad norm | 0.2249 → 0.003855; 0.1738 → 0.2021 |
| Base (200 clean-val rows) | strict **0.6700**, lenient 0.6950, compliance 1.000 |
| Trained, same rows | strict **0.6500**, lenient 0.6850, compliance 1.000 |
| Paired | Δ **−0.0200** (4 base-only correct, 0 trained-only, McNemar χ² 2.25) |
| Publish | **no** |

The run ended on a summary-key bug (`KeyError: 'single_prompt_batches'`) after the report and metrics had
uploaded; training and evaluation were unaffected. Fixed.

### ROUND 2 / RETRY — negative (job 6)

The authorized retry scaled the prompt set and fixed the checkpoint cadence:

| Measured | Value |
| --- | --- |
| Rollouts | 800 prompts × 8 = 6,400 completions, 756,448 tokens in 1,325.1 s (**570.9 tok/s** at grouped batch 4) |
| Reward (gated) | mean 0.452031, correctness 0.452031, compliance 0.988125 |
| Groups | **215 variance groups; 585 of 800 groups saturated** |
| Halo training | returncode 0, **204 optimizer steps** in 815.7 s (3.98 s/step), checkpoints 71/142/204 |
| Loss / grad norm | 0.09303 → 0.006566; 0.2275 → 0.07959 |
| Base vs trained (200 rows) | strict 0.6700 vs **0.6600**; lenient 0.6950 vs 0.6900 |
| Paired | Δ **−0.0100** (4 base-only correct, 2 trained-only, McNemar χ² 0.1667) |
| Publish | **no** |

Honest caveat: job 6 unpacked the code bundle from `HEAD`, which at submission still held the pre-retry runner.
It therefore trained at **LR 1e-6 with checkpoints every ~71 steps and final-checkpoint evaluation**, not the
authorized LR 5e-7 / save-every-50 / checkpoint-selection contract, and it did not upload the pre-evaluation
adapter bundle. The retry contract (LR 5e-7, save every 50, importable checkpoint selection, upload the adapter
before evaluation) is committed in `gemma_runner.py` but a container run was not exercised on it; the remaining
GPU-hour and the 16:30 hard stop did not allow a faithful rerun, and the instruction was to stop after a second
negative. The negative result therefore tests the LR-1e-6, final-checkpoint contract.

**400–600 variance groups were not reachable inside the rollout cap.** At the observed 26 % non-degenerate rate,
400 groups needs ~1,550 prompts and 600 groups ~2,300 prompts; 800 prompts took 22 minutes, so 2,300 would take
~63 minutes of rollout plus ~40 minutes of training — beyond the 55-minute rollout guidance and the remaining
GPU-hour, and the signal is still sparse.

## Desk findings

**1. E4B is the same supported class as the matrix row, with one architectural difference.** The matrix has one
Gemma row, `gemma4`, keyed on `model_type` (`agent-docs/models/README.md:27`) and named "Gemma 4 MoE". Its
EP/ETP columns describe the 26B-A4B. E4B carries the same `model_type` and class but is **dense**: its config
sets `enable_moe_block: false` and `num_experts: null`, confirmed by the probe, so the MoE-only part of the row
does not apply. It trains through the generic whole-model FSDP2 path rather than EP
(`agent-docs/models/README.md:3`), and it fits one H200 comfortably: 7.94 B parameters bf16.

**2. The image data path accepts it, and the checkpoint half is proven.** The VLM data path follows the run, not
the family; the checkpoint loads as its native multimodal class
(`agent-docs/training-methods/sft.md:90-96`), the processing class is the checkpoint's own processor
(`agent-docs/training-methods/sft.md:94`), and image parts accept a local file path
(`agent-docs/data/dataset-formats.md:178`). Every shipped Gemma 4 recipe is 26B-A4B text-only
(`agent-docs/models/gemma4.md:68`, `examples/sft/gemma4/`); the image SFT tests target the 26B-A4B patched
checkpoint (`tests/gpu/trainers/sft/test_sft_gemma4_vlm.py`)
(`tests/gpu/trainers/sft/test_sft_vlm_images.py:54`), and a dense-image-row forward is covered only by a
tiny-model offline GRPO test (`tests/cpu/grpo/test_offline_grpo_vlm_forward.py:114`). The 26B-A4B path cannot
substitute for an image-grounded submission because its documented recipe is text-only, so it was not worth
running.

**3. ft-gemma covers Gemma as a family; a Gemma 3 fallback is not supported today.** The official tracks table
names `opt-gemma` / `ft-gemma` with model "Gemma", not a checkpoint (`README.md:124`), so the track follows the
Gemma family and E4B belongs in `ft-gemma`, not `ft-hf` (`AGENTS.md:50`; a model no partner track names takes
the HuggingFace track, `README.md:134`). Gemma 3 has **no row** in the compatibility matrix
(`agent-docs/models/README.md:11-40`), and `AGENTS.md:52` says a family not in the matrix is one Halo does not
train yet, so the work would include adding the model. Halo's attention selection does know the multimodal
`gemma3` class (`agent-docs/optimization/flash-attention.md:138`), but there is no Gemma 3 family page, recipe
or matrix row. The only Gemma reference-benchmark rows are `gemma4-26b-a4b-*` (`README.md:147`).

## What is proven, what is not

Proven on one H200, in Halo: the base checkpoints loads through Halo's loader with its native processor; one
image row expands to 256 image tokens and conditions a Thai answer; a real Halo offline-GRPO run trains with
LoRA on those image rows, saves an adapter, reloads it identically and evaluates it; the untouched base scores
0.670 strict on the 200-row clean selection.

Not proven: any measurable improvement from bounded offline GRPO on this pool/reward. Both rounds trained
(146 and 204 steps, loss 0.22→0.004 and 0.09→0.007) and neither generalised: paired deltas −0.02 and −0.01,
both statistically indistinguishable from zero (McNemar 2.25 and 0.17). The 26 % non-degenerate group rate is
the mechanism: most groups offer no contrast to learn from, and repeating the same pool with more steps does
not add signal.

## If the team pursues ft-gemma further

- The sparse-reward mechanism is the target, not the optimizer. Either draw prompts that the base answers with
  mixed success (difficulty calibration on a base rollout), raise samples per group, or densify the reward so
  partially-correct reasoning scores above zero.
- The authorized retry contract (LR 5e-7, save every 50 steps, checkpoint selection over the 200-row clean
  validation, adapter uploaded before evaluation) is committed but not yet exercised by a container run; it is
  the exact next command if the track reopens, and cheaper than a new round because it reuses the same runner.
- Everything needed to reproduce is in [`gemma_runner.py`](projects/thai_spatial/hfjobs/gemma_runner.py):
  `torchrun --nproc_per_node=1 projects/thai_spatial/hfjobs/gemma_runner.py smoke|round --work-dir /workspace/work`
  with the CLI sizes in the table above; the config template is
  [`offline_grpo-gemma4-e4b-combined.yaml`](projects/thai_spatial/configs/rl/offline_grpo-gemma4-e4b-combined.yaml).

## Files

- `competition/hero-20261213/gemma_probe.py`, `gemma_job.sh`, `evidence/gemma-probe-6b1e351a.txt` — probe and log.
- `projects/thai_spatial/hfjobs/gemma_runner.py` — the runner that ran every GPU job.
- `projects/thai_spatial/configs/rl/offline_grpo-gemma4-e4b-combined.yaml` — the offline-GRPO template.
- `competition/hero-20261213/ledger/gemma.json` — all six jobs, costs and metrics.
- Job reports: `hf://datasets/SmartWhatt/thai-spatial-hfjobs/gemma/smoke/gemma-smoke-2/report.json`,
  `.../gemma/round/gemma-round-1/round_report.json`, `.../gemma/round/gemma-round-3/round_report.json`.
