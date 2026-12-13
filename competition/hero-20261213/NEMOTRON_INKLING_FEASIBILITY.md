# Nemotron and Inkling: image-bearing feasibility on H200

**Desk study, no GPU launched, spend $0.** Written 2026-12-13 13:05 ICT; cutoff 2026-12-14 14:59 ICT
(25.9 h left, [`VERIFIED_FACTS.md:9`](VERIFIED_FACTS.md)). The question is whether either partner
track can run its model as an **image-bearing** post-training (the Thai spatial task) on the only
compute this session can reach: Hugging Face Jobs H200, at most 8×H200 at $40.00/h, no B200/B300.

**Live check of the compute claim** (`hf jobs hardware`, 13:01 ICT): the GPU flavors are T4, A10G,
A100, H200 (`h200` 1× $5.00/h … `h200x8` 8× $40.00/h), RTX PRO 6000, L4 and L40S. **There is no
B200/B300 flavor.** The only Blackwell flavor is RTX PRO 6000, compute capability 12.x, which runs
no expert parallelism (no NVLink) and is not the SM100 family — SM100 is B200 and SM103 is B300
([`human-docs/supported-matrix.md:32`](../../human-docs/supported-matrix.md),
[`agent-docs/optimization/low-precision-moe-kernels.md:126`](../../agent-docs/optimization/low-precision-moe-kernels.md)).
[`VERIFIED_FACTS.md:30,33`](VERIFIED_FACTS.md) says the same from the earlier check.

## Verdicts

| Track | Candidate | Verdict | Decisive constraint |
| --- | --- | --- | --- |
| `ft-nemotron` | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` (the only image-capable Nemotron in Halo) | **infeasible-now** | The image-capable methods (SFT/SMPO/self-distillation) all run on the composite; the one measured image run is a composite full fine-tune that reserved **184–188 GB per B300 GPU**, and Halo states a full fine-tune at ep8 **needs more memory than an H100 or H200 has** (an H200 offers 141 GB). The team's required image-bearing RL path — offline GRPO — is documented **text-only** on this family. |
| `ft-inkling` | `thinkingmachines/Inkling-2-Small` | **infeasible-now** | Inkling-2-Small has **no image-bearing training path anywhere in Halo** (no recipe, no config, no GPU image test, no run; the only image evidence belongs to Inkling v1), and its only trainable form — LoRA over the frozen NVFP4/MXFP8 experts — is documented only on B300, with expert-LoRA serving refused on Hopper by the engine itself. HF Jobs has no B300. |

Neither track has a spend: the track cap is $0 ([`README.md:18`](README.md)) and this study spent nothing.

---

## 1. `ft-nemotron`

### 1.1 Eligibility and the two checkpoints

The official track is `ft-nemotron`, partner NVIDIA, model "Nemotron"
(`halo/competition:README.md:121-129`). Post-training a Nemotron with Halo is eligible; the
`nemotron-3.5-lightning-*` benchmark rows exist only for the *optimization* track
(`halo/competition:README.md:149`), so a post-training entry does not need them.

Halo supports two releases, both native in transformers with `model_type` `nemotron_h` /
`nemotron_h_omni` ([`agent-docs/models/nemotron-h.md:3-5`](../../agent-docs/models/nemotron-h.md)):

- **Nemotron 3.5 Lightning 30B-A3B** — `model_type` `nemotron_h`, **no vision tower**. The docs say
  it is "that text class alone, with no composite around it", that it has "no vision tower and no
  `auto_map`", and its rows are "text only, as the release has no vision tower"
  ([`nemotron-h.md:5,29,34`](../../agent-docs/models/nemotron-h.md)). The Hub API agrees: its
  pipeline tag is `text-generation`, 65.8 GB, and it ships no processor config, while Super VL is
  `image-text-to-text` with `processor_config.json`.
- **Nemotron 3.5 Super VL 120B-A12B** — the composite: 120.7B-parameter text tower (112.7B routed
  experts), a **0.84B vision tower** (C-RADIO) plus connector, and a 2.9B MTP head
  ([`nemotron-h.md:3`](../../agent-docs/models/nemotron-h.md)). It is the **only Nemotron
  checkpoint Halo trains on images**; there is no other Nemotron row in the compatibility matrix
  ([`agent-docs/models/README.md:34`](../../agent-docs/models/README.md)).

So: **Lightning is text-only, and Super VL is the only image model in this track.** The Hub ID is
`nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`; the Hub repo totals **248.9 GB** over 88 files
(64 safetensors shards), from the Hub API on 2026-12-13; Halo's own on-disk sizes are 241 GB
text-only export, 244 GB composite, 249 GB reattached
([`nemotron-h.md:147`](../../agent-docs/models/nemotron-h.md)).

### 1.2 What Halo has actually run on Super VL with image rows

Only this, and only on B300:

| Item | Evidence |
| --- | --- |
| 5 steps of the image recipe at EP8 on **8× B300**, real weights | [`nemotron-h.md:13`](../../agent-docs/models/nemotron-h.md) ("images on the composite (5)") |
| 5 steps with **half the rows text-only**, same node | [`nemotron-h.md:13`](../../agent-docs/models/nemotron-h.md); [`cookbook:88`](../../human-docs/cookbooks/halo-nemotron-3.5-super-cookbook.md) |
| Recipe: copy the full-SFT recipe, drop `text_only_model` and `packing`; **full fine-tune** of the composite | [`cookbook:84`](../../human-docs/cookbooks/halo-nemotron-3.5-super-cookbook.md) |
| Footprint: ~6,790 tokens/rank, 3,198 tok/s/rank, **168 GB allocated, 184–188 GB reserved per GPU** | [`nemotron-h.md:127`](../../agent-docs/models/nemotron-h.md); [`cookbook:32`](../../human-docs/cookbooks/halo-nemotron-3.5-super-cookbook.md) |
| All four text recipes plus the image recipe ran 5–20 steps on 8× B300; no run reached a quality metric | [`cookbook:19-20`](../../human-docs/cookbooks/halo-nemotron-3.5-super-cookbook.md); [`nemotron-h.md:22`](../../agent-docs/models/nemotron-h.md) |
| Mixed image/text rows did not hang at EP8; **training the tower on mixed rows rests on tiny-model tests** | [`nemotron-h.md:24,159`](../../agent-docs/models/nemotron-h.md); [`cookbook:88-89`](../../human-docs/cookbooks/halo-nemotron-3.5-super-cookbook.md) |

There is **no Super VL run on H200 in the docs**. The four 20-step H200 runs (LoRA, SMPO, DPO,
offline GRPO, 20 steps) are Lightning's, in the Lightning section
([`nemotron-h.md:41-59`](../../agent-docs/models/nemotron-h.md)); Super VL has trained only on
8× B300 ([`nemotron-h.md:11`](../../agent-docs/models/nemotron-h.md)), plus a text-tower
`pp2 × ep8` run on two 8-GPU B300 machines ([`nemotron-h.md:214`](../../agent-docs/models/nemotron-h.md)).

### 1.3 Is there an image-bearing offline-GRPO path?

**No documented one.** The family page's method table says, in one line: "**Offline GRPO:** text, on
either class"; the image-capable methods it lists are SFT, SMPO and self-distillation, not GRPO
([`nemotron-h.md:73-78`](../../agent-docs/models/nemotron-h.md)). The shipped Super VL
offline-GRPO recipe pins `text_only_model: true` and trains on GSM8K text rows
([`examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-super-vl-gsm8k-ep8.yaml:10`](../../examples/grpo/offline/nemotron_h/offline-grpo-nemotron-3.5-super-vl-gsm8k-ep8.yaml)),
and the cookbook's Offline GRPO section is the same text recipe
([`cookbook:72-80`](../../human-docs/cookbooks/halo-nemotron-3.5-super-cookbook.md)). Online and
async GRPO are refused because no engine weight sync has been validated
([`nemotron-h.md:202-206`](../../agent-docs/models/nemotron-h.md)).

The generic offline-GRPO *Images* section does admit image groups on "a multimodal checkpoint"
([`agent-docs/training-methods/grpo/offline.md:34-45`](../../agent-docs/training-methods/grpo/offline.md)),
and the Nemotron family declares no `image_rows_refusal` — only `refuses_trl_image_rows`, which
gates DPO/KTO ([`halo/models/moe/family_specs.py:430-448`](../../halo/models/moe/family_specs.py);
[`nemotron-h.md:76`](../../agent-docs/models/nemotron-h.md)). So the code path is **not refused**;
it is simply **not demonstrated, not recipe'd and not documented as supported** on this family. That
makes it an unmeasured unknown, not a path this session can bet the submission on — and the team
rule for image RL says the run must use Halo's offline GRPO path, not a substitute
([`VERIFIED_FACTS.md:74-78`](VERIFIED_FACTS.md)).

Two further practical blockers on an HF Job: sampling image completions needs the model served, and
one HF Job is one container with no reachable server and no second container, so rollouts must be
generated in-process with transformers or uploaded pre-generated
([`VERIFIED_FACTS.md:49-51`](VERIFIED_FACTS.md)); no Halo document measures Super VL generation
throughput — the engines have only answered one image prompt and one text prompt
([`nemotron-h.md:23,197`](../../agent-docs/models/nemotron-h.md)).

### 1.4 The H200 memory gate

| Quantity | Value | Source |
| --- | ---: | --- |
| H200 memory per GPU | **141 GB** (143,771 MiB = 140.4 GiB) | [`human-docs/huggingface-jobs.md:52`](../../human-docs/huggingface-jobs.md); [`VERIFIED_FACTS.md:32`](VERIFIED_FACTS.md) |
| B300 memory per GPU (for scale) | 287.4 GB (267.7 GiB) | [`nemotron-h.md:119`](../../agent-docs/models/nemotron-h.md) |
| Super VL **image** recipe reserved per GPU (measured, 8× B300) | **184–188 GB** = 1.30–1.33× an H200 | [`nemotron-h.md:127`](../../agent-docs/models/nemotron-h.md) |
| Super VL **text** full fine-tune reserved (8× B300) | 185–202 GB | [`nemotron-h.md:124`](../../agent-docs/models/nemotron-h.md) |
| Super VL **text** offline GRPO reserved (8× B300) | 169–179 GB | [`nemotron-h.md:131`](../../agent-docs/models/nemotron-h.md) |
| Super VL LoRA reserved (8× B300) | 118–165 GB (rank 0 118; other ranks up to 165) | [`nemotron-h.md:123`](../../agent-docs/models/nemotron-h.md) |
| Explicit family-page statement | "A full fine-tune at `ep8` needs more memory than an H100 or H200 has." | [`nemotron-h.md:145`](../../agent-docs/models/nemotron-h.md) |

At ep8 there is no second axis to shard further: CP and TP are refused (the Mamba scan is a
recurrence; attention is 0.24% of parameters) and HSDP is refused with EP
([`nemotron-h.md:216-220`](../../agent-docs/models/nemotron-h.md)). So the image run cannot be
made to fit an H200 by reconfiguring parallelism: the documented image footprint is > 1.3× the card,
and the family page says a full fine-tune does not fit an H200 at all.

### 1.5 Cost arithmetic: 400 prompts × 8 rollouts + 300 training steps

This arithmetic assumes the run **could** start. It cannot (1.4). It is here to answer the cost
question and to show the 26-hour clock is not what blocks it.

Rates: 8×H200 = $40.00/h = $0.6667/min (`hf jobs hardware`, 13:01 ICT). Training step time is
derived from the one measured image row: 3,198 tok/s/rank at ~6,790 tokens/rank
([`nemotron-h.md:127`](../../agent-docs/models/nemotron-h.md)); the recipe runs
`gradient_accumulation_steps: 8`
([`examples/sft/nemotron_h/nemotron-3.5-super-vl-ep8-full.yaml:33`](../../examples/sft/nemotron_h/nemotron-3.5-super-vl-ep8-full.yaml)),
so one optimizer step forwards 8 × 6,790 tokens/rank → **≈ 17.0 s/step on 8× B300**. Cross-check:
the same formula on the 8,192-token full fine-tune (3,054 tok/s/rank) gives 21.5 s against the
stated 21.28 s/step ([`nemotron-h.md:124,135`](../../agent-docs/models/nemotron-h.md)). **H200 step
time is not measured.** If the family's own H200/B300 ratio holds (Lightning LoRA SFT: 6,870 tok/s
on H200 vs 10,100 on B300, [`nemotron-h.md:54,65`](../../agent-docs/models/nemotron-h.md)),
H200 ≈ 0.68× → **≈ 25.0 s/step**.

| Component | Evidence | Time | Cost at $40/h |
| --- | --- | ---: | ---: |
| Model download, 248.9 GB | Hub API total; 24 TB disk on `h200x8` (`hf jobs hardware`) | **unknown rate**; illustrative 33.2 min at 1 Gbit/s (assumption) | $22.1 at that speed |
| 3,200 rollout completions (400 × 8) | No Super VL generation rate anywhere; recipe caps allow ≤ 19.66M generated tokens (6,144 × 3,200) | **unknown** | **unknown** |
| 300 training steps | 17.0 s/step measured-equivalent on B300 → 25.0 s/step assumed on H200 | 7,500 s = **2.08 h** | **$83.2** |
| Subtotal before rollouts | | 2.63 h | **$105.4** |
| What is left before 21:00 ICT | $150 ceiling with $20 held back until 21:00 ICT ([`README.md:7-11`](README.md)) → $130 spendable | 0.62 h | **$24.6 = 37 min** |

- **Rollout throughput uncertainty is the dominant unknown.** To finish 19.66M generated tokens in
  one hour needs ≥ 5,461 tok/s across 8 H200s; in 30 min, ≥ 10,922 tok/s. No Halo page measures a
  Super VL generation rate. The project's own measured rollout anchor (2,600 generated tok/s,
  2,000 prompts × 8 at 768 tokens on one H100, 85 min, ≈$6) is for **Qwen3.5-4B, a 30×-smaller
  model** ([`COMBINED_UNIFIED_EXPERIMENTS.md:100,115-116`](../COMBINED_UNIFIED_EXPERIMENTS.md)) and does
  not transfer to a 120B composite.
- **The download is paid per job.** A one-job plan must generate rollouts in-process with
  transformers (no vLLM/SGLang container beside it, [`VERIFIED_FACTS.md:49-51`](VERIFIED_FACTS.md)),
  which has no measured rate. A two-job plan (pre-generate, upload the rows, then train) cannot pair
  the jobs live and pays a second 249 GB download — another $22.1 at 1 Gbit/s.
- **Team budget:** this track's cap is $0 ([`README.md:18`](README.md)). Even a successful run would
  be charged against the $150 ceiling that is shared with the Qwen/Ministral/Muse hero runs, and the
  subtotal before any rollout is already $105 — 80% of the $130 spendable before 21:00 ICT.
- **Clock:** 2.6 h + rollout + eval fits inside 25.9 h easily. The clock is not the binding
  constraint; the memory gate and the missing image-GRPO path are.

---

## 2. `ft-inkling`

### 2.1 What the official track requires

`ft-inkling` is a post-training track: partner Thinking Machines, model "Inkling"
(`halo/competition:README.md:126`). Its requirements are the post-training rules, not
optimization rows: everything public by the final submission (training code, configs, data
generation and eval code; the dataset and model on HuggingFace); the eval is **one command** that
scores the model with numbers for the base model and the trained one; training data must not overlap
the eval (official `halo/competition:README.md:132`, `halo/competition:AGENTS.md:131-138`). The
model's Hub ID goes in `extra.model`
(`halo/competition:AGENTS.md:55`); the manifest takes `run.hardware` from
`H100 | H200 | B200 | B300 | RTX 6000 PRO` and `run.gpus` 1–8 on one node
([`competition/submission.yaml:60-61`](../submission.yaml)), and the judges rerun the eval on the
base model and on the trained one, 3 seeds ([`competition/submission.yaml:113`](../submission.yaml)).
The `inkling2-*` reference rows are for `opt-inkling` only
(`halo/competition:README.md:149-150`), so nothing about the optimization kit is required here.

The track does **not** require image rows: any Inkling checkpoint Halo supports is eligible. But the
project's task is Thai *spatial* reasoning over photographs, so image rows are the practical
requirement; a text-only Inkling arm would need a different task and new data/eval inside 26 h.

### 2.2 Does Inkling-2-Small support image rows?

It is a multimodal model: "Thinking Machines' `Inkling2ForConditionalGeneration`
(`thinkingmachines/Inkling-2-Small`, NVFP4 experts; `-MXFP8` …) is a **multimodal MoE**"
([`inkling2.md:3`](../../agent-docs/models/inkling2.md)); the Hub repo is `image-text-to-text` and
ships `processor_config.json` (Hub API, 2026-12-13). But **Halo has never trained it on image rows,
and no page claims it can**:

- The Inkling 2 page has no Images section. Its data-path material covers rollout adapters, memory
  and frozen banks only; the only "vision tower" mention is a LoRA-target warning
  ([`inkling2.md:106`](../../agent-docs/models/inkling2.md)).
- Its only shipped configs are **text** GRPO, exam-QA ([`inkling2.md:85-99`](../../agent-docs/models/inkling2.md)).
  There is no SFT recipe for the release at all (`examples/sft/inkling2/*` is Inkling-2-**Mini**).
- No image-row GPU test covers it: `tests/gpu/trainers/sft/test_sft_vlm_images.py` lists its families
  and **inkling2 is not among them** ([`tests/gpu/trainers/sft/test_sft_vlm_images.py:50-60`](../../tests/gpu/trainers/sft/test_sft_vlm_images.py));
  the EP VLM-composite GPU test covers Qwen3.5-MoE, Gemma 4 and Nemotron-H (omni) and **not**
  Inkling 2 ([`tests/gpu/parallelism/ep/test_ep_vlm_composites.py:31-35`](../../tests/gpu/parallelism/ep/test_ep_vlm_composites.py)).
  The inkling2 composite appears only in the tiny structural VLM roster
  ([`tests/common/tiny_models.py:726`](../../tests/common/tiny_models.py)), which no trainer
  image test uses.
- The image-path evidence in Halo belongs to **Inkling v1**: image-text SFT takes the VLM data path,
  and an image-carrying batch back-propagates into the vision tower — as an EP=2 **tiny-model GPU
  test** ([`agent-docs/models/inkling.md:50-57`](../../agent-docs/models/inkling.md)); even there,
  the real multi-node runs trained text-only data.

**Answer: the model is multimodal, but there is no Halo image-bearing training path for
Inkling-2-Small on any GPU.** On Hopper, therefore, none exists either.

### 2.3 Frozen experts and Blackwell-only expert LoRA

**Correction to the brief's premise:** the frozen-bank dequant kernel on the *trainer* side is not
Blackwell-only — it runs on SM 8.9 or newer, Hopper included
([`agent-docs/optimization/low-precision-moe-kernels.md:165`](../../agent-docs/optimization/low-precision-moe-kernels.md)).
What is Blackwell-only is **serving expert LoRA**: vLLM's tile-padded quantized-expert LoRA path needs
SM100-family Blackwell, and Hopper's Humming path refuses it
([`inkling2.md:138`](../../agent-docs/models/inkling2.md)). That distinction is why the verdict rests
on the missing image path and the missing B300, not on the training kernel.

- The Hub ships no bf16 release, so the release "trains only through **frozen quantized experts**:
  LoRA over the shipped NVFP4/MXFP8 experts under EP ≥ 2" ([`inkling2.md:5`](../../agent-docs/models/inkling2.md)),
  and full fine-tuning of the release is refused ([`inkling2.md:53`](../../agent-docs/models/inkling2.md)).
- **Expert LoRA serving is Blackwell-only.** "On SM100-family Blackwell GPUs, vLLM's quantized
  experts hold their rows tile-padded … **Other quantized expert backends, including Hopper's Humming
  path, refuse expert LoRA**" ([`inkling2.md:138`](../../agent-docs/models/inkling2.md),
  [`agent-docs/infrastructure/rollout-servers.md:856-860`](../../agent-docs/infrastructure/rollout-servers.md)).
  Inkling 2's server tag itself "adds … LoRA on its SM100-family Blackwell NVFP4/MXFP8 experts; other
  expert backends refuse LoRA".
- Every measured Inkling-2-Small trainer footprint and run is on B300. At EP2 a trainer rank holds
  **181.8 GiB allocated before its first step** of a 267.7 GiB B300 — 1.29× an H200's 140.4 GiB
  ([`inkling2.md:127`](../../agent-docs/models/inkling2.md)). The release's documented runs are
  EP4 on B300 ([`human-docs/supported-matrix.md:248`](../../human-docs/supported-matrix.md)) and
  4×B300 / 8×B300 training ([`inkling2.md:183-208`](../../agent-docs/models/inkling2.md)). On one
  8-GPU node, EP4 is rejected by the single-domain rule
  ([`agent-docs/parallelism/expert-parallelism.md:132-145`](../../agent-docs/parallelism/expert-parallelism.md))
  and the only allowed shapes are EP2 (too large) or EP8 (never run; per-rank fit unmeasured). The
  one H200-sized Inkling run in the docs is
  Inkling-2-**Mini** at EP1, text LoRA, 81.5 GiB peak on a 96 GB card
  ([`inkling2.md:167`](../../agent-docs/models/inkling2.md)) — no image rows, and Mini is not the
  release the ft-inkling reference rows name.

The one other eligible checkpoint, Inkling-Small (v1), is worse for this session: 532 GB of bf16
weights, its documented training topology EP16 on **2×8 B300** (16 GPUs), its image-text SFT path
documented but every real multi-node run trained text-only data, and LoRA verified on tiny models
only ([`inkling.md:39,57,63`](../../agent-docs/models/inkling.md)). HF Jobs gives at most 8 GPUs on
one node.

### 2.4 Any image-bearing training path on Hopper?

**No documented one.** The chain that would be needed — render image rows, load the release's NVFP4/
MXFP8 banks, train adapters, serve or evaluate the adapter — has no Hopper instance in the docs: the
trainer's measured memory is from B300, the serving of expert adapters is SM100-only, and the image
data path for this family is untested even on B300.

### 2.5 Cost arithmetic (moot, recorded for completeness)

- Download: **393.5 GB** (Hub API, 25 safetensors shards) — at an illustrative 1 Gbit/s (assumption),
  52.5 min ≈ **$35.0** on 8×H200.
- Training: every measured step is on B300. Examples: environmental GRPO step 11.3–87.9 s on 4×
  B300 for 8 rollouts a round, two of the four GPUs training
  ([`inkling2.md:199-208`](../../agent-docs/models/inkling2.md)) — 300 steps at the worst measured
  87.9 s is already 7.3 h on B300 before rollouts, and the 8×B300 DAPO row's 322 s/step is a
  different shape (32 prompts × 8 samples,
  [`inkling2.md:183`](../../agent-docs/models/inkling2.md)). There is **no H200 rate** to
  extrapolate from.
- So the cost is **unknown and larger than the Nemotron case**, and there is no configuration to
  spend it on. The $0 cap ([`README.md:18`](README.md)) applies.

---

## 3. What this means for the manifest

`competition/submission.yaml` on this branch currently names
`track: "ft-nemotron"` and `extra.model: "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"`
([`competition/submission.yaml:26,166`](../submission.yaml)). If the judged entry stays
`ft-nemotron` with Super VL, this memo says it cannot produce trained weights or an eval inside the
26 h. The alternative the hero runs already exercise is `ft-hf` on `Qwen/Qwen3.5-4B` (an image-
capable VLM whose offline image GRPO is measured end to end,
 [`REAL_IMAGE_POSTTRAIN_EXPERIMENTS.md:108,138`](../REAL_IMAGE_POSTTRAIN_EXPERIMENTS.md)). Changing the
manifest's track/model is a participant decision; this memo only records that the current
`ft-nemotron` naming is not backed by a runnable path on this session's compute.

Also note `run.hardware` may only be `H100 | H200 | B200 | B300 | RTX 6000 PRO`
([`competition/submission.yaml:61`](../submission.yaml)); a B300 result could not be declared from
this session's HF Jobs compute even if the budget existed.

Two competition rules close the obvious workarounds: work that does not run on Halo cannot win, and
an invented or unmeasured number counts as a result that is not real
(official `halo/competition:AGENTS.md:203-204`). Neither track may therefore submit an estimated
image run or borrow another trainer.

## 4. Unknowns (not measured, not invented)

- Super VL generation throughput (rollout cost) — **unknown**; no rate in any Halo page; engines have
  answered only single prompts ([`nemotron-h.md:23,197`](../../agent-docs/models/nemotron-h.md)).
- Super VL step time on H200 — **unknown**; the 25.0 s/step used above is B300-measured × the
  family's H200/B300 LoRA ratio, an assumption, not a measurement.
- HF Jobs download bandwidth, and whether a one-job in-container transformers rollout of a 249 GB
  composite is practical — **unknown** (one container, no server, [`VERIFIED_FACTS.md:49-51`](VERIFIED_FACTS.md)).
- Whether the generic offline-GRPO image path works with the Super VL composite — **unknown**; the
  code does not refuse it, but no run, recipe or test exists.
- Whether Inkling-2-Small fits an 8×H200 node at EP8 — **unknown**; only EP2 memory is measured
  (181.8 GiB, over an H200), and EP4 is rejected on 8 GPUs.
- Whether the HF Jobs `h200x8` node offers the NVLink topology DeepEP needs — not verified here;
  it does not change either verdict.

## 5. Citation note

Paths are repo-relative. `halo/competition:README.md` and `halo/competition:AGENTS.md` are read at
the official branch tip `b9da225f323f6deb8153d9db6b7fc401abca8b73`; line numbers are from
`git show halo/competition:<file>`. Hub sizes and the HF Jobs flavor/pricing table were read live at
13:00–13:01 ICT on 2026-12-13 (`https://huggingface.co/api/models/<repo>?blobs=true`,
`hf jobs hardware`); they are dated facts, not Halo documentation.
