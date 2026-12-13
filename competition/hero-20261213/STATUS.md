# Hero-run status

Generated 2026-12-13T16:47:19+07:00 from 6 track ledgers.

| Track | Model | Stage | Spent / cap | Jobs | Checkpoint | Evaluation | Blocker |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| ft-gemma | google/gemma-4-E4B-it | stopped-negative | $11.66 / $18.00 | 6 | — | negative-both-rounds | negative result: two bounded offline-GRPO rounds from the untouched E4B did not beat the base on the 200-row clean validation; 585-446 of 600-800 prompt groups carry no reward variance at 8 samples, so this 75/25 pool gives too little GRPO signal at this budget |
| ft-mistral | mistralai/Ministral-3-8B-Instruct-2512-BF16 | negative-result | $7.20 / $35.00 | 11 | — | negative | image offline GRPO degrades the base at this budget: 304 LoRA r32 steps at LR 1e-6 on 320 groups drop strict accuracy 0.44 -> 0.255 on the fixed 200-row mixed validation contract |
| ft-meta | meta-models/Muse-Glimmer-30B | complete-no-publish | $10.05 / $25.00 | 6 | — | complete | No publishable checkpoint: the bounded round (150 prompts x 8 samples, 296 Halo offline-GRPO steps, LoRA r16, LR 1e-6, gated strict reward) trained cleanly but did not beat the untouched base on strict validation accuracy (0.325 vs 0.330 on 200 clean-val rows, within noise). The gate mechanics all pass; the remaining gap is policy quality, and a second round would need a cold-start SFT or a larger/less noisy round than the remaining budget and the 18:30 hard stop allow. |
| ft-nemotron | nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 | desk-study-complete | $0.00 / $0.00 | 0 | — | not-run | No image-bearing training path for either partner model fits the only reachable compute (HF Jobs H200, no B200/B300): Super VL needs B300-class memory and has no image-GRPO recipe; Inkling-2-Small has no image path at all and its frozen-expert LoRA stack is documented only on B300 with Blackwell-only expert-LoRA serving. |
| ft-hf | Qwen/Qwen3.5-4B | published | $17.14 / $50.00 | 5 | SmartWhatt/thai-spatial-qwen-hero@234ea218 | measured | — |
| repro | SmartWhatt/thai-spatial-4b-rl-combined | complete | $3.31 / $8.00 | 7 | — | complete | the model repository SmartWhatt/thai-spatial-4b-rl-combined and the eval data (dataset 6c696f3c, 800 clean-validation rows + images) are private, so a token-free organizer rerun cannot read them; publish both, or publish a dedicated public eval bundle, before the cutoff |

Recorded spend across ledgers: **$49.36**.

## Jobs

### ft-gemma

- `6b1e351a83f78225c4a22d9e` — feasibility probe: E4B load + native processor + Thai image generate + LoRA image backward through Halo's loader — **completed**, 88s, $0.12
- `6b1e376acc12545d65664bce` — trainer gate attempt 1: failed in the batched Gemma4Processor call (needs nested per-prompt images) — **failed**, 111s, $0.15
- `6b1e3869cc12545d65664c5a` — TRAINER GATE PASS: Halo offline-GRPO 3 steps, E4B LoRA r32/a64, 16 Thai image prompts x8 rollouts (377 tok/s grouped), adapter reloaded identically, eval 0.75 on 4 held-out rows — **completed**, 264s, $0.37
- `6b1e39bbcc12545d65664caf` — bounded round 1: 300 contracted + 300 extension prompts, 4800 completions, 154 variance groups, 146 Halo optimizer steps, LoRA r32/a64 LR 1e-6; paired eval on 200 clean-val rows — **error**, 3537s, $4.91
- `6b1e47a1cc12545d656651a0` — bounded round 2: 900 prompts fixed (no early stop), target >=200 variance groups (>=200 optimizer steps), 8 samples T=1.0 max 768 seed 42, gated reward, Halo offline-GRPO LoRA r32/a64 LR 1e-6, base vs trained on 200 clean-val rows, publish only if trained beats base — **canceled**, 1264s, $1.76
- `6b1e4c7883f78225c4a239e8` — authorized bounded retry: 800 prompts (signal-scaled; 400-600 variance groups unreachable inside the 55-min rollout cap, taking what fits), 8 samples T=1.0 max 768 seed 42, gated reward, LoRA r32/a64 LR 5e-7, 1 epoch, checkpoints every 50 steps; adapter+processor+metrics uploaded immediately after training; checkpoint selection on 200 clean-val rows; publish only if selected checkpoint beats base — **completed**, 3134s, $4.35

### ft-mistral

- `6b1e35c3cc12545d65664b28` — gate attempt 1 — **failed-driver-bug**, 170s, $0.24
- `6b1e369acc12545d65664b7a` — gate attempt 2 — **failed-gate**, 167s, $0.23
- `6b1e37a683f78225c4a22ef5` — gate attempt 3 — **failed-gate**, 104s, $0.14
- `6b1e38b783f78225c4a22fa9` — gate attempt 4: ten checks — **passed**, 281s, $0.39
- `6b1e3a1f83f78225c4a23040` — hero smoke attempt 1 — **scheduling-failed-no-gpu-cost**, 0s, $0.00
- `6b1e3aa1cc12545d65664cf3` — hero smoke attempt 2 — **scheduling-failed-no-gpu-cost**, 0s, $0.00
- `6b1e3b7acc12545d65664d22` — hero run 320 prompts v1 — **failed-oom**, 135s, $0.19
- `6b1e3cb383f78225c4a2319a` — 24-prompt memory smoke with clamped images — **failed-import**, 427s, $0.59
- `6b1e3ec2cc12545d65664e8e` — 16-prompt end-to-end smoke (no publication) — **passed**, 341s, $0.47
- `6b1e4025cc12545d65664f20` — HERO RUN: 320 prompts x 8 rollouts, Halo offline GRPO LoRA r32 LR 1e-6, 304 optimizer steps — **completed-negative**, 2610s, $3.62
- `6b1e4b25cc12545d65665302` — fair mixed-manifest evaluation of the backed-up adapter (no training) — **completed-negative**, 949s, $1.32

### ft-meta

- `6b1e35ff83f78225c4a22e0e` — gate attempt 1: stopped at the eval-selection assertion before any model load — **failed-fast**, 150s, $0.21
- `6b1e3669cc12545d65664b6d` — gate attempt 2: reward determinism OK, native to=self/to=user format present, Halo refused max_pixels for MuseGlimmerImageProcessor — **failed-guard**, 285s, $0.40
- `6b1e37eccc12545d65664c2d` — gate attempt 3: batched rollouts 408 tok/s, 2 steps + adapter save confirmed; stopped by the gate's quoted-grad-norm regex — **failed-harness-regex**, 225s, $0.31
- `6b1e395783f78225c4a22ff4` — gate attempt 4: PASSED mechanics — reward diagnosis on 64 turns (legacy 0.000, strict 0.234, semantic 0.3125, lenient 0.516), 2 optimizer steps with finite grad norms 0.1748/0.1104, adapter checkpoint-2 saved and reloaded, 8-row base-vs-trained 0.75 -> 0.875 strict; exited nonzero only in the throughput-report stage's stats-copy ordering — **passed-mechanics**, 420s, $0.58
- `6b1e3b3083f78225c4a23084` — hero round v1: 150 prompts x 8 samples, 1200 completions, 296 optimizer steps. TRAINING SUCCEEDED (296/296, 852 s, loss -0.009829, finite grad norms) and checkpoint-296 was saved, but the job's own grad-norm regex missed the quoted log values and aborted before the adapter backup and trained evaluation; the checkpoint was ephemeral. Base evaluation on the 200-row clean validation set: strict 0.33 (real 0.28 / rendered 0.38), lenient 0.495, format 0.61, Thai reasoning 0.08 — **failed-harness-regex-after-success**, 2580s, $3.58
- `6b1e469fcc12545d65665141` — hero round v2: identical round configuration, fixed grad-norm check (non-fatal), adapter backed up to the private hfjobs dataset immediately after training, base-vs-trained evaluation on the 200-row selection, private publication only on a strict-accuracy win — **completed**, 3580s, $4.97

### ft-hf

- `6b1e3600cc12545d65664b35` — smoke v1: 4 prompts x8 rollouts, Halo 2-step gate — **failed**, 247s, $0.34
- `6b1e377283f78225c4a22eba` — smoke v2: full frozen sets, 32 prompts x8 batched rollouts, 2 Halo steps, adapter reload + 8-row eval — **completed**, 1147s, $1.59
- `6b1e3c5583f78225c4a23126` — round attempt 1: 500 prompts (375 rendered/125 real) x8 fresh rollouts from cd93beb6, gated reward, variance groups, LoRA continuation — **failed**, 2705s, $3.76
- `6b1e481ccc12545d656651c1` — round: rerun after the fixture-upload fix; 500 prompts (375 rendered/125 real) x8 fresh rollouts from cd93beb6, gated reward, variance groups, LoRA r32/a64 LR 1e-6 cosine, 3 passes over the variance groups, checkpoints every 100, clean_combined_val selection — **completed**, 5207s, $7.23
- `6b1e5cd483f78225c4a24761` — select + publish: choose between rank1-step-0200 and rank2-step-0537 on the full 800-row clean_combined_val against the base predictions, run the sealed clean_combined_test once, upload the private adapter + processor + metrics to SmartWhatt/thai-spatial-qwen-hero, verify reload and one image inference from the uploaded files — **completed**, 3035s, $4.21

### repro

- `6b1e366b83f78225c4a22e55` — 40-row smoke attempt 1: generated and scored, crashed in the optional combined cross-check (metrics key) — **error**, 136.4s, $0.19
- `6b1e375acc12545d65664bcc` — 40-row smoke: strict 0.70 (28/40), lenient 0.725, compliance 1.0 recorded and uploaded; 800-row stage failed on rendered native record ids — **error**, 151.6s, $0.21
- `6b1e3864cc12545d65664c56` — full 800-row pass attempt: measured per-batch cost put 800 rows past the 20-minute job cap; cancelled before timeout — **cancelled**, 220s, $0.31
- `6b1e3954cc12545d65664c9d` — paired clean pass, 100-row real-photo prefix: trained strict 0.680 vs base 0.510 (delta +0.170; trained-only 21, base-only 4) — **completed**, 666.7s, $0.93
- `6b1e3bf983f78225c4a230fd` — mixed 40-row rerun (stride 20): printed halo=1.3.1 torch=2.11.0+cu130 transformers=5.26.0, then cancelled to run the repeats — **cancelled**, 100s, $0.14
- `6b1e3c6d83f78225c4a23143` — trained checkpoint: 100-row passes 2 and 3; strict 0.680 both, completions byte-identical — **completed**, 397.5s, $0.55
- `6b1e3c6e83f78225c4a23147` — base policy: 100-row passes 2 and 3; strict 0.510 both, completions byte-identical — **completed**, 706.6s, $0.98
