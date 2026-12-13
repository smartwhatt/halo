# Reproduction — ft-hf fallback (Qwen3.5-4B offline image GRPO)

The one-command reproduction runs **inside the public Halo image** on one GPU: transformers generates one
greedy completion per question with the model's own processor and chat template, then the repository's own
evaluators score the predictions. There is no Docker-in-Docker, no vLLM sidecar server and no weight sync.

**Status:** the chain's three steps were executed end to end on the Halo 1.3.1 H200 image in one HF Jobs job
(`6b1e701c83f78225c4a2675d`, 5,231 s running, `LIMIT=800 REPEATS=3 SEEDS=0,1,2 BATCH_SIZE=32`): the measured
result is base 0.44875 -> checkpoint 0.59625 strict on the combined evaluator, three byte-identical passes per
side. That command is `finetune.eval_command`; `run.command` is a shorter 40-row, one-pass check measured at
261 s running (job `6b1ea25d83f78225c4a2a5b1`, `run.minutes` 5). The model, dataset and eval documents are
still private, so an organizer rerun needs the publication step in `open_questions.md`. It reuses the
reproduction tooling the repro agent owns under `competition/hero-20261213/repro/` (branch `hero/repro`),
which must be merged into the branch that is handed in.

Facts fixed by the package:

| Fact | Value |
| --- | --- |
| Track | `ft-hf` |
| Base model | `Qwen/Qwen3.5-4B` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (Apache-2.0) |
| Trained checkpoint | `SmartWhatt/thai-spatial-4b-rl-combined` @ `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511` — merged BF16 step 1100 plus `adapter/` |
| Training corpus | `SmartWhatt/thai-spatial-unified` @ `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (tag `v1.1.0`), export `combined-v11/rl/offline_grpo/train_base_gated.jsonl` (1,228 groups) |
| Dataset facts | 65,843 images, 130,338 QA (train 114,927 / val 7,772 / test 7,639), 50,000 rendered scenes, 36 quarantined, 47 files, 16.30 GB; 17,239 repaired questions, 113,099 untouched (`metadata/manifest.json` at the pinned revision; `metadata/publication.json` is stale and describes v1.0.0) |
| Dataset sources | real `SmartWhatt/thai-spatial-real-frozen` @ `0262f5c14eed9ffda4d4656513187aa7a73d41f9`, rendered `Gal1leo2425/Thai-Spatial-3D` @ `c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4` |
| Evaluation documents | `clean_combined_val` (the result block's set) and `clean_combined_test` (sealed), 800 questions each: 400 real + 400 rendered |
| Prompt | `combined_system_th/2` (`projects/thai_spatial/configs/eval/combined.yaml`; the same text the training rows carry) |
| Decoding | greedy: `do_sample=False` / temperature 0.0, max 1,024 new tokens, seed 0 |
| Training call | Modal call `fc-01M9NXH38M37TW4WPQFYA555JV`, 1,166 steps, 4,047 s, peak 10,942 MiB, one H100 |
| Halo release | 1.3.1; `base_commit` is `f46dfdbb0bd1217101ed308fd449485d0602d01e`, the competition-branch commit that moved the branch to 1.3.1 |
| Image | `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (or `blackwell-1.3.1` on a Blackwell host) |

## 1. Artifact revisions

```bash
# Base model (public)
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir /tmp/ft-hf/base

# Trained checkpoint (private today; must be public for the judges)
hf download SmartWhatt/thai-spatial-4b-rl-combined \
    --revision cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511 --local-dir /tmp/ft-hf/model

# Training dataset (private today; 16.3 GB)
hf download SmartWhatt/thai-spatial-unified \
    --repo-type dataset --revision 6c696f3c3265b225f703a565cf9c71a3e2cdf5d5 --local-dir /tmp/ft-hf/dataset
```

`reproduce.sh` does these downloads itself through `competition/hero-20261213/repro/fetch_inputs.py`
(`--with-base` fetches the public base policy too). The checkpoint's integrity record is
`competition/handoff/combined-corrected/verification.json` (all 14 merged files hash-matched) and its
`publication.json` (20 remote files, private visibility re-queried, all sizes matched). Merged-file
identities: `config.json` `ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670`, index
`a493d125a8e8d3e99cef5f8a04d3584016028c5bf6f07101a6d2847db01afb6a`, shards 4,999,096,432 and
4,320,731,720 bytes; adapter sha256
`a4c2ee9437cf9b70baa11430ce5d35fd834f274ed9fe5fddbf6c8fc5e18b378d`.

## 2. The one command (`run.command`)

```bash
# inside the public Halo 1.3.1 image, repo mounted at /workspace, one GPU
bash competition/hero-20261213/submissions/ft-hf/reproduce.sh
```

Parameters (environment): `LIMIT` (rows per side, default 200; `LIMIT=800` is the full set the result block
was measured on), `REPEATS` (passes per side, default 1), `SEEDS` (comma-separated per-pass seeds, e.g.
`0,1,2`; empty repeats one seed), `BATCH_SIZE` (default 16), `WORK` (output root, default
`/tmp/ft-hf-repro`), `CONFIG` (default `projects/thai_spatial/configs/eval/combined.yaml`). The declared
`run.command` pins `LIMIT=800 REPEATS=3 SEEDS=0,1,2 BATCH_SIZE=32`. Outputs stay under `$WORK`, outside the
checkout; nothing is uploaded and no token is needed once the artifacts are public.
`fetch_inputs.py` downloads the real-photo shards and the two rendered shards the clean selection's rendered
rows live in, so `LIMIT=800` needs no extra fetch.

The steps it runs, all in-process (no Docker, no server):

```bash
# 2a. Pinned inputs: checkpoint, base policy, the dataset's QA tables and the image shards it needs.
python competition/hero-20261213/repro/fetch_inputs.py --work-dir "$WORK" --with-base

# 2b. Rebuild the frozen clean-validation document the combined arm scored. The clean selection is
#     deterministic (per-source 400, seed 42, val split), so rerunning this reproduces the document and
#     its selection hash from dataset revision 6c696f3c.
python competition/hero-20261213/repro/build_clean_val.py \
    --qa-dir "$WORK/dataset/qa" --out-dir "$WORK/clean"

# 2c. Generate and score both sides. One transformers process: the model's AutoProcessor and native chat
#     template, one greedy completion per question (max 1,024 new tokens), then the two project evaluators
#     on the same predictions — scripts.evaluate (native metrics) and scripts.evaluate_combined (the
#     combined manifest's symbolic accuracy), and the paired base-vs-checkpoint delta.
python competition/hero-20261213/repro/repeat_job.py \
    --clean-doc "$WORK/clean/clean_combined_val.json" \
    --image-dir "$WORK/dataset/images" \
    --trained-dir "$WORK/model" --base-dir "$WORK/base" \
    --out-dir "$WORK/out" \
    --config projects/thai_spatial/configs/eval/combined.yaml \
    --limit "$LIMIT" --repeats "$REPEATS" --seeds "$SEEDS" --batch-size "$BATCH_SIZE" \
    --deadline-minutes "${DEADLINE_MINUTES:-90}" --no-upload
```

`reproduce.sh eval` runs `smoke_job.py` instead — the same generation and scoring for one model
(`MODEL_DIR` picks the weights; it records the published checkpoint's identity, so scoring the base model
needs the repro agent's identity parameter, or read the base row from the paired run's `repeat_result.json`).
The paired run holds both 4B checkpoints in bf16 at once, roughly 40 GB of GPU memory on top of the
activations.

The row count is a parameter because 800 generations per side are not a few-minute run. The reported result
block is the 800-question frozen evaluation; the command measures a deterministic prefix of the same
document (`LIMIT` rows, in document order) and its paired delta, so a short run reproduces the comparison
at lower precision, not the exact 800-row fraction.

## 3. Rebuild the checkpoint (GPU, ~68 min on one H100)

`competition/hero-20261213/submissions/ft-hf/training-runtime.yaml` reconstructs the run's runtime YAML from
the record — it is **not** the original file (that was never committed; see validation.md G4). Its `dataset`
and `output_dir` are the run's private Modal-volume paths; repoint them at a local download before running.

```bash
# The run's training command, against the reconstructed config.
python scripts/training/grpo/offline.py competition/hero-20261213/submissions/ft-hf/training-runtime.yaml
#   The file carries the corrected run's values: dataset train_base_gated.jsonl, output_dir
#   gated-75-25-grpo, max_completion_length 768, learning_rate 1.0e-06, LoRA r32/alpha 64, one epoch.
#   The reward config configs/rl/rewards_gated_auxiliary.yaml was applied when the GRPO rows were scored,
#   not read by the trainer (Halo's OfflineGRPOConfig has no reward key).
#   The training seed is not recorded in the handoff; only the evaluation seed (0) is measured.
# Merge the adapter into the base weights for serving:
python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir /tmp/ft-hf/checkpoints/gated-75-25-grpo/checkpoint-1100 \
    --output_dir /tmp/ft-hf/checkpoints/merged-step1100 --streaming
```

The trainer entry script and every config key this recipe uses exist at `base_commit`
(`scripts/training/grpo/offline.py`, and the 44 keys are either declared in `halo/configs` or used by a
base-release example config; validation.md G1 has the check). The training call, step count, wall clock,
peak memory and GPU type are in `competition/handoff/combined-corrected/manifest.json` (`training`,
`rollouts`, `reward`); per-stage durations and costs are in `run_ledger.json`.

## 4. What the reported numbers mean

Canonical source: `competition/handoff/combined-corrected/evaluation_metrics.json` and its sibling metrics
files. `competition/COMBINED_UNIFIED_EXPERIMENTS.md` is the narrative record; its prose values are not used
in the manifest.

- **Result block — combined paired harness, repeated in-image measurement** (job `6b1e701c83f78225c4a2675d`,
  `diagnosis/eval/repeat_eval.json`): three seed-labelled passes per side (0,1,2) on the identical 800 items,
  byte-identical completions. Clean validation base 0.44875 → checkpoint 0.59625 (+0.1475; 142
  checkpoint-only vs 24 base-only; McNemar chi2 82.46). The **original canonical Modal single run** — a
  different generation stack — measured clean validation 0.455 → 0.615 (+0.160; 149/21), clean test
  0.4225 → 0.5713 (146/27) and legacy test 0.2825 → 0.39; those values are in `notes` as the original run,
  not the repeat measurement.
- **Frozen native evaluation** (each model scored by `scripts/evaluate.py`; `clean_val_control` and
  `clean_test` in `evaluation_metrics.json`, mirrored by `clean_val_metrics.json` /
  `clean_test_metrics.json`): checkpoint clean validation 0.620 strict / 0.650 lenient / 0.98875
  compliance / 1.000 Thai reasoning (496/800); sealed clean test 0.59125 / 0.62125 / 0.9875 / 1.000
  (473/800). No base-model native record is shipped, so these are reported as single-model scores and never
  as a paired delta.
- **Image-free control** (`baselines` of `clean_val_metrics.json`, `image_free_control` of
  `evaluation_metrics.json`): 0.000 strict / 0.319 lenient without images against 0.620 / 0.650 with
  images on clean validation — the accuracy depends on the image.
- **Repeats:** `result.repeats` is 3 — three independent generation-and-scoring passes per side (eval seeds
  0,1,2) in one job on the full 800 rows; greedy decoding makes them byte-identical, so every per-metric
  spread is 0.0. See `competition/hero-20261213/diagnosis/eval/REPEAT_EVAL.md` for the rule reading, the
  exact commands, the per-repeat table and the paired statistics.
- **Runtime:** `run.minutes` is 5 (261 s running, 265 s including scheduling) for the declared short
  `LIMIT=40 REPEATS=1` pipeline check in job `6b1ea25d83f78225c4a2a5b1`, including both model downloads
  and the frozen-set rebuild. The full result command (`finetune.eval_command`, `LIMIT=800 REPEATS=3`)
  took 5,231 s (88 minutes) in job `6b1e701c83f78225c4a2675d`.

## 5. Records this file transcribes, and what it depends on

- `competition/handoff/combined-corrected/` — `manifest.json` (training, rollout, reward, dataset),
  `clean_val_metrics.json`, `clean_test_metrics.json`, `evaluation_metrics.json` (decoding, prompt version,
  paired comparison, image-free control), `publication.json`, `verification.json`, `run_ledger.json`.
- `competition/COMBINED_UNIFIED_EXPERIMENTS.md` — the narrative record, stages and limitations.
- `competition/hero-20261213/submissions/ft-hf/training-runtime.yaml` — the reconstructed training config
  (see §3 and validation.md G4).
- `competition/hero-20261213/repro/` — the reproduction tooling this command drives (`fetch_inputs.py`,
  `build_clean_val.py`, `repeat_job.py`, `smoke_job.py`, `repro_common.py`), owned by the repro agent and
  developed on branch `hero/repro`; the lead has confirmed it will be merged into the handed-in branch,
  and `run.command` will not work until it is.
- `competition/hero-20261213/submissions/ft-hf/dataset-card.md` — the dataset card draft with the licence
  math and the two publishable options.
- `projects/thai_spatial/scripts/{evaluate,evaluate_combined}.py` and `projects/thai_spatial/configs/eval/combined.yaml`
  — the evaluators and the prompt/decoding policy the command uses.
