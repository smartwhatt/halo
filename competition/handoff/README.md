# Completed real-image-only checkpoints for handoff

These bundles hold the finished real-image post-training artifacts from the lead's branch. The other
agent's combined-training work can consume them; nothing here integrates the rendered partition, and
this directory is not a competition submission.

Each `<experiment>/manifest.json` is the authority for that checkpoint: exact adapter and merged
paths on the shared `halo-runs` volume, sha256 values, base model revision, data and reward configs,
rollout policy stamps, GPU configuration, wall clock, throughput, evaluation metrics and estimated
cost. The adjacent `val_metrics.json` / `test_metrics.json` files are the raw evaluation outputs.

| Bundle | What it is | Checkpoint revision | Val strict | Val format | Val Thai | Role |
| --- | --- | --- | --- | --- | --- | --- |
| `sft-c-mixed` | Mixed real-image + Thai-text SFT | `sft-c-mixed-step490` | 45.4% | 50.4% | 22.0% | Best strict-accuracy warm start; not format-safe |
| `sft-b-thai` | Thai-reasoning-only SFT | `sft-b-thai-step133` | 8.6% | 64.2% | 60.0% | Negative control only |
| `rl-a-direct` | Offline GRPO from the untouched base | `rl-a-direct-step475` | 35.2% | 96.4% | 96.4% | Compliant policy baseline; answers yes/no-phrased direction questions literally |
| `rl-c-mixed` | Offline GRPO after mixed SFT, first-batch mixed reward | `rl-c-mixed-step475` | 29.4% | 85.2% | 95.8% | **Not recommended**: the mixed reward caused the accuracy regression; see the diagnosis |
| `r2-rl-c-correctness-only` | Offline GRPO after mixed SFT, correctness-only reward | `r2-rl-c-correctness-only-step475` | 72.8% | 84.0% | 11.8% | Accuracy recovery control; reasoning stays English |
| `r2-r1b-correctness-sys` | Correctness-only reward plus the evaluation system turn, lr 1e-6 | `r2-r1b-correctness-sys-step475` | 74.0% | 86.0% | 10.2% | Ablation: system-turn parity alone adds a little accuracy |
| `r2-r2-gated-aux-sys` | Correctness plus correctness-gated auxiliary terms, system-turn rows, lr 1e-6 | `r2-r2-gated-aux-sys-step475` | **78.8%** | **92.0%** | **44.6%** | **Recommended recipe and checkpoint**: best strict accuracy, format and partial Thai reasoning |
| `r2-r4-base-correctness-sys` | Correctness-only reward from the untouched base, system-turn rows | `r2-r4-base-correctness-sys-step475` | 34.8% | 95.8% | 97.9% | Base-init control: Thai-reasoning strong, benchmark convention not learned |

A one-page visual of the first four arms is at `competition/figures/real-image-results.png`. The
accuracy-regression diagnosis, its evidence and the corrected recipe are in
`competition/handoff/REAL_IMAGE_RL_DIAGNOSIS.md`, with the machine-readable tables in
`competition/handoff/rl-regression-diagnosis.json` and the four-run comparison in
`competition/handoff/r2-reward-shape-ablation.json`.

**Recommended handoff:** `competition/handoff/r2-r2-gated-aux/manifest.json` (strict 78.8% validation,
81.2% held-out test, 92%/90.6% format compliance, 46.9%/42.6% Thai reasoning consistency). Use the
correctness-gated auxiliary reward; never the ungated first-batch mixed reward.

Phase-2 compute: ten GPU stages, 2.46 wall-clock GPU-hours, about $10.56 estimated. Four GRPO runs
cost $1.93-2.47 each and six evaluations $0.25-0.33 each, all on one H100 per stage; RL training peaked
at 12.7 GB and vLLM evaluation at 73.6 GB. The full per-stage table is in
`${HALO_DATA_ROOT}/r2/runs/r2_cost_summary.json`.

The phase-2 rows start from the mixed SFT checkpoint and the `r2-r4` row starts from the base; every
row starts from `Qwen/Qwen3.5-4B` revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, train with
Halo 1.3.1 (LoRA r32/alpha64 on the text tower, frozen vision tower), and were generated from the
frozen dataset revision `0262f5c14eed9ffda4d4656513187aa7a73d41f9` (`real-v1.0.0`).

## Consuming a checkpoint

Merge the adapter into the base weights before serving, or keep the adapter beside the base for
training; both paths are in the manifest.

```bash
# merge for vLLM or evaluation
python /workspace/scripts/after_training/merge_peft_adapters.py \
    --adapter_dir ${HALO_DATA_ROOT}/checkpoints/sft-c-mixed/sft/checkpoint-490 \
    --output_dir ${HALO_DATA_ROOT}/r2/checkpoints/merged/sft-c-mixed \
    --streaming
```

The merged directories already on the volume also work as a warm start: point Halo's
`model_name_or_path` at `checkpoints/<experiment>/merged` and keep PEFT enabled to add a new adapter.
Phase-2 checkpoints live under `${HALO_DATA_ROOT}/r2/checkpoints/<experiment>/`; the recommended one is
`r2-r2-gated-aux-sys`.

## Reproducing the comparison numbers

Use the frozen evaluation sets, not the freshly rebuilt ones. Their paths and sha256 values are in
each manifest under `evaluation.fixed_sets`:

- `val500`: 500 rows, the fixed comparison set of every checkpoint in the first batch.
- `test500`: 500 rows from the held-out test split, fixed before any evaluation.

Decoding is greedy with seed 0, 1024 new tokens, the native thinking mode and the
`eval_system_th/1` system prompt. `scripts/evaluate.py` in the synced code tree reproduces one row per
question, including the image-free control.

## Notes for the combined run

- Cached rollouts are policy-stamped: `rollouts/rollout-sft-c-pool500/` came from the SFT-C step-490
  policy and `rollouts/rollout-base-pool1500/` from the base model. Do not score them as if a different
  policy produced them; regenerate rollouts when the policy changes.
- The reward files are identified by sha256 in the manifests. The first-batch mixed reward is
  `configs/rl/rewards.yaml` and must not be reused; the recommended reward is
  `configs/rl/rewards_gated_auxiliary.yaml` (correctness 1.0 plus 0.05 each for format, Thai reasoning
  and Thai final answer, all paid only on a correct answer); the correctness-only control is
  `configs/rl/rewards_correctness_only.yaml`.
- Offline-GRPO rows can carry the evaluation system turn (`system_prompt=` on
  `build_offline_grpo_rows`); the recommended dataset is
  `${HALO_DATA_ROOT}/r2/data/rl/offline_grpo/train_sys_gated_aux.jsonl`.
- Every run in these bundles used the Modal app `thai-spatial-posttrain`. Phase-2 work uses
  `thai-spatial-posttrain-r2` with everything writable under `${HALO_DATA_ROOT}/r2`, so new runs never write
  into these paths.
