# Real-image RL accuracy regression cause and fix

The first batch's mixed-reward offline GRPO moved strict validation accuracy from 45.4% (mixed SFT) to
29.4% while raising format compliance to 85.2% and Thai reasoning consistency to 95.8%. The strict
accuracy regression is real for the metric, but it is not a loss of spatial reasoning: the RL policy
lost the benchmark's answer convention and was pushed toward conforming wrong answers by the
auxiliary reward. A correctness-only reward fixes it: 72.8% strict accuracy on the same fixed set.

All numbers below were recomputed from the stored artifacts on the `halo-runs` volume; no new inference
was needed for the diagnosis.

## 1. The metric mixes two different skills

The fixed validation set has 397 direction questions. 214 of them, 53.9%, are phrased as yes/no
questions while the gold answer is still a direction surface: for "มือข้างนี้อยู่ทางด้านขวาของเสื้อตัวนี้หรือไม่?"
the gold is "ด้านขวา". The held-out test sample is similar, with 260 of 460 direction questions
phrased that way, 56.5%.

That split separates two behaviours:

| Fixed validation set (500 questions) | Strict all | Yes/no-phrased direction (214) | Well-posed direction (183) | Semantic rescore |
| --- | --- | --- | --- | --- |
| Untouched base | 31.0% | 2.8% | 63.9% | 61.0% |
| Mixed SFT (C) | 45.4% | 64.5% | 41.0% | 45.4% |
| Mixed-reward RL (C+RL) | 29.4% | 2.8% | 59.0% | 57.6% |
| Direct RL from base (A) | 35.2% | 3.7% | 72.1% | 67.8% |

| Held-out test sample (500 questions) | Strict all | Yes/no-phrased direction (260) | Well-posed direction (200) | Semantic rescore |
| --- | --- | --- | --- | --- |
| Untouched base | 23.8% | 2.7% | 51.0% | 58.2% |
| Mixed SFT (C) | 49.8% | 64.6% | 36.5% | 50.0% |
| Direct RL from base (A) | 30.2% | 3.9% | 65.5% | 69.2% |

Reading it: mixed SFT learned the annotation convention but is worse at reading the actual relation on
well-posed questions, scoring 41.0% against the base's 63.9%. RL kept or improved the relation ability and dropped the
convention. The semantic rescore script (`scripts/rescore_answers.py`) reads a "ใช่" on a yes/no-phrased
question as asserting the asked relation; it gives the literal-reading view separately and does not
replace the strict metric. A direction-word answer stays the only strict-valid surface.

## 2. The mixed reward put positive gradient on wrong answers

The cached SFT-C rollouts, 500 prompts with eight completions each, were replayed under counterfactual rewards with
the same rank-based `quantile_norm` advantage Halo used:

| Reward variant | Positive advantage mass on incorrect completions | Max advantage an incorrect completion receives |
| --- | --- | --- |
| Mixed reward as trained (1.0 correctness + 0.1 format + 0.1 Thai reasoning + 0.1 Thai final) | **16.2%** | 1.53 |
| Correctness only (R1) | 0% | 0 |
| Correctness + gated auxiliary 0.05 each (R2) | 0% | 0 |

Two mechanisms compound inside a group:

- An incorrect but well-formed Thai completion scores up to 0.2308 of the maximum, so it outranks the
  empty and poorly formatted wrong completions. `quantile_norm` maps ranks, not values, so roughly two
  of the seven wrong completions in a typical group receive positive advantage and their tokens are
  pushed up. The form breakdown of that positive mass is 107.0 on completions with no answer block,
  82.8 on wrong direction answers and 37.6 on other wrong answers.
- An answer-free completion with Thai reasoning still earns the reasoning-language term, so the policy
  can be rewarded for writing Thai reasoning and no answer at all. This produces the "ใช่" attractor the
  first batch produced: a one-token compliant Thai answer to a yes/no-phrased direction question is cheap,
  well formatted, Thai, and wrong, which is the shape the auxiliary terms score.

The 26 all-wrong groups, 5.2% of the pool, contribute style-only gradient: their rewards differ only
through the auxiliary terms.

## 3. Secondary contributor, the missing system instruction

The rollouts and every evaluation send the `eval_system_th/1` system prompt, sha256 `6d9fc1e0…`. The
offline-GRPO rows built in the first batch carried only the user turn. The row exporter now accepts the
same instruction as one leading system turn through `system_prompt` on `build_offline_grpo_rows`, and
the two runs below test it: `r2-r1b-correctness-sys` with correctness only and lr 1e-6, and
`r2-r2-gated-aux-sys` with the gated auxiliary reward and lr 1e-6.

## 4. The fix that works, correctness only

`r2-rl-c-correctness-only` starts from the mixed-SFT merged checkpoint, keeps the same 500-prompt pool,
the same cached SFT-C rollouts and the same optimizer budget, and changes only the reward to
deterministic correctness (`configs/rl/rewards_correctness_only.yaml`):

| Checkpoint | Strict all | Yes/no-phrased direction | Well-posed direction | Compliance | Thai reasoning |
| --- | --- | --- | --- | --- | --- |
| Mixed SFT (starting point) | 45.4% | 64.5% | 41.0% | 50.4% | 22.0% |
| Mixed reward RL (previous result) | 29.4% | 2.8% | 59.0% | 85.2% | 95.8% |
| **Correctness-only RL (new)** | **72.8%** | **87.9%** | **81.4%** | 84.0% | 11.8% |

The checkpoint improves every strict slice, keeps the convention, and also improves the convention-free
well-posed subset by 40.4 pp over mixed SFT. The trade-off moved to Thai reasoning: the correctness-only
reward reinforced the SFT-C policy's English reasoning, leaving 11.8% Thai consistency. The gap is a
language choice, not an accuracy cost, and the goal's success criterion is spatial accuracy.

## 5. Implementation shipped with this diagnosis

| Change | Where |
| --- | --- |
| Question-aware semantic matcher (direction phrase, yes/no entailment, label prefix, never the reasoning body) | `thai_spatial/rewards/answer_matching.py` |
| `RewardConfig.answer_matching` (`strict` default) and `RewardConfig.gate_auxiliary_on_correct` | `thai_spatial/rewards/components.py`, `composite.py` |
| Optional leading system turn on offline-GRPO rows | `thai_spatial/data/export/halo_offline_grpo.py`, `thai_spatial/data/ingest/posttrain_sets.py` |
| Revised-metrics rescoring without new inference | `scripts/rescore_answers.py` |
| Correctness-gated auxiliary reward (R2) and semantic control configs | `configs/rl/rewards_gated_auxiliary.yaml`, `configs/rl/rewards_correctness_only_semantic.yaml` |
| Adversarial unit tests (phrases, negation, ambiguity, yes/no entailment, prompt parity, config policies) | `tests/test_answer_matching.py`, `tests/test_export_halo.py` |

Commands:

```bash
# re-score an existing evaluation under the semantic policy (CPU)
python -m scripts.rescore_answers --qa eval/val500/qa.jsonl \
    --predictions evaluation/<run>/seed0/predictions.jsonl --split val \
    --output-dir evaluation/<run>/seed0/revised --original-metrics evaluation/<run>/seed0/metrics.json

# build correctness-only GRPO rows under the evaluation system prompt
python -c "from thai_spatial.data.export.halo_offline_grpo import build_offline_grpo_rows, ..."  # see the run manifest

# score cached rollouts under a reward config, then train
python -m scripts.score_completions --qa ... --completions ... --config configs/rl/rewards_correctness_only.yaml ...
python /workspace/scripts/training/grpo/offline.py <runtime config>
```

## 6. Final comparison and recommendation

All four phase-2 runs share the pool, the cached SFT-C rollouts, LoRA r32/α64 and one epoch of 475
optimizer steps; only the reward shape, the initialisation or the system turn differs.

| Run | Init | Reward | System turn | lr | Val strict | Test strict | Val format | Val Thai |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base | — | — | — | — | 31.0% | 23.8% | 86.0% | 91.6% |
| Mixed SFT (C) | base | — | — | — | 45.4% | 49.8% | 50.4% | 26.0% |
| First-batch mixed reward RL | C | mixed, ungated | no | 2e-6 | 29.4% | — | 85.2% | 96.3% |
| Correctness only | C | correctness | no | 2e-6 | 72.8% | 79.4% | 84.0% | 17.0% |
| Correctness only + system turn | C | correctness | yes | 1e-6 | 74.0% | — | 86.0% | 10.2% |
| **Gated auxiliary + system turn** | **C** | **correctness + gated 0.05 each** | **yes** | **1e-6** | **78.8%** | **81.2%** | **92.0%** | **46.9%** |
| Correctness only (base init) | base | correctness | yes | 2e-6 | 34.8% | — | 95.8% | 97.9% |

- **Recommended recipe and checkpoint:** correctness 1.0 plus 0.05 each for format, Thai reasoning and
  Thai final answer, all paid only on a correct answer; rows carry the evaluation system turn;
  mixed-SFT initialisation; lr 1e-6. It reaches 78.8% strict validation and 81.2% held-out test, with
  92%/90.6% format compliance and 46.9%/42.6% Thai reasoning consistency. Bundle:
  `competition/handoff/r2-r2-gated-aux/manifest.json`; checkpoint
  `${HALO_DATA_ROOT}/r2/checkpoints/r2-r2-gated-aux-sys/{grpo/checkpoint-475,merged}`.
- The correctness-only controls isolate the mechanism: they recover most of the accuracy (72.8-74.0%)
  but leave reasoning in English (7-12% Thai). The correctness-only base-init control keeps Thai at
  97.9% and scores only 34.8% strict, because the base policy never produces the benchmark's direction
  surface for yes/no-phrased questions and RL cannot invent it from its own rollouts.
- Do not use the first-batch mixed-reward RL checkpoint for combined training: its strict loss is a
  convention collapse and its policy was shaped by positive gradient on wrong answers.
- To raise Thai further, enlarge the gated language term (still only on correct answers) or add a small
  Thai-trace SFT pass after RL. Never restore an ungated language/format reward: it is the mechanism
  that produced the 29.4% result.
- Phase-2 compute: ten GPU stages, 2.46 wall-clock GPU-hours, about $10.56 estimated. Per-stage rows
  are in `${HALO_DATA_ROOT}/r2/runs/r2_cost_summary.json`; every run used one H100.
- Machine-readable comparison: `competition/handoff/r2-reward-shape-ablation.json`. Fix code:
  `thai_spatial/rewards/answer_matching.py`, `components.py`, `composite.py`,
  `data/export/halo_offline_grpo.py`, `scripts/rescore_answers.py`, with tests in
  `tests/test_answer_matching.py` and `tests/test_export_halo.py`.
