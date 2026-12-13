# Change request for the real-image Thai spatial post-training workstream

| Field | Value |
| --- | --- |
| Change request ID | CR-2026-12-12-01 |
| Status | Ready for review |
| Requested by | SmartWhatt (participant), via the session instructions |
| Prepared by | Lead agent, DeepSeek Harness session |
| Date | 2026-12-12 |
| Branch | `real-image-posttrain` |
| Delivered commits | 18 imported real-image commits, three review-fix commits and three document/artifact commits (hashes in section 4) |
| Base for this change | `1959b45e` (the `competition` branch tip before this change) |
| Change window | One day of experiments; this request closes them |
| Out of scope | Rendered partition, unified dataset, combined training, public publication, competition submission files |

## 1. Summary

This change delivers the real-image-only post-training workstream:

- A reproducible Halo-on-Modal pipeline for SFT and Halo-native offline image GRPO, with cost tracking, a
  pinned code directory per commit, and resumable stages.
- The first real-image experiment batch: baseline, Thai-reasoning SFT, mixed SFT, direct RL and mixed-SFT
  RL, evaluated on a fixed 500-question set and a fixed held-out test sample.
- A diagnosed and fixed RL regression: the first mixed-reward RL run fell from 45.4% to 29.4% strict
  accuracy because the reward's ungated auxiliary terms put positive advantage on wrong answers and the
  policy lost the benchmark's answer convention. A correctness-gated auxiliary reward with system-turn
  training rows reaches **78.8% validation and 81.2% held-out test** strict accuracy.
- Three private Hugging Face repositories (mixed-SFT adapter, correctness-gated RL adapter, standalone
  BF16 merged model) with verified adapter ancestry, exact merge reproduction and bounded serving checks.
- A handoff document and machine-readable manifests for the combined-training work.

## 2. Why

The competition needs a real-image baseline, a judged Thai reasoning recipe and a reliable checkpoint before
the rendered partition is merged in. The first batch exposed a serious RL failure mode that would have
carried into combined training; this change isolates the cause, fixes it and publishes the corrected recipe
with evidence. It also gives the other agent an immutable artifact that does not depend on this worktree or
on mutable Modal directories.

## 3. Change inventory

The branch adds the files below against the base, and it changes no file under `halo/**`.

New project code:

- `projects/thai_spatial/scripts/posttrain_modal.py`; Modal driver for prepare, analyze, probe, merge,
  train, serve and publish stages, with per-commit code pinning, cost records and volume scoping.
- `projects/thai_spatial/scripts/prepare_posttrain.py`, `calibrate_difficulty.py`,
  `curate_thai_reasoning.py`, `summarize_experiments.py`, `rescore_answers.py`,
  `publish_checkpoints.py`.
- `projects/thai_spatial/thai_spatial/data/curation/`; license-aware Thai reasoning curation.
- `projects/thai_spatial/thai_spatial/data/ingest/` and `data/export/` additions; frozen-package recovery,
  post-training set construction, Halo SFT and offline-GRPO row export, including an optional system turn
  on GRPO rows.
- `projects/thai_spatial/thai_spatial/rewards/answer_matching.py`; question-aware semantic matcher over
  the extracted answer block.
- Modified reward, evaluation and export modules: `components.py`, `composite.py`, `normalization.py`,
  `extraction.py`, `evaluation/predictions.py`, `data/export/halo_offline_grpo.py`,
  `data/ingest/posttrain_sets.py`.

Configs:

- `configs/posttrain/{experiments.yaml,experiments-r2.yaml,pricing.yaml,frozen_dataset.yaml}`.
- `configs/rl/{rewards.yaml,rewards_correctness_only.yaml,rewards_correctness_only_semantic.yaml,rewards_gated_auxiliary.yaml,offline_grpo-qwen3.5-4b.yaml}`.

Tests:

- New `projects/thai_spatial/tests/test_answer_matching.py`, `projects/thai_spatial/tests/test_publish_checkpoints.py`, `projects/thai_spatial/tests/test_posttrain_modal.py`,
  `projects/thai_spatial/tests/test_prepare_posttrain.py`, `projects/thai_spatial/tests/test_posttrain_analysis.py`,
  `projects/thai_spatial/tests/test_posttrain_reward_target.py`, `projects/thai_spatial/tests/test_thai_reasoning_curation.py`; extended
  `projects/thai_spatial/tests/test_export_halo.py`, `projects/thai_spatial/tests/test_rewards.py`, `projects/thai_spatial/tests/test_reward_adversarial.py` and related
  fixtures. The changed-module subset collects 318 tests and passes with ruff clean.

Documentation and evidence under `competition/`:

- `REAL_IMAGE_POSTTRAIN_EXPERIMENTS.md` (first-batch experiment report).
- `figures/real-image-results.png` (discussion figure).
- `posttrain_results/` (compact metrics for the first batch).
- `handoff/README.md`, `handoff/REAL_IMAGE_RL_DIAGNOSIS.md`, `handoff/FINAL_HANDOFF.md`.
- `handoff/r2-r1a-correctness-only/`, `handoff/r2-r2-gated-aux/`,
  `handoff/r2-reward-shape-ablation.json`, `handoff/r2-reward-shape-metrics/`,
  `handoff/rl-regression-diagnosis.json`.
- `handoff/publication/`; publication record, verification record and the three model cards.

External artifacts, not in Git:

- Modal volume `halo-runs` under `${HALO_DATA_ROOT}/r2`: run records, checkpoints, rollouts, evaluations, the
  publication record and verification files.
- Private Hugging Face repositories, listed in section 5.

## 4. Commit list on the branch

| Commit | Change |
| --- | --- |
| `2c2d32e7` | Real-image post-training pipeline, Modal driver, configs and tests |
| `8b1d51a4` | First-batch experiment results and compact metric exports |
| `49e50101` | Driver scoped by app name and scratch root for parallel phases |
| `32ca3437` | Code upload inside the scoped scratch root; phase-2 experiment matrix |
| `2b7f16a4` | Handoff manifests for the first-batch checkpoints |
| `c8f20e44` | Results figure for the team discussion |
| `2be87223` | Question-aware answer policy, gated auxiliary reward, system-turn exporter, rescoring tool |
| `9f39c42a` | Regression diagnosis and correctness-only handoff |
| `0aec7132` | Held-out test result for the correctness-only checkpoint |
| `dac01add` | Corrected gated-auxiliary recipe, four-run comparison and recommendation |
| `8ea7f06a` | Raw metric files for the reward-shape comparison |
| `1adde197` | Phase-2 compute record |
| `53394e1b` | Publication stage and its tests |
| `d94f14e0` | Generation-config staging fix |
| `4723096a` | Stored precision evidence and derived generation config |
| `eb26af06` | Private publication, verification record, final handoff |
| `8c797a84` | Change request documents |
| `b7dacae5` | Formatting and repository-root doc references for CI |
| `3edb3b5b` | Review round 1: semantic-policy and publication-guard fixes and tests |
| `e9b34129` | Review round 1: canonical metrics, branch identity, publication artifacts and figure |
| `eca1545b` | Review round 2: boundary guard after prefixes, record ordering and dirty-sync guard |

The commits were cherry-picked from the experiment branch, and their commit messages are unchanged; the
hashes differ. The document/artifact commits `4d754f67`, `d859174b` and `f328460a` follow them.

## 5. Published artifacts and immutable revisions

| Repository | Contents | Revision | Private |
| --- | --- | --- | --- |
| `SmartWhatt/thai-spatial-4b-sft-real` | mixed-SFT LoRA adapter | `ff63e1004446a576127d2be9b0a8109d82716436` | yes |
| `SmartWhatt/thai-spatial-4b-rl-real-lora` | correctness-gated RL LoRA adapter, delta on the merged SFT weights | `f8e821ae6788163d5fc5a06c46c082d6ed189aed` | yes |
| `SmartWhatt/thai-spatial-4b-rl-real` | BF16 standalone merged model (SFT + RL applied exactly once) | `0a194b81bd119f53755ef7c6b0a5168c06f07820` | yes |

The merged repository carries the two BF16 shards (9,319,828,200 bytes together; the whole repository is
9,349,997,220 bytes), shard index, model config, derived generation config, tokenizer, processor, native
chat template, Apache-2.0 LICENSE, model card and ancestry. The index records 297 vision-tower tensors; 48 of the 738 tensors are float32 and the rest BF16; the
checkpoint is not quantized.

## 6. Behaviour changes and compatibility

- `RewardConfig` gains `answer_matching` (`strict` default) and `gate_auxiliary_on_correct` (false
  default); existing configs keep their current scores.
- Offline-GRPO rows may carry one leading system turn; validation accepts `[user]` or `[system, user]` and
  still refuses other prompt shapes.
- Evaluation keeps the original strict metrics and files; the semantic policy is a separate, opt-in
  rescoring tool that writes its own output.
- The Modal driver reads `THAI_SPATIAL_MODAL_APP` and `THAI_SPATIAL_MODAL_ROOT`, defaults to the original
  app and mount, adds a `publish` stage and an optional serve `--revision` pin.
- New CLIs: `projects/thai_spatial/scripts/rescore_answers.py` and `projects/thai_spatial/scripts/publish_checkpoints.py`.
- Offline-GRPO completion rows now require a `policy` stamp; `--resume` refuses pre-stamp files, so old
  completion files must be regenerated rather than resumed.
- Nothing under `halo/**` changes; no public push, submission manifest or unified dataset change is part of
  this request.

## 7. Validation evidence

Evaluation on the fixed 500-question validation and held-out test sets, greedy, seed 0, native thinking
mode, `eval_system_th/1` prompt:

| Checkpoint | Val strict | Test strict | Val format | Val Thai reasoning |
| --- | --- | --- | --- | --- |
| Untouched base | 31.0% | 23.8% | 86.0% | 90.4% |
| Mixed SFT | 45.4% | 49.8% | 50.4% | 22.0% |
| First-batch mixed-reward RL | 29.4% | not run | 85.2% | 95.8% |
| Correctness-only RL (control) | 72.8% | 79.4% | 84.0% | 11.8% |
| **Recommended gated-auxiliary RL** | **78.8%** | **81.2%** | **92.0%** | **44.6%** |

The recommended checkpoint also reaches 84.7% on the convention-free relation subset (validation) and
81.0% on the same subset for the held-out sample.

Mechanism evidence from the cached rollouts, without new inference: the first-batch mixed reward assigned
16.2% of the positive advantage mass to incorrect completions, while the correctness-only and gated
rewards assign 0%; a question-aware rescore shows that 53.9% of validation direction questions are
yes/no-phrased with a direction gold, which explains the strict-score convention collapse without a loss
of spatial ability.

Tests and static checks: the full project test suite passed on the reviewed commit in the independent
reviewer's environment (2,062 tests). The review-fix commits' changed-module tests pass and `ruff check` is
clean; a full end-to-end rerun after those fixes was not possible on the authoring host because its
filesystem intermittently times out on reads.

Publication verification:

- Halo's streaming merge was re-run from the adapters reloaded from the Hub and reproduced the
  training-time merged weights, shard index, config and chat template byte for byte.
- Adapter weight hashes match the training adapters; 16 of 16 training-time merged files are present on the
  Hub, 15 match by sha256 and `README.md` is intentionally replaced by the model card.
- All three repositories are private at the revisions above.
- vLLM served the merged repository from the Hub at its immutable revision; a 100-question bounded
  evaluation scored strict 81.0%, lenient 85.0%, format 94.0%, Thai reasoning 42.0%, against 80.0% strict
  for the local checkpoint on the same questions. Extracted final answers matched on 94/100 and correctness
  decisions on 95/100; the remaining traces differ from request batching, with hash-identical weights.

## 8. Deployment and handoff

1. Merge or cherry-pick this branch into the combined-training worktree; the other agent should not need
   this worktree or any mutable Modal directory.
2. Consume the published merged model at revision `0a194b81bd119f53755ef7c6b0a5168c06f07820`; the adapter
   chain and apply order are in `competition/handoff/FINAL_HANDOFF.md` and each repository's
   `ancestry.json`.
3. Keep the evaluation contract and prompt (`eval_system_th/1`) unchanged when comparing against these
   numbers.

## 9. Risk, limitations and rollback

Risks and limitations:

- The published repositories are **private**, and competition rules treat a private model repository as
  missing for judging. The public release of the final model remains the participant's decision before the
  cutoff.
- Accuracies are agreement with automated references, not human-verified spatial reasoning. The reference
  set contains malformed and noisy items; label-answer rows remain weak.
- Thai reasoning consistency is 44.6% validation and 40.2% test, below the base model; the recommended
  levers are a larger correctness-gated Thai term or a Thai-trace SFT pass.
- The RL prompt pool is 500 questions, the capacity-limited non-saturated slice of the real-image training
  split.
- The workspace credits are shared with the other agent's activity. The real-image workstream's own
  measured compute is about $23.4 in estimated stage costs across both phases; workspace metering includes
  the concurrent combined work.

Rollback:

- Git: revert this branch's commits or drop the branch; nothing was merged into `main` or the integration
  branch.
- Hugging Face: the repositories can be kept private or deleted; pinned revisions are immutable, so no
  consumer changes underneath a pin.
- Modal: all checkpoints, rollouts, evaluations and records stay on the `halo-runs` volume; stop the
  `thai-spatial-posttrain-r2` app if its warm containers should not be reused.
- No user-facing service, submission file or public repository was modified.

## 10. Approvals

- Participant: requested the publication and finalization in this conversation; approval to publish the
  model privately is recorded there.
- Combined-training owner: review the handoff and the cherry-pick before combining datasets; do not treat
  the private repository as submission-ready.

## 11. References

- `competition/handoff/FINAL_HANDOFF.md`; compact handoff, commands, revisions and limitations.
- `competition/handoff/REAL_IMAGE_RL_DIAGNOSIS.md`; regression cause, evidence and corrected recipe.
- `competition/handoff/publication/`; publication record, verification and model cards.
- `competition/REAL_IMAGE_POSTTRAIN_EXPERIMENTS.md`; first-batch experiment report.
- `projects/thai_spatial/configs/posttrain/experiments-r2.yaml`; frozen experiment matrix and results.
- Run records and checkpoints: `${HALO_DATA_ROOT}/r2/runs/`, `${HALO_DATA_ROOT}/r2/checkpoints/`,
  `${HALO_DATA_ROOT}/checkpoints/sft-c-mixed/`.
