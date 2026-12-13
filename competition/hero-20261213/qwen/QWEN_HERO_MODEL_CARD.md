# thai-spatial-qwen-hero

**PRIVATE** hero continuation checkpoint for the White Circle Halo Competition, post-training
track `ft-hf`. Not the final submission artifact; it exists as measured evidence of one
fresh-rollout offline-GRPO round from the already-RL'd combined checkpoint.

- Team lead: @SmartWhatt
- Track: `ft-hf` (Qwen3.5-4B)
- Base: `Qwen/Qwen3.5-4B` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`
- Continuation checkpoint: `SmartWhatt/thai-spatial-4b-rl-combined` @ `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511`
  (that repo already holds base Qwen3.5-4B + one combined real/rendered offline-GRPO adapter)
- Dataset: `SmartWhatt/thai-spatial-unified` @ `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (`unified-v1.1.0`)
- Prompt: `combined_system_th/2`; reward config `configs/rl/rewards_gated_auxiliary.yaml`
  (`R = correctness * (1 + 0.05 format + 0.05 Thai reasoning + 0.05 Thai final answer)`)
- Trainer: Halo `scripts/training/grpo/offline.py` (every parameter update is a Halo step),
  LoRA r32 / alpha64 on the text tower, LR 1e-6 cosine, bf16, vision tower frozen
- Rollouts: generated in-process with transformers 5.26.0 from the continuation checkpoint,
  500 prompts (375 rendered / 125 real), 8 samples each, T=1.0, top-p=1.0, max_new_tokens=768,
  seed 42. 4,000 completions; 311 prompts were reward-saturated and dropped, leaving
  189 variance groups.

## Training

| item | value |
| --- | --- |
| variance groups | 189 (one optimizer step per group at batch 1 x accumulation 8) |
| passes | 3 over the same 189 groups |
| optimizer steps | 537 (checkpoints at 100/200/300/400/500 and final) |
| wall clock | 2,046.8 s on one H200 |
| training loss (last logged) | see `training_manifest.json` / Halo run log in the jobs dataset |
| selected checkpoint | step 537 (LoRA adapter only; base weights are the continuation checkpoint) |

## Evaluation (same harness for base and trained)

Greedy decoding, one completion per question, in-process transformers generation, scored by
`projects/thai_spatial/scripts/evaluate_combined.py` against the frozen selections (strict
`<answer>` contract). Validation is `clean_combined_val` (800 rows; 400 rendered + 400 real,
unsealed). The sealed `clean_combined_test` (800 rows; 400 + 400) was run exactly once after
model selection.

| selection | base strict | selected strict | delta | candidate-only / base-only | McNemar chi2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean_combined_val, rank1 step 200 | 0.6025 | 0.6075 | +0.0050 | 17 / 13 | 0.30 |
| clean_combined_val, rank2 step 537 (selected) | 0.6025 | **0.6200** | **+0.0175** | 29 / 15 | 3.84 |
| clean_combined_test (sealed, run once) | 0.5775 | **0.5925** | **+0.0150** | 25 / 13 | 3.18 |

Lenient accuracy: base 0.6175 val; selected 0.6425 val, 0.61125 sealed test. Compliance on
the sealed test 0.9875.

**Honest reading.** This is a small continuation gain over an already-RL'd checkpoint, not a
base-model gain. The validation delta is +1.75 points (14 net questions) with a McNemar test
at the 0.05 boundary (chi2 = 3.84); the sealed-test delta is +1.5 points (12 net questions,
chi2 = 3.18, p ~= 0.07) and is not significant. The direction is consistent across validation
and the sealed test, but the size is within noise for this evaluation size; do not present it
as a proven improvement. **The existing `SmartWhatt/thai-spatial-4b-rl-combined` checkpoint
remains the recommended submission artifact**; this adapter is an optional continuation.

## Files

- `adapter/` LoRA adapter (`adapter_config.json`, `adapter_model.safetensors`) for the
  continuation checkpoint above
- `config.json`, `chat_template.jinja`, `processor_config.json`, `preprocessor_config.json`,
  `tokenizer_config.json`, `tokenizer.json`, `vocab.json`, `merges.txt`,
  `video_preprocessor_config.json` — the native processor/tokenizer/template of that checkpoint
- `training_manifest.json` — run identity, dataset revision, reward config hash, optimizer
  settings, all candidate metrics and ancestry
- `ancestry.json` — base and continuation revisions
- `metrics/` — the combined evaluator's `metrics.json`, `report.md` and `run_record.json` for
  both candidates on clean_combined_val and for the sealed clean_test
- `README.md` — this card

Reload verification on the uploaded files: the adapter bytes on the Hub hash identically to the
evaluated local adapter, and a fresh process that downloads this repository and runs one
image-conditioned greedy inference produced the same answer as the local run.
