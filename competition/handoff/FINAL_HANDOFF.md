# Final real-image Thai spatial post-training handoff

This handoff closes the real-image-only post-training workstream. The validated recipe is frozen, the
checkpoints are published privately on Hugging Face, and the Git branch is ready for a controlled merge or
cherry-pick into the combined-training work. No training was launched for this handoff; the only GPU work
was one bounded serving verification from the published model.

## 1. Frozen recipe and checkpoint

| Item | Value |
| --- | --- |
| Base model | `Qwen/Qwen3.5-4B` revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| Stage 1 | mixed real-image + Thai-text SFT: 4,119 rows, LoRA r32/α64 on the text tower, lr 5e-5, 490 steps |
| Stage 2 | Halo offline image GRPO: 500 cached SFT-policy prompts × 8 completions, LoRA r32/α64, lr 1e-6, 475 steps, KL 0 |
| Reward | correctness 1.0 + correctness-gated 0.05 answer-format, 0.05 Thai reasoning, 0.05 Thai final answer; a wrong answer scores exactly 0 |
| Optimizer | Halo defaults on top of that reward: `grpo` loss, `quantile_norm` advantages, `prob_weighted` formulation, chunked log-probs, min_log_prob -3.0, warmup 3%, one epoch, BF16 |
| Prompting | `eval_system_th/1` as one leading system turn in every SFT row, GRPO row, rollout and evaluation; native Qwen3.5 chat template |
| Checkpoint | `${HALO_DATA_ROOT}/r2/checkpoints/r2-r2-gated-aux-sys/grpo/checkpoint-475`; merged `${HALO_DATA_ROOT}/r2/checkpoints/r2-r2-gated-aux-sys/merged` |
| Validation (500 fixed) | strict 78.8% · lenient 85.6% · format 92.0% · Thai reasoning consistency 44.6% · convention-free relation subset 84.7% |
| Held-out test (500 fixed) | strict 81.2% · lenient 88.6% · format 90.6% · Thai reasoning consistency 40.2% · convention-free relation subset 81.0% |

These accuracies are agreement with automated references. They are **not human-verified spatial reasoning
accuracy**; the references are automated verifier accepts, and a fresh review found reference-side defects
in several failures. "Thai reasoning consistency" is the share of answers whose Thai-language score passes
the evaluation threshold (`thai_language_consistency_rate`), not the mean language score.

## 2. Git branch

- Branch: `real-image-posttrain`, on the private copy; it was never merged into `main` or the combined branch.
- Base: `1959b45e`, the `competition` tip before this change.
- The real-image commits are imported onto that base; section 4 of
  `competition/CHANGE_REQUEST_20261212.md` lists the delivered hashes. The review-fix commits are
  `3edb3b5b` (code and tests), `e9b34129` (documents and publication artifacts) and `eca1545b` (the
  second-round code fixes), followed by the document and artifact commits that carry these corrections (`4d754f67`, `d859174b`, `f328460a`). `git log -1`
  records the branch head.
- Publication-stage implementation: `projects/thai_spatial/scripts/publish_checkpoints.py` plus the
  `publish` function in `projects/thai_spatial/scripts/posttrain_modal.py`; helper tests in
  `projects/thai_spatial/tests/test_publish_checkpoints.py`.

## 3. Private Hugging Face repositories

| Repository | Role | Immutable revision | Private |
| --- | --- | --- | --- |
| `https://huggingface.co/SmartWhatt/thai-spatial-4b-sft-real` | mixed-SFT LoRA adapter | `ff63e1004446a576127d2be9b0a8109d82716436` | yes |
| `https://huggingface.co/SmartWhatt/thai-spatial-4b-rl-real-lora` | correctness-gated RL LoRA adapter (delta on the merged SFT checkpoint) | `f8e821ae6788163d5fc5a06c46c082d6ed189aed` | yes |
| `https://huggingface.co/SmartWhatt/thai-spatial-4b-rl-real` | standalone BF16 merged model (SFT + RL exactly once) | `0a194b81bd119f53755ef7c6b0a5168c06f07820` | yes |

Contents: the adapters carry `adapter_model.safetensors`, `adapter_config.json`, tokenizer and processor
files, the native chat template, `ancestry.json` and a model card. The merged repository carries the two
BF16 weight shards (9,319,828,200 bytes together; the whole repository is 9,349,997,220 bytes), the shard
index, the model config, a derived
`generation_config.json` and the tokenizer, processor, chat template, Apache-2.0 LICENSE, model card and
`ancestry.json`. The upstream base ships no generation config, so only its `eos_token_id` was copied into
the derived one. The index records 297 vision-tower tensors; 48 of the 738 tensors are float32 and the
rest are BF16, so the checkpoint is unquantized and ready for continuation training.

## 4. Adapter ancestry and apply order

```
Qwen/Qwen3.5-4B @ 851bf6e8...
  + thai-spatial-4b-sft-real           (SFT LoRA adapter)
  = mixed-SFT merged checkpoint
      + thai-spatial-4b-rl-real-lora  (RL LoRA adapter, a DELTA on the merged SFT weights)
      = thai-spatial-4b-rl-real       (published standalone merged model)
```

The RL adapter is a **delta**, not a cumulative adapter on the base model: its training-time
`base_model_name_or_path` was the mixed-SFT merged directory. Merge the SFT adapter into the base first,
then merge the RL adapter into that result. Never stack both adapters on the base model in one step, or the
SFT update is skipped or applied at the wrong optimisation point. `ancestry.json` in each repository
records this.

## 5. Modal checkpoint paths and records

- SFT adapter `${HALO_DATA_ROOT}/checkpoints/sft-c-mixed/sft/checkpoint-490`; SFT merged
  `${HALO_DATA_ROOT}/checkpoints/sft-c-mixed/merged`.
- RL adapter `${HALO_DATA_ROOT}/r2/checkpoints/r2-r2-gated-aux-sys/grpo/checkpoint-475`; RL merged
  `${HALO_DATA_ROOT}/r2/checkpoints/r2-r2-gated-aux-sys/merged`.
- Dataset and rollout artifacts: `${HALO_DATA_ROOT}/r2/data/rl/offline_grpo/train_sys_gated_aux.jsonl` (manifest
  beside it), rollouts `${HALO_DATA_ROOT}/rollouts/rollout-sft-c-pool500/`, evaluation
  `${HALO_DATA_ROOT}/r2/evaluation/eval-r2-r2-gated-aux-sys/`.
- Publication record `${HALO_DATA_ROOT}/r2/publish/publication.json`; Hub verification
  `${HALO_DATA_ROOT}/r2/publish/publication_verification.json`; model cards `${HALO_DATA_ROOT}/r2/publish/cards/`.
- Copies of the record, verification and cards live in `competition/handoff/publication/`.

## 6. Malformed annotation conventions and the evaluation contract

- 214 of 397 validation direction questions (53.9%) are phrased as yes/no questions while the gold is still
  a direction word ("...อยู่ทางด้านขวาของ...หรือไม่?" -> `ด้านขวา`). Strict accuracy requires the direction
  surface; a literal "ใช่" scores zero even though it answers the asked question. The semantic rescore tool
  (`projects/thai_spatial/scripts/rescore_answers.py`) reports that literal-reading view separately (this checkpoint scores 78.8%
  either way because it learned the convention).
- 462 of 1,310 `label`-answer rows (35.3%) are yes/no-phrased with an object-label gold; they are excluded
  from training and the fixed evaluation sets.
- The lenient metric recovers answers from the reasoning body and is therefore not comparable to strict
  accuracy; report it only with that caveat.
- The references are automated; no human verified them. Do not present these numbers as human-verified
  spatial reasoning accuracy.

## 7. Loading and continuation training

```bash
# download the published merged model at an immutable revision
huggingface-cli download SmartWhatt/thai-spatial-4b-rl-real \
    --revision 0a194b81bd119f53755ef7c6b0a5168c06f07820 --local-dir outputs/rl-merged

# serve it with the Halo vLLM image
vllm serve outputs/rl-merged --dtype bfloat16 --max-model-len 8192 \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' \
    --chat-template outputs/rl-merged/chat_template.jinja

# reproduce the merged model from the published adapters with Halo's own merge
python /workspace/scripts/after_training/merge_peft_adapters.py \
    --adapter_dir outputs/sft-adapter --output_dir outputs/sft-merged --streaming
python /workspace/scripts/after_training/merge_peft_adapters.py \
    --adapter_dir outputs/rl-adapter --output_dir outputs/final-merged --streaming

# continuation RL with Halo offline image GRPO
python /workspace/scripts/training/grpo/offline.py <config>
#   model_name_or_path: outputs/rl-merged   (or outputs/final-merged)
#   dataset: one JSONL of prompt/completions/rewards/image groups (see the project builder below)
#   use_peft: true, lora_r: 32, lora_alpha: 64, learning_rate: 1e-6
#   reward: configs/rl/rewards_gated_auxiliary.yaml
```

The training rows for the validated run were built with `build_offline_grpo_rows(..., system_prompt=<eval
system prompt>)` from the cached SFT-C rollouts, and rewards were scored with
`configs/rl/rewards_gated_auxiliary.yaml`. The exact dataset hash and rollout policy stamp are in the
dataset manifest and the handoff JSON. The frozen command template is
`configs/rl/offline_grpo-qwen3.5-4b.yaml`; the runtime config the run actually used is
`${HALO_DATA_ROOT}/r2/runs/r2-r2-gated-aux-sys/grpo-20261212T142855Z/config.yaml`.

## 8. Publication verification

- Every repository is private, verified through the Hub API at the revisions above; the models are
  reachable only with the team token.
- Halo's streaming merge was re-run from the **published** adapters reloaded from the Hub: the reproduced
  merged shards, shard index, config and chat template are byte-identical to the training-time merged
  checkpoint, and the published merged shards match both (so the SFT update is applied exactly once, before
  the RL delta).
- The adapter weight checksums match the training adapters exactly (`1006307c…` for SFT, `5d8e1391…` for
  RL). Every training-time merged file is present on the merged repository: the weight shards, shard index,
  model config, tokenizer, processor, chat template and metadata files match by sha256 (large files through
  the Hub LFS hash, small files by download); only `README.md` differs because it is replaced by the model
  card.
- vLLM served the merged repository from the Hub: 100-question bounded evaluation
  `strict 81.0% · lenient 85.0% · format 94.0% · Thai reasoning 42.0%`, against 80.0% strict on the same
  100 questions for the local checkpoint. Extracted final answers were identical on 94/100 questions and
  correctness decisions on 95/100. The weight shards are hash-identical to the current published head, so
  the check applies to the published weights; the trace differences come from vLLM batching a 100-request
  run differently from the 500-request evaluation. Image preprocessing, native template and the Thai
  `<answer>` format were exercised by that run. The run, its metrics and the shard comparison are recorded
  in `competition/handoff/publication/hf-serving-verification.json`; the serving run used the earlier
  published revision `f05adb9dc8173ad32bcfdd41d8119b264096a4cf`, before a model-card-only re-publication.

## 9. Competition position

Halo 1.3.1 was used exclusively for training and parameter updates, on one Hopper H100 per run. The
dataset is the private real-image partition only; the rendered partition is not included. These
repositories are private and serve the team handoff and a fallback; the competition submission is
separate. Competition rules treat a private model repository as missing for judging, so publishing the
final model publicly remains the participant's decision before the submission cutoff. No submission file,
manifest or public fork was touched.

## 10. Known limitations

- Thai reasoning consistency is 44.6% validation / 40.2% test: strong enough for a handoff, below the base
  model's Thai share. Next levers: a larger correctness-gated Thai term, or a small Thai-trace SFT pass
  after RL.
- The RL prompt pool is 500 questions, the capacity-limited non-saturated slice of the real-image training
  split; conclusions carry that scope.
- Label-answer questions stay weak and several failures are reference-side defects; the strict metric
  measures annotation convention as well as spatial ability.
- Only the final checkpoint was evaluated; intermediate checkpoints (every 25 steps) exist on the volume
  but are not scored.
- The gated auxiliary terms can differentiate style only when a group holds more than one correct
  completion; with one correct completion the run behaves like correctness-only.
