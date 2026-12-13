# Thai spatial 4B: correctness-gated RL LoRA adapter (real images)

This is a PEFT LoRA adapter trained with Halo 1.3.1 offline image GRPO on top of the
**mixed-SFT merged checkpoint** (the base model plus the SFT adapter from `SmartWhatt/thai-spatial-4b-sft-real`).
It is a **delta**, not a cumulative adapter: do not merge it into the base model without the SFT stage,
and do not apply the SFT adapter twice.

## Recipe

- Initialisation: base `Qwen/Qwen3.5-4B` revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` -> SFT adapter merged in.
- Reward: correctness 1.0 plus correctness-**gated** 0.05 each for answer format, Thai reasoning language
  and Thai final-answer language; an incorrect answer earns exactly 0 and every wrong completion ties.
- 500 cached SFT-policy rollouts with
  8 completions per prompt,
  475 optimizer steps, learning rate 1e-06,
  3% warmup, LoRA r=32 / alpha=64, KL term 0.
- The GRPO rows carry the evaluation system prompt as one leading system turn, so training and evaluation
  condition on the same instruction.
- Behaviour policy: mixed-SFT checkpoint step 490; the rollout manifest
  and policy stamp are recorded in the publication record shipped with the team handoff.

## Ancestry

```
Qwen/Qwen3.5-4B @ 851bf6e806ef
  + SFT adapter (SmartWhatt/thai-spatial-4b-sft-real)
  = mixed-SFT merged checkpoint
      + this RL adapter
      = final model (SmartWhatt/thai-spatial-4b-rl-real)
```

`adapter_config.json` preserves `base_model_name_or_path` from training:
`${HALO_DATA_ROOT}/checkpoints/sft-c-mixed/merged`.
That path is local to the training volume; `ancestry.json` is the authoritative, reproducible ancestry.
To reproduce the base, merge `SmartWhatt/thai-spatial-4b-sft-real` into the base revision first, then merge this adapter.

## Evaluation contract and results

`val500` has 500 real-image questions, held fixed across
every checkpoint of the real-image batch. Decoding is greedy with seed 0, 1024 new tokens, the native
Qwen3.5 thinking mode and the `eval_system_th/1` system prompt. The score is **strict
symbolic accuracy**: the designated `<answer>` block must equal the gold answer surface. On
53.9% of the direction questions the Thai wording is a yes/no question
while the gold is still a direction word ("...อยู่ทางด้านขวาของ...หรือไม่?" -> `ด้านขวา`), so a literal
"ใช่" scores zero by contract.

| Metric | Validation (500) | Held-out test (500) |
| --- | --- | --- |
| Strict symbolic accuracy | 78.8% | 81.2% |
| Lenient accuracy | 85.6% | 88.6% |
| Format compliance | 92.0% | 90.6% |
| Thai reasoning consistency | 44.6% | 40.2% |
| Convention-free relation subset | 84.7% | 81.0% |

These numbers are **agreement with automated references, not human-verified spatial reasoning
accuracy**. The references are automated Tier-B verifier accepts with no human review; a fresh image
assessment of eight failures found reference-side defects in most of them, including ill-posed
reference phrases and annotation-granularity mismatches.

## Dataset and limitations

- Training data: `SmartWhatt/thai-spatial-real-frozen` revision `0262f5c14eed` (`real-v1.0.0`), a
  private Thai real-image spatial dataset. It is not redistributed with this model.
- Only the real-image partition was used. The rendered partition was not integrated.
- Malformed annotation convention: 462 of the 1,310 label-answer rows (35.3%) are yes/no-phrased while their gold is an object label; they are excluded from training and the fixed evaluation sets.
- The RL prompt pool is 500 prompts, the capacity-limited non-saturated
  slice of the real-image training split; conclusions carry that scope.
- Base model: `Qwen/Qwen3.5-4B` revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (license `apache-2.0`).

## Loading and continuation training

```bash
# A. Standalone merged model (recommended for serving and continuation training)
huggingface-cli download SmartWhatt/thai-spatial-4b-rl-real --revision <sha> --local-dir outputs/rl-merged
vllm serve outputs/rl-merged --dtype bfloat16 --max-model-len 8192 \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' --chat-template outputs/rl-merged/chat_template.jinja

# B. Reproduce the merged model from the published adapters with Halo
python /workspace/scripts/after_training/merge_peft_adapters.py \
    --adapter_dir outputs/sft-adapter --output_dir outputs/sft-merged --streaming
python /workspace/scripts/after_training/merge_peft_adapters.py \
    --adapter_dir outputs/rl-adapter --output_dir outputs/final-merged --streaming

# C. Continuation training: point Halo's model_name_or_path at the merged directory and keep PEFT enabled
#    (LoRA r=32, alpha=64, learning rate 1e-6 for the validated RL recipe).
```

The evaluation prompt is `eval_system_th/1`, the same instruction every training row and rollout was sent; the SFT and RL checkpoints condition on it, so keep it in a continuation setup.

## Precision and files

Stored precision is `bfloat16`. The safetensors tensor dtypes are
`{'F32': 48, 'BF16': 690}`.
The checkpoint is not quantized, so it is suitable for continuation training. Generation configuration:
the upstream base ships no generation_config.json; one is written here from the base text config's token ids only (['eos_token_id']). The vision tower and multimodal projector keep the base
checkpoint's weights and configuration.

## Competition compliance

Built for the White Circle Halo Competition. Training and parameter updates use Halo 1.3.1
exclusively (SFT and Halo-native offline image GRPO; no TRL/veRL/SkyRL/Axolotl/Unsloth/DeepSpeed), on one
Hopper GPU per run. These repositories are **private**: they are the team handoff and a fallback, not the
competition submission. Competition rules treat a private model repository as missing for judging, so the
public release of the final model is the participant's decision before the submission cutoff.

Private repository. The team handoff (`competition/handoff/FINAL_HANDOFF.md`) records the immutable revision to pin; every published commit keeps the same weights and configuration.
