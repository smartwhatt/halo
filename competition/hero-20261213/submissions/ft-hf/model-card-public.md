---
library_name: transformers
pipeline_tag: image-text-to-text
base_model: Qwen/Qwen3.5-4B
base_model_relation: finetune
datasets:
  - SmartWhatt/thai-spatial-unified
language:
  - th
license: apache-2.0
tags:
  - thai
  - spatial-reasoning
  - visual-question-answering
  - halo-competition
  - offline-grpo
pretty_name: Thai spatial reasoning — Qwen3.5-4B combined offline-GRPO
---

# Thai spatial reasoning — Qwen3.5-4B combined offline-GRPO checkpoint

**This model and dataset are for the White Circle Halo Competition.** They are not a general-purpose
spatial-reasoning model and must not be served as one. They answer Thai questions about object
position, direction, size, ordering and between-relations in one image, and they exist so the
submission's result can be re-measured by the organizers.

- Team lead: @smartwhatt
- Track: `ft-hf` (Qwen3.5-4B)
- Competition: <https://whitecircle.com/halo/competition/terms.md> (the Terms that bind)

## What it is

| Item | Value |
| --- | --- |
| Base model | `Qwen/Qwen3.5-4B` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (Apache-2.0, public) |
| Trained artifact | LoRA r32 / alpha 64 delta on the text tower of the base, merged once into the base BF16 weights (step 1100 of the run below) |
| This repository | merged BF16 weights **and** the `adapter/` delta, at revision `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511` |
| Training data | `SmartWhatt/thai-spatial-unified` @ `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (tag `v1.1.0`), export `combined-v11/rl/offline_grpo/train_base_gated.jsonl`: 2,000 prompts × 8 completions from the base policy, 1,228 non-saturated groups trained on |
| Method | Halo 1.3.1 native offline image GRPO (`scripts/training/grpo/offline.py`), the image-bearing RL path in Halo |
| Output contract | Thai reasoning inside the Qwen3.5 thinking block, then exactly one Thai `<answer>…</answer>` block |
| Training GPU | one H100 (Modal), 1,166 optimizer steps, 67.5 minutes, peak 10,942 MiB (call `fc-01M9NXH38M37TW4WPQFYA555JV`) |

The vision tower and multimodal projector are the base model's and were not trained.

### Training configuration (reconstructed runtime file)

The original runtime file was written by the Modal driver and never committed; this is the
reconstruction shipped in the code submission
(`competition/hero-20261213/submissions/ft-hf/training-runtime.yaml`), from the run manifest:

```yaml
model_name_or_path: Qwen/Qwen3.5-4B        # start from the untouched base policy
dataset: <combined-v11/rl/offline_grpo/train_base_gated.jsonl>   # 1,228 groups, 8 completions each
test_size: 0.05
images_field: images
max_pixels: 1003520
loss_type: grpo
advantage_method: quantile_norm
policy_gradient_formulation: prob_weighted
use_chunked_grpo_logprobs: true
min_log_prob: -3.0
max_prompt_length: 8192
max_completion_length: 768
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
num_train_epochs: 1.0
learning_rate: 1.0e-06
lr_scheduler_type: cosine
warmup_steps: 60
bf16: true
gradient_checkpointing: true
use_peft: true
lora_r: 32
lora_alpha: 64
lora_dropout: 0.0
lora_target_modules: .*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))
```

Rollouts: 2,000 prompts (75 % rendered / 25 % real-image mixture), 8 completions each, sampled from the
base policy in-process, seed 42, temperature 1.0, top-p 1.0, max 768 new tokens; 772 groups were
reward-saturated and dropped, leaving 1,228. Reward:
`R = correctness × (1 + 0.05·format + 0.05·Thai_reasoning + 0.05·Thai_final_answer)`, where
`correctness` is the exact symbolic answer; an incorrect answer scores exactly 0.

**The training seed was not recorded.** The evaluation seed and decoding are recorded; an exact
bit-identical retrain is therefore not claimed. See "Reproduction".

## Evaluation

Two protocols are reported and never mixed: the **combined paired harness**
(`projects/thai_spatial/scripts/evaluate_combined.py`, the result the competition manifest reports) and
the **native evaluator** (`projects/thai_spatial/scripts/evaluate.py`, single-model metrics). Fixed
documents: `clean_combined_val` and `clean_combined_test`, 800 questions each (400 real + 400 rendered),
rebuilt deterministically from the pinned dataset (`--per-source 400 --seed 42`; validation
`selection_sha256 06037eabe5382c4062f20d9a99a540067a487ae7bdfa76689ff2f241834664aa`). Decoding:
greedy (`do_sample=False`, temperature 0.0), max 1,024 new tokens, prompt `combined_system_th/2`.

### Result — three passes per side, one job (the competition result block)

Both sides were measured in the **same job**, on the **same 800 items**, three seed-labelled passes per
side (seeds 0, 1, 2), in one H200 HF Jobs job (`6b1e701c83f78225c4a2675d`, 5,231 s, image
`public.ecr.aws/whitecircle/halo:hopper`, transformers 5.26.0). Greedy decoding makes each side's three
passes byte-identical, so every repeat value and the reported mean are the same measurement; the spread
is **0.0** on every metric.

| Protocol | base | this checkpoint | delta | discordant (checkpoint-only / base-only) | McNemar χ², p |
| --- | ---: | ---: | ---: | --- | --- |
| **combined paired harness (reported result)** | **0.44875** | **0.59625** | **+0.1475** | **142 / 24** | **82.46, ≈1.1e-19** |
| native evaluator, same three passes | 0.4675 | 0.615 | +0.1475 | 142 / 24 | 82.46 |
| combined, lenient answers | 0.5775 | 0.6175 | +0.0400 | — | — |
| format compliance / Thai reasoning | 0.725 / 0.775 | 0.990 / 1.000 | — | — | — |

`repeats: 3` in the competition manifest refers to these three independent generation-and-scoring passes
per side; `result.seed` 0 is the evaluation seed (the three eval seeds are inert under greedy decoding).

### Original run (different generation stack, kept for provenance, not the reported result)

The first canonical measurement used the Modal vLLM generation stack, one pass per side:

| Document | base | this checkpoint | delta | discordant |
| --- | ---: | ---: | ---: | --- |
| clean validation (800) | 0.455 | 0.615 | +0.160 | 149 / 21 |
| clean test (800, sealed, run once) | 0.4225 | 0.5713 | +0.1488 | 146 / 27 |
| legacy test (800) | 0.2825 | 0.39 | +0.1075 | 103 / 17 |

Greedy decoding is deterministic **within** a generation stack but a few percent of answers move across
stacks, which is why the checkpoint scores 0.615 there and 0.59625 in the repeat run. The two are labelled
separately and the manifest reports the repeat run, because that is what the declared `run.command`
reproduces.

### Native frozen evaluation of the checkpoint (single-model protocol, no paired base counterpart)

These are the frozen evaluation record produced on the original Modal serving stack, one pass per
document; the in-image repeat run's native numbers are the second row of the result table above. The two
stacks differ by a few questions, so they are labelled and never mixed.

| Document | n | strict | lenient | format compliance | Thai reasoning |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean combined validation | 800 | 0.620 | 0.650 | 0.98875 | 1.000 (496/800) |
| clean combined test (sealed, scored once) | 800 | 0.59125 | 0.62125 | 0.9875 | 1.000 (473/800) |
| legacy combined test | 800 | 0.40625 | 0.565 | 0.990 | 1.000 |
| independent real-image test sample (legacy contract, own prompt) | 500 | 0.300 | 0.558 | 0.974 | 0.996 |

Image-free control on the clean validation document: **0.000 strict / 0.319 lenient without the image**
against 0.620 / 0.650 with it — the accuracy depends on the image, not on the prompt alone. The test
document was sealed and scored once after checkpoint selection.

### What the references are — read this before quoting a number

**The references are automated, not human ground truth.** Real-image gold answers are accepts from an
automated vision/verifier pipeline; rendered-image gold answers are computed from the exact generated
scene geometry. Every accuracy number above is agreement with those references. No human verified the
references, and a review found reference-side defects in several failures. "Thai reasoning" is the share
of answers whose Thai-language check passes, not a human rating.

## Intended use and limitations

- Intended for the competition's Thai spatial-reasoning evaluation only: answers about object position,
  direction, size, ordering and between-relations in one image, in Thai.
- Weak slices on the sealed clean test: ordered answers (0.188 strict) and label/between questions
  (0.097 strict).
- The legacy evaluation contract keeps yes/no-phrased direction questions whose gold answer is a
  direction word; a correct literal answer scores zero there by construction. Use the clean documents.
- The 75/25 rendered/real mixture did not beat a 100 %-rendered control arm on the fixed validation sets
  (within noise); the checkpoint is kept for real-photo prompt coverage, not for a measured mixture gain.
- Not safety-tuned, not instruction-tuned beyond this task, and not evaluated outside Thai spatial
  reasoning. The base model is frozen except for the merged LoRA delta.
- The checkpoint cannot be retrained bit-identically from public inputs today: the 1,228 groups are
  public only if the gated export is published, and the training seed was not recorded.

## How to load and run

The model's own processor and chat template are the serving contract; no custom code is needed. Inside
Halo's public image (or any environment with transformers ≥ 5.26, torch and Pillow):

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "SmartWhatt/thai-spatial-4b-rl-combined"
REVISION = "cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511"

processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
processor.tokenizer.padding_side = "left"
model = AutoModelForImageTextToText.from_pretrained(
    MODEL, revision=REVISION, dtype=torch.bfloat16, attn_implementation="flash_attention_2"
).to("cuda:0").eval()

image = Image.open("question.png").convert("RGB")
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},   # projects/thai_spatial/configs/eval/combined.yaml, combined_system_th/2
    {"role": "user", "content": [{"type": "image", "image": image},
                                 {"type": "text", "text": "วัตถุ A อยู่ทางซ้ายหรือขวาของวัตถุ B"}]},
]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[image], return_tensors="pt").to("cuda:0")

with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=1024, do_sample=False,
                         pad_token_id=processor.tokenizer.pad_token_id)
print(processor.tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0])
```

The system prompt must be the exact `combined_system_th/2` text (SHA-256
`1fb4b67c8222148c2cde1bce5e8b270aa1bb9d9775cdebb5d98f48876d561e2e`); a different prompt changes the
answer contract. Rendered-partition images are 512×512 PNG; real-partition images are the platforms'
scaled renditions (see the dataset card).

## Files and integrity

| File | Bytes | sha256 |
| --- | ---: | --- |
| `model-00001-of-00002.safetensors` | 4,999,096,432 | `08a1277ad5c418a8f919dc93ab181fa677e695b56ad3ab7df6c066c51f46bd04` |
| `model-00002-of-00002.safetensors` | 4,320,731,720 | `5a8adfcb8c831ccc175ddff4ae0bbade4db91782b72257695436964d8143688a` |
| `model.safetensors.index.json` | 67,340 | `a493d125a8e8d3e99cef5f8a04d3584016028c5bf6f07101a6d2847db01afb6a` |
| `config.json` | 3,161 | `ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670` |
| `adapter/adapter_model.safetensors` | 84,972,504 | `a4c2ee9437cf9b70baa11430ce5d35fd834f274ed9fe5fddbf6c8fc5e18b378d` |

Also present: tokenizer (`tokenizer.json` sha256 `a5cd9732…`), processor/preprocessor/video config, the
native `chat_template.jinja`, the Apache-2.0 `LICENSE` of the base, `ancestry.json` (base revision,
adapter checksum, merge relationship) and `training_manifest.json` (run identity and per-file hashes).
The merged weights are BF16 (48 of 738 tensors are float32 buffers); no quantization is applied.

Merge path (Halo), if rebuilding the merged weights from the adapter:

```bash
python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir <adapter> --output_dir <merged> --streaming
```

## Reproduction

Inside the public Halo image of release 1.3.1 (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`), one GPU,
from the public code fork (see `competition/hero-20261213/PUBLIC_CODE_PLAN.md` in that fork):

```bash
# the exact command the competition manifest declares (800 rows, 3 passes per side, paired comparison)
LIMIT=800 REPEATS=3 SEEDS=0,1,2 BATCH_SIZE=32 \
  bash competition/hero-20261213/submissions/ft-hf/reproduce.sh
```

It downloads the pinned checkpoint and the pinned dataset QA tables + the 13 image shards the frozen
selection needs (~4.18 GB), rebuilds the 800-row clean-validation document deterministically, generates
one greedy completion per question with the processor above, scores both models with the two project
evaluators, and prints the paired comparison. It writes only under `$WORK` (`/tmp/ft-hf-repro` by
default), uploads nothing and needs no token once the artifacts are public. `LIMIT`/`REPEATS`/`SEEDS`
are parameters; the manifest pins the full set. A shorter check is `LIMIT=40 BATCH_SIZE=8`.

The sealed test document is published with the same eval bundle (`clean_combined_test`); it was scored
once, after checkpoint selection.

## Data, licence and attribution

- **Base model**: `Qwen/Qwen3.5-4B` @ `851bf6e8…`, Apache-2.0. This derivative keeps the base licence
  file; the merged weights are distributed under the same Apache-2.0 terms.
- **Training corpus**: `SmartWhatt/thai-spatial-unified` @ `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5`
  (tag `v1.1.0`): 65,843 images (real 15,843 + rendered 50,000), 130,338 QA rows (train 114,927 /
  val 7,772 / test 7,639), 50,000 scenes, 36 quarantined, 47 Parquet files, 16,300,047,206 bytes. The
  release repairs 17,239 real-partition questions whose v1.0.0 wording was a yes/no confirmation against
  a direction (16,737), label (481) or ordered (21) answer and quarantines 2 unrepairable rows.
- **Per-row licences** (all 65,843 images): CC0-1.0 50,403 · public domain 100 · CC BY (2.0/2.5/3.0/4.0)
  10,705 · CC BY-SA (2.0/3.0/4.0) 4,635. The real partition (15,843) is 403 CC0 + 100 PD + 10,705 CC BY +
  4,635 CC BY-SA; the rendered 50,000 are the team's own CC0 grant, generated with Blender/Cycles from
  Poly Haven CC0 assets (credit Gal1leo2425/Thai-Spatial-3D).
- **Attribution**: every real row carries `license_id`, `license_name`, `license_url`,
  `license_decision`, `attribution_text`, `author`, `credit` and `source_page_url`; any redistribution
  must keep them. The distributed real images are the source platforms' **scaled renditions**, i.e.
  modified copies. The CC BY-SA rows stay under their own BY-SA versions and are not restricted further
  by the dataset or by this model. The full obligations are on the dataset card.
- The model card and dataset card both state the competition purpose, as the competition requires.

## Citation and provenance

This is a competition artifact, not a paper. Provenance: `competition/handoff/combined-corrected/`
(`manifest.json`, `evaluation_metrics.json`, `clean_val_metrics.json`, `clean_test_metrics.json`,
`verification.json`, `publication.json`) and `competition/hero-20261213/REPRODUCIBILITY_STATUS.md` in the
public code fork. If you use it, cite:

```bibtex
@misc{smartwhatt2026thaispatial,
  title  = {Thai spatial reasoning: Qwen3.5-4B combined offline-GRPO checkpoint},
  author = {Smartwhatt},
  year   = {2026},
  note   = {White Circle Halo Competition, ft-hf track},
  url    = {https://huggingface.co/SmartWhatt/thai-spatial-4b-rl-combined}
}
```
