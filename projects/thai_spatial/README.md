# Thai Spatial Reasoning — Halo Competition project

Post-train a vision-language model to answer spatial-reasoning questions in Thai,
with a visible Thai reasoning trace. This directory is the real-image data
pipeline, the shared data contracts with the rendered-image pipeline, the
program-first Thai question generator, the deterministic Thai reward, and the
Halo-native VLM SFT / offline-GRPO recipes.

- **Competition track:** `ft-nemotron` (NVIDIA Nemotron), hero model
  `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16`.
- **Small-model experiments:** `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-2B`,
  `Qwen/Qwen3.5-4B` (natively multimodal `qwen3_5`, same Halo data path).
- **Training:** most combined-arm runs on Modal (one H100 per stage); the hero and recovery runs on HF Jobs (one H200).
- **Halo is not modified.** Everything trains through Halo's shipped
  `scripts/training/sft.py` and `scripts/training/grpo/offline.py`.

The pipeline is:

```
sources (Wikimedia/Open Images/Openverse/Flickr)   rendered pipeline (teammate)
        │ metadata-first, license-verified                 │
        ▼                                                  ▼
   ImageRecord ──────────────────────────────────────► SceneGraph
        │            sidecar annotations / detector        │
        │                                                   │
        └──────────────► program-first Thai QA generation ◄─┘
                             │  executable program → symbolic truth
                             ▼
                        Thai Q/A/reasoning + deterministic verification
                             │
              ┌──────────────┼───────────────────┐
              ▼              ▼                   ▼
        Halo SFT-VLM   rollout generation   HF dataset (Parquet,
          JSONL        (vLLM OpenAI API)     dataset card, manifest)
                             │
                             ▼
                  deterministic Thai reward → offline-GRPO rows
```

## Quick start

CPU-only for collection, generation, export, scoring and offline evaluation;
GPUs only for annotation models (Grounding DINO / SAM 2 / Depth Anything V2) and
Halo training.

```bash
cd projects/thai_spatial

# Python 3.12 environment (the toolkit itself is CPU-only and dependency-light)
uv venv --python 3.12 .venv
UV_CACHE_DIR=.uv-cache uv pip install --python .venv/bin/python -e '.[data,dev]'

# Optional: point the mutable data root (images, exports, runs) at a large disk
export THAI_SPATIAL_DATA_ROOT=/data/thai-spatial

# Run the tests
.venv/bin/pytest -q
```

`.[data]` adds Pillow and pyarrow (validation, perceptual hashing, contact sheets,
Parquet). `.[dev]` adds pytest and jsonschema. Nothing imports PyTorch or Halo on
this host.

## Layout

```
projects/thai_spatial/
├── configs/{data,sft,rl,eval}/     every tunable; no per-run values in code
├── prompts/                        question constitution, reasoning and verifier prompts
├── schemas/v1/                     generated JSON Schema for the shared records
├── thai_spatial/
│   ├── schemas/                    ImageRecord, SceneGraph, QARecord, manifests, codecs
│   ├── spatial/                    relation predicates, scene-graph builder, affordance,
│   │                               difficulty, functional-program DSL
│   ├── data/collectors/            Wikimedia/Flickr/Openverse/Open Images adapters,
│   │                               licence policy, download, pipeline, reports
│   ├── data/filtering/             decode validation, hashing, exact/near dedup
│   ├── data/annotation/            backend contract, sidecar/synthetic, real-model adapters
│   ├── data/generation/            sketch enumeration, Thai rendering, verifier, generator
│   ├── data/export/                Halo SFT/offline-GRPO rows, HF dataset export
│   ├── rewards/                    Thai normalization, extraction, composite reward
│   ├── evaluation/                 metrics, lenient scoring, runner, run records
│   └── llm/                        OpenRouter / Nebius / Baseten synthesis client
├── scripts/                        thin CLI entry points (see below)
└── tests/                          unit + contract + end-to-end tests
```

## Data contracts

All records are versioned dataclasses in `thai_spatial/schemas/` and mirrored as
JSON Schema in `schemas/v1/` (`python -m scripts.export_schemas` regenerates them;
a test fails if they drift).

| Record | Version | Owns |
|---|---|---|
| `ImageRecord` | `image/1.0` | stable `img_<sha256[:16]>` id, source/provenance, license decision + attribution, geographic evidence, Thai-relevance evidence, content hashes, near-duplicate group |
| `SceneGraph` | `scene_graph/1.0` | objects (`bbox` normalized, confidence, labels EN/TH, attributes, optional mask/depth/3D), relations with per-predicate confidence, ordinal depth layers, geometry calibration flag |
| `QARecord` | `qa/1.0` | `question_th`, `answer_th`, language-independent `answer_symbolic`, `symbolic_surfaces` (per-item Thai surfaces for SET/ORDERED), `reasoning_th`, executable `program`, task type, three-axis difficulty, verification report, generation provenance |
| `CollectionManifest` / `CollectionRejection` | `collection_manifest/1.0` | per-run plan, counts, rejections, license mix, outputs |
| `DatasetManifest` | `dataset_manifest/1.0` | sealed dataset version: config hashes, schema versions, counts, split rule, file hashes |

Rules the whole pipeline enforces:

- `Rendered` and real images produce the same records; only `geometry.source` and
  optional 3D fields differ. Real images never carry metric geometry.
- Symbolic answers stay language-independent (directions, booleans, counts,
  labels, ordered object lists). Thai surface forms are a rendering, accepted
  through `answer_aliases_th` / `symbolic_surfaces`.
- A question that the deterministic verifier cannot prove is rejected, never
  exported with a fabricated answer.
- Splits are assigned per scene/near-duplicate group before QA rows are
  flattened, so one scene cannot appear on both sides.

## Licensing and attribution

`configs/data/license_policy.yaml` is the policy:

- Allow: CC0, verified public domain, CC BY (2.0/2.5/3.0/4.0).
- Opt-in only: CC BY-SA (set `accept_opt_in: true` and pass `--accept-opt-in`).
- Refuse: NC, ND, unknown, contradictory, and (by default) claims that come only
  from aggregator metadata rather than the source's own API.

Every image stores its license id/name/URL, the raw source claim, a verification
method, and the exact attribution line. Open Images images rely on the dataset's
own CC BY 2.0 listing; Openverse is aggregator-metadata only and is denied by
default. The dataset card generated by the exporter repeats all attributions.

## Commands

Run everything from `projects/thai_spatial` with the project venv. `--help` on any
script prints the full flags.

### 1. Collect real images

```bash
# Bounded pilot: 2,000 accepted Thai (Wikimedia) + 2,000 general (Open Images).
# Resumable: reruns skip already accepted/rejected candidates.
python -m scripts.pilot --data-root data_store/pilot --run-id pilot-$(date -u +%Y%m%d)
python -m scripts.pilot --dry-run                      # print the plan only

# One source at a time
python -m scripts.collect --source wikimedia_commons --config configs/data/collect_thai.yaml --limit 500
python -m scripts.collect --source open_images --config configs/data/collect_general.yaml --limit 2000 \
    --contact-sheet data_store/general/reports/contact.html
python -m scripts.collect --source flickr --config configs/data/collect_thai.yaml --print-only  # key plan; needs FLICKR_API_KEY to run
python -m scripts.collect --source openverse --config configs/data/collect_general.yaml --limit 5 # denied by default policy

# A contact sheet / review gallery for accepted images of a run
python -m scripts.collect --source open_images --config configs/data/collect_general.yaml --limit 200 \
    --contact-sheet data_store/general/reports/contact.html
```

Collection writes `<data-root>/images.jsonl` (accepted records),
`rejections.jsonl`, `manifests/<run-id>/` (per-candidate outcomes + manifest),
content-addressed files under `images/`, source boxes under `annotations/`, and
`reports/`. Rate limits, retries, byte budget, disk headroom and concurrency live
in the `collection:` section of each config. Downloads are scaled renditions
(Wikimedia 1280 px; Open Images fixed 1024 px); the modification is recorded.

### 2. Annotate (image → scene graph)

```bash
# Collected Open Images images: source boxes are exact sidecar annotations, no model.
python -m scripts.annotate --images data_store/pilot/images.jsonl \
    --output data_store/pilot/scenes.jsonl --data-root data_store/pilot \
    --backend sidecar \
    --set sidecar.path=annotations/{source}/{image_id}.json \
    --set sidecar.model=open_images_v7 --set sidecar.revision=validation \
    --stats data_store/pilot/annotation_stats.json

# Thai photos need real vision experts (GPU host): switch backend.kind to composite
# in configs/data/annotation.yaml and run the same command (Grounding DINO + optional
# SAM 2 / Depth Anything V2 Small; heavy imports are lazy and fail with a clear message).
```

The script writes `scenes.jsonl` (one `SceneGraph` per image) and an affordance
sidecar (`scenes.affordance.jsonl`) with the Spatial Reasoning Affordance Score.
Backends are interchangeable: `sidecar`, `synthetic` (CPU demo), `composite`.

### 3. Generate and verify Thai questions

```bash
python -m scripts.generate_qa --images data_store/pilot/images.jsonl \
    --scenes data_store/pilot/scenes.jsonl --output data_store/pilot/qa.jsonl \
    --config configs/data/generation.yaml --split train --seed 0
```

Program-first: a scene graph yields executable question sketches → program
execution gives the symbolic truth → Thai rendering → independent deterministic
verification (15 checks: re-execution, answer-type match, grounding, unique
references, no linguistic shortcut, no metric overclaim, explicit frame, Thai
naturalness, difficulty consistency). Questions that fail are counted as
rejections, not exported. `prompts/question_constitution.md` holds the rules;
`prompts/reasoning_generation.md` and `prompts/verification.md` are for the
optional LLM-assisted path.

### 4. Rollouts and the Thai reward (offline GRPO data)

Halo's online GRPO is text-only, so the image-bearing RL stage is Halo's offline
GRPO: completions are sampled from the SFT policy and scored data-side.

```bash
# Serve an SFT checkpoint with vLLM (halo:vllm-0.32.0 image), then sample image completions
python -m scripts.generate_rollouts --base-url http://localhost:8000/v1 \
    --model thai-spatial-sft --qa data_store/pilot/qa.jsonl --images data_store/pilot/images.jsonl \
    --output data_store/rollouts/completions.jsonl --num-samples 4 --seed 0 --resume

# Deterministic reward: correctness, Thai language consistency, answer compliance,
# correctness-gated language bonus (optional process-reward hook, off by default)
python -m scripts.score_completions --qa data_store/pilot/qa.jsonl \
    --completions data_store/rollouts/completions.jsonl --config configs/rl/rewards.yaml \
    --output data_store/rollouts/rewards.jsonl --summary data_store/rollouts/summary.json
```

Training reward requires the delimited final answer
(`<answer>...</answer>`); the evaluation harness scores a base model's natural
answers leniently while reporting compliance separately.

### 5. Export Halo rows and the HuggingFace dataset

```bash
python -m scripts.export_halo --images data_store/pilot/images.jsonl \
    --qa data_store/pilot/qa.jsonl --out-dir data_store/exports/v1 \
    --dataset-version thai_spatial-v1 --data-root data_store/pilot \
    --config-snapshot configs --overwrite
# with rollouts scored:
python -m scripts.export_halo ... --completions data_store/rollouts/completions.jsonl \
    --rewards data_store/rollouts/rewards.jsonl
```

Writes `halo/sft/{train,val,test}.jsonl` (Halo SFT-VLM rows: `messages` + `images`
with one `{"type":"image"}` placeholder per row), `halo/offline_grpo/*.jsonl`
(`prompt`/`completions`/`rewards`/`images`), an HF dataset repo
(`data/*.parquet`, `README.md` dataset card, `dataset_manifest.json`) and
`halo_export_manifest.json`. Splits follow the near-duplicate group.
Dry-run publishing: `python -m scripts.publish_hf --dataset-dir data_store/exports/v1 --repo-id org/name`
(add `--confirm-publish` with `HF_TOKEN` only when authorised).

### 5b. Unified real + rendered dataset (the combined training source)

The two completed image workstreams — this project's frozen real-photo partition and the
teammate's rendered 3D-scene partition — are merged into one private HuggingFace dataset,
`SmartWhatt/thai-spatial-unified`, with a canonical schema (`unified/1.0.0`), a quarantine
table for records that fail a check, and generated metadata (manifest, checksums,
statistics, membership, license summary, schema docs, quality report, dataset card). The
package stores each image once and keeps every source-specific field in
`source_metadata_json`; a fixed real/rendered training ratio is deliberately not baked in.

```bash
# 1. Build the package from the staged source snapshots (deletes each consumed source
#    shard unless --keep-sources, because the snapshots plus the package exceed this disk).
python -m scripts.build_unified_dataset \
    --real-root data_store/sources/real --rendered-root data_store/sources/rendered \
    --out-dir data_store/unified_v1
# debug a subset without touching the sources:
python -m scripts.build_unified_dataset --out-dir /tmp/unified_dbg --keep-sources \
    --limit-rendered-files 1 --limit-real-image-shards 1

# 2. Dry-run the publication (checks every recorded checksum, uploads nothing).
python -m scripts.publish_unified_dataset --package-dir data_store/unified_v1
# 3. Publish privately, verify the repository, record the immutable revision (~20 min).
HF_TOKEN=... python -m scripts.publish_unified_dataset --confirm-publish
# 4. Re-verify a pinned revision at any later time.
python -m scripts.publish_unified_dataset --verify-only --revision <sha>
```

**Published release (2026-12-12):** private dataset
`SmartWhatt/thai-spatial-unified`, tag `v1.0.0`, immutable payload revision
`0631ad72f7faa5b5d18379f665cd6a9a0985afb8` (branch head `e73e268f2445351f11bb381c22a85914ede65196`
adds only `metadata/publication.json`). The published package holds 65,843 images (15,843
real + 50,000 rendered), 130,340 questions (30,340 real + 100,000 rendered) and 50,000
rendered scenes; the 34 real-image contract-invalid records are quarantined, not dropped.
Publication verification re-hashed all 46 LFS files and 10 small files, re-read the QA split
counts and schema, decoded 4,050 published images, joined 7,972 QA rows to them, round-tripped
gold answers for both sources and checked five published scenes. `configs/posttrain/unified_dataset.yaml`
pins that revision for the combined preparation.

The builder validates every eligible record: image decode and content hash, QA/image join,
unique namespaced ids, symbolic-answer shape, Thai text presence, split isolation at the
scene-group level, duplicate and near-duplicate images, and — where the source allows an
independent derivation — the ground truth itself. Real-image functional programs are
re-executed against the published grounding boxes (all 30,340 agree at the pinned revision);
rendered answers are re-derived from the exact scene geometry (all 100,000 agree). Real
questions remain automated Tier B verifier accepts, never human ground truth; rendered
answers are exact for the generated scene, not a human benchmark.

Training-time selection lives in code, not in the dataset:

```python
from thai_spatial.data.unified.sampling import CURRICULA, SamplingConfig, sample_prompts
from thai_spatial.data.unified.evaluation import build_eval_manifest

# 75/25 rendered/real main mixture; CURRICULA["warmup"] is 90/10, CURRICULA["adapt"] 60/40.
result = sample_prompts(qa_train_rows, 2000, SamplingConfig(source_ratios=CURRICULA["main"], seed=42))
print(result.report["realized_ratios"], result.report["question_ids_sha256"])

# Fixed, scene-diverse validation manifest (250-500 per source); test_seal=True for the
# sealed final set, which is only touched after model selection.
selection = build_eval_manifest(qa_val_rows, per_source=400, seed=42)
```

The sampler stratifies within each source by task type, answer type and structural band,
caps prompts per scene, treats the real heuristic-confidence tag as evidence rather than
proof, and prefers non-saturated questions once `empirical_difficulty` is calibrated. The
reward adds rendered-answer normalization as a separate module
(`thai_spatial/rewards/rendered.py`) beside the real-image normalizer; it compares direction
predicates under the gold reference frame, required entities for two-hop questions, ordered
object chains and unordered two-part answers, and only ever parses the designated final
answer. Loading example, column contract and licence obligations are in the published
package's `metadata/` (`loading_example.py`, `schema.md`, `licenses.json`,
`quality_report.md`) and `metadata/halo_adapter.md` maps the tables onto Halo's SFT and
offline-GRPO row formats.

### 6. LLM-assisted synthesis (approved providers only)

All synthetic-data LLM inference routes through OpenRouter, Nebius Token Factory
or Baseten — no other endpoint. `configs/data/llm.yaml` names the provider per
task; keys come from `OPENROUTER_API_KEY` / `NEBIUS_API_KEY` / `BASETEN_API_KEY`.
Requests are content-hash resumable and capped by a request budget.

```bash
python -m scripts.llm_generate --task reasoning --qa data_store/pilot/qa.jsonl \
    --scenes data_store/pilot/scenes.jsonl --config configs/data/llm.yaml \
    --provider openrouter --model <model-id> --output data_store/llm/reasoning.jsonl \
    --limit 20 --resume
python -m scripts.llm_generate ... --task reasoning --apply --output-qa data_store/pilot/qa_llm.jsonl
```

The deterministic renderer stays the default trace source; the verifier remains
the gate for every question, LLM-assisted or not.

### 7. Train with Halo

Configs are validated against Halo's declared config fields by
`tests/test_configs.py` (an undeclared key fails). Absolute dataset paths are
placeholders (`/data/thai-spatial/...`) — override them for your mounts.

```bash
# Inside the Halo image on any host (dry-run wrappers by default):
bash scripts/launch_sft.sh configs/sft/qwen3.5-4b-vl-thai-spatial.yaml
bash scripts/launch_offline_grpo.sh configs/rl/offline_grpo-qwen3.5-4b.yaml
# ... add --execute and verify --scratch / HALO_LAUNCH_ALLOW=1 to really launch.

# Directly, on the training host:
torchrun --nproc_per_node=8 scripts/training/sft.py configs/sft/nemotron-3.5-super-vl-ep8-thai-spatial.yaml
```

Most combined-arm runs go to Modal (one H100 per stage, datasets and checkpoints on a Modal Volume):

```bash
uv tool install modal && modal setup
modal volume put halo-runs data_store/pilot /data/thai_spatial
modal run scripts/modal_train.py --stage export --data-root ${HALO_DATA_ROOT}/data/thai_spatial \
    --out-dir ${HALO_DATA_ROOT}/exports/v1 --dataset-version thai_spatial-v1
modal run scripts/modal_train.py --stage sft \
    --config configs/sft/qwen3.5-4b-vl-thai-spatial.yaml \
    --dataset ${HALO_DATA_ROOT}/exports/v1/halo/sft/train.jsonl --run-name qwen35-4b-sft --gpus 1
modal run scripts/modal_train.py --stage sft \
    --config configs/sft/nemotron-3.5-super-vl-ep8-thai-spatial.yaml \
    --dataset ${HALO_DATA_ROOT}/exports/v1/halo/sft/train.jsonl --run-name nemotron-sft --gpus 8
```

Brev was never authenticated, so no run used it. The hero and recovery runs use HF Jobs
(one H200): launch the Halo image there and run the same `torchrun` command against the same
exported dataset. Record the GPU type for the submission manifest (`run.hardware`).

### 8. Evaluate one model in one command

```bash
# Base model (natural answers get lenient accuracy credit; compliance stays low)
python -m scripts.evaluate --model <base-hub-id> --base-url http://localhost:8000/v1 \
    --qa data_store/eval/qa.jsonl --images data_store/eval/images.jsonl --split test --seed 0 \
    --output-dir /scratch/eval/base-seed0 --text-only-baseline
# Trained model (same data; repeat --seed 0/1/2 for the 3-seed comparison)
python -m scripts.evaluate --model /runs/thai-spatial-sft --base-url http://localhost:8001/v1 \
    --qa data_store/eval/qa.jsonl --images data_store/eval/images.jsonl --split test --seed 0 \
    --output-dir /scratch/eval/trained-seed0 --text-only-baseline \
    --training-state /runs/thai-spatial-sft/checkpoint-*/trainer_state.json
# Offline scoring from saved predictions (no server):
python -m scripts.evaluate --model demo --predictions preds.jsonl --qa qa.jsonl --images images.jsonl \
    --split test --seed 0 --output-dir /scratch/eval/offline
```

Writes per-row predictions/metrics, `metrics.json` (accuracy strict/lenient by
domain, difficulty, task type, relation family and language; compliance;
joint accuracy+compliance; text-only shortcut delta; answer-prior baseline) and a
`run_record.json` (dataset version/hashes, seed, model id/revision, prompt
version, training metrics from `trainer_state.json`).

## LANTA (data + inference host)

The full dataset lives on LANTA's Lustre filesystem, under the `swattana` VLM team
tree, because LANTA also runs the GPU detection/inference and later evaluation:

```
/project/lt200525-supera/teams/vlm/swattana/halo-private/
├── env/                     Python 3.12 project environment (uv)
├── data/                    THAI_SPATIAL_DATA_ROOT: images, scenes, QA, exports
│   ├── images.jsonl         accepted ImageRecords
│   ├── thai_scenes.jsonl    Grounding DINO + Depth Anything scene graphs
│   ├── general_scenes.jsonl Open Images sidecar scene graphs
│   ├── thai_qa.jsonl        verified Thai QA for Thai photos
│   ├── general_qa.jsonl     verified Thai QA for general photos
│   ├── all_qa.jsonl         merged, split-assigned QA records
│   └── exports/full-v1/     HF dataset repo + Halo SFT/offline-GRPO rows
├── jobs/lanta_annotate.sbatch   GPU annotation (Grounding DINO + Depth Anything V2)
└── scripts/{lanta_start,lanta_after,lanta_fix_group,lanta_prefetch_models}
```

LANTA rules this project follows (from the team runbook): the **transfer node**
(`ssh lanta-transfer`) is the only node with internet, so collection, model caching
and preprocessing run there; the **login node** (`ssh lanta`) submits Slurm jobs;
compute nodes are offline. Every file must carry group `lt200525`, not the personal
group, or it consumes the 100 GB personal quota instead of the 5 TB project quota.

```bash
ROOT=/project/lt200525-supera/teams/vlm/swattana/halo-private

# Deploy code from the workstation (the LANTA checkout is disposable; the repo is
# the source of truth) and repair group ownership:
rsync -az --exclude '.venv/' --exclude 'data_store/' --exclude '__pycache__/' \
  projects/thai_spatial/ lanta-transfer:$ROOT/
ssh lanta-transfer "cd $ROOT && bash scripts/lanta_fix_group.sh ."

# Environment (once):
ssh lanta-transfer "cd $ROOT && UV_CACHE_DIR=\$PWD/.uv-cache \
  UV_PYTHON_INSTALL_DIR=\$PWD/.uv-python /project/lt200525-supera/teams/vlm/swattana/thaivlm/.bin/uv \
  venv --python 3.12 env && UV_CACHE_DIR=\$PWD/.uv-cache \
  /project/lt200525-supera/teams/vlm/swattana/thaivlm/.bin/uv pip install \
  --python env/bin/python -e '.[data,dev]'"

# Cache the annotation models in the shared HF cache (transfer node, internet):
ssh lanta-transfer "cd $ROOT && HF_HOME=/project/lt200525-supera/shared/hf \
  /project/lt200525-supera/teams/vlm/swattana/thaivlm/env/bin/python scripts/lanta_prefetch_models.py"

# Start (or resume) the Open Images general collection (LANTA egress is throttled by
# Wikimedia, so Thai images are collected on a second host and merged):
ssh lanta-transfer "cd $ROOT && PILOT_CONFIG=configs/data/pilot_general_val.yaml bash scripts/lanta_start.sh"
ssh lanta-transfer "cd $ROOT && nohup setsid env/bin/python -u -m scripts.collect \
  --source open_images --config configs/data/collect_general_test.yaml \
  --data-root $ROOT/data_test --limit 13000 --run-id general-test-lanta \
  > data_test.log 2>&1 &"

# Thai set: two disjoint query shards on two egress IPs (Wikimedia allows roughly one
# thumbnail per two seconds per IP). Shard A on a workstation, shard B on LANTA:
python -m scripts.collect --source wikimedia_commons \
  --config configs/data/collect_thai_a.yaml --data-root data_store/thai_a --limit 12000
ssh lanta-transfer "cd $ROOT && nohup setsid env/bin/python -u -m scripts.collect \
  --source wikimedia_commons --config configs/data/collect_thai_b.yaml \
  --data-root $ROOT/data_thai_b --limit 12000 --run-id thai-b-lanta > data_thai_b.log 2>&1 &"

# Merge the shards into the canonical data root (content-addressed, resumable):
python -m scripts.merge_datasets --source data_store/thai_a --target <LANTA data root>
ssh lanta-transfer "cd $ROOT && env/bin/python -m scripts.merge_datasets \
  --source data_thai_b --target data && env/bin/python -m scripts.merge_datasets \
  --source data_test --target data"

# Finalize: Open Images sidecar scene graphs + Thai GPU annotation + verified QA +
# group splits + combined HF/Halo export.
ssh lanta-transfer "cd $ROOT && nohup setsid bash scripts/lanta_finalize.sh \
  > data/logs/finalize.log 2>&1 &"



# Monitor:
ssh lanta-transfer "cd $ROOT && wc -l data/images.jsonl && tail -3 data/logs/overnight.log"
ssh lanta 'squeue -u swattana -o "%.10i %.22j %.2t %.10M"'
ssh lanta-transfer "cd $ROOT && sacct -j <job> --format=JobID,State,Elapsed -n -X"
```

Annotation details: `configs/data/annotation_gpu.yaml` selects the composite backend
(Grounding DINO tiny + Depth Anything V2 Small, both on CUDA) with confidence floors
matching real detector scores; `configs/data/generation_real.yaml` lowers the
question generator's evidence floors the same way, and the deterministic verifier
still rejects weak or ambiguous questions. `lanta_after.sh` writes
`data/exports/full-v1` (HF Parquet + dataset card + manifest, Halo SFT rows,
offline-GRPO rows pending scored rollouts).

The local `data_store/` under this repository is only a bounded pilot; the full
dataset is never committed and never synced back from LANTA.

## Full-set collection run (2026-12-09, LANTA)

Target: 25,000 Thai + 25,000 general real images (~3 verified QA each); the 50,000
rendered images are the teammate's pipeline. The run lives on LANTA under
`/project/lt200525-supera/teams/vlm/swattana/halo-private/data` (project group
`lt200525`, so it counts against the team's 5 TB quota, not a personal quota). Every
stage is resumable and reruns from the commands above.

**Outcome: 26,951 accepted images, 70,456 verified Thai QA records, exported as
`thai_spatial-full-20261209`.** The bounded 2K Thai pilot target is met (2,014
accepted) and the general set is complete (24,937 of 25,000).

| | count |
|---|---|
| accepted images | 26,951 (6.42 GB) |
| general real (Open Images v7 validation + test) | 24,937 |
| Thai real (Wikimedia Commons) | 2,014 |
| scene graphs | 26,947 (general 24,937; Thai 2,010) |
| scene-graph objects / relations | 201,261 / 949,185 |
| verified QA records | 70,456 (general 64,513; Thai 5,943) |
| QA task types | counting 27,890 · existence 22,417 · relative position 8,964 · logical composition 7,699 · multi-hop 1,996 · comparison 995 · depth order 426 · containment 69 |
| QA difficulty | easy 59,974 · medium 8,741 · hard 1,741 |
| group-level splits | train 56,480 · val 6,988 · test 6,988 |
| licenses | CC BY 2.0 25,355 · CC BY 3.0 197 · CC BY 4.0 455 · CC BY 2.5 10 · CC0 750 · public domain 184 |
| rejected candidates | 1,784 resolution · 52 near-duplicate · 42 too small · 11 format · 4 aspect ratio |

General images were downloaded through each Open Images image's Flickr 1024 px
rendition with the S3 object as a per-image fallback (the S3 bucket throttles
sustained bursts; Flickr's CDN does not share that limit), and annotated from the
dataset's own boxes. Thai images ran through Grounding DINO + Depth Anything V2 on an
A100 (30,876 objects, 138,948 relations). Collection ran 21:32-00:11 UTC, a Thai
top-up pass filled the pilot bound, and the finalize chain ran 01:43-02:07 UTC
(`data/logs/finalize2.log`).

**Thai gap and the CC BY-SA opt-in.** Wikimedia rate-limits this class of crawler to
roughly one thumbnail request per few seconds per egress IP, and ~75% of the Thai
category tree is CC BY-SA, which the strict first pass left out. The participant
approved the share-alike opt-in on 2026-12-09 for the private training corpus, so an
opt-in collection phase is now running from two egress hosts
(`configs/data/collect_thai.yaml`, `configs/data/collect_thai_optin_b.yaml`). Every
record keeps its license id, license URL and attribution, so any external release of
the dataset must be CC BY-SA 4.0; the dataset stays private until that release is
prepared and disclosed in the competition writeup.

**Export:** `data/exports/full-v1` (73 MB) holds `dataset_manifest.json`, the HF
dataset repo (`data/*.parquet`, 26,041 QA-covered images with a per-image attribution
card) and `halo/sft/{train,val,test}.jsonl` (70,456 rows, Halo's `messages` +
`images` schema, `conversation_field: messages` in the SFT recipes). Image paths are
absolute on LANTA; copy or re-root the image tree when the dataset moves hosts
(Modal; HF Jobs for the later runs). Offline-GRPO rows need generated/scored rollouts first; the exporter
writes them once `--completions` is supplied.

**Review kit:** `python -m scripts.build_qc_kit --data-root data \
--qa data/all_qa.jsonl --out data/qc --samples 200` writes a stratified bundle
(`records.json` with the full QA + image records, thumbnails and full-size previews)
plus a static HTML gallery. To rate and comment interactively, pull the bundle and
start the local review server:

```bash
bash scripts/qc_pull.sh                              # LANTA -> data_store/qc
python -m scripts.qc_review_server --bundle data_store/qc --port 8765
# open http://127.0.0.1:8765/ ; ratings/resume state: data_store/qc/ratings.jsonl
```

The page shows the photo, Thai question/answer/reasoning, every raw QA and image
field, a 1-5 quality rating, accept/unsure/reject verdict, quality flags and a
comment. Reviews append to `ratings.jsonl` (resumable) and the header's CSV link
exports them. `data/reports/contact_sheets/` holds the collector contact sheets
(131 pages for the general set).

## VLM-first question generation (pilot)

Manual QC of the deterministic generator (`qc_ratings.csv`: 168 exported rows, 14
reviewed) found the expected V1 failure modes: hallucinated/absent objects, missing
culturally relevant vocabulary, unnatural classifiers and Thai, meaningless existence
questions, tautological logic questions, nonsensical reference frames, invalid
size/depth assumptions and difficulty unrelated to spatial reasoning. Those are
structural problems, not template parameters, so the deterministic pipeline remains the
baseline and a VLM-first pipeline was added beside it.

### Architecture

```
image ─► generator (constitution V2.2 + typed operation chain + per-tier candidate quota)
        ─► deterministic checks (primitives/dependencies/difficulty, recognition-only,
                                unconstrained counting, answer leakage, tautology)
        ─► blind solver (image + question only, no generator answer; symbolic comparison)
        ─► independent critic (5 axes: meaningfulness, Thai quality, ambiguity, cultural grounding, spatial difficulty)
        ─► deterministic cross-check (exact geometry for rendered scenes is authoritative;
                                    detector annotations for real photos are advisory)
        ─► selection (best verified candidate per difficulty tier, different skills preferred;
                     every candidate and rejection reason preserved in vlm_candidates.jsonl)
        ─► QARecord (same answer ontology, difficulty taxonomy and RL verifier as the baseline)
```

- **Spatial primitives:** `thai_spatial/vlm/contracts.py` defines LOCATE, RELATE,
  COMPARE, FILTER, INTERSECT, EXCLUDE, COUNT, ORDER and TRANSFORM; each question carries
  numbered `operation_steps` with `depends_on` edges. Easy = one operation, medium = at
  least two composed operations, hard = at least three dependent operations or a
  supported perspective TRANSFORM or multiple constraints. Recognition, existence,
  unconstrained counting, tautologies and answer-leaking questions are rejected
  deterministically in `thai_spatial/vlm/selection.py`.
- **Candidate generation:** the next pilot defaults to 2 candidates per difficulty tier
  (6 per image; up to 9 supported) in one multimodal call, with targeted retries for
  missing skills/bands; fewer or image rejection are allowed.
  Selection keeps the best verified candidate per tier and prefers different spatial
  skills; all candidates, critic results and rejection reasons are written to
  `vlm_candidates.jsonl`.
- **Bulk generation:** `vlm_generate --shard-index/--shard-count` runs resumable shards;
  `scripts/vlm_bulk_generate.sh` launches them in parallel and
  `scripts/vlm_merge_shards.py` merges QA/candidate/rejection/stats artifacts.
- **Candidate-count ablation:** `scripts/vlm_candidate_ablation.py --candidates 1,2,3`
  compares 3/6/9-candidate configs on one fixed image subset, reports accepted
  QA/image, cost per accepted question, reasoning diversity and difficulty separation,
  and builds a filtered QC kit.
- **Constitution V2.2:** `prompts/vlm_question_constitution_v2.md` (loaded by
  `thai_spatial.vlm.prompts.load_constitution`; bump `CONSTITUTION_VERSION` when it
  changes). It explicitly bans the QC failures above and defines the image-level
  diversity and answerability rules.
- **Provider-agnostic client:** `thai_spatial/vlm/providers.py` — OpenAI-compatible
  chat-completions with base64 image parts for OpenRouter / Nebius Token Factory /
  Baseten / OpenAI, JSON-object or strict JSON-schema responses, retries with
  `Retry-After`, token + cost + latency accounting, encoded-image cache, per-request
  reasoning-token control, and keys from `OPENROUTER_API_KEY` / `NEBIUS_API_KEY` /
  `BASETEN_API_KEY`. The 200-image pilot ran on OpenRouter with
  `qwen/qwen4-35b-a3b` (vision + JSON, reasoning tokens off for speed); GLM-5.3-Flash
  truncated long JSON under always-on reasoning, and `zai-org/GLM-5.4` (Baseten/Nebius)
  or Gemini are the stronger final-pass candidates.
- **Thai-only language gate:** generation validates `question_th`, `answer_th`,
  `reasoning_th` and grounded labels before the solver/critic run. Vietnamese/Chinese
  diacritics, other scripts and untranslated lower-case Latin words are rejected and
  repaired once; a single malformed/mixed question no longer sinks the whole image
  (valid siblings are kept). Constitution V2.2 adds the same rule explicitly, plus
  concise native-Thai guidance (no repeated camera disclaimers, correct classifiers,
  physical size vs apparent image size vs image-plane position vs relative depth) and a
  ban on inferring brands or cultural identities from uncertain visual evidence.
- **Stages:** `generator.py` (structured output with one repair retry),
  `solver.py` (blind solve + symbolic/Thai-surface answer comparison), `critic.py`
  (independent five-axis review), `verification.py` (deterministic geometric
  cross-checks), `pipeline.py` (acceptance policy, threaded execution, per-image
  result cache, cost cap, stats).
- **Shared schema:** `QARecord.vlm` (optional `VlmProvenance`: constitution version,
  suitability, cultural relevance, evidence, spatial operations, generator/solver/
  critic call accounting and agreement, deterministic cross-check result) is in
  `schemas/v1/qa.schema.json`, and `GenerationInfo.method` gained `vlm_first`. The
  rendered pipeline supplies exact geometry; the same VLM fields plus
  `deterministic_crosscheck.authority: "exact"` let its records verify under exact
  geometry, which takes precedence over VLM consensus. The deterministic records
  leave `vlm` null.
- **Provenance vs cultural relevance:** `thai_spatial/data/provenance.py` +
  `scripts/audit_thai_provenance.py` audit collection provenance separately from the
  VLM's visual cultural reading. Current run: 2,236 Thai images, 1,687 supportable
  provenance (75.5%); flags: `no_thai_evidence` 209, `weak_category_only` 333,
  `non_thai_geo` 81, `script_without_geo` 145; 47 `general_real` images carry Thai
  evidence and are flagged.
- **Old/new QC comparison:** `scripts/vlm_build_comparison.py` pairs old deterministic
  and new VLM questions for the reviewed images, `scripts/build_qc_kit.py
  --comparison` builds the bundle and `scripts/qc_review_server.py` renders both
  columns with per-variant ratings, old/new/equal preference, flags, comments and CSV
  export.

### Thai acquisition expansion (2026-12-09)

The Thai image pool is being expanded with licence-verified, provenance-recorded
collectors writing to separate `data_acq/*` roots and merged only after validation:

- **YFCC100M**: all 13,054 licence-allowed Thai metadata rows attempted; **10,887
  unique images added** to the main collection, 2.1 GB, BY 6,804 / BY-SA 4,083, all
  GPS-inside-Thailand. Rejections: 1,251 HTTP 404, 742 resolution, 131 HTTP 410, etc.
- **Wikimedia GeoSearch/category expansion**: running to a 6,500 cap, GPS-inside-Thailand
  evidence, CC BY-SA opt-in partition tracked.
- **Openverse Thai location×scene**: running to a 3,500 cap, anonymous budget, place-name
  evidence, Wikimedia-rehosted URLs skipped to avoid rate-limit stalls. The Openverse
  rows enter as a tracked `license.decision=opt_in` partition (aggregator claims) and
  are merged only with `--accept-opt-in`.
- **Gapminder Dollar Street**: 5 Thai families, 277 CC BY 4.0 photos; **276 unique images
  added** (one visually identical duplicate skipped), country-level provenance only —
  Dollar Street publishes no photo coordinates, so none are recorded. Attribution is
  `Photo by Jonathan Taylor, Gapminder Dollar Street, CC BY 4.0` on every record; the
  manual licence check is what makes `dollar_street` a trusted licence source.
- **iNaturalist (Thailand)**: 3,182 CC-BY/CC0 photos selected from GeoReSeT index rows,
  with the observer name and per-photo licence enriched from iNaturalist's own open-data
  metadata; **2,473 unique images added** (2,197 CC BY + 276 CC0), every one
  GPS-inside-Thailand, with the collector's attribution line kept verbatim. Excluded:
  165 index rows outside Thailand's bounding box (the GeoReSeT iNaturalist index is a
  5.5–20.5 N x 97.0–106.0 E rectangle wider than the country), 399 generated audio
  spectrograms (iNaturalist renders sounds on a fixed 2000x1000 canvas, so those files
  are not photographs of Thai places; `--include-audio-spectrograms` keeps them), one
  photo re-licensed CC-BY-NC after the index was built, 46 exact duplicates and 98
  perceptually identical copies. Coordinates are the source observation's; the index
  records no accuracy, so no precision is invented.

Current main pool: **50,172 images — 25,235 Thai + 24,937 general** (`data/images.jsonl`);
the Wikimedia/Openverse runs continue toward their caps and their remaining rows merge
resumably with the same tool.

Merge tooling: `scripts/merge_dollar_street.py` and `scripts/merge_inaturalist.py`
normalize their acquisition into schema-valid records first, re-deriving every licence
through the allowlist; `scripts/merge_acquired_images.py` validates every record/licence
and every appended row against the image schema, verifies file hashes, deduplicates
exact copies by image id/source key/SHA-256 and near copies by dHash/pHash against the
target and other sources, copies files and appends records atomically with a backup.
New images still need scene graphs and QA generation before they enter a training
dataset.

### Revised pilot: typed primitives and candidate tiers

`zai-org/GLM-5.3-Flash` on Baseten is the configurable default teacher
(`provider`/`models` in `configs/data/vlm_generation.yaml`); earlier GLM reviewed-image
generations stay in `data/vlm_reviewed_glm` as the baseline and are never rewritten.
The revised pilot adds typed operation chains and difficulty invariants
(`thai_spatial/vlm/contracts.py`, `thai_spatial/vlm/selection.py`), three candidates per
difficulty tier by default (up to nine per image) in one multimodal request, blind
solving and five-axis criticism for every candidate, per-tier selection with a
different-skill preference, and a candidate artifact (`vlm_candidates.jsonl`) that keeps
every candidate and rejection reason. The comparison export carries symbolic/Thai
answers, difficulty, task type, reasoning primitives and dependencies, generator
reasoning, solver/verifier answers, model ids, image paths/source URLs, critic results,
candidate status and config label, with filters by config/model/domain/difficulty/
skill/status.

Run the three/six/nine-candidate comparison on a fixed reviewed subset:

```bash
python -m scripts.vlm_candidate_ablation \
  --pilot-file data/vlm_pilot/reviewed_images.jsonl --pilot-dir data/vlm_pilot \
  --old-qa data/vlm_pilot/reviewed_old_qa.jsonl --data-root data \
  --preview-dir data/vlm_pilot/images --config configs/data/vlm_generation.yaml \
  --out-dir data/vlm_ablation_glm --candidates 1,2,3 --concurrency 2
```

For bulk generation across images, shard the pilot and merge the artifacts:

```bash
scripts/vlm_bulk_generate.sh data/vlm_pilot/full_pilot.jsonl data/bulk 8 2 \
  baseten zai-org/GLM-5.3-Flash 3
# each shard writes data/bulk/shard-N; merged artifacts land in data/bulk/merged
```

### Candidate-count ablation (fixed reviewed subset, GLM-5.3-Flash)

Fourteen reviewed images, same prompts and verification, only the per-tier candidate
quota changes (`data/vlm_ablation_glm/report.md`):

| config | accepted Q | Q/image | candidates | selected | cost | cost/accepted Q | reasoning diversity | selected bands |
|---|---|---|---|---|---|---|---|---|
| candidates_3 (1/tier) | 7 | 0.50 | 35 | 7 | $0.0219 | $0.00312 | 3 | easy 5, medium 2 |
| candidates_6 (2/tier) | 16 | 1.14 | 70 | 16 | $0.0391 | $0.00245 | 8 | easy 9, medium 5, hard 2 |
| candidates_9 (3/tier) | 15 | 1.07 | 60 | 15 | $0.0347 | $0.00231 | 6 | easy 6, medium 5, hard 4 |

Larger candidate pools buy compositional and hard questions that the 3-candidate config
never produced, and lower cost per accepted question; six and nine candidates are close
on yield, with six currently the best yield/diversity balance on this small subset. The
pilot default stays at three per tier (up to nine) as specified; the comparison export
marks every selected/rejected candidate so manual review can choose the production
config. A QC bundle with all three configs (140 pairs, filterable by config/model/domain/
difficulty/skill/status) is built at `data/vlm_ablation_glm/qc_kit`.

### Incremental revision: affordance, grounding, repair and funnel accounting

The next revision adds four independently tested stages:

- **Image affordance first** (`thai_spatial/vlm/affordance.py`): the generator reports
  distinguishable objects, relations, depth layers, unique references and compositional
  opportunities before proposing candidates; a deterministic policy admits only the
  bands and skills the evidence supports (simple images earn easy only) and rejects
  unsupported claims.
- **Entity-reference grounding** (`thai_spatial/vlm/reference_grounding.py`): generator
  and blind solver independently name the objects/attributes they resolved (optional
  normalized bbox/point); a soy-sauce vs fish-sauce conflict triggers review even when
  both answer LEFT. Selected baseline rows have this exact failure mode.
- **Bounded repair** (`thai_spatial/vlm/repair.py`): one targeted repair for recoverable
  wording/ambiguity/classifier/answer-contract failures; truth- or evidence-changing
  edits are reverted, and original/repaired versions are both recorded.
- **Validation funnel** (`thai_spatial/vlm/funnel.py`): ten ordered stages with attempted/
  survived/rejected counts, recoverable vs non-recoverable codes, per-stage token/cost and
  a precheck-vs-solver split; `scripts/vlm_funnel_report.py` reproduces the analysis from
  the preserved artifacts.

The frozen-pool solver comparison (`scripts/vlm_solver_comparison.py`, 207 candidates,
no regeneration) evaluated GLM-5.3-Flash and Qwen4 independently:

| solver | valid responses | exact agreement | normalized agreement | entity agreement | ambiguity rate | cost | mean latency |
|---|---|---|---|---|---|---|---|
| GLM-5.3-Flash (rerun) | **206/207** | **72.3%** | 5.3% | 54.4% | 44.2% | $0.051 | 8.5 s |
| Qwen4 (rerun) | 203/207 | 57.6% | 7.4% | 46.8% | 1.5% | $0.017 | 3.7 s |

The earlier 59%-valid GLM number was a Baseten HTTP-429 artifact, not a JSON-reliability
result; the rerun is the number to use. GLM self-reports far more ambiguity and agrees
with the GLM generator more often (partly same-family correlation); Qwen is the cheaper,
faster independent second opinion but is overconfident and phrase-sensitive on labels.
The comparison does not measure truth: the 207-candidate pool is 90% rejected by the
pipeline, so human QC of `data_store/human_qc.csv` is required.

Diagnostics (do not iterate prompts until reviewed):
- `data_store/affordance_diagnostics.md` — five-config funnel, per-candidate affordance
  decisions, 10/38 solver-response explanation (25 deterministic prechecks + 3 critic
  failures), hard/soft classification.
- `data_store/independent_review.md` — independent audit with corrected numbers and
  confounds (solver swap, stale first-run metrics, quota bypass).
- `scripts/validator_qc.py` — human labeling UI at http://127.0.0.1:8770/ (local bundle
  `data_store/qc_validator`); labels export to CSV.
- `scripts/validator_metrics.py` — precision/recall/cost report; currently
  `insufficient_labels` (0 correctness labels) and will populate from the UI export.
- Hard/soft classification (`validation_policy.py`), canonical entity IDs/aliases
  (`entity_registry.py`), advisory affordance (no band veto) and bounded repair
  (`repair.py`) are implemented; difficulty-band mismatches are reclassified instead of
  rejected, and Thai/difficulty-only critic failures are scored as soft quality.

### Controlled comparison on the same 14 reviewed images

Four variants, same images and prompts, GLM-5.3-Flash generator on Baseten, six
candidates per image unless noted; the revised variants add semantic answer contracts,
three-axis difficulty, skill sampling, and role-separated blind solving. Full QC bundle
with all four variants: `data/qc_kit_variants`.

| variant | accepted Q | images with Q | bands | skills (selected) | candidates | cost | cost/accepted Q |
|---|---|---|---|---|---|---|---|
| baseline (pre-revision, 6 candidates) | 16 | 12 | easy 9, medium 5, hard 2 | untagged | 70 | $0.0391 | $0.00245 |
| contract + difficulty only | 8 | 7 | easy 7, medium 1 | untagged | 62 | $0.0255 | $0.00319 |
| + skill-conditioned generation | 6 | 6 | easy 4, medium 2 | conditional_counting 2, relative_position 3, spatial_comparison 1 | 74 | $0.0308 | $0.00513 |
| + cross-model blind solver (Qwen) | 6 | 6 | easy 3, medium 2, hard 1 | conditional_counting 3, relative_position 1, spatial_comparison 2 | 71 | $0.0296 | $0.00493 |
| + image affordance conditioning | 4 | 4 | easy 3, medium 1 | conditional_counting 1, relative_position 2, spatial_comparison 1 | 51 | $0.0253 | $0.00632 |
| + affordance + bounded repair | pending provider-rate-limit retry | | | | | | |

The revision is deliberately stricter: it rejects the QC-export problems the baseline
had accepted (8 of the 38 baseline selected rows carry a band the three-axis policy does
not support; answer contracts catch ordered truths for single-entity questions,
compound questions, reason-shaped label answers and non-normalizable natural answers).
The baseline therefore has the most questions, while the revised variants spend more per
accepted question and expose skill/difficulty coverage; human review decides whether the
quality gain is worth the yield. No full-scale generation was launched.

### Pilot

```bash
# 1) Reviewed images + 100 Thai / 100 general stratified by scene complexity
python -m scripts.vlm_pilot --data-root data --qc-ratings qc_ratings.csv \
    --out-dir data/vlm_pilot --thai 100 --general 100 --copy-images
# 2) Resolve models/limits and estimate cost without API calls
python -m scripts.vlm_generate --pilot-file data/vlm_pilot/pilot_images.jsonl \
    --data-root data --preview-dir data/vlm_pilot/images --dry-run
# 3) Live pilot (requires a provider key; bounded by max_cost_usd)
#    Put it in the gitignored .secrets/vlm.env as OPENROUTER_API_KEY=... (or export it).
export OPENROUTER_API_KEY=...
python -m scripts.vlm_generate --pilot-file data/vlm_pilot/pilot_images.jsonl \
    --data-root data --preview-dir data/vlm_pilot/images --out-dir data/vlm_pilot_out
# 4) Old/new comparison in the QC server
python -m scripts.vlm_build_comparison --pilot-dir data/vlm_pilot \
    --old-qa data/vlm_pilot/reviewed_old_qa.jsonl --new-qa data/vlm_pilot_out/vlm_qa.jsonl \
    --out-dir data_store/qc_compare
python -m scripts.build_qc_kit --comparison data_store/qc_compare/comparison.jsonl \
    --out data_store/qc_compare_kit
python -m scripts.qc_review_server --bundle data_store/qc_compare_kit --port 8766
```

Unattended variant: `bash scripts/lanta_vlm_overnight.sh` on LANTA runs the Qwen4
baseline, the GLM reviewed-images pass, the full GLM pilot, then builds both comparison
kits; keys come from `.secrets/vlm.env` (mode 600, never committed).

**Pilot result (200 images, OpenRouter, `qwen/qwen4-35b-a3b`, reasoning tokens off).**

| metric | result |
|---|---|
| images processed | 200 (100 Thai, 100 general; all 14 reviewed images included) |
| images accepted (≥1 verified question) | 29 (14.5%) |
| image rejections | `image_unsuitable` 38, `generation_failed` 38 (contract/JSON truncation), remaining 95 suitable images produced no question that passed all gates |
| questions attempted / accepted | 370 / 32 (0.16 per image) |
| critic rejections | 271 — `spatial_difficulty` 234, `meaningfulness` 114, `ambiguity` 80, `thai_quality` 73, `cultural_grounding` 16 |
| other question rejections | `solver_failed` 36, `solver_disagreement` 16, `critic_failed` 15 |
| generator–solver agreement | 32/32 accepted agree; 16 disagreements rejected |
| task types (accepted) | depth_order 12, relative_position 9, spatial_counting 9, logical_composition 1, multi_hop 1 |
| difficulty (accepted) | easy 9, medium 15, hard 8 |
| cultural vocabulary | 77 distinct Thai grounded labels; 100% Thai-script questions |
| cost / tokens | **$0.19**, 969K input / 371K output tokens, 815 calls (cap $5) |

Overnight LANTA follow-up (same gate, two models):

| run | images accepted | accepted questions | dropped invalid questions | cost | notes |
|---|---|---|---|---|---|
| Qwen4 full 200 (fast baseline) | 27/200 (13.5%) | 31 | 115 (mixed-language/contract) | $0.157 | 40 unsuitable, 2 generation failures; depth_order 20, counting 6 |
| GLM-5.3-Flash reviewed 14 (quality) | 11/14 (78.6%) | 21 | 0 | $0.021 | all Thai-only; task mix relative_position 9, counting 8, perspective 2 |
| GLM-5.3-Flash full 200 | rerunning after a cache/record validation fix | — | — | — | Baseten ~15 RPM, so this is the slow unattended pass |

The GLM reviewed pass is the linguistic-quality evidence: samples are idiomatically
Thai and spatially meaningful (wheel/front alignment, billboard height, painted-portrait
left/right, wooden-house position). Qwen4 produced useful yield but its mid-sentence
language switching was caught and dropped by the gate. Comparison kits for manual QC
are `data/qc_kit_glm` (21 old/new pairs) and `data/qc_kit_qwen`; the summary is
`data/reports/vlm_overnight_summary.json`.

Reviewed-image comparison: **14 old/new pairs**, one per reviewed image (accepted new
question where one survives; otherwise the pipeline's generated-but-rejected question or
its image-rejection reason), served by `qc_review_server` on port 8766. The main
remaining quality signals are language mixing in some generated questions (Thai mixed
with English/Vietnamese), a high critic rejection rate for non-spatial/meaningless
questions, and contract failures from label answers/JSON truncation. Those are the next
iteration targets — the pilot is for manual review before any paid scaling.

Tests: the full CPU suite (1,124 tests at the last full run) includes provider
round-trips against a local fake server, generator repair, solver blindness, critic
rejection, exact-geometry precedence, cache resume, cost cap, provenance audit and the
QC comparison UI.

## Implemented vs. scaffolded

| Area | State |
|---|---|
| Versioned schemas + JSON Schema | implemented, contract-tested |
| Real-image collectors (Wikimedia, Openverse, Open Images, Flickr) | implemented; full-set overnight run of 26,761 images recorded above |
| Download/validate/dedup/manifests/contact sheets | implemented with tests |
| Annotation backends | sidecar + synthetic implemented and tested; Grounding DINO / SAM 2 / Depth Anything V2 adapters wired but only runnable on a GPU host with the model dependencies |
| Scene graph + affordance + difficulty | implemented and tested |
| Program-first Thai QA + verifier (deterministic baseline) | implemented and tested (9 task types) |
| VLM-first QA pipeline (generator, blind solver, critic, cross-checks, candidate selection) | implemented and tested; GLM-5.3-Flash default teacher; revised 3/6/9 pilot awaits manual review |
| Thai reward | implemented, adversarial-tested |
| Halo SFT/offline-GRPO exports and configs | implemented; configs statically validated against Halo sources (one-step GPU smoke still recommended) |
| Eval harness | implemented, strict/lenient + shortcuts + run records |
| Modal deployment | implemented; not executed here |
| Training runs, checkpoints, HF publication | **not run** — require GPUs, accounts and the participant's approval |

## Ownership boundaries

- **This project (participant-owned):** real-image collection, contracts, QA
  generation/verification, rewards, exports, Halo configs, evaluation, Modal
  deployment.
- **Rendered-image pipeline (teammate-owned):** produces `ImageRecord` and
  `SceneGraph` JSONL against the same versioned schemas (exact 3D geometry
  allowed). No teammate code lives in this directory.
- **Halo:** consumed as-is; no files under `halo/`, `scripts/` at the repository
  root or `agent-docs/` are modified by this project.

## Known limitations / remaining work

- Halo's online GRPO refuses image prompts; image RL therefore uses offline GRPO
  with data-side rollout generation and reward scoring. No online LLM judge is
  used.
- Real photos carry ordinal relative depth only, so questions never make metric
  claims; depth/perspective questions require annotated depth.
- Thai photos were annotated on LANTA with Grounding DINO + Depth Anything V2
  (`configs/data/annotation_gpu.yaml`); Open Images general images use their own
  boxes. Four Thai photos failed annotation and have no scene graph.
- Thai collection is rate-limited by Wikimedia per egress IP and by the strict
  license allowlist (see the full-set section), so the Thai set is 1,824 images;
  the rendered pipeline and the general set cover the scale target.
- Thai label coverage comes from `thai_spatial/thai_labels.py`; unmapped detector
  labels keep an English fallback and the verifier rejects Thai questions that
  would contain them.
- Existence questions are positive-only (the scene graph is not closed-world);
  SET questions have no grounded Thai template yet even though the DSL/renderer
  support them.
- Collections and exports are gitignored under `data_store/`; the full set lives
  on LANTA, only code, configs and records under `schemas/` are committed.
- CC BY-SA is opt-in and was approved for the private training corpus on
  2026-12-09; the strict corpus recorded so far is fully permissive. Any external
  release of the opt-in data must be CC BY-SA 4.0 with attribution.

## Tests

```bash
.venv/bin/pytest -q          # full CPU suite (unit, contract, end-to-end)
.venv/bin/ruff check thai_spatial scripts tests
```

The suite includes an end-to-end test (`tests/test_end_to_end.py`) that runs
synthetic scenes through generation, the reward round-trip (including
ORDERED/SET `symbolic_surfaces`), Halo row export, HF export and the evaluation
CLI, plus collector→annotation sidecar contract tests.

## Frozen real-image data workstream (2026-12-12)

**Status:** REAL-IMAGE DATA WORKSTREAM COMPLETE; POST-TRAINING WAITING FOR RENDERED DATASET.

The frozen real-image partition is published privately at
[SmartWhatt/thai-spatial-real-frozen](https://huggingface.co/datasets/SmartWhatt/thai-spatial-real-frozen),
revision `0262f5c14eed9ffda4d4656513187aa7a73d41f9`. It is **private** and must
remain private. No further paid image generation, grounding or bulk annotation is
authorized.

- 15,843 annotated images; 3.0 GB self-contained Parquet package
- 30,340 training-eligible QA; 34 contract-invalid questions in a separate audit table
- 28,446 Thai / 1,828 general / 66 Thai-context QA
- structural difficulty: 5,459 elementary / 24,033 intermediate / 848 compositional
- heuristic high-confidence subset: 30,335 rows (not human-verified correctness)
- elementary balanced: 775 rows; compositional: 751 rows; Tier B ablation: 30,340 rows
- train / validation / test: 24,929 / 2,772 / 2,639 QA, grouped by near-duplicate group
- the 34 invalid symbolic records are excluded from default training and preserved in
  `audit/excluded_symbolic_invalid.parquet`

Generation stopped at the Mistral credit limit. The remaining 32,672 inventory
images were not annotated. The dataset is synthetically annotated; all accepted
questions are automated Tier B verifier accepts, not human ground truth. No 95%
accuracy claim is made. Empirical difficulty is unset until policy rollouts exist.

### Loading

```python
from datasets import load_dataset, Image
repo = "SmartWhatt/thai-spatial-real-frozen"
images = load_dataset(repo, "images", split="train")
qa = load_dataset(repo, "qa", split="train")
audit = load_dataset(repo, "audit", split="train")
images = images.cast_column("image", Image())
train = qa.filter(lambda row: row["split"] == "train")
```

The QA table carries `split` and subset-membership booleans
(`heuristic_high_confidence`, `elementary_balanced`, `compositional`,
`tier_b_ablation`); subsets are views, not duplicated image copies. QA joins to
images by `image_id`. The image column is encoded as `{bytes, path}` and should be
cast to `datasets.Image()` as above.

### Training readiness

- SFT-VLM high-confidence config:
  `configs/sft/qwen3.5-4b-vl-thai-spatial-hero-high.yaml`
- Shared-schema `QARecord` + `ImageRecord` files and Halo SFT rows were validated
  locally (59,381 rows, 0 invalid image paths) before the freeze.
- No SFT, rollout generation, reward computation or RL training was launched.
- RL plan: rendered-only baseline; rendered + heuristic high-confidence real at
  75/25; rendered + broader real at 60/40 (ablation only). See
  `data/hero_training/rl_experiments.json` in the LANTA working tree.
- The rendered partition is teammate-owned and not present in this checkout; it is
  required before combined post-training.

The complete handoff report, audit and subset manifests are kept outside Git under
`data_store/hero_training_readiness.md`, `data/hero_frozen/` and
`data/hero_training/` on the LANTA working tree.
