#!/bin/bash
#SBATCH --account=lt200525
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=halo-thai-annotate
#SBATCH --output=/project/lt200525-supera/teams/vlm/swattana/halo-private/data/logs/annotate-%j.out

# Annotate collected Thai images with Grounding DINO (detection) + Depth Anything V2
# Small (relative depth), then build scene graphs. Runs on a LANTA A100 with the
# team's GPU environment; models come from the shared HF cache because compute nodes
# are offline. Resumable: images already present in data/thai_scenes.jsonl are skipped.
#
# Submit from any LANTA node with Slurm access:
#   sbatch jobs/lanta_annotate.sbatch
# Optional overrides via --export: LIMIT, EXTRA_ARGS.

set -euo pipefail
ROOT="${HALO_ROOT:-/project/lt200525-supera/teams/vlm/swattana/halo-private}"
DATA="${THAI_SPATIAL_DATA_ROOT:-$ROOT/data}"
ENV_PY="${THAIVLM_ENV_PY:-/project/lt200525-supera/teams/vlm/swattana/thaivlm/env/bin/python}"
LIMIT="${LIMIT:-}"          # e.g. LIMIT=12 for a smoke run
EXTRA_ARGS="${EXTRA_ARGS:-}"

export HOME="$ROOT/.mamba-home"
export XDG_CACHE_HOME="$HOME/.cache"
export HF_HOME="/project/lt200525-supera/shared/hf"
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_XET=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT"
mkdir -p "$HOME" "$DATA/logs" "$DATA/reports" "$XDG_CACHE_HOME/torch/kernels"

cd "$ROOT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$ENV_PY" - "$DATA" <<'PY'
import json
import sys
from pathlib import Path

data = Path(sys.argv[1])
rows = []
for line in (data / "images.jsonl").read_text(encoding="utf-8").splitlines():
    if line.strip() and json.loads(line)["domain"] == "thai_real":
        rows.append(line)
out = data / "thai_images.jsonl"
out.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
print(f"thai images to annotate: {len(rows)}")
PY

LIMIT_ARGS=()
if [ -n "$LIMIT" ]; then LIMIT_ARGS=(--limit "$LIMIT"); fi

# Smoke first: 12 images, proving detection + depth + scene-graph construction on this
# GPU before the full resumable pass.
"$ENV_PY" -m scripts.annotate \
  --images "$DATA/thai_images.jsonl" \
  --output "$DATA/thai_scenes_smoke.jsonl" \
  --data-root "$DATA" \
  --config configs/data/annotation_gpu.yaml \
  --limit 12 \
  --max-errors 12 \
  --stats "$DATA/reports/thai_annotation_smoke.json" \
  ${EXTRA_ARGS}

if [ -n "$LIMIT" ]; then
  echo "LIMIT set: smoke pass only, skipping the full resumable pass"
  exit 0
fi

"$ENV_PY" -m scripts.annotate \
  --images "$DATA/thai_images.jsonl" \
  --output "$DATA/thai_scenes.jsonl" \
  --data-root "$DATA" \
  --config configs/data/annotation_gpu.yaml \
  --max-errors 200 \
  --stats "$DATA/reports/thai_annotation_stats.json" \
  ${EXTRA_ARGS}

date -u +"%Y-%m-%dT%H:%M:%SZ" > "$DATA/reports/thai_annotate_done.flag"
echo "annotation done"
