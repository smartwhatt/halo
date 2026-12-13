#!/usr/bin/env bash
# The judge-shaped rerun check: one pass per side on a mixed 40-row sample, from a clean export.
#
#   bash competition/hero-20261213/repro/run_rerun.sh <code-commit>
#
# This is the shape of `run.command`: one model per invocation, a bounded sample, no token once
# the model and eval data are public. The sample is every twentieth row of the frozen selection
# (`--stride 20 --limit 40`: 20 real-photo + 20 rendered), so a small rerun still covers both
# sources instead of only the document's real-photo prefix.
set -euo pipefail

code_commit=${1:?usage: run_rerun.sh <code-commit>}
root=/workspace
repro="$root/competition/hero-20261213/repro"
work=${SMOKE_WORK_DIR:-/tmp/repro-rerun}
export HF_HOME="$work/hf"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$work"

echo "[rerun] start $(date -u +%FT%TZ) code=${code_commit}"
python - <<'PY'
from importlib.metadata import version
import torch, transformers
print(f"[rerun] halo={version('halo')} torch={torch.__version__} transformers={transformers.__version__}")
PY
python "$repro/fetch_inputs.py" --work-dir "$work" --with-base
echo "[rerun] inputs ready $(date -u +%FT%TZ)"
python "$repro/build_clean_val.py" --qa-dir "$work/dataset/qa" --out-dir "$work/clean" | tee "$work/clean-report.json"

python "$repro/evaluate_clean.py" \
  --clean-doc "$work/clean/clean_combined_val.json" \
  --image-dir "$work/dataset/images" \
  --model "$work/model" --model-revision cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511 \
  --config "$root/projects/thai_spatial/configs/eval/combined.yaml" \
  --out-dir "$work/out/trained-40mix" --label trained-40mix \
  --limit 40 --stride 20 --batch-size 8 \
  --code-commit "$code_commit" --run-id "rerun-${code_commit:0:12}"
echo "[rerun] trained pass done $(date -u +%FT%TZ)"

python "$repro/evaluate_clean.py" \
  --clean-doc "$work/clean/clean_combined_val.json" \
  --image-dir "$work/dataset/images" \
  --model "$work/base" --model-revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --config "$root/projects/thai_spatial/configs/eval/combined.yaml" \
  --out-dir "$work/out/base-40mix" --label base-40mix \
  --limit 40 --stride 20 --batch-size 8 \
  --code-commit "$code_commit" --run-id "rerun-${code_commit:0:12}"
echo "[rerun] base pass done $(date -u +%FT%TZ)"
echo "[rerun] done $(date -u +%FT%TZ)"
