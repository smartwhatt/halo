#!/usr/bin/env bash
# Bounded H200 reproduction smoke from a clean export of the repository.
#
#   bash competition/hero-20261213/repro/run_smoke.sh <code-commit>
#
# The submit wrapper unpacks the code bundle at /workspace, so this script only fetches the
# pinned inputs, rebuilds the frozen clean-validation selection, generates and scores 40 rows
# through the project's evaluator, and uploads the result to the private job dataset.
set -euo pipefail

code_commit=${1:?usage: run_smoke.sh <code-commit>}
root=/workspace
repro="$root/competition/hero-20261213/repro"
work=${SMOKE_WORK_DIR:-/tmp/repro-smoke}
export HF_HOME="$work/hf"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$work"

echo "[smoke] start $(date -u +%FT%TZ) code=${code_commit}"
python "$repro/fetch_inputs.py" --work-dir "$work"
echo "[smoke] inputs ready $(date -u +%FT%TZ)"
python "$repro/build_clean_val.py" --qa-dir "$work/dataset/qa" --out-dir "$work/clean" | tee "$work/clean-report.json"
echo "[smoke] clean selection ready $(date -u +%FT%TZ)"
python "$repro/evaluate_clean.py" \
  --clean-doc "$work/clean/clean_combined_val.json" \
  --image-dir "$work/dataset/images" \
  --model "$work/model" \
  --model-revision cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511 \
  --config "$root/projects/thai_spatial/configs/eval/combined.yaml" \
  --out-dir "$work/out" \
  --label trained-smoke \
  --limit "${SMOKE_LIMIT:-40}" \
  --batch-size "${SMOKE_BATCH_SIZE:-8}" \
  --code-commit "$code_commit" \
  --run-id "smoke-${code_commit:0:12}"
echo "[smoke] done $(date -u +%FT%TZ)"
