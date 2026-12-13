#!/usr/bin/env bash
# One clean pass per side on the frozen clean-validation selection, from a clean export.
#
#   bash competition/hero-20261213/repro/run_full.sh <code-commit> [limit]
#
# Stages, in priority order: the 40-row smoke (the deliverable command), the trained model's
# clean pass, then the base model's clean pass. Each stage uploads as soon as it finishes, so a
# job cut by its timeout keeps every completed measurement.
set -euo pipefail

code_commit=${1:?usage: run_full.sh <code-commit> [limit]}
limit=${2:-800}
root=/workspace
repro="$root/competition/hero-20261213/repro"
work=${SMOKE_WORK_DIR:-/tmp/repro-full}
export HF_HOME="$work/hf"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$work"

echo "[full] start $(date -u +%FT%TZ) code=${code_commit} limit=${limit}"
python "$repro/fetch_inputs.py" --work-dir "$work" --with-base
echo "[full] inputs ready $(date -u +%FT%TZ)"
python "$repro/build_clean_val.py" --qa-dir "$work/dataset/qa" --out-dir "$work/clean" | tee "$work/clean-report.json"
echo "[full] clean selection ready $(date -u +%FT%TZ)"

if [ "${SKIP_SMOKE:-0}" != "1" ]; then
  python "$repro/evaluate_clean.py" \
    --clean-doc "$work/clean/clean_combined_val.json" \
    --image-dir "$work/dataset/images" \
    --model "$work/model" --model-revision cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511 \
    --config "$root/projects/thai_spatial/configs/eval/combined.yaml" \
    --out-dir "$work/out/trained-smoke" --label trained-smoke --limit 40 --batch-size 8 \
    --code-commit "$code_commit" --run-id "full-${code_commit:0:12}"
  echo "[full] trained smoke done $(date -u +%FT%TZ)"
fi

python "$repro/evaluate_clean.py" \
  --clean-doc "$work/clean/clean_combined_val.json" \
  --image-dir "$work/dataset/images" \
  --model "$work/model" --model-revision cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511 \
  --config "$root/projects/thai_spatial/configs/eval/combined.yaml" \
  --out-dir "$work/out/trained" --label trained --limit "$limit" --batch-size 16 \
  --code-commit "$code_commit" --run-id "full-${code_commit:0:12}"
echo "[full] trained clean pass done $(date -u +%FT%TZ)"

python "$repro/evaluate_clean.py" \
  --clean-doc "$work/clean/clean_combined_val.json" \
  --image-dir "$work/dataset/images" \
  --model "$work/base" --model-revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --config "$root/projects/thai_spatial/configs/eval/combined.yaml" \
  --out-dir "$work/out/base" --label base --limit "$limit" --batch-size 16 \
  --code-commit "$code_commit" --run-id "full-${code_commit:0:12}"
echo "[full] base clean pass done $(date -u +%FT%TZ)"
echo "[full] done $(date -u +%FT%TZ)"
