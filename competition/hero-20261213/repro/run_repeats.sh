#!/usr/bin/env bash
# Three-repeat base-vs-trained measurement on a fixed clean-validation subset, from a clean export.
#
#   bash competition/hero-20261213/repro/run_repeats.sh <code-commit> [limit] [repeats]
#
# Every repeat is a full independent generation-and-scoring pass with the same prompt, data and
# greedy decoding; greedy decoding makes the repeats expected to agree, and the per-repeat
# completion hash in the result records whether they did. A deadline guard stops after a
# complete repeat when the job budget runs out, so a short job records what it finished.
set -euo pipefail

code_commit=${1:?usage: run_repeats.sh <code-commit> [limit] [repeats]}
limit=${2:-200}
repeats=${3:-3}
root=/workspace
repro="$root/competition/hero-20261213/repro"
work=${SMOKE_WORK_DIR:-/tmp/repro-repeats}
export HF_HOME="$work/hf"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$work"

echo "[repeats] start $(date -u +%FT%TZ) code=${code_commit} limit=${limit} repeats=${repeats}"
python "$repro/fetch_inputs.py" --work-dir "$work" --with-base
echo "[repeats] inputs ready $(date -u +%FT%TZ)"
python "$repro/build_clean_val.py" --qa-dir "$work/dataset/qa" --out-dir "$work/clean" | tee "$work/clean-report.json"
echo "[repeats] clean selection ready $(date -u +%FT%TZ)"
python "$repro/repeat_job.py" \
  --clean-doc "$work/clean/clean_combined_val.json" \
  --image-dir "$work/dataset/images" \
  --trained-dir "$work/model" \
  --base-dir "$work/base" \
  --config "$root/projects/thai_spatial/configs/eval/combined.yaml" \
  --out-dir "$work/out" \
  --limit "$limit" \
  --repeats "$repeats" \
  --batch-size 16 \
  --deadline-minutes "${REPEAT_DEADLINE_MINUTES:-16}" \
  --code-commit "$code_commit" \
  --run-id "repeats-${code_commit:0:12}"
echo "[repeats] done $(date -u +%FT%TZ)"
