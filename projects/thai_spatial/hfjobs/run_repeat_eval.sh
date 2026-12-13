#!/usr/bin/env bash
# Three-repeat, three-seed base-versus-drift-adapter measurement on the fixed 200-row contract.
#
# Runs inside one HF Job (one H200). Both sides are generated and scored independently once per
# seed, with the same prompt, greedy decoding and the frozen manifest, so the reported pair is a
# real repeated measurement and each pass's completion hash is recorded.
set -euo pipefail
export HF_HOME=${HF_HOME:-/workspace/hf}
export TMPDIR=${TMPDIR:-/workspace/tmp}
export PYTHONPATH=/workspace/projects/thai_spatial
mkdir -p "$HF_HOME" "$TMPDIR" /workspace/run
extra=()
if [ -n "${MODEL_REVISION:-}" ]; then extra+=(--model-revision "$MODEL_REVISION"); fi
if [ -n "${LIMIT:-}" ]; then extra+=(--limit "$LIMIT"); fi
if [ -n "${STRIDE:-}" ]; then extra+=(--stride "$STRIDE"); fi
if [ "${NO_UPLOAD:-0}" = "1" ]; then extra+=(--no-upload); fi
cd /workspace/projects/thai_spatial
python -m hfjobs.ministral_repeat_eval \
  --workdir /workspace/run/repeat \
  --manifest /workspace/competition/hero-20261213/submissions/ft-mistral/eval_manifest.json \
  --model-repo "${MODEL_REPO:-SmartWhatt/thai-spatial-ministral-drift}" \
  --seeds "${SEEDS:-0,1,2}" \
  "${extra[@]}"
