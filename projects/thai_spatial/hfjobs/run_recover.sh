#!/usr/bin/env bash
# Run the bounded Ministral 3 recovery inside one HF Jobs container (code unpacked at /workspace).
set -euo pipefail
export HF_HOME=${HF_HOME:-/workspace/hf}
export TMPDIR=${TMPDIR:-/workspace/tmp}
export PYTHONPATH=/workspace/projects/thai_spatial
export CODE_REV=${CODE_REV:-unknown}
mkdir -p "$HF_HOME" "$TMPDIR" /workspace/run
extra=()
if [ -n "${DIAGNOSE_REV:-}" ]; then
  extra+=(--diagnose-rev "$DIAGNOSE_REV")
fi
cd /workspace/projects/thai_spatial
python -m hfjobs.ministral_recover --workdir /workspace/run/recover \
  --eval-per-source "${EVAL_PER_SOURCE:-100}" \
  --steps "${STEPS:-120}" \
  --learning-rate "${LR:-2e-7}" \
  --kl-beta "${KL_BETA:-0.02}" \
  "${extra[@]}"
