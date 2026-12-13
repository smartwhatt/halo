#!/usr/bin/env bash
# Bounded diagnostic retry: lower LR, fewer steps, earliest non-degraded checkpoint, publish if it wins.
set -euo pipefail
export HF_HOME=${HF_HOME:-/workspace/hf}
export TMPDIR=${TMPDIR:-/workspace/tmp}
export PYTHONPATH=/workspace/projects/thai_spatial
export CODE_REV=${CODE_REV:-unknown}
mkdir -p "$HF_HOME" "$TMPDIR" /workspace/run
extra=()
if [ "${NO_PUBLISH:-0}" = "1" ]; then
  extra+=(--no-publish)
fi
cd /workspace/projects/thai_spatial
python -m hfjobs.ministral_retrain --workdir /workspace/run/retry \
  --eval-per-source "${EVAL_PER_SOURCE:-100}" "${extra[@]}"
