#!/usr/bin/env bash
# Re-evaluate the backed-up hero adapter on a mixed validation manifest and publish if it beats base.
set -euo pipefail
export HF_HOME=${HF_HOME:-/workspace/hf}
export TMPDIR=${TMPDIR:-/workspace/tmp}
export PYTHONPATH=/workspace/projects/thai_spatial
mkdir -p "$HF_HOME" "$TMPDIR" /workspace/run
extra=()
if [ "${NO_PUBLISH:-0}" = "1" ]; then
  extra+=(--no-publish)
fi
cd /workspace/projects/thai_spatial
python -m hfjobs.ministral_eval_publish --workdir /workspace/run/evalpub \
  --eval-per-source "${EVAL_PER_SOURCE:-100}" "${extra[@]}"
