#!/usr/bin/env bash
# Run the Ministral 3 hero pipeline inside one HF Jobs container (code already unpacked at /workspace).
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
python -m hfjobs.ministral_hero --workdir /workspace/run/hero \
  --prompts "${PROMPTS:-320}" --eval-per-source "${EVAL_PER_SOURCE:-100}" \
  --prompts-per-batch "${PROMPTS_PER_BATCH:-8}" "${extra[@]}"
