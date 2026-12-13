#!/usr/bin/env bash
# Run the Ministral 3 regression diagnosis inside one HF Jobs container (code unpacked at /workspace).
set -euo pipefail
export HF_HOME=${HF_HOME:-/workspace/hf}
export TMPDIR=${TMPDIR:-/workspace/tmp}
export PYTHONPATH=/workspace/projects/thai_spatial
export CODE_REV=${CODE_REV:-unknown}
mkdir -p "$HF_HOME" "$TMPDIR" /workspace/run
cd /workspace/projects/thai_spatial
python -m hfjobs.ministral_diagnose --workdir /workspace/run/diagnose \
  --eval-per-source "${EVAL_PER_SOURCE:-100}"
