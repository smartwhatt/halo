#!/usr/bin/env bash
# Run the ten-check Ministral 3 gate inside one HF Jobs container (code already unpacked at /workspace).
set -euo pipefail
export HF_HOME=${HF_HOME:-/workspace/hf}
export TMPDIR=${TMPDIR:-/workspace/tmp}
export PYTHONPATH=/workspace/projects/thai_spatial
mkdir -p "$HF_HOME" "$TMPDIR" /workspace/run
cd /workspace/projects/thai_spatial
python -m hfjobs.ministral_gate --workdir /workspace/run/gate
