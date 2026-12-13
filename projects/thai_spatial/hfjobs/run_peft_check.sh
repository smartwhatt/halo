#!/usr/bin/env bash
# Check that the trained-model evaluation path preserves images on Mistral 3 (one HF Jobs container).
set -euo pipefail
export HF_HOME=${HF_HOME:-/workspace/hf}
export TMPDIR=${TMPDIR:-/workspace/tmp}
export PYTHONPATH=/workspace/projects/thai_spatial
mkdir -p "$HF_HOME" "$TMPDIR" /workspace/run
cd /workspace/projects/thai_spatial
python -m hfjobs.ministral_peft_check --workdir /workspace/run/peftcheck
