#!/usr/bin/env bash
# One bounded H200 probe for the Gemma track. Runs inside the Halo image after the code bundle is unpacked.
set -uo pipefail

cd /workspace
export HF_HOME="${HF_HOME:-/root/.cache/huggingface}"
export PYTHONPATH=/workspace

echo "=== gemma probe start $(date -Is) ==="
df -h /workspace /tmp | sed -n '1,4p'
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

timeout --signal=TERM 1200 torchrun --nproc_per_node=1 --master_port=29577 \
  competition/hero-20261213/gemma_probe.py 2>&1 | tee /workspace/gemma_probe.log
probe_rc=${PIPESTATUS[0]}
echo "PROBE_EXIT=${probe_rc}"

hf upload SmartWhatt/thai-spatial-hfjobs /workspace/gemma_probe.log \
  logs/2026-12-13-gemma-probe.log --repo-type dataset --private \
  --commit-message "gemma E4B probe log" || echo "LOG_UPLOAD_FAILED"
echo "=== gemma probe end $(date -Is) ==="
exit 0
