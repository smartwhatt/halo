#!/usr/bin/env bash
# Sequential controlled-comparison variants on the 14 reviewed images.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
rm -rf data/vlm_variant_contract data/vlm_variant_skills
env/bin/python -u -m scripts.vlm_generate \
  --pilot-file data/vlm_pilot/reviewed_images.jsonl --data-root data \
  --preview-dir data/vlm_pilot/images --out-dir data/vlm_variant_contract \
  --candidates-per-tier 2 --concurrency 3 --max-cost-usd 2 \
  --no-skills --no-verification-policy \
  --solver-provider baseten --solver-model zai-org/GLM-5.3-Flash \
  > data/logs/vlm_variant_contract.log 2>&1
env/bin/python -u -m scripts.vlm_generate \
  --pilot-file data/vlm_pilot/reviewed_images.jsonl --data-root data \
  --preview-dir data/vlm_pilot/images --out-dir data/vlm_variant_skills \
  --candidates-per-tier 2 --concurrency 3 --max-cost-usd 2 \
  --no-verification-policy \
  --solver-provider baseten --solver-model zai-org/GLM-5.3-Flash \
  > data/logs/vlm_variant_skills.log 2>&1
