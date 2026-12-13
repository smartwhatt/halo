#!/usr/bin/env bash
# 14-image regression variants: image-conditioned and image-conditioned + bounded repair.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
rm -rf data/vlm_variant_affordance data/vlm_variant_affordance_repair
env/bin/python -u -m scripts.vlm_generate \
  --pilot-file data/vlm_pilot/reviewed_images.jsonl --data-root data \
  --preview-dir data/vlm_pilot/images --out-dir data/vlm_variant_affordance \
  --candidates-per-tier 2 --concurrency 3 --max-cost-usd 2 \
  --affordance-conditioning > data/logs/vlm_variant_affordance.log 2>&1
env/bin/python -u -m scripts.vlm_generate \
  --pilot-file data/vlm_pilot/reviewed_images.jsonl --data-root data \
  --preview-dir data/vlm_pilot/images --out-dir data/vlm_variant_affordance_repair \
  --candidates-per-tier 2 --concurrency 3 --max-cost-usd 2 \
  --affordance-conditioning --bounded-repair > data/logs/vlm_variant_affordance_repair.log 2>&1
