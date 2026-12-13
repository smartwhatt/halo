#!/usr/bin/env bash
# ft-mistral — one command that scores the base model and the round-1 regression adapter on the
# frozen 200-row mixed clean-validation contract.
#
# Full measurement (the official eval_command): three independent passes per side at seeds 0,1,2.
#   bash competition/hero-20261213/submissions/ft-mistral/reproduce.sh
# Short pipeline check (the official run.command): one pass each side on a 40-row mixed sample,
#   which exercises download -> record recovery -> both model loads -> generation -> scoring -> pairing
#   in a few minutes. It is a smoke check of the reproduce path, never the reported result.
#   SEEDS=0 LIMIT=40 STRIDE=5 NO_UPLOAD=1 bash competition/hero-20261213/submissions/ft-mistral/reproduce.sh
#
# Both sides are generated and scored with the same prompt, processor, greedy decoding, image clamp
# and the project's own combined evaluator; the printed REPEAT_RESULT line carries the strict and
# semantic numbers per source, the paired discordant counts and the per-pass completion hashes.
# It downloads only public Hub artifacts (base model, adapter, pinned dataset release) and writes
# its outputs outside the repository.
set -euo pipefail
package_dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$package_dir/../../../.." && pwd)
work=${WORK_DIR:-/tmp/ft-mistral-eval}
export HF_HOME=${HF_HOME:-$work/hf}
export TMPDIR=${TMPDIR:-$work/tmp}
export PYTHONPATH="$root/projects/thai_spatial${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$HF_HOME" "$TMPDIR"
extra=()
if [ -n "${LIMIT:-}" ]; then extra+=(--limit "$LIMIT"); fi
if [ -n "${STRIDE:-}" ]; then extra+=(--stride "$STRIDE"); fi
if [ "${NO_UPLOAD:-0}" = "1" ]; then extra+=(--no-upload); fi
cd "$root/projects/thai_spatial"
python -m hfjobs.ministral_repeat_eval \
  --workdir "$work/run" \
  --manifest "$package_dir/eval_manifest.json" \
  --model-repo "${MODEL_REPO:-SmartWhatt/thai-spatial-ministral-drift}" \
  --model-revision "${MODEL_REVISION:-a39d3aae4a839ed400adb7849bf82c0a1601b684}" \
  --seeds "${SEEDS:-0,1,2}" \
  "${extra[@]}"
