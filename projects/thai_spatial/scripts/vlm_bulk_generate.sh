#!/usr/bin/env bash
# Bulk parallel VLM generation: split a pilot file into N shards, run each shard as its
# own resumable process, then merge the artifacts. Each shard caches independently.
#
#   scripts/vlm_bulk_generate.sh <pilot.jsonl> <out-root> <shards> <concurrency-per-shard> \
#       [provider] [model] [candidates-per-tier]
set -uo pipefail
PILOT=${1:?pilot jsonl required}
OUT=${2:?out root required}
SHARDS=${3:-4}
CONCURRENCY=${4:-2}
PROVIDER=${5:-}
MODEL=${6:-}
TIERS=${7:-3}
cd "$(dirname "$0")/.." || exit 1
mkdir -p "$OUT/logs"
ARGS=()
[[ -n "$PROVIDER" ]] && ARGS+=(--provider "$PROVIDER")
[[ -n "$MODEL" ]] && ARGS+=(--model "$MODEL" "--solver-model" "$MODEL" "--critic-model" "$MODEL")
for index in $(seq 0 $((SHARDS - 1))); do
  nohup env/bin/python -u -m scripts.vlm_generate \
    --pilot-file "$PILOT" --data-root data --preview-dir "$(dirname "$PILOT")/images" \
    --out-dir "$OUT/shard-$index" --shard-index "$index" --shard-count "$SHARDS" \
    --candidates-per-tier "$TIERS" --concurrency "$CONCURRENCY" "${ARGS[@]}" \
    > "$OUT/logs/shard-$index.log" 2>&1 < /dev/null &
done
wait
env/bin/python -m scripts.vlm_merge_shards --shards "$OUT"/shard-* --out-dir "$OUT/merged"
