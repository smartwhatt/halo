#!/usr/bin/env bash
# Wait for the collection stages, merge every data root, then run the finalize chain.
#
# Started detached on the LANTA transfer node right after the collectors begin. It is
# the autonomous end of the overnight run: when the general pilot report exists and
# the merged Thai roots are all present, it merges them into data/ and runs
# scripts/lanta_finalize.sh (Open Images scene graphs + Thai GPU annotation + QA +
# group splits + combined HF/Halo export).
#
# Readiness markers:
#   data/reports/pilot_report.json          general collection driver finished
#   data/logs/thai_a_merged.flag            workstation Thai shard rsynced here
#   no live collector/annotation process    nothing is writing the roots
#
#   ssh lanta-transfer 'cd <ROOT> && nohup setsid bash scripts/lanta_finalize_when_ready.sh \
#       > data/logs/finalize_when_ready.log 2>&1 &'

set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

ROOT="$PWD"
DATA="${THAI_SPATIAL_DATA_ROOT:-$ROOT/data}"
PY="${PYTHON_BIN:-$ROOT/env/bin/python}"
LOG="$DATA/logs/finalize_when_ready.log"
mkdir -p "$DATA/logs"
log() { printf '[ready %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG"; }

live_collectors() {
  # The overnight driver also runs the CPU general post-processing (scene graphs, QA,
  # export) after its pilot; wait for it too, or finalize would race it on the same files.
  ps -eo args | grep -E 'scripts[./](pilot|collect) |scripts/overnight_run[.]sh' | grep -v grep | head -1
}

wait_for() { # wait_for <label> <iterations> <cmd...>
  local label="$1" iterations="$2"; shift 2
  local i
  for i in $(seq 1 "$iterations"); do
    if "$@"; then log "ready: $label"; return 0; fi
    sleep 180
  done
  log "timed out waiting for $label"
  return 1
}

general_done() { [ -f "$DATA/reports/pilot_report.json" ]; }
thai_a_ready() { [ -f "$DATA/logs/thai_a_merged.flag" ]; }
collectors_idle() { [ -z "$(live_collectors)" ]; }

merge_root() { # merge_root <name> -> target data
  local name="$1"
  [ -d "$DATA/$name" ] || { log "no $name root to merge"; return 0; }
  log "merging $name into data"
  "$PY" -m scripts.merge_datasets --source "$DATA/$name" --target "$DATA" >>"$LOG" 2>&1 || log "merge of $name failed"
}

main() {
  log "waiting for the general pilot report and the workstation Thai shard"
  wait_for "general collection" 160 general_done || true
  wait_for "workstation Thai shard" 160 thai_a_ready || true
  wait_for "collectors idle" 160 collectors_idle || true
  merge_root data_thai_b
  merge_root data_thai_a
  merge_root data_thai_local
  "$PY" -m scripts.dataset_stats --data-root "$DATA" --output "$DATA/reports/dataset_stats.json" \
    --qa "$DATA/thai_qa.jsonl" --qa "$DATA/general_qa.jsonl" >>"$LOG" 2>&1 || true
  log "starting finalize"
  bash scripts/lanta_finalize.sh >>"$LOG" 2>&1
  date -u +"%Y-%m-%dT%H:%M:%SZ" > "$DATA/reports/finalize_done.flag"
  log "finalize finished"
}

main
