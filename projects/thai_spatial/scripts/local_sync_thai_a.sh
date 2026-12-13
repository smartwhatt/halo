#!/usr/bin/env bash
# Wait for the workstation Thai shard collector to finish, then sync it to LANTA and
# release the LANTA finalize gate. Run on the workstation:
#
#   nohup setsid bash scripts/local_sync_thai_a.sh > data_store/sync_thai_a.log 2>&1 &
#
# The rsync is incremental (content-addressed files are immutable), so an interrupted
# sync can simply be rerun.

set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

ROOT_HOST="${LANTA_ROOT:-/project/lt200525-supera/teams/vlm/swattana/halo-private}"
SSHOPTS="-o BatchMode=yes -o ConnectTimeout=20 -o ControlMaster=no -o ControlPath=none"
LOG="data_store/sync_thai_a.log"
mkdir -p data_store

log() { printf '[sync %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG"; }

wait_for_collector() {
  local i
  for i in $(seq 1 480); do
    if ! pgrep -f 'scripts.collect --source wikimedia_commons --config configs/data/collect_thai_a[.]yaml' >/dev/null 2>&1; then
      log "Thai shard collector finished"
      return 0
    fi
    sleep 60
  done
  log "timed out waiting for the Thai shard collector"
  return 1
}

sync_root() { # sync_root <local-dir> <remote-name>
  local local_dir="$1" remote_name="$2"
  if [ ! -d "$local_dir" ]; then log "no $local_dir to sync"; return 0; fi
  log "syncing $local_dir -> LANTA:$remote_name"
  rsync -az -e "ssh $SSHOPTS" \
    --exclude '.venv/' --exclude '__pycache__/' --exclude 'logs/' \
    "$local_dir/" "lanta-transfer:$ROOT_HOST/$remote_name/" 2>>"$LOG" \
    || { log "rsync of $local_dir failed"; return 1; }
  ssh $SSHOPTS lanta-transfer "bash '$ROOT_HOST/scripts/lanta_fix_group.sh' '$ROOT_HOST/$remote_name' >/dev/null 2>&1 || true" 2>>"$LOG" || true
}

main() {
  wait_for_collector || true
  sync_root data_store/thai_a data_thai_a || exit 1
  sync_root data_store/pilot data_thai_local || true
  ssh $SSHOPTS lanta-transfer "date -u +'%Y-%m-%dT%H:%M:%SZ' > '$ROOT_HOST/data/logs/thai_a_merged.flag'" 2>>"$LOG"
  log "LANTA finalize gate released"
}

main
