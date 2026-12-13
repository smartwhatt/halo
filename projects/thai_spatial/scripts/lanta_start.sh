#!/usr/bin/env bash
# Start (or resume) the full-set collection and CPU post-processing on LANTA.
#
# Runs on the transfer node, which is the only LANTA host with internet access.
# The collection is detached with `nohup setsid`, so it survives the SSH session;
# every stage resumes from the data root after a disconnect or a node restart.
#
#   ssh lanta-transfer 'cd /project/lt200525-supera/teams/vlm/swattana/halo-private && bash scripts/lanta_start.sh'
#
# Monitor with:
#   ssh lanta-transfer 'tail -5 <root>/data/logs/overnight.log'
#   ssh lanta-transfer 'wc -l <root>/data/images.jsonl'
#
# Environment overrides: THAI_SPATIAL_DATA_ROOT, PYTHON_BIN, RUN_ID.

set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

export THAI_SPATIAL_DATA_ROOT="${THAI_SPATIAL_DATA_ROOT:-$PWD/data}"
export PYTHON_BIN="${PYTHON_BIN:-$PWD/env/bin/python}"
export SKIP_DISK_CHECK=1
export RUN_ID="${RUN_ID:-full-$(date -u +%Y%m%d)}"
# LANTA collects the Open Images general set; the Thai set is collected on a host
# whose egress Wikimedia does not throttle and merged here before annotation.
export PILOT_CONFIG="${PILOT_CONFIG:-configs/data/pilot_general.yaml}"

bash scripts/lanta_fix_group.sh "$PWD" >/dev/null 2>&1 || true
umask 002
mkdir -p "$THAI_SPATIAL_DATA_ROOT/logs"

PIDFILE="$THAI_SPATIAL_DATA_ROOT/logs/overnight.pid"
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "an overnight run is already active (pid $(cat "$PIDFILE")); not starting a second writer"
  exit 0
fi

nohup setsid bash scripts/overnight_run.sh >"$THAI_SPATIAL_DATA_ROOT/logs/overnight.log" 2>&1 &
echo $! > "$PIDFILE"
echo "started collection pid $! (data root $THAI_SPATIAL_DATA_ROOT, run $RUN_ID)"
