#!/usr/bin/env bash
# Overnight full-set collection driver.
#
# Runs the resumable Thai + general collection phases (25K + 25K accepted-image
# targets) in a retry loop, guards the data disk, then annotates the general set
# from its Open Images sidecars, generates and verifies Thai questions, and exports
# the HuggingFace/Halo datasets. Safe to rerun: every stage resumes from the data
# root. Logs go under <data-root>/logs/.
#
# Usage:
#   bash scripts/overnight_run.sh                    # data_store/pilot by default
#   THAI_SPATIAL_DATA_ROOT=/data/thai bash scripts/overnight_run.sh
# On LANTA the launcher (scripts/lanta_start.sh) sets PYTHON_BIN to the project
# environment and THAI_SPATIAL_DATA_ROOT to the Lustre data directory.
#
# Nothing is published; the export stops at a local directory.

set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

DATA_ROOT="${THAI_SPATIAL_DATA_ROOT:-data_store/pilot}"
RUN_ID="${RUN_ID:-full-$(date -u +%Y%m%d)}"
PILOT_CONFIG="${PILOT_CONFIG:-configs/data/pilot.yaml}"
LOG_DIR="$DATA_ROOT/logs"
mkdir -p "$LOG_DIR"
MIN_FREE_KB=$((8 * 1024 * 1024)) # 8 GiB headroom
PY="${PYTHON_BIN:-.venv/bin/python}"

log() { printf '[overnight %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }

check_disk() {
  if [ "${SKIP_DISK_CHECK:-0}" = "1" ]; then
    log "disk check skipped (quota-managed filesystem)"
    return 0
  fi
  local free_kb
  free_kb=$(df -Pk "$DATA_ROOT" | awk 'NR==2 {print $4}')
  if [ -z "$free_kb" ] || [ "$free_kb" -lt "$MIN_FREE_KB" ]; then
    log "aborting: only ${free_kb:-?} KB free under $DATA_ROOT (need $MIN_FREE_KB)"
    return 1
  fi
  log "disk headroom ok: $((free_kb / 1024 / 1024)) GiB free"
}

collect_loop() {
  local attempt
  for attempt in $(seq 1 20); do
    check_disk || return 1
    log "collection attempt $attempt (run id $RUN_ID)"
    "$PY" -u -m scripts.pilot --data-root "$DATA_ROOT" --run-id "$RUN_ID" --config "$PILOT_CONFIG" \
      >>"$LOG_DIR/collect-$(date -u +%Y%m%d).log" 2>&1
    local status=$?
    if [ "$status" -eq 0 ] && [ -f "$DATA_ROOT/reports/pilot_report.json" ]; then
      log "collection finished"
      return 0
    fi
    log "collection attempt $attempt exited $status; retrying after 120 s (resume)"
    sleep 120
  done
  log "collection gave up after 20 attempts"
  return 1
}

post_process() {
  check_disk || return 1
  local prep="$DATA_ROOT/exports_prep"
  mkdir -p "$prep"
  log "selecting general_real images for annotation"
  "$PY" - "$DATA_ROOT" "$prep" <<'PY' >>"$LOG_DIR/post.log" 2>&1
import json
import sys
from pathlib import Path

data_root = Path(sys.argv[1])
prep = Path(sys.argv[2])
images = []
for line in (data_root / "images.jsonl").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    record = json.loads(line)
    if record.get("domain") == "general_real":
        images.append(line)
(prep / "general_images.jsonl").write_text("\n".join(images) + ("\n" if images else ""), encoding="utf-8")
print(f"general images: {len(images)}")
PY
  log "annotating general images from Open Images sidecars"
  "$PY" -m scripts.annotate \
    --images "$prep/general_images.jsonl" \
    --output "$DATA_ROOT/general_scenes.jsonl" \
    --data-root "$DATA_ROOT" \
    --backend sidecar \
    --set "sidecar.path=annotations/{source}/{image_id}.json" \
    --set "sidecar.model=open_images_v7" \
    --set "sidecar.revision=validation-2018_04" \
    --max-errors 200 \
    --stats "$DATA_ROOT/reports/general_annotation_stats.json" >>"$LOG_DIR/post.log" 2>&1
  log "generating verified Thai questions for the general set"
  "$PY" -m scripts.generate_qa \
    --images "$prep/general_images.jsonl" \
    --scenes "$DATA_ROOT/general_scenes.jsonl" \
    --output "$DATA_ROOT/general_qa.jsonl" \
    --config configs/data/generation_real.yaml \
    --split train --seed 0 --domain general_real \
    >>"$LOG_DIR/post.log" 2>&1
  log "assigning group-level train/val/test splits to the generated QA"
  "$PY" - "$DATA_ROOT" "$prep" >>"$LOG_DIR/post.log" 2>&1 <<'PY'
import hashlib
import json
import sys
from pathlib import Path

from thai_spatial.schemas import QARecord, read_jsonl, write_jsonl

data_root = Path(sys.argv[1])
prep = Path(sys.argv[2])
groups: dict[str, str] = {}
images = {}
for line in (prep / "general_images.jsonl").read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    record = json.loads(line)
    images[record["image_id"]] = record
    group = record.get("near_duplicate_group") or record["image_id"]
    bucket = int.from_bytes(hashlib.sha256(f"0:{group}".encode()).digest()[:8], "big") / float(1 << 64)
    groups[record["image_id"]] = "test" if bucket < 0.10 else ("val" if bucket < 0.20 else "train")
records = []
for record in read_jsonl(data_root / "general_qa.jsonl", QARecord):
    records.append(
        record.__class__.from_dict({**record.to_dict(), "split": groups[record.image_id]})
    )
write_jsonl(data_root / "general_qa.jsonl", records)
counts = {}
for record in records:
    counts[record.split] = counts.get(record.split, 0) + 1
print(f"qa split counts: {counts}")
PY
  log "exporting HuggingFace/Halo dataset for the general set"
  "$PY" -m scripts.export_halo \
    --images "$prep/general_images.jsonl" \
    --qa "$DATA_ROOT/general_qa.jsonl" \
    --out-dir "$DATA_ROOT/exports/general-v1" \
    --dataset-version "thai_spatial-general-$(date -u +%Y%m%d)" \
    --data-root "$DATA_ROOT" \
    --config-snapshot configs \
    --overwrite >>"$LOG_DIR/post.log" 2>&1
  log "post-processing finished; see $DATA_ROOT/reports and $DATA_ROOT/exports/general-v1"
}

main() {
  log "starting overnight run: data root $DATA_ROOT, run id $RUN_ID"
  collect_loop || exit 2
  post_process || log "post-processing failed; collection data is still on disk (safe to rerun)"
  log "done"
}

main
