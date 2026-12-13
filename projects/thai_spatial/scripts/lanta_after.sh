#!/usr/bin/env bash
# LANTA post-collection chain: annotate Thai images on a GPU, generate Thai QA, then
# merge with the general QA produced by the overnight CPU post-processing and export
# the combined dataset. Detached and resumable; every stage skips completed work.
#
# Start it right after the collection driver (scripts/lanta_start.sh); it waits for
# the Thai phase to finish (the first Open Images general image appears), annotates,
# generates QA, waits for the general QA, and exports.
#
#   ssh lanta-transfer 'cd <ROOT> && nohup setsid bash scripts/lanta_after.sh \
#       > data/logs/lanta_after.log 2>&1 &'

set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

ROOT="$PWD"
DATA="${THAI_SPATIAL_DATA_ROOT:-$ROOT/data}"
PY="${PYTHON_BIN:-$ROOT/env/bin/python}"
LOG="$DATA/logs/lanta_after.log"
mkdir -p "$DATA/logs" "$DATA/reports"

log() { printf '[lanta-after %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG"; }

wait_for() { # wait_for <description> <max_iterations> <cmd...>
  local description="$1" iterations="$2"; shift 2
  local i
  for i in $(seq 1 "$iterations"); do
    if "$@"; then log "ready: $description"; return 0; fi
    sleep 60
  done
  log "timed out waiting for $description"
  return 1
}

general_started() {
  [ -f "$DATA/images.jsonl" ] && grep -q '"source": "open_images"' "$DATA/images.jsonl"
}

thai_annotation_done() {
  [ -f "$DATA/reports/thai_annotate_done.flag" ]
}

submit_annotation() {
  local job_id
  job_id=$(sbatch --parsable \
    --export=ALL,HALO_ROOT="$ROOT",THAI_SPATIAL_DATA_ROOT="$DATA" \
    "$ROOT/jobs/lanta_annotate.sbatch" 2>>"$LOG")
  echo "$job_id"
}

wait_annotation_job() { # wait_annotation_job <job-id>
  local job_id="$1" i state
  for i in $(seq 1 360); do
    state=$(sacct -j "$job_id" --format=State -n -X 2>/dev/null | head -1 | tr -d ' ')
    case "$state" in
      COMPLETED) log "annotation job $job_id completed"; return 0 ;;
      FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY) log "annotation job $job_id ended $state"; return 1 ;;
    esac
    sleep 60
  done
  log "annotation job $job_id still running after 6h; continuing without it"
  return 1
}

cpu_stage() { # cpu_stage <label> <cmd...>
  local label="$1"; shift
  log "running: $label"
  if "$@" >>"$LOG" 2>&1; then log "ok: $label"; return 0; fi
  log "failed: $label"; return 1
}

main() {
  log "waiting for the Thai collection phase to finish (Open Images general images appear)"
  wait_for "Thai collection phase" 480 general_started || exit 1

  log "annotating Thai images on GPU (first pass)"
  rm -f "$DATA/reports/thai_annotate_done.flag"
  local job_id
  job_id=$(submit_annotation) || { log "could not submit annotation job"; exit 1; }
  log "annotation job $job_id"
  wait_annotation_job "$job_id" || true

  # A second resumable pass picks up images collected while the first job ran.
  log "annotating Thai images on GPU (second pass, incremental)"
  rm -f "$DATA/reports/thai_annotate_done.flag"
  job_id=$(submit_annotation) || { log "could not submit second annotation job"; exit 1; }
  log "annotation job $job_id"
  wait_annotation_job "$job_id" || true

  cpu_stage "generate Thai QA" "$PY" -m scripts.generate_qa \
    --images "$DATA/thai_images.jsonl" \
    --scenes "$DATA/thai_scenes.jsonl" \
    --output "$DATA/thai_qa.jsonl" \
    --config configs/data/generation_real.yaml \
    --split train --seed 0 --domain thai_real || true

  log "waiting for general post-processing to write general_qa.jsonl"
  wait_for "general QA" 480 test -s "$DATA/general_qa.jsonl" || true

  log "merging Thai and general QA and exporting the combined dataset"
  "$PY" - "$DATA" >>"$LOG" 2>&1 <<'PY'
import json
import sys
from pathlib import Path

from thai_spatial.schemas import QARecord, read_jsonl, write_jsonl

data = Path(sys.argv[1])
records = []
for name in ("thai_qa.jsonl", "general_qa.jsonl"):
    path = data / name
    if path.exists():
        rows = list(read_jsonl(path, QARecord))
        records.extend(rows)
        print(f"{name}: {len(rows)} QA records")
write_jsonl(data / "all_qa.jsonl", records)
summary = {
    "thai_qa": sum(1 for r in records if r.domain.value == "thai_real"),
    "general_qa": sum(1 for r in records if r.domain.value == "general_real"),
    "total": len(records),
    "by_split": {},
}
for record in records:
    summary["by_split"][record.split] = summary["by_split"].get(record.split, 0) + 1
(data / "reports" / "combined_qa_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(summary)
PY

  "$PY" -m scripts.export_halo \
    --images "$DATA/images.jsonl" \
    --qa "$DATA/all_qa.jsonl" \
    --out-dir "$DATA/exports/full-v1" \
    --dataset-version "thai_spatial-full-$(date -u +%Y%m%d)" \
    --data-root "$DATA" \
    --config-snapshot configs \
    --overwrite >>"$LOG" 2>&1 && log "combined export written to $DATA/exports/full-v1" || log "combined export failed"
  log "done"
}

main
