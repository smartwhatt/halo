#!/usr/bin/env bash
# LANTA finalize stage: turn the merged image records into scene graphs and verified
# QA, then export the combined dataset.
#
# Preconditions: data/images.jsonl holds every accepted image (Thai shards and
# Open Images validation+test merged in with scripts/merge_datasets.py), and the
# annotation models are cached in the shared HF cache.
#
# Stages (each resumable / idempotent):
#   1. general images: Open Images sidecar boxes -> scene graphs -> QA
#   2. Thai images: Grounding DINO + Depth Anything V2 on a GPU -> scene graphs -> QA
#   3. group-level train/val/test split assignment
#   4. merged export: HF dataset repo + Halo SFT/offline-GRPO rows + manifest
#
#   ssh lanta-transfer 'cd <ROOT> && nohup setsid bash scripts/lanta_finalize.sh \
#       > data/logs/finalize.log 2>&1 &'

set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

ROOT="$PWD"
DATA="${THAI_SPATIAL_DATA_ROOT:-$ROOT/data}"
PY="${PYTHON_BIN:-$ROOT/env/bin/python}"
LOG="$DATA/logs/finalize.log"
mkdir -p "$DATA/logs" "$DATA/reports"
log() { printf '[finalize %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG"; }

write_domain_images() {
  # Fresh domain filters from the final merged image set; the annotation and QA stages
  # read these files, so they must be written after every merge.
  "$PY" - "$DATA" >>"$LOG" 2>&1 <<'PY'
import json
import sys
from pathlib import Path

data = Path(sys.argv[1])
images = [json.loads(line) for line in (data / "images.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for domain, name in (("thai_real", "thai_images.jsonl"), ("general_real", "general_images.jsonl")):
    rows = [json.dumps(record, ensure_ascii=False) for record in images if record["domain"] == domain]
    (data / name).write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    print(f"{name}: {len(rows)} images")
PY
}

prepare_splits() {
  # Filter the merged image records by domain and assign group-level splits to QA.
  "$PY" - "$DATA" >>"$LOG" 2>&1 <<'PY'
import hashlib
import json
import sys
from pathlib import Path

from thai_spatial.schemas import QARecord, read_jsonl, write_jsonl

data = Path(sys.argv[1])
images = [json.loads(line) for line in (data / "images.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for domain, name in (("thai_real", "thai_images.jsonl"), ("general_real", "general_images.jsonl")):
    rows = [json.dumps(record, ensure_ascii=False) for record in images if record["domain"] == domain]
    (data / name).write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    print(f"{name}: {len(rows)} images")

split_by_group = {}
for record in images:
    group = record.get("near_duplicate_group") or record["image_id"]
    bucket = int.from_bytes(hashlib.sha256(f"0:{group}".encode()).digest()[:8], "big") / float(1 << 64)
    split_by_group[record["image_id"]] = "test" if bucket < 0.10 else ("val" if bucket < 0.20 else "train")

for name in ("thai_qa.jsonl", "general_qa.jsonl"):
    path = data / name
    if not path.exists():
        continue
    records = [QARecord.from_dict({**record.to_dict(), "split": split_by_group[record.image_id]}) for record in read_jsonl(path, QARecord)]
    write_jsonl(path, records)
    counts = {}
    for record in records:
        counts[record.split] = counts.get(record.split, 0) + 1
    print(f"{name}: {len(records)} QA records, splits {counts}")
PY
}

merge_qa() {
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
        print(f"{name}: {len(rows)}")
write_jsonl(data / "all_qa.jsonl", records)
summary = {
    "thai_qa": sum(1 for record in records if record.domain.value == "thai_real"),
    "general_qa": sum(1 for record in records if record.domain.value == "general_real"),
    "total": len(records),
    "by_split": {},
    "by_task_type": {},
    "by_difficulty": {},
}
for record in records:
    summary["by_split"][record.split] = summary["by_split"].get(record.split, 0) + 1
    summary["by_task_type"][record.task_type.value] = summary["by_task_type"].get(record.task_type.value, 0) + 1
    summary["by_difficulty"][record.difficulty.band.value] = summary["by_difficulty"].get(record.difficulty.band.value, 0) + 1
(data / "reports" / "combined_qa_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(summary, sort_keys=True))
PY
}

stage_general() {
  log "stage 1: annotating general images from Open Images sidecars"
  "$PY" -m scripts.annotate \
    --images "$DATA/general_images.jsonl" \
    --output "$DATA/general_scenes.jsonl" \
    --data-root "$DATA" \
    --backend sidecar \
    --set "sidecar.path=annotations/{source}/{image_id}.json" \
    --set "sidecar.model=open_images_v7" \
    --set "sidecar.revision=validation-2018_04" \
    --max-errors 500 \
    --stats "$DATA/reports/general_annotation_stats.json" >>"$LOG" 2>&1 || log "general annotation reported failures"
  log "stage 1: generating general QA"
  "$PY" -m scripts.generate_qa \
    --images "$DATA/general_images.jsonl" \
    --scenes "$DATA/general_scenes.jsonl" \
    --output "$DATA/general_qa.jsonl" \
    --config configs/data/generation_real.yaml \
    --split train --seed 0 --domain general_real >>"$LOG" 2>&1 || log "general QA generation failed"
}

stage_thai() {
  log "stage 2: annotating Thai images on a LANTA GPU (Grounding DINO + Depth Anything V2)"
  local job_id
  job_id=$(sbatch --parsable --export=ALL,HALO_ROOT="$ROOT",THAI_SPATIAL_DATA_ROOT="$DATA" \
    "$ROOT/jobs/lanta_annotate.sbatch" 2>>"$LOG") || { log "could not submit Thai annotation"; return 1; }
  log "Thai annotation job $job_id; waiting"
  if ! sbatch --wait "$job_id" >>"$LOG" 2>&1; then
    # sbatch --wait on a job id is not portable; poll sacct instead.
    local i state
    for i in $(seq 1 360); do
      state=$(sacct -j "$job_id" --format=State -n -X 2>/dev/null | head -1 | tr -d ' ')
      case "$state" in
        COMPLETED) break ;;
        FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY) log "Thai annotation ended $state"; break ;;
      esac
      sleep 60
    done
  fi
  log "stage 2: generating Thai QA"
  "$PY" -m scripts.generate_qa \
    --images "$DATA/thai_images.jsonl" \
    --scenes "$DATA/thai_scenes.jsonl" \
    --output "$DATA/thai_qa.jsonl" \
    --config configs/data/generation_real.yaml \
    --split train --seed 0 --domain thai_real >>"$LOG" 2>&1 || log "Thai QA generation failed"
}

main() {
  log "starting finalize"
  write_domain_images
  stage_general
  stage_thai
  prepare_splits
  merge_qa
  log "stage 4: exporting combined dataset"
  "$PY" -m scripts.export_halo \
    --images "$DATA/images.jsonl" \
    --qa "$DATA/all_qa.jsonl" \
    --out-dir "$DATA/exports/full-v1" \
    --dataset-version "thai_spatial-full-$(date -u +%Y%m%d)" \
    --data-root "$DATA" \
    --config-snapshot configs \
    --overwrite >>"$LOG" 2>&1 && log "export written to $DATA/exports/full-v1" || log "export failed"
  log "done"
}

main
