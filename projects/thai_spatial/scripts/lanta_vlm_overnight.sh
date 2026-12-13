#!/usr/bin/env bash
# Overnight VLM pilot on LANTA: no laptop required. Keys are read from
# .secrets/vlm.env (mode 600, never committed). Outputs stay under data/.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
ROOT="$PWD"
DATA="$ROOT/data"
PY="$ROOT/env/bin/python"
LOG="$DATA/logs/vlm_overnight.log"
mkdir -p "$DATA/logs" "$DATA/reports"
log() { printf '[vlm-overnight %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG"; }

run_pilot() { # run_pilot <out-dir> <pilot-file> <provider> <model> <concurrency> <cost-cap>
  local out="$1" pilot="$2" provider="$3" model="$4" concurrency="$5" cap="$6"
  log "pilot start: $out ($provider/$model, concurrency $concurrency, cap \$$cap)"
  "$PY" -u -m scripts.vlm_generate \
    --pilot-file "$pilot" --data-root "$DATA" --preview-dir "$DATA/vlm_pilot/images" \
    --out-dir "$out" --provider "$provider" --model "$model" \
    --solver-model "$model" --critic-model "$model" \
    --concurrency "$concurrency" --max-cost-usd "$cap" >>"$LOG" 2>&1
  log "pilot finished: $out (exit $?)"
}

log "starting overnight VLM pilot"
# 1) Fast full-set baseline on OpenRouter (Thai-language gate enforces Thai-only questions).
run_pilot "$DATA/vlm_pilot_qwen" "$DATA/vlm_pilot/pilot_images.jsonl" openrouter qwen/qwen4-35b-a3b 8 5
# 2) High-quality generation on Baseten for the exact reviewed images (slow provider).
run_pilot "$DATA/vlm_reviewed_glm" "$DATA/vlm_pilot/reviewed_images.jsonl" baseten zai-org/GLM-5.3-Flash 2 3
# 3) Full-set high-quality sweep on Baseten (rate-limited, so it runs unattended).
run_pilot "$DATA/vlm_pilot_glm" "$DATA/vlm_pilot/pilot_images.jsonl" baseten zai-org/GLM-5.3-Flash 2 5

# 4) Old/new comparison bundles for the reviewed images and QC-ready kits.
for pair in "glm:data/vlm_reviewed_glm" "qwen:data/vlm_pilot_qwen"; do
  name="${pair%%:*}"; out="${pair#*:}"
  log "building comparison bundle: $name"
  "$PY" -m scripts.vlm_build_comparison \
    --pilot-dir "$DATA/vlm_pilot" --old-qa "$DATA/vlm_pilot/reviewed_old_qa.jsonl" \
    --new-qa "$out/vlm_qa.jsonl" --outputs-dir "$out" \
    --out-dir "$DATA/qc_compare_$name" >>"$LOG" 2>&1
  "$PY" -m scripts.build_qc_kit --comparison "$DATA/qc_compare_$name/comparison.jsonl" \
    --out "$DATA/qc_kit_$name" >>"$LOG" 2>&1
done

# 5) One summary JSON for the morning check.
"$PY" - "$DATA" >>"$LOG" 2>&1 <<'PY'
import json, sys
from pathlib import Path

data = Path(sys.argv[1])
summary = {}
for name in ("vlm_pilot_qwen", "vlm_reviewed_glm", "vlm_pilot_glm"):
    path = data / name / "vlm_stats.json"
    summary[name] = json.loads(path.read_text()) if path.exists() else None
summary["comparison_kits"] = str(data / "qc_kit_glm"), str(data / "qc_kit_qwen")
(data / "reports" / "vlm_overnight_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(json.dumps({k: (v or {}).get("accepted_questions") if isinstance(v, dict) else None for k, v in summary.items()}, ensure_ascii=False))
PY
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$DATA/reports/vlm_overnight_done.flag"
log "done"
