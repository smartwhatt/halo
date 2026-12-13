#!/usr/bin/env bash
# Muse Glimmer 30B fidelity gate: one image-conditioned Thai inference, the deterministic gated reward on
# a known row, one image-bearing offline-GRPO row through Halo, 2 optimizer steps with a finite grad norm,
# adapter save + reload, and an 8-row evaluation — on one H200, target under 60 minutes.
set -euo pipefail

REV=1297fd7dfeac4598948a5d15886968435c81c2b7
DATASET_REV=6c696f3c3265b225f703a565cf9c71a3e2cdf5d5
PROJECT=/workspace/projects/thai_spatial
RUNDATA=/workspace/rundata
EXPORT=$RUNDATA/export
PKG=$RUNDATA/raw/unified-v1.1.0
CONFIG=/workspace/competition/hero-20261213/muse/offline-grpo-muse-glimmer-30b-thai-spatial.yaml
REWARDS=$PROJECT/configs/rl/rewards_gated_auxiliary.yaml
EVIDENCE=$RUNDATA/evidence
export PYTHONPATH=$PROJECT
export HF_HOME=/workspace/hf
export HF_TOKEN=${HF_TOKEN:?HF_TOKEN is injected by the job}
export TOKENIZERS_PARALLELISM=false
mkdir -p "$PKG" "$EXPORT" "$EVIDENCE" "$HF_HOME"

echo "=== stage 1: data ($(date -u +%H:%M:%S)) ==="
hf download SmartWhatt/thai-spatial-unified --repo-type dataset --revision "$DATASET_REV" --local-dir "$PKG" \
  "qa/train-00000.parquet" "qa/train-00001.parquet" "qa/val-00000.parquet" "qa/test-00000.parquet" \
  "metadata/manifest.json" \
  "images/images-00000.parquet" "images/images-00010.parquet" "images/images-00020.parquet"
cd "$PROJECT"
python -m scripts.hero_muse_prepare --package "$PKG" --data-root "$EXPORT" \
  --pool-rows 8 --eval-per-source 4 --eval-split val --allow-shortfall \
  --image-shards "$PKG/images/images-00000.parquet" "$PKG/images/images-00010.parquet" "$PKG/images/images-00020.parquet"
python - <<'PY'
import json
selection = json.load(open("/workspace/rundata/export/selection.json"))
print("pool", len(selection["pool"]), "eval", len(selection["eval"]), selection["eval_by_source"])
assert len(selection["pool"]) >= 8, selection["pool"]
assert len(selection["eval"]) >= 8, selection["eval"]
PY

echo "=== stage 2: deterministic gated reward on a known row ($(date -u +%H:%M:%S)) ==="
python - <<'PY'
import json
from thai_spatial.evaluation.native_scoring import load_reward_config, score_text
from thai_spatial.schemas import QARecord, read_jsonl

records = {record.qa_id: record for record in read_jsonl("/workspace/rundata/export/records/qa.jsonl", QARecord)}
selection = json.load(open("/workspace/rundata/export/selection.json"))
entry = selection["eval"][0]
qa = records[entry["qa_id"]]
config = load_reward_config("/workspace/projects/thai_spatial/configs/rl/rewards_gated_auxiliary.yaml")
gold = f"ฉันสังเกตตำแหน่งของวัตถุในภาพแล้ว\n\n<answer>{qa.answer_th}</answer>"
wrong = f"ฉันสังเกตตำแหน่งของวัตถุในภาพแล้ว\n\n<answer>ไม่ทราบ</answer>"
gold_score = score_text(gold, qa, config)
wrong_score = score_text(wrong, qa, config)
print("known row", qa.qa_id, "gold", qa.answer_th)
print("gold completion:", gold_score)
print("wrong completion reward:", wrong_score.reward)
assert gold_score.correct and gold_score.reward > 0.9, gold_score
assert not wrong_score.correct and wrong_score.reward == 0.0, wrong_score
print("REWARD DETERMINISM OK")
PY

echo "=== stage 3: image-conditioned native-format rollouts, 8 batched prompts x 8 samples ($(date -u +%H:%M:%S)) ==="
cd "$PROJECT"
python -m scripts.hero_muse_rollout --data-root "$EXPORT" --revision "$REV" --checkout-root /workspace \
  --reward-config "$REWARDS" --num-samples 8 --temperature 1.0 --top-p 1.0 --max-new-tokens 768 \
  --seed 42 --batch-prompts 8 --show-samples 12

echo "=== stage 3b: reward diagnosis on the exact sampled turns ($(date -u +%H:%M:%S)) ==="
python - <<'PY'
import json

stats = json.load(open("/workspace/rundata/export/rl/offline_grpo/rollout.stats.json"))
overall = stats["overall"]
print("samples", stats["samples"], "groups", stats["rows"], "tokens/s", stats["tokens_per_second"])
print("correct rates: legacy", overall["legacy_correct_rate"], "strict", overall["strict_correct_rate"],
      "semantic", overall["semantic_correct_rate"], "lenient", overall["lenient_correct_rate"])
print("compliance: legacy", overall["legacy_compliant_rate"], "strict", overall["strict_compliant_rate"],
      "| native answer", overall["native_answer_rate"], "ended", overall["ended_rate"])
print("matching chosen:", stats["matching"], "| degenerate groups", stats["degenerate_groups"], "/", stats["rows"])
best = max(overall["legacy_correct_rate"], overall["strict_correct_rate"], overall["semantic_correct_rate"])
viable = best >= 0.10
decision = {"viable": viable, "best_correct_rate": best, "stats": stats}
json.dump(decision, open("/workspace/rundata/evidence/reward_diagnosis.json", "w"), ensure_ascii=False, indent=2)
print("GATE_VIABLE" if viable else "GATE_INFEASIBLE", best)
PY
if [ -f /workspace/rundata/evidence/reward_diagnosis.json ]; then
  if python -c "import json,sys;d=json.load(open('/workspace/rundata/evidence/reward_diagnosis.json'));sys.exit(0 if d['viable'] else 1)"; then :; else
    cp /workspace/rundata/export/rl/offline_grpo/rollout.stats.json /workspace/rundata/evidence/rollout.stats.json
    cp /workspace/rundata/export/rl/offline_grpo/rollout.samples.jsonl /workspace/rundata/evidence/rollout.samples.jsonl
    hf upload SmartWhatt/thai-spatial-hfjobs /workspace/rundata/evidence "gate/muse-infeasible-$(date -u +%Y%m%dT%H%M%SZ)" --repo-type dataset --private
    echo "=== GATE ENDED INFEASIBLE ($(date -u +%H:%M:%S)) ==="
    exit 0
  fi
fi

echo "=== stage 4: Halo offline image GRPO, 2 optimizer steps ($(date -u +%H:%M:%S)) ==="
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$EVIDENCE/gpu_memory.log" 2>/dev/null || true; sleep 2; done ) &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT
cd /workspace
TRAIN_START=$(date +%s)
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py "$CONFIG" \
  --max_steps=2 --warmup_steps=0 --save_steps=2 --save_total_limit=1 2>&1 | tee "$EVIDENCE/train.log"
TRAIN_SECONDS=$(( $(date +%s) - TRAIN_START ))
kill $SMI_PID 2>/dev/null || true
trap - EXIT
python - "$TRAIN_SECONDS" <<'PY'
import ast, re, sys
log = open("/workspace/rundata/evidence/train.log", encoding="utf-8", errors="replace").read()
steps = re.findall(r"\{[^\n]*'loss'[^\n]*\}", log)
norms = re.findall(r"'grad_norm':\s*'?([0-9.eE+-]+)'?", log)
print("logged steps:", len(steps))
print("grad norms:", norms)
assert len(norms) >= 1, "the training log carries no grad_norm; the optimizer never stepped"
finite = [float(value) for value in norms if float(value) == float(value) and abs(float(value)) != float("inf")]
assert len(finite) == len(norms), f"a non-finite grad norm appeared: {norms}"
train_seconds = int(sys.argv[1])
print(f"TRAIN OK: {len(steps)} logged lines, {len(norms)} finite grad norms, {train_seconds}s wall, "
      f"{train_seconds / 2:.1f}s per optimizer step")
PY

echo "=== stage 5: adapter save + reload, 8-row evaluation, base vs trained ($(date -u +%H:%M:%S)) ==="
ADAPTER=$(ls -d /workspace/rundata/train/offline-grpo/checkpoint-* 2>/dev/null | sort -V | tail -1)
if [ -z "${ADAPTER:-}" ]; then echo "no checkpoint directory was saved"; exit 1; fi
echo "adapter checkpoint: $ADAPTER"
ls -la "$ADAPTER"
cd "$PROJECT"
python -m scripts.hero_muse_evaluate --data-root "$EXPORT" --revision "$REV" --checkout-root /workspace \
  --reward-config "$REWARDS" --label base \
  --output "$EVIDENCE/eval_base.json" --predictions "$EVIDENCE/predictions_base.jsonl" \
  --max-new-tokens 768 --batch-size 8
python -m scripts.hero_muse_evaluate --data-root "$EXPORT" --revision "$REV" --checkout-root /workspace \
  --reward-config "$REWARDS" --label trained --adapter "$ADAPTER" \
  --output "$EVIDENCE/eval_trained.json" --predictions "$EVIDENCE/predictions_trained.jsonl" \
  --max-new-tokens 768 --batch-size 8

cp "$EXPORT/selection.json" "$EVIDENCE/selection.json"
cp "$EXPORT/rl/offline_grpo/rollout.stats.json" "$EVIDENCE/rollout.stats.json"
cp "$EXPORT/rl/offline_grpo/rollout.samples.jsonl" "$EVIDENCE/rollout.samples.jsonl"

echo "=== stage 5b: throughput ($(date -u +%H:%M:%S)) ==="
python - <<'PY'
import json
stats = json.load(open("/workspace/rundata/evidence/rollout.stats.json"))
print("rollout generated tokens/s:", stats["tokens_per_second"], "over", stats["generated_tokens"], "tokens")
print("per-source correct rate:", {k: v["correct_rate"] for k, v in stats["by_source"].items()})
for name in ("eval_base", "eval_trained"):
    metrics = json.load(open(f"/workspace/rundata/evidence/{name}.json"))
    print(name, "tokens/s:", metrics["tokens_per_second"], "over", metrics["generated_tokens"], "tokens")
PY

echo "=== stage 6: evidence ($(date -u +%H:%M:%S)) ==="
cp /workspace/rundata/export/selection.json "$EVIDENCE/selection.json"
cp /workspace/rundata/export/rl/offline_grpo/rollout.stats.json "$EVIDENCE/rollout.stats.json"
cp /workspace/rundata/export/rl/offline_grpo/rollout.samples.jsonl "$EVIDENCE/rollout.samples.jsonl"
PEAK=$(awk 'BEGIN{m=0} {if ($1+0>m) m=$1+0} END{print m}' "$EVIDENCE/gpu_memory.log")
echo "peak GPU memory MiB: $PEAK"
{
  echo "job: muse-gate"
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "base_model: meta-models/Muse-Glimmer-30B@$REV"
  echo "dataset: SmartWhatt/thai-spatial-unified@$DATASET_REV"
  echo "peak_gpu_memory_mib: $PEAK"
  echo "train_seconds: $TRAIN_SECONDS"
  echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
} > "$EVIDENCE/summary.txt"
cat "$EVIDENCE/summary.txt"
hf upload SmartWhatt/thai-spatial-hfjobs "$EVIDENCE" "gate/muse-gate-$(date -u +%Y%m%dT%H%M%SZ)" \
  --repo-type dataset --private --commit-message "muse gate evidence $(date -u +%Y-%m-%dT%H:%M:%SZ)" || \
  echo "WARNING: evidence upload failed; the job log carries the numbers"
echo "=== GATE COMPLETE ($(date -u +%H:%M:%S)) ==="
