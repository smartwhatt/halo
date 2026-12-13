#!/usr/bin/env bash
# Muse Glimmer 30B recovery gate: the parity fixes measured on real tokens, then the round's mechanics.
#
# Checks, on one H200 and under 45 minutes:
#   1. the served prompt and the Halo training prompt are the same ids with exactly one BOS (first 8 ids printed);
#   2. every exported completion re-renders verbatim (answered turns) and no truncated turn reaches the export,
#      so no synthesized to=user answer segment can reach the trainer;
#   3. the rendered completion fits max_completion_length=776 (the F4 margin);
#   4. one image-bearing offline-GRPO row through Halo: 2 optimizer steps, finite grad norms, adapter save;
#   5. adapter reload + an 8-row base-vs-trained evaluation.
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
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
PROMPTS=${PROMPTS:-24}
SAMPLES=${SAMPLES:-8}
ACCUM=${ACCUM:-4}
export PYTHONPATH=$PROJECT
export HF_HOME=/workspace/hf
export HF_TOKEN=${HF_TOKEN:?HF_TOKEN is injected by the job}
export TOKENIZERS_PARALLELISM=false
mkdir -p "$PKG" "$EXPORT" "$EVIDENCE" "$HF_HOME"

backup() {
  local source=$1 target=$2
  hf upload SmartWhatt/thai-spatial-hfjobs "$source" "gate/muse-recovery-${STAMP}/${target}" \
    --repo-type dataset --private --commit-message "muse recovery gate ${target} ${STAMP}" || \
    echo "WARNING: gate evidence backup of ${target} failed"
}

echo "=== gate: prompts=$PROMPTS samples=$SAMPLES accum=$ACCUM ($(date -u +%H:%M:%S)) ==="

echo "=== stage 1: data ($(date -u +%H:%M:%S)) ==="
# The whole package, as the round loads it: a shard subset does not hold the source mix the pool samples
# (a partial download yielded real-only prompts and the gate must exercise both sources).
hf download SmartWhatt/thai-spatial-unified --repo-type dataset --revision "$DATASET_REV" --local-dir "$PKG"
cd "$PROJECT"
python -m scripts.hero_muse_prepare --package "$PKG" --data-root "$EXPORT" \
  --pool-rows "$PROMPTS" --eval-per-source 4 --eval-split val --allow-shortfall
python - "$PROMPTS" <<'PY'
import json, sys
prompts = int(sys.argv[1])
selection = json.load(open("/workspace/rundata/export/selection.json"))
print("pool", len(selection["pool"]), selection["pool_by_source"], "eval", len(selection["eval"]), selection["eval_by_source"])
assert len(selection["pool"]) >= max(10, int(0.6 * prompts)), selection["pool"]
assert len(selection["pool_by_source"]) == 2, selection["pool_by_source"]
assert len(selection["eval"]) >= 2, selection["eval"]
PY

echo "=== stage 2: deterministic gated reward on a known row ($(date -u +%H:%M:%S)) ==="
python - <<'PY'
import json
from thai_spatial.evaluation.native_scoring import load_reward_config, score_text
from thai_spatial.schemas import QARecord, read_jsonl

records = {record.qa_id: record for record in read_jsonl("/workspace/rundata/export/records/qa.jsonl", QARecord)}
selection = json.load(open("/workspace/rundata/export/selection.json"))
qa = records[selection["eval"][0]["qa_id"]]
config = load_reward_config("/workspace/projects/thai_spatial/configs/rl/rewards_gated_auxiliary.yaml")
gold = f"ฉันสังเกตตำแหน่งของวัตถุในภาพแล้ว\n\n<answer>{qa.answer_th}</answer>"
wrong = "ฉันสังเกตตำแหน่งของวัตถุในภาพแล้ว\n\n<answer>ไม่ทราบ</answer>"
gold_score = score_text(gold, qa, config)
wrong_score = score_text(wrong, qa, config)
print("known row", qa.qa_id, "gold", qa.answer_th)
print("gold completion:", gold_score)
print("wrong completion reward:", wrong_score.reward)
assert gold_score.correct and gold_score.reward > 0.9, gold_score
assert not wrong_score.correct and wrong_score.reward == 0.0, wrong_score
print("REWARD_DETERMINISM OK")
PY

echo "=== stage 3: base-policy rollouts, $PROMPTS prompts x $SAMPLES samples ($(date -u +%H:%M:%S)) ==="
python -m scripts.hero_muse_rollout --data-root "$EXPORT" --revision "$REV" --checkout-root /workspace \
  --reward-config "$REWARDS" --num-samples "$SAMPLES" --temperature 1.0 --top-p 1.0 --max-new-tokens 768 \
  --seed 42 --batch-prompts 8 --show-samples 12

echo "=== stage 3b: parity gate on the exported rows ($(date -u +%H:%M:%S)) ==="
python -m scripts.hero_muse_parity_gate --data-root "$EXPORT" --revision "$REV" --checkout-root /workspace \
  --max-completion-length 776 --output "$EVIDENCE/parity_gate.json" --show-fabricated 3
cp "$EXPORT/rl/offline_grpo/rollout.stats.json" "$EVIDENCE/rollout.stats.json"
cp "$EXPORT/rl/offline_grpo/rollout.samples.jsonl" "$EVIDENCE/rollout.samples.jsonl"
cp "$EXPORT/selection.json" "$EVIDENCE/selection.json"

echo "=== stage 3c: reward diagnosis on the exact sampled turns ($(date -u +%H:%M:%S)) ==="
python - <<'PY'
import json
stats = json.load(open("/workspace/rundata/evidence/rollout.stats.json"))
overall = stats["overall"]
print("samples", stats["samples"], "groups", stats["rows"], "tokens/s", stats["tokens_per_second"])
print("exported groups", stats.get("exported_groups"), "exported completions", stats.get("exported_completions"))
print("dropped no-answer completions", stats.get("dropped_no_answer_completions"),
      "| dropped groups under two answered", stats.get("dropped_groups_under_two_answered"))
print("correct rates: legacy", overall["legacy_correct_rate"], "strict", overall["strict_correct_rate"],
      "semantic", overall["semantic_correct_rate"], "lenient", overall["lenient_correct_rate"])
print("compliance: strict", overall["strict_compliant_rate"], "| native answer", overall["native_answer_rate"],
      "ended", overall["ended_rate"], "| matching", stats["matching"])
best = max(overall["legacy_correct_rate"], overall["strict_correct_rate"], overall["semantic_correct_rate"])
viable = best >= 0.10
json.dump({"viable": viable, "best_correct_rate": best, "stats": stats},
          open("/workspace/rundata/evidence/reward_diagnosis.json", "w"), ensure_ascii=False, indent=2)
print("GATE_VIABLE" if viable else "GATE_INFEASIBLE", best)
assert viable, "no correctness policy recovers 10% of sampled turns"
PY

echo "=== stage 4: Halo offline image GRPO, 2 optimizer steps ($(date -u +%H:%M:%S)) ==="
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$EVIDENCE/gpu_memory.log" 2>/dev/null || true; sleep 2; done ) &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT
cd /workspace
TRAIN_START=$(date +%s)
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py "$CONFIG" \
  --max_steps=2 --warmup_steps=0 --gradient_accumulation_steps="$ACCUM" --save_steps=2 --save_total_limit=1 \
  2>&1 | tee "$EVIDENCE/train.log"
TRAIN_SECONDS=$(( $(date +%s) - TRAIN_START ))
kill $SMI_PID 2>/dev/null || true
trap - EXIT
python - "$TRAIN_SECONDS" <<'PY'
import re, sys
log = open("/workspace/rundata/evidence/train.log", encoding="utf-8", errors="replace").read()
steps = re.findall(r"\{[^\n]*'loss'[^\n]*\}", log)
norms = re.findall(r"'grad_norm':\s*'?\s*([-0-9.eE+]+)'?", log)
print("logged steps:", len(steps))
print("grad norms:", norms)
assert len(norms) >= 1, "the training log carries no grad_norm; the optimizer never stepped"
finite = [float(value) for value in norms if float(value) == float(value) and abs(float(value)) != float("inf")]
assert len(finite) == len(norms), f"a non-finite grad norm appeared: {norms}"
train_seconds = int(sys.argv[1])
print(f"TRAIN OK: {len(steps)} logged lines, {len(norms)} finite grad norms, {train_seconds}s wall")
PY

echo "=== stage 5: adapter save + reload, 8-row base-vs-trained evaluation ($(date -u +%H:%M:%S)) ==="
ADAPTER=$(ls -d /workspace/rundata/train/offline-grpo/checkpoint-* 2>/dev/null | sort -V | tail -1)
if [ -z "${ADAPTER:-}" ]; then echo "no checkpoint directory was saved"; exit 1; fi
echo "adapter checkpoint: $ADAPTER"
ls -la "$ADAPTER"
cp -r "$ADAPTER" "$EVIDENCE/checkpoint"
cd "$PROJECT"
python -m scripts.hero_muse_evaluate --data-root "$EXPORT" --revision "$REV" --checkout-root /workspace \
  --reward-config "$REWARDS" --label base \
  --output "$EVIDENCE/eval_base.json" --predictions "$EVIDENCE/predictions_base.jsonl" \
  --max-new-tokens 768 --batch-size 8
python -m scripts.hero_muse_evaluate --data-root "$EXPORT" --revision "$REV" --checkout-root /workspace \
  --reward-config "$REWARDS" --label trained --adapter "$ADAPTER" \
  --output "$EVIDENCE/eval_trained.json" --predictions "$EVIDENCE/predictions_trained.jsonl" \
  --max-new-tokens 768 --batch-size 8

echo "=== stage 6: summary + evidence ($(date -u +%H:%M:%S)) ==="
PEAK=$(awk 'BEGIN{m=0} {if ($1+0>m) m=$1+0} END{print m}' "$EVIDENCE/gpu_memory.log")
{
  echo "job: muse-recovery-gate"
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "base_model: meta-models/Muse-Glimmer-30B@$REV"
  echo "dataset: SmartWhatt/thai-spatial-unified@$DATASET_REV"
  echo "prompts: $PROMPTS"
  echo "accum: $ACCUM"
  echo "peak_gpu_memory_mib: $PEAK"
  echo "train_seconds: $TRAIN_SECONDS"
  echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
} > "$EVIDENCE/summary.txt"
cat "$EVIDENCE/summary.txt"
backup "$EVIDENCE" "evidence"
echo "=== GATE COMPLETE ($(date -u +%H:%M:%S)) ==="
