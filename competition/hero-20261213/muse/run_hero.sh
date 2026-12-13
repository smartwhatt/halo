#!/usr/bin/env bash
# Muse Glimmer 30B Thai spatial hero round (v2): full unified data, batched base-policy rollouts, Halo
# offline image GRPO, base-vs-trained evaluation on the fixed validation selection, and a private
# publication only when the trained model beats its own base. The adapter is backed up to the private
# HF dataset immediately after training, before any reporting assertion or evaluation can fail.
#
# Size from the measured 711 generated tokens/s: 150 prompts x 8 samples = 1200 completions is ~16 min
# of rollout generation; gradient-accumulation 4 gives ~296 optimizer steps (the run that measured this).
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
export PYTHONPATH=$PROJECT
export HF_HOME=/workspace/hf
export HF_TOKEN=${HF_TOKEN:?HF_TOKEN is injected by the job}
export TOKENIZERS_PARALLELISM=false
mkdir -p "$PKG" "$EXPORT" "$EVIDENCE" "$HF_HOME"

PROMPTS=${PROMPTS:-150}
SAMPLES=${SAMPLES:-8}
BATCH_PROMPTS=${BATCH_PROMPTS:-8}
EVAL_PER_SOURCE=${EVAL_PER_SOURCE:-100}
ACCUM=${ACCUM:-4}
EVAL_BATCH=${EVAL_BATCH:-24}
MAX_STEPS=${MAX_STEPS:-0}
STARTED=$(date +%s)
echo "hero run v2: prompts=$PROMPTS samples=$SAMPLES accum=$ACCUM batch_prompts=$BATCH_PROMPTS eval_per_source=$EVAL_PER_SOURCE eval_batch=$EVAL_BATCH max_steps=$MAX_STEPS"

backup() {
  local source=$1 target=$2
  hf upload SmartWhatt/thai-spatial-hfjobs "$source" "hero/muse-${STAMP}/${target}" \
    --repo-type dataset --private --commit-message "muse hero ${target} ${STAMP}" || \
    echo "WARNING: backup of ${target} failed"
}

echo "=== stage 1: data ($(date -u +%H:%M:%S)) ==="
hf download SmartWhatt/thai-spatial-unified --repo-type dataset --revision "$DATASET_REV" --local-dir "$PKG"
cd "$PROJECT"
python -m scripts.hero_muse_prepare --package "$PKG" --data-root "$EXPORT" \
  --pool-rows "$PROMPTS" --eval-per-source "$EVAL_PER_SOURCE" --eval-split val
python - "$PROMPTS" "$EVAL_PER_SOURCE" <<'PY'
import json, sys
prompts, per_source = int(sys.argv[1]), int(sys.argv[2])
selection = json.load(open("/workspace/rundata/export/selection.json"))
print("pool", len(selection["pool"]), selection["pool_by_source"], "eval", len(selection["eval"]), selection["eval_by_source"])
assert len(selection["pool"]) >= max(1, int(0.9 * prompts)), selection["pool"]
assert len(selection["eval"]) >= max(8, 2 * per_source - 2), selection["eval"]
assert len(selection["eval_by_source"]) == 2, selection["eval_by_source"]
PY
cp "$EXPORT/selection.json" "$EVIDENCE/selection.json"
backup "$EVIDENCE/selection.json" evidence/selection.json

echo "=== stage 2: base-policy rollouts ($(date -u +%H:%M:%S)) ==="
python -m scripts.hero_muse_rollout --data-root "$EXPORT" --revision "$REV" --checkout-root /workspace \
  --reward-config "$REWARDS" --num-samples "$SAMPLES" --temperature 1.0 --top-p 1.0 --max-new-tokens 768 \
  --seed 42 --batch-prompts "$BATCH_PROMPTS"
cp "$EXPORT/rl/offline_grpo/rollout.stats.json" "$EVIDENCE/rollout.stats.json"
cp "$EXPORT/rl/offline_grpo/rollout.samples.jsonl" "$EVIDENCE/rollout.samples.jsonl"
backup "$EXPORT/rl/offline_grpo" "rl/offline_grpo"

echo "=== stage 2b: reward viability guard ($(date -u +%H:%M:%S)) ==="
VIABLE=0
python - <<'PY' && VIABLE=1
import json, sys
stats = json.load(open("/workspace/rundata/evidence/rollout.stats.json"))
overall = stats["overall"]
print("samples", stats["samples"], "groups", stats["rows"], "tokens/s", stats["tokens_per_second"])
print("correct rates: strict", overall["strict_correct_rate"], "semantic", overall["semantic_correct_rate"],
      "lenient", overall["lenient_correct_rate"], "| compliance", overall["strict_compliant_rate"],
      "| matching", stats["matching"], "| degenerate groups", stats["degenerate_groups"], "/", stats["rows"])
best = max(overall["strict_correct_rate"], overall["semantic_correct_rate"])
json.dump({"viable": best >= 0.10, "best_correct_rate": best, "stats": stats},
          open("/workspace/rundata/evidence/reward_diagnosis.json", "w"), ensure_ascii=False, indent=2)
print("ROLLOUT_VIABLE" if best >= 0.10 else "ROLLOUT_INFEASIBLE", best)
sys.exit(0 if best >= 0.10 else 5)
PY
if [ "$VIABLE" != "1" ]; then
  backup "$EVIDENCE" "evidence"
  echo "=== HERO RUN ENDED INFEASIBLE: no correctness policy recovers 10% of sampled turns ==="
  exit 0
fi

echo "=== stage 3: base evaluation ($(date -u +%H:%M:%S)) ==="
cd "$PROJECT"
python -m scripts.hero_muse_evaluate --data-root "$EXPORT" --revision "$REV" --checkout-root /workspace \
  --reward-config "$REWARDS" --label base --batch-size "$EVAL_BATCH" --max-new-tokens 768 \
  --output "$EVIDENCE/eval_base.json" --predictions "$EVIDENCE/predictions_base.jsonl"
backup "$EVIDENCE/eval_base.json" evidence/eval_base.json

echo "=== stage 4: Halo offline image GRPO ($(date -u +%H:%M:%S)) ==="
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$EVIDENCE/gpu_memory.log" 2>/dev/null || true; sleep 5; done ) &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT
cd /workspace
TRAIN_START=$(date +%s)
if [ "$MAX_STEPS" -gt 0 ]; then
  torchexit=0
  torchrun --nproc_per_node=1 scripts/training/grpo/offline.py "$CONFIG" \
    --max_steps="$MAX_STEPS" --gradient_accumulation_steps="$ACCUM" --save_steps=50 --save_total_limit=2 \
    2>&1 | tee "$EVIDENCE/train.log" || torchexit=$?
else
  torchexit=0
  torchrun --nproc_per_node=1 scripts/training/grpo/offline.py "$CONFIG" \
    --gradient_accumulation_steps="$ACCUM" --save_steps=50 --save_total_limit=2 \
    2>&1 | tee "$EVIDENCE/train.log" || torchexit=$?
fi
TRAIN_SECONDS=$(( $(date +%s) - TRAIN_START ))
kill $SMI_PID 2>/dev/null || true
trap - EXIT
echo "torchrun exit code: $torchexit"
ADAPTER=$(ls -d /workspace/rundata/train/offline-grpo/checkpoint-* 2>/dev/null | sort -V | tail -1)
if [ -z "${ADAPTER:-}" ]; then
  echo "NO CHECKPOINT SAVED: the trainer wrote no checkpoint directory"
  backup "$EVIDENCE" "evidence"
  exit 1
fi
echo "adapter checkpoint: $ADAPTER"
ls -la "$ADAPTER"
# Back the adapter up before any reporting assertion or evaluation can fail.
backup "$ADAPTER" "checkpoint"
cp -r "$ADAPTER" "$EVIDENCE/checkpoint"
cp "$EVIDENCE/train.log" "$EVIDENCE/train.log.keep"

echo "=== stage 4b: training log check (non-fatal) ($(date -u +%H:%M:%S)) ==="
python - "$TRAIN_SECONDS" <<'PY'
import re, sys
log = open("/workspace/rundata/evidence/train.log", encoding="utf-8", errors="replace").read()
steps = re.findall(r"\{[^\n]*'loss'[^\n]*\}", log)
norms = re.findall(r"'grad_norm':\s*'?([-0-9.eE+]+)'?", log)
state = re.findall(r'"train_steps_per_second":\s*([0-9.eE+-]+)', log)
finite = [float(v) for v in norms if float(v) == float(v) and abs(float(v)) != float("inf")]
print("logged step lines:", len(steps), "grad norms:", len(norms), "finite:", len(finite),
      "first:", norms[:3], "last:", norms[-3:] if norms else [])
print("train_steps_per_second:", state[:2])
if norms and len(finite) == len(norms):
    print(f"TRAIN CHECK OK: {len(norms)} finite grad norms over {int(sys.argv[1])} s")
else:
    print("TRAIN CHECK WARNING: the log's grad_norm extraction found none or a non-finite value; the checkpoint is backed up")
PY

echo "=== stage 5: trained evaluation ($(date -u +%H:%M:%S)) ==="
cd "$PROJECT"
python -m scripts.hero_muse_evaluate --data-root "$EXPORT" --revision "$REV" --checkout-root /workspace \
  --reward-config "$REWARDS" --label trained --adapter "$ADAPTER" --batch-size "$EVAL_BATCH" --max-new-tokens 768 \
  --output "$EVIDENCE/eval_trained.json" --predictions "$EVIDENCE/predictions_trained.jsonl"
backup "$EVIDENCE/eval_trained.json" evidence/eval_trained.json

echo "=== stage 6: base vs trained decision ($(date -u +%H:%M:%S)) ==="
python - "$EVIDENCE" <<'PY'
import json, sys
evidence = sys.argv[1]
base = json.load(open(f"{evidence}/eval_base.json"))
trained = json.load(open(f"{evidence}/eval_trained.json"))
assert base["count"] == trained["count"], (base["count"], trained["count"])
bo, to = base["overall"], trained["overall"]
metrics = ("strict_accuracy", "lenient_accuracy", "format_compliance", "thai_language_consistency_rate")
print(f"{'metric':<32}{'base':>10}{'trained':>10}{'delta':>10}")
for name in metrics:
    print(f"{name:<32}{bo[name]:>10.4f}{to[name]:>10.4f}{to[name] - bo[name]:>+10.4f}")
for source in sorted(base["by_source"]):
    print(f"  {source}: strict {base['by_source'][source]['strict_accuracy']:.4f} -> "
          f"{trained['by_source'][source]['strict_accuracy']:.4f}")
beats = to["strict_accuracy"] > bo["strict_accuracy"]
decision = {
    "beats_base": beats,
    "contract": "strict accuracy on the fixed validation selection, same prompt/template/decoding",
    "base": base,
    "trained": trained,
    "rows": trained["count"],
    "base_seconds": base["seconds"],
    "trained_seconds": trained["seconds"],
}
json.dump(decision, open(f"{evidence}/decision.json", "w"), ensure_ascii=False, indent=2, sort_keys=True)
print("BEATS_BASE" if beats else "DOES_NOT_BEAT_BASE")
PY
PEAK=$(awk 'BEGIN{m=0} {if ($1+0>m) m=$1+0} END{print m}' "$EVIDENCE/gpu_memory.log")
ELAPSED=$(( $(date +%s) - STARTED ))
{
  printf "run: muse-hero-v2\n"
  printf "started_utc: %s\n" "$(date -u -d @$STARTED +%Y-%m-%dT%H:%M:%SZ)"
  printf "elapsed_seconds: %s\n" "$ELAPSED"
  printf "peak_gpu_memory_mib: %s\n" "$PEAK"
  printf "train_seconds: %s\n" "$TRAIN_SECONDS"
  printf "torchrun_exit: %s\n" "$torchexit"
  printf "prompts: %s\nsamples: %s\naccum: %s\n" "$PROMPTS" "$SAMPLES" "$ACCUM"
  printf "adapter_checkpoint: %s\n" "$ADAPTER"
} > "$EVIDENCE/summary.txt"
cat "$EVIDENCE/summary.txt"

echo "=== stage 7: publish ($(date -u +%H:%M:%S)) ==="
BEATS=$(python -c "import json;print('1' if json.load(open('$EVIDENCE/decision.json'))['beats_base'] else '0')")
if [ "$BEATS" = "1" ]; then
  python -m scripts.hero_muse_publish --data-root "$EXPORT" --adapter "$ADAPTER" \
    --repo-id SmartWhatt/thai-spatial-muse-hero --revision "$REV" --checkout-root /workspace \
    --config "$CONFIG" --metrics-base "$EVIDENCE/eval_base.json" \
    --metrics-trained "$EVIDENCE/eval_trained.json" --rollout-stats "$EVIDENCE/rollout.stats.json" \
    --output "$EVIDENCE/publication.json" --work-dir "$RUNDATA/publish" || \
    echo "WARNING: publication failed; the checkpoint and metrics are backed up"
else
  echo "NOT PUBLISHING: the trained model does not beat its base on strict validation accuracy"
fi

echo "=== stage 8: evidence upload ($(date -u +%H:%M:%S)) ==="
backup "$EVIDENCE" "evidence"
echo "=== HERO ROUND COMPLETE ($(date -u +%H:%M:%S)) ==="
