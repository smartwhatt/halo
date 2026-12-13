#!/usr/bin/env bash
# Muse Glimmer 30B recovery round, resumed from the base-policy rollout the first attempt sampled and saved.
#
# The first round attempt sampled and exported its 300 x 8 rollout, uploaded it to the private evidence dataset,
# then stopped at the parity check on a false positive in the checker (two answered turns whose to=user segment
# was empty, which the row builder correctly drops). No base evaluation and no training step ran in it, so this
# script rebuilds the same data root, restores that exact rollout, re-runs the fixed parity gate, and then the
# base evaluation, one training pass, every checkpoint's evaluation and the publish decision.
set -euo pipefail

REV=1297fd7dfeac4598948a5d15886968435c81c2b7
DATASET_REV=6c696f3c3265b225f703a565cf9c71a3e2cdf5d5
SAVED_STAMP=${SAVED_STAMP:-20261213T104913Z}
PROJECT=/workspace/projects/thai_spatial
RUNDATA=/workspace/rundata
EXPORT=$RUNDATA/export
PKG=$RUNDATA/raw/unified-v1.1.0
SAVED=$RUNDATA/saved
CONFIG=/workspace/competition/hero-20261213/muse/offline-grpo-muse-glimmer-30b-thai-spatial.yaml
REWARDS=$PROJECT/configs/rl/rewards_gated_auxiliary.yaml
EVIDENCE=$RUNDATA/evidence
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
PROMPTS=${PROMPTS:-300}
EVAL_PER_SOURCE=${EVAL_PER_SOURCE:-100}
EVAL_BATCH=${EVAL_BATCH:-24}
ACCUM=${ACCUM:-8}
SAVE_STEPS=${SAVE_STEPS:-50}
export PYTHONPATH=$PROJECT
export HF_HOME=/workspace/hf
export HF_TOKEN=${HF_TOKEN:?HF_TOKEN is injected by the job}
export TOKENIZERS_PARALLELISM=false
mkdir -p "$PKG" "$EXPORT" "$EVIDENCE" "$SAVED" "$HF_HOME"
STARTED=$(date +%s)

backup() {
  local source=$1 target=$2
  hf upload SmartWhatt/thai-spatial-hfjobs "$source" "hero/muse-recovery-${STAMP}/${target}" \
    --repo-type dataset --private --commit-message "muse recovery ${target} ${STAMP}" || \
    echo "WARNING: backup of ${target} failed"
}

echo "=== recovery round (resumed from rollout ${SAVED_STAMP}) ($(date -u +%H:%M:%S)) ==="

echo "=== stage 0: the saved base-policy rollout ($(date -u +%H:%M:%S)) ==="
hf download SmartWhatt/thai-spatial-hfjobs --repo-type dataset --local-dir "$SAVED" \
  "hero/muse-recovery-${SAVED_STAMP}/rl/offline_grpo/rollout.samples.jsonl" \
  "hero/muse-recovery-${SAVED_STAMP}/rl/offline_grpo/train.jsonl" \
  "hero/muse-recovery-${SAVED_STAMP}/rl/offline_grpo/rollout.stats.json" \
  "hero/muse-recovery-${SAVED_STAMP}/evidence/selection.json"
SAVED_ROOT=$SAVED/hero/muse-recovery-${SAVED_STAMP}

echo "=== stage 1: the same data root the rollout was sampled from ($(date -u +%H:%M:%S)) ==="
hf download SmartWhatt/thai-spatial-unified --repo-type dataset --revision "$DATASET_REV" --local-dir "$PKG"
cd "$PROJECT"
python -m scripts.hero_muse_prepare --package "$PKG" --data-root "$EXPORT" \
  --pool-rows "$PROMPTS" --eval-per-source "$EVAL_PER_SOURCE" --eval-split val
python - "$SAVED_ROOT" <<'PY'
import json, sys
from pathlib import Path
saved = Path(sys.argv[1])
prepared = json.load(open("/workspace/rundata/export/selection.json", encoding="utf-8"))
previous = json.load(open(saved / "evidence" / "selection.json", encoding="utf-8"))
for key in ("prompt_path", "prompt_version", "pool_by_source", "eval_by_source"):
    assert prepared[key] == previous[key], (key, prepared[key], previous[key])
assert [row["qa_id"] for row in prepared["pool"]] == [row["qa_id"] for row in previous["pool"]], "pool ids changed"
assert [row["qa_id"] for row in prepared["eval"]] == [row["qa_id"] for row in previous["eval"]], "eval ids changed"
rows = [json.loads(line) for line in open(saved / "rl" / "offline_grpo" / "train.jsonl")]
missing = [row["images"][0] for row in rows if not Path(row["images"][0]).is_file()]
assert not missing, f"{len(missing)} row image files were not recovered, first {missing[:1]}"
print(f"SELECTION_IDENTITY OK: {len(prepared['pool'])} pool, {len(prepared['eval'])} eval rows, "
      f"{len(rows)} exported groups and all their images recovered")
PY

echo "=== stage 2: restore the saved rollout into the data root ($(date -u +%H:%M:%S)) ==="
mkdir -p "$EXPORT/rl/offline_grpo"
cp "$SAVED_ROOT"/rl/offline_grpo/train.jsonl "$EXPORT/rl/offline_grpo/train.jsonl"
cp "$SAVED_ROOT"/rl/offline_grpo/rollout.samples.jsonl "$EXPORT/rl/offline_grpo/rollout.samples.jsonl"
cp "$SAVED_ROOT"/rl/offline_grpo/rollout.stats.json "$EXPORT/rl/offline_grpo/rollout.stats.json"
cp "$SAVED_ROOT"/evidence/selection.json "$EVIDENCE/selection.json"
cp "$EXPORT/rl/offline_grpo/rollout.stats.json" "$EVIDENCE/rollout.stats.json"
cp "$EXPORT/rl/offline_grpo/rollout.samples.jsonl" "$EVIDENCE/rollout.samples.jsonl"

echo "=== stage 2b: parity gate on the exported rows ($(date -u +%H:%M:%S)) ==="
python -m scripts.hero_muse_parity_gate --data-root "$EXPORT" --revision "$REV" --checkout-root /workspace \
  --max-completion-length 776 --output "$EVIDENCE/parity_gate.json" --show-fabricated 3
backup "$EVIDENCE/parity_gate.json" evidence/parity_gate.json

echo "=== stage 2c: reward and export viability guard ($(date -u +%H:%M:%S)) ==="
python - <<'PY'
import json
stats = json.load(open("/workspace/rundata/evidence/rollout.stats.json", encoding="utf-8"))
overall = stats["overall"]
print("samples", stats["samples"], "groups", stats["rows"], "tokens/s", stats["tokens_per_second"])
print("correct rates: strict", overall["strict_correct_rate"], "semantic", overall["semantic_correct_rate"],
      "lenient", overall["lenient_correct_rate"], "| matching", stats["matching"])
print("exported groups", stats.get("exported_groups"), "exported completions", stats.get("exported_completions"))
print("dropped no-answer completions", stats.get("dropped_no_answer_completions"),
      "| dropped groups under two answered", stats.get("dropped_groups_under_two_answered"))
best = max(overall["strict_correct_rate"], overall["semantic_correct_rate"])
viable = best >= 0.10 and int(stats.get("exported_completions", 0)) >= 16
json.dump({"viable": viable, "best_correct_rate": best, "stats": stats},
          open("/workspace/rundata/evidence/reward_diagnosis.json", "w"), ensure_ascii=False, indent=2)
print("ROUND_VIABLE" if viable else "ROUND_INFEASIBLE", best)
assert viable, "the exported rows carry less than 16 completions or no correctness signal"
PY

echo "=== stage 3: base evaluation on the 200-row selection ($(date -u +%H:%M:%S)) ==="
cd "$PROJECT"
python -m scripts.hero_muse_evaluate --data-root "$EXPORT" --revision "$REV" --checkout-root /workspace \
  --reward-config "$REWARDS" --label base --batch-size "$EVAL_BATCH" --max-new-tokens 768 \
  --output "$EVIDENCE/eval_base.json" --predictions "$EVIDENCE/predictions_base.jsonl"
backup "$EVIDENCE/eval_base.json" evidence/eval_base.json
backup "$EVIDENCE/predictions_base.jsonl" evidence/predictions_base.jsonl

echo "=== stage 4: Halo offline image GRPO, one pass ($(date -u +%H:%M:%S)) ==="
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$EVIDENCE/gpu_memory.log" 2>/dev/null || true; sleep 5; done ) &
SMI_PID=$!
trap 'kill $SMI_PID 2>/dev/null || true' EXIT
cd /workspace
TRAIN_START=$(date +%s)
torchexit=0
torchrun --nproc_per_node=1 scripts/training/grpo/offline.py "$CONFIG" \
  --gradient_accumulation_steps="$ACCUM" --save_steps="$SAVE_STEPS" --save_total_limit=2 \
  2>&1 | tee "$EVIDENCE/train.log" || torchexit=$?
TRAIN_SECONDS=$(( $(date +%s) - TRAIN_START ))
kill $SMI_PID 2>/dev/null || true
trap - EXIT
echo "torchrun exit code: $torchexit"
CHECKPOINTS=$(ls -d /workspace/rundata/train/offline-grpo/checkpoint-* 2>/dev/null | sort -V || true)
if [ -z "$CHECKPOINTS" ]; then
  echo "NO CHECKPOINT SAVED: the trainer wrote no checkpoint directory"
  backup "$EVIDENCE" "evidence"
  exit 1
fi
echo "checkpoints: $CHECKPOINTS"
# The adapter goes to the private evidence repo before any evaluation or reporting can fail.
for CKPT in $CHECKPOINTS; do backup "$CKPT" "checkpoint/$(basename "$CKPT")"; done
cp -r "$(echo "$CHECKPOINTS" | tail -1)" "$EVIDENCE/checkpoint"
cp "$EVIDENCE/train.log" "$EVIDENCE/train.log.keep"
backup "$EVIDENCE" "evidence/training"

echo "=== stage 4b: training log check (non-fatal) ($(date -u +%H:%M:%S)) ==="
python - "$TRAIN_SECONDS" <<'PY'
import re, sys
log = open("/workspace/rundata/evidence/train.log", encoding="utf-8", errors="replace").read()
steps = re.findall(r"\{[^\n]*'loss'[^\n]*\}", log)
norms = re.findall(r"'grad_norm':\s*'?\s*([-0-9.eE+]+)'?", log)
state = re.findall(r'"train_steps_per_second":\s*([0-9.eE+-]+)', log)
kept = re.findall(r"[Kk]ept (\d+)/(\d+) (?:training|evaluation) groups", log)
finite = [float(v) for v in norms if float(v) == float(v) and abs(float(v)) != float("inf")]
print("logged step lines:", len(steps), "grad norms:", len(norms), "finite:", len(finite),
      "first:", norms[:3], "last:", norms[-3:] if norms else [])
print("train_steps_per_second:", state[:2])
if kept:
    print("VARIANCE_GROUPS kept {}/{} training groups (drop_degenerate_groups)".format(kept[-1][0], kept[-1][1]))
if norms and len(finite) == len(norms):
    print(f"TRAIN CHECK OK: {len(norms)} finite grad norms over {int(sys.argv[1])} s")
else:
    print("TRAIN CHECK WARNING: the log's grad_norm extraction found none or a non-finite value; the checkpoint is backed up")
PY

echo "=== stage 5: every checkpoint evaluated on the same 200 rows ($(date -u +%H:%M:%S)) ==="
cd "$PROJECT"
for CKPT in $CHECKPOINTS; do
  NAME=$(basename "$CKPT")
  python -m scripts.hero_muse_evaluate --data-root "$EXPORT" --revision "$REV" --checkout-root /workspace \
    --reward-config "$REWARDS" --label "$NAME" --adapter "$CKPT" --batch-size "$EVAL_BATCH" --max-new-tokens 768 \
    --output "$EVIDENCE/eval_${NAME}.json" --predictions "$EVIDENCE/predictions_${NAME}.jsonl"
done

echo "=== stage 6: base vs selected checkpoint decision ($(date -u +%H:%M:%S)) ==="
python - "$EVIDENCE" "$CHECKPOINTS" <<'PY'
import json, os, shutil, sys
evidence, checkpoints = sys.argv[1], sys.argv[2].split()
base = json.load(open(f"{evidence}/eval_base.json"))
candidates = []
for checkpoint in checkpoints:
    name = os.path.basename(checkpoint)
    metrics = json.load(open(f"{evidence}/eval_{name}.json"))
    assert metrics["count"] == base["count"] == 200, (metrics["count"], base["count"])
    candidates.append({"checkpoint": name, "metrics": metrics})
best = sorted(
    candidates,
    key=lambda candidate: (
        candidate["metrics"]["overall"]["strict_accuracy"],
        candidate["metrics"]["overall"]["lenient_accuracy"],
        candidate["checkpoint"],
    ),
)[-1]
shutil.copyfile(f"{evidence}/eval_{best['checkpoint']}.json", f"{evidence}/eval_selected.json")
bo, to = base["overall"], best["metrics"]["overall"]
metrics = ("strict_accuracy", "lenient_accuracy", "format_compliance", "thai_language_consistency_rate")
print(f"{'metric':<32}{'base':>10}{'trained':>10}{'delta':>10}")
for name in metrics:
    print(f"{name:<32}{bo[name]:>10.4f}{to[name]:>10.4f}{to[name] - bo[name]:>+10.4f}")
for source in sorted(base["by_source"]):
    print(f"  {source}: strict {base['by_source'][source]['strict_accuracy']:.4f} -> "
          f"{best['metrics']['by_source'][source]['strict_accuracy']:.4f}")
beats = to["strict_accuracy"] > bo["strict_accuracy"]
decision = {
    "beats_base": beats,
    "contract": "strict accuracy on the fixed 200-row validation selection, same prompt/template/decoding",
    "selected_checkpoint": best["checkpoint"],
    "candidates": [
        {"checkpoint": candidate["checkpoint"],
         "strict_accuracy": candidate["metrics"]["overall"]["strict_accuracy"],
         "lenient_accuracy": candidate["metrics"]["overall"]["lenient_accuracy"]}
        for candidate in candidates
    ],
    "base": base,
    "trained": best["metrics"],
    "rows": best["metrics"]["count"],
}
json.dump(decision, open(f"{evidence}/decision.json", "w"), ensure_ascii=False, indent=2, sort_keys=True)
print("BEATS_BASE" if beats else "DOES_NOT_BEAT_BASE", best["checkpoint"])
PY

ADAPTER=$(python -c "import json;print(json.load(open('/workspace/rundata/evidence/decision.json'))['selected_checkpoint'])")
ADAPTER_PATH=/workspace/rundata/train/offline-grpo/$ADAPTER
BEATS=$(python -c "import json;print('1' if json.load(open('/workspace/rundata/evidence/decision.json'))['beats_base'] else '0')")
if [ "$BEATS" = "1" ]; then
  python -m scripts.hero_muse_publish --data-root "$EXPORT" --adapter "$ADAPTER_PATH" \
    --repo-id SmartWhatt/thai-spatial-muse-hero --revision "$REV" --checkout-root /workspace \
    --config "$CONFIG" --metrics-base "$EVIDENCE/eval_base.json" \
    --metrics-trained "$EVIDENCE/eval_selected.json" --rollout-stats "$EVIDENCE/rollout.stats.json" \
    --output "$EVIDENCE/publication.json" --work-dir "$RUNDATA/publish" || \
    echo "WARNING: publication failed; the checkpoint and metrics are backed up"
else
  echo "NOT PUBLISHING: the selected checkpoint does not beat its base on strict validation accuracy"
fi

echo "=== stage 7: summary + evidence ($(date -u +%H:%M:%S)) ==="
PEAK=$(awk 'BEGIN{m=0} {if ($1+0>m) m=$1+0} END{print m}' "$EVIDENCE/gpu_memory.log")
ELAPSED=$(( $(date +%s) - STARTED ))
{
  printf "run: muse-recovery-round-resumed\n"
  printf "saved_rollout: %s\n" "$SAVED_STAMP"
  printf "started_utc: %s\n" "$(date -u -d @$STARTED +%Y-%m-%dT%H:%M:%SZ)"
  printf "elapsed_seconds: %s\n" "$ELAPSED"
  printf "peak_gpu_memory_mib: %s\n" "$PEAK"
  printf "train_seconds: %s\n" "$TRAIN_SECONDS"
  printf "torchrun_exit: %s\n" "$torchexit"
  printf "prompts: %s\nsamples: %s\naccum: %s\n" "$PROMPTS" "2400" "$ACCUM"
  printf "checkpoints: %s\n" "$CHECKPOINTS"
  printf "selected_checkpoint: %s\n" "$ADAPTER"
  printf "beats_base: %s\n" "$BEATS"
} > "$EVIDENCE/summary.txt"
cat "$EVIDENCE/summary.txt"
backup "$EVIDENCE" "evidence"
echo "=== RECOVERY ROUND COMPLETE ($(date -u +%H:%M:%S)) ==="
