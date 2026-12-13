#!/usr/bin/env bash
# Reproduce the ft-hf result with ONE in-image command: generate greedy completions for the base model
# and the merged offline-GRPO checkpoint with transformers (the model's own processor and chat template),
# then score both with the repository's evaluators and print the paired comparison.
#
#   bash competition/hero-20261213/submissions/ft-hf/reproduce.sh            # base + checkpoint + paired
#   bash competition/hero-20261213/submissions/ft-hf/reproduce.sh eval       # one model (eval_command)
#   LIMIT=800 REPEATS=3 bash .../reproduce.sh                               # the full set, three passes
#   LIMIT=800 REPEATS=3 SEEDS=0,1,2 bash .../reproduce.sh                   # three passes, labelled with the three eval seeds
#
# Runs inside the public Halo image of the release base_commit is on (1.3.1: `hopper-1.3.1` /
# `blackwell-1.3.1`, which carry torch, transformers, pyarrow and Pillow). No Docker, no vLLM server, no
# token once the model and dataset are public, no installs, and every output goes under $WORK (outside the
# checkout). One GPU.
#
# It reuses the reproduction tooling the repro agent owns, at competition/hero-20261213/repro/:
#   fetch_inputs.py  — pinned model + dataset download
#   build_clean_val.py — rebuild the frozen clean-validation document (per-source 400, seed 42)
#   repeat_job.py    — generate and score base vs checkpoint, REPEATS passes per side, paired delta
#   smoke_job.py     — generate and score one model
# That directory must be present in the commit that is handed in (it is developed on hero/repro).
#
# The default LIMIT=200 scores the real-photo prefix of the frozen document. LIMIT=800 adds the rendered
# partition; fetch_inputs.py already downloads the two rendered image shards its rows live in.
#
# STATUS: the short 40-row pipeline check (submission.yaml's run.command, HF Jobs job
# 6b1ea25d83f78225c4a2a5b1, one H200) completed end to end in 261 s, so run.minutes is 5. The full
# 800-row 3-seed evaluation (finetune.eval_command) took 5,231 s (88 minutes) in job
# 6b1e701c83f78225c4a2675d. Executing from a clean checkout on the base commit is still pending
# (validation.md G5).
set -euo pipefail

ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"

REPRO_DIR=${REPRO_DIR:-competition/hero-20261213/repro}
WORK=${WORK:-/tmp/ft-hf-repro}
LIMIT=${LIMIT:-200}
REPEATS=${REPEATS:-1}
SEEDS=${SEEDS:-}
BATCH_SIZE=${BATCH_SIZE:-16}
CONFIG=${CONFIG:-projects/thai_spatial/configs/eval/combined.yaml}
# The project evaluators run with projects/thai_spatial as their working directory, so resolve a
# relative config path against the checkout root before passing it on.
case "$CONFIG" in
    /*) ;;
    *) CONFIG="$ROOT/$CONFIG" ;;
esac
MODE=${1:-all}

if [ ! -f "$REPRO_DIR/repeat_job.py" ] || [ ! -f "$REPRO_DIR/fetch_inputs.py" ] || [ ! -f "$REPRO_DIR/build_clean_val.py" ]; then
    echo "missing the repro tooling under $REPRO_DIR" >&2
    echo "it is developed on branch hero/repro and must be merged into the submission branch; see reproduce.md" >&2
    exit 2
fi

mkdir -p "$WORK"
export HF_HOME=${HF_HOME:-$WORK/hf}
export PYTHONPATH="$ROOT/projects/thai_spatial${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

echo "== ft-hf reproduce: mode=$MODE limit=$LIMIT repeats=$REPEATS work=$WORK =="

# 1. Pinned inputs: the trained checkpoint, and the base policy for the paired comparison.
if [ "$MODE" = "all" ]; then
    python "$REPRO_DIR/fetch_inputs.py" --work-dir "$WORK" --with-base
else
    python "$REPRO_DIR/fetch_inputs.py" --work-dir "$WORK"
fi

# 2. Rebuild the frozen clean-validation document the combined arm scored (deterministic).
python "$REPRO_DIR/build_clean_val.py" --qa-dir "$WORK/dataset/qa" --out-dir "$WORK/clean"

# 3. Generate with transformers and score with the project's evaluators.
if [ "$MODE" = "all" ]; then
    python "$REPRO_DIR/repeat_job.py" \
        --clean-doc "$WORK/clean/clean_combined_val.json" \
        --image-dir "$WORK/dataset/images" \
        --trained-dir "$WORK/model" \
        --base-dir "$WORK/base" \
        --out-dir "$WORK/out" \
        --config "$CONFIG" \
        --limit "$LIMIT" \
        --repeats "$REPEATS" \
        --seeds "$SEEDS" \
        --batch-size "$BATCH_SIZE" \
        --deadline-minutes "${DEADLINE_MINUTES:-180}" \
        --no-upload
    python - "$WORK/out/repeat_result.json" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"rows scored per side : {report['sample']['n']}")
print(f"passes per side      : {report['completed_repeats']} of {report['requested_repeats']} requested")
for side in ("base", "trained"):
    block = report["per_side"][side]
    print(f"{side:<8} native strict:   {block['strict']['values']}")
    print(f"{side:<8} combined strict: {block['combined']['symbolic_accuracy']['values']}")
if "paired" in report:
    paired = report["paired"]
    print(
        "combined paired: trained {candidate_accuracy:.5f} vs base {baseline_accuracy:.5f} "
        "(delta {delta:+.4f}; trained-only {candidate_only_correct}, base-only {baseline_only_correct}, "
        "McNemar chi2 {mcnemar_chi2:.4f})".format(**paired)
    )
PY
else
    python "$REPRO_DIR/smoke_job.py" \
        --clean-doc "$WORK/clean/clean_combined_val.json" \
        --image-dir "$WORK/dataset/images" \
        --model-dir "${MODEL_DIR:-$WORK/model}" \
        --config "$CONFIG" \
        --out-dir "$WORK/out-eval" \
        --limit "$LIMIT" \
        --batch-size "$BATCH_SIZE" \
        --no-upload
fi
