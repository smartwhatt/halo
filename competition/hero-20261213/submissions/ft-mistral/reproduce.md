# ft-mistral — how to reproduce

Everything runs inside Halo's public image (`public.ecr.aws/whitecircle/halo:hopper`, one H200 for
the runs in this package) from a clean checkout. No token is needed once the model and dataset
repositories are public; nothing uploads a secret; outputs go outside the repository.

## 1. The result measurement (the official eval command)

```bash
bash competition/hero-20261213/submissions/ft-mistral/reproduce.sh
```

This is both `run.command` and `finetune.eval_command` in the manifest. It:

1. downloads the pinned dataset release `SmartWhatt/thai-spatial-unified` @ `6c696f3c...` (the
   evaluation image shards) and recovers the native records with Halo's own VLM render path;
2. loads the frozen 200-row mixed clean-validation manifest committed as
   `eval_manifest.json` in this directory (100 real + 100 rendered, `selection_sha256
   556f38ae7b52af957046a2531baf98ea908ee762c73bbe275c8ef8d6cc412b33`) and hard-fails if the
   selection hash differs;
3. loads `mistralai/Ministral-3-8B-Instruct-2512-BF16` @ `fb3313d27dd71163eb24636a1845883489b542f2`
   and then the round-1 adapter `SmartWhatt/thai-spatial-ministral-drift` @
   `a39d3aae4a839ed400adb7849bf82c0a1601b684` on top;
4. for each seed in 0,1,2: seeds the process, generates the base predictions and the adapter
   predictions with the same prompt/processor/image clamp and greedy decoding, and scores each side
   with the project's combined evaluator;
5. pairs the two sides per pass (48-project's own comparator), runs the project's semantic answer
   policy on the same predictions, and prints one `REPEAT_RESULT` JSON line plus a per-pass summary.

Measured runtime and cost are in `validation.md` (one H200 job; three passes per side). The
template's 30-minute rerun budget excludes the evaluation itself.

**The 30-minute split.** `run.command` (section 2 of the manifest) is the same script in its short
pipeline-check mode:

```bash
SEEDS=0 LIMIT=40 STRIDE=5 NO_UPLOAD=1 bash competition/hero-20261213/submissions/ft-mistral/reproduce.sh
```

It runs the whole chain (download, record recovery, both model loads, generation, scoring, pairing)
on a 40-row mixed sample in a measured 7 minutes on one H200, which fits the judges' 30-minute rerun
budget. It is a check that the reproduce path works; it contributes no number to `result`.
`finetune.eval_command` is the full command above, which the template exempts from that budget
("apart from retraining and evaluating a model").

Environment knobs: `WORK_DIR` (scratch directory), `MODEL_REPO`/`MODEL_REVISION` (defaults point at
the published drift adapter), `SEEDS` (default `0,1,2`).

## 2. The training command in the manifest (round-1 recipe, for provenance)

```bash
python scripts/training/grpo/offline.py \
  competition/hero-20261213/submissions/ft-mistral/training-config.yaml
```

`training-config.yaml` is the exact Halo offline-GRPO config the round-1 run used, copied from the
run's backup; its `dataset:` and `output_dir:` paths are the run's private container paths
(`/workspace/run/hero/...`). The training rows are the cached rollout rows preserved at
`hf://datasets/SmartWhatt/thai-spatial-hfjobs/artifacts/ministral-hero-87ac465b/training/`
(private work repository): `offline_grpo_train.jsonl` (rows), `completions.jsonl`, `rewards.jsonl`,
`adapter/` (the adapter published as the drift repository). Repoint `dataset:` at a downloaded copy of
`offline_grpo_train.jsonl` to retrain. The job ran on one H200: 320 prompts × 8 rollouts (20.2 min
rollout) then 304 optimizer steps (14.8 min training), in `6b1e4025cc12545d65664f20`.

## 3. The diagnosis run (the evidence behind the drift claim)

```bash
# inside the same private work environment (needs a HF token to read the work dataset)
python -m hfjobs.ministral_diagnose --workdir /workspace/run/diagnose
```

Job `6b1e728a83f78225c4a26a70` (16.1 min, H200). It replays the stored rewards, checks prompt /
completion token parity, regenerates base and adapter predictions on the same 200 rows and writes the
per-row paired evidence. The findings are in
`competition/hero-20261213/diagnosis/recovery/mistral/FINDINGS-mistral-recovery.md`; the machine
summary is `competition/hero-20261213/diagnosis/recovery/mistral/recovery-evidence.json`.

## 4. The bounded recovery run (mitigation evidence, not a submitted model)

```bash
python -m hfjobs.ministral_recover --workdir /workspace/run/recover --steps 120 --learning-rate 2e-7
```

Job `6b1e776983f78225c4a270cf` (23.9 min, H200): 120 groups (68 real + 52 rendered), LR 2e-7, KL
0.02 against the adapters-off base, checkpoints every 30 steps, a pre-registered 60-row selection. No
checkpoint reached the bar (the earliest checkpoint not below the base), so nothing was selected and
**no adapter weights were retained** — the recovery repository keeps the config, the per-checkpoint
predictions and the metrics. Its config is `recovery_config.yaml` in the recovery repository; the
driver is `projects/thai_spatial/hfjobs/ministral_recover.py`.

## 5. Package files

| File | What it is |
| --- | --- |
| `submission.yaml` | the filled official manifest for this track |
| `SUBMISSION.md` | the one-page description |
| `eval_manifest.json` | the frozen 200-row evaluation contract (1.0 MB) |
| `reproduce.sh` | the one-command measurement |
| `training-config.yaml` | the round-1 Halo offline-GRPO config |
| `model-card-drift.md` | the card published with the drift adapter |
| `model-card-recovery.md` | the card published with the recovery evidence |
| `validation.md` | official key/type validation, the 3-repeat evidence and its measured numbers |
| `open_questions.md` | eligibility risk, primary-checkpoint choice, publication/lead actions |
