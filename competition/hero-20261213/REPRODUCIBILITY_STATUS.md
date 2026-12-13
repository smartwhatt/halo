# Reproducibility status — ft-hf, as of 2026-12-13 (pre-publication)

This is the current status of the judged `ft-hf` package. It supersedes the open items in
`REPRODUCIBILITY.md` §8 where the two disagree (that report is the long-form evidence record from the
earlier work; this file is the go/no-go state). Nothing was published or pushed to produce it; the spend
below is $0.

Paths under `competition/hero-20261213/diagnosis/` are internal to the private copy and are not part of
the public fork; they are named here as the team's evidence.

**Delivery branches:** prepared tip `final/hf` @ `66333f59` (root files validated 0 errors /
0 warnings, `reproduce.sh` included, `final_review: false`); the public artifact is one scrubbed commit
on `f46dfdbb…` pushed with that **same SHA** to the private copy and `github.com/smartwhatt/halo` as
`submission/ft-hf` (`PUBLIC_CODE_PLAN.md`). The private root files and the package copy are
byte-identical. `run.command` is the 40-row / 5-minute check; `finetune.eval_command` is the 800-row /
88-minute measurement.

## 1. What is verified

| Check | Result | Evidence |
| --- | --- | --- |
| The `run.command` target exists in the delivery tree and in the scrub export | **PASS** — `competition/hero-20261213/submissions/ft-hf/reproduce.sh` present, executable, `bash -n` clean | export of `final/hf` @ `66333f59` (`PUBLIC_CODE_PLAN.md` §1) |
| The repro tooling the command needs is included in the export | **PASS** — `competition/hero-20261213/repro/` (27 files incl. `fetch_inputs.py`, `build_clean_val.py`, `repeat_job.py`, `repro_common.py`, `smoke_job.py`, `evaluate_clean.py`) plus `projects/thai_spatial/scripts/{evaluate,evaluate_combined}.py` and `configs/eval/combined.yaml` | same export |
| Root submission files are included | **PASS** — `competition/submission.yaml` (19,657 B) and `competition/SUBMISSION.md` (7,212 B) in the export; `SUBMISSION.md` names `submission/ft-hf` | same export |
| Internal review material is excluded | **PASS** — `competition/hero-20261213/diagnosis/` absent from the export | same export |
| The export is clean and portable | **PASS** — 3,973 tracked entries → 3,950 exported; 24 internal files excluded; `--mode verify` PASS (no residual private path, credential, oversized file or private image); 0 residual `${HALO_DATA_ROOT}` paths | `PUBLIC_CODE_PLAN.md` §1; `/tmp/halo-public-export/` |
| The reproduce chain's files are byte-identical between private tree and export | **PASS** — sha256 equal for `reproduce.sh`, `repeat_job.py`, `repro_common.py` and the evaluator/config files (they carry no private paths) | `sha256sum` pair check |
| The declared `run.command` ran from the scrubbed export, not the private checkout | **PASS** — job `6b1eaa52cc12545d6566b9e5`, h200, **COMPLETED**, 264 s, $0.375; exported tree + `LIMIT=40 REPEATS=1 BATCH_SIZE=8`; base 0.525 → checkpoint 0.700 strict on 40 rows (7 trained-only / 0 base-only, McNemar 5.14); matches the private-checkout run of the same command exactly | `hf jobs inspect 6b1eaa52…`; this session |
| The declared evaluation's three stages ran end to end at the declared parameters | **PASS (job evidence)** — HF Jobs `6b1e701c83f78225c4a2675d`: `h200`, image `public.ecr.aws/whitecircle/halo:hopper`, status **COMPLETED**, running 5,231 s, command `fetch_inputs.py --with-base && build_clean_val.py && repeat_job.py --limit 800 --repeats 3 --seeds 0,1,2 --batch-size 32`; rebuilt the frozen selection (`selection_sha256 06037eab…`), SHA-256-verified all 800 images, six passes, base 0.44875 → checkpoint 0.59625 combined strict | `hf jobs inspect 6b1e701c83f78225c4a2675d`; `diagnosis/eval/REPEAT_EVAL.md` |
| The wrapper (`reproduce.sh`) plumbs arguments and reads the report correctly from the exported tree | **PASS (static, no GPU)** — from a git tree built from the export, with only the three GPU stages stubbed: `LIMIT=8 REPEATS=3 SEEDS=0,1,2 BATCH_SIZE=2 bash …/reproduce.sh` printed the rows, 3/3 passes, per-side native and combined values and the paired line; `… reproduce.sh eval` dispatched `smoke_job.py` with `--model-dir` translated. The stubbed files only; the summary block ran for real and its JSON keys match `repeat_job.py`'s report schema | this session, local, $0 |
| Every Python file in the reproduce chain compiles | **PASS** — `python -m py_compile` on all of `competition/hero-20261213/repro/*.py` and the two evaluators | this session, local, $0 |
| `base_commit` is a Halo commit, 40 lowercase hex, ancestor of the delivery work | **PASS** — `f46dfdbb0bd1217101ed308fd449485d0602d01e` = Halo 1.3.1 on `whitecircle/halo` `competition`, ancestor of `submission/ft-hf`; image `public.ecr.aws/whitecircle/halo:hopper-1.3.1` | manifest + `git merge-base --is-ancestor` |
| Manifest numbers match the records | **PASS** — result block 0.44875 → 0.59625, +0.1475, 142/24, McNemar 82.46, repeats 3, seed 0; the validator reports 0 errors / 0 warnings (delivery branch) | `diagnosis/eval/repeat_eval_manifest_validation.json`, `repro/ft_hf_manifest_validation.json` |
| Model repository integrity | **PASS** — 20 files / 9,434,984,023 bytes at the pinned revision `cd93beb6…`; weights, adapter, tokenizer and small files hash-match the publication record; anonymous access is 401 today | `REPRODUCIBILITY.md` §5; Hub API re-read 2026-12-13 |
| Dataset revision integrity | **PASS** — pinned `6c696f3c…` resolves; repository HEAD `4891bdd3…` has an identical file list and byte sizes (61 files / 16,300,151,870 B), so HEAD is a metadata-equivalent commit | Hub API tree read 2026-12-13 |
| Export satisfies the competition file limits | **PASS** — largest changed file < 1 MB, no file > 10 MB in the tree, changed files vs `base_commit` 10.33 MB total, no deletions/renames | dry-run public commit, `PUBLIC_CODE_PLAN.md` §4 |

## 2. What still needs the participant (blocks being judged)

| # | Action | Why it blocks |
| --- | --- | --- |
| 1 | Make `SmartWhatt/thai-spatial-4b-rl-combined` public at `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511` (install the public card + remove the private-mount paths in `ancestry.json`/`training_manifest.json`) | the rerun downloads it; a private repo is judged missing |
| 2 | Make `SmartWhatt/thai-spatial-unified` public at `6c696f3c…` (Option A, full mixed-licence) with the corrected card/notice | the rerun downloads its QA tables and 13 image shards; a private dataset is judged missing |
| 3 | Publish the clean eval documents (and the pool manifest; the 1,228-group gated export if the retraining claim is kept) | lets a judge verify the documents instead of only rebuilding one; exact retraining needs the gated export |
| 4 | Publish the Space writeup (public, no sign-in) and enter its URL as `writeup` | required for every track |
| 5 | Post on X linking the writeup and enter the URL as `finetune.post` | required on a post-training track |
| 6 | Set `final_review: true` in the delivered manifest and run the validator on the delivery branch | the judge reads this flag |
| 7 | Push the scrubbed delivery commit with the **same SHA** to the private copy and to `submission/ft-hf` on the public fork; install the `halo-competition` App on the fork | the App reads the public fork; the same SHA is what makes the private-log comparison match |
| 8 | Decide the training seed: record it, or state "not recorded" in the writeup/card (the reconstructed recipe relies on Halo's default; the runtime file is a reconstruction) | an exact retrain cannot be claimed otherwise |
| 9 | Attach trajectories or state they are omitted | an empty `trajectories` is judged in some tracks only; not a rule failure |

## 3. Exact reproduction commands

**The short check** (`run.command`, the 30-minute-budget rerun; measured 5 minutes):

```bash
LIMIT=40 REPEATS=1 BATCH_SIZE=8 bash competition/hero-20261213/submissions/ft-hf/reproduce.sh
```

**The result measurement** (`finetune.eval_command`; the evaluation exception to the 30-minute rule):

```bash
LIMIT=800 REPEATS=3 SEEDS=0,1,2 BATCH_SIZE=32 \
  bash competition/hero-20261213/submissions/ft-hf/reproduce.sh
```

Measured 5,231 s (88 min) of job running time including both model downloads and six passes, on one
H200. Parameters: `LIMIT` (rows per side), `REPEATS`, `SEEDS`, `BATCH_SIZE`, `WORK` (outputs, default
`/tmp/ft-hf-repro`), `CONFIG`. Nothing is uploaded and no token is needed once the artifacts are public.

**Step by step** (what the command runs, if a shorter or partial run is wanted):

```bash
# 1. pinned inputs: checkpoint + base policy + QA tables + the 13 image shards the selection needs
python competition/hero-20261213/repro/fetch_inputs.py --work-dir /tmp/ft-hf-repro --with-base
# 2. rebuild the frozen clean-validation document (deterministic; per-source 400, seed 42)
python competition/hero-20261213/repro/build_clean_val.py \
    --qa-dir /tmp/ft-hf-repro/dataset/qa --out-dir /tmp/ft-hf-repro/clean
# 3. generate + score both sides with the project's evaluators, paired report
python competition/hero-20261213/repro/repeat_job.py \
    --clean-doc /tmp/ft-hf-repro/clean/clean_combined_val.json \
    --image-dir /tmp/ft-hf-repro/dataset/images \
    --trained-dir /tmp/ft-hf-repro/model --base-dir /tmp/ft-hf-repro/base \
    --out-dir /tmp/ft-hf-repro/out \
    --config projects/thai_spatial/configs/eval/combined.yaml \
    --limit 800 --repeats 3 --seeds 0,1,2 --batch-size 32 --no-upload
```

**A shorter check** (costs minutes, useful before the full run): `LIMIT=40 BATCH_SIZE=8 bash …/reproduce.sh`;
row order is 400 real then 400 rendered, so use `--stride 20` in `repeat_job.py`/`evaluate_clean.py` for a
mixed 20 real + 20 rendered sample.

**Single model (eval command path):**

```bash
LIMIT=800 BATCH_SIZE=32 bash competition/hero-20261213/submissions/ft-hf/reproduce.sh eval   # checkpoint
MODEL_DIR=/tmp/ft-hf-repro/base LIMIT=800 BATCH_SIZE=32 \
  bash competition/hero-20261213/submissions/ft-hf/reproduce.sh eval                       # base model
```

**Rebuild the checkpoint** (GPU, ~68 min on one H100; needs the gated export and a repointed recipe):

```bash
python scripts/training/grpo/offline.py competition/hero-20261213/submissions/ft-hf/training-runtime.yaml
#   repoint dataset:/output_dir: at local downloads first (they read ${HALO_DATA_ROOT}/... in the export)
python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir <checkpoint-1100> --output_dir <merged> --streaming
```

**Manifest validation** (from the checkout):

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run --no-project --with pyyaml python \
  competition/hero-20261213/repro/validate_manifest.py --git-repo . \
  --template-ref halo/competition --ancestor-ref submission/ft-hf \
  --expected-release 1.3.1 --official-base f46dfdbb0bd1217101ed308fd449485d0602d01e \
  competition/hero-20261213/submissions/ft-hf/submission.yaml
```

## 4. Remaining risks (ranked)

1. **The 88-minute evaluation is the `finetune.eval_command`, not the 30-minute `run.command`.** The
   submitted `run.command` is the 40-row check measured at 5 minutes (job `6b1eaa25d…`), so the
   organizers' rerun budget is met; the result block comes from the 88-minute `eval_command`, the
   evaluation the template excepts from the rerun budget. If the organizers time out the eval, the
   declared short check still proves the pipeline and the full repeat remains the measurement.
2. **Nothing is public yet.** The model, dataset and eval data are private, so a token-free rerun cannot
   start (`REPRODUCIBILITY.md` §6).
3. **`run.command` has not been executed from a clean checkout.** The three inner stages ran at the
   declared parameters; the wrapper was verified statically. A clean-clone run is still owed.
4. **The training seed is not recorded** and the runtime YAML is a reconstruction, so the retrain claim
   is "reproducible in configuration", not bit-identical.
5. **`repeats: 3` measures determinism, not noise.** Greedy decoding makes all passes identical (spread
   0.0); the independently varying axis is the generation stack (the canonical Modal run scores the
   checkpoint 0.615 vs 0.59625 in-image). The card labels this; a judge comparing stacks should compare
   the accuracy, not the completions.
6. **The sealed test document was scored once** after checkpoint selection; `points[1]` labels it
   one-shot. It is not a held-out number measured after the fact.
7. **Repository HEADs have moved past the pinned revisions.** Model HEAD `fcdf546b…` differs from the pin
   only in `README.md` (card text; data identical); dataset HEAD `4891bdd3…` is content-identical to the
   pin. The manifest and `fetch_inputs.py` pin the immutable revisions; the public card must be installed
   at HEAD before visibility flips.
8. **Two stale comments** in the delivered tooling (the `reproduce.sh` "not yet executed / run.minutes
   empty" header and the `fetch_inputs.py` "private repositories / `HF_TOKEN`" docstring) contradict the
   measured state. Harmless to execution, misleading to a reader; fix in the delivery branch if the
   owners agree (`PUBLIC_CODE_PLAN.md` §3).
9. **Dataset metadata staleness**: `metadata/publication.json` at the pinned revision still describes
   v1.0.0; the corrected record and the card note are part of the dataset publication step.
10. **The public tree is the scrub export** (no `diagnosis/`, host paths rewritten); the private delivery
    branch is pushed with the same SHA, so the organizers' log comparison matches, but a reader diffing
    against the private work branches will see the scrub. It is documented in
    `PUBLIC_CODE_PLAN.md` §5.

## 5. Job and cost record

| Item | Value |
| --- | --- |
| Spend to produce this status | **$0** — no GPU job, no upload, no visibility change; read-only Hub API reads and local checks only |
| The result-block job (already spent earlier) | `6b1e701c83f78225c4a2675d`, HF Jobs `h200`, 5,231 s running = 1.453 h × $5.00/h = **$7.27** (inside the $20 task cap) |
| This session's export verification | free (git archive + local writes); `--mode export`/`--mode verify` twice on the delivery tree |
| A bounded clean-clone GPU smoke | **not run** — not needed to prove the wrapper (verified statically) and it would not fix risk #1; a short run remains available before the cutoff if wanted (~$0.15–$0.40 at `LIMIT=8–40`) |

## 6. No-publication statement

This status was produced without publishing anything: no repository visibility was changed, no file was
uploaded to the Hub, no branch was pushed to the public fork, no Space or X post was created, and
`final_review` was not set. The export lives in `/tmp` only. Execution of any step in §2 requires the
participant's approval in that conversation (`PUBLICATION_AUTHORIZATION.md`).
