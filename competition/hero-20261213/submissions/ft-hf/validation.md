# Validation report — ft-hf fallback package

Prepared 2026-12-13 (last update: after the measured repeat evaluation — one H200 HF Jobs job measured the
base model and the checkpoint three times per side on the full 800-row clean-validation set; see R1). Prior
sections were produced on this host (no GPU, no spend); R1 and the G5/G7/G8 updates record the one measured
GPU run. This report records what was checked, the programmatic result, the number provenance and every gap
that still blocks a judged submission.

## 0. Corrections applied to the first draft (2026-12-13)

| Correction | What changed |
| --- | --- |
| Canonical metric provenance: `evaluation_metrics.json`, not the report's prose | The result block moved to the canonical **combined paired harness** pair (clean validation 0.455 → 0.615), the only protocol where both sides are in the canonical record; it is now the original run in `notes`, superseded by the repeat measurement row below. The checkpoint's native scores (0.620 / 0.59125) are in `notes` as single-model values. The report's prose values (0.465 base, 0.626 / 0.734 / 0.776 base, the 0.630 selection-run value) are not in the manifest. |
| Release gap: updated AGENTS.md requires `run.command` on the 1.3.0 image | The lead verified that `f46dfdbb` is a Halo commit on the official competition branch, is Halo 1.3.1, and is an ancestor of the submission. `base_commit` is now `f46dfdbb0bd1217101ed308fd449485d0602d01e`, so the judge rerun image is 1.3.1 and the diff is exactly what the branch added after that merge. The static compatibility check for the trainer path is in G1. |
| Repeats measured and claimed | `result.repeats` was 1 because only one deterministic greedy pass per side existed. One H200 job now measures both sides **three times each** (seeds 0,1,2) on the full 800-row contract with byte-identical greedy completions, so `result.repeats` is **3** and the template's "at least 3" is met (R1; `diagnosis/eval/REPEAT_EVAL.md`). The reported pair stays the canonical Modal run and the measured in-image pair is labelled beside it (R1, §7.1 of REPEAT_EVAL.md). |
| Result block re-based on the repeated protocol | The lead directed that `result` report the values the repeated protocol actually measured, not the canonical Modal pair from a different generation stack. `result.baseline` / `result.value` are now **0.44875 / 0.59625** (combined evaluator, the metric `finetune.eval_command` produces), the paired delta in `conditions` is **+0.1475 (142 vs 24)**, `run.hardware` is `H200`, `run.command` is the short measured 40-row pipeline check (`run.minutes` 5, job `6b1ea25d83f78225c4a2a5b1`) and `finetune.eval_command` is the full 800-row three-seed measurement (5,231 s / 88 minutes, job `6b1e701c83f78225c4a2675d`). The canonical Modal single run 0.455 → 0.615 (+0.160) is recorded in `notes` as the original run, explicitly a different generation stack and not the repeat measurement; `points` gives the repeated pair first and keeps the sealed-test and legacy points labelled as canonical single passes. `reproduce.sh` now prints native and combined values on separate labelled lines. |

The reproduce path was also replaced after the lead's second correction: no Docker, no vLLM sidecar;
`reproduce.sh` is now a single in-image transformers generation + project-evaluator path that reuses the
repro agent's tooling under `competition/hero-20261213/repro/` (see G5 and G12).

## 1. What was validated, and how

| Check | Command / method | Result |
| --- | --- | --- |
| Manifest parses as YAML | `yaml.safe_load` inside the validator | pass |
| Key set and key order match the official template | `../validate_manifests.py` vs `git show halo/competition:competition/submission.yaml` | pass — 50/50 template keys present |
| Value types match the template | same validator, every key at every depth | pass — 50/50 valid |
| No extra top-level keys; own names only inside `extra` | same validator | pass — `extra` is the only open mapping, its 7 values are strings |
| Required sections filled for `ft-*` | same validator (`required_sections_filled`) | pass — 16/16 |
| Template unchanged since the old setup commit | `git show d1828363:competition/submission.yaml` vs the tip's copy; non-comment lines diffed | identical key set and identical (empty) values |
| Result block equals the measured repeat run | `diagnosis/eval/repeat_eval.json` / `repeat_eval_run_record.json` — the three-pass per-side records in job `6b1e701c83f78225c4a2675d` | pass — `result.baseline` 0.44875, `result.value` 0.59625, `repeats` 3, delta +0.1475 (142/24), combined evaluator (R1) |
| Numbers kept from the canonical record are the ones the canonical records hold | `evaluation_metrics.json`, `manifest.json`, `publication.json`, `run_ledger.json` and git — now `notes`' original-run paragraph, the sealed-test/legacy points and the training/publication facts | pass — canonical Modal pair 0.455 → 0.615 (+0.160; 149/21), clean test 0.4225 → 0.5713, legacy 0.2825 → 0.39, native 0.620/0.59125, training facts |
| Report prose values absent from the manifest | none of `0.465`, `0.626`, `0.734`, `0.776`, `0.630` appears in the manifest | pass |
| Dataset facts cited in the package are the v1.1.0 record | `metadata/manifest.json` downloaded from `SmartWhatt/thai-spatial-unified` at revision `6c696f3c…` and compared with the package text | pass — see §4b |
| Reconstructed training YAML is valid and matches the record | `yaml.safe_load`; key set compared with the basis recipe; values compared with `manifest.json` | pass — 44/44 keys, `max_completion_length` 768, `learning_rate` 1e-6, LoRA r32/alpha 64, one epoch, corrected dataset and output paths |
| `reproduce.sh` shell syntax | `bash -n competition/hero-20261213/submissions/ft-hf/reproduce.sh` | pass |
| `reproduce.sh`'s three steps executed on the 1.3.1 image | one H200 job ran `fetch_inputs.py` → `build_clean_val.py` → `repeat_job.py` at `LIMIT=800`, `REPEATS=3`, `SEEDS=0,1,2` | pass — the measurement in R1; still not run from a clean checkout on `base_commit` (G5) |
| Repeat rule (3 passes per side, same job/data, 3 seeds) | `repeat_job.py --seeds 0,1,2`, both sides in one job, full 800 rows, greedy 1024 | pass — 3/3 passes per side, per-completion SHA-256 identical per side, spread 0.0 (R1) |
| `run.command` / `finetune.eval_command` produce the repeated protocol | both are `LIMIT=800 REPEATS=3 SEEDS=0,1,2 BATCH_SIZE=32 bash …/reproduce.sh`; `reproduce.sh`'s summary prints native and combined per-side values on separately labelled lines and the combined paired block | pass — the job above ran the same three scripts with the same arguments (only uploads/run-id added) |

Exact YAML-check command:

```bash
git show halo/competition:competition/submission.yaml > /tmp/official_template.yaml
python3 competition/hero-20261213/submissions/validate_manifests.py \
    /tmp/official_template.yaml competition/hero-20261213/submissions/ft-hf/submission.yaml --strict
echo "exit=$?"   # -> 0
```

## 2. Template-key check — the table

Template key, template type, present, valid (all 50 rows; `extra` is the one mapping the template opens to
the participant's own names, so its children are not compared to the template's empty `extra`).

| Template key | Type | Present | Valid |
| --- | --- | --- | --- |
| schema | int | yes | yes |
| track | str | yes | yes |
| partner_tracks | list | yes | yes |
| title | str | yes | yes |
| description | str | yes | yes |
| base_commit | str | yes | yes |
| run | dict | yes | yes |
| run.command | str | yes | yes |
| run.config | str | yes | yes |
| run.gpus | int | yes | yes |
| run.hardware | str | yes | yes |
| run.minutes | null | yes | yes |
| result | dict | yes | yes |
| result.metric | str | yes | yes |
| result.unit | str | yes | yes |
| result.baseline | float | yes | yes |
| result.value | float | yes | yes |
| result.repeats | int | yes | yes |
| result.seed | int | yes | yes |
| result.conditions | str | yes | yes |
| result.points | list | yes | yes |
| optimization | dict | yes | yes |
| optimization.category | str | yes | yes |
| optimization.dataset | str | yes | yes |
| optimization.subset | str | yes | yes |
| optimization.dataset_reason | str | yes | yes |
| optimization.post | str | yes | yes |
| finetune | dict | yes | yes |
| finetune.checkpoint | str | yes | yes |
| finetune.recipe | str | yes | yes |
| finetune.command | str | yes | yes |
| finetune.dataset | str | yes | yes |
| finetune.dataset_code | str | yes | yes |
| finetune.generated_with | list | yes | yes |
| finetune.eval_command | str | yes | yes |
| finetune.eval_data | str | yes | yes |
| finetune.post | str | yes | yes |
| partner | dict | yes | yes |
| partner.used | str | yes | yes |
| partner.url | str | yes | yes |
| partner.video | str | yes | yes |
| final_review | bool | yes | yes |
| trajectories | list | yes | yes |
| builds_on | list | yes | yes |
| writeup | str | yes | yes |
| artifacts | list | yes | yes |
| agents | list | yes | yes |
| notes | str | yes | yes |
| limitations | str | yes | yes |
| extra | dict (open mapping) | yes | yes |

## 3. Check output (verbatim, latest run)

```text
template : /tmp/official_template.yaml
candidate: competition/hero-20261213/submissions/ft-hf/submission.yaml
keys     : 50 template key/value pairs checked

key                                type                   present  valid  note
--------------------------------------------------------------------------------------------------------------
schema                             int                    True     True   int
track                              str                    True     True   str
partner_tracks                     list                   True     True   1 item(s)
title                              str                    True     True   str
description                        str                    True     True   str
base_commit                        str                    True     True   str
run                                dict                   True     True   keys match
run.command                        str                    True     True   str
run.config                         str                    True     True   str
run.gpus                           int                    True     True   int
run.hardware                       str                    True     True   str
run.minutes                        null                   True     True   null
result                             dict                   True     True   keys match
result.metric                      str                    True     True   str
result.unit                        str                    True     True   str
result.baseline                    float                  True     True   float
result.value                       float                  True     True   float
result.repeats                     int                    True     True   int
result.seed                        int                    True     True   int
result.conditions                  str                    True     True   str
result.points                      list                   True     True   3 item(s)
optimization                       dict                   True     True   keys match
optimization.category              str                    True     True   str
optimization.dataset               str                    True     True   str
optimization.subset                str                    True     True   str
optimization.dataset_reason        str                    True     True   str
optimization.post                  str                    True     True   str
finetune                           dict                   True     True   keys match
finetune.checkpoint                str                    True     True   str
finetune.recipe                    str                    True     True   str
finetune.command                   str                    True     True   str
finetune.dataset                   str                    True     True   str
finetune.dataset_code              str                    True     True   str
finetune.generated_with            list                   True     True   1 item(s)
finetune.eval_command              str                    True     True   str
finetune.eval_data                 str                    True     True   str
finetune.post                      str                    True     True   str
partner                            dict                   True     True   keys match
partner.used                       str                    True     True   str
partner.url                        str                    True     True   str
partner.video                      str                    True     True   str
final_review                       bool                   True     True   bool
trajectories                       list                   True     True   0 item(s)
builds_on                          list                   True     True   2 item(s)
writeup                            str                    True     True   str
artifacts                          list                   True     True   3 item(s)
agents                             list                   True     True   2 item(s)
notes                              str                    True     True   str
limitations                        str                    True     True   str
extra                              dict                   True     True   open mapping (own names allowed)

extra values: OK (7 string value(s))

required section           filled   rule
------------------------------------------------------------------------------------------
track                      True     non-empty string
title                      True     non-empty string
description                True     non-empty string
base_commit                True     40 lowercase hex characters
run.command                True     non-empty string
run.hardware               True     one of the manifest's GPU names
result.metric              True     non-empty string
result.conditions          True     non-empty string
finetune.checkpoint        True     non-empty string
finetune.recipe            True     non-empty string
finetune.command           True     non-empty string
finetune.dataset           True     non-empty string
finetune.dataset_code      True     non-empty string
finetune.eval_command      True     non-empty string
finetune.eval_data         True     non-empty string
partner.used               True     required when partner_tracks is not empty

SUMMARY: keys OK, extra OK, required sections OK
```

The check above is the original template-shape check from `/tmp/ft_hf_manifest_check.py`. The official
validator was re-run on the updated manifest with the command below; its full output is
`competition/hero-20261213/diagnosis/eval/repeat_eval_manifest_validation.json`.

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run --no-project --with pyyaml python \
  competition/hero-20261213/repro/validate_manifest.py \
  --git-repo . --template-ref halo/competition --ancestor-ref hero/final-20261213 \
  --expected-release 1.3.1 --official-base f46dfdbb0bd1217101ed308fd449485d0602d01e \
  --candidate "ft-hf recovery/eval candidate::file::competition/hero-20261213/submissions/ft-hf/submission.yaml" \
  --output competition/hero-20261213/diagnosis/eval/repeat_eval_manifest_validation.json
```

```text
candidate: ft-hf recovery/eval candidate
template : halo/competition @ b9da225f323f6deb8153d9db6b7fc401abca8b73
errors   : 0
warnings : 0
base_commit: f46dfdbb0bd1217101ed308fd449485d0602d01e (Halo 1.3.1, ancestor of the submitted branch)
```

The previous lone warning ("1 measured pass(es) per side; the template asks for at least 3") is gone: the
manifest now reports `result.repeats: 3` and the repeated protocol's measured pair.

## 4. Number provenance (measured repeat run and canonical record)

The result block is the measured repeat run in `diagnosis/eval/repeat_eval.json` (job
`6b1e701c83f78225c4a2675d`). Every other number kept from the handoff was checked against
`competition/handoff/combined-corrected/` (canonical) and git: the original-run paragraph in `notes`, the
sealed-test and legacy points, the frozen native scores and the training/publication facts.
`competition/COMBINED_UNIFIED_EXPERIMENTS.md` is the narrative record; its prose values are **not** carried
into the manifest.

| Manifest value | Meaning | Canonical source |
| --- | --- | --- |
| 0.44875 → 0.59625 | clean validation, combined paired harness, **3-seed repeated in-image measurement** (the result block, R1) | job `6b1e701c83f78225c4a2675d`, `diagnosis/eval/repeat_eval.json` |
| 0.455 → 0.615 (+0.160; 149/21) | clean validation, combined paired harness, **original canonical Modal single run** (`notes` only; a different generation stack, not the repeat measurement) | `evaluation_metrics.json` `paired_vs_base.clean_val` |
| 0.4225 → 0.5713, 146 / 27 | sealed clean test, combined paired harness, candidate-only / base-only | `evaluation_metrics.json` `paired_vs_base.clean_test` |
| 0.2825 → 0.39 | legacy test, combined paired harness | `evaluation_metrics.json` `paired_vs_base.legacy_test` |
| 0.620 / 0.650 / 0.98875 / 1.000 (496/800) | checkpoint frozen native evaluation, clean validation | `evaluation_metrics.json` `clean_val_control`, `clean_val_metrics.json` |
| 0.59125 / 0.62125 / 0.9875 / 1.000 (473/800) | checkpoint frozen native evaluation, sealed clean test | `evaluation_metrics.json` `clean_test`, `clean_test_metrics.json` |
| 0.000 / 0.319 vs 0.620 / 0.650 | image-free control vs images, clean validation | `evaluation_metrics.json` `image_free_control`; `clean_val_metrics.json` `baselines` |
| CI 0.5575–0.62375 | sealed clean-test strict 95 % bootstrap CI | `clean_test_metrics.json` `overall.accuracy_ci95` |
| 1,166 steps; 4,047 s; 67.5 min; 10,942 MiB; one H100; 1,228 groups | training run facts | `manifest.json` `training`, `dataset.train_groups` |
| 2,000 prompts × 8 completions, seed 42, 768 tokens | rollout facts | `manifest.json` `rollouts` |
| `cd93beb6…`, 20 files, private | checkpoint publication identity | `publication.json` |
| adapter sha256 `a4c2ee94…`, 14 merged files | checkpoint integrity | `verification.json`, `manifest.json` `checkpoints.merged` |
| 58 stages, 24.91 USD | combined-arm Modal use | `run_ledger.json` `combined_arm` |
| `f46dfdbb0bd1217101ed308fd449485d0602d01e`, Halo 1.3.1 | base commit and release | `git rev-parse f46dfdbb`, `git show f46dfdbb:pyproject.toml` |

Deliberately **not** used:

- **Report prose values 0.465 / 0.626 / 0.734 / 0.776** — the base model's native clean-validation line in
  `COMBINED_UNIFIED_EXPERIMENTS.md`. No canonical base native metrics file is shipped; the base's in-image
  native record is the measured repeat run (0.4675), and the canonical base value used in the manifest is the
  paired canonical record (0.455, in `notes`). Treated as prose, not canonical.
- **0.630 — the narrative table's selection-run value.** The frozen evaluation in the canonical files is
  0.620; only that is used, and 0.630 is not a score in any deliverable.
- **set-answer slice 0.628** — the narrative attributes 0.628 to the combined harness for the `set` answer
  type on the clean test, while `clean_test_metrics.json` reports 0.000 for that slice (the native
  evaluator's generic extractor). The slice is excluded from all deliverables.

## 4b. Dataset facts, and the stale `publication.json`

The dataset numbers in this package were verified against `metadata/manifest.json` downloaded from
`SmartWhatt/thai-spatial-unified` at revision `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (tag `v1.1.0`):

| Fact | Value |
| --- | --- |
| Images / QA / scenes | 65,843 / 130,338 / 50,000 |
| QA splits | train 114,927 · val 7,772 · test 7,639 |
| Quarantined | 36 (34 source-audit + 2 question-semantics) |
| Files / size | 47 Parquet files / 16,300,047,206 bytes (16.30 GB) |
| Corrections | 17,239 real rows repaired (16,737 direction, 481 label, 21 ordered), 0 rendered; 113,099 untouched; rows 130,340 → 130,338 |
| Source revisions | real `SmartWhatt/thai-spatial-real-frozen` @ `0262f5c14eed9ffda4d4656513187aa7a73d41f9`; rendered `Gal1leo2425/Thai-Spatial-3D` @ `c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4` |
| Created for | "White Circle Halo Competition — post-training track (Thai spatial reasoning)" |
| Licence mix (all images) | CC0 50,403 · public domain 100 · CC BY 10,705 · CC BY-SA 4,635 (`metadata/licenses.json`, totals reconcile to 65,843) |
| Licence math by partition | rendered 50,000 (CC0-derived) ; real 15,843 = CC0 403 + public domain 100 + CC BY 10,705 + CC BY-SA 4,635 |
| Publishable options (participant decision) | (a) full 65,843-image licensed release, share-alike because of the 4,635 CC BY-SA rows; (b) non-SA public core of 61,208 images = rendered 50,000 + real 11,208 (403 CC0 + 100 PD + 10,705 CC BY), with the 4,635 SA rows kept private and offered by access arrangement |

**Defect in the dataset release:** the pinned v1.1.0 package's `metadata/publication.json` is **stale** — it
still describes `unified-v1.0.0` (130,340 QA, 34 quarantined, revision `0631ad72f7faa5b5d18379f665cd6a9a0985afb8`).
It must not be cited. The authority for this package is `metadata/manifest.json` at the same revision plus the
tag `v1.1.0`; the staleness should be corrected (or noted) in the dataset card when the dataset is published.
The same applies to `metadata/publication.json`'s manifest/revision fields, which name v1.0.0 values.


## 4c. R1 — repeat evaluation (measured, one H200 HF Jobs job)

The repeat rule, its exact citation and why `competition/relaxed_repeats.py` does not apply are in
`competition/hero-20261213/diagnosis/eval/REPEAT_EVAL.md` §1; this section records the run and its numbers.

- **Rule:** an `ft-*` track measures the base model and the checkpoint **in the same job, on the same data, at
  least three times each** (template section 3, "every track"; `AGENTS.md` "The manifest"), and the eval
  command is run on the base model and on the trained one with **3 seeds** (template section 5). The
  2-repeat exception is the reference kit's, not a post-training track's: `competition/relaxed_repeats.py`
  patches the kit's floor for `run`/`rl` on four listed `muse` optimization rows and refuses every other
  command or row.
- **Run:** job `6b1e701c83f78225c4a2675d`, image `public.ecr.aws/whitecircle/halo:hopper`, flavor `h200`,
  {{RUNNING_SECS}} s running = {{GPU_HOURS}} GPU-hours, **${{COST}}** at $5.00/h, code commit `fd503802`.
  `fetch_inputs.py` (both models and the clean-selection dataset shards) → `build_clean_val.py`
  (`selection_sha256 06037eab…`, identical to the frozen record) → `repeat_job.py --limit 800 --repeats 3
  --seeds 0,1,2 --batch-size 32 --deadline-minutes 200`.
- **Protocol:** `Qwen/Qwen3.5-4B` @ `851bf6e8…` vs `SmartWhatt/thai-spatial-4b-rl-combined` @ `cd93beb6…`;
  800 questions (400 real + 400 rendered); prompt `combined_system_th/2`; greedy (`do_sample=False`,
  temperature 0.0), max 1024 new tokens; both sides loaded in the one job; one full generation-and-scoring
  pass per side per seed.
- **Result** (each of seeds 0,1,2 identical; every per-metric spread 0.0):

| side | native strict | native lenient | native compliance | native Thai | combined strict | combined lenient | combined compliance | combined Thai |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 0.4675 | 0.63375 | 0.725 | 0.775 | 0.44875 | 0.5775 | 0.725 | 0.775 |
| checkpoint | 0.615 | 0.64375 | 0.99 | 1.000 | 0.59625 | 0.6175 | 0.99 | 1.000 |

- **Paired** (same for all three seeds; each side's completion SHA-256 is identical across seeds): combined
  0.44875 → 0.59625, delta **+0.1475**, **142** checkpoint-only vs **24** base-only (both 335, neither 299),
  McNemar **chi2 82.4639**, p = 1.08e-19; native 0.4675 → 0.615, delta +0.1475, same 142/24 discordance (both
  350, neither 284), same chi2. Lenient delta +0.0400.
- **Completeness:** `completed_repeats` 3/3, both sides three passes, no deadline abort, six passes in
  {{GPU_SECONDS}} GPU-seconds (generation plus both evaluators). The sealed `clean_combined_test` was not
  generated or scored.
- **In-image vs canonical:** the same checkpoint scores 0.615 combined in the canonical Modal record, 0.6025
  in the Qwen hero in-image run, and 0.59625 here; the base scores 0.455 canonical vs 0.44875 here. The
  checkpoint's native 0.615 reproduces the canonical 0.620 within 4 items. Greedy decoding is deterministic
  within a stack (the three identical passes prove it) but not across generation stacks, so the in-image
  declared path lands 1.9 points below the canonical combined pair on the checkpoint (0.6 on the base). The lead directed the result block to report the repeated in-image values, which
  are the ones the declared `run.command`/`eval_command` produce; the canonical pair is kept in `notes` as
  the original run (REPEAT_EVAL.md §7.1).
- **Artifacts:** `hf://datasets/SmartWhatt/thai-spatial-hfjobs/repro/repeat-eval-20261213T1014Z/`
  (`repeat_result.json`, six passes of predictions and metrics); `diagnosis/eval/{REPEAT_EVAL.md,
  repeat_eval.json, analyze_repeats.py}`; log via `hf jobs logs 6b1e701c83f78225c4a2675d`.

## 5. Gaps

### G1 — release compatibility (resolved by moving `base_commit`)

The first draft used `d1828363…` (Halo 1.3.0, written by the setup script), but the branch merged the
competition branch's 1.3.1 tip at commit `2b73092a` (`f46dfdbb0bd1217101ed308fd449485d0602d01e`); every run
used Halo 1.3.1. Under the updated `AGENTS.md`, `run.command` must run on the public image of the release
`base_commit` is on, so the old value would have pointed the judge rerun at 1.3.0 and counted the
organizers' 1.3.1 work as ours. `base_commit` is now `f46dfdbb…` — a Halo commit on the official
competition branch, Halo 1.3.1 (`git show f46dfdbb:pyproject.toml` says 1.3.1), and an ancestor of this
submission. The judge rerun image is `hopper-1.3.1` / `blackwell-1.3.1`, and the diff is everything the
branch added after that merge.

Static compatibility of the trainer path at that commit (checked here, not executed):

- `scripts/training/grpo/offline.py` and `scripts/after_training/merge_peft_adapters.py` exist at
  `d1828363` (and so at `f46dfdbb`);
- 44/44 recipe keys are accepted: 20 are fields declared in `halo/configs/` at that commit, the other 24
  appear in base-release example configs under `examples/` (Halo's parser accepts every key those use);
- the evaluation/scoring code the reproduce command drives imports no `halo` module, so it is
  release-agnostic; it needs `pyarrow` and `PyYAML`, both present in the 1.3.1 image (`pyarrow` is a declared
  dependency; `PyYAML` arrives through `datasets`, per `uv.lock`).

Remaining: the command has not been executed on the 1.3.1 image (G5). The two competition-tip commits after
`f46dfdbb` (`05c5f8b2`, `b9da225f`, whitehalo fixes) are not merged; that is allowed — a branch made from an
earlier competition commit still counts.

### G2 — repeat count (`result.repeats` is 3) — resolved by measurement

The template asks for at least 3 measurements per side, and the eval command is run "on the base model and on
yours, 3 seeds". One H200 HF Jobs job (`6b1e701c83f78225c4a2675d`) measured both sides three times each on the
full 800-row clean-validation set, one full generation-and-scoring pass per eval seed (0,1,2), in the same
job. `reproduce.sh` takes `REPEATS` and now also `SEEDS`; `repeat_job.py` records the per-pass completion hash,
both evaluators' per-pass metrics and the per-repeat paired discordant counts/McNemar. The three passes per
side are byte-identical, so the spread is 0.0 on every metric and `result.repeats` is 3 (R1). The measured
pair is 0.44875 -> 0.59625 on the combined protocol (delta +0.1475, 142 vs 24 discordant, McNemar chi2 82.46)
and 0.4675 -> 0.615 native (R1). The reported pair is the measured in-image one (0.44875 -> 0.59625); the
original canonical Modal pair (0.455 -> 0.615, +0.160) is a different generation stack recorded in `notes`,
not the repeat measurement (R1, §7.1 of `diagnosis/eval/REPEAT_EVAL.md`).

### G3 — private artifacts (the package is not submittable as judged yet)

- `SmartWhatt/thai-spatial-4b-rl-combined` is **private** (`publication.json` `private: true`).
- `SmartWhatt/thai-spatial-unified` is **private**; its image licence mix (all 65,843 images) is CC0
  50,403 + public domain 100 (77 %), CC BY 10,705 (16 %) and CC BY-SA 4,635 (7 %), and the CC BY-SA rows
  make redistribution of the real-image partition share-alike (`metadata/licenses.json`).
- Halo's rules say nothing of ours can read a private Hub repository, so a private model or dataset is
  judged as missing, and `reproduce.sh` / `eval_command` cannot run for the judges until publication.

Organizer access therefore requires the participant to publish the model and a licence-compatible copy of
the eval data; it cannot be worked around from inside the submission. The plan is in `open_questions.md` #2.

### G4 — the training recipe is reconstructed, not the original runtime file

The corrected RL run's runtime YAML was written and consumed on the Modal volume and was never committed.
`competition/hero-20261213/submissions/ft-hf/training-runtime.yaml` now reconstructs it (clearly labelled
"reconstructed from the run manifest, not the original runtime file"): it starts from the committed basis
recipe `projects/thai_spatial/configs/rl/offline_grpo-qwen3.5-4b-combined.yaml` (44 keys, unchanged key set)
and applies the values recorded in `manifest.json` — corrected dataset
`rl/offline_grpo/train_base_gated.jsonl`, `output_dir` `gated-75-25-grpo`, `max_completion_length` 768,
`learning_rate` 1.0e-06, LoRA r32/alpha 64, one epoch. `finetune.recipe` and `finetune.command` point at it:

```bash
python scripts/training/grpo/offline.py competition/hero-20261213/submissions/ft-hf/training-runtime.yaml
```

Remaining gaps: (i) the file is a reconstruction — the original was not committed, so an exact re-run is
not byte-guaranteed; (ii) its `dataset` and `output_dir` are the run's private Modal-volume paths and must
be repointed at a local download (Halo overrides scalars on the CLI, but container fields such as `dataset`
stay in the file); (iii) it has not been executed after reconstruction (no GPU here); (iv) the training
seed was not recorded, so `result.seed` carries the measured evaluation seed (0) only. The reward config
(`configs/rl/rewards_gated_auxiliary.yaml`) was applied when the GRPO rows were scored, not read by the
trainer: Halo's `OfflineGRPOConfig` has no reward key and would refuse one, so the reconstructed file
correctly omits it.

### G5 — the reproduce chain ran on the declared image, but not from a clean checkout

`reproduce.sh` has valid shell syntax (`bash -n`), and its three inner steps (`fetch_inputs.py`,
`build_clean_val.py`, `repeat_job.py`) were executed end to end on the Halo 1.3.1 H200 image in job
`6b1e701c83f78225c4a2675d` at `LIMIT=800`, `REPEATS=3`, `SEEDS=0,1,2` — the measurement in R1. The job paid
the model (~8 GB checkpoint + ~8 GB base) and dataset (4.18 GB, the 13 image shards the clean selection
needs) downloads, rebuilt the frozen clean selection byte-identically (`selection_sha256 06037eab…`),
resolved and SHA-256-verified all 800 images, and generated and scored six passes. That job measured the full
`finetune.eval_command` (5,231 s running, 88 minutes); the short `run.command` pipeline check now declared for
the organizers' rerun budget was measured separately at 261 s (job `6b1ea25d83f78225c4a2a5b1`,
`run.minutes` 5), and it caught the relative-config defect in `reproduce.sh` that the full job's absolute
`--config` path had masked (fixed in commit `02b3f977`). Halo's own rule still wants the command run from a
clean checkout on `base_commit` and on the submission; only the prepared branch has been run.
`finetune.eval_command` pins `LIMIT=800`, so it always measures the full contract (the two rendered image
shards are part of `fetch_inputs.py`'s downloads); `run.command` pins `LIMIT=40` for the budget check.

### G6 — `run.hardware` names the measurement platform (resolved)

`run.hardware` was `H100` because the checkpoint's frozen canonical evaluation and the training ran on H100s.
The result block is now the repeated in-image measurement, which ran on one **H200** (HF Jobs); `run.hardware`
is `H200` to name the GPU the reported numbers were measured on. The training facts in `notes` still say H100
(training is not part of the judged measurement row).

### G7 — no canonical base-model native record; the in-image one is now measured

No canonical base-model native metrics file ships. The result block is the repeated in-image measurement,
and the R1 run measured both sides three times on the 800 rows — base native 0.4675 strict / 0.63375 lenient /
0.725 compliance / 0.775 Thai (combined 0.44875 / 0.5775 / 0.725 / 0.775) against the checkpoint's 0.615 /
0.64375 / 0.99 / 1.000 native and 0.59625 / 0.6175 / 0.99 / 1.000 combined. Those are in-image stack values
(R1, G8); the canonical Modal pair (0.455 → 0.615) and the canonical checkpoint native scores stay in `notes`
as the original run, not the repeat measurement.

### G8 — two protocols, never mixed

The combined paired harness and the native evaluator disagree by up to 20 questions on 800 (clean test:
0.5713 paired vs 0.59125 native). Every deliverable labels its protocol; no delta mixes them. A reviewer
should read `result.baseline` / `result.value` as the paired pair and the `notes` scores as native
single-model values. R1 measured both protocols on the same predictions of the same run: combined
0.44875 → 0.59625 and native 0.4675 → 0.615, both +0.1475 paired with the same discordant counts (142 vs 24)
and McNemar chi2 82.46. The protocols differ in absolute rate (15 questions pass on the native contract for
both models and not on the combined one) but agree on the paired change.

### G9 — verification is not human review

The references are automated verifier accepts (real images) and exact generated-scene geometry (rendered
images). No number in this package is a human-verified accuracy, and no claim of human verification is made.

### G10 — participant-only items still open

`final_review`, `writeup`, `finetune.post`, `trajectories`, `builds_on`, the `agents` list, publishing the
model/dataset/eval data, and the X post. See `open_questions.md`; none of them is set in this package.

### G11 — the skeleton packages are placeholders, not manifests

`submissions/ft-mistral/submission.yaml` and `submissions/ft-meta/submission.yaml` carry the template key
set with the literal placeholder `pending` in every result and identification field. They must not be
copied into `competition/submission.yaml` while they hold placeholders. Both parse and match the template
key set; their skeleton check output (26 placeholder fields each) is:

```text
SUMMARY: keys OK, 26 placeholder(s) pending, extra OK, required sections MISSING ['base_commit', 'run.hardware']
```

### G12 — dependency on the repro agent's tooling (coordination, not participant authorization)

`reproduce.sh` drives `competition/hero-20261213/repro/{fetch_inputs,build_clean_val,repeat_job,smoke_job}.py`
and `repro_common.py`, which the repro agent is building on branch `hero/repro` and which are not yet
merged into this branch. The command refuses to run without them and says so. Before hand-in, that directory
must be in the handed-in commit; the lead has confirmed they will merge it (it is developed on `hero/repro`).
This package's `run.command` path assumes it.

## 6. What is complete

- `submission.yaml` — official key set and types, all required post-training sections filled, the result
  block from the repeated protocol it declares, the original canonical run labelled in `notes`,
  unmeasured fields marked, `base_commit` at the 1.3.1 competition commit.
- `SUBMISSION.md` — one-page description with track, model, change, headline result and conditions,
  reproduce command, reuse, limits and the recorded acknowledgment; every number in it is in the manifest.
- `model-card.md`, `dataset-card.md` — public model-card and dataset-card drafts with the competition
  statement, canonical native metrics, the paired comparison, and the exact licence math, attribution and
  share-alike obligations with the two publishable options.
- `training-runtime.yaml` — the reconstructed training config `finetune.command` runs (labelled as a
  reconstruction; see G4).
- `reproduce.md` — exact in-image commands, artifact revisions and number provenance.
- `reproduce.sh` — one-command in-image reproduction reusing the repro agent's tooling; its three steps were
  executed on the 1.3.1 H200 image in the R1 job (the wrapped command is not run from a clean checkout yet).
- `open_questions.md` — the authorization and publication decisions only the participant can take,
  including the two licence-compatible publication options.
- `../ft-mistral/`, `../ft-meta/` — skeletons with every result field explicitly `pending`.
- `../validate_manifests.py` — the committed key/type checker used in sections 1–3.
