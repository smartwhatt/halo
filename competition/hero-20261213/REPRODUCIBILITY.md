# Reproducibility report — 2026-12-13 hero runs

Scope: the ft-hf combined arm (Qwen3.5-4B offline image GRPO) and the submission machinery around it.
Everything below was run on 2026-12-13 from this host and from `public.ecr.aws/whitecircle/halo:hopper`
on Hugging Face Jobs. Nothing here is copied from the brief: each claim names the command, file or job id
that produced it.

Machine-readable evidence lives beside this report under `competition/hero-20261213/repro/`:
`validation.json`, `secret_scan.json`, `secret_scan_submission.json`, `model_repo_verification.json`,
`clean_selection.json`, `smoke_40rows_result.json`, `eval_100_trained.json`, `eval_100_base.json`,
`paired_100.json`, `paired_100_project_harness.json`, `repeats_100.json`,
`eval_100_trained_passes23.json`, `eval_100_base_passes23.json`, and the scripts that produce them
(`validate_manifest.py`, `secret_scan.py`, `verify_publication.py`, `fetch_inputs.py`,
`build_clean_val.py`, `repro_common.py`, `evaluate_clean.py`, `repeat_job.py`, `run_smoke.sh`,
`run_full.sh`, `run_rerun.sh`, `run_repeats.sh`).

## 0. Verdict

| Check | Result | Evidence |
| --- | --- | --- |
| Submission manifest structure (keys, nesting, types, track IDs) | **PASS** for the ft-hf candidate; the template itself and the old manifests fail only on fields the template leaves empty by design | `validation.json` |
| `base_commit` correctness | **FAIL in the old manifests, FIXED in the ft-hf candidate** | §2 |
| Secret scan of the handed-in trees | **PASS** — no live credential; 1 fake PEM test fixture; 0 tracked files over 10 MB; `.secrets/` untracked and excluded | §3 |
| Published model repository | **PASS** — 20/20 files and bytes, 15/15 checkable hashes, private, anonymous access 401 | §5 |
| Independent 40-row clean-validation evaluation from a clean export | **PASS** — strict 0.70 (28/40) against a published real-domain slice of 0.7195/0.4667 | §4 |
| Paired clean pass on the 100-row real-photo prefix (native evaluator), trained vs base | **trained 0.680 vs base 0.510, delta +0.170** | §4.3 |
| Repeat stability on the same 100-row paired set (3 passes per side) | see §4.4 | jobs `6b1e3c6d`, `6b1e3c6e` |
| Organizer rerun **without private-artifact access** | **BLOCKED** — both the model repository and the eval data are private | §6 |

**The `base_commit` blocker is resolved.** The handed-in ft-hf candidate names
`f46dfdbb0bd1217101ed308fd449485d0602d01e` — Halo 1.3.1, on `halo/competition`, an ancestor of the handed-in
branch — and the validator passes it. The remaining blocker is **artifact access: the model and the
evaluation data are private, so a token-free organizer rerun cannot read them** (§6). A cosmetic
inconsistency remains in the older branch-level manifest copies, which still name Halo 1.3.0 (§2).

## 1. Compute actually used

Provider: Hugging Face Jobs only, one H200 per job, image `public.ecr.aws/whitecircle/halo:hopper`.
The image identifies itself inside the job as **`halo=1.3.1`, `torch=2.11.0+cu130`,
`transformers=5.26.0`** (printed by `run_rerun.sh` from job `6b1e3bf9`), which is the 1.3.1 release the
ft-hf candidate's `base_commit` names. Cost is `duration_secs / 3600 * 5.00`, per the hero ledger
contract. Track cap is $8.

| Job id | Purpose | Status | Seconds | Cost |
| --- | --- | --- | ---: | ---: |
| `6b1e366b83f78225c4a22e55` | first 40-row smoke: generation and `scripts/evaluate.py` scoring ran, then the optional combined cross-check raised on a wrong metrics key | error | 136.4 | $0.189 |
| `6b1e375acc12545d65664bcc` | 40-row smoke **succeeded** (strict 0.70 uploaded); the next stage failed rebuilding native records for a rendered row | error | 151.6 | $0.211 |
| `6b1e3864cc12545d65664c56` | full 800-row pass attempt: first 3 batches showed a per-batch cost that implies 5–6 min/100 rows, so 800 rows could not fit the 20-minute job; cancelled before it timed out | cancelled | 220 | $0.306 |
| `6b1e3954cc12545d65664c9d` | **paired clean pass, 100-row real-photo prefix**: trained checkpoint then base policy, same rows/prompt/seed | completed | 666.7 | $0.926 |
| `6b1e3bf983f78225c4a230fd` | mixed 40-row rerun (`--stride 20`); recorded `halo=1.3.1 torch=2.11.0+cu130 transformers=5.26.0` inside the image, then cancelled to spend the time on the repeats the lead asked for | cancelled | ~100 (cancel time not exposed; bounded by the next job's start) | $0.14 |
| `6b1e3c6d83f78225c4a23143` | trained checkpoint: two further 100-row passes; strict 0.680 in both, completions byte-identical (§4.4) | completed | 397.5 | $0.552 |
| `6b1e3c6e83f78225c4a23147` | base policy: two further 100-row passes; strict 0.510 in both, completions byte-identical (§4.4) | completed | 706.6 | $0.981 |

Total spent: **$3.31** of the $8 cap (sum of the cost column above, at $5.00/H200-hour). Every failure is recorded rather than hidden: the first job lost
its metrics to a schema-key bug in the cross-check, the second to the rendered-row native-record bug
described in §4.2, and the 800-row attempt was cancelled because the measured per-row cost put it past the
job cap.

## 2. Manifest validation

Template: `git show halo/competition:competition/submission.yaml` — branch `halo/competition` at
`b9da225f323f6deb8153d9db6b7fc401abca8b73`, file SHA-256 `97b0fac80410dac4...`. The template is the
schema reference and is never read from the candidate tree.

Tool: `competition/hero-20261213/repro/validate_manifest.py` (Python stdlib + PyYAML when importable; a
strict parser for the template's YAML subset when not, and both paths were run and compared equal on the
template). It checks:

- exact key sets at every mapping level (only `extra` may add names), duplicate YAML keys refused;
- value types against the template: strings stay strings, `schema` is the integer 1, `final_review` is a
  boolean, `run.gpus` is an integer, and the null-default fields (`run.minutes`, `result.baseline`,
  `result.value`, `result.repeats`, `result.seed`) are numbers or null — a quoted number fails;
- list element shapes from the template's comments: `partner_tracks` from the partner roster,
  `result.points` as `{label, baseline, value}`, `agents` as `{name, model}`, `trajectories`/`builds_on`/
  `artifacts`/`finetune.generated_with` as strings, every `extra` value as a quoted string;
- track IDs from the template's roster (`opt-<model>` / `ft-<model>` over
  gpt-oss, gemma, mistral, inkling, nemotron, hf, meta), `run.hardware` from the five GPU names, and
  `optimization.category` from the six categories;
- `base_commit` is 40 lowercase hex, a commit on `halo/competition`, an ancestor of the handed-in branch,
  and its Halo release (read from that commit's `pyproject.toml`) matches `--expected-release`;
- the repeat rule: a non-empty `result` with `repeats < 3` raises a warning, because the template says
  "At least 3" and only a `relaxed_repeats.py` row allows two.

Results (`validation.json`):

| Candidate | Structural errors | Semantic errors | Warnings | Verdict |
| --- | ---: | ---: | ---: | --- |
| template itself (`halo/competition`) | 0 | 2 (`track`, `base_commit` empty by design) | 4 | fails as a *submission*, which is correct |
| `origin/feat/thai-spatial-unified-rl-v2` | 0 | 1 (`base_commit` release) | 9 | schema-conformant, wrong release |
| `hero/final-20261213` (`competition/submission.yaml`) | 0 | 1 (`base_commit` release) | 9 | schema-conformant, wrong release |
| `hero/submission` (`competition/submission.yaml`) | 0 | 1 (`base_commit` release) | 9 | schema-conformant, wrong release |
| **`hero/submission` `submissions/ft-hf/submission.yaml`** | **0** | **0** | 1 (repeats = 1) | **conformant; only open item is the repeat rule** |
| **`submissions/ft-hf/submission.yaml` read from the actual `.worktrees/submission` working tree** (`hero/submission` @ `a67c54d1`) | **0** | **0** | 1 (repeats = 1) | **the candidate that will be handed in: PASSES** |
| `hero/submission` `submissions/ft-meta/submission.yaml` | 6 | 6 | 1 | draft: `"pending"` strings in numeric fields, `base_commit: "pending"` |
| `hero/submission` `submissions/ft-mistral/submission.yaml` | 6 | 6 | 1 | draft, same as ft-meta |

`competition/hero-20261213/submissions/` did not exist in this worktree when the check began; the three
candidate files appeared on `hero/submission` (tip `a67c54d1`) and were validated from that ref, and the
ft-hf file was validated a second time from its real path in `.worktrees/submission` so the handed-in bytes
are the ones checked. Re-run the same command with `--candidate-dir competition/hero-20261213/submissions`
once they are committed where the handed-in branch sees them.

### The `base_commit` gap (top manifest finding)

The v2, final and submission manifests name `d18283633f241412d888c2d9a3c3858698be38bd`, which
`git show d1828363:pyproject.toml` shows is **Halo 1.3.0**. Every training and evaluation stage of this arm
ran on **Halo 1.3.1** (the model card's method line, the `1.3.1` image tags, and the release the submission
package names). The organizer rerun happens "on the public Halo image of the release `base_commit` is on",
so the 1.3.0 base would send the judge rerun to the wrong image and would count the branch's own 1.3.1
commits as the participant's change.

The correct official base is
**`f46dfdbb0bd1217101ed308fd449485d0602d01e`** (`README: note the move to Halo 1.3.1 on the competition
branch`). Verified from this checkout: it is on `halo/competition`, its `pyproject.toml` says
`version = "1.3.1"`, and it is an ancestor of `hero/final-20261213` and of `hero/repro`. The ft-hf
candidate already uses it and passes; the three old manifests need the same one-line change (or a fresh
`setup.sh` run). This is the one fact in this report that directly contradicts the older handoff prose.

## 3. Secret scan

Tool: `competition/hero-20261213/repro/secret_scan.py`. It reports `path:line` plus a rule name and never
writes the matched value. Scanned refs: `hero/final-20261213` at `e0e6e83c` (the branch the first report
covered) and `hero/submission` at `a67c54d1` (the branch holding the current submission drafts).

| Rule | `hero/final-20261213` | `hero/submission` | Reading |
| --- | ---: | ---: | --- |
| `halo-mount-path` (`${HALO_DATA_ROOT}`) | 565 in 40 files | 569 in 42 files | private Modal-volume paths baked into `competition/handoff/*.json`, `competition/posttrain_results/stage_results.json` and experiment notes; not secrets, but unreproducible paths that should not be in the public fork |
| `macos-user-home` (`/Users/<name>`) | 2 | 2 | home paths in two test docstrings (`projects/thai_spatial/tests/test_vlm_*_policy.py` header comments) — review |
| `linux-user-home` (`/home/<name>`) | 12 | 12 | generic `/home/user` examples in tool tests and docs — review, not a real path |
| `container-home` (`/root/`) | 41 | 41 | generic container paths in Docker examples — informational |
| `secret-assignment` | 32 | 32 | token-name YAML/`pad_token`/`rollout_reasoning_end_token` values, verified by masked inspection to be token names, not credentials |
| `private-key-pem` | 1 | 1 | `packages/whitehalo/tests/test_tcp_transport.py:260` writes a fake TLS key whose body contains the marker `NOTAKEY0123` — a test fixture, not a credential |
| `huggingface-token` / `openai-style-key` / `github-token` / `aws-access-key` / `google-api-key` / `slack-token` | 0 | 0 | none |
| env files | `.env.example` | `.env.example` | the tracked env template; no value matched a credential rule |
| files over 10 MB | 0 | 0 | no tracked file is over the 10 MB App limit; the 9.4 GB of weights live on the Hub, not in git |

`.secrets/` note: the working checkout holds an untracked `.secrets/` directory. It is **not tracked in
either tree, has no commit on any local branch, and `projects/thai_spatial/hfjobs/pack_code.sh` strips it
from the code bundle** (`git ls-files -o` filter). This scan covers tracked files only, so an untracked
local file still must not be committed; `git status` before the final push is the check.

No secret value appears in this report or in the JSON scans. Finding for the submission: the 565/569
`${HALO_DATA_ROOT}` references are the one cleanup worth doing before the public fork — they are harmless
security-wise but they document a private layout an organizer cannot inspect, and the public fork is read
as the reproduction record.

## 4. Independent reproduction

### 4.1 Method (all from a clean export, not the checkout)

- Code: `git archive` of the `hero/repro` commit that packed the bundle, unpacked at `/workspace` inside
  the public Halo image. No `.git`, no untracked files, no `.secrets/`, no edits from the host.
- Inputs: `SmartWhatt/thai-spatial-4b-rl-combined` @ `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511`
  and dataset `SmartWhatt/thai-spatial-unified` @ `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (tag v1.1.0);
  base policy `Qwen/Qwen3.5-4B` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` for the paired side.
- Selection: rebuilt from the pinned QA tables with the project's own
  `thai_spatial.data.unified.clean_eval.build_clean_eval_manifests(per_source=400, seed=42)`. The job
  reproduced the frozen document exactly: 800 rows, realized `{real: 400, rendered: 400}`,
  `selection_sha256 = 06037eabe5382c4062f20d9a99a540067a487ae7bdfa76689ff2f241834664aa`, question-id
  SHA-256 `010fc2b7...` and native-id SHA-256 `9f207616...` — identical to a separate rebuild made on this
  host before the job (`clean_selection.json`).
- Prompt: `projects/thai_spatial/configs/eval/combined.yaml`, `prompt_version = combined_system_th/2`,
  system prompt SHA-256 `1fb4b67c8222148c2cde1bce5e8b270aa1bb9d9775cdebb5d98f48876d561e2e`.
- Generation: the model's own `AutoProcessor` (`Qwen3VLProcessor`) and chat template, greedy
  (`do_sample=False`, temperature 0.0), `max_new_tokens=1024`, bf16, one H200,
  class `Qwen3_5ForConditionalGeneration`. No vLLM, no Docker, no server.
- Scoring: the project's offline `scripts/evaluate.py` path (the same code that produced the published
  clean-validation numbers) with `scripts/evaluate_combined.py` as a cross-check. Images' recorded SHA-256
  is verified against the downloaded bytes before use.

### 4.2 The 40-row smoke (task requirement)

Exact command: the job was submitted with
`bash competition/hero-20261213/repro/run_full.sh 60b2af6e374be59e4e783e7178732d961654589b 800`
(from code bundle commit `60b2af6e`, unpacked at `/workspace` by the submit wrapper), and its first stage is
exactly

```bash
python competition/hero-20261213/repro/evaluate_clean.py \
  --clean-doc  <work>/clean/clean_combined_val.json \
  --image-dir  <work>/dataset/images \
  --model      <work>/model \
  --model-revision cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511 \
  --config projects/thai_spatial/configs/eval/combined.yaml \
  --out-dir    <work>/out/trained-smoke \
  --label trained-smoke --limit 40 --batch-size 8
```

Rows: the first 40 rows of the frozen clean-validation document, in document order. All 40 are real-photo
rows — 37 `thai_real`, 3 `general_real`, 0 rendered — because the document orders its 400 real-photo rows
first. The exact ids are in `smoke_40rows_result.json` (`sample.question_ids`) and reproduced here:

`real:qa_0051f32894ea98f1`, `real:qa_00c31e76794f3d6f`, `real:qa_00ee85e5b72083f1`,
`real:qa_01fe7960fc027f71`, `real:qa_023493e9255d6335`, `real:qa_031c825ca0a9a14c`,
`real:qa_037d4e0aa9aef9e8`, `real:qa_043c7c6bf1dea8d4`, `real:qa_04b825a7a97d95ce`,
`real:qa_087d480160a80368`, `real:qa_08851b10f9366925`, `real:qa_08e62f97bef3bd4a`,
`real:qa_09b8023c88fbf77c`, `real:qa_0a8eecbfa611fc07`, `real:qa_0c9f8d9873eb259a`,
`real:qa_0d174abfdd5d15bc`, `real:qa_0d440bc164c11c2f`, `real:qa_0d8c6650685938e2`,
`real:qa_0da84c28a076431b`, `real:qa_0e5e6fbc0313e137`, `real:qa_0e767ec036049b74`,
`real:qa_10277946025f87fb`, `real:qa_112b41d8525d74f5`, `real:qa_119fe7947c435e80`,
`real:qa_1349b3c524c45982`, `real:qa_14c0ef99d8ceefe8`, `real:qa_15dc49858dcaf3bc`,
`real:qa_1608a9310a8264d4`, `real:qa_16b1ccab4bcc7d4c`, `real:qa_186217c6aaaeb232`,
`real:qa_18e0bef5390f0408`, `real:qa_1a2331824e8ec1e0`, `real:qa_1a3a50c2335b77c7`,
`real:qa_1a68f7e9eb5b89d0`, `real:qa_1b129ee3cf538c28`, `real:qa_1c769682dd33fb0f`,
`real:qa_1d04becb08ee250c`, `real:qa_1e45b5cd0cabc46b`, `real:qa_1fc5605d36ac3b70`,
`real:qa_2099bd0d51e4dff4`.

Result, measured: **strict accuracy 0.700 (28/40)**, lenient 0.725 (29/40), format compliance 1.000,
Thai reasoning consistency 1.000, unparseable 4. The combined-manifest evaluator independently scored the
same predictions at symbolic accuracy 0.700. Per-row gold, prediction and flags are in
`smoke_40rows_result.json`; the uploaded bundle is
`hf://datasets/SmartWhatt/thai-spatial-hfjobs/repro/full-60b2af6e374b-trained-smoke/`.

Sanity comparison (not a reproduction of the same subset): the published 800-row clean-validation run
scores `thai_real` 0.7195 (277/385) and `general_real` 0.4667 (7/15); the 40-row sample's domains score
27/37 = 0.7297 and 1/3 = 0.333. With 40 rows the 95% binomial interval is roughly ±0.14, so the smoke is
consistent with the published real-domain numbers and cannot distinguish protocols by itself.

Two failures worth recording, because they are what the clean-export test is for:
1. The first job generated and scored the 40 rows correctly, then crashed in the optional
   `evaluate_combined` cross-check because the code read `metrics["overall"]` where that evaluator writes
   `metrics["models"][0]["metrics"]["overall"]`. Fixed; the smoke then completed and uploaded.
2. The first attempt at the full 800-row pass crashed rebuilding native QA records for a rendered row:
   the native contract names an image `img_` + the first 16 hex of its SHA-256, and the recovery layer
   replaces a rendered row's `sp3d_*` source id with that hash-derived id. Reusing the unified id suffix
   was wrong. Fixed by deriving the id from the recorded image SHA-256 — the same rule
   `unified_recovery._image_record` applies — not by relaxing the real-image schema. Verified against two
   rendered rows before the rerun: rebuilt `qa_id` equals the frozen document's `native_qa_id` exactly.

### 4.3 Paired clean pass on the 100-row real-photo prefix

Job `6b1e3954cc12545d65664c9d`, one pass per side (trained checkpoint, then the base policy), same rows, same
prompt, same greedy decoding, same evaluator, joined by `question_id`.

| Side | Rows | Strict | Lenient | Compliance | Thai consistency | Unparseable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| trained (`SmartWhatt/thai-spatial-4b-rl-combined` @ `cd93beb6`) | 100 | **0.680** | 0.720 | 0.980 | 1.000 | 12 |
| base (`Qwen/Qwen3.5-4B` @ `851bf6e8`) | 100 | **0.510** | 0.690 | 0.730 | 0.720 | 38 |
| paired delta (strict) | | **+0.170** | +0.030 | | | |

Paired counts: trained-only correct **21**, base-only correct **4**, both correct 47, neither 28. The project's
combined paired harness, run locally on the two prediction files (`scripts/evaluate_combined.py --manifest …
--predictions trained --baseline base`), reports the same `paired=100 delta=0.1700 candidate_only=21
baseline_only=4` (McNemar χ² 10.24) — `paired_100_project_harness.json`. The sample is the first 100 rows of
the frozen document: 94 `thai_real` + 6 `general_real`, all real photos (the document orders its 400
real-photo rows first). Per-row flags: `eval_100_trained.json`, `eval_100_base.json`, `paired_100.json`.

How it compares with the published numbers — same protocol, different subset:

- Published paired 800-row mixed set: base 0.455 → trained 0.615, delta **+0.160** (146 trained-only vs 27
  base-only pairs). Our 100-row real-photo subset measures **+0.170** (21 vs 4) — the direction and
  magnitude of the trained-vs-base gain reproduce.
- Published native 800-row mixed set: trained 0.620 strict, with real-domain slices `thai_real` 0.7195
  (277/385) and `general_real` 0.4667 (7/15). A 94/6 real-photo sample's expected trained accuracy is
  (94×0.7195 + 6×0.4667)/100 ≈ 0.704; the measured 0.680 sits inside the ±0.09 95% binomial interval of a
  100-row sample. The base side has no published native counterpart (the published base number is the paired
  harness's 0.455 on the mixed set), so the two sides' absolute values are not claimed to equal 0.455/0.620.
- Base compliance 0.730 and Thai consistency 0.720 are the expected base-model failure mode: it answers at
  length without closing an `<answer>` block (38/100 unparseable). The checkpoint's 0.980/1.000 is the
  trained behaviour.

Why not the full 800: job `6b1e3864` was cancelled after three trained batches took 45.6/70.1/16.4 s at 16
rows. The long tail is memory-bound: a batch that contains one row running to the 1024-token cap pays 1024
decode steps for all 16 rows, so 800 rows cost roughly 40 minutes per side — outside one ≤20-minute H200 job.
The 100-row fixed prefix was chosen and documented instead of silently truncating; a full 800×2 pass needs a
longer job (or vLLM batching) and was not run.

### 4.4 Repeats — three passes per side on the same 100-row paired set

Jobs `6b1e3c6d83f78225c4a23143` (trained) and `6b1e3c6e83f78225c4a23147` (base) each ran two further passes over
the same first 100 rows; with the pass in §4.3 that is **three passes per side**. This is explicitly a
**100-row real-photo-prefix stability check, not a repetition of the 800-row manifest result** — the
manifest's `result` numbers are the 800-row paired-harness values, and a 100-row real-only sample cannot
reproduce them.

| Side | Pass 1 (job `6b1e3954`) | Pass 2 (job `6b1e3c6d`/`6b1e3c6e`) | Pass 3 | Strict mean ± spread | Lenient | Compliance | Thai |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| trained (`cd93beb6`) | 0.680 | 0.680 (222.0 s) | 0.680 (117.8 s) | **0.680 ± 0.000** | 0.720 | 0.980 | 1.000 |
| base (`851bf6e8`) | 0.510 | 0.510 (409.4 s) | 0.510 (236.6 s) | **0.510 ± 0.000** | 0.690 | 0.730 | 0.720 |
| paired delta | +0.170 | +0.170 | +0.170 | +0.170 | | | |

Determinism evidence: the predictions-file SHA-256 is identical across all three passes of each side —
`f61eb87ff563…` for the checkpoint and `3213414668d5…` for the base. Greedy decoding with identical weights,
prompt, rows and seed therefore reproduces byte-identical completions, so the repeat spread is exactly zero:
the three passes verify determinism, not sampling uncertainty. The sampling uncertainty of a 100-row
accuracy remains the binomial interval (about ±9 percentage points at 95%), and the trained-vs-base delta of
+0.17 is far outside it (trained-only 21 vs base-only 4 discordant pairs, McNemar χ² 10.24).

Per-pass rows and hashes: `repeats_100.json`, `eval_100_trained_passes23.json`, `eval_100_base_passes23.json`.
Measured cost: 397.5 s / $0.552 (trained, two passes) and 706.6 s / $0.981 (base, two passes).

## 5. Published model repository verification

Tool: `competition/hero-20261213/repro/verify_publication.py`; compares
`competition/handoff/combined-corrected/publication.json` with the Hub tree at the recorded revision, and
the handoff's hashes with the bytes the Hub serves (`model_repo_verification.json`).

| Check | Result |
| --- | --- |
| Repository / revision | `SmartWhatt/thai-spatial-4b-rl-combined` @ `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511`; revision resolves to itself |
| Private | **yes** (`"private": true`; an anonymous `GET /api/models/...` returns **401**) |
| File list and byte sizes vs `publication.json` | **exact**: 20 files, 9,434,984,023 bytes on both sides; no missing, extra or size-mismatched file |
| Hashes — weights | LFS object id (= content SHA-256): `model-00001` `08a1277a…`, `model-00002` `5a8adfcb…`, both equal the handoff's recorded hashes |
| Hashes — adapter | LFS object id `a4c2ee9437cf9b70baa11430ce5d35fd834f274ed9fe5fddbf6c8fc5e18b378d`, equal to `verification.json:adapter_expected` |
| Hashes — tokenizer | `tokenizer.json` LFS id `a5cd9732…`, equal to the handoff |
| Hashes — small files | downloaded and SHA-256'd: `LICENSE`, `chat_template.jinja`, `config.json`, `merges.txt`, `model.safetensors.index.json`, `preprocessor_config.json`, `processor_config.json`, `tokenizer_config.json`, `video_preprocessor_config.json`, `vocab.json` all match |
| `README.md` | the one handoff inconsistency: `publication.json` lists the repository's 3,720-byte model card and matches it, while `verification.json` and `training_manifest.json` record a 77,674-byte README from the local merged directory. Those hash rows verify the local merged copy, not the published file. Harmless for the weights, worth noting for a judge reading `verification.json` |
| Branch head vs published revision | the repo has moved past the published revision (branch `main` at `fcdf546b`); the published revision is immutable and still resolves |
| Model card numbers | the card's clean-validation "strict 0.630" does not equal either the paired-harness 0.615 or the native 0.620 in `evaluation_metrics.json`; three numbers for one checkpoint/set need labelling before a judge reads the card (§6) |

## 6. What an organizer WITHOUT private-artifact access can and cannot reproduce

`base_commit` is no longer a blocker for the handed-in candidate: `f46dfdbb` is a Halo 1.3.1 commit on
`halo/competition` and an ancestor of the handed-in branch, so the judge rerun lands on the right image
(§2). The blocker that remains is access to the artifacts the rerun downloads.

**Can reproduce today, with no access grant:** everything made of public code and public artifacts —
the manifest schema check (§2), the secret/large-file scan (§3), the Halo release of `base_commit`, and
the scorer/prompt/selection logic, because `projects/thai_spatial` is in the handed-in fork. They can also
read the model card and `evaluation_metrics.json` from the model repository *only if* they have access.

**Cannot reproduce today:**

1. **The result itself.** `run.command` downloads `SmartWhatt/thai-spatial-4b-rl-combined` (private, 401)
   and `SmartWhatt/thai-spatial-unified` (private). The rerun has "no tokens", so it fails at the first
   download. The competition rules already say it: "Nothing of ours can read a private HuggingFace
   repository, so a private model or dataset is judged as missing."
2. **The evaluation data.** The clean-validation document is rebuilt from the private dataset's QA tables
   (`qa/val-00000.parquet`, `qa/test-00000.parquet`, 8.2 MB total) plus 13 image shards (4.18 GB); neither
   is public.
3. **The training data and the RL rows.** `finetune.dataset` names the private unified dataset; the offline
   GRPO prompt/rollout export (`combined-v11/rl/offline_grpo/train_base_gated.jsonl`, 1,228 groups) is not
   published, so the checkpoint cannot be retrained from public inputs.
4. **Bit-identical serving.** The published numbers came from a vLLM-served greedy run; the in-image
   reproduce path is transformers greedy. It is the same weights, prompt and data, but the outputs are not
   guaranteed bit-identical, so a judge should compare accuracy, not completion strings.
5. **The sealed test numbers** until the sealed `clean_combined_test` document is published; the
   validation document is the reproducible one today.

**What authorization or public subset is required to make it reproducible:**

- Make the checkpoint repository public (`SmartWhatt/thai-spatial-4b-rl-combined` @
  `cd93beb6…`), including its `adapter/` and metadata. It contains no credential; before publishing,
  scrub the `${HALO_DATA_ROOT}/...` paths in `training_manifest.json` and `ancestry.json` (§3), and fix the model
  card's 0.630/0.620/0.615 label confusion.
- Publish **one public eval dataset** holding exactly the 800 frozen validation rows and their images.
  Minimum fields: `question_id`, `question_th`, `answer_th`, `answer_symbolic`, image bytes (or the 13 image
  shards), the per-row license/attribution columns the dataset card requires, and the document's
  `selection_sha256`. Size is about 150–250 MB (800 images) — well under the 10 MB-per-file limit if the
  images are sharded like the source tables, and the whole set can live in its own public dataset repo with
  a card. The build is deterministic (`build_clean_val.py`, per-source 400, seed 42), so the organizer can
  verify the selection hash instead of trusting it.
- Keep `Qwen/Qwen3.5-4B` @ `851bf6e8…` as the public base (already public) and the reproduce command
  token-free: no `HF_TOKEN`, no private repos, no installs.
- Licensing: the real-photo partition mixes CC BY, CC BY-SA and CC0 rows under per-row terms, so a public
  eval subset must keep each row's `license_*`, `attribution_text`, `author`, `credit` and
  `source_page_url` and say so in the card (CC BY-SA rows make the subset share-alike). This is a
  disclosure obligation, not a blocker: the dataset card already documents it. If the participant does not
  want to publish the images, the alternative is to grant each judge read access to the two private
  repositories, which the rules say does not count — so an eval subset is the required public artifact.
- Publish the sealed `clean_combined_test` document the same way if the test number is quoted in the
  manifest, or drop that number from `result.points`.

**What stays unreproducible even with full access:** the 87-stage Modal registry behind the run
(`competition/handoff/combined-corrected/run_ledger.json`), the exact vLLM/transformers agreement, and the
`${HALO_DATA_ROOT}` working state the handoff JSONs point at. None of those is needed for the judged result; they
are provenance, not inputs.

## 7. The exact in-image reproduce command (2026-12-13 measurement)

Inside the public Halo 1.3.1 image, repo mounted at `/workspace`, one H200/H100, no token once the model
and eval dataset are public, no vLLM, no Docker:

```bash
# 40-row check (~2 min)
python competition/hero-20261213/repro/evaluate_clean.py \
  --model SmartWhatt/thai-spatial-4b-rl-combined \
  --model-revision cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511 \
  --limit 40 --batch-size 8 --label trained-40 --output-dir /tmp/clean-eval-40

# full 800-row clean validation, trained checkpoint onto the frozen selection
python competition/hero-20261213/repro/evaluate_clean.py \
  --model SmartWhatt/thai-spatial-4b-rl-combined \
  --model-revision cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511 \
  --limit 800 --batch-size 16 --label trained-800 --output-dir /tmp/clean-eval-800

# same selection for the base policy (paired side)
python competition/hero-20261213/repro/evaluate_clean.py \
  --model Qwen/Qwen3.5-4B --model-revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --limit 800 --batch-size 16 --label base-800 --output-dir /tmp/clean-eval-base
```

`evaluate_clean.py` downloads only what it needs (the pinned QA tables and, from the selection size, the
real-photo shards or also the two rendered shards), rebuilds the frozen selection when no `--clean-doc` is
given, verifies each image's recorded SHA-256 against its bytes, generates greedily with the model's own
processor and chat template, scores with `scripts/evaluate.py`, and cross-checks with
`scripts/evaluate_combined.py`. `--passes N` repeats generation and scoring with the same loaded model for a
stability check without paying a model load per repeat. The submission's `run.command`
(`bash competition/hero-20261213/submissions/ft-hf/reproduce.sh`) calls this same code through
`reproduce.sh` → `fetch_inputs.py` + `build_clean_val.py` + `repeat_job.py` / `smoke_job.py`; the repro
directory must be merged into the handed-in branch.

Measured cost of the pieces, from the jobs above (one H200):

| Work | Measured |
| --- | --- |
| Downloads (9.4 GB checkpoint + 9.4 GB base + 4.18 GB image shards + QA tables) | ~28 s in the job (`fetch_inputs.py`, warm HF caches on the runner) |
| Rebuild the frozen 800-row selection from the pinned QA tables | ~2 s |
| Model load, one model, from local disk | ~40–60 s (first batch includes the CUDA warm-up) |
| Greedy generation, 100 rows | trained ≈ 4 min, base ≈ 5.5 min (base answers longer: 38/100 run to the token cap) |
| Scoring + combined cross-check, 100 rows | ~20 s |
| **Paired 100-row pass, both sides, one invocation** | **11.1 min end to end** (job `6b1e3954`, 667 s) |
| 40-row single-model check | **2.5 min end to end measured** (job `6b1e375a` total 152 s, including the 12.9 GB download, selection rebuild, generation, scoring and upload) |
| Full 800-row single side (extrapolated from measured batches) | ≈ 40 min — does not fit the job cap or a 30-minute rerun |

For the judge rerun, a bounded check that still covers both partitions is `--limit 40 --stride 20`
(20 real + 20 rendered) and runs in about four minutes per invocation; the manifest's 800-row values stay
the training-report protocol and are not claimed to be reproduced by the 40-row check.

## 8. Open items handed to the submission owner

1. **`base_commit`** — resolved in the handed-in ft-hf candidate (validated from
   `.worktrees/submission`, §2). The older `competition/submission.yaml` copies on
   `hero/final-20261213`, `hero/submission` and `feat/thai-spatial-unified-rl-v2` still name Halo 1.3.0 and
   should be updated if any of them is the branch that is handed in.
2. **Publish the checkpoint and the 800-row eval document** (§6) before the cutoff; the ft track is judged
   as missing otherwise. Scrub `${HALO_DATA_ROOT}` from the model repo metadata first.
3. Fill `run.minutes` from the measured §7 table (a `--limit 40` invocation is ≈4 min; the paired 100-row
   pass is 11.1 min end to end); fill `finetune.post` and `writeup` only on the participant's word.
4. `result.repeats` is 1 in the ft-hf candidate; either run the three repeats (§4.4) or state plainly in
   `notes`/`limitations` that the template's repeat rule is not met (it already does — an independent
   confirmation of that gap is the validator warning).
5. Merge `competition/hero-20261213/repro/` from `hero/repro` into the handed-in branch, or the
   `run.command` cannot find its tooling.
