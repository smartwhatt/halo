# ft-mistral — validation record

Prepared 2026-12-13. This file records what was checked, the exact commands, and the machine-readable
results behind the manifest. Everything below was measured; no number is copied from another run.

## 1. Official manifest validation

The manifest is checked against the official template fetched from Halo's `competition` branch, and
`base_commit` is checked to be a 40-hex Halo commit on `halo/competition`, an ancestor of the submitted
branch, and on the release the runs used (1.3.1):

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run --no-project --with pyyaml python \
  competition/hero-20261213/repro/validate_manifest.py \
  --git-repo . --template-ref halo/competition --ancestor-ref final/mistral \
  --expected-release 1.3.1 \
  --official-base f46dfdbb0bd1217101ed308fd449485d0602d01e \
  --candidate "ft-mistral::file::competition/submission.yaml" \
  --output /tmp/ft-mistral-validation.json
```

Result: ****ok: true, 0 errors, 0 warnings** (candidate `ft-mistral`; `track: ft-mistral`; `base_commit` is an ancestor of `final/mistral` and equals the official 1.3.1 base; the structure holds exactly the template's keys at every level)**. The full report is `/tmp/ft-mistral-validation.json`; the package
copy of the manifest and the root `competition/submission.yaml` are identical, so validating the root
copy validates the package. `No warning was reported. In particular: every post-training field is filled, `final_review: false` leaves `writeup`/`finetune.post` optional, and `partner_tracks: []` with an empty `partner.used` raises nothing. The only intentionally open fields are the participant's: `writeup`, `finetune.post`, `trajectories` and `final_review`.`

Facts established by that check and by the source texts:

- `track: ft-mistral` (valid post-training track ID), `partner_tracks: []` (no competition partner
  platform was used; Hugging Face Jobs is compute, not a listed partner track).
- `base_commit` = `f46dfdbb0bd1217101ed308fd449485d0602d01e`: the `competition`-branch commit that
  moved Halo to release 1.3.1, an ancestor of `final/mistral`. It equals `--official-base`, so the
  organizer rerun image is the 1.3.1 image the runs were made on.
- The manifest holds exactly the template's keys at every level, only `extra` carries new names, and
  every value keeps the template's type (`result.repeats` is the unquoted number 3, `run.gpus` the
  unquoted integer 1, `result.points` a list of `{label, baseline, value}` mappings, all `extra` values
  quoted strings).
- `final_review: false`, `writeup: ""`, `finetune.post: ""` — intentionally pending the participant;
  the validator reports no error for them (they are only required when `final_review` is true).

## 2. The eval contract is the diagnosis contract

The fixed contract is the 200-row mixed clean-validation manifest frozen by the diagnosis job
`6b1e728a83f78225c4a26a70` (100 real + 100 rendered, split val, manifest seed 42,
`selection_sha256 556f38ae7b52af957046a2531baf98ea908ee762c73bbe275c8ef8d6cc412b33`). The package
commits a byte-identical copy at `eval_manifest.json`; the repeat driver
(`projects/thai_spatial/hfjobs/ministral_repeat_eval.py`) hard-fails unless the manifest holds exactly
200 rows, realizes exactly 100 real + 100 rendered, and carries that selection hash. So the reported
pair extends the diagnosis pair on the same rows; it is not a new selection. (A 20-row smoke sample of
this manifest produced a 0.55 base rate; that is a 20-row sample and is never reported as a result.)

## 3. The three-repeat measurement

Job 6b1ea0aecc12545d6566afe2 (one H200, HF Jobs, submitted 2026-12-13 20:42 ICT (13:42 UTC)), three independent generation-and-scoring
passes per side at seeds 0,1,2. Both sides load `mistralai/Ministral-3-8B-Instruct-2512-BF16` @
`fb3313d27dd71163eb24636a1845883489b542f2`; the trained side adds the round-1 adapter
`SmartWhatt/thai-spatial-ministral-drift` @ `a39d3aae4a839ed400adb7849bf82c0a1601b684`. Prompt, processor, image clamp and
greedy decoding are identical on both sides (`do_sample: false`, `temperature 0`, `top_p 1.0`,
`max_new_tokens 1024`).

### Per-pass strict symbolic accuracy (project combined evaluator)

| pass seed | base overall | base real | base rendered | adapter overall | adapter real | adapter rendered |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.4400 | 0.4900 | 0.3900 | 0.2550 | 0.1600 | 0.3500 |
| 1 | 0.4400 | 0.4900 | 0.3900 | 0.2600 | 0.1700 | 0.3500 |
| 2 | 0.4400 | 0.4900 | 0.3900 | 0.2550 | 0.1600 | 0.3500 |

### Per-pass semantic answer policy (same predictions)

| pass seed | base overall | base real | base rendered | adapter overall | adapter real | adapter rendered |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.4600 | 0.5300 | 0.3900 | 0.4350 | 0.5000 | 0.3700 |
| 1 | 0.4600 | 0.5300 | 0.3900 | 0.4400 | 0.5100 | 0.3700 |
| 2 | 0.4600 | 0.5300 | 0.3900 | 0.4350 | 0.5000 | 0.3700 |

### Paired base-versus-adapter counts per pass

| pass seed | base only | adapter only | both | neither |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 43 | 8 | 45 | 104 |
| 1 | 43 | 9 | 45 | 103 |
| 2 | 43 | 8 | 45 | 104 |

### Aggregate (mean of the three passes; greedy decoding makes the passes expected to agree, and the recorded hashes say whether they did)

- strict overall: base 0.4400 -> adapter 0.2567 (base per-pass spread 0.0000, adapter 0.0050)
- strict real: base 0.4900 -> adapter 0.1633; strict rendered: 0.3900 -> 0.3500
- semantic overall: base 0.4600 -> adapter 0.4367; semantic real: 0.5300 -> 0.5033
- lenient overall: base 0.4850 -> adapter 0.4233
- answer-format compliance: base 0.9350 -> adapter 0.8900
- paired counts (mean per pass): base only 43.0, adapter only 8.3, both 45.0, neither 103.7
- per-pass completion hashes: base passes byte-identical = False, adapter passes byte-identical = False (one sha256 per pass in the evidence JSON; a false value means the passes differ and the mean/spread above is the measured distribution rather than a repeated copy)
- runtime 1938 s on one H200 (job wall 2,062 s including downloads/loads), GPU generation time 1841 s, job cost $2.86 at the HF Jobs H200 rate

Evidence: `hf://datasets/SmartWhatt/thai-spatial-hfjobs/evidence/ministral_repeats.json` and
`hf://datasets/SmartWhatt/thai-spatial-hfjobs/artifacts/ministral-repeats-unknown/outcome`
(per-pass predictions and metrics; the job ran without a `CODE_REV` label, so the driver's upload
path carries the literal suffix `unknown`). Both are private today. The public copy of this evidence
is in the model repository `SmartWhatt/thai-spatial-ministral-drift`: `metrics/repeat_result.json`
plus the six per-pass prediction files under `repeat/`.

The single-pass diagnosis (same rows, same greedy path) measured base 0.445 / adapter 0.265 strict and
0.460 / 0.435 semantic, one item away from this repeated measurement; the earlier hero evaluation on the same
contract measured 0.440 / 0.255 with lenient 0.485 / 0.425 and compliance 0.935 / 0.890. Those appear
in `notes` and the writeup as provenance, never mixed into the result block.

## 4. The short pipeline check (run.command, the 30-minute budget)

`run.command` is the same reproduce script in its short mode:

```bash
SEEDS=0 LIMIT=40 STRIDE=5 NO_UPLOAD=1 bash competition/hero-20261213/submissions/ft-mistral/reproduce.sh
```

It downloads the pinned package and both models, recovers the records, loads base and adapter,
generates one pass over a 40-row mixed sample (20 real + 20 rendered after stride 5), scores both sides
and pairs them — the whole chain in 6.4 minutes of measured job wall time on one H200 (job
6b1ea0e6cc12545d6566b045; the driver's own runtime counter recorded 366.6 s). It is a pipeline check and never contributes a number to `result`; `finetune.eval_command`
is the full 3-repeat command, which the template's "apart from retraining and evaluating a model"
clause excludes from the 30-minute rerun budget.

## 5. Repository pins and publication state

| Artifact | Repository | Revision | State |
| --- | --- | --- | --- |
| Base model | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | `fb3313d27dd71163eb24636a1845883489b542f2` | public |
| Round-1 adapter (primary, measured) | `SmartWhatt/thai-spatial-ministral-drift` | `a39d3aae4a839ed400adb7849bf82c0a1601b684` | **private — must be made public** |
| Recovery-arm evidence (mitigation) | `SmartWhatt/thai-spatial-ministral-recovery` | `7c82d547f895a6f7f9c1128eaee803f067026c92` | **private — must be made public** |
| Dataset release | `SmartWhatt/thai-spatial-unified` | `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` | **private — must be made public** |
| Work/evidence repository | `SmartWhatt/thai-spatial-hfjobs` | rolling | private (evidence only) |

The recovery repository holds **evidence, not weights**: no recovery checkpoint met the pre-registered
selection bar, so the recovery driver never persisted a chosen adapter (see `open_questions.md` #3 and
the repository's `ancestry.json`). The manifest pins that revision and does not claim a weight exists
there.

## 6. What was not run, and warnings

- No training was launched in this finalization pass; the round-1 adapter and its rows are the
  published evidence. The recovery arm's weights cannot be recreated without retraining.
- `writeup`, `finetune.post`, `final_review` are pending the participant; `trajectories` are not
  attached (needs scanning/redaction/compression first).
- The real-image partition's reference answers are automated verifier accepts and the rendered
  partition's derive from generated scene geometry; both references are automated, not human labels.
- Total ft-mistral spend after this evaluation: $14.69 (track cap $35): $7.20 round-1 hero jobs, $3.69 diagnosis + recovery, $2.86 this repeat job, $0.94 the two smoke/short jobs.
