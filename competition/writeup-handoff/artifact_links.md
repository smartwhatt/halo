# Artifact links and immutable revisions

The participant approved publication on 2026-12-13. The model, dataset (Option A), evaluation
bundle and the two Ministral repos are public and verified anonymously; the agent-trajectory
dataset is being published; the code branches are pushed with `final_review: false` and the
final judged commit waits for the Space URL and the X post URL. See
`PUBLICATION_AND_SUBMISSION_STEPS.md`.

## Public Hub artifacts

| Artifact | Pin (immutable) | Public HEAD | URL |
| --- | --- | --- | --- |
| Submitted Qwen checkpoint | `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511` | `ee2decc7fb458c20109919fd61a111960f8d13cc` | https://huggingface.co/SmartWhatt/thai-spatial-4b-rl-combined |
| Unified dataset (Option A) | `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (tag v1.1.0) | `1f285cd9c214e5d81ad664ec21169d34b0237f07` | https://huggingface.co/datasets/SmartWhatt/thai-spatial-unified |
| Clean evaluation bundle | `8322038f4498e8ed242bd4bf46c95e9e9e737c23` | same | https://huggingface.co/datasets/SmartWhatt/thai-spatial-eval |
| Ministral drift adapter | `a39d3aae4a839ed400adb7849bf82c0a1601b684` | same | https://huggingface.co/SmartWhatt/thai-spatial-ministral-drift |
| Ministral recovery evidence | `7c82d547f895a6f7f9c1128eaee803f067026c92` | same | https://huggingface.co/SmartWhatt/thai-spatial-ministral-recovery |

## Git

| Repository / branch | Commit | Visibility | Contents |
| --- | --- | --- | --- |
| `smartwhatt/halo-private` (origin), branch `final/handoff` | final handoff commit on the branch (see `git log --oneline -- competition/writeup-handoff/`) | private | this directory, built from the reports on the branch |
| `final/hf` (validated ft-hf delivery branch) | `c823622bd06c` | private | root `competition/submission.yaml` + `SUBMISSION.md` package for the public fork |
| `final/publish` | `08546c00da90` | private | published report set / official requirements |
| `hero/final-20261213` (integration branch) | `38b558c35b` | private | phase-1 hero work; report cites an earlier tip `f0ece2e7` |
| `hero/qwen` | `7c1ad985c1` | private | Qwen continuation work; report cites `aa39d913` |
| `hero/gemma` | `6e83d894c3` | private | Gemma rounds |
| `hero/ministral` | `64cc80a801` | private | Mistral round + diagnosis |
| `hero/muse` | `ff64bdeb92` | private | Muse round |
| `hero/nemotron` | `a500141b86` | private | Nemotron/Inkling feasibility memo |
| `hero/submission` | `a67c54d1f9` | private | submission package drafts |
| `hero/repro` | `bb3776c7fa` | private | reproduce tooling |
| `feat/thai-spatial-unified-rl-v2` | `6086192133f2` | private | combined-arm report branch that `hero/final-20261213` descends from |
| Halo `competition` branch (remote `halo`) | `b9da225f323f` (fetched tip); base commit `f46dfdbb0bd1217101ed308fd449485d0602d01e` is Halo **1.3.1** | public | framework the work runs on |
| Public fork (`public` remote) | not created at handoff | — | participant action; the judged submission is the final code there |

The competition submission is the code in the public fork at the cutoff, matching the latest
private code, with `competition/submission.yaml` filled and `final_review: true` on the judged
commit. This handoff directory is internal preparation and is not itself the writeup.

## Hugging Face models

| Repository | Immutable revision | Visibility | What it is |
| --- | --- | --- | --- |
| `SmartWhatt/thai-spatial-4b-rl-combined` | `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511` | private at run time (required public for ft-*) | submitted candidate: merged BF16 weights + `adapter/` (20 files), config, processor, tokenizer, chat template, model card, ancestry, training/eval records |
| `SmartWhatt/thai-spatial-qwen-hero` | `234ea21849c925dff300c0df0d8506a8734187a6` | private | continuation experiment (25 files); not the submission |
| `SmartWhatt/thai-spatial-muse-hero` | `7ba08ef1122cd95823907d1129df348e6e25858e` | private | Muse fixed-path adapter; not competitive |
| Mistral round-1 adapter | not published | preserved under `SmartWhatt/thai-spatial-hfjobs/artifacts/ministral-hero-87ac465b/` | negative-result evidence |
| Gemma recovery checkpoints | not published | `SmartWhatt/thai-spatial-hfjobs/gemma/recovery/gemma-recovery-1/checkpoints/` | null-result evidence |
| `Qwen/Qwen3.5-4B` (base) | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | public | submitted base model (Apache-2.0) |

## Hugging Face datasets

| Repository | Immutable revision | Visibility | What it is |
| --- | --- | --- | --- |
| `SmartWhatt/thai-spatial-unified` | `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (tag `v1.1.0`); branch head adds only `metadata/publication.json` at `4891bdd3` | private at run time (required public for ft-*) | corrected dataset: 65,843 images (15,843 real / 50,000 rendered), 130,338 QA, 47 files, 16.30 GB |
| `SmartWhatt/thai-spatial-real-frozen` | `0262f5c14eed9ffda4d4656513187aa7a73d41f9` | private | real-photo source partition (15,843 images, 30,340 QA) |
| `Gal1leo2425/Thai-Spatial-3D` | `c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4` | public | rendered partition source (50,000 CC0 scenes) |
| `SmartWhatt/thai-spatial-hfjobs` | branch `main` | private | job artifacts: `round/round2-20261213T072411Z/`, `select/select-20261213T085236Z/`, `gemma/`, `hero/muse*/`, `artifacts/ministral-*/`, `evidence/`, `repro/repeat-eval-20261213T1014Z/` (six passes' predictions, per-row metrics, `repeat_result.json`), code bundles in `code/` |

## Reports and evidence (this branch)

| Path | What it is |
| --- | --- |
| `competition/hero-20261213/VERIFIED_RESULTS.json` @ `414726b6` | canonical 14-record result set; base of `results.json` here |
| `competition/FINAL_HERO_REPORT.md` | phase-1 hero report (superseded verdicts noted at top) |
| `competition/hero-20261213/DIAGNOSIS_AND_RECOVERY.md` | diagnosis phase verdict and spend |
| `competition/COMBINED_UNIFIED_EXPERIMENTS.md` | combined arm: dataset v1.1.0, clean contract, SFT/RL results, rendered-only control |
| `competition/REAL_IMAGE_POSTTRAIN_EXPERIMENTS.md` | real-image batch: SFT B/C, RL A/C, reward design, calibration |
| `competition/handoff/combined-corrected/` | canonical combined metrics: `manifest.json`, `evaluation_metrics.json`, `clean_{val,test}_metrics.json`, `legacy_*`, `rendered_only_*`, `real_test500_metrics.json`, `examples.md`, `learning_curves.md`, `learning-curves.svg`, `verification.json`, `publication.json`, `run_ledger.json` |
| `competition/handoff/r2-reward-shape-ablation.json`, `r2-reward-shape-metrics/` | reward-shape ablation |
| `competition/hero-20261213/submissions/ft-hf/` | submission package: `submission.yaml` (0 errors, 0 warnings), `SUBMISSION.md`, `model-card.md`, `dataset-card.md`, `reproduce.md`/`reproduce.sh`, `training-runtime.yaml`, `validation.md`, `open_questions.md` |
| `competition/hero-20261213/diagnosis/eval/` | `REPEAT_EVAL.md`, `repeat_eval.json`, `repeat_eval_run_record.json`, `repeat_eval_manifest_validation.json` |
| `competition/hero-20261213/diagnosis/grpo/` | `GRPO_EXPOSURE_AUDIT.md`, `exposure.json` |
| `competition/hero-20261213/diagnosis/parity/` | `PROMPT_PARITY_AUDIT.md` + probe |
| `competition/hero-20261213/diagnosis/license/` | `LICENSE_AND_RELEASE_AUDIT.md`, `license_summary.json`, `EXPORT_MANIFEST.json`, scrub tool |
| `competition/hero-20261213/diagnosis/recovery/{gemma,mistral,muse}/` | recovery memos, ledgers, evidence |
| `competition/hero-20261213/qwen/paired_summary.json`, `QWEN_HERO_MODEL_CARD.md` | continuation metrics and private model card |
| `competition/hero-20261213/ledger/` | per-track job ledgers (`qwen.json`, `gemma.json`, `ministral.json`, `muse.json`, `repro.json`, `nemotron.json`) |
| `competition/hero-20261213/STATUS.md`, `README.md` | job lists, spend, branch ownership |
| `competition/hero-20261213/PARTNER_TRACKS.md` | platform audit behind `partner_tracks` and section 6 `partner.used`: what ran where and how much, with the evidence per platform |
| `competition/writeup-handoff/` | this handoff (HANDOFF.md, VERIFIED_CLAIMS.md, results.json/csv, figures/, examples/, references.md, space_requirements.md, artifact_links.md) |

## Platform evidence for the partner-track claims

The audited values are `partner_tracks: [modal, baseten, openrouter]` on the ft-hf submission
and `[]` on the ft-mistral entry (`competition/hero-20261213/PARTNER_TRACKS.md`). Evidence:

- **Modal** — `competition/handoff/combined-corrected/run_ledger.json` is generated from the
  Modal volume registry (`${HALO_DATA_ROOT}/runs/registry.jsonl`): 58 combined-arm stages, $24.9128
  estimated, H100 stage types and peak memory per stage; `competition/handoff/combined-corrected/manifest.json`
  records the training call `fc-01M9NXH38M37TW4WPQFYA555JV` (1× H100, 4,047 s, 10,942 MiB);
  `competition/COMBINED_UNIFIED_EXPERIMENTS.md` §6 and `competition/REAL_IMAGE_POSTTRAIN_EXPERIMENTS.md`
  §5 (Modal workspace, volume and pricing; 2.93 H100-hours / $12.56 for the earlier arm).
  The Modal volume itself is private and not needed for judging; the derived ledger is committed.
- **Baseten and OpenRouter** — `projects/thai_spatial/README.md` (measured pilot tables at
  lines 721–730, 761–767, 791–805, 842–864), `projects/thai_spatial/scripts/lanta_vlm_overnight.sh`
  (provider calls), `projects/thai_spatial/configs/data/vlm_generation.yaml` and
  `projects/thai_spatial/thai_spatial/vlm/providers.py` (endpoints, keys, cost accounting);
  run records committed as `8772f946` (OpenRouter 200-image pilot), `8ee36975` (Baseten
  reviewed pass), `96157112` (candidate ablation) and `9dc44258` (solver comparison). The raw
  run artifacts (`data/`, `data_store/`) are git-ignored and live on the run host, not in this
  repository.

## Immutable measurement identity

- Clean validation selection: `selection_sha256 06037eabe5382c4062f20d9a99a540067a487ae7bdfa76689ff2f241834664aa`, 800 rows (400 real + 400 rendered), seed 42.
- Official repeat completions: base `032cbf476dfcda5654319821e578d66e57e2471d4d963758c729e26b3fa5a683`, checkpoint `c624cc849088303938cd9fab72fcdcac55db698c6f5480984e815e9cfdbaaeeb` (identical across the three seeds).
- Official repeat job: `6b1e701c83f78225c4a2675d`; run directory `SmartWhatt/thai-spatial-hfjobs/repro/repeat-eval-20261213T1014Z/`.
- Training call/run: `corrected-20261213-grpo-base-gated`, job call `fc-01M9NXH38M37TW4WPQFYA555JV`, 1,166 steps, 4,047 s.
- Base commit: `f46dfdbb0bd1217101ed308fd449485d0602d01e` (Halo 1.3.1, ancestor of the branch).
