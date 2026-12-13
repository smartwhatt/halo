# Partner-track audit — what the project actually used

Audit date: 2026-12-13. Branch `pub/partners`, from integration HEAD `99074749`
(`hero/final-20261213`). This file is the evidence record behind the `partner_tracks` and
section-6 `partner.used` values that the lead applies to the manifests; no manifest was edited
here.

The question this answers: which best-use (partner) platforms did the project really use, and
what may be claimed in the two submitted manifests without overstating it.

## 1. The rule being applied

- The official template's only allowed values, and its scope note
  (`halo/competition:competition/submission.yaml` lines 28–31): "Best-use tracks this project
  also enters, one per partner platform you used: `modal`, `baseten`, `nebius` (Token Factory),
  `openrouter`, `firecrawl`, `lovable`, `white-circle`. They aren't separate projects. Each is
  judged on its own."
- Section 6 of the same template (lines 121–126): "Every platform you list must also be in the
  'Platforms used' section of your writeup: what ran where, how much, and why. A platform you
  don't disclose there can't count toward its partner's track."
- `AGENTS.md:142`: "A partner platform counts only if it is in `partner_tracks`, in section 6
  of the manifest and in the writeup's 'Platforms used' section, with what ran there and how
  much."
- The official "How to submit" page (`hero-20261213/OFFICIAL_NOTION_TEXT.txt:59–61`): "List
  every platform the project ran on or used, and what you used it for … The same goes for data
  generation, judging, rewards, hosting, and demos. … A platform you don't disclose can't count
  toward its partner track."
- Track families are not partner tracks: Hugging Face and Mistral are `ft-hf` / `ft-mistral`
  track partners, not `partner_tracks` values (`README.md#tracks`). Brev is not a partner track
  and its CLI never authenticated (`FINAL_HERO_REPORT.md:20–21`, `VERIFIED_FACTS.md:27–28`).
  "Best overall" is not a manifest field; it is judged across submissions.

Verdict words used below: **used** (real paid/executed work with a record), **config-only**
(plumbing exists, no run recorded), **not used**.

## 2. Verdicts

| Platform | Verdict | What ran there | How much recorded | Primary evidence |
| --- | --- | --- | --- | --- |
| `modal` | **used** | Combined-arm dataset correction/build/publish (v1.1.0), data preparation, the reported offline-GRPO training, the SFT/GRPO control runs, their rollouts, the vLLM-served evaluations, checkpoint merge/verification and publication; the earlier real-image arm ran on the same app | Combined arm: 58 stages (42 CPU prepare/merge/analyze + 16 on one H100 each: 4 train + 12 serve/eval), **5.81 H100-hours, $24.91 estimated**. Earlier arm: 2.93 H100-hours, $12.56 estimated. Project total ≈ 8.74 H100-hours, ≈ $37.47 | `handoff/combined-corrected/run_ledger.json`; `handoff/combined-corrected/manifest.json` training block; `scripts/posttrain_modal.py`; `COMBINED_UNIFIED_EXPERIMENTS.md:404–452`; `REAL_IMAGE_POSTTRAIN_EXPERIMENTS.md:116–127,168`; `PUBLICATION_AUTHORIZATION.md:157–159` |
| `baseten` | **used** | `zai-org/GLM-5.3-Flash` as the VLM synthetic-question teacher: reviewed-image pilot, 3/6/9-candidate ablation, controlled comparison, 207-candidate blind-solver rerun | ≈ **$0.30** across the recorded runs (run cost estimates; see §4) | `projects/thai_spatial/README.md:689–691,721–730,761–767,791–805,858–864`; commits `8ee36975`, `96157112`, `9dc44258`; `scripts/lanta_vlm_overnight.sh:28,30`; `configs/data/vlm_generation.yaml`; `thai_spatial/vlm/providers.py:41–57` |
| `openrouter` | **used** | `qwen/qwen4-35b-a3b` as the 200-image VLM synthetic-question pilot (generator + blind solver + critic) and as the blind solver in the frozen-pool comparison | **$0.19** for the 200-image pilot (815 calls, 969K input / 371K output tokens, cap $5) + **$0.157** full-set rerun + **$0.017** solver rerun ≈ **$0.36** | `projects/thai_spatial/README.md:606–608,761–767,818–826,842–861`; commit `8772f946`; `scripts/lanta_vlm_overnight.sh:26`; `thai_spatial/vlm/providers.py:41–57` |
| `nebius` | **config-only — do not claim** | Provider client/config entry, a Nebius Token Factory batch client and a 2-image smoke script; offline tests only | none recorded; no Nebius key in the checkout; the commit that added the batch client says "No paid generation or training was launched" | `configs/data/llm.yaml:10–13`; `configs/data/vlm_generation.yaml:21–30`; `scripts/nebius_batch_client.py`; `scripts/nebius_batch_smoke.py`; commit `ec96ebea` |
| `firecrawl` | **not used — do not claim** | nothing | — | appears only in the official roster `README.md:136`, the template comment and validator constants |
| `lovable` | **not used at audit time** | the writeup host is still an open choice; no writeup is published | — | `submission.yaml` `writeup` is empty; `space_requirements.md` plans a Hugging Face Space |
| `white-circle` | **not used — do not claim** | no White Circle API call; Halo ships a `whitecircle` reward/term but no project config enabled it | — | no `whitecircle`/`WHITECIRCLE_API_KEY` use under `projects/thai_spatial/`; only Halo framework code and its tests mention it |

Non-partner platforms, required in the writeup's "Platforms used" section but not in
`partner_tracks`:

| Platform | What ran there | How much recorded | Evidence |
| --- | --- | --- | --- |
| Hugging Face Jobs | Qwen hero continuation, Gemma/Mistral/Muse recovery runs, the official three-repeat measurement (1× H200, $5.00/GPU-hour) | phase 1: 36 jobs, 35,532 GPU-seconds, $49.37; phase 2 added $34.58; **$83.94 total** of a participant-confirmed $150 credit pool; repeat job 5,231 s / $7.27 | `FINAL_HERO_REPORT.md:250–267`; `DIAGNOSIS_AND_RECOVERY.md:193–198`; `hero-20261213/ledger/` |
| Mistral Batch / Mistral API | frozen four-stage real-image QA generation and verification with `mistral-large-2512` (grounding, localization verification, program construction + Thai verbalization, semantic verification) | 15,843 images annotated, 30,340 accepted questions; frozen when the account's Mistral credit limit was reached; exact spend not recorded | `configs/data/hf_dataset_card.md` "Collection and generation"; `submissions/ft-hf/submission.yaml` `generated_with`; `scripts/mistral_batch.py` |
| Hugging Face Hub | model and dataset repositories during the run (private), the public releases required at submission, and the writeup Space | — | `artifact_links.md` |
| GitHub | private competition repository; public fork with the final code and manifest | — | `artifact_links.md` |
| Brev | not used; CLI never authenticated, and it is not a partner track | — | `FINAL_HERO_REPORT.md:21`; `VERIFIED_FACTS.md:28` |
| B200 / B300 / A100 | not used; all GPU work was H100 (Modal) and H200 (HF Jobs) | — | `REAL_IMAGE_POSTTRAIN_EXPERIMENTS.md:124–125,502` |

## 3. Modal — used, and the "unreachable this session" lines do not contradict it

The combined arm (the arm that trained the submitted checkpoint) ran on Modal:

- `handoff/combined-corrected/run_ledger.json` is generated from the Modal volume's registry
  (`"generated_from": "${HALO_DATA_ROOT}/runs/registry.jsonl"`, line 7): `combined_arm.stages = 58`,
  `combined_arm.estimated_cost_usd = 24.9128` (lines 2–7). Each stage carries `gpu_type`,
  `peak_gpu_memory_mib`, start/finish timestamps and a return code; 16 of the 58 returned
  non-zero, i.e. the ledger is a raw execution record, not a curated list.
- The 58 stages are 42 CPU stages (32 `analyze`, 8 `merge`, 2 `prepare`: dataset
  correction/publish v1.1.0, clean-eval build, SFT and GRPO row builds, merges, publication)
  and 16 H100 stages (4 `train`, 12 `serve`): the reported GRPO run
  `corrected-20261213-grpo-base-gated`, the two negative SFT runs, the rendered-only control
  and the vLLM-served evaluations.
- `handoff/combined-corrected/manifest.json:275–286`: training call
  `fc-01M9NXH38M37TW4WPQFYA555JV`, 1× H100 at `usd_per_gpu_hour: 4.2912`, 1,166 steps,
  `wall_clock_seconds: 4047` (67.5 min), peak 10,942 MiB — all paths under `${HALO_DATA_ROOT}`, the
  Modal volume mount.
- `projects/thai_spatial/scripts/posttrain_modal.py:1–20` is the Modal driver (one Modal
  Volume `halo-runs` at `${HALO_DATA_ROOT}`, `modal deploy`, stages by name); its cost estimator is
  Modal's price table (`configs/posttrain/pricing.yaml:11–16`, H100 $0.001192/GPU-s).
- `COMBINED_UNIFIED_EXPERIMENTS.md:404,407,446` calls it "the shared Modal app" and records
  the arm: "58 Modal stages … estimated $24.9"; `PUBLICATION_AUTHORIZATION.md:157–159` repeats
  it for the writeup.
- The earlier real-image arm is also Modal: `REAL_IMAGE_POSTTRAIN_EXPERIMENTS.md:116–127`
  documents workspace `smartwattana`, volume `halo-runs` at `${HALO_DATA_ROOT}`, driver
  `thai-spatial-posttrain`, 1×H100 per stage, and line 168 (and 444) records
  "Our GPU stages: 2.93 GPU-hours, estimated $12.56". `competition/posttrain_results/stage_results.json`
  is its per-stage extract.

**The conflicting lines.** `FINAL_HERO_REPORT.md:20` ("Modal: no CLI, token or keychain entry on
this host — not usable this session"), `FINAL_HERO_REPORT.md:262` ("All jobs ran on HF Jobs
`h200` … No Modal or Brev compute was used because neither account was reachable from this
host") and `DIAGNOSIS_AND_RECOVERY.md:197` ("Modal and Brev remained unreachable") describe the
**Dec 13 hero/recovery phase**, whose compute was HF Jobs only. They do not describe the
**Dec 12 combined arm** that trained the submitted checkpoint; the run ledger, the training
call id and the `${HALO_DATA_ROOT}` paths record that arm on Modal. So Modal stays claimed; the hero
report's statements are not evidence of non-use.

**Number check.** The ledger's own arithmetic is unambiguous:
`$24.9128 / $0.001192 per H100-second = 20,900 H100-seconds = 5.81 H100-hours`, and the sum of
the 16 H100 stage lifetimes is the same 20,900 s. The "≈ 6.5 H100-hours" that appears in
`COMBINED_UNIFIED_EXPERIMENTS.md:452` and in the docs copied from it (including the current
manifest `partner.used`) is **not derivable from the committed ledger**. Recommended public
figure: **5.8 H100-hours** (or state the 58 stages + $24.91 and omit hours). Project total with
the earlier arm: 5.81 + 2.93 = **8.74 H100-hours**; $24.91 + $12.56 = **$37.47 estimated**.
Do not write a H100-hour figure that no committed record supports.

## 4. OpenRouter and Baseten — used for the VLM synthetic-question pilots

Both were paid, executed runs on the project's VLM-first question-generation pipeline. They are
pilot/candidate work (the frozen real-image QA later used Mistral Batch), which the writeup must
state so the claim is not read as "these generated the training data".

**OpenRouter**

- 200-image pilot committed as a run record in `8772f946` ("VLM pilot run: 200 images on
  OpenRouter Qwen4 …"): the 200 images (100 Thai / 100 general), 29 image accepts (14.5%), 370
  questions attempted / 32 accepted, **815 calls, 969K input / 371K output tokens, $0.19**
  (cap $5) — `README.md:842–857`. The same commit replaced the previous README text that said
  "No live calls have been made yet because no provider key is configured in this environment",
  so the measured table is a run record, not a cost projection.
- Overnight LANTA rerun on the same 200 images: 27/200 accepted, 31 questions, **$0.157**
  (`README.md:858–861`).
- Frozen-pool blind-solver comparison: Qwen4 (qwen/qwen4-35b-a3b) 203/207 valid, **$0.017**
  (`README.md:761–767`).
- Invocation record: `scripts/lanta_vlm_overnight.sh:26` runs
  `openrouter qwen/qwen4-35b-a3b` with keys from `.secrets/vlm.env`; the provider client's
  base URL and key variable are `providers.py:41–57`, and cost is computed from the API's
  returned token usage (`providers.py:318–319`).

**Baseten**

- The project switched the VLM teacher to Baseten in `8ee36975` ("… Baseten GLM reviewed pass
  …"), which records a 14-image reviewed regeneration on `zai-org/GLM-5.3-Flash`: 8/14 images
  accepted, 13 questions, **$0.019**; the config diff names `provider: baseten` and
  `zai-org/GLM-5.3-Flash`, with the note "Baseten rate-limits bursts; retry with Retry-After".
- Current README measured runs: 3/6/9-candidate ablation **$0.0219 / $0.0391 / $0.0347**
  (`README.md:721–730`); controlled comparison variants **$0.0255 / $0.0308 / $0.0296 /
  $0.0253** (`README.md:791–805`); frozen-pool GLM solver rerun 206/207 valid, **$0.051**
  (`README.md:761–767`); overnight reviewed-14 pass 11/14 images, 21 questions, **$0.021**
  (`README.md:858–864`, which also says "Baseten ~15 RPM"). `README.md:769` attributes an
  earlier 59 %-valid GLM number to "a Baseten HTTP-429 artifact" — a real HTTP endpoint.
- Sum of the recorded run estimates (deduplicating the `$0.0391` candidates_6 row that appears in
  both the ablation and controlled-comparison tables, and including the earlier `$0.019` pass):
  `0.0219 + 0.0391 + 0.0347 + 0.051 + 0.0255 + 0.0308 + 0.0296 + 0.0253 + 0.021 + 0.019 ≈
  $0.30`. The split between providers is approximate where a run record reports one whole
  variant cost (the "+ cross-model blind solver" variant includes a few Qwen calls); the point
  is that these were small, real, cost-accounted pilots, not free dry runs.
- Invocation record: `scripts/lanta_vlm_overnight.sh:28,30` runs
  `baseten zai-org/GLM-5.3-Flash`; the bulk script takes the same provider/model
  (`README.md:713–718`); `configs/data/vlm_generation.yaml` lists the per-provider model ids
  and the Baseten rate-limit note, and its injected prices drive the cost estimate.

**Evidence grade and limits.**

- Strong: contemporaneous commits that record measured runs with costs, token counts and call
  counts (8772f946, 8ee36975, 96157112, 9dc44258), the run scripts, and the provider client that
  refuses a missing key and prices only API-returned usage.
- Not in the repository: the raw `data/` run artifacts (`vlm_pilot_out/`, `vlm_ablation_glm/`,
  `data/reports/vlm_overnight_summary.json`) — `projects/thai_spatial/data/`, `data_store/` and that subtree's
  `.secrets/` are git-ignored (nested `.gitignore`), so the README tables and commits are the
  committed record. That is why the writeup should say "recorded" for these spends.
- The live keys were not committed anywhere (no `.secrets` entry in git history). The only
  key-shaped file in the participant's checkout is an untracked repo-root `.secrets/vlm.env`
  holding the `OPENROUTER_API_KEY` name with a 9-character placeholder value — not a working
  key, and not covered by the root `.gitignore` (see §9 item 7, pre-commit hygiene).
- The frozen real-image QA was generated with the Mistral Batch pipeline
  (`submissions/ft-hf/submission.yaml` `generated_with`; dataset card "Collection and
  generation"), not with GLM-5.3-Flash or Qwen4. The manifests already say the pilot models in
  `vlm_generation.yaml` are not the dataset's generation models; the writeup must keep the same
  scoping.

## 5. Excluded platforms — do not claim

- **Nebius Token Factory** — config-only. The provider is wired into the clients
  (`configs/data/llm.yaml:10–13`, `configs/data/vlm_generation.yaml:21–30`,
  `providers.py:49–57`), and a batch client plus a 2-image smoke script were written
  (`scripts/nebius_batch_client.py`, `scripts/nebius_batch_smoke.py`, with offline tests). But no
  Nebius run, output or cost is recorded anywhere, no `NEBIUS_API_KEY` is present, and the
  commit that added the batch client (`ec96ebea`) states "No paid generation or training was
  launched". The smoke script's docstring explicitly says the platform may refuse batch creation
  for an account; a refusal would still have been a call, but there is no recorded run of it.
- **Firecrawl** — no use at all; it appears only in the official roster, the template comment
  and validator constants.
- **White Circle** — no API call. Halo has a `whitecircle` reward/term implementation and tests,
  but no project config enabled one, and using Halo itself is the competition entry condition,
  not a best-use claim.
- **Lovable** — not used yet. If the participant publishes the writeup on Lovable, hosting is
  explicitly a platform use ("The same goes for … hosting …", `OFFICIAL_NOTION_TEXT.txt:60`), so
  add `lovable` to that submission's `partner_tracks`, add a Lovable line to its "Platforms
  used" section, and set `writeup` to the Lovable URL. Publishing on a Hugging Face Space adds
  nothing to `partner_tracks` (Hugging Face is a track family, not a partner).

## 6. Shared use across ft-hf and ft-mistral

The judged ft-hf submission and the ft-mistral research entry are the same project (same
repository, dataset and evaluation contract), so in principle the shared Modal/Baseten/OpenRouter
use is the project's use. Recommendation:

- **ft-hf: `partner_tracks: [modal, baseten, openrouter]`.** This is the judged submission and
  the arm that ran on Modal; Baseten/OpenRouter were part of the same project's synthetic-data
  work. The three claims are direct and traceable.
- **ft-mistral: keep `partner_tracks: []`.** That entry's own training and measurement ran on
  Hugging Face Jobs, and its package already states "No competition partner platform was used
  on this track." The shared dataset preparation that ran on Modal and the VLM pilots are
  already entered once, through ft-hf; the template says a partner track is judged on its own
  per platform, not per submission, so duplicating the list adds no best-use entry and claims
  platform use that a judge cannot trace to the Ministral work itself. This is the conservative
  reading the audit recommends.

Alternative, if the lead prefers both entries to carry the identical shared list (the template's
"They aren't separate projects" line supports this reading): give ft-mistral the same list only
if its writeup has the same "Platforms used" section and its `partner.used` says the use is the
shared project work (Modal-built dataset v1.1.0; project-level VLM pilots), not the Ministral
run. Not recommended: it weakens a negative-result entry that gains nothing from it.

Either way, a platform named in only one manifest must still be in that submission's writeup, and
any platform the project used must be disclosed in the writeup even when it is not claimed as a
partner track.

## 7. Exact YAML for the lead to apply

### ft-hf — root `competition/submission.yaml` and the byte-identical package copy `competition/hero-20261213/submissions/ft-hf/submission.yaml`

Line 25 in both files, with the comment above it (lines 23–24):

```yaml
# Modal trained and evaluated the combined arm; Baseten and OpenRouter ran the project's VLM
# synthetic-question pilots and blind-solver comparisons. Section 6 says what ran where, and how much.
partner_tracks: [modal, baseten, openrouter]
```

Section 6 (line 135 in both files) — replace `partner.used` with:

```yaml
partner:
  used: "Modal: the combined arm's data preparation, training and evaluation — 58 stages (42 CPU prepare/merge/analyze; 16 on one H100: 4 training + 12 vLLM serving/evaluations), 5.8 H100-hours, 24.91 USD estimated; the earlier real-image arm on the same app adds 2.93 H100-hours and 12.56 USD. Baseten: the GLM-5.3-Flash VLM teacher in the reviewed-image question-generation pilot and the candidate/solver comparisons, about 0.30 USD recorded. OpenRouter: the 200-image qwen/qwen4-35b-a3b question-generation pilot (815 calls, 969K input / 371K output tokens, 0.19 USD) plus a 0.16 USD full-set rerun and a 0.02 USD solver rerun, about 0.36 USD recorded. The frozen real-image QA was generated with Mistral Batch (mistral-large-2512), not these pilot models."
  url: ""
  video: ""
```

Line 13 of `competition/SUBMISSION.md` and of the package copy (`submissions/ft-hf/SUBMISSION.md`):

```markdown
- Best-use tracks: modal, baseten, openrouter
```

### ft-mistral — `competition/hero-20261213/submissions/ft-mistral/submission.yaml`

No change:

```yaml
partner_tracks: []
```

and section 6 stays `used: ""` with its existing comment ("Everything ran on Hugging Face Jobs,
one H200 per job, which is compute infrastructure rather than a listed partner track").

If the participant chooses Lovable for the writeup, add `lovable` to that submission's list and a
Lovable line to its Platforms used block (see §5).

### ft-hf package files that restate the old value (the lead must update these too)

- `submissions/ft-hf/open_questions.md:91–93` — the "Because `partner_tracks` is `[modal]`…"
  paragraph must name all three platforms and the 5.8 h figure (or drop hours).
- `submissions/ft-hf/ROOT_BRANCH_README.md:11` — `partner_tracks: [modal]`.
- `submissions/ft-hf/validation.md:120` — the validator output says "1 item(s)"; re-run the
  validator and regenerate, do not hand-edit.
- `hero-20261213/PUBLICATION_AUTHORIZATION.md:157–159` — add Baseten/OpenRouter to the writeup's
  platform list, and correct 6.5 → 5.8 H100-hours (or omit hours).
- `COMBINED_UNIFIED_EXPERIMENTS.md:452` — same 6.5 → 5.8 correction (or omit). It is the source
  of the other copies.
- Re-run `competition/hero-20261213/repro/validate_manifest.py` after the edits (the committed
  `repro/validation.json` and `repro/ft_hf_manifest_validation.json` are stale outputs).

## 8. Stale claims in the public code that would contradict the disclosure

`projects/thai_spatial/README.md` ships in the public export and currently claims platforms the
project did not use:

- line 13: "**Training:** most runs on Modal (B200); the hero run on NVIDIA Brev." — Modal was
  H100 only; the hero runs were Hugging Face Jobs H200; Brev never authenticated.
- line 348: "Most runs go to Modal (B200, datasets and checkpoints on a Modal Volume)" — same.
- line 363: "The hero Nemotron run runs on NVIDIA Brev" — Brev was unusable; the final entry is
  ft-hf Qwen, not Nemotron.
- line 531: "(Modal, Brev)" as image-tree hosts — Brev was never used.

Left as-is, a judge comparing the public code with the writeup's "Platforms used" sees a
contradiction (and the manifest rules say not to write unmeasured claims). Fix these lines in the
same scrub before the final push. (This is reported only — this branch does not edit
`projects/thai_spatial/README.md`.)

## 9. What the participant should know before the final commit

1. **Modal is supported and should stay claimed**, despite the hero report's "Modal unreachable"
   lines, which describe the later HF Jobs phase only (§3).
2. **The 6.5 H100-hours figure has no committed source.** The ledger gives 5.81 H100-hours /
   $24.91 exactly. Use 5.8 (or omit hours) and keep the manifest, the writeup and
   `PUBLICATION_AUTHORIZATION.md`/`COMBINED_UNIFIED_EXPERIMENTS.md` on the same figure.
3. **Baseten and OpenRouter are real, small, paid uses** (≈$0.30 and ≈$0.36 recorded) and the
   official instruction is to list every platform the project used, so disclose them in the
   writeup regardless; entering them as partner tracks is justified by the rule ("If real,
   baseten is justified"). Keep them scoped as VLM pilot/candidate work, not dataset generation.
4. **Nebius cannot be claimed.** There is no run, output, cost or key; it is config-only. The
   same goes for Firecrawl and White Circle.
5. **ft-mistral stays `[]`** unless the lead deliberately chooses the shared-list alternative
   (§6); the ft-hf entry carries the project's partner claims.
6. **Lovable is a live option for one extra best-use entry** if the writeup is published there
   instead of a Hugging Face Space (§5).
7. **Root `.secrets/` is untracked but not git-ignored.** `projects/thai_spatial/.gitignore`
   ignores `.secrets/` only for that subtree; the repo-root `.secrets/vlm.env` (placeholder
   value only) would be staged by a blanket `git add -A`. Remove it or add `/.secrets/` to the
   root `.gitignore` before the final commit. No secret is in any commit today.
8. **Do not edit the manifests in this branch.** The exact lines are in §7; the root and package
   ft-hf manifests must stay byte-identical, and the one-page `SUBMISSION.md` must change in the
   same commit.
