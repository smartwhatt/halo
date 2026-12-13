# Final readiness — 2026-12-13

Official requirements checklist: `hero-20261213/OFFICIAL_REQUIREMENTS.md`.
Writeup handoff: `writeup-handoff/` (built by the handoff workstream).

## Deadline and mechanism

- Cutoff: **2026-12-13 23:59 PT = 2026-12-14 07:59 UTC = 2026-12-14 14:59 ICT**.
- Submission is the final code in the **public fork**, with `competition/submission.yaml`
  and `competition/SUBMISSION.md` filled and `final_review: true` on the judged commit.
- The writeup must be public on a Hugging Face Space or Lovable, open without sign-in.
- The model and datasets must be public. A post-training track also needs an X post with a
  link to the writeup.
- No commits after the cutoff count, on GitHub or Hugging Face.

## Submission candidates

| Track | Eligibility | Selected checkpoint | Verified result | Package | Manifest | Blocker |
| --- | --- | --- | --- | --- | --- | --- |
| ft-hf | Eligible. Halo 1.3.1, official base `f46dfdbb` | `SmartWhatt/thai-spatial-4b-rl-combined` @ `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511` | Combined paired harness 0.44875 → 0.59625, +0.1475, 142/24, p≈1.1e-19; 3 seeds byte-identical; native 0.4675 → 0.615 | `hero-20261213/submissions/ft-hf/` | 0 errors, 0 warnings | Public model+dataset; Space URL; X URL; `final_review`; public fork |
| ft-mistral | Eligible, but a negative-result entry is unlikely to place | Drift adapter `thai-spatial-ministral-drift` @ `a39d3aae`; recovery evidence only @ `7c82d547` | One combined H200 job, exact 200-row diagnostic manifest (`selection_sha256 556f38ae…`), 3 passes/side seeds 0,1,2: strict **0.4400 → 0.2567**, semantic 0.4600 → 0.4367, real strict 0.490 → 0.163; genuine independent passes | `hero-20261213/submissions/ft-mistral/` | 0 errors, 0 warnings | Public model repos; Space/X; `final_review`; branch push |
| ft-gemma | Eligible, but null | None | Best checkpoint ties base; 800-row +0.00125, p=1.0 | No package | — | Closed as a standalone candidate; findings go to the writeup |
| ft-meta | Closed | Muse ckpt-134 | +0.020, p=0.42; Thai 0.06 | No package | — | Findings only |
| ft-nemotron, ft-inkling | Infeasible | None | No image path in H200 memory | No package | — | Findings only |

**ft-hf prepared revision:** `final/hf` at `66333f59`, root
`competition/submission.yaml` and `competition/SUBMISSION.md` byte-identical to the package,
validated **0 errors / 0 warnings** against the official template `b9da225f` with
`--official-base f46dfdbb…`. `final_review: false`, `writeup: ""`, `finetune.post: ""`,
`trajectories: []` are the four participant-controlled fields.

**Rerun budget:** `run.command` is the short end-to-end check (`LIMIT=40 REPEATS=1
BATCH_SIZE=8`), measured at **261 s / 5 minutes** on one H200 (job `6b1ea25d…`, $0.36,
both model downloads and the frozen-set rebuild included). `finetune.eval_command` is the
full `LIMIT=800 REPEATS=3 SEEDS=0,1,2` measurement (5,231 s / 88 minutes); the result block
comes from that job. The short run also exposed and fixed a real path defect: a relative
`CONFIG` is now resolved against the checkout root, so the judges' rerun of
`finetune.eval_command` works.

**ft-hf public delivery:** a **scrubbed** commit whose parent is `f46dfdbb`, pushed as
`submission/ft-hf` to the private repo first (so the App logs it) and then to the public fork.
The same commit must be on both, or the organizers flag a mismatch. The dry run produced
3,950 files / 62.2 MB, `--mode verify` PASS, 23 internal-review files excluded, 598 files
changed against the base, 9.9 MiB of changes, no file over 10 MB, and no residual
`${HALO_DATA_ROOT}` or `/Users/…` path. The export includes the root manifest, `SUBMISSION.md` and
`competition/hero-20261213/repro/`; it excludes `diagnosis/`. **Clean-export verification:** the
declared `run.command` ran from the scrubbed tree (not the private checkout) in job `6b1eaa52…`:
264 s, $0.375, base 0.525 → checkpoint 0.700 strict on 40 rows (7 trained-only / 0 base-only,
McNemar 5.14), matching the private-checkout run exactly. No export-rule fix was needed.

**ft-mistral package:** prepared tip `final/mistral` @ `15a693b1`; its root
`competition/submission.yaml` is the ft-mistral manifest, and the package copy is at
`competition/hero-20261213/submissions/ft-mistral/`. Both validate **0 errors / 0 warnings**
against the official template. The primary artifact is the round-1 drift adapter (the diagnosis is the
contribution); the recovery arm is evidence only because no checkpoint passed the pre-registered
selection bar and the driver never persisted an adapter, so no recovery weights exist. The short
`run.command` was measured at 6.4 minutes (`run.minutes: 7`); `finetune.eval_command` is the full
3×200 repeat. Delivery branch: `submission/ft-mistral`, same scrubbed-commit rule as ft-hf. The
package states plainly that the entry is eligible but unlikely to place.

## Publication authorization (one request)

The exact list with revisions and licences is
`hero-20261213/PUBLICATION_AUTHORIZATION.md` (workstream). At minimum it covers:

1. Model `SmartWhatt/thai-spatial-4b-rl-combined` @ `cd93beb6` → public, Apache-2.0
   (base Qwen3.5-4B), card updated with the competition statement and the repeated result.
2. Dataset `SmartWhatt/thai-spatial-unified` @ `6c696f3c` (tag `v1.1.0`) → public under the
   per-row licences: CC0 50,403 + public domain 100 + CC BY 10,705 + CC BY-SA 4,635,
   rendition notice, version-specific SA notices, separate collection licence, fixes D1–D3.
3. Optional: `SmartWhatt/thai-spatial-qwen-hero` @ `234ea218` (the non-significant
   continuation) if the writeup cites it.
4. If the ft-mistral entry proceeds: the two private Ministral adapter repos.
5. Public code fork branch `submission/ft-hf` (and `submission/ft-mistral` if approved).
6. The Space and the X post.

No public change is made until the participant approves this list.

## Teammate handoff

**READY.** Location: `competition/writeup-handoff/` — 33 files, 776 KB, committed and
self-verifying (`python3 competition/writeup-handoff/verify_results.py` → PASS, 121 checks).
Contents:

- `HANDOFF.md` — 10 sections, ~3 pages.
- `VERIFIED_CLAIMS.md` — claims with support, contract, n, evidence, caveat and class
  (strong / preliminary / negative / hypothesis / do-not-claim), plus "Base values are not
  interchangeable" and "Numbers I could not verify".
- `results.json` / `results.csv` — 22 records, contracts C1–C11 separated, evidence paths.
- `figures/` — a–g, SVG + PNG + `captions.md` + `generate_figures.py`.
- `examples/` — six qualitative examples copied from stored artifacts.
- `space_requirements.md` — official rules, ready "Platforms used" block, static/Gradio
  no-GPU Space recommendation, what to send back.
- `references.md`, `artifact_links.md`.

The teammate needs to:

1. Create a public Hugging Face Space (static or lightweight Gradio; no GPU inference).
2. Use `HANDOFF.md` for the narrative and `VERIFIED_CLAIMS.md` for what may and may not be
   claimed.
3. Render tables/figures from `results.json`/`results.csv` and `figures/`.
4. Cover the official sections: what and why, method, results, reproduce, third-party
   materials with versions, team lead `@smartwhatt`, and **Platforms used**.
5. Send back the Space URL (for `writeup`) and, after the X post, the post URL (for
   `finetune.post`).

## Publication and code package

- `hero-20261213/PUBLICATION_AUTHORIZATION.md` — the consolidated request: exact repos,
  revisions, licences, visibility changes and approval lines (model, dataset, optional hero
  and negative-entry repos, code fork, Space, X post).
- `hero-20261213/PUBLIC_CODE_PLAN.md` — the scrubbed export and the same-commit push to
  private and public; latest run 3,953 files / 62.3 MB, PASS; delete the generated
  `EXPORT_MANIFEST.json` before committing the export.
- `hero-20261213/REPRODUCIBILITY_STATUS.md` — what is verified and what still needs a
  participant decision.
- `hero-20261213/diagnosis/license/DATASET_CARD_UPDATE.md` — the dataset card sections,
  licence structure and Option A instruction.
- `hero-20261213/submissions/ft-hf/model-card-public.md` — public-ready model card.

## Manual actions, in order

1. Approve the publication list.
2. Make the model A1 and dataset A2 public at the named revisions; install the corrected
   cards; verify anonymous access. If the ft-mistral entry proceeds, make M1 public the same
   way.
3. Build the scrubbed `submission/ft-hf` commit from `final/hf` @ `66333f59` (parent
   `f46dfdbb`, delete the generated `EXPORT_MANIFEST.json`), and push the **same commit** to
   the private repo first (App logs it) and then to the public fork. Repeat for
   `submission/ft-mistral` from `final/mistral` @ `15a693b1` if approved.
4. Create the Space from `writeup-handoff/`; send its URL.
5. Put the Space URL in `writeup`; post on X and put the URL in `finetune.post`. The same
   Space can serve both branches; fill each branch's manifest.
6. Set `final_review: true` in each judged commit; run the final manifest validator; push
   the same commit to the private repo and the public fork before the cutoff.
7. The clean-export `run.command` check is done (job `6b1eaa52…`). After publication, verify
   anonymous access and, if time permits, run the same command from a clean clone against the
   public artifacts.

## Official links

- How to submit: <https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8>
- Competition Terms: <https://whitecircle.com/halo/competition/terms.md>
- Competition page (Markdown): <https://whitecircle.md/halo/competition>
- Halo repository: <https://github.com/whitecircle/halo> (branch `competition`)
- Official base commit: `f46dfdbb0bd1217101ed308fd449485d0602d01e` (Halo 1.3.1, ancestor of
  the current official tip `b9da225f`; no rule file changed between them)
- Public fork: <https://github.com/smartwhatt/halo>

## Remaining risks

- The ft-hf repeat evaluation was measured with the in-image transformers stack; the
  canonical Modal single run is 1.9 points higher on the checkpoint. The manifest reports the
  repeated stack and keeps the Modal run in `notes`.
- The 800-row result has 3 deterministic passes, not 3 independent random seeds; greedy
  decoding makes the seeds inert.
- The training seed is not recorded.
- The real-image references are automated verifier accepts, not human ground truth.
- The dataset release depends on the participant's approval and the CC BY-SA decision.
