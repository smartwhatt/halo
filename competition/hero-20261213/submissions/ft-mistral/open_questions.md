# ft-mistral package — open questions, risks and the decisions behind it

Prepared 2026-12-13. This package reports a **negative result**: the round-1 Halo image
offline-GRPO run makes the model worse on its own fixed evaluation contract, and the submission's
contribution is the diagnosis. Nothing here is published; every model/dataset repository is private
until the participant says otherwise.

## 1. Is a negative-result ft-mistral entry permitted? Finding and risk

**Finding: eligible, not disqualified.** The official texts read on 2026-12-13 (Notion "How to
submit", saved as `competition/hero-20261213/OFFICIAL_NOTION_TEXT.txt`; the `competition` branch's
`README.md`/`AGENTS.md`/`submission.yaml`; `OFFICIAL_REQUIREMENTS.md`):

- The track description says a post-training submission should post-train a model "so it gets better
  at something useful", and the judges rank results ("Results: before/after numbers, the benchmarks
  you chose and why"). A negative result does not satisfy that *aim*.
- The explicit disqualifier list (`AGENTS.md`, "What disqualifies a submission") names prompt
  injection, passing off someone else's work, private code from another team, a benchmark loophole,
  a not-real/cherry-picked/unmeasured number, and work that does not run on Halo. A measured negative
  result is none of these.
- The manifest asks for the measured base and trained numbers and at least 3 repeats per side; it
  does not require the trained number to be higher. `OFFICIAL_REQUIREMENTS.md` reaches the same
  reading in its "Negative-result eligibility" section.

**Risk.** It is eligible but unlikely to place: a judging pass that ranks submissions on the track's
stated aim may score it low for not improving the model. A second risk is a reviewer reading
"diagnosis" as an excuse for a failed run. The package therefore (a) leads with the negative pair in
both the manifest and `SUBMISSION.md`, (b) states the mitigation arm's null result as well, and
(c) never claims either adapter beats its base. The participant explicitly authorized preparing the
package on that reading; they have not authorized publishing it.

## 2. Primary checkpoint choice

The **primary artifact is the round-1 regression adapter** (`SmartWhatt/thai-spatial-ministral-drift`,
the 304-step LoRA that produced the output-contract drift), not the recovery arm. Reason: the
submission's contribution is the diagnosis, and that adapter is the object the diagnosis is about —
its answer-block drift is the measurable, reproducible finding. The **recovery arm**
(`SmartWhatt/thai-spatial-ministral-recovery`, LR 2e-7 + KL 0.02, checkpoints every 30 steps) is
preserved and referenced as mitigation: it shows the conservative recipe prevents the drift. Neither
checkpoint beats the base; the manifest never says otherwise.

## 3. The recovery adapter weights are not available (disclosure)

The recovery instruction asked to preserve the recovery adapter (ckpt-30/120) as mitigation.
**The weights cannot be preserved: no recovery checkpoint reached the pre-registered selection bar
(the earliest checkpoint not below the base on the 60-row clean selection), so the recovery driver
stopped by design and only uploaded its config, per-checkpoint predictions and metrics — never a
chosen adapter.** The checkpoint files were container-local and are gone. The
`SmartWhatt/thai-spatial-ministral-recovery` repository therefore holds the recovery evidence, with a
card that says so explicitly, and `ancestry.json` records why. Recovering the weights would require
re-running the recovery training, which this finalization pass was not allowed to do (no training).

## 4. Publication steps that belong to the participant

Nothing in this package is public. Before the judged commit, the participant must:

1. Make the model repositories public: `SmartWhatt/thai-spatial-ministral-drift` (the measured
   checkpoint) and, if they want the mitigation visible, `SmartWhatt/thai-spatial-ministral-recovery`.
   Make the dataset repository public: `SmartWhatt/thai-spatial-unified` @ `6c696f3c`. The organizers
   cannot read private Hub repositories, and a private model or dataset is judged as missing.
2. Publish the writeup on a HuggingFace Space or Lovable (open without sign-in) and put its address in
   `writeup`.
3. Post on X with a link to the writeup and put the post's address in `finetune.post` (required on a
   post-training track).
4. Confirm or correct the `agents` roster (the prepared list names Claude Code and DeepSeek Harness;
   `AGENTS.md` asks the participant, not the agent, to state who worked on it).
5. Set `final_review: true` in the one commit that is handed in.

## 5. The branch and the two pushes (lead action)

The manifest has **no branch field**. The branch is named only in `competition/SUBMISSION.md`:
`submission/ft-mistral`. The lead must:

- push the **same commit** to the private repository (the `halo-competition` App logs every pushed
  branch about every 30 minutes and settles timing questions from those logs), and
- push that same commit to the **public fork**, on branch `submission/ft-mistral`, before the cutoff
  (2026-12-13 23:59 PT = 2026-12-14 14:59 ICT), and
- make sure the branch name in `competition/SUBMISSION.md` matches the branch actually pushed. A
  mismatch means the judged commit is not the one described.

This worktree's `competition/submission.yaml` and `competition/SUBMISSION.md` are the root copies for
that branch. The prepared commit keeps `final_review: false`; the judged commit sets it true after the
writeup and X post exist.

## 6. Eval data and the dataset

The fixed 200-row contract is committed at
`competition/hero-20261213/submissions/ft-mistral/eval_manifest.json` (1.0 MB, under the 10 MB file
limit) with `selection_sha256 556f38ae...`; its rows are the val split of the pinned dataset release.
The reproduce command downloads the dataset release itself, so the dataset must be public at
submission. The manifest was frozen by the diagnosis job and the repeat driver hard-fails if the
selection hash differs — a rebuild after a dataset change cannot silently move the contract.

## 7. Known gaps and budget

- The 3-pass, 3-seed repeat is a real repeated generation: three independent passes per side, one
  H200 job. Greedy decoding makes the passes expected to agree; the package records each pass's
  completion hash and reports whether they actually did, instead of pretending the seeds branch.
  This matches the organizers' rule (3 passes per side) without inventing variance.
- Total ft-mistral spend including this finalization evaluation is recorded in `validation.md`
  (track cap $35; earlier spend: $7.20 on the round-1 hero jobs and $3.69 on the diagnosis + recovery jobs).
- No Halo source file is changed by this track; the diff is `projects/thai_spatial/` and the package
  files only.
