# Root branch handoff — ft-hf, final push plan

Prepared 2026-12-13 in worktree `.worktrees/final-hf` (private branch `final/hf`). The handed-in files are
`competition/submission.yaml` and `competition/SUBMISSION.md`; they are byte-identical to their copies in
this package directory and are what the organizers read from the public fork. Nothing has been pushed or
published from this branch. The public fork is the participant's; every item below is their decision.

## State of the prepared commit

- `competition/submission.yaml` — `track: ft-hf`, `base_commit: f46dfdbb0bd1217101ed308fd449485d0602d01e`
  (Halo 1.3.1, ancestor of this branch), `partner_tracks: [modal]`, result `0.44875 -> 0.59625`,
  `repeats: 3`, `seed: 0`; `run.command` is the short 40-row pipeline check with `run.minutes: 5`, and
  `finetune.eval_command` is the full 800-row three-seed result evaluation; `final_review: false`,
  `writeup: ""`, `finetune.post: ""`, `trajectories: []`. `agents` lists Claude Code and DeepSeek
  Harness; `builds_on` lists the Qwen base model, the public rendered dataset
  `Gal1leo2425/Thai-Spatial-3D` and Poly Haven.
- Validation: `competition/hero-20261213/repro/validate_manifest.py` against template
  `halo/competition` @ `b9da225f`, `--expected-release 1.3.1`, `--ancestor-ref final/hf` reports
  **0 errors, 0 warnings** for both `competition/submission.yaml` and this package's copy
  (outputs `/tmp/ft-hf-root-validation.json`, `/tmp/ft-hf-package-validation.json`).
- `competition/SUBMISSION.md` names `submission/ft-hf` as the branch of the public fork that holds the
  final code. That name must stay the one the final commit is pushed under.

## The `run.command` / `finetune.eval_command` split

The template gives the judges' rerun 30 minutes; the 88-minute three-repeat evaluation cannot fit it. The
two fields are split so each is true to its job:

- `run.command` = `LIMIT=40 REPEATS=1 BATCH_SIZE=8 …` — a short end-to-end pipeline check on the first 40
  rows of the frozen clean-validation document, one greedy pass per side (base and checkpoint), including
  both model downloads and the frozen-set rebuild. Measured on one H200: HF Jobs job
  `6b1ea25d83f78225c4a2a5b1`, 261 s running (265 s including scheduling), $0.36; `run.minutes` is 5. It
  prints per-side and paired values on 40 rows and is not the result measurement.
- `finetune.eval_command` = `LIMIT=800 REPEATS=3 SEEDS=0,1,2 BATCH_SIZE=32 …` — the result-producing
  evaluation the judges run on the base model and the checkpoint with 3 seeds. Measured: 5,231 s running
  (88 minutes) in one H200 job `6b1e701c83f78225c4a2675d`; the 0.44875 → 0.59625 pair and `repeats: 3`
  come from it.

The 40-row check also caught a real defect in the declared path: the eval config was passed to the project
evaluators relative to the checkout while they chdir into `projects/thai_spatial`, so the command failed at
native scoring. Fixed in commit `02b3f977`; the check then completed end to end. Re-run the short check
again after the final content edits if the reproduce path changes.

## What remains before the final push

1. **Public model.** Make `SmartWhatt/thai-spatial-4b-rl-combined` @ `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511`
   public; the model card must say it is for the White Circle Halo Competition (`model-card.md`).
2. **Public dataset and eval documents.** Make `SmartWhatt/thai-spatial-unified` @
   `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` public with the competition statement and per-row licence
   disclosure, and publish the `clean_combined_val` / `clean_combined_test` eval documents the reproduce
   command reads (`dataset-card.md`, `open_questions.md` #2, the licence audit under
   `competition/hero-20261213/diagnosis/license/`). The organizers cannot read a private Hub repository, so
   a private model or dataset is judged as missing.
3. **Writeup URL.** Publish the writeup on a HuggingFace Space or Lovable, open without signing in, with
   the method, results, reproduce commands, third-party materials, a "Platforms used" section naming Modal,
   and `Team lead: @smartwhatt`. Put its address in `writeup` in both manifest copies (root and package).
4. **X post URL.** Post about the work on X with a link to the writeup; put the post address in
   `finetune.post` in both manifest copies. Required for a post-training track.
5. **`final_review: true`.** Set it only in the one commit that is handed in, after items 1–4 exist.
   With it set, the writeup address and the X post address are mandatory and the validator enforces both.
6. **Public fork.** `https://github.com/smartwhatt/halo` exists, is PUBLIC and a direct fork of
   `whitecircle/halo`. Confirm the `halo-competition` GitHub App is installed on it (and on the private
   copy under "Only select repositories").
7. **Optional trajectories.** `trajectories` is empty. To enter a trajectory-judged track, export only this
   submission's sessions, scan for secrets (`trufflehog filesystem ./trajectories`), redact, compress,
   upload the archive to a public HuggingFace repository and list its `https://huggingface.co/` address.
8. **Refresh the provisional status sentences at the same time.** Today `notes` says publication, the
   writeup, the X post and the trajectory archive are pending, and `limitations` says the data/model/eval
   documents are private. Both are true now and stale once steps 1–4 are done; update them in the final
   commit so the manifest describes the released state.
9. **Confirm the disclosures.** `builds_on` (Qwen/Qwen3.5-4B, the public rendered dataset
   `Gal1leo2425/Thai-Spatial-3D` @ `c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4`, Poly Haven) and `agents`
   (Claude Code, DeepSeek Harness) are a compliance disclosure; the participant must confirm or extend them.

## Commit and branch plan — the public tree is a scrubbed export, not the private branch

The official rules compare the code in the public fork with the competition App's logs of the private repo
and flag a mismatch, so the public tree has to exist as a commit in the private repo as well. The private
branch that holds this work (`final/hf`) carries the full private history and the internal evidence; it
must **never** be pushed to the public fork. Instead the public tree is a scrubbed export, committed once
on top of `base_commit` and pushed under the same name to both remotes. `submission/ft-hf` is the
delivery name `SUBMISSION.md` prints; it must point at the export commit and never at `final/hf`. No local
branch is kept under that name while this branch is still unscrubbed.

1. **Finish the content on `final/hf`** (items 1–5 above): fill `writeup` and `finetune.post`, set
   `final_review: true`, refresh items 8–9; mirror the manifest to this package directory and the same
   edits into `competition/SUBMISSION.md` (it must hold no number the manifest does not hold), then re-run
   the validation command with `--ancestor-ref final/hf`; require 0 errors and 0 warnings. The resulting
   commit `C` — the tip of `final/hf` after that edit — is the source of the public tree. The hash moves
   with each final edit, so always build the export from the branch tip, not from a pinned hash.

2. **Build and verify the scrubbed export from `C`.** The scrub tool is stdlib-only, reads one git ref,
   excludes `competition/hero-20261213/diagnosis/` and private dataset media by default, and rewrites
   private host paths:

   ```bash
   python competition/hero-20261213/diagnosis/license/public_export_scrub.py \
       --mode export --ref final/hf --out /tmp/halo-public-export
   python competition/hero-20261213/diagnosis/license/public_export_scrub.py \
       --mode verify --out /tmp/halo-public-export
   ```

   `verify` must report PASS (no residual private path, credential, oversized file or private image).
   Then confirm the export carries what the submission needs and omits the internal material:

   ```bash
   test -f /tmp/halo-public-export/competition/submission.yaml
   test -f /tmp/halo-public-export/competition/SUBMISSION.md
   test -d /tmp/halo-public-export/competition/hero-20261213/repro   # reproduce.sh dependency
   test ! -e /tmp/halo-public-export/competition/hero-20261213/diagnosis
   ```

   The export rewrites private paths to `${HALO_DATA_ROOT}` / `${HOME}` in place (the generated checklist
   lists every rewritten file). Review the executable ones before committing, especially
   `competition/hero-20261213/submissions/ft-hf/training-runtime.yaml` (`finetune.recipe`): it is the one
   that matters for the manifest, so repoint its `dataset` and `output_dir` to a portable value if the
   participant wants the recipe runnable from the public tree.

   **Do not commit the export's generated `EXPORT_MANIFEST.json` / `PORTABLE_EXPORT_CHECKLIST.md`:** the
   manifest records the absolute private checkout path in `source.repo_root`, and `--mode verify`
   deliberately skips generated files. Delete both from the export tree and keep them as the private
   record (e.g. with the handoff), or sanitise them.

3. **Commit the export on a branch based on `base_commit`** — not on the private history — and push that
   one commit to both remotes under `submission/ft-hf`:

   ```bash
   # a throwaway worktree at the official base commit
   git worktree add --detach /tmp/halo-export-work f46dfdbb0bd1217101ed308fd449485d0602d01e
   rm /tmp/halo-public-export/EXPORT_MANIFEST.json /tmp/halo-public-export/PORTABLE_EXPORT_CHECKLIST.md
   # replace the base tree with the scrubbed export; rsync leaves the worktree's .git alone
   rsync -a --delete --exclude .git /tmp/halo-public-export/ /tmp/halo-export-work/
   git -C /tmp/halo-export-work add -A
   git -C /tmp/halo-export-work commit -m "Submit ft-hf: offline image GRPO on Qwen3.5-4B for Thai spatial reasoning"
   git -C /tmp/halo-export-work log --format='%H parent %P' -1   # parent must be f46dfdbb
   # validate the committed public tree itself
   ( cd /tmp/halo-export-work && UV_CACHE_DIR=/tmp/uv-cache uv run --no-project --with pyyaml python \
       competition/hero-20261213/repro/validate_manifest.py --git-repo . \
       --template-ref halo/competition --ancestor-ref HEAD --expected-release 1.3.1 \
       --official-base f46dfdbb0bd1217101ed308fd449485d0602d01e \
       --candidate "ft-hf::file::competition/submission.yaml" --output /tmp/ft-hf-export-validation.json )
   # push the SAME commit to the private copy (so the App logs it) and to the public fork
   git -C /tmp/halo-export-work push origin HEAD:refs/heads/submission/ft-hf
   git -C /tmp/halo-export-work push public HEAD:refs/heads/submission/ft-hf
   git ls-remote origin refs/heads/submission/ft-hf
   git ls-remote public refs/heads/submission/ft-hf   # both must print the same 40-hex commit
   git worktree remove --force /tmp/halo-export-work
   ```

   Push the private copy first: the App attaches the time it first sees the commit, and the public fork
   must hold that same commit. Do not push `final/hf` or any unscrubbed branch to `public`.

4. Push nothing after the cutoff: 2026-12-13 23:59 PT = 2026-12-14 07:59 UTC = 2026-12-14 14:59 ICT, on
   GitHub or HuggingFace. The App records the first time it sees a commit, so do not leave the push to the
   last minutes.

If anything changes after step 3 (an amended final commit, a fixed field, a publication correction),
rebuild the export from the new tip and push the new commit to both remotes again; the judged commit is
the last one on `submission/ft-hf`, and it must be the same commit in the private repo's App log and in
the public fork.

## The flow was dry-run on 2026-12-13

Before the final fields existed, the flow above was executed from the prepared revision without pushing
anything: the export wrote 3,950 files (62.2 MB), `--mode verify` printed PASS, the tree carried
`competition/submission.yaml`, `competition/SUBMISSION.md` and `competition/hero-20261213/repro/` and no
`competition/hero-20261213/diagnosis/`, and a commit built on `f46dfdbb` from it (parent `f46dfdbb`, 598
files changed against the base, 9.9 MiB of changed files) validated with **0 errors and 0 warnings**
(`/tmp/ft-hf-export-validation.json`). Those counts are the expected shape of the export; rebuild it after
the final fields are filled rather than reusing a stale `/tmp` directory.
