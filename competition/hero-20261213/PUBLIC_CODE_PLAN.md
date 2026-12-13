# Public code plan — branch, export and push procedure

**Status: nothing has been pushed to the public fork. The delivery branch is not final yet.** This file
is the reproducible procedure and the record of the scrub verification. The push itself is the
participant's (or their delegate's) action; see `PUBLICATION_AUTHORIZATION.md` §4 for the exact approval
line.

- Public fork: <https://github.com/smartwhatt/halo> — verified **PUBLIC**, `isFork: true`, parent
  `whitecircle/halo`, default branch `main` (checked with `gh repo view` on 2026-12-13).
- Delivery branch: **`submission/ft-hf`** — the name `competition/SUBMISSION.md` already carries.
- Private delivery branch today: `submission/ft-hf` @
  `98e983197c8f4d9c2c99c13db5f05ac28aab0043` = `final/publish` @ `08546c00` + the root
  `competition/submission.yaml` / `competition/SUBMISSION.md` commit (root files validated 0 errors /
  0 warnings). It is **not** the pushed artifact: it still carries private host paths and
  `final_review: false`.
- Public branch base: **`f46dfdbb0bd1217101ed308fd449485d0602d01e`** — Halo 1.3.1 on
  `whitecircle/halo`'s `competition` branch, the manifest's `base_commit`. It is not in the fork yet;
  the procedure fetches it from `whitecircle/halo`, so `base_commit` is an ancestor of the public
  branch.
- Artifact: **one scrubbed commit** whose parent is `f46dfdbb…` and whose tree is the scrub export of the
  finalized delivery branch. **The same commit SHA is pushed to both remotes** — to the private copy
  (`origin`, so the `halo-competition` App logs it) and to the public fork (`public`), both as
  `refs/heads/submission/ft-hf`. This is required: the organizers compare the public fork's code with
  their logs of the private repository and flag a mismatch, so the scrubbed tree must exist as a pushed
  commit of the private repository too.
- The exact SHAs are created at push time and recorded with `git ls-remote`. The preparation dry run
  built this candidate from the `final/publish` tree: `6f0dd00316c7cc5320d32cf8f2754cd13e5c0a79`
  (3,949 entries, 597 files changed vs base, 10.33 MB changed, `base_commit` an ancestor, 0 deletions).
  It is superseded by the commit created at push time, which carries the finalized root files.

## 1. Build the export

Run from the private checkout after the delivery branch is final (`final_review: true`, `writeup` and
`finetune.post` URLs set, `competition/SUBMISSION.md` naming `submission/ft-hf`). The export is taken
**from the delivery branch ref**, not from whatever branch the checkout is on. The scrub tool is
internal — it lives under `diagnosis/` and is **not** part of the public tree.

```bash
cd /path/to/halo-private
git fetch origin submission/ft-hf
git rev-parse origin/submission/ft-hf          # the private delivery commit (the export source)

python competition/hero-20261213/diagnosis/license/public_export_scrub.py \
    --mode export --repo . --ref origin/submission/ft-hf --out /tmp/halo-public-export-final
python competition/hero-20261213/diagnosis/license/public_export_scrub.py \
    --mode verify --out /tmp/halo-public-export-final
```

The tool reads one git ref (`git archive`, tracked files only), classifies every file and writes the
portable tree to `/tmp/halo-public-export-final`. It never writes into the checkout and never pushes.

Measured on the current delivery tip `98e98319` (2026-12-13): 3,973 tracked entries / 63,453,727 bytes;
**3,950 exported**; 23 excluded; **610 private-host-path occurrences rewritten in 49 files** (607 data-mount
paths, 3 macOS user-home paths, plus the Windows form); 1 detector-pattern literal split; 1 fake-PEM literal split;
33 allowlisted test fixtures; **0 blocking credentials**; 60 public documentation images; 2 allowed
symlinks; `--mode verify` → **PASS** (3,950 files, 2 symlinks). The final commit adds the four public
documents of this publication package (this file, `PUBLICATION_AUTHORIZATION.md`,
`REPRODUCIBILITY_STATUS.md`, `submissions/ft-hf/model-card-public.md`) and the one internal
`diagnosis/license/DATASET_CARD_UPDATE.md`; re-read `EXPORT_MANIFEST.json` counts on the final run and
require `verify` PASS before pushing. Measured again on the committed publication package (the `final/publish` tip that carries the four
documents, ready to be carried onto the delivery branch): 3,977 tracked entries → **3,953 exported** (sizes in the run's `EXPORT_MANIFEST.json`); 24 internal
files excluded; 608 rewrites in 48 files; 0 blocking; `--mode verify` PASS.

**Required presences and absence — checked on the delivery export:**

| Requirement | Check |
| --- | --- |
| Root `competition/submission.yaml` (filled, `final_review: true` at delivery) | `test -f competition/submission.yaml`; `grep -q 'final_review: true' competition/submission.yaml` |
| Root `competition/SUBMISSION.md` (one page, names the branch) | `test -f competition/SUBMISSION.md`; `grep -q 'submission/ft-hf' competition/SUBMISSION.md` |
| The reproduce tooling the declared `run.command` drives | `ls competition/hero-20261213/repro/{fetch_inputs,build_clean_val,repeat_job,repro_common,smoke_job}.py` and `ls competition/hero-20261213/submissions/ft-hf/reproduce.sh` |
| The evaluators and prompt config | `ls projects/thai_spatial/scripts/{evaluate,evaluate_combined}.py projects/thai_spatial/configs/eval/combined.yaml` |
| Internal diagnosis material is **absent** | `test ! -e competition/hero-20261213/diagnosis` |

**Do not copy `EXPORT_MANIFEST.json` or `PORTABLE_EXPORT_CHECKLIST.md` into the public tree.**
`EXPORT_MANIFEST.json` records `source.repo_root` as the private checkout's absolute host path, and
`verify` skips both generated files when scanning. Run `verify` **before** deleting them: it reads
`EXPORT_MANIFEST.json` to know which outputs are generated. Keep both under `/tmp` (they are the
team's scrub evidence). Order: export, verify, delete the two generated files, commit the tree:

```bash
rm -f /tmp/halo-public-export-final/EXPORT_MANIFEST.json \
      /tmp/halo-public-export-final/PORTABLE_EXPORT_CHECKLIST.md
```

## 2. What the export excludes

| Excluded by the scrub | Why |
| --- | --- |
| `competition/hero-20261213/diagnosis/` (23 files) | internal review material: repeat-eval evidence, the licence audit and this procedure, GRPO exposure, parity and PRV audits — they quote private paths and internal reasoning; the licence audit says do not push the private branch as-is |
| `.env`, `.env.*` (except `.env.example`), key/certificate files (`.pem`, `.key`, …), `.secrets/`, `trajectories/` | secrets and agent sessions |
| dataset/checkpoint containers (`.parquet`, `.safetensors`, `.pt`, `.zip`, `.tar`, `.log`, …) and images outside `agent-docs/assets/`, `human-docs/assets/`, `competition/figures/`, `logo.png` | private data, checkpoints and logs; the competition bans large files and the dataset lives on the Hub, not in git |
| files over 10 MiB | the App's copy drops them; none is tracked at this HEAD |
| caches (`__pycache__`, `.pytest_cache`, `.ruff_cache`, …) and symlinks outside `.claude/skills` / `.agents/skills` | noise and rule violations; the two allowed skill symlinks are kept |

The competition limits are satisfied: 0 files over 10 MB, 0 tracked private images, 0 blocking secrets,
changed files vs `base_commit` total **10.33 MB** (597 files at the preparation tree), well under 100 MB;
no deletions and no renames vs `base_commit`.

## 3. Portable path rewrites in the export

| Rule | Rewrite | Occurrences (delivery tip `98e98319`) |
| --- | --- | ---: |
| `halo-mount-path` | the team's private data mount → `${HALO_DATA_ROOT}` | 607 |
| `macos-user-home` | a macOS user home → `${HOME}` | 3 |
| `windows-user-home` | a Windows user home → `${HOME}` | 0 |
| detector literal | the `PRIVATE_MOUNT` pattern is split into two adjacent literals (same Python value, no literal path in source) | 1 |
| fake PEM | the test fixture's inline `BEGIN/END … PRIVATE KEY` header is split into adjacent string literals (same value; the test's assertion unchanged) | 1 |

The list of the rewritten files is in the generated checklist (`PORTABLE_EXPORT_CHECKLIST.md`) and in
`EXPORT_MANIFEST.json → rewritten_content`. The ones that matter to a rerun:

| File | What it became | Required follow-up |
| --- | --- | --- |
| `competition/hero-20261213/submissions/ft-hf/training-runtime.yaml` | `dataset:` and `output_dir:` read `${HALO_DATA_ROOT}/...` | repoint both at a local download before retraining; Halo does not override container fields on the CLI |
| `competition/handoff/**`, `competition/*.md` | provenance paths read `${HALO_DATA_ROOT}` | documentation only; nothing executes them |
| `projects/thai_spatial/scripts/*modal*.py`, `*publish*.py` | Modal volume paths read `${HALO_DATA_ROOT}` | only needed if the participant re-runs the Modal pipeline |
| `projects/thai_spatial/tests/*` | test docstrings/fixtures read `${HOME}` / `${HALO_DATA_ROOT}` | `pytest -q projects/thai_spatial/tests` after the rewrite |
| `human-docs/modal.md`, `human-docs/daytona.md` | examples read `${HALO_DATA_ROOT}` | docs only |
| `competition/hero-20261213/repro/secret_scan.py` | detector pattern split; no literal path | none — the detector still matches |

**The competition reproduce path is not touched by the rewrites**: `reproduce.sh`, `fetch_inputs.py`,
`build_clean_val.py`, `repeat_job.py`, `smoke_job.py`, `repro_common.py`, `evaluate_clean.py`,
`projects/thai_spatial/scripts/{evaluate,evaluate_combined}.py` and
`projects/thai_spatial/configs/eval/combined.yaml` are byte-identical between the private tree and the
export (checked by sha256). Everything they read comes from the Hub or `$WORK`.

Two stale comments in the reproduce tooling are **not** fixed by the scrub and are worth fixing in the
delivery branch before the export if their owners agree (cosmetic, no behaviour change):

- `competition/hero-20261213/submissions/ft-hf/reproduce.sh` header says "STATUS: not yet executed on a
  GPU host … fill [run.minutes] from the first measured run" while `submission.yaml` reports the measured
  88 minutes — the header is stale since the repeat job `6b1e701c83f78225c4a2675d`.
- `competition/hero-20261213/repro/fetch_inputs.py` docstring says "Both repositories are private; the job
  supplies `HF_TOKEN`" and mentions "40 rows"; after publication the code is token-free and fetches the
  pinned public repos (13 image shards for the full 800-row run).

## 4. Create the scrubbed commit and push the same commit to both repos

Work in a scratch clone of the **private** repository (it has `f46dfdbb` and both remotes); never push
the private work branch (`final/publish`) itself to the fork, and never push a commit whose ancestors
carry private host paths or `diagnosis/`.

```bash
# 1. scratch clone of the private copy with its remotes
rm -rf /tmp/delivery && git clone https://github.com/smartwhatt/halo-private.git /tmp/delivery
cd /tmp/delivery
git remote add public https://github.com/smartwhatt/halo.git
git fetch origin submission/ft-hf
git fetch public
git cat-file -e f46dfdbb0bd1217101ed308fd449485d0602d01e^{commit}   # base_commit exists

# 2. branch from the official base, lay the export tree on top, commit once
git checkout -B submission/ft-hf f46dfdbb0bd1217101ed308fd449485d0602d01e
git rm -rq .
rsync -a --delete --exclude .git /tmp/halo-public-export-final/ ./
PRIVATE_DELIVERY_SHA=$(git -C /path/to/halo-private rev-parse origin/submission/ft-hf)
git add -A
git commit -m "Competition submission: Thai spatial reasoning on Qwen3.5-4B (scrubbed export)" \
  -m "White Circle Halo Competition, ft-hf track. base_commit f46dfdbb0bd1217101ed308fd449485d0602d01e.
Delivery source: ${PRIVATE_DELIVERY_SHA} (private branch submission/ft-hf).
Tree = the scrub export of that branch: competition/hero-20261213/diagnosis/ is omitted (internal),
610 private absolute paths in 49 files are rewritten to \${HALO_DATA_ROOT}/\${HOME}, and two detector
literals are split with identical runtime values. See competition/hero-20261213/PUBLIC_CODE_PLAN.md."
SUBMISSION_SHA=$(git rev-parse HEAD)
echo "submission commit: $SUBMISSION_SHA"

# 3. checks before any push (all must hold)
git merge-base --is-ancestor f46dfdbb0bd1217101ed308fd449485d0602d01e HEAD && echo "base_commit is an ancestor"
git diff --diff-filter=D --name-only f46dfdbb HEAD | wc -l          # expect 0
git ls-files | wc -l                                                 # expect ~3,953
grep -q 'final_review: true' competition/submission.yaml             # delivery state only
grep -q 'submission/ft-hf' competition/SUBMISSION.md                # branch line filled
grep -q 'writeup: "https://' competition/submission.yaml            # Space URL filled
grep -q 'post: "https://' competition/submission.yaml               # X post URL filled
test -d competition/hero-20261213/repro && test ! -e competition/hero-20261213/diagnosis
bash -n competition/hero-20261213/submissions/ft-hf/reproduce.sh && echo "reproduce.sh syntax ok"
git grep -lE '/mnt/hal[o]|/Users/[A-Za-z0-9._-]{2,}' HEAD -- . || echo "no private path in the tree"
# the [o] keeps this command from matching its own text; the scrub's `--mode verify` is the
# authoritative check, this one is the tree-level cross-check
find . -path ./.git -prune -o -type f -size +10M -print | grep . && echo "OVERSIZE FILE" || true

# 4. push the SAME commit to the private copy first (the App logs it), then to the fork
git push origin "${SUBMISSION_SHA}:refs/heads/submission/ft-hf" --force-with-lease=refs/heads/submission/ft-hf
git push public "${SUBMISSION_SHA}:refs/heads/submission/ft-hf"

# 5. both remotes must read the same SHA
git ls-remote origin refs/heads/submission/ft-hf
git ls-remote public refs/heads/submission/ft-hf
```

The force-with-lease replaces the previous private delivery tip (`98e98319…`, which still carries
private host paths and the unscrubbed diagnosis tree) with the scrubbed commit. That is deliberate: the
judged branch must read identically on both remotes, and the earlier tip stays in the App's earlier logs
and in reflogs. If the private delivery branch gained another commit during finalization, fetch it first
and use its SHA as `PRIVATE_DELIVERY_SHA` in the commit message.

Order matters: the private push goes first so the organizers' App sees the scrubbed commit; it polls
about every 30 minutes, so do this well before the cutoff, not in the last minutes.

After the push, verify what the fork reads and that a clean clone can start the reproduction:

```bash
git clone --branch submission/ft-hf https://github.com/smartwhatt/halo.git /tmp/clean-fork
cd /tmp/clean-fork
git rev-parse HEAD                                   # == SUBMISSION_SHA
bash -n competition/hero-20261213/submissions/ft-hf/reproduce.sh
git grep -lE '/mnt/hal[o]|/Users/[A-Za-z0-9._-]{2,}' HEAD -- . || echo "clean"
```

The `halo-competition` GitHub App must be installed on the fork ("Only select repositories"), as the
official setup requires; the App is what reads the public fork at judging time. Pushing a branch to a
fork can start GitHub Actions if the owner has enabled them for the fork; check the fork's Actions tab
and disable them if the participant prefers no runs.

## 5. What is identical, what is not, and the mismatch rule

Both remotes end up on the **same commit SHA** for `submission/ft-hf`, so the branch the judges read and
the branch the App logs are byte-identical. What is *not* in the public tree:

1. `competition/hero-20261213/diagnosis/` (23 files) — internal review material, omitted by the scrub.
2. The private host paths — rewritten to `${HALO_DATA_ROOT}` / `${HOME}` in 49 files.
3. Two split literals (detector pattern, fake PEM) with identical runtime values.

Those are documented in the public commit message and in this file, and are a scrub of the same work, not
a different submission. The private work branch `final/publish` keeps the host paths so the private
checkout stays runnable; it is **not** pushed to the fork. Any later change to the submission must repeat
the whole procedure (export from the new delivery tip → new scrubbed commit → same SHA to both repos):
do not push an unscrubbed commit to the public fork and do not leave the private delivery branch on an
unscrubbed tip after the public push.

## 6. Evidence kept outside the public tree (team records)

- `/tmp/halo-public-export-final/EXPORT_MANIFEST.json` and `PORTABLE_EXPORT_CHECKLIST.md` — the measured
  scrub record for the delivery source commit (file list, hashes, exclusions, rewrites, follow-ups).
- `competition/hero-20261213/REPRODUCIBILITY_STATUS.md` — verification status and remaining actions.
- `competition/hero-20261213/diagnosis/license/LICENSE_AND_RELEASE_AUDIT.md` §5 — the audit of the same
  scrub on an earlier HEAD.
- The preparation dry run (`6f0dd00316c7cc5320d32cf8f2754cd13e5c0a79`, 3,949 entries, 597 changed files,
  10.33 MB changed, `base_commit` an ancestor, 0 deletions) is evidence that the procedure runs; it is
  superseded by the commit created at push time.
