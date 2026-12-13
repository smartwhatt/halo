# Publication authorization — one consolidated request

**Status: nothing has been published, pushed or submitted.** This file asks the participant for one
decision per artifact, in their own words. Every revision below is a pinned 40-character SHA that was
read back from the Hub API on 2026-12-13; every current visibility flag was read from the same API.
Nothing in this file changes a repository.

Scope: the White Circle Halo Competition, `ft-hf` track (Qwen3.5-4B Thai spatial reasoning). Deadline
2026-12-13 23:59 PT = 2026-12-14 07:59 UTC = 2026-12-14 14:59 ICT. After the deadline no commit or
Hub change is judged.

Related documents: `submissions/ft-hf/submission.yaml` (manifest),
`submissions/ft-hf/model-card-public.md` (model card ready to install),
`diagnosis/license/DATASET_CARD_UPDATE.md` (dataset card sections ready to install),
`diagnosis/license/LICENSE_AND_RELEASE_AUDIT.md` (the licence analysis),
`PUBLIC_CODE_PLAN.md` (the code fork and the export), `REPRODUCIBILITY_STATUS.md` (what is verified).

Paths under `competition/hero-20261213/diagnosis/` are internal to the private copy and are **not** part of the public fork; they are named here as the team's evidence.

---

## 0. The decision in one table

| # | Artifact | Exact revision or ref | Current state | Change asked | Needed for judging? |
| --- | --- | --- | --- | --- | --- |
| A1 | Model `SmartWhatt/thai-spatial-4b-rl-combined` | `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511` | private | make public; install the public card at HEAD | **yes** |
| A2 | Dataset `SmartWhatt/thai-spatial-unified` | `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (tag `v1.1.0`) | private | make public under Option A (full mixed-licence release) | **yes** |
| A3 | Eval + training export bundle (`clean_combined_val`, `clean_combined_test`, RL pool manifest, `train_base_gated.jsonl`) | pinned by A2's revision plus the payload SHAs recorded in §3 | does not exist as a public artifact | publish with the dataset or as one companion dataset repo | **yes** (eval documents); optional for retraining |
| A4 | Public code fork `github.com/smartwhatt/halo`, branches `submission/ft-hf` and (only if approved) `submission/ft-mistral` | one scrubbed commit per branch whose parent is `f46dfdbb…`; the **same commit** goes to the private copy and the fork (SHA recorded at push; procedure in `PUBLIC_CODE_PLAN.md`) | fork exists and is public, no delivery ref yet; prepared tips: `final/hf` @ `66333f59` (ft-hf root) and `final/mistral` @ `15a693b1` (ft-mistral root) | create each scrubbed commit, push each to the private copy **and** the fork under the same branch name; install the App on the fork | **yes** (ft-hf); only for ft-mistral |
| A5 | Writeup Space | proposed `huggingface.co/spaces/SmartWhatt/halo-thai-spatial-4b` (name is the handoff owner's choice) | no Space exists (Hub API lists none) | create public, sign-in-free; put its URL in `writeup` | **yes** |
| A6 | X post linking the writeup | the participant's post | not posted | post; put its URL in `finetune.post` | **yes** (post-training track) |
| O1 | Hero continuation model `SmartWhatt/thai-spatial-qwen-hero` | `234ea21849c925dff300c0df0d8506a8734187a6` | private | publish only if the writeup cites the continuation experiment | no |
| O2 | Negative-result evidence `SmartWhatt/thai-spatial-hfjobs` (+ `SmartWhatt/thai-spatial-muse-hero` @ `7ba08ef1122cd95823907d1129df348e6e25858e`) | `e2d5d682a7fac718d4510aebab71973dedc73fe2` is the read HEAD; the repo moves as jobs upload | private | publish only if the participant approves disclosing the negative entries in the writeup | no |
| O3 | Earlier real-image phase `thai-spatial-4b-sft-real`, `thai-spatial-4b-rl-real-lora`, `thai-spatial-4b-rl-real` | `ff63e1004446a576127d2be9b0a8109d82716436`, `f8e821ae6788163d5fc5a06c46c082d6ed189aed`, `0a194b81bd119f53755ef7c6b0a5168c06f07820` | private | publish only if `builds_on`/the writeup cites them; the judged checkpoint does **not** build on them | no |
| O4 | Real-image source `SmartWhatt/thai-spatial-real-frozen` | `0262f5c14eed9ffda4d4656513187aa7a73d41f9` | private | publish only if full provenance of the real partition is wanted | no |
| M1 | ft-mistral model `SmartWhatt/thai-spatial-ministral-drift` | `a39d3aae4a839ed400adb7849bf82c0a1601b684` | private, adapter + processor + cards + metrics | make public only if the ft-mistral negative entry is submitted | only for ft-mistral |
| M2 | ft-mistral recovery evidence `SmartWhatt/thai-spatial-ministral-recovery` | `7c82d547f895a6f7f9c1128eaee803f067026c92` | private, evidence only (no adapter weights) | make public only as mitigation evidence | no |

`final_review: true` is **not** included in this request. It is set once, on the judged commit, after
A1–A6 (and M1 if the ft-mistral entry proceeds) exist; see `submissions/ft-hf/open_questions.md` §3.

---

## 1. A1 — the model repository

| Item | Value (verified 2026-12-13) |
| --- | --- |
| Repo | `https://huggingface.co/SmartWhatt/thai-spatial-4b-rl-combined` |
| Pinned revision | `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511` |
| Current read HEAD | `fcdf546bff9059725e47ee14a400134eae89d657` (differs from the pin **only** in `README.md`: 3,720 → 3,823 bytes; the 20 files and the two weight shards are identical, 9,434,984,023 bytes at the pin) |
| Visibility | `private: true`, `gated: false` |
| Contents | merged BF16 step-1100 weights (2 shards, 4,999,096,432 + 4,320,731,720 bytes), `adapter/` (LoRA r32/α64, 84,972,504 bytes, sha256 `a4c2ee94…`), tokenizer/processor/chat template/config, base Apache-2.0 `LICENSE`, `ancestry.json`, `training_manifest.json`, `evaluation_metrics.json`, model card |
| Integrity | `REPRODUCIBILITY.md` §5: 20/20 files and byte sizes match the publication record; weights, adapter, tokenizer and small files hash-match; anonymous access 401 today |
| Licence | The base model is Apache-2.0 (`Qwen/Qwen3.5-4B` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`); the repo ships that licence file and its own card declares `license: apache-2.0`. The merged weights are a derivative of the base with one LoRA delta; no third-party model weights are bundled. Training data licensing is disclosed on the dataset card and does not relicense the weights. |
| Card state | Current card says "private and is not a competition submission" and quotes a 0.630 clean-validation number that is the *selection run*, not the frozen evaluation — exactly the confusion the licence audit asks to fix. Replacement ready: `submissions/ft-hf/model-card-public.md` (states the competition purpose, the 3-repeat result, the native scores with their generation stacks, and that references are automated verifier accepts). |
| Two metadata fixes before visibility flips | `ancestry.json` (1) and `training_manifest.json` (3) contain four private data-mount paths (the team's data volume). They reveal a private layout, not a secret. Either publish with the paths rewritten to `${HALO_DATA_ROOT}` (the scrub tool's rule) or install the two files with the paths removed; the weights' recorded SHA-256 values are unchanged by that edit. |
| Change asked | 1) install `model-card-public.md` as `README.md` and the two fixed metadata files in one commit at HEAD (this moves HEAD; `cd93beb6…` stays immutable and is what the reproduce command downloads); 2) Settings → make the repository public. |

**Exact approval line** (say it or write it verbatim, one line):

> I approve making SmartWhatt/thai-spatial-4b-rl-combined public at revision cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511, with the public model card installed and the private-mount paths removed from ancestry.json and training_manifest.json.

---

## 2. A2 — the dataset repository, and the licence decision it contains

| Item | Value (verified 2026-12-13) |
| --- | --- |
| Repo | `https://huggingface.co/SmartWhatt/thai-spatial-unified` |
| Pinned revision | `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (tag `v1.1.0`) |
| Current read HEAD | `4891bdd322596fa666c83694077b6ce0a3611618` — file list and byte sizes are identical to the pin (61 files, 16,300,151,870 bytes), so HEAD is a metadata-equivalent commit, not a new payload |
| Visibility | `private: true`, `gated: false` |
| Payload | 47 Parquet files, 16,300,047,206 bytes: 65,843 images (real 15,843 + rendered 50,000), 130,338 QA rows (train 114,927 / val 7,772 / test 7,639), 50,000 scenes, 36 quarantined rows; `metadata/` licence and manifest records |
| Structural licence | `license: other` — per-row licences, no blanket licence. The exact group counts and the columns every row carries are in `diagnosis/license/DATASET_CARD_UPDATE.md`. |
| Card state | The card at the pin is written for a **private** repository: it says "private", "nothing here is published", and repeats the too-strong sentence "CC BY-SA rows make any external redistribution ... share-alike". The replacement sections are ready in `diagnosis/license/DATASET_CARD_UPDATE.md`. |
| Metadata fix | `metadata/publication.json` at the pin is stale (describes v1.0.0: 130,340 QA, 34 quarantined, revision `0631ad72…`). Publish a corrected `metadata/publication.json` (or a `metadata/publication_v1.1.0.json` plus a card note) in the same card commit at HEAD; the payload files stay byte-identical, so the pin keeps resolving. |
| Change asked | 1) commit the corrected card + `NOTICE`/`ATTRIBUTION` file + `LICENSES/` texts + corrected `metadata/publication.json` at HEAD (documentation only — no data file changes); 2) Settings → make the repository public, **including the 4,635 CC BY-SA rows** (Option A, recommended in §5). |

**Exact approval line:**

> I approve making SmartWhatt/thai-spatial-unified public at revision 6c696f3c3265b225f703a565cf9c71a3e2cdf5d5 as a full mixed-licence release that includes the 4,635 CC BY-SA images under their own versions, with the corrected card, rendition notice, attribution file and licence texts.

Approving A2 means accepting the share-alike terms on those 4,635 rows: downstream users may reuse
and adapt them under the same CC BY-SA licences, and the release must not restrict them further. That
is a licence decision, not an agent decision.

---

## 3. A3 — the evaluation and training bundle the judged command downloads

`run.command` / `finetune.eval_command` download three things after A1 and A2 are public: the
checkpoint (A1), the pinned dataset QA tables + 13 image shards (A2), and it rebuilds the 800-row
clean-validation document deterministically from them. No extra artifact is strictly required for the
validation number: `build_clean_val.py` reproduces `selection_sha256
06037eabe5382c4062f20d9a99a540067a487ae7bdfa76689ff2f241834664aa` from the public QA tables.

Still to publish, for completeness and for the numbers the manifest also quotes:

| Artifact | Why | Size / hash today |
| --- | --- | --- |
| `clean_combined_val` and `clean_combined_test` manifests + `qa.jsonl` + `images.jsonl` + hashes | lets a judge verify the two documents instead of only rebuilding one | a few MB without images; built by `projects/thai_spatial/scripts/build_clean_eval.py --per-source 400 --seed 42` |
| RL pool manifest (`pool_combined_2000.manifest.json`, `question_id_sha256 4cc23b1475650d5e2c2d5f0b474f36b9acc73f4023ba1a3861e6d0bd298c7102`) | lets a third party verify the 2,000-prompt selection | the manifest is on the private export volume, not in the tree |
| `train_base_gated.jsonl` — 1,228 groups × 8 completions | only if the writeup claims the checkpoint can be retrained from public inputs | size and sha256 are **not recorded** anywhere in the tree; compute both at publish, shard if over 10 MB |
| `training-runtime.yaml` (reconstructed recipe, seed not recorded) | the retraining command | already in the public code tree |

Where to put them: the cleanest is a small companion public dataset repo (e.g.
`SmartWhatt/thai-spatial-eval`, to be created) so the 16.3 GB training corpus stays one artifact and the
eval documents another; attaching them to `thai-spatial-unified` also works but adds files to the repo
whose pinned revision is named in the manifest.

**Exact approval line:**

> I approve publishing the clean evaluation documents, the RL pool manifest and the 1,228-group gated training export (sha256 computed at publish), in SmartWhatt/thai-spatial-unified or a companion public dataset repository.

If the participant does **not** approve the gated export, the writeup and card must say the checkpoint
cannot be retrained from public inputs (the current `dataset-card.md` and `REPRODUCIBILITY.md` §6.3
already state this). That is an honest limitation, not a rules failure; the eval documents are what the
judged command needs.

---

## 4. A4 — the public code fork and branch

| Item | Value (verified 2026-12-13) |
| --- | --- |
| Fork | `https://github.com/smartwhatt/halo` — **PUBLIC**, `isFork: true`, parent `whitecircle/halo`, default branch `main` |
| Existing refs | `competition` @ `d18283633f241412d888c2d9a3c3858698be38bd`, `main` @ `f655b42ed2d5d052d27e7cd87b4c679e002b0fc6` |
| Branch to push | **`submission/ft-hf`** — the name `competition/SUBMISSION.md` already carries (`- Branch of the public fork that holds the final code: \`submission/ft-hf\``) |
| Private delivery branch today | `submission/ft-hf` @ `98e983197c8f4d9c2c99c13db5f05ac28aab0043` — `final/publish` @ `08546c00` plus the root `competition/submission.yaml` / `competition/SUBMISSION.md` commit; root files validated 0 errors / 0 warnings. It is **not** the pushed artifact: it still carries private host paths and `final_review: false`. |
| Commit to push | one scrubbed commit whose parent is `f46dfdbb…` and whose tree is the scrub export of the finalized delivery branch (after `final_review: true` and both URLs are set). That **same commit SHA** is pushed to the private copy (`origin`) and to the fork (`public`) as `refs/heads/submission/ft-hf`. Full procedure: `PUBLIC_CODE_PLAN.md`. |
| `base_commit` | `f46dfdbb0bd1217101ed308fd449485d0602d01e` (Halo 1.3.1 on `whitecircle/halo`'s `competition` branch). It is **not** in the fork yet; the push procedure fetches it from `whitecircle/halo` first and bases the public branch on it. |
| Licence | The fork is Halo under the repository's own `LICENSE` ("Halo License", Apache-2.0 text at the root). The added `projects/thai_spatial` and `competition/` work is contributed under the same root licence. |
| What is published | the scrub export of the finalized delivery branch: **no** private host paths (no data-mount or user-home path), no internal diagnosis directory, no dataset media, no secrets. It **includes** `competition/submission.yaml`, `competition/SUBMISSION.md` and the whole `competition/hero-20261213/repro/` tooling the reproduce command drives. Counts and the exact procedure are in `PUBLIC_CODE_PLAN.md`. |
| Mismatch rule (why the same commit goes to both repos) | The organizers compare the public fork's code with their logs of the private repository and flag a mismatch. So the scrubbed tree must exist as a **pushed commit of the private repository too**: the procedure creates the scrubbed commit, pushes it to the private copy first (the App logs it), then to the fork, under the same `submission/ft-hf` ref — both remotes then read the identical SHA. The unscrubbed private branches stay private. Do **not** leave the private delivery branch carrying private host paths while the public one is scrubbed. |
| App | the participant must confirm the `halo-competition` GitHub App is installed on the fork ("Only select repositories"), as §1 of the official setup says. The App is what reads the fork at judging time. |

**Exact approval line:**

> I approve creating the scrubbed submission commit on f46dfdbb0bd1217101ed308fd449485d0602d01e and pushing that same commit to my private repository and to github.com/smartwhatt/halo as branch submission/ft-hf, and I confirm the halo-competition App is installed on that fork.

The push is executed by the teammate/participant (or by the agent only in the same conversation in
which the participant gives this approval — the competition rules forbid publishing in the
participant's name otherwise).

---

## 5. A5/A6 — writeup Space and X post

No Space exists for this team today (Hub API: zero spaces under `SmartWhatt`). The writeup handoff is
being built by the handoff owner; the card and manifest are not the writeup.

Required for judging:

- A Space or Lovable page that opens **without sign-in**, with sections: what and why, method, results
  (before/after, the benchmark and why), how to reproduce (the commands), every third-party model and
  dataset with its version, `Team lead: @smartwhatt`, and **"Platforms used"** — for this submission:
  Modal (all combined-arm training and the original evaluation: 58 stages, one H100 per stage, about
  5.8 H100-hours, 24.91 USD estimated), Hugging Face Jobs (repeat evaluation: one H200 job
  `6b1e701c83f78225c4a2675d`, 5,231 s, $7.27) and Hugging Face Hub (artifact hosting).
- Its URL goes in `competition/submission.yaml` `writeup` (an `extra` value stays a quoted string).
- The X post links the writeup; its URL goes in `finetune.post`. Both are required on a post-training
  track.

**Exact approval line:**

> I approve publishing the writeup at <SPACE URL> and posting on X with a link to it at <POST URL>, and entering both URLs in competition/submission.yaml (writeup, finetune.post) before final_review is set.

---

## 6. O1–O4 — optional publications (each its own decision)

Publish none of these by default. Each adds third-party-attributable material to the public surface for
no judging benefit, except where the writeup cites it.

- **O1 hero continuation** `SmartWhatt/thai-spatial-qwen-hero` @ `234ea21849c925dff300c0df0d8506a8734187a6`
  (private; 25 files: adapter, ancestry, native processor/tokenizer/template, both candidate metric
  sets, sealed-test metrics, training manifest). It is a **+0.0175 validation / +0.0150 sealed-test**
  continuation over the already-RL'd checkpoint, McNemar at the 0.05 boundary — direction-consistent
  but not statistically proven. Publish it only if the writeup reports that experiment; the judged
  model stays `thai-spatial-4b-rl-combined`.
  Approval: *"I approve making SmartWhatt/thai-spatial-qwen-hero public at revision 234ea21849c925dff300c0df0d8506a8734187a6."*
- **O2 negative entries.** There is **no Mistral model repository**: `SmartWhatt/thai-spatial-ministral-hero`
  was never created (the round was a negative result: 0.440 → 0.255 strict on 200 rows), and the
  ft-mistral package is an unfilled skeleton. The only artifacts are evidence inside
  `SmartWhatt/thai-spatial-hfjobs` (private dataset: code bundles, logs, gate and eval evidence for
  every track) and the Muse adapter repo `SmartWhatt/thai-spatial-muse-hero` @
  `7ba08ef1122cd95823907d1129df348e6e25858e` (private; no publishable gain: 0.325 vs 0.330).
  Publishing `thai-spatial-hfjobs` also exposes every track's job evidence and must be scrubbed first
  (it carries private paths and unredacted job logs). Publish O2 only if the participant wants the
  negative results disclosed with their evidence.
  Approval: *"I approve making SmartWhatt/thai-spatial-hfjobs and SmartWhatt/thai-spatial-muse-hero public, after the evidence has been scrubbed, to disclose the negative-result tracks."*
- **O3 earlier real-image phase** (`thai-spatial-4b-sft-real`, `thai-spatial-4b-rl-real-lora`,
  `thai-spatial-4b-rl-real`; revisions in §0). Different lineage: it is the real-image-only model the
  combined arm did **not** build on. The judged checkpoint's `ancestry.json` names only the base model
  and its own adapter. Publish only if `builds_on` cites it.
- **O4 real-image source** `SmartWhatt/thai-spatial-real-frozen` @ `0262f5c14eed9ffda4d4656513187aa7a73d41f9`
  (private). The unified dataset card names it as the source revision; publishing it is optional
  provenance (it is 15,843 real images without the rendered partition).

---

## 6a. M1/M2 — ft-mistral artifacts (only if the negative entry is submitted)

The ft-mistral package is complete and validated 0 errors / 0 warnings. It is eligible but
unlikely to place: the official texts never require the trained number to beat the baseline, but
the track description expects a model that gets measurably better. The measured one-job,
3-pass-per-side diagnostic pair is strict 0.4400 -> 0.2567 and semantic 0.4600 -> 0.4367 on the
fixed 200-row manifest, so the entry is a research report, not a positive result.

The recovery arm has **no adapter weights**: no checkpoint passed the pre-registered selection
bar, so the driver never persisted one. Its repository is evidence (config, per-checkpoint
predictions, metrics). Recreating the weights needs a new training run, which the participant
forbade; do not describe the recovery as a published checkpoint.

**M1 approval line:**

> I approve making SmartWhatt/thai-spatial-ministral-drift public at revision a39d3aae4a839ed400adb7849bf82c0a1601b684 with its drift model card, for the ft-mistral research entry.

**M2 approval line:**

> I approve making SmartWhatt/thai-spatial-ministral-recovery public at revision 7c82d547f895a6f7f9c1128eaee803f067026c92 as evidence only, with the card stating that no adapter weights exist.

## 7. The dataset licensing structure (what A2 actually grants)

Full analysis: `diagnosis/license/LICENSE_AND_RELEASE_AUDIT.md`. Machine-readable summary:
`diagnosis/license/license_summary.json`.

### 7.1 Exact counts — 65,843 images reconcile exactly to `metadata/licenses.json`

| Licence group | Images | Partition |
| --- | ---: | --- |
| CC0-1.0 | 50,403 | rendered 50,000 + real 403 |
| Public domain (PD Mark) | 100 | real 100 |
| CC BY — 2.0 8,255 · 2.5 5 · 3.0 87 · 4.0 2,358 | 10,705 | real |
| CC BY-SA — 2.0 4,387 · 3.0 61 · 4.0 187 | 4,635 | real |
| **Total** | **65,843** | real 15,843 · rendered 50,000 |

The real partition is therefore 403 CC0 + 100 PD + 10,705 CC BY + 4,635 CC BY-SA. The rendered
partition's 50,000 are a **team grant** under CC0 (the upstream `Gal1leo2425/Thai-Spatial-3D` declares
no licence); Poly Haven assets are CC0, so the renderer credit is a courtesy, not a condition. The
QA/annotation text (130,338 rows) is the team's own work.

### 7.2 What every real row carries

`license_id`, `license_name`, `license_url`, `license_decision`, `attribution_text`, `author`, `credit`,
`source_page_url` — 15,843/15,843 rows carry the four licence fields, `attribution_text` and
`source_page_url`; `author` is null on 284 rows (all CC0 276 / PD 8, no attribution obligation);
`credit` is null on 3,404 rows (source metadata, not a licence field).

### 7.3 Rendition notice (required as the "indicate changes" term)

Paste into the card and into `NOTICE`:

> The real-photo images distributed here are **scaled renditions produced by the source platforms**, not
> the original uploads: Flickr/YFCC/Openverse/Open Images `_b` 1024 px, iNaturalist `medium` 500 px,
> Wikimedia Commons 1280 px thumbnails (15,837 JPEG, 3 PNG, 3 WebP). Each real image is therefore a
> modified copy under its row's licence. The rendered images are 512×512 PNGs generated by the team with
> Blender/Cycles from CC0 assets. No original-resolution file is redistributed.

### 7.4 CC BY-SA version-specific notices

Keep each SA row under **its own version**; do not relicense. Include the licence URI and text:

> Rows licensed **CC BY-SA 2.0** (4,387 images, `https://creativecommons.org/licenses/by-sa/2.0/`),
> **CC BY-SA 3.0** (61 images, `https://creativecommons.org/licenses/by-sa/3.0/`) and **CC BY-SA 4.0**
> (187 images, `https://creativecommons.org/licenses/by-sa/4.0/`) remain under those licences, including
> the identical versions of the renditions distributed here. Any reuse or adaptation of those rows must
> carry the same licence, the attribution the row records, a modification notice (see the rendition
> notice) and no additional restrictions. This release adds no restriction of its own on those rows; the
> "intended use" statements in this card are guidance, not licence terms.

The collection licence is separate: the compilation (selection/arrangement) and the team-authored QA
text may be offered, e.g., as **CC BY 4.0**, with the annotations derived from SA images **also**
offered under the matching BY-SA version (the conservative dual-licence hedge in the audit §2.3).
Including SA rows does **not** make the whole Parquet share-alike.

### 7.5 Recommendation: Option A (full licensed release)

| | Option A — full 65,843 mixed-licence release | Option C/D — non-SA core of 61,208 |
| --- | --- | --- |
| Lawful | yes, with the C1–C10 conditions | yes |
| Exact clean-val/test documents | yes | **no** — 127/400 val real, 123/400 test real rows change |
| RL pool / 1,228 training groups | yes | **no** — 177/500 pool real prompts lost, 1,822/2,000 ids survive |
| `finetune.dataset` accurate | yes | no — it would name a subset as the corpus |
| Rules position | public artifact | removed rows stay private → judged missing |

So the request is Option A. If the participant refuses any CC BY-SA bytes, the fallback that still
keeps the judged documents reproducible is the **hybrid**: permissive core plus the 800-row clean
documents and the 2,000-prompt pool (the slices carrying the 127/123/177 SA rows) published under
their BY-SA terms. Then A2 becomes a non-SA core plus a small SA slice, and the card must say so.

### 7.6 Exactly what the release must contain

1. The payload unchanged (identical Parquet bytes at the pinned revision).
2. The corrected card (`DATASET_CARD_UPDATE.md`), including the competition statement.
3. A `NOTICE`/`ATTRIBUTION` file: the per-row attribution rule plus the composed attribution for the
   rows whose `attribution_text` is incomplete (the 2,143 iNaturalist rows — §8), or the rule to
   compose it from `author` + `license_name` + `license_url` + `source_page_url`.
4. `LICENSES/` with the CC BY 2.0/2.5/3.0/4.0, CC BY-SA 2.0/3.0/4.0 and CC0 1.0 texts (or their URIs).
5. A corrected `metadata/publication.json` (v1.1.0 facts) at HEAD; annotate the stale record at the pin.
6. The rendered-partition CC0 grant stated explicitly by the team.
7. The competition statement: "This model and dataset are for the White Circle Halo Competition."

---

## 8. Remaining uncertainty to disclose, not hide

| Item | Measured fact | What the release does |
| --- | --- | --- |
| 2,143 iNaturalist CC BY 4.0 attribution lines | `attribution_text` = `"© <author>, CC-BY, via iNaturalist"` (no version/URI); the four licence columns are complete on those rows | Composed attribution in `NOTICE`, or per-row fix before publish (source-page URL present on every row) |
| 1,450 opt-in licence claims | licence came from Openverse **aggregator** metadata, not the source API: 891 CC BY 2.0, 537 CC BY-SA 2.0, 19 CC0, 3 PD | `license_decision` documented as an internal trust flag; the 891 BY 2.0 rows should be spot-checked at Flickr before the release asserts them, or the card carries this provenance note |
| Null attribution fields | `author` null 284 rows (all CC0/PD), `credit` null 3,404 rows | Card states the nulls; no BY obligation on those rows |
| "2,288 null author/credit" quoted in the publication request | **does not reconcile** with the audit: the measured numbers are 284 null `author` and 3,404 null `credit`; no 2,288 appears in `license_summary.json`, `LICENSE_AND_RELEASE_AUDIT.md` or the Hub metadata. | Treat 2,288 as unverified; do not put it in a card until it is recomputed from the Parquet columns |
| 51 perceptual near-duplicate pairs | recorded in `metadata/source_membership.json` outside a declared scene group | Keep the file public with the payload; it answers provenance, not licensing |
| Annotation share-alike scope | conservative reading: annotations derived from SA images may be adaptations | Dual-licence the annotation work (§7.4) |
| PD Mark | 100 `public-domain` rows are a mark, not a licence | Keep source URL; do not assert a copyright licence |
| No legal counsel | engineering/compliance reading only | Card names the take-down contact and the source URL on every row |

---

## 9. Order of operations (safest sequence, all before 2026-12-14 14:59 ICT)

1. **A2** — install the corrected dataset card + NOTICE + LICENSES + corrected `metadata/publication.json`
   at HEAD; flip visibility to public. Verify anonymous read works.
2. **A3** — publish the eval documents (and the gated export if approved) into the dataset repo or the
   companion repo; record its revision and hashes.
3. **A1** — install the public model card + fixed metadata; flip visibility; verify an anonymous
   `hf download` of the pinned revision and that `cd93beb6…` still resolves.
4. **A5/A6** — publish the Space and post on X; they need the now-public model/dataset URLs, and their
   URLs go into the manifest.
5. **A4** — finalize the delivery branch `submission/ft-hf` (`final_review: true`, `writeup` and
   `finetune.post` set, `SUBMISSION.md` naming `submission/ft-hf`), run the manifest validator, build
   the scrub export from that branch, verify it, create the scrubbed commit on `f46dfdbb`, push that
   **same commit** to the private copy and to the fork as `submission/ft-hf`, and confirm both refs read
   the same SHA and the App is installed. (Procedure: `PUBLIC_CODE_PLAN.md`.)
6. Re-check the validator and the export verify against the pushed tree; push nothing after the cutoff.
7. Run the public `run.command` once from a clean clone against the public artifacts before the cutoff
   (the one thing still not done from a clean checkout; see `REPRODUCIBILITY_STATUS.md`).

What the agent still must not do without the participant's word: any push, any visibility change, any
post, `final_review`, trajectories. Publishing is the participant's decision; this file is the
consolidated request for it.
