# Open questions — decisions only the participant can make

Prepared 2026-12-13 for the ft-hf fallback package. Nothing below is set in the manifest. Each item says
what is blocked, the options, and what changes if the participant chooses differently. Halo's rules reserve
these decisions: publishing, `final_review`, the writeup, the X post, trajectories, `builds_on`, and any
change to `base_commit`.

## 1. `base_commit` — RESOLVED 2026-12-13 (recorded, no action needed unless the participant objects)

The lead verified that `f46dfdbb0bd1217101ed308fd449485d0602d01e` is a Halo commit on the official
competition branch, is Halo 1.3.1 (`git show f46dfdbb:pyproject.toml`), and is an ancestor of the
submission. The manifest now uses it instead of the setup commit `d1828363…` (Halo 1.3.0), because the
branch merged the 1.3.1 competition tip after setup: the updated `AGENTS.md` requires `run.command` to run
on the public image of the release `base_commit` is on, and the older value would have pointed the judge
rerun at the 1.3.0 image while every run used 1.3.1, and would have counted the organizers' 1.3.1 work as
ours. What this implies: the judge rerun image is `hopper-1.3.1` / `blackwell-1.3.1`; the diff under review
is everything the branch added after `f46dfdbb`; the two competition-tip commits after it
(`05c5f8b2`, `b9da225f`, whitehalo fixes) are not merged, which is allowed (a branch made from an earlier
competition commit still counts). No re-measurement is needed for the accuracy result — the evaluation is
deterministic and release-independent — but the reproduce command must be executed once on the 1.3.1 image
before hand-in (validation.md G5). If the participant prefers to keep `d1828363`, they must run the command
on the 1.3.0 image and re-check every result, which is strictly worse.

## 2. Publication and organizer access (blocks being judged at all)

Halo's post-training rules: everything is open by the final submission — training code, configs, data
generation and eval code in the public fork; datasets and model on HuggingFace; the writeup public; the X
post up. And "nothing of ours can read a private Hugging Face repository, so a private model or dataset is
judged as missing." Today the model, the dataset and the clean eval documents are private, so this package
is not submittable as judged.

What the participant must authorize:
- **The model**: make `SmartWhatt/thai-spatial-4b-rl-combined` public at `cd93beb6…` (or a fresh commit of
  the same tree), with the model card in `model-card.md` stating that it is for the White Circle Halo
  Competition.
- **The eval documents**: publish the `clean_combined_val` / `clean_combined_test` manifests + `qa.jsonl` +
  `images.jsonl` (a few MB without images, or the images needed for scoring) in a public dataset repo, so
  `reproduce.sh` and `eval_command` can run for the judges.
- **The dataset card** of `SmartWhatt/thai-spatial-unified` must be updated with the competition statement
  and the licence disclosure. Note that the pinned v1.1.0 package's `metadata/publication.json` is stale —
  it still describes v1.0.0 (130,340 QA, 34 quarantined, revision `0631ad72…`) — so publish with the facts
  from `metadata/manifest.json` and correct or annotate the stale record.

The training corpus's exact image licence math (all 65,843 images): **CC0 50,403 + public domain 100 +
CC BY (2.0/2.5/3.0/4.0) 10,705 + CC BY-SA (2.0/3.0/4.0) 4,635**. The rendered 50,000 images derive from
CC0 Poly Haven assets; the real 15,843 are CC0 403 + public domain 100 + CC BY 10,705 + CC BY-SA 4,635.
Every real row carries `license_id`, `license_name`, `license_url`, `license_decision`, `attribution_text`,
`author`, `credit` and `source_page_url`; CC BY rows require that attribution on any redistribution, and
CC BY-SA rows make a release that carries them share-alike (`metadata/licenses.json`; `dataset-card.md`
holds the card draft and the full obligations).

The licence audit (`competition/hero-20261213/diagnosis/license/LICENSE_AND_RELEASE_AUDIT.md`) resolves the
question:

- **The stored real images are adapted renditions**, not original files (Flickr 1024 px, iNaturalist
  500 px, Wikimedia 1280 px thumbnails; 15,837/15,843 JPEG). A release must state that as the modification
  indication.
- **CC BY-SA attaches to the 4,635 SA images and the renditions distributed, not to the whole package.**
  Each SA image and its rendition stays under its own version (2.0: 4,387 · 3.0: 61 · 4.0: 187), with
  attribution, a modification notice, the licence text and no additional restrictions. The Parquet
  collection and the team-authored QA text can carry a separate collection licence. A full release is
  lawful with these conditions; it is not prohibited.
- **The non-SA core (61,208 images) is lawful but not sufficient for the judged result.** Removing the
  4,635 SA images changes 127/400 clean-validation real rows, 123/400 clean-test real rows and 177/500
  pool real prompts (only 1,822/2,000 pool ids survive), so the 0.615/0.5713 paired numbers and the
  1,228-group training set are not reproducible from it. The removed rows would also stay private,
  which the rules judge as missing.

**Recommendation: (a) full licensed release**, with the rendition notice, version-specific SA notices, a
separate collection licence, and the three pre-publication fixes D1-D3. A hybrid (permissive core plus the
SA-bearing evaluation and pool rows public under BY-SA) is the fallback if the participant prefers a
permissive core. Do not choose (b) alone for the judged submission. Publishing is the participant's
decision and is not done here.

The 1,228 training groups also need the private rollout export: `train_base_gated.jsonl` holds sampled
completions and rewards from a private run, the training seed is unrecorded, and the runtime YAML is a
reconstruction. Publish that gated export (or document that the exact group set needs it) to reproduce
training, not only evaluation.

## 3. `final_review` and which package is judged

Only one submission per track is judged, and it is the last commit on the branch named in
`competition/SUBMISSION.md`. `final_review` is `false` here. The participant (or the lead on their word)
must decide whether ft-hf is the package handed in, and set `final_review: true` only in the one commit
that is final — after the writeup, the X post and the publication exist.

## 4. Writeup, X post and "Platforms used"

- The writeup must be public on a HuggingFace Space or Lovable (open without sign-in), name
  `Team lead: @smartwhatt`, and have a "Platforms used" section. `writeup` is empty.
- Because `partner_tracks` is `[modal, baseten, openrouter]`, the writeup's "Platforms used" section
  must say what ran on each and how much: Modal (58 stages, one H100 per stage, 5.8 H100-hours,
  24.91 USD estimated), Baseten (GLM-5.3-Flash VLM teacher, about 0.30 USD), OpenRouter (qwen4
  pilot, about 0.36 USD). The post-training result does not depend on them.
- A post-training submission needs the X post address in `finetune.post` (it is empty). Without it the
  submission cannot be judged for the post-training track.

## 5. Trajectories

`trajectories` is empty. Some tracks judge how agents were used; a submission without trajectories is still
judged but is not in those tracks. Attaching them requires exporting this submission's agent sessions,
scanning them for secrets (`trufflehog filesystem ./trajectories`), redacting what it finds, compressing,
and uploading to a public HuggingFace repo — the participant must authorize the export and the upload.

## 6. `builds_on` confirmation

The package lists `Qwen/Qwen3.5-4B` (base model) and Poly Haven (CC0 render assets). Halo's rule says to
ask the participant, not to guess. Confirm or extend the list — in particular whether the teammate's
real-image pipeline or any other published work must be named there.

## 7. `agents` confirmation

The package lists Claude Code (Claude Fable 5.2, Claude Opus 5.5) and DeepSeek Harness (deepseek-flash).
The participant must confirm every coding agent and model version that worked on the submission; the list
is a disclosure, and an incomplete list is a compliance problem.

## 8. Repeat measurement and the shipped base record

- `result.repeats` is **resolved**: measured 3 on 2026-12-13 (job `6b1e701c83f78225c4a2675d`, three
  seed-labelled passes per side on the full 800-row clean validation set, byte-identical greedy completions;
  see `competition/hero-20261213/diagnosis/eval/REPEAT_EVAL.md`). The result block is that measurement
  (0.44875 → 0.59625 combined; +0.1475, 142 vs 24), and the original canonical Modal single run
  (0.455 → 0.615, +0.160) is labelled in `notes` as a different generation stack.
- The base model's native clean-validation numbers are now measured in the same repeat run
  (0.4675 strict / 0.63375 lenient / 0.725 compliance / 0.775 Thai; checkpoint 0.615 / 0.64375 / 0.99 /
  1.000), labelled as the in-image protocol; they are not the canonical Modal record and not mixed into the
  result pair.

## 9. Sealed-test integrity statement

The clean test set was scored once, after the checkpoint was selected on the clean validation set. If the
participant wants to claim that in the writeup, confirm no later tuning used the test scores. The evidence
is in `competition/COMBINED_UNIFIED_EXPERIMENTS.md` §5 (one-shot sealed evaluation).

## 10. Public fork and branch line

`competition/SUBMISSION.md` names `submission/ft-hf` as the branch of the public fork that holds the final
code. The direct fork `https://github.com/smartwhatt/halo` exists (PUBLIC, a direct fork of
`whitecircle/halo`; its branches are `competition` and `main` today). What remains: confirm the
`halo-competition` App is installed on the fork and on the private copy, then push the same final commit to
the private copy and to `submission/ft-hf` on the fork (`ROOT_BRANCH_README.md` holds the exact commands
and the rest of the pre-push checklist). Nothing has been pushed from this branch yet.
