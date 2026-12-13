# Handoff links

One-page index of every address the teammate needs. Read `HANDOFF.md` first (the writeup
brief, method and numbers), then this file for the links; `VERIFIED_CLAIMS.md` says what may
and may not be claimed and `results.json` holds every number.

- Package: `competition/writeup-handoff/`
- Start here: `HANDOFF.md`
- Rendered PDF: `HANDOFF.pdf` (HANDOFF.md + VERIFIED_CLAIMS.md)
- Figures, captions and qualitative examples: `visuals.pdf`
- Whole directory: `thai-spatial-writeup-handoff.zip`
- Link check time: 2026-12-13 15:00 UTC (22:00 ICT). Re-read every live ref before publishing;
  until the cutoff (2026-12-14 07:59 UTC / 14:59 ICT) a release branch can still move.

## Official competition instructions

| Item | Link |
| --- | --- |
| How to submit (writeup, manifest, deadline) | <https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8> |
| Competition Terms (binding) | <https://whitecircle.com/halo/competition/terms.md> |
| Competition page | <https://whitecircle.md/halo/competition> |
| Halo repository (competition branch) | <https://github.com/whitecircle/halo> |

The writeup requirements and the ready "Platforms used" block are in `space_requirements.md`.
The judged manifest is `competition/submission.yaml`; the one-page description is
`competition/SUBMISSION.md`. The teammate does not edit the manifest — they send back the two
URLs listed in `space_requirements.md` §"Manifest fields to hand back".

## Hugging Face repositories

All six live under <https://huggingface.co/SmartWhatt>; public unless the State column says
otherwise. "Pin" is the immutable revision the measured results use; "HEAD" is what the public
API reported at the check time above. Use the pin when reproducing.

| Repository | What it is | Pin (measured revision) | Current HEAD (live) | State |
| --- | --- | --- | --- | --- |
| <https://huggingface.co/SmartWhatt/thai-spatial-4b-rl-combined> | Submitted checkpoint: merged BF16 weights + `adapter/`, config, processor, tokenizer, model card | `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511` | `ee2decc7fb458c20109919fd61a111960f8d13cc` | public; HEAD is newer than the pin — the pin is the measured artifact |
| <https://huggingface.co/datasets/SmartWhatt/thai-spatial-unified> | Corrected dataset v1.1.0: 65,843 images, 130,338 QA rows | `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (tag `v1.1.0`) | `1f285cd9c214e5d81ad664ec21169d34b0237f07` | public; HEAD is newer than the pin |
| <https://huggingface.co/datasets/SmartWhatt/thai-spatial-eval> | Frozen clean evaluation documents (`clean_combined_val`, `clean_combined_test`, 800 rows each) | `8322038f4498e8ed242bd4bf46c95e9e9e737c23` | `8322038f4498e8ed242bd4bf46c95e9e9e737c23` | public; HEAD = pin |
| <https://huggingface.co/datasets/SmartWhatt/thai-spatial-trajectories> | Redacted, compressed agent sessions for the manifest `trajectories` field | **PENDING** | **PENDING** | release revision not readable anonymously at check time; do not cite as public until the release agent confirms |
| <https://huggingface.co/SmartWhatt/thai-spatial-ministral-drift> | Ministral round-1 LoRA, output-contract drift (negative result) | `a39d3aae4a839ed400adb7849bf82c0a1601b684` | `a39d3aae4a839ed400adb7849bf82c0a1601b684` | public; HEAD = pin |
| <https://huggingface.co/SmartWhatt/thai-spatial-ministral-recovery> | Ministral KL-anchored recovery adapter (bounded recovery, negative result) | `7c82d547f895a6f7f9c1128eaee803f067026c92` | `7c82d547f895a6f7f9c1128eaee803f067026c92` | public; HEAD = pin |

Base model: <https://huggingface.co/Qwen/Qwen3.5-4B> @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`
(Apache-2.0). Rendered-partition teammate release:
<https://huggingface.co/datasets/Gal1leo2425/Thai-Spatial-3D> @
`c9a0e359a5e79fe0d3149274e6c04d049f1d5bd4` (public, CC0).

## GitHub

| Item | Address | State |
| --- | --- | --- |
| Private competition repository | <https://github.com/smartwhatt/halo-private> | private; history, evidence and these handoff files |
| Public fork of `whitecircle/halo` | <https://github.com/smartwhatt/halo> | public, direct fork; branches at check time: `competition`, `main` |
| Code branch `submission/ft-hf` (ft-hf entry) | — | **PENDING** — not pushed at check time; commit PENDING |
| Code branch `submission/ft-mistral` (ft-mistral research entry) | — | **PENDING** — not pushed at check time; commit PENDING |

The judged submission is the final code on the public fork with the manifest filled and
`final_review: true` on the judged commit. The participant approved publication on 2026-12-13;
see `PUBLICATION_AND_SUBMISSION_STEPS.md` for who does what and the exact final commit.

## Judged files (paths on the judged branch)

| Path | What it is |
| --- | --- |
| `competition/submission.yaml` | The manifest the judges read (ft-hf; empty `writeup` / `finetune.post` / `trajectories` are the participant's to fill) |
| `competition/SUBMISSION.md` | The one-page description, matching the manifest |
| `competition/hero-20261213/submissions/ft-hf/` | ft-hf package: `submission.yaml`, `SUBMISSION.md`, `model-card.md`, `model-card-public.md`, `dataset-card.md`, `reproduce.md`/`reproduce.sh`, `training-runtime.yaml`, `validation.md`, `open_questions.md`, `ROOT_BRANCH_README.md` |
| `competition/hero-20261213/submissions/ft-mistral/` | ft-mistral research entry: `submission.yaml`, `SUBMISSION.md`, `model-card-drift.md`, `model-card-recovery.md`, `reproduce.md`/`reproduce.sh`, `training-config.yaml`, `validation.md`, `eval_manifest.json`, `validation-report.json` |

## This package

| File | What it is |
| --- | --- |
| `competition/writeup-handoff/HANDOFF.md` | Writeup brief: objective, dataset, method, results, narrative order, artifacts |
| `competition/writeup-handoff/VERIFIED_CLAIMS.md` | Claim ledger: contract and n per row, what not to claim |
| `competition/writeup-handoff/results.json`, `results.csv` | Machine-readable result set (the numbers the handoff cites) |
| `competition/writeup-handoff/figures/` | Figures a–g as editable SVG + 150 dpi PNG, `captions.md`, `generate_figures.py` |
| `competition/writeup-handoff/examples/` | Seven stored qualitative cases (question, gold, base/checkpoint completions of record) |
| `competition/writeup-handoff/references.md` | Third-party materials and revisions |
| `competition/writeup-handoff/artifact_links.md` | Artifact/revision inventory, visibility at handoff time |
| `competition/writeup-handoff/space_requirements.md` | Official writeup rules and the "Platforms used" block |
| `competition/writeup-handoff/HANDOFF_LINKS.md` | This link index |
| `competition/writeup-handoff/HANDOFF.pdf` | Printable HANDOFF.md + VERIFIED_CLAIMS.md |
| `competition/writeup-handoff/visuals.pdf` | Printable figures a–g with captions, contracts and n, plus the qualitative examples |
| `competition/writeup-handoff/thai-spatial-writeup-handoff.zip` | The whole handoff directory (except the zip itself) |

## Re-read the live refs

```bash
gh api repos/smartwhatt/halo/branches --jq '.[].name'          # expect submission/ft-hf + submission/ft-mistral after release
python3 - <<'EOF'
import json, urllib.request
for r in ["models/SmartWhatt/thai-spatial-4b-rl-combined",
          "datasets/SmartWhatt/thai-spatial-unified",
          "datasets/SmartWhatt/thai-spatial-eval",
          "datasets/SmartWhatt/thai-spatial-trajectories"]:
    try:
        d = json.load(urllib.request.urlopen(f"https://huggingface.co/api/{r}"))
        print(r, d["sha"], "private=" + str(d.get("private")))
    except Exception as e:
        print(r, "UNREADABLE:", e)
EOF
```

If the release agent has published the trajectory repository or the two fork branches, replace
the PENDING rows above with the returned revision/commit; do not guess them.
