# Space and writeup requirements

Source: the official Notion page "How to submit" (read 2026-12-13 through its public page
API; saved as `competition/hero-20261213/OFFICIAL_NOTION_TEXT.txt`), the competition Terms,
and the Halo `competition` branch `README.md`/`AGENTS.md`. Where they disagree, the Terms
or a newer organizer announcement wins.

## Official rules the writeup must satisfy

| Rule | Source |
| --- | --- |
| Writeup is published on your Hugging Face Space **or** Lovable, public and open to anyone **without signing in** | Notion final-submission section |
| Its address goes in `competition/submission.yaml` → `writeup` | Notion; manifest template |
| Post on X about the work **with a link to the writeup**; its address goes in `finetune.post` (required on a post-training track) | Notion; README |
| Push the final code with the filled manifest and `competition/SUBMISSION.md` to the public fork before the cutoff: 2026-12-13 23:59 PT = 2026-12-14 07:59 UTC = 2026-12-14 14:59 ICT | Notion; README; AGENTS.md |
| The writeup can be updated until the end of the competition; the X post links it | Notion |
| "A clean writeup with no ai slop is a big part of a strong submission" | Notion |
| No SDK is mandated — only the publishing target (Space or Lovable), public and sign-in-free | Notion |

Required writeup content (Notion, in order):

1. **What you did and why** — for a fine-tune: the base model, the task, why it matters.
2. **Method** — the Halo method, the reward design, and the key settings.
3. **Results** — before/after numbers, the benchmarks chosen and why, any real applications
   tried.
4. **How to reproduce** — commands and configs.
5. **Third-party materials** — every model and dataset used, with versions.
6. **Team lead** — the line `Team lead: @smartwhatt`.
7. **Platforms used** — every platform the project ran on or used, and what it was used for.

## Platforms used — ready block for the Space

Copy this into the writeup and keep it consistent with `submission.yaml`. The official page
says a platform not disclosed cannot count toward its partner track, so name everything that
ran; do not list anything that did not. Audited in
`competition/hero-20261213/PARTNER_TRACKS.md` (2026-12-13); every number below is traceable
there.

> ### Platforms used
>
> - **Modal** — the combined arm (the submission): dataset preparation (correction, clean
>   evaluation-set build, RL-pool and SFT data builds), the reported training run (1× H100,
>   1,166 optimizer steps, 67.5 minutes, peak 10,942 MiB), the control runs, rollouts and
>   vLLM-served evaluations, plus checkpoint merge and publication. 58 Modal stages: 42 CPU
>   data-preparation/publication stages and 16 on one H100 each (4 training, 12 serving);
>   about 5.8 H100-hours, ≈ $24.91 estimated. The project's earlier real-image arm ran on the
>   same Modal app (2.93 H100-hours, ≈ $12.56 estimated), so the recorded project total is
>   about 8.7 H100-hours and ≈ $37.47.
> - **Baseten** — the `zai-org/GLM-5.3-Flash` VLM teacher for the project's synthetic-question
>   pilots and candidate comparisons: the reviewed-image pilot, the 3/6/9-candidate ablation,
>   the controlled comparison and a 207-candidate blind-solver rerun; about $0.30
>   recorded across the runs (e.g. 11/14 reviewed images accepted, 21 questions, $0.021).
>   These were pilot/candidate runs; the frozen real-image QA was generated with Mistral
>   Batch.
> - **OpenRouter** — `qwen/qwen4-35b-a3b` in the same synthetic-question pilot and as the blind
>   solver: the 200-image pilot (815 calls, 969K input / 371K output tokens, $0.19, cap $5),
>   a $0.157 full-set rerun and a $0.017 solver rerun, about $0.36 recorded. Pilot work, not
>   the frozen dataset generator.
> - **Hugging Face Jobs** — the Qwen hero continuation and the Gemma, Mistral and Muse
>   recovery runs, and the official three-repeat measurement, 1× H200 at $5.00/GPU-hour
>   (phase 1: 36 jobs, 35,532 GPU-seconds, $49.37; phase 2 added $34.58; recorded total $83.94
>   of the participant-confirmed $150 credit pool; the repeat job took 5,231 s, $7.27).
> - **Mistral Batch / Mistral API** — generation and verification of the real-image QA: a
>   frozen four-stage `mistral-large-2512` pipeline (visual object grounding with Thai labels
>   and boxes, independent localization verification, deterministic program construction and
>   Thai verbalization, semantic answer verification). 15,843 images annotated and 30,340
>   questions accepted; the run stopped when the account's Mistral credit limit was reached,
>   and the exact spend is not recorded in the repository.
> - **Hugging Face Hub** — model and dataset repositories during the run (private), the
>   public model/dataset releases required at submission, and this writeup Space.
> - **GitHub** — code: a private competition repository; the public fork with the final code
>   and the submission manifest.

**Partner tracks entered** (manifest `partner_tracks`): `modal`, `baseten`, `openrouter` on the
ft-hf submission; `[]` on the ft-mistral research entry. Each of the three must appear in the
writeup's Platforms used block above; a platform named only in the manifest does not count. If
the writeup is hosted on Lovable instead of a Hugging Face Space, add `lovable` to
`partner_tracks` and a Lovable line here (hosting is a platform use); Hugging Face is a track,
not a partner track.

Not used, so do not claim: Nebius Token Factory (client/config only, no run, output or cost),
Firecrawl at all, White Circle's API (no `whitecircle` reward or environment was enabled),
Brev (not a partner track, and its CLI never authenticated), B200/B300, A100, GCP/AWS, or any
other GPU provider. Lovable only if the writeup is actually published there. No Modal inference
is needed to read this writeup.

Optional "tools and data sources (not hosting platforms)" line, if the writeup wants full
disclosure: Halo 1.3.1 (training framework), vLLM 0.32.0 (rollout serving inside the combined
Modal pipeline), Hugging Face Transformers 5.26, Blender/Cycles and Poly Haven CC0 assets
(rendered partition), Wikimedia Commons / YFCC100M / iNaturalist / Openverse / Open Images
(real photographs), and the base models Qwen3.5-4B, Gemma-4-E4B, Ministral-3-8B and
Muse-Glimmer-30B. The VLM pilot models (`zai-org/GLM-5.3-Flash` on Baseten,
`qwen/qwen4-35b-a3b` on OpenRouter) are named in their platform lines above; they are served
under provider model ids, with no immutable revision exposed. Label all of these as
tools/data sources — they are not partner platforms.

## Recommended Space build

Use a **static or lightweight Gradio Space with no GPU inference**. The trained weights are
~9.3 GB and private, the evaluation needs held-out images, and the Space only has to present
the writeup. A free `cpu-basic` Space is enough.

Two workable shapes:

- **Static HTML/Markdown** (simplest): `README.md` plus `index.html`/figures, no Python.
  Pro: nothing to break, no model download, fast. Con: no interactivity.
- **Gradio Blocks app**, `demo.launch()` with tabs: "Results", "Examples", "Reproduce",
  "Limitations". Pro: looks like a competition Space; con: keep it dependency-light
  (`gradio` only) and read all content from bundled JSON/SVG/PNG files.

Rules of thumb:
- Do not upload model weights, datasets, secrets or private repository links that will not be
  public at submission.
- Keep each figure file small (the whole Space should stay well under 100 MB; the official
  10 MB per-file limit is on the repository, but a Space that loads slowly loses readers).
- Embed figures from `figures/` and example text from `examples/` — the numbers are already
  in `results.json`; do not retype them by hand.
- Do not add a "judge instructions" or "for reviewers" block; notes meant for a reviewer do
  not belong in public artifacts.
- Do not run model inference or download private artifacts in the Space. If a live demo is
  wanted, that is a separate release decision for the participant.
- Use `Team lead: @smartwhatt` and link the X post back to the Space.

## Manifest fields to hand back

The ft-hf manifest is `competition/hero-20261213/submissions/ft-hf/submission.yaml`. The
teammate does **not** edit the manifest; they send back the two URLs and the lead fills:

```yaml
writeup: "https://huggingface.co/spaces/<owner>/<space>"   # public, no sign-in
finetune:
  post: "https://x.com/<handle>/status/<id>"               # X post linking the writeup
```

Also confirm `partner_tracks: [modal, baseten, openrouter]` and section 6 `partner.used`
describe all three accurately; the exact replacement lines and evidence are in
`competition/hero-20261213/PARTNER_TRACKS.md` §7. `final_review` stays `false` until the
participant decides the judged commit.

## What the teammate must send back

1. The **public Space URL** (open it once logged out / in a private window to prove no sign-in).
2. The **X post URL** that links the writeup.
3. Confirmation the writeup contains the line `Team lead: @smartwhatt`.
4. Any platform, model or data source actually used that is missing from the block above —
   or confirmation that the block is complete.
5. A one-line note if any number in the writeup differs from `results.json`, with the reason
   (the lead must resolve it before the manifest is final).

Deadline reminder: the writeup must be public and linked, the model and datasets public, and
the X post up, before 2026-12-14 14:59 ICT (2026-12-13 23:59 PT). Publish nothing after the
cutoff.
