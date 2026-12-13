# Official submission requirements — checklist

Sources read on 2026-12-13:

- Notion, "How to submit": <https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8>
  (client-rendered; content read through its public page API, saved as `OFFICIAL_NOTION_TEXT.txt`).
- Halo `competition` branch: `README.md`, `AGENTS.md`, `competition/submission.yaml`,
  `competition/SUBMISSION.md`.
- Competition Terms: <https://whitecircle.com/halo/competition/terms.md> (linked by AGENTS.md).

## Deadline and mechanism

| Requirement | Source | Artifact / action | Status |
| --- | --- | --- | --- |
| Cutoff 2026-12-13 23:59 PT = 2026-12-14 07:59 UTC = 2026-12-14 14:59 ICT | Notion, AGENTS.md, README | Calendar check; push before it | Verified |
| Submission is the code in the **public fork** at the cutoff | Notion §3 | Public fork branch, final commit | Pending user |
| `competition/submission.yaml` filled, `final_review: true` on the judged commit | Notion, AGENTS.md | Manifest per track | Prepared; `final_review` pending |
| `competition/SUBMISSION.md` one-page description in the same commit | AGENTS.md | One-page text | Prepared for ft-hf |
| Public fork has the `halo-competition` App installed | Notion §1, AGENTS.md | User action | Pending user |
| Final public code matches the latest private-repo code | Notion §3 | Push the same commit | Pending user |
| No commits after the cutoff, on GitHub or HuggingFace | Notion, README | Freeze | Pending user |

## Per-track requirements

| Requirement | Source | Artifact / action | Status |
| --- | --- | --- | --- |
| Track ID from the official roster (`ft-gpt-oss`, `ft-gemma`, `ft-mistral`, `ft-inkling`, `ft-meta`, `ft-nemotron`, `ft-hf`) | AGENTS.md, README | `track` field | ft-hf done; ft-mistral prepared |
| Post-training: model, data and code public; model/data cards say White Circle Halo Competition | README, Notion | HF repos + cards | Pending user |
| Training data must not overlap eval; judges test fresh items | README | Clean split + documented hashes | Done |
| Result numbers measured, with at least 3 passes per side | AGENTS.md, template | `result.*`, `repeats: 3` | ft-hf done; ft-mistral to run |
| `eval_command` scores base and trained with the same data | Template §5 | Command + eval data | ft-hf done; ft-mistral pending |
| Base model and immutable revision | Template §5 | `finetune.checkpoint`, `extra` | ft-hf done |
| Dataset and immutable revision | Template §5 | `finetune.dataset` | ft-hf done |
| `base_commit` is a Halo commit, 40 lowercase hex, ancestor of the branch | AGENTS.md | `f46dfdbb0bd1217101ed308fd449485d0602d01e` | Verified |
| Writeup public on HF Space or Lovable, open without sign-in | Notion, README | `writeup` field | Pending teammate |
| X post with a link to the writeup | Notion, README | `finetune.post` | Pending user |
| Writeup covers what/why, method, results, reproduce, third-party materials, team lead, Platforms used | Notion | Space content | Handoff prepared |
| No file over 10 MB; changed files under 100 MB total | Notion, AGENTS.md | Scrub/export | Verified export |
| No symlinks, submodules or vendored `.git` | Notion, AGENTS.md | Export | Verified export |
| Agent trajectories, secrets removed | AGENTS.md, template | `trajectories` | Pending user |
| `agents` lists the coding agents and models | Template §7 | `agents` | ft-hf done |
| Team lead named | Template, Notion | `SUBMISSION.md`, writeup | @smartwhatt |
| Multiple tracks go on different branches of the same repo | Notion §2 | One branch per track | Prepared |

## Submission files

- `competition/submission.yaml` — exact official schema, no extra keys outside `extra`,
  values keep the template's types, `final_review` set only on the judged commit.
- `competition/SUBMISSION.md` — one page, no number the manifest does not hold.
- Public fork branch with the final code and both files.
- HuggingFace model repo (public at submission) with adapter/merged weights, processor,
  tokenizer, chat template, config, ancestry, training config, metrics, model card.
- HuggingFace dataset repo (public at submission) with the exact training and eval rows,
  per-row licences, attribution, rendition notice and a competition statement.
- HuggingFace Space (public) with the writeup.
- X post linking the writeup.

## Negative-result eligibility

No official rule disqualifies a submission whose trained model does not beat its base.
The `ft-*` description says the work should make a model "measurably better at something
useful", and judging ranks results, so a negative-result entry is eligible but unlikely to
place. The ft-mistral package is prepared on that reading, clearly labelled as a research
result, and is not allowed to delay or weaken ft-hf.

## Remaining user actions

1. Approve the public release list (model, dataset, code fork, Space).
2. Create or approve the public fork and push the final branches.
3. Publish the HuggingFace model and dataset repos (cards already drafted).
4. Publish the Space and send its URL for `writeup`.
5. Post on X and send the URL for `finetune.post`.
6. Set `final_review: true` in the judged commit, run the final validator, push.

