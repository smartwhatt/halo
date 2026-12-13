# Publication and final submission steps

Status on 2026-12-13: the participant approved publication. The Qwen model, the unified dataset
(Option A, full mixed-licence release), the clean evaluation bundle and the two Ministral repos are
public and verified anonymously. The agent-trajectory dataset is being published. The code branches
are pushed with `final_review: false`; the final judged commit needs the Space URL, the X post URL
and `final_review: true`.

## Who does what

| Step | Owner | What to send back |
| --- | --- | --- |
| Create the Hugging Face Space writeup | Teammate | The public Space URL |
| Post on X with a link to the Space | Participant | The post URL |
| Fill `writeup` and `finetune.post`, set `final_review: true`, push the judged commit | Lead or teammate | The final commit SHA |

The teammate does **not** need an API token to build the Space. Use the Hugging Face web UI,
`New Space`, SDK **static** (README + figures) or **gradio** (no GPU, `cpu-basic`), visibility
**public**. A Space that needs sign-in does not satisfy the rule.

## Space, in five steps

1. Open <https://huggingface.co/new-space>. Name it for the project (for example
   `halo-thai-spatial-4b`), choose **static** or **gradio**, `cpu-basic`, and **Public**.
2. Start from `HANDOFF.md` for the narrative, `VERIFIED_CLAIMS.md` for what may be claimed, and
   `space_requirements.md` for the required sections: what and why, method, results, how to
   reproduce, third-party materials with versions, `Team lead: @smartwhatt`, and **Platforms used**.
3. Copy `figures/` (PNG) and `examples/` into the Space repository. The figures carry their
   contracts and sample sizes in `figures/captions.md`.
4. Put the headline in the first screen: strict accuracy **0.44875 → 0.59625** on 800 held-out
   questions, +0.1475, 142 vs 24, McNemar p ≈ 1.1e-19, three passes per side; sealed clean test
   **0.59125**. Label every other number with its contract.
5. Send the Space URL to the lead. The lead puts it in `writeup` and in the X post.

## X post draft

> We post-trained Qwen3.5-4B for Thai spatial reasoning with Halo: strict accuracy 0.44875 →
> 0.59625 on 800 held-out questions (+14.75 pp, McNemar p ≈ 1e-19), with a corrected 65,843-image
> Thai dataset, the checkpoint and the evaluation documents public. Writeup: <Space URL>.
> #HaloCompetition

The participant posts from their own account and sends the post URL. Do not publish the post on the
participant's behalf.

## Final judged commit (lead or teammate)

The code branch `submission/ft-hf` on <https://github.com/smartwhatt/halo> is pushed with
`final_review: false`. After the Space and the X post exist:

1. In a checkout of that branch, set in `competition/submission.yaml`:
   `writeup: "<Space URL>"`, `finetune.post: "<X URL>"`, `final_review: true`.
2. Run the manifest validator and confirm 0 errors / 0 warnings.
3. Commit, then push the **same commit** to the private repo (so the competition App logs it) and
   to the public fork.
4. Repeat for `submission/ft-mistral` with the same Space and X URLs, if that entry is submitted.

The public fork must keep the branch name that `competition/SUBMISSION.md` names.

## What is already public

See `HANDOFF_LINKS.md` for the URLs, pins and current HEADs. The model and dataset pins in the
manifest are immutable; the public cards live at the repository HEAD.

