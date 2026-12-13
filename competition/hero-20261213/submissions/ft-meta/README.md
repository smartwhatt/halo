# ft-meta package — fill checklist for the hero agent

Skeleton only (2026-12-13): `submission.yaml` holds the official template's key set with `pending` in every
identification and result field, and `SUBMISSION.md` mirrors it. Fill both in the same commit.

1. **Model**: confirm the Meta-track model and its Hub ID against Halo's compatibility matrix, then write it
   in `extra.model` and `SUBMISSION.md`. Muse Spark Open trains only LoRA on its text attention at EP8 on
   one 8× B300 node, for SFT and offline GRPO; online RL, TP, CP, PP, ETP and image rows are refused. Muse
   Glimmer is the alternative (candidate in `../VERIFIED_FACTS.md`; image SFT/LoRA proven on B300, offline
   GRPO text-only so far).
2. **`base_commit`**: the competition-branch commit this branch starts from, 40 lowercase hex. Check
   `git merge-base HEAD halo/competition` before writing it — a branch that merged a newer tip must name
   that commit, or the organizers' changes count as ours and the judge rerun image is wrong.
3. **`run`**: one evaluated command, its config, GPU count (1–8), the exact GPU name (`H100`, `H200`,
   `B200`, `B300`, `RTX 6000 PRO`) and the measured minutes. The command must run from a clean checkout on
   the public image of `base_commit`'s release, need no token, install nothing, and write outside the repo.
4. **`result`**: every number from the track ledger, measured with the same seed and data on both sides.
   `repeats` is 3 or 2-on-a-relaxed-row, or empty with the reason in `validation.md`; never invented.
   `points` lists every measured point, slowdowns included.
5. **`finetune`**: checkpoint repo (public by the final submission), recipe path, training command, the full
   training dataset on the Hub, the code that generated it, the generator model(s) as
   `"<service>: <model>"`, one eval command, the eval data, and the X post address.
6. **Publication**: model, dataset and eval data public; dataset card and model card say the work is for the
   White Circle Halo Competition. A private repository is judged as missing.
7. **`agents` / `builds_on`**: ask the participant, do not guess.
8. **`final_review`**: only on the participant's word, in the one commit that is handed in.
9. **Validate** before copying anything into `competition/submission.yaml`:
   `python3 ../validate_manifests.py <official template> submission.yaml --strict` must print
   `SUMMARY: keys OK, extra OK, required sections OK` (without `--skeleton`).
