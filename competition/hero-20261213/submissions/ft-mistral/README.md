# ft-mistral submission package

Prepared 2026-12-13. The submission reports the round-1 Ministral 3 8B Halo image offline-GRPO run
as a **negative result**; its contribution is the diagnosis of the output-contract drift, measured
with three independent passes per side on a frozen 200-row contract. Nothing here is published;
`final_review` is false and the model/dataset repositories are private until the participant says
otherwise.

| File | What it is |
| --- | --- |
| `submission.yaml` | the filled official manifest (same file as the root `competition/submission.yaml`) |
| `SUBMISSION.md` | the one-page description (same file as the root `competition/SUBMISSION.md`) |
| `eval_manifest.json` | the frozen 200-row evaluation contract from the diagnosis job (1.0 MB) |
| `reproduce.sh` | one command for the full 3-repeat measurement, and its short 30-minute check mode |
| `training-config.yaml` | the exact Halo offline-GRPO config the round-1 run used |
| `model-card-drift.md` | the card published with the round-1 adapter (the measured checkpoint) |
| `model-card-recovery.md` | the card published with the recovery-arm evidence |
| `validation.md` | the official manifest validation, the 3-repeat evidence, the measured numbers, the cost |
| `validation-report.json` | the machine-readable output of that exact validator run |
| `reproduce.md` | exact commands and the 30-minute split between `run.command` and `eval_command` |
| `open_questions.md` | negative-result eligibility and risk, primary-checkpoint choice, publication and lead actions |

The manifests that matter are at the repository root: `competition/submission.yaml` and
`competition/SUBMISSION.md` are the copies the judged commit carries. The public-fork branch named in
`SUBMISSION.md` is `submission/ft-mistral`.

Measured result (the manifest's `result` block): strict symbolic accuracy on the fixed 200-row mixed
clean-validation contract **0.4400 -> 0.2567** (three passes per side, seeds 0,1,2, one H200 job
`6b1ea0aecc12545d6566afe2`); the project's semantic answer policy on the same predictions
**0.4600 -> 0.4367**. Neither the round-1 adapter nor the recovery arm beats the base; the package
never claims otherwise.
