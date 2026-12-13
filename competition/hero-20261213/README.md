# Hero-run execution ledger

Live status for the 2026-12-13 final runs. The narrative report is
`competition/FINAL_HERO_REPORT.md` once it exists. This file is the shared index;
each agent owns one file under `ledger/` and writes only that file.

## Budget (HF Jobs credits, participant-confirmed $150)

The balance is not queryable from the CLI. Treat $150 as the ceiling and keep $20 unspent
until 21:00 ICT.

| Track | Agent | Cap | Spent (USD) | State |
| --- | --- | ---: | ---: | --- |
| ft-hf Qwen continuation | qwen | 50 | 0 | queued |
| ft-mistral Ministral 3 8B | ministral | 35 | 0 | smoking |
| ft-meta Muse Glimmer 30B | muse | 25 | 0 | smoking |
| ft-gemma Gemma 4 | gemma | 6 | 0 | desk/feasibility |
| ft-nemotron / ft-inkling | nemotron | 0 | 0 | desk study |
| submission + reproducibility | submission, repro | 8 | 0 | in progress |

Hard rules: `--detach` every job with a timeout; cancel a job that is idle or looping;
one H200 at a time per track unless the ledger says otherwise; report cost as
`duration_secs / 3600 * 5.00`.

## Ledger contract

Each `ledger/<track>.json` is a JSON object:

```json
{
  "track": "ft-hf",
  "model": "Qwen/Qwen3.5-4B",
  "branch": "hero/qwen",
  "worktree": ".worktrees/qwen",
  "base_revision": "851bf6e8...",
  "dataset_revision": "6c696f3c...",
  "provider": "hf-jobs",
  "gpu": "h200",
  "budget_usd": 50,
  "spent_usd": 0,
  "stage": "smoke",
  "jobs": [{"id": "...", "purpose": "...", "status": "...", "seconds": 0, "cost_usd": 0}],
  "checkpoints": [],
  "evaluation": {"status": "pending", "metrics_path": null},
  "submission_ready": false,
  "blocker": null,
  "updated_at": "2026-12-13T13:20:00+07:00"
}
```

## Track ownership

- `qwen` — Qwen3.5-4B continuation RL, `.worktrees/qwen`, branch `hero/qwen`.
- `ministral` — Ministral 3 8B, `.worktrees/ministral`, branch `hero/ministral`.
- `muse` — Muse Glimmer 30B, `.worktrees/muse`, branch `hero/muse`.
- `gemma` — Gemma 4 feasibility, `.worktrees/gemma`, branch `hero/gemma`.
- `nemotron` — Nemotron/Inkling eligibility, `.worktrees/nemotron`, branch `hero/nemotron`.
- `submission` — official packages, `.worktrees/submission`, branch `hero/submission`.
- `repro` — clean-checkout reproduction + manifest validation, `.worktrees/repro`, branch `hero/repro`.

