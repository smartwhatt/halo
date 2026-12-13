# Verified facts for the 2026-12-13 hero runs

Everything here was checked from this host on 2026-12-13 between 12:52 and 13:20 ICT.
Re-check a fact before you spend money on it; do not copy a claim from the brief that
this file contradicts.

## Deadline

- Official cutoff: **2026-12-13 23:59 PT** = **2026-12-14 07:59 UTC** = **2026-12-14 14:59 ICT**.
- Source: `AGENTS.md` on the official `competition` branch (fetched as `halo/competition`,
  tip `b9da225f`, 2026-12-13). The brief's 14:59 ICT is the same instant.
- Internal targets: 18:00 / 21:00 / 23:00 ICT on 2026-12-13. They are not the cutoff.

## Git

- Official base commit: `d18283633f241412d888c2d9a3c3858698be38bd`, on `halo/competition`.
- Validated integration branch: `origin/feat/thai-spatial-unified-rl-v2` at
  `6086192133f272c4c2e4396dc6f2dd214cbe6c0f`. It descends from the official base.
- Integration branch for this session: `hero/final-20261213`, branched from the v2 head.
- Worktrees live under `.worktrees/<track>` and are excluded from git.

## Compute actually reachable from this host

| Provider | State | Consequence |
| --- | --- | --- |
| Hugging Face Jobs | Authenticated as `SmartWhatt`; job submission works | **The only usable GPU provider** |
| Modal | No CLI, no `~/.modal.toml`, no token in env, history or keychain | Unusable this session |
| Brev | CLI present but session invalid (`malformed refresh token`); needs interactive login | Unusable this session |

- HF Jobs GPU flavors are H200, H200x2/x4/x8, A100, L40S, A10G, L4, RTX PRO 6000. **No B200/B300.**
- H200 is Hopper, so it satisfies the competition's Hopper/Blackwell rule.
- Verified H200 job: `public.ecr.aws/whitecircle/halo:hopper`, 143,771 MiB, driver
  595.112.13, torch 2.11.0+cu130, transformers 5.26.0, CUDA available. Cost $5.00/hr.
- Verified image tags: `halo:hopper`, `halo:blackwell`, `halo:vllm-0.32.0` on
  `public.ecr.aws/whitecircle/`.

### HF Jobs invocation that works

`hf jobs run` takes `-l` as `--label`, so **never write `bash -lc`**: the `-l` is eaten.
Use `bash -c`.

```bash
hf jobs run --flavor h200 --timeout 4h --detach \
  --label track=qwen -s HF_TOKEN \
  public.ecr.aws/whitecircle/halo:hopper \
  bash -c "command one; command two"
```

- A job is one container. There is **no reachable HTTP endpoint and no second container**,
  so a vLLM server job cannot be paired with a trainer job. Rollouts must be generated
  in-process with transformers, or pre-generated and uploaded as data.
- The container is ephemeral. Anything not uploaded during the job is lost.
- `HF_TOKEN` is injected from the local `hf` login by `-s HF_TOKEN`. It can read the
  private dataset and write private model/dataset repos.

### Code and data transport

- No GitHub credential exists on this host, so a job cannot `git clone` the private repo.
- Pack the worktree with `projects/thai_spatial/hfjobs/pack_code.sh <track>`; it uploads
  a tarball to the private dataset `SmartWhatt/thai-spatial-hfjobs`.
- Inside the job, unpack with `projects/thai_spatial/hfjobs/bootstrap.sh <track>`.
- Dataset: `SmartWhatt/thai-spatial-unified`, tag `v1.1.0`, immutable payload revision
  `6c696f3c3265b225f703a565cf9c71a3e2cdf5d5` (the tag; branch head `4891bdd3` adds only
  `metadata/publication.json`). Private, 16.3 GB. Download with `hf download`.
- Fallback model: `SmartWhatt/thai-spatial-4b-rl-combined` at `cd93beb6ba8e5e5a4d2ed3a03d1e8af3aa208511`.
  Private. Merged weights + adapter + evaluation metrics.
- Base Qwen: `Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.

## Rules that bind every agent

1. Halo performs every training step and parameter update. No other trainer.
2. Image-bearing RL uses Halo's offline GRPO path. Do not substitute a text-only path.
3. Never write a number that was not measured. Mark pending fields `pending`.
4. Do not publish a dataset, model, fork or submission without the participant's explicit
   approval in the conversation. Private repos are allowed only where the brief says so.
5. Do not exceed the per-track budget in `README.md`. Stop a job that is not earning its cost.
6. Record every paid job in your track ledger the moment it is submitted, and update it when
   it finishes.

## Model support reality (Halo v2 docs)

| Track | Candidate | Halo support | Image rows | Verdict |
| --- | --- | --- | --- | --- |
| ft-hf | Qwen/Qwen3.5-4B | full | proven (existing checkpoint) | **primary** |
| ft-mistral | Ministral-3-8B-Instruct-2512-BF16 | dense `mistral3`, FSDP2 | weights load with tower; image SFT not documented on release | bounded smoke, then run |
| ft-meta | meta-models/Muse-Glimmer-30B | dense `muse_glimmer` | image SFT/LoRA proven on B300; offline GRPO only text so far | bounded smoke, then run |
| ft-gemma | google/gemma-4-E4B-it | `gemma4` family; recipes are 26B-A4B **text-only** | not demonstrated | feasibility only |
| ft-nemotron | NVIDIA-Nemotron-3.5-Super-VL-120B-A12B | image rows proven at ep8 on **8× B300** | yes, B300 only in docs | likely infeasible on H200-only compute |
| ft-inkling | Inkling-2-Small | frozen NVFP4 experts, expert LoRA **Blackwell only** | multimodal model, but expert LoRA refused on Hopper | infeasible on H200 |

