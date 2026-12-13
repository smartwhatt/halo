# Halo on Hugging Face Jobs

The 2026-12-13 hero runs use HF Jobs because it is the only provider authenticated on the
host. One job is one container: no sidecar serving, no shared filesystem, no endpoint.

```bash
# 1. Upload the current worktree as this track's code bundle.
bash projects/thai_spatial/hfjobs/pack_code.sh qwen

# 2. Submit a detached run. The command runs inside the Halo image.
bash projects/thai_spatial/hfjobs/submit_job.sh qwen 4h \
  "bash -c "command" runs after the code is unpacked at /workspace; python -c 'import halo'"
```

- `submit_job.sh` injects `HF_TOKEN`, labels the job with the track and prints the job id.
- `pack_code.sh` uploads to the private dataset `SmartWhatt/thai-spatial-hfjobs` under
  `code/<track>.tgz`. It excludes `.git`, `.secrets`, model weights and image caches.
- `bootstrap.sh` downloads and unpacks the bundle into `/workspace`.
- Log every job id in `competition/hero-20261213/ledger/<track>.json`.

## Persisting outputs

Upload from inside the job before it exits:

```bash
hf upload SmartWhatt/thai-spatial-hero-qwen /workspace/out adapter \
  --repo-type model --private --commit-message "qwen hero checkpoint"
```

HF Jobs containers have a large local disk for `h200` (3 TB); `/tmp` and `/workspace` are
ephemeral.

