#!/usr/bin/env bash
# Submit a detached Halo job on one H200; unpacks this track's code at /workspace.
#
#   submit_job.sh <track> <timeout> <command> [extra `hf jobs run` arguments...]
#
# Extra arguments after the command (for example `-v hf://models/org/repo:/data/base`)
# are forwarded verbatim to `hf jobs run`.
set -euo pipefail

track=${1:?usage: submit_job.sh <track> <timeout> <command> [extra hf jobs run args...]}
timeout=${2:?usage: submit_job.sh <track> <timeout> <command>}
command=${3:?usage: submit_job.sh <track> <timeout> <command>}
shift 3
image=${HALO_IMAGE:-public.ecr.aws/whitecircle/halo:hopper}
repo=${HFJOBS_REPO:-SmartWhatt/thai-spatial-hfjobs}

bootstrap="set -e; hf download '${repo}' 'code/${track}.tgz' --repo-type dataset --local-dir /tmp/halo-code; mkdir -p /workspace; tar -xzf /tmp/halo-code/code/${track}.tgz -C /workspace; cd /workspace"

hf jobs run --flavor h200 --timeout "$timeout" --detach \
  --label track="$track" -s HF_TOKEN \
  "$@" \
  "$image" bash -c "$bootstrap && $command"
