#!/usr/bin/env bash
# Unpack this track's code bundle into /workspace inside an HF Job.
set -euo pipefail

track=${1:?usage: bootstrap.sh <track>}
repo=${HFJOBS_REPO:-SmartWhatt/thai-spatial-hfjobs}

mkdir -p /workspace
hf download "$repo" "code/${track}.tgz" --repo-type dataset --local-dir /tmp/halo-code
tar -xzf "/tmp/halo-code/code/${track}.tgz" -C /workspace
cd /workspace
echo "code bundle ${track} unpacked at /workspace ($(git rev-parse --short HEAD 2>/dev/null || echo no-git))"

