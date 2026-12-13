#!/usr/bin/env bash
# Upload one worktree as a code bundle that an HF Job can unpack.
# Reads the commit from the object database (fast) and overlays uncommitted files.
set -euo pipefail

track=${1:?usage: pack_code.sh <track>}
repo=${HFJOBS_REPO:-SmartWhatt/thai-spatial-hfjobs}
root=$(git rev-parse --show-toplevel)
out=/tmp/${track}-code.tgz
export HF_XET_CACHE=${HF_XET_CACHE:-/tmp/hf-xet}
mkdir -p "$HF_XET_CACHE"
tarfile=/tmp/${track}-code.tar
cd "$root"

git archive --format=tar HEAD > "$tarfile"
git ls-files -o --exclude-standard -z \
  | python3 -c 'import os,sys
data = sys.stdin.buffer.read().split(b"\0")
for path in data:
    if path and not path.startswith(b".secrets/") and os.path.exists(path):
        sys.stdout.buffer.write(path + b"\0")' \
  | tar -rf "$tarfile" --null -T -
gzip -1 -c "$tarfile" > "$out"

hf upload "$repo" "$out" "code/${track}.tgz" --repo-type dataset --private \
  --commit-message "code ${track} $(git rev-parse --short HEAD)"
echo "uploaded hf://datasets/${repo}/code/${track}.tgz ($(du -h "$out" | cut -f1))"
