#!/usr/bin/env bash
# Restore the LANTA project group (lt200525) and setgid bit on this project's tree.
#
# LANTA counts files whose group is the personal group (`swattana`) against the
# 100 GB personal quota even when the file lives under /project. rsync and git
# write files with the caller's primary group, so run this after every transfer or
# pull. The data directory is skipped: its setgid directories pass the group on
# automatically once created, and walking millions of image files would take hours.
#
#   bash scripts/lanta_fix_group.sh [project-root]

set -euo pipefail

ROOT="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
GROUP="${GROUP:-lt200525}"
cd "$ROOT"

SKIP=( -path ./data -o -path ./env -o -path ./.uv-cache -o -path ./.uv-python -o -path ./.git )
find . \( "${SKIP[@]}" \) -prune -o -type f -print0 | xargs -0 -r chgrp "$GROUP"
find . \( "${SKIP[@]}" \) -prune -o -type d -print0 | xargs -0 -r chgrp "$GROUP"
find . \( "${SKIP[@]}" \) -prune -o -type d -print0 | xargs -0 -r chmod g+rwxs
find . \( "${SKIP[@]}" \) -prune -o -type f -print0 | xargs -0 -r chmod g+rw
echo "group $GROUP and setgid applied under $ROOT"
