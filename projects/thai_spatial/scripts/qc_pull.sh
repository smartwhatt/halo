#!/usr/bin/env bash
# Pull the QC review bundle from LANTA into a local directory.
#
#   bash scripts/qc_pull.sh [destination]
#
# The bundle is built on LANTA by scripts/build_qc_kit.py and holds records.json plus
# thumbnail and full-size previews. Ratings are written locally by the review server
# (scripts/qc_review_server.py), so pulling never overwrites reviewer work.

set -euo pipefail
cd "$(dirname "$0")/.." || exit 1

HOST="${LANTA_HOST:-lanta-transfer}"
ROOT="${LANTA_ROOT:-/project/lt200525-supera/teams/vlm/swattana/halo-private}"
DEST="${1:-data_store/qc}"
SSHOPTS="-o BatchMode=yes -o ConnectTimeout=20 -o ControlMaster=no -o ControlPath=none"

mkdir -p "$DEST"
printf 'pulling %s:%s/data/qc/ -> %s\n' "$HOST" "$ROOT" "$DEST"
rsync -az -e "ssh $SSHOPTS" "$HOST:$ROOT/data/qc/" "$DEST/"
printf 'pulled. start the review server with:\n  python -m scripts.qc_review_server --bundle %s\n' "$DEST"
