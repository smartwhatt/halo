#!/usr/bin/env bash
# Launch the Thai spatial-reasoning offline-GRPO recipe inside the Halo image. DRY RUN BY DEFAULT.
#
#   scripts/launch_offline_grpo.sh configs/rl/offline_grpo-qwen3.5-4b.yaml            # print the commands
#   scripts/launch_offline_grpo.sh configs/rl/offline_grpo-qwen3.5-4b.yaml --nproc 1  # single-GPU on-device form
#   scripts/launch_offline_grpo.sh <config> -- --learning_rate=3e-6                       # extra Halo CLI overrides
#   HALO_LAUNCH_ALLOW=1 scripts/launch_offline_grpo.sh <config> --execute                 # actually run it
#
# The wrapper never runs training unless --execute is given AND HALO_LAUNCH_ALLOW=1. It forwards only
# whitelisted environment variables into the container, requires a verified scratch directory for a real
# run, and prints the env-file/home/scratch guidance the Halo competition rules ask for.
set -euo pipefail

usage() {
    cat <<'EOF'
usage: launch_offline_grpo.sh <config.yaml> [options] [-- <halo cli overrides>]

  --dry-run              print the commands only (default)
  --execute              run the launch (requires HALO_LAUNCH_ALLOW=1)
  --nproc N              ranks for torchrun (default 8; 1 prints the single-process python form)
  --scratch DIR          large-disk scratch mounted by whitehalo (default: $HALO_SCRATCH)
  --env-file FILE        env file passed to whitehalo (default: $HALO_ENV_FILE, else <repo>/.env)
  --env NAME=VALUE       forward one whitelisted variable into the container (repeatable)
  -h, --help             this help
EOF
}

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(cd -- "$SCRIPT_DIR/.." && pwd)
REPO_ROOT=$(cd -- "$PROJECT_DIR/../.." && pwd)
HALO_SCRIPT="scripts/training/grpo/offline.py"
LAUNCH_KIND="Offline GRPO"
CONFIG_DIR="configs/rl"

# The only environment variables this wrapper forwards into the container; everything else is ignored.
ENV_WHITELIST="HALO_DATA_ROOT HF_HOME HF_DATASETS_CACHE TMPDIR PYTORCH_CUDA_ALLOC_CONF WANDB_MODE"

CONFIG=""
NPROC=8
DRY_RUN=1
SCRATCH="${HALO_SCRATCH:-}"
ENV_FILE="${HALO_ENV_FILE:-$REPO_ROOT/.env}"
PASS_ENV=()
EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --execute) DRY_RUN=0; shift ;;
        --nproc) NPROC="${2:?--nproc needs a value}"; shift 2 ;;
        --scratch) SCRATCH="${2:?--scratch needs a value}"; shift 2 ;;
        --env-file) ENV_FILE="${2:?--env-file needs a value}"; shift 2 ;;
        --env)
            entry="${2:?--env needs NAME=VALUE}"
            name="${entry%%=*}"
            case " $ENV_WHITELIST " in
                *" $name "*) PASS_ENV+=(--env "$entry") ;;
                *) echo "launch_offline_grpo.sh: --env $name is not whitelisted (allowed: $ENV_WHITELIST)" >&2; exit 2 ;;
            esac
            shift 2
            ;;
        -h | --help) usage; exit 0 ;;
        --) shift; EXTRA=("$@"); break ;;
        -*) echo "launch_offline_grpo.sh: unknown option $1" >&2; usage >&2; exit 2 ;;
        *)
            if [ -n "$CONFIG" ]; then
                echo "launch_offline_grpo.sh: unexpected extra argument $1" >&2
                exit 2
            fi
            CONFIG="$1"; shift
            ;;
    esac
done

if [ -z "$CONFIG" ]; then
    echo "launch_offline_grpo.sh: give a config file (e.g. $CONFIG_DIR/offline_grpo-qwen3.5-4b.yaml)" >&2
    usage >&2
    exit 2
fi
case "$NPROC" in
    '' | *[!0-9]*) echo "launch_offline_grpo.sh: --nproc must be a positive integer, got '$NPROC'" >&2; exit 2 ;;
esac
if [ "$NPROC" -lt 1 ]; then
    echo "launch_offline_grpo.sh: --nproc must be at least 1, got '$NPROC'" >&2
    exit 2
fi

# Resolve the config: as given, relative to the project, or relative to the project's configs/ subdirectory.
CONFIG_ABS=""
for candidate in "$CONFIG" "$PROJECT_DIR/$CONFIG" "$PROJECT_DIR/$CONFIG_DIR/$CONFIG"; do
    if [ -f "$candidate" ]; then
        CONFIG_ABS=$(cd -- "$(dirname -- "$candidate")" && pwd)/$(basename -- "$candidate")
        break
    fi
done
if [ -z "$CONFIG_ABS" ]; then
    echo "launch_offline_grpo.sh: config '$CONFIG' not found (looked in the current directory and $PROJECT_DIR/$CONFIG_DIR)" >&2
    exit 2
fi

# whitehalo mounts the checkout at /workspace, so the in-image config path is repo-relative when possible.
case "$CONFIG_ABS" in
    "$REPO_ROOT"/*) CONFIG_IN_IMAGE="${CONFIG_ABS#"$REPO_ROOT"/}" ;;
    *)
        CONFIG_IN_IMAGE="$CONFIG_ABS"
        echo "launch_offline_grpo.sh: warning: $CONFIG_ABS is outside the checkout; mount it yourself with --mount" >&2
        ;;
esac
if [ "$NPROC" -eq 1 ]; then
    IN_IMAGE_CMD=(python "$HALO_SCRIPT" "$CONFIG_IN_IMAGE" ${EXTRA[@]+"${EXTRA[@]}"})
else
    IN_IMAGE_CMD=(torchrun "--nproc_per_node=$NPROC" "$HALO_SCRIPT" "$CONFIG_IN_IMAGE" ${EXTRA[@]+"${EXTRA[@]}"})
fi

# Whitelisted variables present in this shell are forwarded explicitly; values must be single-line.
for name in $ENV_WHITELIST; do
    value="${!name:-}"
    if [ -n "$value" ]; then
        PASS_ENV+=(--env "$name=$value")
    fi
done

if [ -n "$SCRATCH" ] && [ ! -d "$SCRATCH" ]; then
    echo "launch_offline_grpo.sh: scratch directory '$SCRATCH' does not exist; create it on a verified large disk" >&2
    exit 2
fi

IN_CONTAINER=0
if [ -n "${HALO_IN_CONTAINER:-}" ] || [ -f /.dockerenv ] || [ -f /run/.containerenv ]; then
    IN_CONTAINER=1
fi

WHITEHALO_CMD=(whitehalo shell)
if [ -n "$SCRATCH" ]; then
    WHITEHALO_CMD+=(--scratch "$SCRATCH")
fi
if [ -f "$ENV_FILE" ]; then
    WHITEHALO_CMD+=(--env-file "$ENV_FILE")
fi
WHITEHALO_CMD+=(${PASS_ENV[@]+"${PASS_ENV[@]}"} -- "${IN_IMAGE_CMD[@]}")

if [ "$DRY_RUN" -eq 1 ]; then
    echo "==> $LAUNCH_KIND launch plan (dry run; pass --execute with HALO_LAUNCH_ALLOW=1 to run it)"
else
    echo "==> $LAUNCH_KIND launch plan (execute)"
fi
echo "    config : $CONFIG_ABS"
echo "    inside : ${IN_IMAGE_CMD[*]}"
echo "    host   : (from $REPO_ROOT) ${WHITEHALO_CMD[*]}"
cat <<EOF

Guidance (verify each path before a multi-GB run):
  export HALO_SCRATCH=/path/on/a/large/disk      # whitehalo mounts it at the same path in the image
  export HALO_DATA_ROOT=\$HALO_SCRATCH/halo-data # configs read /data/thai-spatial/{sft,rl}/... and write /data/thai-spatial/ckpt/...
                                                 # mount that volume, e.g. whitehalo shell --mount /host/data:/data/thai-spatial
  export HF_HOME=\$HALO_SCRATCH/hf               # HF weights/datasets cache, off the small root FS
  export TMPDIR=\$HALO_SCRATCH/tmp
  cp $REPO_ROOT/.env.example $REPO_ROOT/.env    # fill HF_TOKEN etc.; passed with --env-file (never in the command)

The wrapper forwards only whitelisted variables: $ENV_WHITELIST
EOF

if [ "$DRY_RUN" -eq 1 ]; then
    exit 0
fi
if [ "${HALO_LAUNCH_ALLOW:-0}" != "1" ]; then
    echo "launch_offline_grpo.sh: --execute refused; set HALO_LAUNCH_ALLOW=1 only after verifying the dry-run plan" >&2
    exit 3
fi
if [ -z "$SCRATCH" ]; then
    echo "launch_offline_grpo.sh: --execute needs --scratch DIR or HALO_SCRATCH pointing at a verified large disk" >&2
    exit 3
fi
if [ "$IN_CONTAINER" -eq 1 ]; then
    cd "$REPO_ROOT"
    exec "${IN_IMAGE_CMD[@]}"
fi
if ! command -v whitehalo >/dev/null 2>&1; then
    echo "launch_offline_grpo.sh: whitehalo is not on PATH; install it (pip install 'whitehalo==1.3.0') or run inside the image" >&2
    exit 3
fi
exec "${WHITEHALO_CMD[@]}"
