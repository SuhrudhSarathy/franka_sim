#!/usr/bin/env bash
# Record hammer_nails_long demos with 2-6 nails per episode, convert them to LeRobot and push to the Hub.
#
# Edit the settings below and run it with no arguments:
#   scripts/record_hammer_long.sh
# or pass them on the command line (arguments override the settings):
#   scripts/record_hammer_long.sh <data_dir> <hf_username> [episodes]
#
# Writes <data_dir>/hdf5/hammer_nails_long_2-6.hdf5 and <data_dir>/lerobot/hammer_nails_long_2-6, then
# pushes to <hf_username>/franka_sim_hammer_nails_long_2-6. Needs `hf auth login` once.

# ---- settings ------------------------------------------------------------------------------------
DATA_DIR="./data"          # where the HDF5 and LeRobot datasets go
HF_USER=""                 # your Hugging Face username
EPISODES=100               # 20 per nail count (2, 3, 4, 5, 6)
PRIVATE=0                  # 1 = private dataset on the Hub, 0 = public
# --------------------------------------------------------------------------------------------------

set -euo pipefail

DATA_DIR=${1:-$DATA_DIR}
HF_USER=${2:-$HF_USER}
EPISODES=${3:-$EPISODES}
if [[ -z "$HF_USER" ]]; then
    echo "error: set HF_USER at the top of $0, or pass: $0 <data_dir> <hf_username> [episodes]" >&2
    exit 1
fi

NAME=hammer_nails_long_2-6
REPO_ID="$HF_USER/franka_sim_$NAME"
PUSH_FLAGS=()
[[ "$PRIVATE" == 1 ]] && PUSH_FLAGS+=(--private)

mkdir -p "$DATA_DIR"
DATA_DIR=$(cd "$DATA_DIR" && pwd)  # absolute, since we cd to the repo below
H5="$DATA_DIR/hdf5/$NAME.hdf5"
ROOT="$DATA_DIR/lerobot/$NAME"

cd "$(dirname "$0")/.."  # repo root, so `uv run` finds the project
mkdir -p "$DATA_DIR/hdf5" "$DATA_DIR/lerobot"

if [[ -e "$H5" || -e "$ROOT" ]]; then
    echo "error: $H5 or $ROOT already exists; remove it first" >&2
    exit 1
fi

# Check the Hub login up front, not after an hour of conversion.
if ! uv run --extra lerobot hf auth whoami >/dev/null 2>&1; then
    echo "error: not logged in to Hugging Face; run: uv run --extra lerobot hf auth login" >&2
    exit 1
fi

echo "== 1/3 recording $EPISODES episodes -> $H5"
# States only (no --cameras values): the converter re-renders images from the recorded states.
uv run --extra lerobot python scripts/record_demos.py --task hammer_nails_long \
    --task-kwargs 'num_nails=(2,6)' --condition balanced --episodes "$EPISODES" --num-envs 8 \
    --cameras --out "$H5"

echo "== 2/3 converting -> $ROOT"
uv run --extra lerobot python scripts/to_lerobot.py "$H5" \
    --repo-id "$REPO_ID" --root "$ROOT" --cameras front wrist --image-size 256 256

echo "== 3/3 pushing -> https://huggingface.co/datasets/$REPO_ID ($([[ "$PRIVATE" == 1 ]] && echo private || echo public))"
uv run --extra lerobot python scripts/to_lerobot.py --push --repo-id "$REPO_ID" --root "$ROOT" \
    ${PUSH_FLAGS[@]+"${PUSH_FLAGS[@]}"}
