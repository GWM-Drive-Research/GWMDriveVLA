#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/lib/cluster_eval.sh"
configure_cluster_eval

CACHE_ROOT=/file_system/goosefsx/whu/users/qian.zhou/.cache
export TORCH_HOME=$CACHE_ROOT/torch
export HF_HOME=$CACHE_ROOT/huggingface
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export TRANSFORMERS_CACHE=$HF_HOME/transformers

source /file_system/goosefsx/whu/users/qian.zhou/miniconda3/bin/activate
conda activate cwmdrivevla-drivemoe
set -u

REPO=${REPO:-/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA}
RUN_TAG=${RUN_TAG:-${JOB_ID:-full}}
OUTPUT=${OUTPUT:-$REPO/output/drivemoe_bench2drive_closed_loop_${RUN_TAG}}
LOCAL_CONFIG=${LOCAL_CONFIG:-$REPO/cfgs/local/drivemoe_bench2drive_closed_loop.yaml}

cd "$REPO"
mkdir -p "$OUTPUT"
test -f "$LOCAL_CONFIG"

EXTRA_ARGS=()
if [ "${DRY_RUN:-0}" = "1" ]; then
    EXTRA_ARGS+=(--dry-run)
fi

python tools/eval.py \
    --config cfgs/drivemoe/bench2drive_closed_loop.yaml \
    --config "$LOCAL_CONFIG" \
    --output-dir "$OUTPUT" \
    "${EXTRA_ARGS[@]}"
