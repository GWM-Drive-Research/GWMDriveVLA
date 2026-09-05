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
conda activate cwmdrivevla-unidrivevla
set -u

REPO=${REPO:-/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA}
RUN_TAG=${RUN_TAG:-${JOB_ID:-full}}
OUTPUT=${OUTPUT:-$REPO/output/unidrivevla_bench2drive_closed_loop_${RUN_TAG}}
LOCAL_CONFIG=${LOCAL_CONFIG:-$REPO/cfgs/local/unidrivevla_bench2drive_closed_loop.yaml}

cd "$REPO"
mkdir -p "$OUTPUT"
test -f "$LOCAL_CONFIG"
OPS_DIR=$REPO/cwmdrivevla/models/unidrivevla/bench2drive/projects/mmdet3d_plugin/ops
shopt -s nullglob
DEFORMABLE_EXTENSIONS=("$OPS_DIR"/deformable_aggregation_ext*.so)
shopt -u nullglob
if [ "${#DEFORMABLE_EXTENSIONS[@]}" -eq 0 ]; then
    printf '%s\n' \
        "missing deformable_aggregation_ext; run bash scripts/build_unidrivevla_bench2drive_ops.sh once in this environment" >&2
    exit 1
fi

EXTRA_ARGS=()
if [ "${DRY_RUN:-0}" = "1" ]; then
    EXTRA_ARGS+=(--dry-run)
fi

python tools/eval.py \
    --config cfgs/unidrivevla/bench2drive_closed_loop.yaml \
    --config "$LOCAL_CONFIG" \
    --output-dir "$OUTPUT" \
    "${EXTRA_ARGS[@]}"
