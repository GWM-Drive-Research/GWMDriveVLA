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
export HF_DATASETS_CACHE=$HF_HOME/datasets

source /file_system/goosefsx/whu/users/qian.zhou/miniconda3/bin/activate
conda activate cwmdrivevla-drivemoe
set -u

REPO=${REPO:-/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA}
RUN_TAG=${RUN_TAG:-${JOB_ID:-full}}
OUTPUT=${OUTPUT:-$REPO/output/drivemoe_bench2drive_${RUN_TAG}}
LOCAL_CONFIG=${LOCAL_CONFIG:-$REPO/cfgs/local/drivemoe_bench2drive_eval.yaml}
EVAL_CONFIG=${EVAL_CONFIG:-$REPO/cfgs/evaluation/bench2drive/action_drivemoe_v1.yaml}

cd "$REPO"
mkdir -p "$OUTPUT"
test -f "$LOCAL_CONFIG"
test -f "$EVAL_CONFIG"

torchrun \
    --nproc_per_node=$GPU_PER_NODE \
    --nnodes=$NNODES \
    --node_rank=$NODE_RANK \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    tools/eval.py \
    --config cfgs/drivemoe/bench2drive_open_loop_eval.yaml \
    --config "$LOCAL_CONFIG" \
    --eval-config "$EVAL_CONFIG" \
    --output-dir "$OUTPUT"
