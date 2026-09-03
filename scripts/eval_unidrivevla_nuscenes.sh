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
conda activate cwmdrivevla-unidrivevla
set -u

REPO=${REPO:-/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA}
RUN_TAG=${RUN_TAG:-${JOB_ID:-full}}
OUTPUT=${OUTPUT:-$REPO/output/unidrivevla_nuscenes_${RUN_TAG}}
LOCAL_CONFIG=${LOCAL_CONFIG:-$REPO/cfgs/local/unidrivevla_nuscenes_val.yaml}
STP3_EVAL_CONFIG=${STP3_EVAL_CONFIG:-$REPO/cfgs/evaluation/nuscenes/planning_stp3_v1.yaml}
DETECTION_EVAL_CONFIG=${DETECTION_EVAL_CONFIG:-$REPO/cfgs/evaluation/nuscenes/detection_official_v1.yaml}
MAP_EVAL_CONFIG=${MAP_EVAL_CONFIG:-$REPO/cfgs/evaluation/nuscenes/map_official_v1.yaml}
MOTION_EVAL_CONFIG=${MOTION_EVAL_CONFIG:-$REPO/cfgs/evaluation/nuscenes/motion_official_v1.yaml}

cd "$REPO"
mkdir -p "$OUTPUT"
test -f "$LOCAL_CONFIG"
test -f "$STP3_EVAL_CONFIG"
test -f "$DETECTION_EVAL_CONFIG"
test -f "$MAP_EVAL_CONFIG"
test -f "$MOTION_EVAL_CONFIG"

torchrun \
    --nproc_per_node=$GPU_PER_NODE \
    --nnodes=$NNODES \
    --node_rank=$NODE_RANK \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    tools/eval.py \
    --config cfgs/unidrivevla/nuscenes_stage3_2b_inference.yaml \
    --config "$LOCAL_CONFIG" \
    --eval-config "$STP3_EVAL_CONFIG" \
    --eval-config "$DETECTION_EVAL_CONFIG" \
    --eval-config "$MAP_EVAL_CONFIG" \
    --eval-config "$MOTION_EVAL_CONFIG" \
    --output-dir "$OUTPUT"
