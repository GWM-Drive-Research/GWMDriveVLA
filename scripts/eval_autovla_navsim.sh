#!/usr/bin/env bash
set -eo pipefail

MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-26787}
NNODES=${WORLD_SIZE:-1}
NODE_RANK=${RANK:-0}
GPU_PER_NODE=${GPU_NUM_PER_NODE:-$(nvidia-smi -L | wc -l)}

# ================== cache dirs ==================
CACHE_ROOT=/file_system/goosefsx/whu/users/qian.zhou/.cache

# torch / torch hub
export TORCH_HOME=$CACHE_ROOT/torch

# huggingface 全家桶
export HF_HOME=$CACHE_ROOT/huggingface
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets

source /file_system/goosefsx/whu/users/qian.zhou/miniconda3/bin/activate
conda activate cwm-navsim-autovla
set -u

REPO=${REPO:-/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA}
RUN_TAG=${RUN_TAG:-${JOB_ID:-full}}
OUTPUT=${OUTPUT:-$REPO/output/autovla_navsim_${RUN_TAG}}
PREDICTIONS=$OUTPUT/predictions.jsonl

cd "$REPO"
mkdir -p "$OUTPUT"

torchrun \
    --nproc_per_node=$GPU_PER_NODE \
    --nnodes=$NNODES \
    --node_rank=$NODE_RANK \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    tools/inference.py \
    --config cfgs/autovla/navsim_inference.yaml \
    --config cfgs/cluster/autovla_navsim_eval.yaml \
    --output-dir "$OUTPUT"

# PDMS 只由主节点执行一次。
if [ "${NODE_RANK}" = "0" ]; then
    NUPLAN_MAPS_ROOT=/file_system/goosefsx/public_data/dataset/nuplan/dataset/maps \
    OPENSCENE_DATA_ROOT=/file_system/goosefsx/public_data/navsim_test/navsim-main/download \
    python tools/eval.py \
        --config cfgs/cluster/navsim_planning_pdms.yaml \
        --predictions "$PREDICTIONS" \
        --output "$OUTPUT/eval_pdms/metrics.json"
fi
