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
conda activate cwm-navsim-opendrivevla
set -u

REPO=${REPO:-/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA}
RUN_TAG=${RUN_TAG:-${JOB_ID:-full}}
OUTPUT=${OUTPUT:-$REPO/output/opendrivevla_nuscenes_${RUN_TAG}}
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
    --config cfgs/opendrivevla/nuscenes_inference.yaml \
    --config cfgs/cluster/opendrivevla_nuscenes_eval.yaml \
    --output-dir "$OUTPUT"

# UniAD/ST-P3 指标只由主节点执行一次。
if [ "${NODE_RANK}" = "0" ]; then
    python tools/eval.py \
        --config cfgs/evaluation/nuscenes/planning_uniad_v1.yaml \
        --predictions "$PREDICTIONS" \
        --output "$OUTPUT/eval_uniad/metrics.json"

    python tools/eval.py \
        --config cfgs/evaluation/nuscenes/planning_stp3_v1.yaml \
        --predictions "$PREDICTIONS" \
        --output "$OUTPUT/eval_stp3/metrics.json"
fi
