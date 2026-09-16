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

source /file_system/goosefsx/whu/users/qian.zhou/miniconda3/bin/activate || exit $?
conda activate "${TRAIN_CONDA_ENV:-cwmdrivevla-unidrivevla-b2d}" || exit $?
set -e
REPO=${REPO:-/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA}
cd "$REPO"

stage=${TRAIN_STAGE:-1}
[[ "$stage" == 1 || "$stage" == 2 ]] || { echo "TRAIN_STAGE must be 1 or 2" >&2; exit 2; }
TRAIN_MODEL=unidrivevla_bench2drive_2b
TRAIN_BASE_CONFIG=${TRAIN_BASE_CONFIG:-cfgs/unidrivevla/bench2drive_stage${stage}_2b.yaml}

# The scheduler variables and cache block above are intentionally unchanged.
[[ "$NNODES" =~ ^[1-9][0-9]*$ && "$GPU_PER_NODE" =~ ^[1-9][0-9]*$ ]] || {
    echo "WORLD_SIZE and GPU_NUM_PER_NODE must be positive integers" >&2; exit 2;
}
[[ "$NODE_RANK" =~ ^[0-9]+$ ]] && (( NODE_RANK < NNODES )) || {
    echo "RANK must be a node rank in [0, WORLD_SIZE)" >&2; exit 2;
}
if (( NNODES > 1 )); then
    [[ "$MASTER_ADDR" != localhost && "$MASTER_ADDR" != 127.0.0.1 ]] || {
        echo "Multiple nodes require the master node's reachable MASTER_ADDR" >&2; exit 2;
    }
    [[ -n "${RUN_TAG:-}${TRAIN_OUTPUT_DIR:-}" ]] || {
        echo "Multiple nodes require a shared RUN_TAG or TRAIN_OUTPUT_DIR" >&2; exit 2;
    }
fi
[[ -f "$TRAIN_BASE_CONFIG" ]] || { echo "Missing config: $TRAIN_BASE_CONFIG" >&2; exit 2; }

TRAIN_ARGS=()
if [[ -n "${TRAIN_LOCAL_CONFIG:-}" ]]; then
    [[ -f "$TRAIN_LOCAL_CONFIG" ]] || { echo "Missing config: $TRAIN_LOCAL_CONFIG" >&2; exit 2; }
    TRAIN_ARGS+=(--config "$TRAIN_LOCAL_CONFIG")
fi
if [[ -n "${TRAIN_EPOCHS:-}" && -n "${TRAIN_MAX_STEPS:-}" ]]; then
    echo "Use TRAIN_EPOCHS or TRAIN_MAX_STEPS, not both" >&2; exit 2
fi
if [[ -n "${TRAIN_EPOCHS:-}" ]]; then
    [[ "$TRAIN_EPOCHS" =~ ^[1-9][0-9]*$ ]] || { echo "TRAIN_EPOCHS must be positive" >&2; exit 2; }
    TRAIN_ARGS+=(--epochs "$TRAIN_EPOCHS")
elif [[ -n "${TRAIN_MAX_STEPS:-}" ]]; then
    [[ "$TRAIN_MAX_STEPS" =~ ^[1-9][0-9]*$ ]] || { echo "TRAIN_MAX_STEPS must be positive" >&2; exit 2; }
    TRAIN_ARGS+=(--max-steps "$TRAIN_MAX_STEPS")
fi
# Without these overrides, the YAML/model recipe determines training duration.
if [[ -n "${TRAIN_SEED:-}" ]]; then
    [[ "$TRAIN_SEED" =~ ^[0-9]+$ ]] || { echo "TRAIN_SEED must be non-negative" >&2; exit 2; }
    TRAIN_ARGS+=(--seed "$TRAIN_SEED")
fi
if [[ -n "${TRAIN_CHECKPOINT_EVERY_STEPS:-}" ]]; then
    [[ "$TRAIN_CHECKPOINT_EVERY_STEPS" =~ ^[0-9]+$ ]] || { echo "TRAIN_CHECKPOINT_EVERY_STEPS must be non-negative" >&2; exit 2; }
    TRAIN_ARGS+=(--checkpoint-every-steps "$TRAIN_CHECKPOINT_EVERY_STEPS")
fi
if [[ -n "${TRAIN_RESUME:-}" ]]; then
    [[ -f "$TRAIN_RESUME" ]] || { echo "Missing checkpoint: $TRAIN_RESUME" >&2; exit 2; }
    TRAIN_ARGS+=(--resume "$TRAIN_RESUME")
fi
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}
TRAIN_OUTPUT_DIR=${TRAIN_OUTPUT_DIR:-output/train_${TRAIN_MODEL}_${stage:-train}_${RUN_TAG}}
TRAIN_ARGS+=(--output-dir "$TRAIN_OUTPUT_DIR")

export PYTHONPATH="$REPO${TRAIN_EXTRA_PYTHONPATH:+:$TRAIN_EXTRA_PYTHONPATH}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TF_FORCE_GPU_ALLOW_GROWTH=true

LAUNCHER=(torchrun)
if [[ -n "${TRAIN_PYTHON:-}" ]]; then
    LAUNCHER=("$TRAIN_PYTHON" -m torch.distributed.run)
fi
COMMAND=("${LAUNCHER[@]}"
    --nproc_per_node="$GPU_PER_NODE"
    --nnodes="$NNODES"
    --node_rank="$NODE_RANK"
    --master_addr="$MASTER_ADDR"
    --master_port="$MASTER_PORT"
    tools/train.py
    --config "$TRAIN_BASE_CONFIG"
    "${TRAIN_ARGS[@]}"
    "$@"
)
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${COMMAND[@]}"; printf '\n'; exit 0
fi
exec "${COMMAND[@]}"
