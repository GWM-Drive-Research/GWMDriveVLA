#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=${REPO:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
cd "$REPO"
if [[ -n "${CONDA_ACTIVATE:-}" ]]; then
    source "$CONDA_ACTIVATE"
    conda activate "${EVAL_CONDA_ENV:-gwmdrivevla-opendrivevla}"
fi
python_bin=${EVAL_PYTHON:-python}
CACHE_ROOT=${CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}}
export TORCH_HOME=${TORCH_HOME:-$CACHE_ROOT/torch}
export HF_HOME=${HF_HOME:-$CACHE_ROOT/huggingface}
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
source "$SCRIPT_DIR/lib/cluster_eval.sh"
configure_cluster_eval
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}
OUTPUT=${OUTPUT:-$REPO/output/opendrivevla_nuscenes_${RUN_TAG}}
ARGS=(--config "cfgs/opendrivevla/nuscenes_inference.yaml")
if [[ -n "${LOCAL_CONFIG:-}" ]]; then
    [[ -f "$LOCAL_CONFIG" ]] || { echo "Missing LOCAL_CONFIG: $LOCAL_CONFIG" >&2; exit 2; }
    ARGS+=(--config "$LOCAL_CONFIG")
fi
UNIAD_EVAL_CONFIG=${UNIAD_EVAL_CONFIG:-$REPO/cfgs/evaluation/nuscenes/planning_uniad_v1.yaml}
[[ -f "$UNIAD_EVAL_CONFIG" ]] || { echo "Missing UNIAD_EVAL_CONFIG: $UNIAD_EVAL_CONFIG" >&2; exit 2; }
ARGS+=(--eval-config "$UNIAD_EVAL_CONFIG")
STP3_EVAL_CONFIG=${STP3_EVAL_CONFIG:-$REPO/cfgs/evaluation/nuscenes/planning_stp3_v1.yaml}
[[ -f "$STP3_EVAL_CONFIG" ]] || { echo "Missing STP3_EVAL_CONFIG: $STP3_EVAL_CONFIG" >&2; exit 2; }
ARGS+=(--eval-config "$STP3_EVAL_CONFIG")
ARGS+=(--output-dir "$OUTPUT" "$@")
COMMAND=("$python_bin" -m torch.distributed.run
    --nproc_per_node="$GPU_PER_NODE" --nnodes="$NNODES"
    --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR"
    --master_port="$MASTER_PORT" tools/eval.py "${ARGS[@]}")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${COMMAND[@]}"; printf '\n'; exit 0
fi
exec "${COMMAND[@]}"
