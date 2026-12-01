#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=${REPO:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
cd "$REPO"
if [[ -n "${CONDA_ACTIVATE:-}" ]]; then
    source "$CONDA_ACTIVATE"
    conda activate "${EVAL_CONDA_ENV:-gwmdrivevla-unidrivevla}"
fi
python_bin=${EVAL_PYTHON:-python}
CACHE_ROOT=${CACHE_ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}}
export TORCH_HOME=${TORCH_HOME:-$CACHE_ROOT/torch}
export HF_HOME=${HF_HOME:-$CACHE_ROOT/huggingface}
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
RUN_TAG=${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}
OUTPUT=${OUTPUT:-$REPO/output/unidrivevla_bench2drive_closed_loop_${RUN_TAG}}
ARGS=(--config "cfgs/unidrivevla/bench2drive_closed_loop.yaml")
if [[ -n "${LOCAL_CONFIG:-}" ]]; then
    [[ -f "$LOCAL_CONFIG" ]] || { echo "Missing LOCAL_CONFIG: $LOCAL_CONFIG" >&2; exit 2; }
    ARGS+=(--config "$LOCAL_CONFIG")
fi
ARGS+=(--output-dir "$OUTPUT" "$@")
COMMAND=("$python_bin" tools/eval.py "${ARGS[@]}")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${COMMAND[@]}"; printf '\n'; exit 0
fi
exec "${COMMAND[@]}"
