#!/usr/bin/env bash
# Evaluate an explicitly selected framework training checkpoint.
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo_root"
checkpoint=${TEST_CHECKPOINT:-}
[[ -n "$checkpoint" && -f "$checkpoint" ]] || { echo 'TEST_CHECKPOINT must name an existing framework checkpoint' >&2; exit 2; }
num_gpus=${GPU_NUM_PER_NODE:-1}
[[ "$num_gpus" =~ ^[1-9][0-9]*$ ]] || { echo 'GPU_NUM_PER_NODE must be positive' >&2; exit 2; }
output=${TEST_OUTPUT_DIR:-output/test_${TEST_MODEL}_$(date +%Y%m%d_%H%M%S)}
args=(--config "$TEST_BASE_CONFIG")
if [[ -n "${TEST_LOCAL_CONFIG:-}" ]]; then args+=(--config "$TEST_LOCAL_CONFIG"); fi
args+=(--checkpoint "$checkpoint" --output-dir "$output" --eval-config "$TEST_EVAL_CONFIG")
if [[ -n "${TEST_EVAL_CONFIG_2:-}" ]]; then args+=(--eval-config "$TEST_EVAL_CONFIG_2"); fi
export PYTHONPATH="$repo_root${TEST_EXTRA_PYTHONPATH:+:$TEST_EXTRA_PYTHONPATH}" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false TF_FORCE_GPU_ALLOW_GROWTH=true
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
python_bin=${TEST_PYTHON:-python}
if (( num_gpus > 1 )); then
  command=("$python_bin" -m torch.distributed.run --nnodes=1 --nproc_per_node="$num_gpus" --master_port="${MASTER_PORT:-26914}" tools/eval.py "${args[@]}")
else
  command=("$python_bin" tools/eval.py "${args[@]}")
fi
printf '[checkpoint-test] model=%s checkpoint=%s output=%s\n' "$TEST_MODEL" "$checkpoint" "$output"
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${command[@]}"; printf '\n'; exit 0; fi
mkdir -p -- "$(dirname -- "$output")"
mkdir -- "$output"  # Deliberately reject any existing evaluation output.
exec "${command[@]}"
