#!/usr/bin/env bash
# Portable cluster wrapper. Model/data behavior belongs to the YAML and train.py.
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo_root"
python_bin=${TRAIN_PYTHON:-python}
num_gpus=${GPU_NUM_PER_NODE:-1}
max_steps=${TRAIN_MAX_STEPS:-${DEFAULT_TRAIN_STEPS:-100}}
epochs=${TRAIN_EPOCHS:-}
checkpoint_every=${TRAIN_CHECKPOINT_EVERY_STEPS:-0}
seed=${TRAIN_SEED:-42}
[[ "$num_gpus" =~ ^[1-9][0-9]*$ ]] || { echo 'GPU_NUM_PER_NODE must be positive' >&2; exit 2; }
[[ "$max_steps" =~ ^[1-9][0-9]*$ ]] || { echo 'TRAIN_MAX_STEPS must be positive' >&2; exit 2; }
[[ "$checkpoint_every" =~ ^[0-9]+$ ]] || { echo 'TRAIN_CHECKPOINT_EVERY_STEPS must be non-negative' >&2; exit 2; }
if [[ -n "$epochs" ]]; then
  [[ "$epochs" =~ ^[1-9][0-9]*$ ]] || { echo 'TRAIN_EPOCHS must be positive' >&2; exit 2; }
  [[ -z "${TRAIN_MAX_STEPS:-}" ]] || { echo 'Set TRAIN_EPOCHS or TRAIN_MAX_STEPS, not both' >&2; exit 2; }
fi
run_tag=${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}
output=${TRAIN_OUTPUT_DIR:-output/train_${TRAIN_MODEL}_${run_tag}}
args=(--config "$TRAIN_BASE_CONFIG")
if [[ -n "${TRAIN_LOCAL_CONFIG:-}" ]]; then
  [[ -f "$TRAIN_LOCAL_CONFIG" ]] || { echo "Missing local config: $TRAIN_LOCAL_CONFIG" >&2; exit 2; }
  args+=(--config "$TRAIN_LOCAL_CONFIG")
fi
args+=(--output-dir "$output" --seed "$seed" --checkpoint-every-steps "$checkpoint_every")
if [[ -n "$epochs" ]]; then args+=(--epochs "$epochs"); else args+=(--max-steps "$max_steps"); fi
if [[ -n "${TRAIN_RESUME:-}" ]]; then args+=(--resume "$TRAIN_RESUME"); fi
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$repo_root"
export TF_FORCE_GPU_ALLOW_GROWTH=true
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
if (( num_gpus > 1 )); then
  command=("$python_bin" -m torch.distributed.run --nnodes=1 --nproc_per_node="$num_gpus" --master_port="${MASTER_PORT:-26913}" tools/train.py "${args[@]}")
else
  command=("$python_bin" tools/train.py "${args[@]}")
fi
printf '[training-launch] model=%s gpus=%s epochs=%s optimizer_step_limit=%s seed=%s output=%s\n' "$TRAIN_MODEL" "$num_gpus" "${epochs:-unset}" "${TRAIN_MAX_STEPS:-$([[ -z "$epochs" ]] && echo "$max_steps" || echo unset)}" "$seed" "$output"
if [[ "${DRY_RUN:-0}" == 1 ]]; then printf '%q ' "${command[@]}"; printf '\n'; exit 0; fi
exec "${command[@]}"
