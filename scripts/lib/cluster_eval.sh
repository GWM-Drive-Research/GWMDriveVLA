#!/usr/bin/env bash
# Node-level settings; torchrun owns process-level RANK and WORLD_SIZE.
configure_cluster_eval() {
    MASTER_ADDR=${MASTER_ADDR:-localhost}
    MASTER_PORT=${MASTER_PORT:-26787}
    NNODES=${NNODES:-1}
    NODE_RANK=${NODE_RANK:-0}
    GPU_PER_NODE=${GPU_PER_NODE:-${GPU_NUM_PER_NODE:-1}}
    [[ "$NNODES" =~ ^[1-9][0-9]*$ && "$GPU_PER_NODE" =~ ^[1-9][0-9]*$ ]] || {
        echo 'NNODES and GPU_PER_NODE must be positive integers' >&2; return 2;
    }
    [[ "$NODE_RANK" =~ ^[0-9]+$ ]] && (( NODE_RANK < NNODES )) || {
        echo 'NODE_RANK must be in [0, NNODES)' >&2; return 2;
    }
    if (( NNODES > 1 )); then
        [[ "$MASTER_ADDR" != localhost && "$MASTER_ADDR" != 127.0.0.1 ]] || {
            echo 'Multiple nodes require a reachable MASTER_ADDR' >&2; return 2;
        }
        [[ -n "${RUN_TAG:-}${OUTPUT:-}" ]] || {
            echo 'Multiple nodes require a shared RUN_TAG or OUTPUT' >&2; return 2;
        }
    fi
    export MASTER_ADDR MASTER_PORT NNODES NODE_RANK GPU_PER_NODE
}
