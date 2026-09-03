#!/usr/bin/env bash

# Resolve launcher parameters using node-level scheduler variables.  WORLD_SIZE
# and RANK describe worker processes after torchrun starts and must not be used
# as aliases for NNODES and NODE_RANK.
configure_cluster_eval() {
    MASTER_ADDR=${MASTER_ADDR:-localhost}
    MASTER_PORT=${MASTER_PORT:-26787}
    NNODES=${NNODES:-1}
    NODE_RANK=${NODE_RANK:-0}

    if [ -z "${GPU_PER_NODE:-}" ]; then
        if [ -n "${GPU_NUM_PER_NODE:-}" ]; then
            GPU_PER_NODE=$GPU_NUM_PER_NODE
        else
            GPU_PER_NODE=$(nvidia-smi -L | wc -l)
        fi
    fi

    export MASTER_ADDR MASTER_PORT NNODES NODE_RANK GPU_PER_NODE
}
