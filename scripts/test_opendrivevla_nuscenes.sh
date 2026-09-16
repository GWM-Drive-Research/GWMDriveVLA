#!/usr/bin/env bash
set -euo pipefail
export TEST_MODEL=opendrivevla_nuscenes
export TEST_BASE_CONFIG=${TEST_BASE_CONFIG:-cfgs/opendrivevla/nuscenes_inference.yaml}
export TEST_EVAL_CONFIG=${TEST_EVAL_CONFIG:-cfgs/evaluation/nuscenes/planning_uniad_v1.yaml}
export TEST_EVAL_CONFIG_2=${TEST_EVAL_CONFIG_2:-cfgs/evaluation/nuscenes/planning_stp3_v1.yaml}
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/lib/run_checkpoint_test.sh" "$@"
