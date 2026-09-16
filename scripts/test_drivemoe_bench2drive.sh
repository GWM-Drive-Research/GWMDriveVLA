#!/usr/bin/env bash
set -euo pipefail
export TEST_MODEL=drivemoe_bench2drive
export TEST_BASE_CONFIG=${TEST_BASE_CONFIG:-cfgs/drivemoe/bench2drive_open_loop_eval.yaml}
export TEST_EVAL_CONFIG=${TEST_EVAL_CONFIG:-cfgs/evaluation/bench2drive/action_drivemoe_v1.yaml}
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/lib/run_checkpoint_test.sh" "$@"
