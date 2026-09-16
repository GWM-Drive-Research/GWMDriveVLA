#!/usr/bin/env bash
set -euo pipefail
export TEST_MODEL=autovla_navsim
export TEST_BASE_CONFIG=${TEST_BASE_CONFIG:-cfgs/autovla/navsim_inference.yaml}
export TEST_EVAL_CONFIG=${TEST_EVAL_CONFIG:-cfgs/local/navsim_planning_pdms.yaml}
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/lib/run_checkpoint_test.sh" "$@"
