#!/usr/bin/env bash
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"
: "${TRAIN_TEST_PLAN:?Set TRAIN_TEST_PLAN to a JSON experiment plan}"
: "${TRAIN_TEST_OUTPUT_DIR:?Set TRAIN_TEST_OUTPUT_DIR to a new sequence output directory}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec "${TRAIN_SEQUENCE_PYTHON:-python}" tools/train_test_sequence.py \
  --plan "$TRAIN_TEST_PLAN" --output-dir "$TRAIN_TEST_OUTPUT_DIR"
