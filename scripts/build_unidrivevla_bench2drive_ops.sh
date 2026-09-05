#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=${REPO:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
OPS_DIR=$REPO/cwmdrivevla/models/unidrivevla/bench2drive/projects/mmdet3d_plugin/ops
PYTHON=${PYTHON:-python}

export MAX_JOBS=${MAX_JOBS:-8}
export FORCE_CUDA=1

test -f "$OPS_DIR/setup.py"

if ! command -v nvcc >/dev/null 2>&1; then
    printf '%s\n' "nvcc is unavailable; activate the UniDriveVLA CUDA environment first" >&2
    exit 1
fi

CXX_BIN=${CXX:-$(command -v x86_64-conda-linux-gnu-g++ || command -v g++ || true)}
if [ -z "$CXX_BIN" ]; then
    printf '%s\n' "no C++ compiler found; set CC and CXX to GCC 9 or newer" >&2
    exit 1
fi
CXX_MAJOR=$("$CXX_BIN" -dumpversion | cut -d. -f1)
if [ "$CXX_MAJOR" -lt 9 ]; then
    printf '%s\n' "UniDriveVLA CUDA ops require GCC 9 or newer; set CC and CXX explicitly" >&2
    exit 1
fi
export CXX=$CXX_BIN
if [ -z "${CC:-}" ]; then
    CC_CANDIDATE=${CXX_BIN%g++}gcc
    if [ ! -x "$CC_CANDIDATE" ]; then
        printf '%s\n' "cannot infer a matching C compiler; set CC explicitly" >&2
        exit 1
    fi
    export CC=$CC_CANDIDATE
fi

if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
    TORCH_CUDA_ARCH_LIST=$("$PYTHON" -c "import torch; major, minor = torch.cuda.get_device_capability(); print(f'{major}.{minor}')")
fi
export TORCH_CUDA_ARCH_LIST

cd "$OPS_DIR"
"$PYTHON" setup.py build_ext --inplace --force
"$PYTHON" -c "import sys, torch; sys.path.insert(0, '$OPS_DIR'); import deformable_aggregation_ext as ext; assert hasattr(ext, 'deformable_aggregation_forward'); assert hasattr(ext, 'deformable_aggregation_backward')"

printf '%s\n' "UniDriveVLA Bench2Drive CUDA ops are ready in $OPS_DIR"
