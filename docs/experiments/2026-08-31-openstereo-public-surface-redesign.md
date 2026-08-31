# OpenStereo-style public surface redesign verification

Date: 2026-08-31

## Scope

This record verifies the redesign that makes the framework expose exactly two
public launchers:

- `tools/train.py` for training;
- `tools/eval.py` for distributed prediction plus scoring, prediction-only
  export, or offline rescoring.

Dataset inspection and strict parity probes live under `scripts/`. All
maintained model experiments use nested `DATA`, public YAML owns declarative
model settings, machine paths stay in ignored `cfgs/local/`, and executable
MMCV Python graphs are selected through stable internal recipes.

Verified source commit: `4208659` (`codex/integrate-remote-release`).

## Automated verification

PyTorch tests were run only in the development-machine environment:

```text
/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-opendrivevla
```

The complete set of 43 `tests/test_*.py` files was split alphabetically after
an unrelated long-running GooseFS I/O wait made a monolithic quiet run
non-diagnostic:

| Group | Result |
|---|---:|
| `test_[a-h]*.py` | 161 passed |
| `test_[i-p]*.py` | 110 passed |
| `test_[q-z]*.py` | 396 passed, 1 skipped |
| Total | 667 passed, 1 skipped |

Focused gates also passed independently:

- unified eval, public runner, cluster script, strict parity, and minimal
  custom-model tests: 278 passed;
- nested OpenDriveVLA/UniDriveVLA data/task regression: 120 passed, 1 skipped;
- public config/documentation/CLI contract: 16 passed.

## Two-GPU AutoVLA + NAVSIM smoke

The public eval command used two processes and a local two-sample override:

```bash
CUDA_VISIBLE_DEVICES=1,2 \
torchrun --standalone --nproc_per_node=2 tools/eval.py \
  --config cfgs/autovla/navsim_inference.yaml \
  --config cfgs/local/autovla_navsim_smoke.yaml \
  --eval-config cfgs/local/navsim_planning_pdms_smoke.yaml \
  --output-dir output/refactor_autovla_navsim_2gpu_4208659
```

Manifest evidence:

```text
backend=nccl, world_size=2, status=completed
sample_count=2, prediction_lines=2, evaluation_count=1
```

The rank-zero PDMS score completed in the same invocation. The two-sample
score was `0.8880338478485479`.

## Two-GPU OpenDriveVLA + nuScenes smoke

The public eval command used two processes, the released OpenDriveVLA weight,
the pinned online UniAD recipe, and a local four-sample override:

```bash
CUDA_VISIBLE_DEVICES=1,2 \
torchrun --standalone --nproc_per_node=2 tools/eval.py \
  --config cfgs/opendrivevla/nuscenes_inference.yaml \
  --config cfgs/local/opendrivevla_nuscenes_smoke.yaml \
  --eval-config cfgs/local/nuscenes_planning_uniad_smoke.yaml \
  --eval-config cfgs/local/nuscenes_planning_stp3_smoke.yaml \
  --output-dir output/refactor_opendrivevla_nuscenes_2gpu_4208659
```

Manifest evidence:

```text
backend=nccl, world_size=2, status=completed
sample_count=4, prediction_lines=4, evaluation_count=2
```

Both UniAD and ST-P3 metric JSON files and one metric index were written by
rank zero in the same invocation.

## Interpretation boundary

These small runs validate real two-GPU construction, official-weight loading,
distributed prediction/gathering, canonical export, and automatic scoring.
They are not full-split official metric reproductions and their numeric scores
must not be compared with paper tables. Strict official/integrated numerical
parity remains covered by the focused parity programs and their separate
experiment records.
