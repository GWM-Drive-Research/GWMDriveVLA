# OpenStereo-style BaseTrainer refactor verification

Date: 2026-08-30

Merged code under test: `3237a3e` (`codex/integrate-remote-release`)

Refactor parent: `7820d3b`; concurrent evaluation-fix parent: `b1c9fbd`

Pre-refactor oracle: `0ffc0359b3691d1551952985d02cafdbb98c59c8`

This record separates dependency-light verification from real official-model
parity. A local unit test or startup smoke is not evidence that a paper metric
has been reproduced.

## Outcome

| Gate | Status | Evidence or blocker |
|---|---|---|
| Clean-checkout tracked test suite | pass | 322 tests passed and 1 optional-stack test skipped in 40.56 s |
| Real two-rank Gloo integration subset | pass | 3 tests passed in 14.04 s |
| Package, import, and CLI release gate | pass | editable install, four-model discovery, `train.py`, `inference.py`, `eval.py`, and installed `cwmdrivevla-eval` help all exited 0 |
| Source-containment audit | pass | no obsolete Trainer-dispatch symbols and no runtime repository-level `third_party` imports |
| Server checkout synchronization | not run | password-free SSH authentication failed; no source was transferred |
| Server dependency-light suite | not run | same authentication blocker |
| OpenDriveVLA + nuScenes, two GPUs, current/pre-refactor/upstream, 100 samples | not run | mandatory server/GPU gate was unreachable in this run |
| AutoVLA + NAVSIM | not run | tracked experiment and cluster script are present, but server assets and runtime could not be inspected |
| AutoVLA + nuScenes | not run | server checkpoint/export/runtime inventory could not be refreshed |
| DriveMoE + Bench2Drive open loop | not run | server Stage-2 checkpoint/window/runtime inventory could not be refreshed |
| UniDriveVLA Stage-3 2B + nuScenes | not run | server Stage-1 VLM, OccVAE, anchors, info/cache, and runtime inventory could not be refreshed |
| UniDriveVLA + Bench2Drive official result | not run | this is a CARLA 0.9.15 closed-loop gate, not an offline two-GPU info-PKL evaluation |

The earlier OpenDriveVLA 100/100 result is retained in
[`2026-08-29-opendrivevla-nuscenes-online-reader.md`](2026-08-29-opendrivevla-nuscenes-online-reader.md).
It predates this refactor candidate and therefore does not replace the missing
current-commit three-way parity run.

## Local evidence

Verification ran from a clean integration worktree at commit `3237a3e`, not
from the development worktree containing local files.

```text
tracked suite:       322 passed, 1 skipped in 40.56s
two-rank Gloo:       3 passed in 14.04s
trainer surface:     4 passed in 2.55s
available models:    ('autovla', 'drivemoe', 'opendrivevla', 'unidrivevla')
compileall:          pass
editable install:    pass
git diff --check:    pass
```

The skip is the OpenDriveVLA Shapely compatibility test when its optional map
stack is unavailable. The test runs normally in the method environment and no
production check was skipped.

The three real-process tests cover AutoVLA's distributed Lightning-service
bridge, prediction gathering/main-rank writing, and UniDriveVLA temporal-state
isolation. The UniDriveVLA device-placement regression additionally constructs
an eval-only distributed `BaseTrainer` on a non-CPU device and verifies that
parameters and buffers are moved by the common lifecycle. This is contract
coverage, not a substitute for CUDA/custom-operator execution.

## Server blocker

Target checkout and the previously identified OpenDriveVLA environment:

```text
/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA
/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-opendrivevla
```

The configured SSH identity was parsed with its complete user name. A fresh
non-interactive check returned `Permission denied (password)`, and no SSH agent
was available. Password material is intentionally not stored in this record or
passed through automation logs. Consequently, the server tree was not changed
and its current datasets, weights, GPU visibility, Python, PyTorch, and CUDA
versions were not re-inventoried.

## Mandatory OpenDriveVLA parity command

Once key/agent-based access is available, create a machine-local override that
sets the recorded paths plus the gate-only values below:

```yaml
DATALOADER:
  BATCH_SIZE: 1
  NUM_WORKERS: 0
  MAX_SAMPLES: 100
  SHUFFLE: false
  EVAL_SAMPLER: scene_contiguous
TRAINER:
  BROADCAST_MODEL_ON_INIT: false
```

Then run the current candidate on two GPUs:

```bash
REPO=/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA
OPENDRIVEVLA_ENV=/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-opendrivevla
cd "$REPO"
CUDA_VISIBLE_DEVICES=0,1 "$OPENDRIVEVLA_ENV/bin/torchrun" \
  --standalone --nproc_per_node=2 \
  tools/inference.py \
  --config cfgs/opendrivevla/nuscenes_inference.yaml \
  --config /path/to/opendrivevla_100_gate.yaml \
  --output-dir output/refactor_opendrivevla_nuscenes_2gpu_100
```

Run `0ffc0359b3691d1551952985d02cafdbb98c59c8` in a separate checkout and the
maintained upstream reference with the same checkpoint, ordered tokens,
precision/backend flags, and devices. Release parity requires all three to
cover the same 100 unique tokens, with 100/100 byte-identical generated answers
and 100/100 value-identical parsed trajectories. Record artifact hashes. Any
other result is a failure, not a tolerable numerical difference.

The public `nuscenes_inference.yaml` deliberately has no `MAX_SAMPLES`; formal
validation therefore defaults to the full split. The 100-sample limit belongs
only in this parity override.

## Conditional two-GPU startup commands

Each command needs a local override containing real paths and a small fixed
`DATALOADER.MAX_SAMPLES`. It must be compared with the corresponding maintained
official route before being called parity. The three environment paths below
are explicit placeholders because they could not be inventoried in this run;
verify and replace each one independently.

```bash
AUTOVLA_ENV=/path/to/verified/autovla/environment
DRIVEMOE_ENV=/path/to/verified/drivemoe/environment
UNIDRIVEVLA_ENV=/path/to/verified/unidrivevla/environment

# AutoVLA + NAVSIM navtest
"$AUTOVLA_ENV/bin/torchrun" --standalone --nproc_per_node=2 tools/inference.py \
  --config cfgs/autovla/navsim_inference.yaml \
  --config cfgs/cluster/autovla_navsim_eval.yaml \
  --config /path/to/autovla_navsim_smoke.yaml \
  --output-dir output/refactor_autovla_navsim_smoke

# AutoVLA + nuScenes SFT open-loop
"$AUTOVLA_ENV/bin/torchrun" --standalone --nproc_per_node=2 tools/inference.py \
  --config cfgs/autovla/nuscenes_sft_eval.yaml \
  --config /path/to/autovla_nuscenes_smoke.yaml \
  --output-dir output/refactor_autovla_nuscenes_smoke

# DriveMoE + Bench2Drive official open-loop action/router inference
"$DRIVEMOE_ENV/bin/torchrun" --standalone --nproc_per_node=2 tools/inference.py \
  --config cfgs/drivemoe/bench2drive_open_loop_eval.yaml \
  --config /path/to/drivemoe_bench2drive_smoke.yaml \
  --output-dir output/refactor_drivemoe_bench2drive_smoke

# UniDriveVLA final released Stage-3 2B + nuScenes
"$UNIDRIVEVLA_ENV/bin/torchrun" --standalone --nproc_per_node=2 tools/inference.py \
  --config cfgs/unidrivevla/nuscenes_stage3_2b_inference.yaml \
  --config /path/to/unidrivevla_nuscenes_smoke.yaml \
  --output-dir output/refactor_unidrivevla_nuscenes_smoke
```

AutoVLA NAVSIM has a tracked inference YAML and cluster launcher after the
concurrent evaluation-fix merge. It still needs the official NAVSIM scene
logs/sensor blobs (or its exact exported AutoVLA dataset), checkpoint,
codebook/Qwen assets, and official NAVSIM metric runtime.

DriveMoE needs the official Stage-2 checkpoint, matching horizon/conditioning,
official Bench2Drive window export, and `b2d_statistics.json`. UniDriveVLA 2B
needs the released Stage-1 Hugging Face snapshot, the final
`UniDriveVLA_Stage3_Nuscenes_2B.pt` overlay, `occvae_latest.pth`,
`kmeans_det_900.npy`, `kmeans_map_100.npy`, `kmeans_motion_6.npy`, nuScenes info,
and VAD temporal cache. The user-reported Stage-3 overlay location under
`/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints` was not independently
verified in this run.

UniDriveVLA Bench2Drive paper parity requires the official CARLA 0.9.15
leaderboard agent, PID controller, 220 route splits, final Bench2Drive Stage-3
weight, Stage-1 VLM snapshot, anchors, and closed-loop metric suite. An offline
framework construction smoke must remain labeled as such.

## Release interpretation

The refactor's local architecture and dependency-light gates pass. Real
two-GPU official-weight result consistency remains unverified for commit
`3237a3e` because the server could not be authenticated non-interactively. No
claim of four-model paper-metric consistency is made by this record.
