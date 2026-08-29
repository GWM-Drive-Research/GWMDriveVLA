# OpenDriveVLA + nuScenes online-reader smoke test

Date: 2026-08-29

## Goal

Verify that the unified framework can reproduce the official OpenDriveVLA
nuScenes input and inference path without precomputed UniAD feature `.pth`
files, and that multi-GPU inference produces a complete, non-duplicated
prediction set.

## Assets

- Framework: `/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA`
- Environment: `/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-opendrivevla`
- nuScenes root: `/file_system/goosefsx/public_data/nuScenes`
- Temporal val info: `/file_system/goosefsx/whu/users/ruijie.luo/code/CWMDriveVLA/CWMDriveVLA-feat-opendrivevla/data/infos/nuscenes_infos_temporal_val.pkl`
- Context cache: `/file_system/goosefsx/whu/users/ruijie.luo/code/CWMDriveVLA/CWMDriveVLA-feat-opendrivevla/data/nuscenes/cached_nuscenes_info.pkl`
- Official checkpoint: `/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/OpenDriveVLA/OpenDriveVLA-0.5B`

## Framework results

### One-sample end-to-end smoke test

- Status: completed
- Sample token: `30e55a3ec6184d8cb1944b39ba19d622`
- Output: `output/opendrivevla_nuscenes_online_smoke_20260829a/predictions.jsonl`
- The reader loaded the raw nuScenes cameras/maps and constructed the native
  UniAD input online; no per-sample UniAD feature cache was used.

### Superseded two-GPU 100-sample run

- GPUs: physical GPU 0 and 7
- Distributed backend: NCCL
- World size: 2
- Elapsed time, including two model loads and two nuScenes index builds:
  675.73 seconds
- Output rows: 100
- Unique sample tokens: 100
- Duplicate tokens: 0
- Manifest status: completed
- Prediction SHA-256:
  `ee298b7eacb5575e34927ef90dfb1a32e25b9df66e85b23320d45adcb6b055b72`
- Output: `output/opendrivevla_nuscenes_online_2gpu_100_20260829a/predictions.jsonl`

All 100 predictions parsed into six-point planning trajectories. This run used
the framework's former strided distributed sampler, so adjacent temporal frames
were split between ranks. It remains useful as a launch/coverage smoke test but
must not be used as official-parity evidence.

## Initial one-sample official-code parity check

The upstream entry point `drivevla/inference_drivevla.py` was run on the same
first sample with the same checkpoint, BF16, deterministic generation,
`vision_tower_test_mode=True`, SDPA, 512 maximum new tokens, and beam size 1.
Only environment-compatibility shims were applied for modern Matplotlib,
Lightning, and Shapely; the data preparation and inference algorithms were not
changed.

The framework and upstream entry point produced the byte-identical answer:

```text
[(-0.00,-0.00),(-0.00,-0.00),(-0.00,-0.00),(-0.00,-0.00),(-0.00,-0.00),(-0.00,-0.00)]
```

This one-sample result validated exact output parity for the tested sample, but
did not validate temporal multi-frame or multi-GPU behavior.

## Corrected 100-sample official parity check

The first 100 ordered validation samples contain three scenes with 39, 40, and
21 frames. The upstream `ContinuousSceneDistributedSampler` assigns the first
scene to rank 0 and the remaining two scenes to rank 1, giving a 39/61 split
with no scene overlap. The framework previously used a generic strided sampler,
which split every scene across ranks even though OpenDriveVLA carries previous
BEV and tracking state between frames.

The upstream entry point also enables cuDNN benchmarking, CUDA matmul TF32, and
cuDNN TF32 before inference. The framework previously inherited environment
defaults (`cudnn.benchmark=False`, `matmul.allow_tf32=False`) instead.

Before both corrections, an exact same-sample comparison against the completed
upstream 100-sample run produced 92/100 byte-identical answers and eight answer
differences. After adding the scene-contiguous evaluation sampler and matching
the official CUDA backend settings, the repeated framework run produced:

- Samples: 100 framework / 100 upstream, with identical token coverage
- Byte-identical generated answers: 100/100
- Numerically identical parsed trajectories: 100/100
- Framework elapsed time: 945.70 seconds on physical GPUs 0 and 7
- Upstream elapsed time: 963.40 seconds on the same physical GPUs
- Framework prediction SHA-256:
  `6dbd3ac284829e5c9edaa993e1c6decb9c38d7aee2a7cea25b1efc16d62c535a`
- Framework output:
  `output/opendrivevla_nuscenes_online_2gpu_100_official_backends_20260829/predictions.jsonl`
- Upstream output: `/tmp/opendrivevla_official_100_output.json`

The upstream subset harness only truncated `data_infos` and
`list_data_dict` after normal official dataset construction. It did not change
the upstream model, pipeline, collator, generation function, precision, or
sampler. The corrected 100-sample result establishes sampled inference parity;
full validation metric parity still requires a complete validation run and the
official evaluator.

The server test suite passed 26/26 tests after the corrections.

## Immutable pre-refactor integration oracle

The framework-side oracle is the immutable pre-refactor integration commit
`0ffc0359b3691d1551952985d02cafdbb98c59c8`. Run it from a separate detached
checkout so the migration worktree and its bundled package aliases cannot affect
the comparison:

```bash
cat >/tmp/opendrivevla_100_parity_override.json <<'JSON'
{
  "ROOT": "/file_system/goosefsx/public_data/nuScenes",
  "SOURCE": {
    "ANN_FILE": "/file_system/goosefsx/whu/users/ruijie.luo/code/CWMDriveVLA/CWMDriveVLA-feat-opendrivevla/data/infos/nuscenes_infos_temporal_val.pkl",
    "CONTEXT_CACHE": "/file_system/goosefsx/whu/users/ruijie.luo/code/CWMDriveVLA/CWMDriveVLA-feat-opendrivevla/data/nuscenes/cached_nuscenes_info.pkl"
  },
  "DATALOADER": {
    "BATCH_SIZE": 1,
    "NUM_WORKERS": 0,
    "SHUFFLE": false,
    "MAX_SAMPLES": 100
  },
  "MODEL": {
    "MODEL_PATH": "/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/OpenDriveVLA/OpenDriveVLA-0.5B"
  },
  "TRAINER": {
    "BROADCAST_MODEL_ON_INIT": false
  }
}
JSON
git worktree add --detach /tmp/GWMDriveVLA-opendrivevla-pre-refactor \
  0ffc0359b3691d1551952985d02cafdbb98c59c8
cd /tmp/GWMDriveVLA-opendrivevla-pre-refactor
CUDA_VISIBLE_DEVICES=0,7 conda run --no-capture-output \
  -p /file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-opendrivevla \
  torchrun --standalone --nproc_per_node=2 tools/inference.py \
  --config cfgs/opendrivevla/nuscenes_inference.yaml \
  --config /tmp/opendrivevla_100_parity_override.json \
  --output-dir output/opendrivevla_nuscenes_2gpu_pre_refactor
```

The explicit override is required in the immutable checkout because that
revision predates the tracked gate defaults. It supplies the recorded assets
and locks the same gate settings used by the migrated checkout.

## Commands

The corrected 100-sample gate requires these values; they are reproducibility
conditions, not optional tuning:

```json
{
  "DATALOADER": {
    "BATCH_SIZE": 1,
    "NUM_WORKERS": 0,
    "SHUFFLE": false,
    "MAX_SAMPLES": 100
  },
  "TRAINER": {
    "BROADCAST_MODEL_ON_INIT": false
  }
}
```

Single GPU:

```bash
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output \
  -p /file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-opendrivevla \
  python tools/inference.py \
  --config cfgs/opendrivevla/nuscenes_inference.yaml \
  --config /path/to/local_override.json \
  --output-dir output/opendrivevla_nuscenes_single
```

Two GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,7 conda run --no-capture-output \
  -p /file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-opendrivevla \
  torchrun --standalone --nproc_per_node=2 tools/inference.py \
  --config cfgs/opendrivevla/nuscenes_inference.yaml \
  --config /path/to/local_override.json \
  --output-dir output/opendrivevla_nuscenes_2gpu
```

Choose GPUs according to current free memory rather than assuming that GPU 0
and 7 are always available.
