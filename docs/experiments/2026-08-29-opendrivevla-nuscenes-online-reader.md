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

### Two-GPU 100-sample run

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

All 100 predictions parsed into six-point planning trajectories. The released
checkpoint generated rounded all-zero trajectories for 96 of these samples.
The official comparison below proves that the first such zero trajectory is
not a framework-only artifact; the other 95 would require additional upstream
sample-by-sample comparisons before assigning the same cause.

## Official-code parity check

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

This one-sample result validates exact output parity for the tested sample. It
does not, by itself, prove full-dataset metric parity; a full official val run
and official evaluator are still required for that stronger claim.

## Commands

Create a local override JSON containing the asset paths above and optionally:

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
