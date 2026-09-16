# MindDrive integration: 0.5B Bench2Drive

Status: inference candidate, not a completed training or closed-loop reproduction.
Originally based on `codex/fix-release-readiness` at `0d2f393`, on branch
`feat/recogdrive-minddrive-integration`; migrated unchanged onto the v2 baseline.

## Source and boundaries

- Official code: <https://github.com/xiaomi-mlab/MindDrive>.
- Pinned revision: `1a4085dab1c20895a0c8d2b67b4f8e65712fa8de`, imported 2026-09-06.
- Paper: <https://arxiv.org/abs/2512.13636>.
- Code license and modifications: `cwmdrivevla/models/minddrive/{LICENSE,NOTICE}`.
- Native source/configs: `cwmdrivevla/models/minddrive/native/`.

The integration owns only Model/Processor conversion and native construction.
The existing shared `BaseTrainer` owns prediction/export and runtime setup.
No shared model registry, model-specific dataset, new CLI, or AutoVLA edits
were introduced. Upstream internal builders remain internal to its network.

Implemented: fixed 0.5B inference recipe, strict checkpoint loading, native
image/prompt pipeline, native forward, temporal memory reset and canonical
trajectory export. `get_loss` preserves a supplied native scalar for contract
checks, but both construction in train mode and a training forward fail clearly.

Not implemented: canonical IL supervision, Chat-B2D-plus QA/path/safety label
packing, online PPO rollout, or the CARLA policy/controller. Do not label this
as trainable, as official DS/SR reproduction, or as a new maintained benchmark
result. The 3B/Qwen2.5 recipe is deliberately not exposed in this first pass.

## Assets and dedicated environment

The official asset repository is
<https://huggingface.co/poleyzdk/Minddrive/tree/main>. For this recipe obtain
`minddrive_rltrain.pth` and the complete `llava-qwen2-0.5b/` directory; keep both
under `weights/minddrive` or override `MODEL.ASSET_ROOT`. Do not download the
3B files for this recipe. Record actual HF revision and SHA256 before execution.
No model weights or Bench2Drive data were downloaded by this change.

Code, derived VLM/checkpoints and datasets have separate terms. Preserve all
embedded third-party notices. The root Apache-2.0 code license does not grant
commercial rights to Bench2Drive data; review the official dataset/model terms
for the planned use before distributing assets or derivatives.

MindDrive ships a **custom MMCV** with CUDA operators. Use a new server conda
environment and a dedicated process. Never install it into the working
AutoVLA/OpenDriveVLA/UniDriveVLA environment. `activate_native()` refuses any
already-loaded foreign `mmcv` module rather than overwriting it.

The upstream installation recipe uses Python 3.8 and Torch 2.4.1/cu118; this
framework requires Python >=3.10. Its preserved requirements also pin
`numpy==1.23.0` and `numba==0.48.0`, which cannot simply be applied to this
framework environment. **Resolving and testing a Python >=3.10 CUDA environment
is an outstanding gate**, not an already-verified installation command.

After resolving compatible Torch/CUDA/NVCC, FlashAttention, transformers/peft
and native dependencies in that isolated environment, build the bundled source:

```bash
python -m pip install -e . --no-deps
cd cwmdrivevla/models/minddrive/native
python setup.py build_ext --inplace
```

The build belongs on the GPU server, not this Mac. `_ext.*.so` must resolve
inside this model's own `native/mmcv` directory; the package includes its
C++/CUDA headers and sources. Existing binary extensions from another model
are not compatible evidence. If a build or import fails, record the first full
traceback and version manifest; do not patch other model environments.
Legacy Runner imports were made lazy so inference hooks do not pull in the
unintegrated CARLA/PPO environment. Model mathematics were not changed.

Loading defaults to `weights_only=True` plus strict key/shape validation.
Known `module.` prefixes and training-only value-network tensors are handled
explicitly. `MODEL.TRUST_CHECKPOINT: true` opts into Python deserialization
only for an inspected official file; unknown assets must not use that switch.

## Shared input and canonical output

Use the existing Bench2Drive `SOURCE.TYPE: info` reader with native-style info
records, six RGB camera paths and actual calibration/pose metadata. Camera order:
`CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`, `CAM_BACK`, `CAM_BACK_LEFT`,
`CAM_BACK_RIGHT`. This adapter does not modify that shared reader.

`processor.py` validates image/calibration/projection completeness, finite
4x4 transforms, six-way navigation command, scene ID and timestamp. It converts
RGB to native BGR and composes the LiDAR-world pose from the canonical ego
pose and `lidar_to_ego`. The field named `sensors.lidar` supplies calibration;
the native 0.5B recipe does not consume point-cloud observations.

It then uses the original resize/normalize/tokenizer pipeline and original
custom collate. Ground-truth trajectory and future labels are not used during
prediction. Upstream collects `can_bus` but does not consume it on this recipe;
the wrapper removes that unused collection entry rather than synthesizing data.

Native `pts_bbox.ego_fut_preds` is **already cumulative positions**, not raw
displacements. Convert axes once, without a second cumulative sum:

- `planning.trajectory`: `[6,2]`, absolute forward/left positions, 0.5 s interval.
- `aux.path_trajectory`: `[20,2]`, forward/left **spatial path**, not another
  timed six-step trajectory; needed by a future native controller adapter.
- `aux.native_text_out`: original Q/A records, possibly empty; no invented CoT.

Require `BATCH_SIZE: 1`, `SHUFFLE: false`, one process and chronological frames.
Both native memory heads reset on scene change, timestamp rewind/repeat and
after a failed forward. Missing outputs or incompatible shapes fail rather
than returning zero trajectories. No arbitrary interpolation is applied.

## First real prediction gate

After environment/asset readiness, run from the project root. Store local
paths in ignored `cfgs/local/minddrive.yaml`:

```yaml
MODEL:
  ASSET_ROOT: /absolute/server/weights/minddrive
DATA:
  SOURCE:
    ROOT: /absolute/server/bench2drive
    ANN_FILE: /absolute/server/bench2drive/infos/b2d_infos_val.pkl
DATALOADER:
  MAX_SAMPLES: 2
```

```bash
python tools/eval.py --config cfgs/minddrive/bench2drive_inference.yaml \
  --config cfgs/local/minddrive.yaml --predict-only \
  --output-dir output/minddrive/smoke
```

This exports open-loop predictions only. A successful command is **not** a
Bench2Drive closed-loop score. CARLA needs the original controller to use
both the timed trajectory and the spatial path, actual speed, navigation and
the simulator lifecycle. No `--eval-config` claiming official MindDrive DS/SR
is supplied until that policy/controller is integrated and tested.

## Validation and handoff

See the dated [validation record](experiments/2026-09-06-recogdrive-minddrive-integration.md)
for executed checks, environment and baseline failures.

Local tests: `python -m pytest -q tests/test_minddrive_integration.py
tests/test_new_vla_checkpoint.py`. They check packing, geometry, native output
contracts, strict weights, state reset and namespace protection with synthetic
inputs/test doubles. They do not execute MindDrive's full CUDA network or load
the official checkpoint. There is no CPU or dummy production fallback.

Next owner tasks, in order:

1. Resolve the dedicated environment and build the bundled CUDA ops. Save
   Python/Torch/CUDA/NVCC versions, `pip freeze`, GPU details and build output.
2. Strict-load the released 0.5B checkpoint, run two real contiguous frames,
   then test a scene transition. Preserve full logs and prediction JSONL.
3. Compare original and wrapper pipeline tensors, prompts, generated native
   tokens, six timed positions and twenty path positions on 100 fixed samples.
   Seed Python, NumPy and Torch in both processes; the native pipeline has
   random choices: set `RUN.SEED` explicitly for the shared prediction CLI,
   and match the same seeding boundary in the official runner.
4. Only after parity, add a MindDrive CARLA policy with the original path-aware
   controller, validate mini routes, then full Bench2Drive with route-level logs.
5. Separately scope IL/PPO data supervision and shared-runtime integration;
   do not substitute trajectory MSE for the original language/decision losses.
