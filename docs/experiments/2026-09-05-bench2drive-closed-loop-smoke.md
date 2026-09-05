# Bench2Drive native closed-loop smoke record — 2026-09-05

## Scope

This record validates the current framework-owned CARLA path for the two
published closed-loop combinations:

- DriveMoE + Bench2Drive 220-route split;
- UniDriveVLA 2B Stage-3 + Bench2Drive 220-route split.

The runs below were deliberately stopped after the requested ten-minute launch
and stability window. They prove model/checkpoint construction, two independent
GPU workers, two independent CARLA instances, sensor-policy execution, and
scoped cancellation. They do **not** constitute a completed 220-route run,
official metric parity, or a paper-score reproduction.

## Environment and assets

- Validation checkout:
  `/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA-native-closed-loop-tdd2`
- CARLA:
  `/file_system/goosefsx/whu/users/qian.zhou/code/benchmarks/CARLA_0.9.15`
- Routes:
  `/file_system/goosefsx/whu/users/qian.zhou/code/benchmarks/Bench2Drive/leaderboard/data/bench2drive220.xml`
- DriveMoE environment/checkpoint:
  `cwmdrivevla-drivemoe` and `DriveMoE_base_bf16.pt`
- UniDriveVLA environment/checkpoint:
  `cwmdrivevla-unidrivevla` and `UniDriveVLA_Stage3_Bench2drive_2B.pt`
- UniDriveVLA ABI used for its framework-owned extension:
  Python 3.10, PyTorch 2.5.1, CUDA 12.4, GCC/G++ 11.2, H100 compute capability
  9.0.

Neither launcher imported or executed repository `third_party/` code or the
legacy `GWMDriveVLAv1` tree. The external CARLA installation supplied only the
simulator executable, maps, and Python agents package.

## Commands

The smoke-only local overrides selected route IDs `1711` and `1773` and changed
the expected route count to two. Those overrides were removed after testing;
the normal local files now select all 220 routes.

```bash
cd /file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA-native-closed-loop-tdd2

CUDA_VISIBLE_DEVICES=6,7 \
GPU_PER_NODE=2 NNODES=1 NODE_RANK=0 \
REPO=$PWD RUN_TAG=smoke_20260905d \
bash scripts/eval_drivemoe_bench2drive_closed_loop.sh

CUDA_VISIBLE_DEVICES=6,7 \
GPU_PER_NODE=2 NNODES=1 NODE_RANK=0 \
REPO=$PWD RUN_TAG=smoke_20260905h \
bash scripts/eval_unidrivevla_bench2drive_closed_loop.sh
```

Output directories:

- `output/drivemoe_bench2drive_closed_loop_smoke_20260905d`
- `output/unidrivevla_bench2drive_closed_loop_smoke_20260905h`

## Observations

| Run | Workers | CARLA ports | Stable wall time | Result |
|---|---:|---|---:|---|
| DriveMoE | 2 | two isolated CARLA instances | over 10 min | both checkpoints loaded and both GPU/CARLA workers remained active; no model, sensor, or controller exception before deliberate cancellation |
| UniDriveVLA | 2 | RPC 36320 and 36323 | 10 min 19 s | both checkpoints loaded and both GPU/CARLA workers remained active; route 1773 reached 30.34% before deliberate cancellation |

After SIGTERM, the parent, both model workers, their CARLA process groups, and
the reserved ports were checked and had all exited. Because the routes were
interrupted, the final merged `predictions.jsonl` and official metrics were
intentionally not produced for these two runs.

## Failures found and fixed during validation

1. The current UniDriveVLA source initially lacked its compiled
   `deformable_aggregation_ext`. A one-time framework-owned builder was added;
   the resulting `.so` imports in the target environment without V1 or
   `third_party` paths.
2. UniDriveVLA's first real frame exposed a Float/BFloat16 mismatch at the
   motion-refinement linear layers. Floating inputs are now aligned to each
   refiner's parameter dtype before invocation, with regression tests for both
   nesting and dtype behavior.
3. A package-level eager import produced a policy/control circular import under
   clean full-suite collection. Concrete policy imports are now lazy.
4. Worker shutdown was hardened so each worker owns and terminates only its own
   CARLA process group.

## Verification boundary

The framework suite completed with `752 passed, 1 skipped` after these fixes.
Final eight-worker dry-runs for both launchers each discovered all 220 routes,
created eight deterministic shards, and allocated non-overlapping CARLA RPC
ports with a stride of three (DriveMoE 36120--36141; UniDriveVLA
36320--36341). The full 220-route run remains a separate cluster job whose completed
`predictions.jsonl`, `metrics/index.json`, and protocol metric files are the
evidence required for an official score comparison.
