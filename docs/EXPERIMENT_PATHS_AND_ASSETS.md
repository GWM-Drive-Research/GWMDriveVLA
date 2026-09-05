# Development-server experiment paths and assets

This is the path inventory for the current `qian.zhou` framework checkout. It
documents machine-local assets; none of the absolute paths below belongs in a
portable public experiment YAML.

## Code and environments

| Item | Development-server path |
|---|---|
| Current framework | `/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA` |
| Closed-loop validation checkout | `/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA-native-closed-loop-tdd2` |
| DriveMoE environment | `/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwmdrivevla-drivemoe` |
| UniDriveVLA environment | `/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwmdrivevla-unidrivevla` |
| AutoVLA environment | `/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-autovla` |
| OpenDriveVLA environment | `/file_system/goosefsx/whu/users/qian.zhou/miniconda3/envs/cwm-navsim-opendrivevla` |

`GWMDriveVLAv1` is a legacy framework tree. Current experiments must not import
from it or use binaries built inside it.

## Shared datasets and simulator

| Item | Development-server path |
|---|---|
| Public raw-data root | `/file_system/goosefsx/public_data/` |
| CARLA 0.9.15 | `/file_system/goosefsx/whu/users/qian.zhou/code/benchmarks/CARLA_0.9.15` |
| Bench2Drive runtime/repository | `/file_system/goosefsx/whu/users/qian.zhou/code/benchmarks/Bench2Drive` |
| Bench2Drive 220-route XML | `/file_system/goosefsx/whu/users/qian.zhou/code/benchmarks/Bench2Drive/leaderboard/data/bench2drive220.xml` |
| DriveMoE open-loop Bench2Drive data | `/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA/data/bench2drive/drivemoe_open_loop/Bench2Drive-Base` |
| UniDriveVLA Bench2Drive runtime assets | `/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA/data/bench2drive/unidrivevla/runtime` |

CARLA is deliberately external. Framework-owned model policies, the pinned
Leaderboard/ScenarioRunner runtime, route handling, record merging, and scoring
remain inside the current repository.

## Official weight roots

| Model | Development-server asset/checkpoint root |
|---|---|
| AutoVLA | `/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/AutoVLA` |
| OpenDriveVLA | `/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/OpenDriveVLA` |
| DriveMoE | `/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/DriveMoE` |
| UniDriveVLA | `/file_system/goosefsx/whu/users/qian.zhou/code/checkpoints/drivevla/UniDriveVLA` |

The two closed-loop checkpoints used by the current Bench2Drive launchers are:

- `DriveMoE/DriveMoE_base_bf16.pt`
- `UniDriveVLA/UniDriveVLA_Stage3_Bench2drive_2B.pt`

UniDriveVLA additionally uses `Qwen3-VL-2B-Instruct` plus detection, map, and
motion anchors from the runtime-asset directory above. Its
`deformable_aggregation_ext` CUDA binary is generated once in the current
framework source tree by `scripts/build_unidrivevla_bench2drive_ops.sh`; it is
not a downloadable checkpoint.

## Machine-local configuration

Keep the absolute paths in these ignored files:

- `cfgs/local/drivemoe_bench2drive_closed_loop.yaml`
- `cfgs/local/unidrivevla_bench2drive_closed_loop.yaml`

The committed experiment YAMLs remain portable. See
[`BENCH2DRIVE_CLOSED_LOOP.md`](BENCH2DRIVE_CLOSED_LOOP.md) for the launch and
failure-recovery procedure.
