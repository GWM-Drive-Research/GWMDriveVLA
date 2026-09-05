# Bench2Drive closed-loop evaluation

[Back to evaluation](5.evaluation.md) · [Back to README](../README.md)

The framework provides official CARLA 0.9.15 closed-loop routes for exactly two
released model combinations:

| Model | Dataset | Mode | Public experiment |
|---|---|---|---|
| DriveMoE | Bench2Drive 220-route split | closed loop | `cfgs/drivemoe/bench2drive_closed_loop.yaml` |
| UniDriveVLA 2B Stage-3 | Bench2Drive 220-route split | closed loop | `cfgs/unidrivevla/bench2drive_closed_loop.yaml` |

Both routes start through `tools/eval.py`, merge worker records, and calculate
the official route, ability, efficiency, and smoothness metrics in the same
invocation. There is no separate inference command or manual scoring step.

## Runtime boundary

Model definitions, policies, the pinned Leaderboard/ScenarioRunner runtime, PID
control, route parsing, and scoring are owned by this repository. Evaluation
does not import or execute repository `third_party/` code or the legacy
`GWMDriveVLAv1` tree.

CARLA itself remains an external installation. `SIMULATOR.ROOT` must point to a
complete CARLA 0.9.15 directory containing `CarlaUE4.sh`, maps, and
`PythonAPI/carla/agents`. Install the matching `carla==0.9.15` client package in
each model environment; the old Python 3.7 egg shipped in some CARLA archives is
not used by a Python 3.10 environment.

Install the optional simulator dependencies once:

```bash
pip install -e ".[simulation]"
```

UniDriveVLA also has one CUDA extension below its framework-owned model source.
Build it once per Python/PyTorch/CUDA ABI (and again only after that ABI changes):

```bash
conda activate cwmdrivevla-unidrivevla
bash scripts/build_unidrivevla_bench2drive_ops.sh
```

The builder detects the visible GPU architecture. If the environment's default
compiler is older than GCC 9, set matching `CC` and `CXX` paths explicitly. The
evaluation launcher checks for the resulting
`deformable_aggregation_ext*.so` before it starts any worker.

## Required local overrides

Machine paths belong in ignored files below `cfgs/local/`. The DriveMoE file
must set its official checkpoint/model assets, CARLA root, and route XML. The
UniDriveVLA file must additionally set the Qwen3-VL directory and the project
asset root containing detection, map, and motion anchors.

```yaml
# cfgs/local/unidrivevla_bench2drive_closed_loop.yaml
MODEL:
  ASSET_ROOT: /path/to/weights/UniDriveVLA
  ASSETS:
    PROJECT_ROOT: /path/to/unidrivevla/bench2drive/runtime
    VLM: Qwen3-VL-2B-Instruct
  CHECKPOINT: UniDriveVLA_Stage3_Bench2drive_2B.pt

SIMULATOR:
  ROOT: /path/to/CARLA_0.9.15
  BASE_RPC_PORT: 30000
  BASE_TM_PORT: 50000

CLOSED_LOOP:
  ROUTES: /path/to/bench2drive220.xml
```

The official Bench2Drive route XML embeds its scenario definitions; a separate
scenario JSON is not required. Each worker reserves three consecutive CARLA
ports plus one traffic-manager port, so choose base ranges that are free on
every node.

## Cluster commands

One node with eight GPUs:

```bash
export GPU_PER_NODE=8 NNODES=1 NODE_RANK=0
export MASTER_ADDR=127.0.0.1 MASTER_PORT=26787

bash scripts/eval_drivemoe_bench2drive_closed_loop.sh
# or
bash scripts/eval_unidrivevla_bench2drive_closed_loop.sh
```

For multiple nodes, run the same script on every node with the shared `NNODES`,
`MASTER_ADDR`, `MASTER_PORT`, and output directory, and set the node-local
`NODE_RANK`. The runner starts one isolated model worker and one owned CARLA
server per visible GPU. It does not use `torchrun` because CARLA workers are
independent simulator processes rather than one distributed model process.

Inspect route/GPU/port assignment without loading a model or starting CARLA:

```bash
DRY_RUN=1 GPU_PER_NODE=8 NNODES=1 NODE_RANK=0 \
  bash scripts/eval_unidrivevla_bench2drive_closed_loop.sh
```

The output directory contains `predictions.jsonl`, per-worker records and CARLA
logs below `workers/`, and final metric JSON files below `metrics/`. Rank zero
publishes metrics only after it sees the exact expected route set.

## Deliberate subset smoke tests

For diagnostics, add `CLOSED_LOOP.ROUTE_IDS` to an ignored local override and
set `EVALUATION.TASKS[0].PROTOCOLS[0].EXPECTED_ROUTE_COUNT` to the same number.
Subset output is a launch/parity diagnostic and must not be reported as the
official 220-route result. Remove both overrides for full evaluation.

Cancellation first asks every worker to unwind its policy and owned CARLA
process group. No broad `pkill` operation is used, so unrelated simulator jobs
are not targeted.
