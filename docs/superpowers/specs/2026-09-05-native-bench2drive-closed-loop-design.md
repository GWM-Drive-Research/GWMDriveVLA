# Native Bench2Drive Closed-Loop Evaluation Design

## Goal

Add complete, multi-GPU Bench2Drive closed-loop evaluation for DriveMoE and
UniDriveVLA without importing, executing, or resolving any code below the
repository's `third_party/` directory at runtime.

The only external simulator dependency is an installed CARLA 0.9.15 tree. Model
weights, route XML files, scenario annotations, maps, and result directories are
runtime assets and remain outside the Python package.

## Non-negotiable boundaries

- Both evaluations start through the existing public entry point,
  `tools/eval.py`.
- Cluster shell scripts contain environment activation and scheduler wiring only;
  model, simulator, routing, and scoring behavior lives in Python and YAML.
- Runtime code must not import or execute files from `third_party/`.
- Runtime code may start `${CARLA_ROOT}/CarlaUE4.sh` and import the CARLA 0.9.15
  Python API installed in the selected Conda environment.
- DriveMoE and UniDriveVLA must be built from `cwmdrivevla.models`, using the
  framework's checkpoint loaders and processors.
- Route scoring must finish in the same invocation as simulation. Users do not
  run a separate manual scoring command.
- The existing offline dataset evaluation behavior of `tools/eval.py` remains
  unchanged.
- No implementation or asset is read from the legacy `v1/` tree.

## Why this is a framework subsystem

Closed-loop evaluation is not ordinary distributed inference. Every worker owns
an independent CARLA server, traffic manager, route shard, model process, and
result file. `torchrun` would make workers join one distributed inference job and
does not provide the process isolation required by CARLA.

The framework therefore needs a simulator backend alongside its existing
dataset-backed evaluator. `tools/eval.py` remains the single user entry point and
dispatches to the simulator backend when `EVALUATION.MODE` is `closed_loop`.

## Package structure

```text
cwmdrivevla/
  simulation/
    __init__.py
    contracts.py
    process.py
    bench2drive/
      __init__.py
      runner.py
      worker.py
      routes.py
      sensors.py
      agent.py
      control.py
      result_adapter.py
      leaderboard/
        evaluator.py
        route_indexer.py
        scenario_manager.py
        statistics.py
        scenarios/
        srunner/
  models/
    drivemoe/
      closed_loop_policy.py
    unidrivevla/
      closed_loop_policy.py

cfgs/
  evaluation/bench2drive/
    drivemoe_closed_loop.yaml
    unidrivevla_closed_loop.yaml

scripts/
  eval_drivemoe_bench2drive_closed_loop.sh
  eval_unidrivevla_bench2drive_closed_loop.sh
```

`leaderboard/` contains the minimal Bench2Drive protocol runtime needed to load
routes, construct scenarios, attach sensors, tick the world, record infractions,
and write route statistics. It is packaged as CWMDriveVLA code, with upstream
provenance and license notices preserved. It has no path fallback to an external
Bench2Drive checkout.

## Core interfaces

### Simulator configuration

The unified configuration adds a closed-loop block:

```yaml
EVALUATION:
  MODE: closed_loop
  BACKEND: bench2drive

SIMULATOR:
  NAME: carla
  VERSION: "0.9.15"
  ROOT: /path/to/CARLA_0.9.15
  STARTUP_TIMEOUT_SECONDS: 120
  SHUTDOWN_TIMEOUT_SECONDS: 30
  BASE_RPC_PORT: 30000
  BASE_TM_PORT: 50000

CLOSED_LOOP:
  ROUTES: /path/to/bench2drive220.xml
  SCENARIOS: /path/to/bench2drive_scenarios.json
  ROUTE_METADATA: /path/to/route_metadata.json
  OUTPUT_DIR: output/bench2drive
  RESUME: true
  REPETITIONS: 1
  TASKS_PER_GPU: 1
```

Machine paths belong in `cfgs/local/*.yaml` overrides and are not committed as
public defaults.

### Policy contract

`ClosedLoopPolicy` separates the simulator from model-specific input and output
semantics:

```python
class ClosedLoopPolicy(Protocol):
    def sensor_spec(self) -> Sequence[Mapping[str, object]]: ...
    def reset(self, route: RouteContext) -> None: ...
    def step(self, frame: SensorFrame) -> VehicleCommand: ...
    def close(self) -> None: ...
```

The generic Bench2Drive agent owns lifecycle, route context, sensor buffering,
and exception reporting. DriveMoE and UniDriveVLA policies only perform the
model-specific conversion from canonical sensor history to framework model
input, call the integrated model, and convert its trajectory into a
`VehicleCommand` through the configured controller.

This keeps new model integration small: models that already emit the canonical
planning trajectory can use the default trajectory policy; only models with
special temporal state or output decoding implement a specialized policy.

### Framework model loading

Each worker loads one model on exactly one visible GPU. It uses the same model
builder, configuration loader, processor, and checkpoint translation used by
dataset evaluation. Closed-loop policies must not instantiate copied upstream
model classes directly.

DriveMoE preserves its official 11-frame sensor history, two-frame inference
cadence, coordinate normalization, and PID limits. UniDriveVLA preserves its
official camera calibration, temporal memory reset, command encoding, planning
head selection, and PID behavior. These semantics are expressed by framework
policy code and YAML values, and parity-tested against frozen official fixtures.

## Multi-GPU and multi-node execution

The scheduler exposes `GPU_PER_NODE`, `NNODES`, `NODE_RANK`, `MASTER_ADDR`, and
`MASTER_PORT`. The closed-loop runner computes stable global worker IDs:

```text
global_worker_id = NODE_RANK * GPU_PER_NODE + local_gpu_id
global_worker_count = NNODES * GPU_PER_NODE
```

Routes are sorted by route ID and divided deterministically across all global
workers. `TASKS_PER_GPU` optionally creates multiple sequential route shards per
GPU; it never starts multiple model processes on the same GPU concurrently by
default. Each active worker receives unique ports derived from the job-scoped
base ports and global worker ID.

Each worker performs the following lifecycle:

1. Validate its CARLA executable, route files, annotations, model config, and
   checkpoint before starting a process.
2. Start one headless CARLA server in its own process group.
3. Wait for the RPC port to become ready with a bounded timeout.
4. Run assigned routes with one framework policy instance.
5. Write one atomic worker result file and completion marker.
6. Terminate only the CARLA process group that it created.

Workers never use broad `pkill` commands. Failed routes are recorded with their
error and can be resumed without rerunning completed routes.

## Result flow and scoring

Worker route output is normalized immediately to canonical prediction records:

```json
{
  "sample_id": "route-id",
  "predictions": {
    "closed_loop": {
      "route_id": "route-id",
      "status": "Completed",
      "score_composed": 0.0,
      "score_route": 0.0,
      "infractions": {},
      "telemetry": {}
    }
  }
}
```

All nodes write into the shared output directory. Rank zero waits for the exact
set of expected worker completion markers, merges records in route-ID order, and
runs the existing `Bench2DriveClosedLoopEvaluator`. The final output contains:

- canonical `predictions.jsonl`;
- per-worker logs and route result files;
- framework `metrics/index.json` and metric JSON;
- a run manifest containing configs, checkpoint metadata, route coverage,
  worker/GPU/port assignments, failures, and simulator version.

Scoring is performed once by rank zero after all required routes finish. It does
not reserve an extra GPU because the official closed-loop aggregation is scalar
route-statistics computation.

## Shell launchers

The two public scripts follow the current cluster convention. They activate the
model environment, configure cache directories, load scheduler variables, and
invoke `tools/eval.py` with the relevant public YAML plus a required local path
override. They do not contain model-specific logic and do not call `torchrun`.

Both scripts support `DRY_RUN=1`. Dry-run resolves configuration, route shards,
GPU assignments, ports, CARLA paths, checkpoint paths, and output paths without
starting CARLA or loading a model.

## Error handling and recovery

- Configuration errors fail before any CARLA process starts.
- A port collision reports the exact worker and port instead of selecting a
  random replacement that would make runs irreproducible.
- CARLA startup and shutdown have bounded timeouts.
- Signals and Python exceptions trigger scoped process-group cleanup.
- A failed route remains visible in the manifest and worker output.
- Resume mode skips only route results whose identity, configuration digest,
  checkpoint digest, and simulator version match the current run.
- Rank zero refuses to publish full metrics when expected route coverage is
  incomplete; partial diagnostics remain available.

## Third-party independence enforcement

Automated tests enforce all of the following:

- imports under `cwmdrivevla.simulation` and both closed-loop policies succeed
  after the repository `third_party/` directory is renamed or absent;
- committed configs and launchers contain no runtime `third_party` path;
- no subprocess command resolves below `third_party/`;
- the CARLA executable is resolved only from `SIMULATOR.ROOT`;
- both policies instantiate models through `cwmdrivevla.models`;
- a dry-run covers deterministic route sharding, unique ports, and multi-node
  worker IDs without CARLA installed;
- frozen sensor, trajectory, control, and route-score fixtures reproduce the
  official implementations within explicit numeric tolerances;
- malformed assets, startup timeouts, worker failures, incomplete route
  coverage, and resume mismatches produce actionable failures.

## Verification levels

1. Pure unit tests run without CARLA or GPU.
2. Dry-run tests validate an eight-GPU and a two-node configuration.
3. Development-machine smoke tests run one route per model on two GPUs with two
   independent CARLA servers.
4. A small fixed route subset compares framework route controls and scores with
   frozen official reference artifacts.
5. Full cluster evaluation runs all 220 routes and records the exact command,
   assets, weights, simulator build, and framework commit.

## Deliverables

The feature is complete only when both model launchers run without `third_party/`
present, the development-machine two-GPU smoke tests complete, all framework
tests pass, and the correct cluster commands and required asset paths are
documented.
