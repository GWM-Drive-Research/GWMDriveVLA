# Native Bench2Drive Closed-Loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add framework-owned, multi-GPU Bench2Drive closed-loop evaluation for DriveMoE and UniDriveVLA without importing or launching code from `third_party/` or `GWMDriveVLAv1/`.

**Architecture:** `tools/eval.py` remains the only public evaluation entry. A new simulation dispatcher selects the Bench2Drive runtime, builds the integrated model and processor through public factories, shards routes deterministically across local or multi-node GPU workers, owns one CARLA process per worker, writes canonical route records, merges them on rank zero, and immediately invokes the existing closed-loop evaluator. CARLA 0.9.15 is an external machine dependency referenced by YAML.

**Tech Stack:** Python, PyTorch distributed environment variables, CARLA 0.9.15 Python API, PyYAML, pytest, shell launchers.

**Spec:** `docs/superpowers/specs/2026-09-05-native-bench2drive-closed-loop-design.md`

## Global Constraints

- Runtime imports and subprocess commands must not reference `third_party/` or `GWMDriveVLAv1/`.
- Keep CARLA and simulator dependencies optional and lazily imported so offline evaluation remains usable.
- Never use broad process termination; every worker stops only the process it started.
- Use one deterministic global worker ID and unique RPC/traffic-manager ports per worker.
- The normal command performs simulation, merge, and scoring; `--dry-run` validates assets and prints the launch plan without starting CARLA.
- Preserve official preprocessing, temporal state, control cadence, and checkpoint semantics for both models.

---

## Task 1: Public model construction and simulation dispatch

**Files:**

- Modify: `cwmdrivevla/models/__init__.py`
- Modify: `cwmdrivevla/models/discovery.py`
- Modify: `cwmdrivevla/evaluation/cli.py`
- Create: `cwmdrivevla/simulation/__init__.py`
- Create: `cwmdrivevla/simulation/registry.py`
- Test: `tests/test_model_factory.py`
- Test: `tests/test_simulation_dispatch.py`

- [x] Write failing tests for public `build_model`/`build_processor` factories and `EVALUATION.RUNTIME: simulation` dispatch.
- [x] Run the focused tests and confirm they fail for the expected missing APIs.
- [x] Implement device-aware model/processor construction without creating a trainer, optimizer, dataloader, or scheduler.
- [x] Add lazy simulation runtime lookup and route `tools/eval.py` through it only when requested by config.
- [x] Re-run focused tests and commit.

## Task 2: Worker topology and owned CARLA processes

**Files:**

- Create: `cwmdrivevla/simulation/bench2drive/__init__.py`
- Create: `cwmdrivevla/simulation/bench2drive/topology.py`
- Create: `cwmdrivevla/simulation/bench2drive/carla_process.py`
- Test: `tests/simulation/bench2drive/test_topology.py`
- Test: `tests/simulation/bench2drive/test_carla_process.py`

- [x] Write failing tests for global worker IDs, deterministic route partitioning, port allocation, command construction, readiness timeout, and process-local shutdown.
- [x] Implement topology from `NODE_RANK`, `NNODES`, `LOCAL_WORLD_SIZE`/`GPU_PER_NODE`, and local worker index.
- [x] Implement a CARLA process context manager that records its own PID, waits for its RPC port, and terminates only that process tree.
- [x] Re-run focused tests and commit.

## Task 3: Framework-owned Bench2Drive runtime core

**Files:**

- Create: `cwmdrivevla/simulation/bench2drive/runtime/__init__.py`
- Create: `cwmdrivevla/simulation/bench2drive/runtime/routes.py`
- Create: `cwmdrivevla/simulation/bench2drive/runtime/scenario.py`
- Create: `cwmdrivevla/simulation/bench2drive/runtime/sensors.py`
- Create: `cwmdrivevla/simulation/bench2drive/runtime/statistics.py`
- Create: `cwmdrivevla/simulation/bench2drive/runtime/NOTICE.md`
- Test: `tests/simulation/bench2drive/test_routes.py`
- Test: `tests/simulation/bench2drive/test_statistics.py`

- [x] Write failing fixture-based tests for route XML parsing, scenario JSON loading, sensor packet conversion, infraction capture, and official score formula parity.
- [x] Implement the minimal runtime needed by Bench2Drive routes using package-relative framework imports only.
- [x] Record upstream provenance and applicable licenses in `NOTICE.md` while keeping implementation owned by this repository.
- [x] Re-run focused tests and commit.

## Task 4: Common closed-loop policy, navigation, and control

**Files:**

- Create: `cwmdrivevla/simulation/bench2drive/policies/__init__.py`
- Create: `cwmdrivevla/simulation/bench2drive/policies/base.py`
- Create: `cwmdrivevla/simulation/bench2drive/navigation.py`
- Create: `cwmdrivevla/simulation/bench2drive/control.py`
- Test: `tests/simulation/bench2drive/test_policy_contract.py`
- Test: `tests/simulation/bench2drive/test_control.py`

- [x] Write failing tests for `sensor_spec`, `reset`, `step`, `close`, route-command generation, PID state reset, and trajectory-to-control conversion.
- [x] Implement the common frame/result types and `ClosedLoopPolicy` protocol.
- [x] Implement navigation and configurable longitudinal/lateral control shared by both models.
- [x] Re-run focused tests and commit.

## Task 5: DriveMoE policy parity

**Files:**

- Create: `cwmdrivevla/simulation/bench2drive/policies/drivemoe.py`
- Modify: `cwmdrivevla/models/drivemoe/drivemoe.py`
- Test: `tests/simulation/bench2drive/test_drivemoe_policy.py`

- [x] Encode official sensor layout, image normalization, 11-frame temporal queue, every-other-frame inference cadence, command/speed inputs, and PID output in tests.
- [x] Add only the small public inference hooks needed by the policy to the existing DriveMoE model integration.
- [x] Implement the framework-owned policy and verify reset removes all cross-route state.
- [x] Re-run focused tests and commit.

## Task 6: UniDriveVLA policy parity

**Files:**

- Create: `cwmdrivevla/simulation/bench2drive/policies/unidrivevla.py`
- Modify: `cwmdrivevla/models/unidrivevla/unidrivevla.py`
- Test: `tests/simulation/bench2drive/test_unidrivevla_policy.py`

- [x] Encode official camera calibration, temporal history, command construction, inference cadence, trajectory decoding, and controller inputs in tests.
- [x] Add only the small public inference hooks needed by the policy to the existing UniDriveVLA model integration.
- [x] Implement the framework-owned policy and verify per-route temporal reset.
- [x] Re-run focused tests and commit.

## Task 7: Orchestration, merge, and automatic scoring

**Files:**

- Create: `cwmdrivevla/simulation/bench2drive/runner.py`
- Create: `cwmdrivevla/simulation/bench2drive/results.py`
- Modify: `cwmdrivevla/evaluation/bench2drive/closed_loop.py`
- Test: `tests/simulation/bench2drive/test_runner.py`
- Test: `tests/simulation/bench2drive/test_results.py`

- [ ] Write failing tests for worker completion markers, restart/resume behavior, failure propagation, deterministic merge, duplicate rejection, missing-route rejection, and one-time scoring on global rank zero.
- [ ] Implement one worker process per local GPU without `torchrun`, with deterministic route ownership and unique output files.
- [ ] Convert runtime statistics to the canonical `predictions.closed_loop` JSONL schema expected by the existing evaluator.
- [ ] Wait for all configured workers, merge route records, and invoke `Bench2DriveClosedLoopEvaluator` automatically.
- [ ] Re-run focused tests and commit.

## Task 8: YAML configs and cluster launchers

**Files:**

- Create: `cfgs/drivemoe/bench2drive_closed_loop.yaml`
- Create: `cfgs/unidrivevla/bench2drive_closed_loop.yaml`
- Create: `scripts/eval_drivemoe_bench2drive_closed_loop.sh`
- Create: `scripts/eval_unidrivevla_bench2drive_closed_loop.sh`
- Modify: `scripts/lib/cluster_eval.sh`
- Modify: `tests/test_cluster_eval_scripts.py`

- [ ] Write failing launcher tests requiring scheduler variables, external CARLA root, checkpoint/route validation, two distinct closed-loop scripts, no `torchrun`, no `third_party`, and a final metrics path.
- [ ] Add complete experiment YAMLs, including model, checkpoint, routes, scenarios, CARLA root, ports, timeouts, output, and closed-loop metric config.
- [ ] Add cluster launchers that support `NNODES`, `NODE_RANK`, `GPU_PER_NODE`, `MASTER_ADDR`, and a shared run directory while launching one local worker per GPU.
- [ ] Add and test `--dry-run` asset validation and worker-plan output.
- [ ] Re-run focused tests and commit.

## Task 9: Documentation and server validation

**Files:**

- Modify: `README.md`
- Modify: `docs/EXPERIMENT_PATHS_AND_ASSETS.md`
- Create: `docs/BENCH2DRIVE_CLOSED_LOOP.md`
- Create: `docs/experiments/2026-09-05-bench2drive-closed-loop-smoke.md`

- [ ] Document CARLA 0.9.15 external installation, Python API compatibility, required data/checkpoints, single-node eight-GPU and multi-node commands, outputs, resume behavior, and failure diagnosis.
- [ ] Audit tracked runtime files for forbidden `third_party` and `GWMDriveVLAv1` references outside provenance documentation.
- [ ] Sync the feature branch to the development server without modifying the old `GWMDriveVLAv1` tree.
- [ ] Run dry-run validation for both configs in the target Conda environment.
- [ ] Run two-GPU sampled closed-loop smoke evaluation for DriveMoE and UniDriveVLA and record exact commands, route counts, output paths, metrics, and failures.
- [ ] Run the full server test suite, review the diff, and only then prepare the branch for remote publication.

## Definition of Done

- [ ] Both shell scripts start multi-GPU closed-loop evaluation through `tools/eval.py`.
- [ ] Removing or renaming the repository `third_party/` directory does not break either dry-run or runtime imports.
- [ ] Framework checkpoint loaders build official DriveMoE and UniDriveVLA weights.
- [ ] All assigned routes produce exactly one canonical record and rank zero writes one metrics file.
- [ ] Two-GPU server smoke tests and the full framework test suite pass.
- [ ] Experiment evidence is committed and no unrelated or generated output is included.
