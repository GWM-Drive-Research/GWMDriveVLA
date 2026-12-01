# Modified for GWMDriveVLA: package integration and release scope.
"""Multi-process Bench2Drive closed-loop orchestration."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any

from gwmdrivevla.evaluation.runner import evaluate_records
from gwmdrivevla.models import build_model, build_processor
from gwmdrivevla.utils.config import load_config, normalized_config

from .carla_process import OwnedCarlaProcess
from .checkpoints import load_progress, save_progress, validate_records
from .policies import UniDriveVLAClosedLoopPolicy
from .results import (
    canonical_route_record,
    collect_worker_results,
    resumable_worker_results,
    write_predictions,
    write_worker_results,
)
from .runtime.routes import RouteDefinition, official_route_result_id, parse_routes
from .topology import CARLA_PORTS_PER_WORKER, ClusterTopology, WorkerAssignment
from .supervision import supervise


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _required_path(value: Any, name: str, *, directory: bool = False) -> Path:
    if value in (None, ""):
        raise ValueError(f"{name} is required")
    path = Path(str(value)).expanduser().resolve()
    exists = path.is_dir() if directory else path.is_file()
    if not exists:
        kind = "directory" if directory else "file"
        raise FileNotFoundError(f"{name} {kind} does not exist: {path}")
    return path


def _sorted_routes(
    path: Path, route_ids: Sequence[str] | None = None
) -> tuple[RouteDefinition, ...]:
    selected = None if route_ids is None else tuple(str(value) for value in route_ids)
    return tuple(
        sorted(
            parse_routes(path, route_ids=selected),
            key=lambda route: route.route_id,
        )
    )


def _route_result_ids(
    routes: Sequence[RouteDefinition], repetitions: int
) -> list[str]:
    count = int(repetitions)
    if count <= 0:
        raise ValueError("CLOSED_LOOP.REPETITIONS must be positive")
    return [
        official_route_result_id(route.route_id, repetition=repetition)
        for route in routes
        for repetition in range(count)
    ]


def _effective_config(config: Mapping[str, Any], checkpoint: Path | None) -> dict[str, Any]:
    value = normalized_config(config)
    if checkpoint is not None:
        model = _mapping(value.get("MODEL"), "MODEL")
        value["MODEL"] = {**model, "CHECKPOINT": str(checkpoint.resolve())}
    return value


def _signature(config: Mapping[str, Any], routes_path: Path) -> str:
    def identity(path: Path) -> dict[str, Any]:
        stat = path.stat()
        return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    payload = {
        "config": config,
        "routes": identity(routes_path),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _topology(config: Mapping[str, Any]) -> ClusterTopology:
    simulator = _mapping(config.get("SIMULATOR"), "SIMULATOR")
    return ClusterTopology.from_environment(
        rpc_port_base=int(simulator.get("BASE_RPC_PORT", 30000)),
        traffic_manager_port_base=int(simulator.get("BASE_TM_PORT", 50000)),
    )


def _graphics_adapters(simulator: Mapping[str, Any], workers_per_node: int):
    """Vulkan device order is independent of CUDA_VISIBLE_DEVICES."""
    adapters = simulator.get("GRAPHICS_ADAPTERS")
    if adapters is None:
        return None
    if (
        not isinstance(adapters, (list, tuple))
        or len(adapters) != workers_per_node
        or any(type(value) is not int or value < 0 for value in adapters)
        or len(set(adapters)) != len(adapters)
    ):
        raise ValueError(
            "SIMULATOR.GRAPHICS_ADAPTERS must contain one distinct non-negative "
            "Vulkan adapter index per local worker"
        )
    return tuple(adapters)


def _plan(
    topology: ClusterTopology,
    routes: Sequence[RouteDefinition],
    graphics_adapters: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    values = tuple(routes)
    result = []
    for node_rank in range(topology.num_nodes):
        for local_worker_id in range(topology.workers_per_node):
            global_worker_id = node_rank * topology.workers_per_node + local_worker_id
            worker = WorkerAssignment(
                local_worker_id=local_worker_id,
                global_worker_id=global_worker_id,
                world_size=topology.world_size,
                rpc_port=(
                    topology.rpc_port_base
                    + CARLA_PORTS_PER_WORKER * global_worker_id
                ),
                traffic_manager_port=topology.traffic_manager_port_base + global_worker_id,
            )
            result.append(
                {
                    "node_rank": node_rank,
                    "local_worker_id": local_worker_id,
                    "global_worker_id": global_worker_id,
                    "rpc_port": worker.rpc_port,
                    "traffic_manager_port": worker.traffic_manager_port,
                    "graphics_adapter": (
                        None if graphics_adapters is None
                        else graphics_adapters[local_worker_id]
                    ),
                    "route_ids": [route.route_id for route in worker.shard(values)],
                }
            )
    return result


def _build_policy(model: Any, processor: Any, *, device: Any, model_name: str):
    name = str(model_name).lower()
    if name == "unidrivevla":
        return UniDriveVLAClosedLoopPolicy(model, processor, device=device)
    raise ValueError(
        f"Bench2Drive closed-loop supports UniDriveVLA, got {model_name!r}"
    )


def _default_route_executor(**kwargs):
    from .runtime.leaderboard import run_routes

    return run_routes(**kwargs)


def _gpu_environment(local_worker_id: int) -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        devices = [value.strip() for value in visible.split(",") if value.strip()]
        if local_worker_id >= len(devices):
            raise ValueError(
                f"local worker {local_worker_id} exceeds CUDA_VISIBLE_DEVICES={visible!r}"
            )
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[local_worker_id]
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(local_worker_id)


def _termination_handler(signum: int, _frame: Any) -> None:
    """Turn scheduler cancellation into a single cleanup-safe interrupt."""

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    name = signal.Signals(signum).name
    raise KeyboardInterrupt(name)


def _install_termination_handlers() -> dict[signal.Signals, Any]:
    previous = {
        signum: signal.getsignal(signum)
        for signum in (signal.SIGINT, signal.SIGTERM)
    }
    for signum in previous:
        signal.signal(signum, _termination_handler)
    return previous


def _restore_termination_handlers(previous: Mapping[signal.Signals, Any]) -> None:
    for signum, handler in previous.items():
        signal.signal(signum, handler)


def _stop_processes(
    processes: Sequence[multiprocessing.Process], *, timeout_seconds: float = 60.0
) -> None:
    """Ask workers to unwind their CARLA contexts, then reap stragglers."""

    for process in processes:
        if process.is_alive():
            process.terminate()
    deadline = time.monotonic() + max(0.0, float(timeout_seconds))
    for process in processes:
        if process.is_alive():
            process.join(timeout=max(0.0, deadline - time.monotonic()))
    for process in processes:
        if process.is_alive():
            process.kill()
    for process in processes:
        process.join()


def _join_worker_processes(
    processes: Sequence[multiprocessing.Process], *, timeout_seconds: float
) -> None:
    """Notice any failed worker promptly, even if an earlier worker is blocked."""
    if not 0 < timeout_seconds < float("inf"):
        raise ValueError("worker timeout must be finite and positive")
    deadline = time.monotonic() + timeout_seconds
    while True:
        failed = [(process.name, process.exitcode) for process in processes
                  if process.exitcode not in (None, 0)]
        if failed:
            raise RuntimeError(f"Bench2Drive workers failed (name, exit code): {failed}")
        pending = [process for process in processes if process.exitcode is None]
        if not pending:
            for process in processes:
                process.join(timeout=0)
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Bench2Drive workers timed out: {[p.name for p in pending]}")
        time.sleep(0.25)


def _execute_worker(
    config: Mapping[str, Any],
    *,
    routes: Sequence[RouteDefinition],
    output_dir: Path,
    worker: WorkerAssignment,
    signature: str,
    model_builder: Callable[..., Any] = build_model,
    processor_builder: Callable[..., Any] = build_processor,
    policy_builder: Callable[..., Any] = _build_policy,
    route_executor: Callable[..., Sequence[Any]] = _default_route_executor,
    carla_factory: Callable[..., Any] = OwnedCarlaProcess,
    _allow_native_retries: bool = True,
    _resume_progress: bool = False,
) -> None:
    closed_loop = _mapping(config.get("CLOSED_LOOP"), "CLOSED_LOOP")
    repetitions = int(closed_loop.get("REPETITIONS", 1))
    max_restarts = closed_loop.get("CARLA_CRASH_RETRIES", 2)
    if type(max_restarts) is not int or not 0 <= max_restarts <= 2:
        raise ValueError("CLOSED_LOOP.CARLA_CRASH_RETRIES must be an integer from 0 to 2")
    if not _allow_native_retries:
        max_restarts = 0
    route_ids = _route_result_ids(routes, repetitions)
    records = []
    if _resume_progress or bool(closed_loop.get("RESUME", True)):
        cached = resumable_worker_results(
            output_dir,
            worker.global_worker_id,
            signature=signature,
            expected_route_ids=route_ids,
        )
        if cached is not None:
            validate_records(cached)
            return
        records = load_progress(output_dir, worker.global_worker_id, signature, route_ids)
        if len(records) == len(route_ids):
            write_worker_results(output_dir, worker.global_worker_id, records, signature=signature)
            return
    if not routes:
        write_worker_results(
            output_dir, worker.global_worker_id, [], signature=signature
        )
        return

    _gpu_environment(worker.local_worker_id)
    simulator = _mapping(config.get("SIMULATOR"), "SIMULATOR")
    adapters = simulator.get("GRAPHICS_ADAPTERS")
    graphics_adapter = None if adapters is None else adapters[worker.local_worker_id]
    device = "cuda:0"
    model = model_builder(config, device=device)
    processor = processor_builder(config, model=model)
    model_name = _mapping(config.get("MODEL"), "MODEL").get("NAME")
    policy = policy_builder(model, processor, device=device, model_name=model_name)
    simulator = _mapping(config.get("SIMULATOR"), "SIMULATOR")
    carla_root = _required_path(simulator.get("ROOT"), "SIMULATOR.ROOT", directory=True)
    log_path = output_dir / "workers" / f"worker-{worker.global_worker_id:05d}.carla.log"
    restarts = 0
    try:
        while len(records) < len(route_ids):
            server = carla_factory(
                carla_root=carla_root,
                rpc_port=worker.rpc_port,
                host=str(simulator.get("HOST", "127.0.0.1")),
                startup_timeout_seconds=float(simulator.get("STARTUP_TIMEOUT_SECONDS", 120)),
                shutdown_timeout_seconds=float(simulator.get("SHUTDOWN_TIMEOUT_SECONDS", 30)),
                offscreen=bool(simulator.get("OFFSCREEN", True)),
                quality_level=str(simulator.get("QUALITY_LEVEL", "Epic")),
                log_path=log_path,
                graphics_adapter=graphics_adapter,
                environment={
                    # The supervisor owns CARLA but does not narrow its own GPU
                    # visibility. Preserve this child's original native environment.
                    "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
                    **_mapping(simulator.get("ENV", {}), "SIMULATOR.ENV"),
                },
            )
            native_exit = None

            def server_is_alive():
                process = getattr(server, "process", None)
                return process is None or process.poll() is None

            try:
                with server:
                    try:
                        outcomes = route_executor(
                            routes=tuple(routes[len(records) // repetitions:]),
                            routes_path=Path(str(closed_loop["ROUTES"])),
                            policy=policy,
                            host=str(simulator.get("HOST", "127.0.0.1")),
                            rpc_port=worker.rpc_port,
                            traffic_manager_port=worker.traffic_manager_port,
                            config=config,
                            repetitions=repetitions,
                            first_repetition=len(records) % repetitions,
                            route_index_offset=len(records),
                            server_is_alive=server_is_alive,
                            _error_reporter=getattr(server, "report_error", None),
                        )
                        try:
                            for outcome in outcomes:
                                if not server_is_alive():
                                    raise RuntimeError("owned CARLA exited before the route could be checkpointed")
                                record = _canonical_outcome(outcome)
                                expected = route_ids[len(records)] if len(records) < len(route_ids) else None
                                if record["sample_id"] != expected:
                                    raise ValueError(f"worker returned {record['sample_id']}, expected {expected}")
                                validate_records([record])
                                records.append(record)
                                save_progress(output_dir, worker.global_worker_id, signature, records)
                                print(f"[bench2drive] checkpoint worker={worker.global_worker_id} "
                                      f"routes={len(records)}/{len(route_ids)} route={record['sample_id']}", flush=True)
                        except BaseException as exc:
                            report_error = getattr(server, "report_error", None)
                            if callable(report_error):
                                try:
                                    report_error(exc)
                                except (OSError, EOFError):
                                    pass
                            raise
                        finally:
                            primary_error = sys.exc_info()[1]
                            close_stream = getattr(outcomes, "close", None)
                            if callable(close_stream):
                                try:
                                    close_stream()
                                except BaseException:
                                    if primary_error is None:
                                        raise
                    except RuntimeError:
                        process = getattr(server, "process", None)
                        native_exit = None if process is None else process.poll()
                        raise
            except RuntimeError as exc:
                if native_exit in (None, 0) or restarts >= max_restarts:
                    raise
                restarts += 1
                event = {"time": time.time(), "native_exit": native_exit, "restart": restarts,
                         "completed_routes": len(records), "error": str(exc)}
                audit = output_dir / "workers" / f"worker-{worker.global_worker_id:05d}.recovery.jsonl"
                audit.parent.mkdir(parents=True, exist_ok=True)
                with audit.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event) + "\n")
                print(f"[bench2drive] native CARLA exit={native_exit}; restart {restarts}/{max_restarts}; "
                      f"preserving {len(records)} route records", flush=True)
                continue
            if len(records) != len(route_ids):
                raise ValueError(f"worker returned {len(records)} routes, expected {len(route_ids)}")
        write_worker_results(output_dir, worker.global_worker_id, records, signature=signature)
    finally:
        primary_error = sys.exc_info()[1]
        close = getattr(policy, "close", None)
        if callable(close):
            try:
                close()
            except BaseException:
                if primary_error is None:
                    raise


def _canonical_outcome(outcome):
    if isinstance(outcome, tuple) and len(outcome) in {2, 3}:
        statistics, telemetry = outcome[:2]
        route_metadata = outcome[2] if len(outcome) == 3 else None
        return canonical_route_record(statistics, telemetry=telemetry, route_metadata=route_metadata)
    return canonical_route_record(outcome)


def _model_attempt(attempt, carla_factory, config, routes, output_dir, worker, signature):
    _execute_worker(
        config, routes=routes, output_dir=output_dir, worker=worker,
        signature=signature, carla_factory=carla_factory,
        _allow_native_retries=False, _resume_progress=attempt > 0,
    )


def _require_fresh_worker_output(config, output_dir, worker):
    closed_loop = _mapping(config.get("CLOSED_LOOP"), "CLOSED_LOOP")
    if not bool(closed_loop.get("RESUME", True)):
        # Reject this worker's results/logs as well as progress markers, while
        # allowing sibling workers to create their own files concurrently.
        prefix = output_dir / "workers" / f"worker-{worker.global_worker_id:05d}"
        if any(prefix.parent.glob(f"{prefix.name}.*")):
            raise ValueError("CLOSED_LOOP.RESUME=False requires a fresh output directory")


def _supervise_worker(config, routes, output_dir, worker, signature, deadline=None):
    _require_fresh_worker_output(config, output_dir, worker)
    closed_loop = _mapping(config.get("CLOSED_LOOP"), "CLOSED_LOOP")
    route_ids = _route_result_ids(routes, int(closed_loop.get("REPETITIONS", 1)))
    if deadline is None:
        deadline = time.monotonic() + float(closed_loop.get("WORKER_TIMEOUT_SECONDS", 86400))

    def completed_count():
        return len(load_progress(output_dir, worker.global_worker_id, signature, route_ids))

    def validate_result():
        records = resumable_worker_results(
            output_dir, worker.global_worker_id, signature=signature,
            expected_route_ids=route_ids,
        )
        if records is None:
            raise RuntimeError("model child acknowledged completion without canonical worker results")
        validate_records(records)

    supervise(
        _model_attempt, (config, routes, output_dir, worker, signature),
        recovery_path=output_dir / "workers" / f"worker-{worker.global_worker_id:05d}.recovery.jsonl",
        max_restarts=closed_loop.get("CARLA_CRASH_RETRIES", 2), deadline=deadline,
        completed_count=completed_count, validate_result=validate_result,
    )


def _worker_process(config, routes, output_dir, worker, signature, deadline=None):
    previous_handlers = _install_termination_handlers()
    try:
        # Do not replace an existing failure record with the guard's own error.
        _require_fresh_worker_output(config, output_dir, worker)
        try:
            _supervise_worker(config, routes, output_dir, worker, signature, deadline)
            # A successful resume supersedes the active failure marker, but
            # must retain the previous failure as an audit record.
            failure = output_dir / "workers" / f"worker-{worker.global_worker_id:05d}.failed.json"
            if failure.exists():
                history = failure.parent / "failure_history"
                history.mkdir(exist_ok=True)
                failure.rename(history / f"worker-{worker.global_worker_id:05d}.{time.time_ns()}.json")
        except Exception as exc:
            failure = output_dir / "workers" / f"worker-{worker.global_worker_id:05d}.failed.json"
            failure.parent.mkdir(parents=True, exist_ok=True)
            failure.write_text(
                json.dumps(
                    {"type": type(exc).__name__, "message": str(exc)},
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            raise
    finally:
        _restore_termination_handlers(previous_handlers)


def _wait_for_workers(
    output_dir: Path,
    *,
    worker_count: int,
    signature: str,
    timeout_seconds: float,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while True:
        ready = 0
        for worker_id in range(worker_count):
            try:
                from .results import load_worker_results

                load_worker_results(output_dir, worker_id, signature=signature)
                ready += 1
            except (FileNotFoundError, ValueError, json.JSONDecodeError):
                pass
        if ready == worker_count:
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"only {ready}/{worker_count} Bench2Drive workers completed within {timeout_seconds:g}s"
            )
        time.sleep(0.5)


def _score(
    config: Mapping[str, Any],
    evaluation_paths: Sequence[Path],
    records: Sequence[Mapping[str, Any]],
    output_dir: Path,
) -> Path:
    metric_configs = [load_config(path) for path in evaluation_paths] or [dict(config)]
    metrics_dir = output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for index, metric_config in enumerate(metric_configs):
        result = evaluate_records(metric_config, records)
        path = metrics_dir / f"{index:02d}_bench2drive_closed_loop.json"
        path.write_text(
            json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        entries.append({"config": str(evaluation_paths[index]) if evaluation_paths else "experiment", "metrics": str(path), **result})
    index_path = metrics_dir / "index.json"
    index_path.write_text(
        json.dumps(
            {"schema_version": 1, "evaluations": entries},
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return index_path


def run(
    config: Mapping[str, Any],
    *,
    config_paths: Sequence[Path],
    evaluation_paths: Sequence[Path],
    output_dir: Path,
    checkpoint: Path | None,
    argv: Sequence[str],
    dry_run: bool,
) -> int:
    """Run local workers, merge all nodes, and score once on global rank zero."""

    del config_paths, argv
    effective = _effective_config(deepcopy(config), checkpoint)
    simulator = _mapping(effective.get("SIMULATOR"), "SIMULATOR")
    closed_loop = _mapping(effective.get("CLOSED_LOOP"), "CLOSED_LOOP")
    carla_root = _required_path(simulator.get("ROOT"), "SIMULATOR.ROOT", directory=True)
    _required_path(carla_root / "CarlaUE4.sh", "CARLA executable")
    routes_path = _required_path(closed_loop.get("ROUTES"), "CLOSED_LOOP.ROUTES")
    configured_route_ids = closed_loop.get("ROUTE_IDS")
    if configured_route_ids is not None and (
        not isinstance(configured_route_ids, Sequence)
        or isinstance(configured_route_ids, (str, bytes))
    ):
        raise ValueError("CLOSED_LOOP.ROUTE_IDS must be a sequence of route IDs")
    routes = _sorted_routes(routes_path, configured_route_ids)
    if not routes:
        raise ValueError("CLOSED_LOOP.ROUTES contains no routes")
    topology = _topology(effective)
    graphics_adapters = _graphics_adapters(simulator, topology.workers_per_node)
    signature = _signature(effective, routes_path)
    plan = {
        "schema_version": 1,
        "mode": "dry_run" if dry_run else "closed_loop",
        "worker_count": topology.world_size,
        "route_count": len(routes),
        "carla_root": str(carla_root),
        "output_dir": str(output_dir.resolve()),
        "signature": signature,
        "workers": _plan(topology, routes, graphics_adapters),
    }
    if dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True, ensure_ascii=False))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("spawn")
    processes = []
    previous_handlers = _install_termination_handlers()
    try:
        timeout_seconds = float(closed_loop.get("WORKER_TIMEOUT_SECONDS", 86400))
        if not 0 < timeout_seconds < float("inf"):
            raise ValueError("worker timeout must be finite and positive")
        deadline = time.monotonic() + timeout_seconds
        for local_worker_id in range(topology.workers_per_node):
            worker = topology.worker(local_worker_id)
            shard = worker.shard(tuple(routes))
            process = context.Process(
                target=_worker_process,
                args=(effective, shard, output_dir, worker, signature, deadline),
                name=f"bench2drive-worker-{worker.global_worker_id}",
            )
            process.start()
            processes.append(process)
        _join_worker_processes(
            processes,
            timeout_seconds=max(.001, deadline - time.monotonic()),
        )
    except BaseException:
        _stop_processes(processes)
        raise
    finally:
        _restore_termination_handlers(previous_handlers)
    failed = [process.name for process in processes if process.exitcode != 0]
    if failed:
        raise RuntimeError(f"Bench2Drive workers failed: {failed}")
    if topology.node_rank != 0:
        return 0

    _wait_for_workers(
        output_dir,
        worker_count=topology.world_size,
        signature=signature,
        timeout_seconds=float(closed_loop.get("WORKER_TIMEOUT_SECONDS", 86400)),
    )
    records = collect_worker_results(
        output_dir,
        worker_count=topology.world_size,
        expected_route_ids=tuple(
            _route_result_ids(routes, int(closed_loop.get("REPETITIONS", 1)))
        ),
        signature=signature,
    )
    predictions_path = write_predictions(output_dir, records)
    metrics_path = _score(effective, tuple(evaluation_paths), records, output_dir)
    print(
        json.dumps(
            {
                **plan,
                "predictions": str(predictions_path),
                "metrics": str(metrics_path),
            },
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
    )
    return 0


__all__ = [
    "RouteDefinition",
    "WorkerAssignment",
    "_execute_worker",
    "_route_result_ids",
    "_sorted_routes",
    "run",
]
