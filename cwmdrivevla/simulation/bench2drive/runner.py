"""Multi-process Bench2Drive closed-loop orchestration."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any

from cwmdrivevla.evaluation.runner import evaluate_records
from cwmdrivevla.models import build_model, build_processor
from cwmdrivevla.utils.config import load_config, normalized_config

from .carla_process import OwnedCarlaProcess
from .policies import DriveMoEClosedLoopPolicy, UniDriveVLAClosedLoopPolicy
from .results import (
    canonical_route_record,
    collect_worker_results,
    resumable_worker_results,
    write_predictions,
    write_worker_results,
)
from .runtime.routes import RouteDefinition, parse_routes
from .topology import ClusterTopology, WorkerAssignment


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


def _sorted_routes(path: Path) -> tuple[RouteDefinition, ...]:
    return tuple(sorted(parse_routes(path), key=lambda route: route.route_id))


def _effective_config(config: Mapping[str, Any], checkpoint: Path | None) -> dict[str, Any]:
    value = normalized_config(config)
    if checkpoint is not None:
        model = _mapping(value.get("MODEL"), "MODEL")
        value["MODEL"] = {**model, "CHECKPOINT": str(checkpoint.resolve())}
    return value


def _signature(config: Mapping[str, Any], routes_path: Path, scenarios_path: Path) -> str:
    def identity(path: Path) -> dict[str, Any]:
        stat = path.stat()
        return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    payload = {
        "config": config,
        "routes": identity(routes_path),
        "scenarios": identity(scenarios_path),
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


def _plan(
    topology: ClusterTopology,
    routes: Sequence[RouteDefinition],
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
                rpc_port=topology.rpc_port_base + 2 * global_worker_id,
                traffic_manager_port=topology.traffic_manager_port_base + global_worker_id,
            )
            result.append(
                {
                    "node_rank": node_rank,
                    "local_worker_id": local_worker_id,
                    "global_worker_id": global_worker_id,
                    "rpc_port": worker.rpc_port,
                    "traffic_manager_port": worker.traffic_manager_port,
                    "route_ids": [route.route_id for route in worker.shard(values)],
                }
            )
    return result


def _build_policy(model: Any, processor: Any, *, device: Any, model_name: str):
    name = str(model_name).lower()
    if name == "drivemoe":
        return DriveMoEClosedLoopPolicy(model, processor, device=device)
    if name == "unidrivevla":
        return UniDriveVLAClosedLoopPolicy(model, processor, device=device)
    raise ValueError(
        f"Bench2Drive closed-loop supports DriveMoE and UniDriveVLA, got {model_name!r}"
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
) -> None:
    route_ids = [route.route_id for route in routes]
    closed_loop = _mapping(config.get("CLOSED_LOOP"), "CLOSED_LOOP")
    if bool(closed_loop.get("RESUME", True)):
        cached = resumable_worker_results(
            output_dir,
            worker.global_worker_id,
            signature=signature,
            expected_route_ids=route_ids,
        )
        if cached is not None:
            return
    if not routes:
        write_worker_results(
            output_dir, worker.global_worker_id, [], signature=signature
        )
        return

    _gpu_environment(worker.local_worker_id)
    device = "cuda:0"
    model = model_builder(config, device=device)
    processor = processor_builder(config, model=model)
    model_name = _mapping(config.get("MODEL"), "MODEL").get("NAME")
    policy = policy_builder(model, processor, device=device, model_name=model_name)
    simulator = _mapping(config.get("SIMULATOR"), "SIMULATOR")
    carla_root = _required_path(simulator.get("ROOT"), "SIMULATOR.ROOT", directory=True)
    log_path = output_dir / "workers" / f"worker-{worker.global_worker_id:05d}.carla.log"
    try:
        with carla_factory(
            carla_root=carla_root,
            rpc_port=worker.rpc_port,
            host=str(simulator.get("HOST", "127.0.0.1")),
            startup_timeout_seconds=float(simulator.get("STARTUP_TIMEOUT_SECONDS", 120)),
            shutdown_timeout_seconds=float(simulator.get("SHUTDOWN_TIMEOUT_SECONDS", 30)),
            offscreen=bool(simulator.get("OFFSCREEN", True)),
            quality_level=str(simulator.get("QUALITY_LEVEL", "Low")),
            log_path=log_path,
        ):
            outcomes = route_executor(
                routes=tuple(routes),
                scenarios_path=Path(str(closed_loop["SCENARIOS"])),
                policy=policy,
                host=str(simulator.get("HOST", "127.0.0.1")),
                rpc_port=worker.rpc_port,
                traffic_manager_port=worker.traffic_manager_port,
                config=config,
            )
        records = []
        for outcome in outcomes:
            if isinstance(outcome, tuple) and len(outcome) == 2:
                statistics, telemetry = outcome
                records.append(canonical_route_record(statistics, telemetry=telemetry))
            else:
                records.append(canonical_route_record(outcome))
        actual_ids = [record["sample_id"] for record in records]
        if actual_ids != route_ids:
            raise ValueError(
                f"worker {worker.global_worker_id} returned routes {actual_ids}, expected {route_ids}"
            )
        write_worker_results(
            output_dir, worker.global_worker_id, records, signature=signature
        )
    finally:
        close = getattr(policy, "close", None)
        if callable(close):
            close()


def _worker_process(config, routes, output_dir, worker, signature):
    try:
        _execute_worker(
            config,
            routes=routes,
            output_dir=output_dir,
            worker=worker,
            signature=signature,
        )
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
    scenarios_path = _required_path(closed_loop.get("SCENARIOS"), "CLOSED_LOOP.SCENARIOS")
    routes = _sorted_routes(routes_path)
    if not routes:
        raise ValueError("CLOSED_LOOP.ROUTES contains no routes")
    topology = _topology(effective)
    signature = _signature(effective, routes_path, scenarios_path)
    plan = {
        "schema_version": 1,
        "mode": "dry_run" if dry_run else "closed_loop",
        "worker_count": topology.world_size,
        "route_count": len(routes),
        "carla_root": str(carla_root),
        "output_dir": str(output_dir.resolve()),
        "signature": signature,
        "workers": _plan(topology, routes),
    }
    if dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True, ensure_ascii=False))
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("spawn")
    processes = []
    for local_worker_id in range(topology.workers_per_node):
        worker = topology.worker(local_worker_id)
        shard = worker.shard(tuple(routes))
        process = context.Process(
            target=_worker_process,
            args=(effective, shard, output_dir, worker, signature),
            name=f"bench2drive-worker-{worker.global_worker_id}",
        )
        process.start()
        processes.append(process)
    for process in processes:
        process.join()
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
        expected_route_ids=tuple(route.route_id for route in routes),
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


__all__ = ["WorkerAssignment", "_execute_worker", "_sorted_routes", "run"]
