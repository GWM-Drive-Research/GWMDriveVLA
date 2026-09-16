from __future__ import annotations

import json
from pathlib import Path
import signal

import pytest

import cwmdrivevla.simulation.bench2drive.runner as runner
from cwmdrivevla.simulation.bench2drive.runtime.statistics import (
    TrafficEvent,
    compute_route_statistics,
)


def _routes(path: Path) -> Path:
    path.write_text(
        "<routes>\n"
        '<route id="route-2" town="Town02"><waypoints><position x="0" y="0" z="0"/></waypoints></route>\n'
        '<route id="route-1" town="Town01"><waypoints><position x="0" y="0" z="0"/></waypoints></route>\n'
        '<route id="route-3" town="Town03"><waypoints><position x="0" y="0" z="0"/></waypoints></route>\n'
        "</routes>\n",
        encoding="utf-8",
    )
    return path


def _config(tmp_path: Path):
    carla = tmp_path / "CARLA"
    carla.mkdir()
    (carla / "CarlaUE4.sh").write_text("#!/bin/sh\n", encoding="utf-8")
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"weights")
    return {
        "MODEL": {"NAME": "DriveMoE", "CHECKPOINT": str(checkpoint)},
        "RUN": {"MODE": "eval"},
        "DATA": {"NAME": "bench2drive", "SPLIT": "val"},
        "EVALUATION": {"RUNTIME": "simulation", "SIMULATOR": "bench2drive"},
        "SIMULATOR": {
            "ROOT": str(carla),
            "BASE_RPC_PORT": 30000,
            "BASE_TM_PORT": 50000,
        },
        "CLOSED_LOOP": {
            "ROUTES": str(_routes(tmp_path / "routes.xml")),
            "RESUME": True,
        },
    }


def test_dry_run_prints_deterministic_multinode_worker_plan_without_loading_model(
    tmp_path, monkeypatch, capsys
):
    config = _config(tmp_path)
    monkeypatch.setenv("NNODES", "2")
    monkeypatch.setenv("NODE_RANK", "0")
    monkeypatch.setenv("GPU_PER_NODE", "2")
    monkeypatch.setattr(
        runner,
        "build_model",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("no model in dry-run")),
    )

    result = runner.run(
        config,
        config_paths=(),
        evaluation_paths=(),
        output_dir=tmp_path / "output",
        checkpoint=None,
        argv=("tools/eval.py",),
        dry_run=True,
    )

    plan = json.loads(capsys.readouterr().out)
    assert result == 0
    assert plan["worker_count"] == 4
    assert [worker["route_ids"] for worker in plan["workers"]] == [
        ["route-1"],
        ["route-2"],
        ["route-3"],
        [],
    ]
    assert [worker["rpc_port"] for worker in plan["workers"]] == [
        30000,
        30003,
        30006,
        30009,
    ]
    assert "scenarios" not in plan


def test_dry_run_honors_configured_route_subset(tmp_path, monkeypatch, capsys):
    config = _config(tmp_path)
    config["CLOSED_LOOP"]["ROUTE_IDS"] = ["route-3", "route-1"]
    monkeypatch.setenv("NNODES", "1")
    monkeypatch.setenv("NODE_RANK", "0")
    monkeypatch.setenv("GPU_PER_NODE", "2")

    runner.run(
        config,
        config_paths=(),
        evaluation_paths=(),
        output_dir=tmp_path / "output",
        checkpoint=None,
        argv=("tools/eval.py",),
        dry_run=True,
    )

    plan = json.loads(capsys.readouterr().out)
    assert plan["route_count"] == 2
    assert [worker["route_ids"] for worker in plan["workers"]] == [
        ["route-1"],
        ["route-3"],
    ]


def test_repetitions_use_official_result_ids():
    routes = (
        runner.RouteDefinition("1711", "Town12", (), (), ()),
        runner.RouteDefinition("1712", "Town12", (), (), ()),
    )

    assert runner._route_result_ids(routes, 2) == [
        "RouteScenario_1711_rep0",
        "RouteScenario_1711_rep1",
        "RouteScenario_1712_rep0",
        "RouteScenario_1712_rep1",
    ]


def test_termination_handler_ignores_repeated_signals_before_interrupting(
    monkeypatch,
):
    registrations = []
    monkeypatch.setattr(
        runner.signal,
        "signal",
        lambda signum, handler: registrations.append((signum, handler)),
    )

    with pytest.raises(KeyboardInterrupt, match="SIGTERM"):
        runner._termination_handler(signal.SIGTERM, None)

    assert registrations == [
        (signal.SIGINT, signal.SIG_IGN),
        (signal.SIGTERM, signal.SIG_IGN),
    ]


def test_stop_processes_terminates_then_kills_only_workers_that_remain_alive():
    class Process:
        def __init__(self, survives):
            self.survives = survives
            self.alive = True
            self.calls = []

        def is_alive(self):
            return self.alive

        def terminate(self):
            self.calls.append("terminate")
            if not self.survives:
                self.alive = False

        def join(self, timeout=None):
            self.calls.append(("join", timeout))

        def kill(self):
            self.calls.append("kill")
            self.alive = False

    graceful = Process(survives=False)
    stubborn = Process(survives=True)

    runner._stop_processes([graceful, stubborn], timeout_seconds=0)

    assert "kill" not in graceful.calls
    assert "kill" in stubborn.calls


def test_worker_writes_completion_marker_and_resume_skips_matching_routes(
    tmp_path, monkeypatch
):
    config = _config(tmp_path)
    routes = runner._sorted_routes(Path(config["CLOSED_LOOP"]["ROUTES"]))[:1]
    calls = []

    class Model:
        def eval(self):
            return self

    class Policy:
        def close(self):
            calls.append("closed")

    def execute(**kwargs):
        calls.append(kwargs["routes"][0].route_id)
        return [
            compute_route_statistics(
                route_id="RouteScenario_route-1_rep0",
                events=[TrafficEvent("ROUTE_COMPLETION", "done", {"route_completed": 100.0})],
            )
        ]

    runner._execute_worker(
        config,
        routes=routes,
        output_dir=tmp_path / "output",
        worker=runner.WorkerAssignment(0, 0, 1, 30000, 50000),
        signature="same",
        model_builder=lambda *_args, **_kwargs: Model(),
        processor_builder=lambda *_args, **_kwargs: object(),
        policy_builder=lambda *_args, **_kwargs: Policy(),
        route_executor=execute,
        carla_factory=lambda **_kwargs: _NullContext(),
    )
    assert calls == ["route-1", "closed"]

    calls.clear()
    runner._execute_worker(
        config,
        routes=routes,
        output_dir=tmp_path / "output",
        worker=runner.WorkerAssignment(0, 0, 1, 30000, 50000),
        signature="same",
        model_builder=lambda *_args, **_kwargs: Model(),
        processor_builder=lambda *_args, **_kwargs: object(),
        policy_builder=lambda *_args, **_kwargs: Policy(),
        route_executor=execute,
        carla_factory=lambda **_kwargs: _NullContext(),
    )
    assert calls == []


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def test_failed_worker_is_reported_instead_of_publishing_partial_metrics(
    tmp_path, monkeypatch
):
    config = _config(tmp_path)
    routes = runner._sorted_routes(Path(config["CLOSED_LOOP"]["ROUTES"]))[:1]

    def fail(**_kwargs):
        raise RuntimeError("CARLA route failed")

    with pytest.raises(RuntimeError, match="CARLA route failed"):
        runner._execute_worker(
            config,
            routes=routes,
            output_dir=tmp_path / "output",
            worker=runner.WorkerAssignment(0, 0, 1, 30000, 50000),
            signature="same",
            model_builder=lambda *_args, **_kwargs: object(),
            processor_builder=lambda *_args, **_kwargs: object(),
            policy_builder=lambda *_args, **_kwargs: object(),
            route_executor=fail,
            carla_factory=lambda **_kwargs: _NullContext(),
        )
    assert not (tmp_path / "output" / "workers" / "worker-00000.done.json").exists()
