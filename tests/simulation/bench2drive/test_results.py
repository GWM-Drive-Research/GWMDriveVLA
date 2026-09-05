from __future__ import annotations

import json

import pytest

from cwmdrivevla.simulation.bench2drive.results import (
    canonical_route_record,
    collect_worker_results,
    write_worker_results,
)
from cwmdrivevla.simulation.bench2drive.runtime.statistics import RouteStatistics


def _statistics(route_id: str) -> RouteStatistics:
    return RouteStatistics(
        route_id=route_id,
        status="Perfect",
        score_route=100.0,
        score_penalty=1.0,
        score_composed=100.0,
        num_infractions=0,
        infractions={"red_light": [], "min_speed_infractions": []},
        meta={"duration_game": 1.0},
    )


def test_canonical_route_record_matches_closed_loop_evaluator_contract():
    record = canonical_route_record(
        _statistics("route-2"),
        telemetry={"acceleration": [[0, 0, 0]]},
        route_metadata={"scenario_type": "Accident", "junction_completion": 0.5},
    )

    route = record["predictions"]["closed_loop"]
    assert record["sample_id"] == "route-2"
    assert route["scores"] == {
        "score_route": 100.0,
        "score_penalty": 1.0,
        "score_composed": 100.0,
    }
    assert route["telemetry"]["acceleration"] == [[0, 0, 0]]
    assert route["route_metadata"] == {
        "scenario_type": "Accident",
        "junction_completion": 0.5,
    }


def test_worker_results_are_atomic_resumable_and_merge_in_route_order(tmp_path):
    signature = "config-checkpoint-carla"
    worker_one = [canonical_route_record(_statistics("route-3"))]
    worker_zero = [
        canonical_route_record(_statistics("route-2")),
        canonical_route_record(_statistics("route-1")),
    ]

    write_worker_results(tmp_path, 1, worker_one, signature=signature)
    write_worker_results(tmp_path, 0, worker_zero, signature=signature)
    merged = collect_worker_results(
        tmp_path,
        worker_count=2,
        expected_route_ids=("route-1", "route-2", "route-3"),
        signature=signature,
    )

    assert [record["sample_id"] for record in merged] == [
        "route-1",
        "route-2",
        "route-3",
    ]
    marker = json.loads((tmp_path / "workers" / "worker-00000.done.json").read_text())
    assert marker["signature"] == signature


def test_worker_merge_rejects_duplicates_missing_routes_and_stale_signature(tmp_path):
    signature = "current"
    write_worker_results(
        tmp_path,
        0,
        [canonical_route_record(_statistics("route-1"))],
        signature=signature,
    )
    write_worker_results(
        tmp_path,
        1,
        [canonical_route_record(_statistics("route-1"))],
        signature=signature,
    )
    with pytest.raises(ValueError, match="duplicate route"):
        collect_worker_results(
            tmp_path,
            worker_count=2,
            expected_route_ids=("route-1",),
            signature=signature,
        )

    write_worker_results(tmp_path, 1, [], signature=signature)
    with pytest.raises(ValueError, match="missing routes.*route-2"):
        collect_worker_results(
            tmp_path,
            worker_count=2,
            expected_route_ids=("route-1", "route-2"),
            signature=signature,
        )
    with pytest.raises(ValueError, match="signature"):
        collect_worker_results(
            tmp_path,
            worker_count=2,
            expected_route_ids=("route-1",),
            signature="different",
        )
