from __future__ import annotations

from cwmdrivevla.evaluation.bench2drive.closed_loop import (
    Bench2DriveClosedLoopEvaluator,
    _route_metadata,
)
from cwmdrivevla.evaluation.contracts import EvaluationKey


def test_evaluator_uses_route_metadata_embedded_by_simulation_runtime():
    evaluator = Bench2DriveClosedLoopEvaluator(
        EvaluationKey("bench2drive", "closed_loop", "official", "1"),
        protocol_config={"EXPECTED_ROUTE_COUNT": 1, "ROUTE_METADATA": "auto"},
    )

    assert evaluator.metadata is None

    records = [
        {
            "route_id": "RouteScenario_1711_rep0",
            "route_metadata": {
                "scenario_type": "Accident",
                "junction_completion": 0.5,
            },
        }
    ]
    assert _route_metadata(records, evaluator.metadata) == {
        "RouteScenario_1711_rep0": records[0]["route_metadata"]
    }


def test_evaluator_keeps_external_route_metadata_compatibility():
    metadata = {
        "RouteScenario_1711_rep0": {
            "scenario_type": "Accident",
            "junction_completion": 0.5,
        }
    }
    evaluator = Bench2DriveClosedLoopEvaluator(
        EvaluationKey("bench2drive", "closed_loop", "official", "1"),
        protocol_config={"EXPECTED_ROUTE_COUNT": 1, "ROUTE_METADATA": metadata},
    )

    assert evaluator.metadata == metadata
