from __future__ import annotations

from cwmdrivevla.simulation.bench2drive.runtime.statistics import (
    TrafficEvent,
    compute_route_statistics,
)


def test_route_statistics_match_official_fixed_and_percentage_penalties():
    record = compute_route_statistics(
        route_id="RouteScenario1711_rep0",
        events=(
            TrafficEvent("COLLISION_VEHICLE", "vehicle collision"),
            TrafficEvent("TRAFFIC_LIGHT_INFRACTION", "red light"),
            TrafficEvent(
                "OUTSIDE_ROUTE_LANES_INFRACTION",
                "outside lanes",
                {"percentage": 10.0},
            ),
            TrafficEvent("ROUTE_COMPLETION", "done", {"route_completed": 100.0}),
        ),
        route_length=123.4567,
        duration_game=8.7654,
        duration_system=9.8765,
    )

    assert record.score_route == 100.0
    assert record.score_penalty == 0.378
    assert record.score_composed == 37.8
    assert record.status == "Completed"
    assert record.num_infractions == 3
    assert record.infractions["collisions_vehicle"] == ["vehicle collision"]
    assert record.meta == {
        "route_length": 123.457,
        "duration_game": 8.765,
        "duration_system": 9.877,
    }


def test_route_statistics_marks_clean_completion_perfect_and_deviation_failed():
    perfect = compute_route_statistics(
        route_id="route-1",
        events=(TrafficEvent("ROUTE_COMPLETION", "done", {"route_completed": 100}),),
    )
    failed = compute_route_statistics(
        route_id="route-2",
        events=(
            TrafficEvent("ROUTE_COMPLETION", "partial", {"route_completed": 47.5}),
            TrafficEvent("ROUTE_DEVIATION", "left route"),
        ),
    )

    assert perfect.status == "Perfect"
    assert perfect.score_composed == 100.0
    assert failed.status == "Failed - Agent deviated from the route"
    assert failed.score_route == 47.5
    assert failed.infractions["route_dev"] == ["left route"]


def test_route_statistics_records_timeouts_and_ignores_min_speed_penalty():
    record = compute_route_statistics(
        route_id="route-3",
        events=(
            TrafficEvent("MIN_SPEED_INFRACTION", "slow", {"percentage": 20}),
            TrafficEvent("ROUTE_COMPLETION", "done", {"route_completed": 100}),
        ),
        route_timed_out=True,
    )

    assert record.score_penalty == 1.0
    assert record.status == "Completed"
    assert record.infractions["route_timeout"] == ["Route timeout."]
    assert record.num_infractions == 2
