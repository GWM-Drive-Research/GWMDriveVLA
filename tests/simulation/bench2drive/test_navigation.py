from __future__ import annotations

import numpy as np

from cwmdrivevla.simulation.bench2drive.navigation import RoutePlanner


def test_route_planner_advances_to_farthest_nearby_point():
    planner = RoutePlanner(min_distance=4.0, max_distance=50.0)
    planner.set_route(
        (
            (np.asarray([0.0, 0.0]), "LANEFOLLOW"),
            (np.asarray([2.0, 0.0]), "STRAIGHT"),
            (np.asarray([5.0, 0.0]), "LEFT"),
            (np.asarray([10.0, 0.0]), "RIGHT"),
        )
    )

    target, command = planner.step(np.asarray([1.5, 0.0]))

    assert np.array_equal(target, np.asarray([10.0, 0.0]))
    assert command == "RIGHT"


def test_route_planner_gps_projection_uses_route_reference():
    planner = RoutePlanner(
        min_distance=4.0,
        max_distance=50.0,
        latitude_reference=42.0,
        longitude_reference=2.0,
    )

    point = planner.gps_to_location((42.0, 2.0))

    assert np.linalg.norm(point) < 1e-6


def test_route_planner_reset_discards_previous_route():
    planner = RoutePlanner(min_distance=4.0, max_distance=50.0)
    planner.set_route(((np.asarray([0.0, 0.0]), "OLD"),))
    planner.reset()

    try:
        planner.step(np.asarray([0.0, 0.0]))
    except RuntimeError as exc:
        assert "route is empty" in str(exc)
    else:
        raise AssertionError("empty planner must reject step")
