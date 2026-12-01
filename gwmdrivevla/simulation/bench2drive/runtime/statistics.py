"""Official Bench2Drive route score semantics in framework-native form."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence


FIXED_PENALTIES = {
    "COLLISION_PEDESTRIAN": 0.5,
    "COLLISION_VEHICLE": 0.6,
    "COLLISION_STATIC": 0.65,
    "TRAFFIC_LIGHT_INFRACTION": 0.7,
    "STOP_INFRACTION": 0.8,
    "SCENARIO_TIMEOUT": 0.7,
    "YIELD_TO_EMERGENCY_VEHICLE": 0.7,
}
INFRACTION_NAMES = {
    "COLLISION_STATIC": "collisions_layout",
    "COLLISION_PEDESTRIAN": "collisions_pedestrian",
    "COLLISION_VEHICLE": "collisions_vehicle",
    "TRAFFIC_LIGHT_INFRACTION": "red_light",
    "STOP_INFRACTION": "stop_infraction",
    "OUTSIDE_ROUTE_LANES_INFRACTION": "outside_route_lanes",
    "MIN_SPEED_INFRACTION": "min_speed_infractions",
    "YIELD_TO_EMERGENCY_VEHICLE": "yield_emergency_vehicle_infractions",
    "SCENARIO_TIMEOUT": "scenario_timeouts",
    "ROUTE_DEVIATION": "route_dev",
    "VEHICLE_BLOCKED": "vehicle_blocked",
}


@dataclass(frozen=True, slots=True)
class TrafficEvent:
    event_type: str
    message: str
    data: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class RouteStatistics:
    route_id: str
    status: str
    score_route: float
    score_penalty: float
    score_composed: float
    num_infractions: int
    infractions: dict[str, list[str]]
    meta: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentage(event: TrafficEvent, name: str) -> float:
    if event.data is None or name not in event.data:
        raise ValueError(f"traffic event {event.event_type} requires {name!r}")
    value = float(event.data[name])
    return min(max(value, 0.0), 100.0)


def compute_route_statistics(
    *,
    route_id: str,
    events: Sequence[TrafficEvent],
    route_length: float = 0.0,
    duration_game: float = 0.0,
    duration_system: float = 0.0,
    failure_message: str = "",
    route_timed_out: bool = False,
) -> RouteStatistics:
    """Apply the official leaderboard penalty product and route status rules."""

    infractions = {name: [] for name in INFRACTION_NAMES.values()}
    infractions["route_timeout"] = []
    if route_timed_out:
        infractions["route_timeout"].append("Route timeout.")
        failure_message = "Agent timed out"
    score_penalty = 1.0
    score_route = 0.0
    target_reached = False
    for event in events:
        event_type = str(event.event_type)
        infraction_name = INFRACTION_NAMES.get(event_type)
        if event_type in FIXED_PENALTIES:
            score_penalty *= FIXED_PENALTIES[event_type]
        elif event_type == "OUTSIDE_ROUTE_LANES_INFRACTION":
            score_penalty *= 1.0 - _percentage(event, "percentage") / 100.0
        elif event_type == "MIN_SPEED_INFRACTION":
            _percentage(event, "percentage")
        elif event_type == "ROUTE_DEVIATION":
            failure_message = "Agent deviated from the route"
        elif event_type == "VEHICLE_BLOCKED":
            failure_message = "Agent got blocked"
        elif event_type == "ROUTE_COMPLETION":
            score_route = _percentage(event, "route_completed")
            target_reached = score_route >= 100.0
        if infraction_name is not None:
            infractions[infraction_name].append(str(event.message))

    score_route = round(score_route, 6)
    score_penalty = round(score_penalty, 6)
    score_composed = round(max(score_route * score_penalty, 0.0), 6)
    num_infractions = sum(len(values) for values in infractions.values())
    if target_reached:
        status = "Completed" if num_infractions else "Perfect"
    else:
        status = "Failed"
        if failure_message:
            status += f" - {failure_message}"
    return RouteStatistics(
        route_id=str(route_id),
        status=status,
        score_route=score_route,
        score_penalty=score_penalty,
        score_composed=score_composed,
        num_infractions=num_infractions,
        infractions=infractions,
        meta={
            "route_length": round(float(route_length), 3),
            "duration_game": round(float(duration_game), 3),
            "duration_system": round(float(duration_system), 3),
        },
    )


__all__ = [
    "FIXED_PENALTIES",
    "INFRACTION_NAMES",
    "RouteStatistics",
    "TrafficEvent",
    "compute_route_statistics",
]
