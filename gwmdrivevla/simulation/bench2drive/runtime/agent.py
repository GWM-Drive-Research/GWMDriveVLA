"""Framework policy adapter for the bundled leaderboard sensor lifecycle."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

from ..policies.base import PolicyStep, SimulationFrame


EARTH_RADIUS_EQUATOR = 6_378_137.0


def _distance(left: Any, right: Any) -> float:
    if hasattr(left, "distance"):
        return float(left.distance(right))
    return math.sqrt(
        (float(left.x) - float(right.x)) ** 2
        + (float(left.y) - float(right.y)) ** 2
        + (float(left.z) - float(right.z)) ** 2
    )


def downsample_route_ids(route: Sequence[tuple[Any, Any]], sample_factor: float = 1.0) -> list[int]:
    """Match the official leaderboard route downsampling rules."""

    selected: list[int] = []
    previous_option: Any = None
    distance = 0.0
    for index, point in enumerate(route):
        option = point[1]
        option_name = str(getattr(option, "name", option))
        previous_name = str(getattr(previous_option, "name", previous_option))
        lane_change = option_name in {"CHANGELANELEFT", "CHANGELANERIGHT"}
        previous_lane_change = previous_name in {"CHANGELANELEFT", "CHANGELANERIGHT"}
        if previous_option is None or lane_change:
            selected.append(index)
            distance = 0.0
        elif option != previous_option and not previous_lane_change:
            selected.append(index)
            distance = 0.0
        elif distance > float(sample_factor):
            selected.append(index)
            distance = 0.0
        elif index == len(route) - 1:
            selected.append(index)
            distance = 0.0
        else:
            distance += _distance(point[0].location, route[index - 1][0].location)
        previous_option = option
    return selected


def solve_geo_reference(
    global_plan_gps: Sequence[tuple[Mapping[str, Any], Any]],
    global_plan_world: Sequence[tuple[Any, Any]],
) -> tuple[float, float]:
    """Solve the map reference exactly as the published model agents do."""

    try:
        from scipy.optimize import fsolve

        location = global_plan_world[0][0].location
        gps = global_plan_gps[0][0]
        longitude, latitude = float(gps["lon"]), float(gps["lat"])

        def equations(values):
            latitude_reference, longitude_reference = values
            scale = math.cos(math.radians(latitude_reference))
            first = (
                longitude * scale
                - (float(location.x) * latitude_reference * 180.0)
                / (math.pi * EARTH_RADIUS_EQUATOR)
                - scale * longitude_reference
            )
            second = (
                math.log(math.tan(math.radians(latitude + 90.0) / 2.0))
                * EARTH_RADIUS_EQUATOR
                * scale
                + float(location.y)
                - scale
                * EARTH_RADIUS_EQUATOR
                * math.log(
                    math.tan(math.radians(90.0 + latitude_reference) / 2.0)
                )
            )
            return [first, second]

        solution = fsolve(equations, [0.0, 0.0])
        return float(solution[0]), float(solution[1])
    except Exception:
        return 0.0, 0.0


def _vector(value: Any, *, rotation: bool = False) -> list[float]:
    names = ("roll", "pitch", "yaw") if rotation else ("x", "y", "z")
    return [float(getattr(value, name)) for name in names]


class FrameworkAgent:
    """Adapt a small framework policy to the interface consumed by ScenarioManager."""

    def __init__(
        self,
        policy: Any,
        *,
        route_id: str,
        sensor_interface: Any,
        game_time: Any,
        carla_module: Any,
    ) -> None:
        self.policy = policy
        self.route_id = str(route_id)
        self.sensor_interface = sensor_interface
        self._game_time = game_time
        self._carla = carla_module
        self.hero_actor: Any = None
        self.telemetry = {
            name: []
            for name in (
                "acceleration",
                "angular_velocity",
                "forward_vector",
                "right_vector",
                "location",
                "rotation",
            )
        }

    @staticmethod
    def get_ros_version() -> int:
        return -1

    def sensors(self) -> list[dict[str, Any]]:
        return [spec.to_carla() for spec in self.policy.sensor_spec()]

    def set_global_plan(self, global_plan_gps, global_plan_world_coord) -> None:
        selected = downsample_route_ids(global_plan_world_coord, 1.0)
        latitude_reference, longitude_reference = solve_geo_reference(
            global_plan_gps, global_plan_world_coord
        )
        self.policy.reset(
            {
                "route_id": self.route_id,
                "global_plan_gps": [global_plan_gps[index] for index in selected],
                "waypoint_plan_gps": list(global_plan_gps),
                "global_plan_world": [
                    global_plan_world_coord[index] for index in selected
                ],
                "latitude_reference": latitude_reference,
                "longitude_reference": longitude_reference,
                "gps_is_local": False,
            }
        )

    def _physical_telemetry(self) -> Mapping[str, list[float]]:
        if self.hero_actor is None:
            raise RuntimeError("framework agent has no Bench2Drive ego vehicle")
        transform = self.hero_actor.get_transform()
        return {
            "acceleration": _vector(self.hero_actor.get_acceleration()),
            "angular_velocity": _vector(self.hero_actor.get_angular_velocity()),
            "forward_vector": _vector(transform.get_forward_vector()),
            "right_vector": _vector(transform.get_right_vector()),
            "location": _vector(transform.location),
            "rotation": _vector(transform.rotation, rotation=True),
        }

    def __call__(self):
        frame = int(self._game_time.get_frame())
        timestamp = float(self._game_time.get_time())
        sensors = self.sensor_interface.get_data(frame)
        result = self.policy.step(SimulationFrame(frame, timestamp, sensors))
        if not isinstance(result, PolicyStep):
            raise TypeError("closed-loop policy step must return PolicyStep")
        control_value = result.control.clamped()
        control = self._carla.VehicleControl()
        for name in (
            "throttle",
            "steer",
            "brake",
            "hand_brake",
            "reverse",
            "manual_gear_shift",
        ):
            setattr(control, name, getattr(control_value, name))
        for name, value in self._physical_telemetry().items():
            self.telemetry[name].append(value)
        return control

    def destroy(self) -> None:
        self.hero_actor = None


__all__ = [
    "FrameworkAgent",
    "downsample_route_ids",
    "solve_geo_reference",
]
