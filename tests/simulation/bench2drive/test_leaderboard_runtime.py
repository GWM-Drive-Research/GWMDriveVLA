from __future__ import annotations

from dataclasses import dataclass

import pytest

from cwmdrivevla.simulation.bench2drive.policies.base import (
    PolicyStep,
    SensorSpec,
    VehicleControl,
)
from cwmdrivevla.simulation.bench2drive.runtime.agent import FrameworkAgent
from cwmdrivevla.simulation.bench2drive.runtime.leaderboard import (
    _activate_carla_python_api,
    _world_settings,
    junction_completion,
    route_metadata,
)
from cwmdrivevla.simulation.bench2drive.runtime.vendor import bundled_runtime_root


@dataclass
class _Vector:
    x: float
    y: float
    z: float


@dataclass
class _Rotation:
    roll: float
    pitch: float
    yaw: float


class _Transform:
    def __init__(self, x=1.0, y=2.0, z=3.0):
        self.location = _Vector(x, y, z)
        self.rotation = _Rotation(4.0, 5.0, 6.0)

    def get_forward_vector(self):
        return _Vector(1.0, 0.0, 0.0)

    def get_right_vector(self):
        return _Vector(0.0, 1.0, 0.0)


class _Vehicle:
    def get_acceleration(self):
        return _Vector(0.1, 0.2, 0.3)

    def get_angular_velocity(self):
        return _Vector(0.4, 0.5, 0.6)

    def get_transform(self):
        return _Transform()


class _Policy:
    def __init__(self):
        self.route = None
        self.frames = []

    def sensor_spec(self):
        return (SensorSpec("sensor.speedometer", "SPEED", reading_frequency=20),)

    def reset(self, route):
        self.route = route

    def step(self, frame):
        self.frames.append(frame)
        return PolicyStep(
            VehicleControl(throttle=1.2, steer=-2.0, brake=-1.0),
            {"model": "ok"},
        )


class _SensorInterface:
    def get_data(self, frame):
        return {"SPEED": (frame, {"speed": 3.0})}


class _GameTime:
    @staticmethod
    def get_frame():
        return 12

    @staticmethod
    def get_time():
        return 0.6


class _CarlaControl:
    pass


class _Carla:
    VehicleControl = _CarlaControl


def test_framework_agent_bridges_policy_sensors_control_and_physical_telemetry():
    policy = _Policy()
    agent = FrameworkAgent(
        policy,
        route_id="RouteScenario_1711_rep0",
        sensor_interface=_SensorInterface(),
        game_time=_GameTime,
        carla_module=_Carla,
    )
    gps_plan = [({"lat": 42.0, "lon": 2.0, "z": 0.0}, "LANEFOLLOW")]
    world_plan = [(_Transform(0.0, 0.0, 0.0), "LANEFOLLOW")]
    agent.hero_actor = _Vehicle()

    agent.set_global_plan(gps_plan, world_plan)
    control = agent()

    assert agent.sensors() == [
        {"type": "sensor.speedometer", "id": "SPEED", "reading_frequency": 20}
    ]
    assert policy.route["route_id"] == "RouteScenario_1711_rep0"
    assert policy.route["global_plan_gps"] == gps_plan
    assert control.throttle == 1.0
    assert control.steer == -1.0
    assert control.brake == 0.0
    assert control.manual_gear_shift is False
    assert policy.frames[0].frame == 12
    assert agent.telemetry["acceleration"] == [[0.1, 0.2, 0.3]]
    assert agent.telemetry["rotation"] == [[4.0, 5.0, 6.0]]


class _Waypoint:
    def __init__(self, is_junction):
        self.is_junction = is_junction


class _Map:
    def __init__(self, junction_index):
        self.index = 0
        self.junction_index = junction_index

    def get_waypoint(self, _location):
        value = _Waypoint(self.index == self.junction_index)
        self.index += 1
        return value


class _ScenarioConfig:
    type = "VanillaSignalizedTurnEncounterRedLight"


class _RouteConfig:
    scenario_configs = [_ScenarioConfig()]


def test_route_metadata_is_generated_from_embedded_scenario_and_interpolated_route():
    interpolated = [(_Transform(float(index), 0.0, 0.0), None) for index in range(20)]

    assert junction_completion(interpolated, _Map(junction_index=2)) == pytest.approx(
        11.0 / 20.0
    )
    assert route_metadata(_RouteConfig(), interpolated, _Map(junction_index=2)) == {
        "scenario_type": "VanillaSignalizedTurnEncounterRedLight",
        "junction_completion": pytest.approx(11.0 / 20.0),
    }


def test_junction_completion_rejects_routes_without_a_junction():
    interpolated = [(_Transform(float(index), 0.0, 0.0), None) for index in range(3)]

    with pytest.raises(RuntimeError, match="does not contain a junction"):
        junction_completion(interpolated, _Map(junction_index=-1))


def test_asynchronous_world_settings_never_pass_none_to_carla():
    calls = []

    class Carla:
        @staticmethod
        def WorldSettings(**kwargs):
            calls.append(kwargs)
            return kwargs

    settings = _world_settings(Carla, synchronous=False)

    assert settings["synchronous_mode"] is False
    assert settings.get("fixed_delta_seconds", 0.0) == 0.0
    assert all(value is not None for value in settings.values())


def test_bench2drive_runtime_is_bundled_inside_framework_with_mit_licenses():
    root = bundled_runtime_root()

    assert "cwmdrivevla" in root.parts
    assert (root / "leaderboard" / "LICENSE").is_file()
    assert (root / "scenario_runner" / "LICENSE").is_file()
    assert (root / "leaderboard" / "leaderboard" / "scenarios" / "route_scenario.py").is_file()
    assert (root / "scenario_runner" / "srunner" / "scenarios" / "basic_scenario.py").is_file()


def test_carla_root_adds_agents_without_shadowing_installed_python_wheel(
    tmp_path, monkeypatch
):
    installed = tmp_path / "installed"
    (installed / "carla").mkdir(parents=True)
    (installed / "carla" / "__init__.py").write_text("VERSION = 'cp310'\n")
    root = tmp_path / "CARLA_0.9.15"
    python_api = root / "PythonAPI" / "carla"
    (python_api / "agents").mkdir(parents=True)
    dist = python_api / "dist"
    dist.mkdir()
    incompatible = dist / "carla-0.9.15-py3.7-linux-x86_64.egg"
    incompatible.write_text("old")
    monkeypatch.syspath_prepend(str(installed))

    _activate_carla_python_api(root)

    assert str(python_api) in __import__("sys").path
    assert str(incompatible) not in __import__("sys").path
    import carla

    assert carla.VERSION == "cp310"
