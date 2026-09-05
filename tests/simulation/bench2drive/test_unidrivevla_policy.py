from __future__ import annotations

import numpy as np

from cwmdrivevla.simulation.bench2drive.policies.base import SimulationFrame
from cwmdrivevla.simulation.bench2drive.policies.unidrivevla import (
    CAM2IMG,
    CAMERA_IDS,
    LIDAR2EGO,
    LIDAR2IMG,
    UniDriveVLAClosedLoopPolicy,
)


class _Processor:
    def __init__(self):
        self.samples = []

    def prepare(self, canonical_batch, *, training):
        assert training is False
        self.samples.append(canonical_batch)
        return {"prepared": canonical_batch}


class _Model:
    def __init__(self):
        self.calls = []
        self.resets = 0

    def eval(self):
        return self

    def reset_closed_loop(self):
        self.resets += 1

    def infer_closed_loop(self, native_batch, canonical_batch):
        self.calls.append((native_batch, canonical_batch))
        return {
            "planning": {
                "trajectory": np.stack(
                    [np.asarray([float(index), 0.0]) for index in range(6)]
                )
            }
        }


def _frame(index: int, *, command: int = 4) -> SimulationFrame:
    image = np.zeros((2, 2, 4), dtype=np.uint8)
    image[..., 0] = 10
    image[..., 1] = 20
    image[..., 2] = 30
    sensors = {name: image.copy() for name in CAMERA_IDS}
    sensors.update(
        {
            "GPS": np.asarray([float(index), 2.0, 0.0]),
            "IMU": np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, np.pi / 2]),
            "SPEED": {"speed": 3.5},
        }
    )
    return SimulationFrame(
        frame=index,
        timestamp=index / 20.0,
        sensors=sensors,
        route_target=np.asarray([100.0, 0.0]),
        route_command=command,
    )


def test_unidrivevla_policy_matches_official_sensors_and_calibration():
    policy = UniDriveVLAClosedLoopPolicy(_Model(), _Processor(), jpeg_quality=None)

    sensors = [spec.to_carla() for spec in policy.sensor_spec()]

    assert [sensor["id"] for sensor in sensors] == [
        *CAMERA_IDS,
        "IMU",
        "GPS",
        "SPEED",
        "bev",
    ]
    assert sensors[-1]["z"] == 60.0
    assert LIDAR2IMG["CAM_FRONT"].shape == (4, 4)
    assert LIDAR2IMG["CAM_FRONT"][0, 0] == 1142.51841
    assert CAM2IMG["CAM_BACK"][0, 0] == 560.166031
    np.testing.assert_array_equal(
        LIDAR2EGO,
        np.asarray(
            [
                [0.0, 1.0, 0.0, -0.39],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.84],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
    )


def test_unidrivevla_policy_runs_every_20hz_frame_with_official_inputs():
    model = _Model()
    processor = _Processor()
    policy = UniDriveVLAClosedLoopPolicy(model, processor, jpeg_quality=None)
    policy.reset({"route_id": "route-1", "gps_is_local": True})

    first = policy.step(_frame(0, command=4))
    second = policy.step(_frame(1, command=6))

    assert len(model.calls) == 2
    assert first.telemetry["inference"] is True
    assert second.telemetry["command"] == 5
    first_batch = processor.samples[0]
    assert first_batch["meta"]["sample_id"] == ["route-1:0"]
    assert first_batch["meta"]["prev_token"] == [""]
    assert first_batch["meta"]["next_token"] == ["route-1:1"]
    np.testing.assert_array_equal(
        first_batch["navigation"]["command"][0],
        np.asarray([0, 0, 0, 1, 0, 0], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        first_batch["ego"]["status"][0],
        np.asarray([3.5, 1.0, -2.0, -4.0, -5.0, 0.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        first_batch["sensors"]["lidar"][0]["lidar_to_ego"], LIDAR2EGO
    )
    assert first.control.brake == 1.0


def test_unidrivevla_policy_reset_clears_model_and_pid_temporal_state():
    model = _Model()
    policy = UniDriveVLAClosedLoopPolicy(model, _Processor(), jpeg_quality=None)
    policy.reset({"route_id": "route-1", "gps_is_local": True})
    policy.step(_frame(0))
    assert policy.controller.turn_controller.values[-1] != 0.0

    policy.reset({"route_id": "route-2", "gps_is_local": True})

    assert model.resets == 2
    assert policy.controller.turn_controller.integral == 0.0
    assert policy.previous_steer == 0.0


def test_unidrivevla_uses_official_downsampled_global_plan_not_drivemoe_hack():
    policy = UniDriveVLAClosedLoopPolicy(_Model(), _Processor(), jpeg_quality=None)
    global_plan = [
        ({"lat": 42.0, "lon": 2.0}, 4),
        ({"lat": 42.0001, "lon": 2.0001}, 4),
    ]
    waypoint_plan = [
        ({"lat": 42.0, "lon": 2.0}, 4),
        ({"lat": 42.00005, "lon": 2.00005}, 4),
        ({"lat": 42.0001, "lon": 2.0001}, 4),
    ]

    policy.reset(
        {
            "route_id": "route-1",
            "global_plan_gps": global_plan,
            "waypoint_plan_gps": waypoint_plan,
            "latitude_reference": 42.0,
            "longitude_reference": 2.0,
        }
    )

    assert len(policy._planner.route) == len(global_plan)
