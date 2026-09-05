from __future__ import annotations

import numpy as np

from cwmdrivevla.simulation.bench2drive.policies.base import SimulationFrame
from cwmdrivevla.simulation.bench2drive.policies.drivemoe import (
    DriveMoEClosedLoopPolicy,
)


CAMERAS = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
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

    def infer_closed_loop(self, native_batch):
        self.calls.append(native_batch)
        return {
            "planning": {
                "trajectory": np.stack(
                    [np.asarray([float(index), 0.0]) for index in range(8)]
                )
            }
        }


def _frame(index: int) -> SimulationFrame:
    image = np.full((2, 2, 4), index, dtype=np.uint8)
    sensors = {name: image.copy() for name in CAMERAS}
    sensors.update(
        {
            "GPS": np.asarray([float(index), 0.0, 0.0]),
            "IMU": np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.pi / 2]),
            "SPEED": {"speed": float(index)},
        }
    )
    return SimulationFrame(
        frame=index,
        timestamp=index / 20.0,
        sensors=sensors,
        route_target=np.asarray([100.0, 0.0]),
    )


def test_drivemoe_policy_matches_official_sensor_layout():
    policy = DriveMoEClosedLoopPolicy(_Model(), _Processor(), jpeg_quality=None)

    sensors = [spec.to_carla() for spec in policy.sensor_spec()]

    assert [sensor["id"] for sensor in sensors] == [
        "CAM_FRONT",
        "CAM_FRONT_LEFT",
        "CAM_FRONT_RIGHT",
        "CAM_BACK",
        "CAM_BACK_LEFT",
        "CAM_BACK_RIGHT",
        "GPS",
        "IMU",
        "SPEED",
        "bev",
    ]
    assert sensors[0] == {
        "type": "sensor.camera.rgb",
        "id": "CAM_FRONT",
        "x": 0.8,
        "y": 0.0,
        "z": 1.6,
        "roll": 0.0,
        "pitch": 0.0,
        "yaw": 0.0,
        "width": 1600,
        "height": 900,
        "fov": 70,
    }


def test_drivemoe_policy_uses_11_frame_queue_and_every_other_frame_inference():
    model = _Model()
    processor = _Processor()
    policy = DriveMoEClosedLoopPolicy(model, processor, jpeg_quality=None)
    policy.reset({"route_id": "route-1", "gps_is_local": True})

    warmup = [policy.step(_frame(index)) for index in range(11)]
    inferred = policy.step(_frame(11))
    reused = policy.step(_frame(12))

    assert all(step.control.brake == 1.0 for step in warmup)
    assert len(model.calls) == 1
    assert reused is inferred
    canonical = processor.samples[0]
    assert canonical["meta"]["sample_id"] == ["route-1:11"]
    assert canonical["ego"]["status"]["speed"].tolist() == [2.0, 4.0, 6.0, 8.0, 10.0]
    front = canonical["sensors"]["images"]["CAM_FRONT"][0]
    assert front[0][0, 0, 0] == 9
    assert front[1][0, 0, 0] == 11
    assert canonical["navigation"]["route"].shape == (5, 2)
    assert inferred.telemetry["inference"] is True


def test_drivemoe_policy_reset_clears_temporal_and_pid_state():
    model = _Model()
    policy = DriveMoEClosedLoopPolicy(model, _Processor(), jpeg_quality=None)
    policy.reset({"route_id": "route-1", "gps_is_local": True})
    for index in range(12):
        policy.step(_frame(index))
    assert model.calls

    policy.reset({"route_id": "route-2", "gps_is_local": True})
    result = policy.step(_frame(0))

    assert result.control.brake == 1.0
    assert len(policy.history) == 1
    assert policy.controller.turn_controller.integral == 0.0
