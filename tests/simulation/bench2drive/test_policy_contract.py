from __future__ import annotations

from cwmdrivevla.simulation.bench2drive.policies.base import (
    ClosedLoopPolicy,
    PolicyStep,
    SensorSpec,
    SimulationFrame,
    VehicleControl,
    validate_sensor_specs,
)


class _Policy(ClosedLoopPolicy):
    def __init__(self):
        self.route = None
        self.closed = False

    def sensor_spec(self):
        return (SensorSpec("sensor.camera.rgb", "front", width=800, height=450),)

    def reset(self, route):
        self.route = route

    def step(self, frame):
        return PolicyStep(
            VehicleControl(throttle=0.25, steer=-0.1, brake=0.0),
            {"frame": frame.frame, "route": self.route},
        )

    def close(self):
        self.closed = True


def test_closed_loop_policy_exposes_small_framework_contract():
    policy = _Policy()
    specs = validate_sensor_specs(policy.sensor_spec())
    policy.reset("route-1")
    result = policy.step(SimulationFrame(12, 1.5, {"front": "image"}))
    policy.close()

    assert specs[0].to_carla() == {
        "type": "sensor.camera.rgb",
        "id": "front",
        "width": 800,
        "height": 450,
    }
    assert result.control == VehicleControl(0.25, -0.1, 0.0)
    assert result.telemetry == {"frame": 12, "route": "route-1"}
    assert policy.closed


def test_vehicle_control_clamps_to_carla_ranges():
    assert VehicleControl(throttle=2, steer=-3, brake=-1).clamped() == VehicleControl(
        throttle=1.0,
        steer=-1.0,
        brake=0.0,
    )


def test_sensor_validation_rejects_duplicate_ids():
    try:
        validate_sensor_specs(
            (
                SensorSpec("sensor.camera.rgb", "front"),
                SensorSpec("sensor.other.imu", "front"),
            )
        )
    except ValueError as exc:
        assert "duplicate sensor id" in str(exc)
    else:
        raise AssertionError("duplicate sensor IDs must be rejected")
