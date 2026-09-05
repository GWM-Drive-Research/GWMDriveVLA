from __future__ import annotations

import numpy as np
import pytest

from cwmdrivevla.simulation.bench2drive.control import (
    DriveMoETrajectoryController,
    PID,
    UniDriveVLATrajectoryController,
)


def test_pid_matches_official_zero_prefilled_window_and_resets():
    controller = PID(k_p=1.0, k_i=2.0, k_d=3.0, window=4)

    assert controller.step(1.0) == pytest.approx(4.5)
    controller.reset()

    assert controller.error == 0.0
    assert controller.integral == 0.0
    assert controller.derivative == 0.0
    assert controller.step(0.0) == 0.0


def test_drivemoe_controller_matches_official_straight_trajectory():
    controller = DriveMoETrajectoryController()
    waypoints = np.stack([np.asarray([float(index), 0.0]) for index in range(8)])

    result = controller.control(waypoints, speed=1.0)

    assert result.control.steer == pytest.approx(0.0)
    assert result.control.brake == 0.0
    assert result.control.throttle == pytest.approx(0.75)
    assert result.telemetry["desired_speed"] == pytest.approx(14.0)
    assert result.telemetry["aim_index"] == 7


def test_drivemoe_controller_reset_removes_integral_state():
    controller = DriveMoETrajectoryController()
    turning = np.stack([np.asarray([float(index), float(index)]) for index in range(8)])
    controller.control(turning, speed=2.0)
    assert controller.turn_controller.integral != 0

    controller.reset()

    assert controller.turn_controller.integral == 0


def test_unidrivevla_controller_matches_official_configured_baseline():
    controller = UniDriveVLATrajectoryController(
        turn_kp=1.0,
        turn_ki=0.75,
        turn_kd=0.0,
        turn_window=10,
        speed_kp=3.0,
        speed_ki=0.5,
        speed_kd=1.0,
        speed_window=10,
        aim_dist_low=2.0,
        aim_dist_high=8.0,
    )
    trajectory = np.asarray(
        [[0.0, 1.0], [0.0, 2.0], [0.0, 3.0], [0.0, 4.0]],
        dtype=np.float64,
    )

    result = controller.control(trajectory, speed=1.0, target=trajectory[-1])

    assert result.control.steer == pytest.approx(0.0)
    assert result.control.brake == 0.0
    assert 0.0 < result.control.throttle <= 0.75
    assert result.telemetry["desired_speed"] == pytest.approx(2.0)
    assert result.telemetry["dynamic_aim_dist"] == pytest.approx(2.0)
