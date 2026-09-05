"""Trajectory-to-vehicle control profiles used by integrated policies."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from .policies.base import VehicleControl


@dataclass(frozen=True, slots=True)
class ControlResult:
    control: VehicleControl
    telemetry: dict[str, Any]


class PID:
    def __init__(
        self,
        *,
        k_p: float = 1.0,
        k_i: float = 0.0,
        k_d: float = 0.0,
        window: int = 20,
        anti_windup: bool = False,
    ) -> None:
        if window <= 0:
            raise ValueError("PID window must be positive")
        self.k_p = float(k_p)
        self.k_i = float(k_i)
        self.k_d = float(k_d)
        self.window_size = int(window)
        self.anti_windup = bool(anti_windup)
        self.reset()

    def reset(self) -> None:
        self.values = deque([0.0] * self.window_size, maxlen=self.window_size)
        self.error = 0.0
        self.integral = 0.0
        self.derivative = 0.0

    def step(self, error: float) -> float:
        error = float(error)
        if self.anti_windup and self.values[-1] and error * self.values[-1] < 0:
            self.values = deque([0.0] * self.window_size, maxlen=self.window_size)
        self.error = error
        self.values.append(error)
        self.integral = float(np.mean(self.values))
        self.derivative = float(self.values[-1] - self.values[-2])
        return (
            self.k_p * self.error
            + self.k_i * self.integral
            + self.k_d * self.derivative
        )


class DriveMoETrajectoryController:
    def __init__(self) -> None:
        self.brake_speed = 0.1
        self.brake_ratio = 1.1
        self.clip_delta = 0.25
        self.aim_distance_threshold = 5.5
        self.aim_distance_slow = 5.5
        self.aim_distance_fast = 8.5
        self.clip_throttle = 0.75
        self.turn_controller = PID(k_p=1.25, k_i=0.75, k_d=0.3, window=20)
        self.speed_controller = PID(k_p=5.0, k_i=0.5, k_d=1.0, window=20)

    def reset(self) -> None:
        self.turn_controller.reset()
        self.speed_controller.reset()

    def control(self, waypoints: Any, *, speed: float) -> ControlResult:
        points = np.asarray(waypoints, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 8:
            raise ValueError("DriveMoE controller requires at least eight XY waypoints")
        speed = float(speed)
        desired_speed = float(np.linalg.norm(points[7] - points[0]) * 2.0)
        brake = desired_speed < self.brake_speed or (
            desired_speed > 0.0 and speed / desired_speed > self.brake_ratio
        )
        delta = float(np.clip(desired_speed - speed, 0.0, self.clip_delta))
        throttle = 0.0 if brake else self.speed_controller.step(delta)
        throttle = float(np.clip(throttle, 0.0, self.clip_throttle))
        aim_distance = (
            self.aim_distance_slow
            if desired_speed < self.aim_distance_threshold
            else self.aim_distance_fast
        )
        aim_index = len(points) - 1
        for index, point in enumerate(points):
            if np.linalg.norm(point) >= aim_distance:
                aim_index = index
                break
        aim = points[aim_index]
        angle = float(np.degrees(np.arctan2(aim[1], aim[0])) / 90.0)
        if speed < 0.01:
            angle = 0.0
        steer = float(np.clip(self.turn_controller.step(angle), -1.0, 1.0))
        return ControlResult(
            VehicleControl(throttle=throttle, steer=steer, brake=float(brake)),
            {
                "speed": speed,
                "desired_speed": desired_speed,
                "aim_distance": float(aim_distance),
                "aim_index": int(aim_index),
                "angle": angle,
                "error": self.turn_controller.error,
                "integral": self.turn_controller.integral,
                "derivative": self.turn_controller.derivative,
            },
        )


class UniDriveVLATrajectoryController:
    def __init__(
        self,
        *,
        turn_kp: float = 1.0,
        turn_ki: float = 0.75,
        turn_kd: float = 0.0,
        turn_window: int = 10,
        speed_kp: float = 3.0,
        speed_ki: float = 0.5,
        speed_kd: float = 1.0,
        speed_window: int = 10,
        max_throttle: float = 0.75,
        brake_speed: float = 0.4,
        brake_ratio: float = 1.1,
        clip_delta: float = 0.25,
        aim_dist_low: float = 2.0,
        aim_dist_high: float = 8.0,
    ) -> None:
        self.turn_controller = PID(
            k_p=turn_kp,
            k_i=turn_ki,
            k_d=turn_kd,
            window=turn_window,
            anti_windup=True,
        )
        self.speed_controller = PID(
            k_p=speed_kp,
            k_i=speed_ki,
            k_d=speed_kd,
            window=speed_window,
        )
        self.max_throttle = float(max_throttle)
        self.brake_speed = float(brake_speed)
        self.brake_ratio = float(brake_ratio)
        self.clip_delta = float(clip_delta)
        self.aim_dist_low = float(aim_dist_low)
        self.aim_dist_high = float(aim_dist_high)

    def reset(self) -> None:
        self.turn_controller.reset()
        self.speed_controller.reset()

    def control(self, waypoints: Any, *, speed: float, target: Any) -> ControlResult:
        points = np.asarray(waypoints, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            raise ValueError("UniDriveVLA controller requires at least two XY waypoints")
        speed = float(speed)
        desired_speed = float(
            sum(np.linalg.norm(points[index + 1] - points[index]) for index in range(len(points) - 1))
            * 2.0
            / (len(points) - 1)
        )
        dynamic_aim_dist = float(
            np.clip(speed, self.aim_dist_low, self.aim_dist_high)
        )
        aim = points[0]
        best_norm = 1e5
        for index in range(len(points) - 1):
            norm = float(np.linalg.norm((points[index + 1] + points[index]) / 2.0))
            if abs(dynamic_aim_dist - best_norm) > abs(dynamic_aim_dist - norm):
                aim = points[index]
                best_norm = norm
        angle = float(np.degrees(np.pi / 2.0 - np.arctan2(aim[1], aim[0])) / 90.0)
        target_point = np.asarray(target, dtype=np.float64)
        angle_target = float(
            np.degrees(np.pi / 2.0 - np.arctan2(target_point[1], target_point[0]))
            / 90.0
        )
        steer = float(np.clip(self.turn_controller.step(angle), -1.0, 1.0))
        delta = float(np.clip(desired_speed - speed, 0.0, self.clip_delta))
        brake = desired_speed < self.brake_speed or (
            desired_speed > 0.0 and speed / desired_speed > self.brake_ratio
        )
        throttle = float(
            np.clip(self.speed_controller.step(delta), 0.0, self.max_throttle)
        )
        if brake:
            throttle = 0.0
        return ControlResult(
            VehicleControl(throttle=throttle, steer=steer, brake=float(brake)),
            {
                "speed": speed,
                "desired_speed": desired_speed,
                "dynamic_aim_dist": dynamic_aim_dist,
                "aim": tuple(float(value) for value in aim),
                "target": tuple(float(value) for value in target_point),
                "angle": angle,
                "angle_target": angle_target,
                "delta": delta,
            },
        )


__all__ = [
    "ControlResult",
    "DriveMoETrajectoryController",
    "PID",
    "UniDriveVLATrajectoryController",
]
