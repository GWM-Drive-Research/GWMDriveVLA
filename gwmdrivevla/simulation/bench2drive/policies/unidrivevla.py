# Modified for GWMDriveVLA: package integration and release scope.
"""Framework-owned UniDriveVLA policy for Bench2Drive closed-loop evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np

from gwmdrivevla.engine.batch import move_to_device

from ..control import UniDriveVLATrajectoryController
from ..navigation import RoutePlanner
from .base import ClosedLoopPolicy, PolicyStep, SensorSpec, SimulationFrame, VehicleControl
from .unidrivevla_calibration import CAM2IMG, CAMERA_IDS, LIDAR2CAM, LIDAR2EGO, LIDAR2IMG


COMMAND_TEXT = {
    0: "TURN LEFT",
    1: "TURN RIGHT",
    2: "GO STRAIGHT",
    3: "LANE FOLLOW",
    4: "CHANGE LANE LEFT",
    5: "CHANGE LANE RIGHT",
}


def _value(sensors: Mapping[str, Any], name: str) -> Any:
    if name not in sensors:
        raise KeyError(f"UniDriveVLA simulator frame is missing sensor {name}")
    value = sensors[name]
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], int):
        return value[1]
    return value


def _camera_bgr(value: Any, jpeg_quality: int | None) -> np.ndarray:
    image = np.asarray(value)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(f"UniDriveVLA camera frame must be HWC BGR(A), got {image.shape}")
    rgb = image[:, :, :3][:, :, ::-1].copy()
    if jpeg_quality is None:
        decoded = rgb
    else:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("UniDriveVLA official JPEG preprocessing requires OpenCV") from exc
        encoded_ok, encoded = cv2.imencode(
            ".jpg", rgb, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
        )
        if not encoded_ok:
            raise RuntimeError("OpenCV failed to JPEG-encode a UniDriveVLA camera frame")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError("OpenCV failed to JPEG-decode a UniDriveVLA camera frame")
    return decoded[:, :, ::-1].copy()


def _command_index(value: Any) -> int:
    raw = int(getattr(value, "value", value))
    if raw < 0:
        raw = 4
    index = raw - 1
    if not 0 <= index < 6:
        raise ValueError(f"UniDriveVLA Bench2Drive command must be in 1..6, got {raw}")
    return index


class UniDriveVLAClosedLoopPolicy(ClosedLoopPolicy):
    """Preserve the official 20 Hz input, temporal banks, and PID behavior."""

    def __init__(self, model: Any, processor: Any, *, device: Any = None, jpeg_quality: int | None = 20) -> None:
        self.model = model
        self.processor = processor
        self.device = device
        self.jpeg_quality = jpeg_quality
        self.controller = UniDriveVLATrajectoryController()
        self.previous_steer = 0.0
        self._route: Mapping[str, Any] = {}
        self._planner: RoutePlanner | None = None
        self._step = -1
        evaluator = getattr(model, "eval", None)
        if callable(evaluator):
            evaluator()

    def sensor_spec(self) -> Sequence[SensorSpec]:
        cameras = (
            ("CAM_FRONT", 0.80, 0.0, 0.0, 70),
            ("CAM_FRONT_LEFT", 0.27, -0.55, -55.0, 70),
            ("CAM_FRONT_RIGHT", 0.27, 0.55, 55.0, 70),
            ("CAM_BACK", -2.0, 0.0, 180.0, 110),
            ("CAM_BACK_LEFT", -0.32, -0.55, -110.0, 70),
            ("CAM_BACK_RIGHT", -0.32, 0.55, 110.0, 70),
        )
        values = [
            SensorSpec("sensor.camera.rgb", name, x=x, y=y, z=1.60, roll=0.0, pitch=0.0, yaw=yaw, width=1600, height=900, fov=fov)
            for name, x, y, yaw, fov in cameras
        ]
        values.extend(
            (
                SensorSpec("sensor.other.imu", "IMU", x=-1.4, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0, sensor_tick=0.05),
                SensorSpec("sensor.other.gnss", "GPS", x=-1.4, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0, sensor_tick=0.01),
                SensorSpec("sensor.speedometer", "SPEED", reading_frequency=20),
                SensorSpec("sensor.camera.rgb", "bev", x=0.0, y=0.0, z=60.0, roll=0.0, pitch=-90.0, yaw=0.0, width=512, height=512, fov=50.0),
            )
        )
        return tuple(values)

    def reset(self, route: Any) -> None:
        if not isinstance(route, Mapping):
            raise TypeError("UniDriveVLA route context must be a mapping")
        self._route = dict(route)
        self._step = -1
        self.previous_steer = 0.0
        self.controller.reset()
        reset_model = getattr(self.model, "reset_closed_loop", None)
        if callable(reset_model):
            reset_model()
        plan = self._route.get("global_plan_gps") or self._route.get("waypoint_plan_gps")
        if plan is None:
            self._planner = None
        else:
            self._planner = RoutePlanner(
                4.0,
                50.0,
                latitude_reference=float(self._route.get("latitude_reference", 0.0)),
                longitude_reference=float(self._route.get("longitude_reference", 0.0)),
            )
            self._planner.set_route(plan, gps=True)

    def _position(self, gps: Any) -> np.ndarray:
        values = np.asarray(gps, dtype=np.float64).reshape(-1)
        if len(values) < 2:
            raise ValueError("UniDriveVLA GPS must contain latitude and longitude")
        if bool(self._route.get("gps_is_local", False)):
            return values[:2]
        projector = RoutePlanner(
            4.0,
            50.0,
            latitude_reference=float(self._route.get("latitude_reference", 0.0)),
            longitude_reference=float(self._route.get("longitude_reference", 0.0)),
        )
        return projector.gps_to_location(values[:2])

    def _canonical_batch(self, frame: SimulationFrame) -> tuple[dict[str, Any], float, int]:
        position = self._position(_value(frame.sensors, "GPS"))
        if frame.route_command is not None:
            route_command = frame.route_command
        elif self._planner is not None:
            _target, route_command = self._planner.step(position)
        else:
            raise ValueError("UniDriveVLA frame requires route_command or a GPS route plan")
        command = _command_index(route_command)
        one_hot = np.zeros(6, dtype=np.float32)
        one_hot[command] = 1.0

        imu = np.asarray(_value(frame.sensors, "IMU"), dtype=np.float64).reshape(-1)
        if len(imu) < 7:
            raise ValueError("UniDriveVLA IMU must contain acceleration, gyro, and compass")
        compass = float(imu[-1])
        acceleration = imu[:3].copy()
        angular_velocity = imu[3:6].copy()
        if math.isnan(compass):
            compass = 0.0
            acceleration[:] = 0.0
            angular_velocity[:] = 0.0
        speed_value = _value(frame.sensors, "SPEED")
        speed = float(speed_value["speed"] if isinstance(speed_value, Mapping) else speed_value)
        status = np.asarray(
            [speed, acceleration[0], -acceleration[1], -angular_velocity[0], -angular_velocity[1], self.previous_steer],
            dtype=np.float32,
        )

        theta = -compass + np.pi / 2.0
        cosine, sine = np.cos(theta), np.sin(theta)
        ego_to_world = np.eye(4, dtype=np.float64)
        ego_to_world[:2, :2] = ((cosine, -sine), (sine, cosine))
        ego_to_world[:2, 3] = (position[0], -position[1])
        route_id = str(self._route.get("route_id", "route"))
        token = f"{route_id}:{self._step}"
        previous = "" if self._step == 0 else f"{route_id}:{self._step - 1}"
        following = f"{route_id}:{self._step + 1}"
        images = {
            name: _camera_bgr(_value(frame.sensors, name), self.jpeg_quality)
            for name in CAMERA_IDS
        }
        canonical = {
            "meta": {
                "sample_id": [token],
                "scene_id": [route_id],
                "timestamp": [self._step / 20.0],
                "prev_token": [previous],
                "next_token": [following],
            },
            "sensors": {
                "images": [images],
                "camera_names": [list(CAMERA_IDS)],
                "projection": [{name: LIDAR2IMG[name].copy() for name in CAMERA_IDS}],
                "image_size": [{name: (900, 1600) for name in CAMERA_IDS}],
                "calibration": [{name: {"lidar_to_camera": LIDAR2CAM[name].copy()} for name in CAMERA_IDS}],
                "lidar": [{"lidar_to_ego": LIDAR2EGO.copy()}],
            },
            "ego": {"pose": [ego_to_world], "status": [status], "history": [None]},
            "navigation": {"command": [one_hot]},
            "features": {},
            "targets": {},
        }
        return canonical, speed, command

    def step(self, frame: SimulationFrame) -> PolicyStep:
        self._step += 1
        canonical_batch, speed, command = self._canonical_batch(frame)
        native_batch = self.processor.prepare(canonical_batch, training=False)
        if self.device is not None:
            native_batch = move_to_device(native_batch, self.device)
        prediction = self.model.infer_closed_loop(native_batch, canonical_batch)
        planning = prediction.get("planning") if isinstance(prediction, Mapping) else None
        if not isinstance(planning, Mapping) or "trajectory" not in planning:
            raise TypeError("UniDriveVLA closed-loop prediction requires planning.trajectory")
        trajectory = np.asarray(planning["trajectory"], dtype=np.float64)
        result = self.controller.control(trajectory, speed=speed, target=trajectory[-1])
        control = result.control.clamped()
        brake = 0.0 if control.brake < 0.05 or control.throttle > control.brake else control.brake
        control = VehicleControl(throttle=min(control.throttle, 0.75), steer=control.steer, brake=brake)
        self.previous_steer = control.steer
        return PolicyStep(
            control,
            {
                **result.telemetry,
                "frame": int(frame.frame),
                "inference": True,
                "agent": "unidrivevla_b2d",
                "command": command,
                "command_text": COMMAND_TEXT[command],
            },
        )

    def close(self) -> None:
        self._planner = None
        self._route = {}


__all__ = ["CAM2IMG", "CAMERA_IDS", "COMMAND_TEXT", "LIDAR2CAM", "LIDAR2EGO", "LIDAR2IMG", "UniDriveVLAClosedLoopPolicy"]
