"""Framework-owned DriveMoE policy for Bench2Drive closed-loop evaluation."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np

from cwmdrivevla.engine.batch import move_to_device

from ..control import DriveMoETrajectoryController
from ..navigation import RoutePlanner
from .base import (
    ClosedLoopPolicy,
    PolicyStep,
    SensorSpec,
    SimulationFrame,
    VehicleControl,
)


CAMERA_IDS = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)


def _value(sensors: Mapping[str, Any], name: str) -> Any:
    if name not in sensors:
        raise KeyError(f"DriveMoE simulator frame is missing sensor {name}")
    value = sensors[name]
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], int):
        return value[1]
    return value


def _camera_rgb(value: Any, jpeg_quality: int | None) -> np.ndarray:
    image = np.asarray(value)
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(f"DriveMoE camera frame must be HWC BGR(A), got {image.shape}")
    image = image[:, :, :3][:, :, ::-1].copy()
    if jpeg_quality is None:
        return image
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("DriveMoE official JPEG preprocessing requires OpenCV") from exc
    encoded_ok, encoded = cv2.imencode(
        ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    )
    if not encoded_ok:
        raise RuntimeError("OpenCV failed to JPEG-encode a DriveMoE camera frame")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("OpenCV failed to JPEG-decode a DriveMoE camera frame")
    return decoded


class DriveMoEClosedLoopPolicy(ClosedLoopPolicy):
    """Preserve the official 20 Hz input and 10 Hz inference behavior."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        *,
        device: Any = None,
        queue_length: int = 11,
        inference_stride: int = 2,
        jpeg_quality: int | None = 20,
    ) -> None:
        self.model = model
        self.processor = processor
        self.device = device
        self.queue_length = int(queue_length)
        self.inference_stride = int(inference_stride)
        self.jpeg_quality = jpeg_quality
        if self.queue_length != 11 or self.inference_stride != 2:
            raise ValueError("DriveMoE official policy requires queue_length=11 and stride=2")
        self.history: deque[dict[str, Any]] = deque(maxlen=self.queue_length)
        self.controller = DriveMoETrajectoryController()
        self._route: Mapping[str, Any] = {}
        self._planner: RoutePlanner | None = None
        self._step = -1
        self._last_step = PolicyStep(VehicleControl(brake=1.0), {"inference": False})
        evaluator = getattr(model, "eval", None)
        if callable(evaluator):
            evaluator()

    def sensor_spec(self) -> Sequence[SensorSpec]:
        camera_values = (
            ("CAM_FRONT", 0.80, 0.0, 0.0, 70),
            ("CAM_FRONT_LEFT", 0.27, -0.55, -55.0, 70),
            ("CAM_FRONT_RIGHT", 0.27, 0.55, 55.0, 70),
            ("CAM_BACK", -2.0, 0.0, 180.0, 110),
            ("CAM_BACK_LEFT", -0.32, -0.55, -110.0, 70),
            ("CAM_BACK_RIGHT", -0.32, 0.55, 110.0, 70),
        )
        sensors = [
            SensorSpec(
                "sensor.camera.rgb",
                name,
                x=x,
                y=y,
                z=1.60,
                roll=0.0,
                pitch=0.0,
                yaw=yaw,
                width=1600,
                height=900,
                fov=fov,
            )
            for name, x, y, yaw, fov in camera_values
        ]
        sensors.extend(
            (
                SensorSpec(
                    "sensor.other.gnss",
                    "GPS",
                    x=-1.4,
                    y=0.0,
                    z=0.0,
                    roll=0.0,
                    pitch=0.0,
                    yaw=0.0,
                    sensor_tick=0.01,
                ),
                SensorSpec(
                    "sensor.other.imu",
                    "IMU",
                    x=-1.4,
                    y=0.0,
                    z=0.0,
                    roll=0.0,
                    pitch=0.0,
                    yaw=0.0,
                    sensor_tick=0.05,
                ),
                SensorSpec("sensor.speedometer", "SPEED", reading_frequency=20),
                SensorSpec(
                    "sensor.camera.rgb",
                    "bev",
                    x=0.0,
                    y=0.0,
                    z=50.0,
                    roll=0.0,
                    pitch=-90.0,
                    yaw=0.0,
                    width=512,
                    height=512,
                    fov=50.0,
                ),
            )
        )
        return tuple(sensors)

    def reset(self, route: Any) -> None:
        if not isinstance(route, Mapping):
            raise TypeError("DriveMoE route context must be a mapping")
        self._route = dict(route)
        self.history.clear()
        self.controller.reset()
        self._step = -1
        self._last_step = PolicyStep(VehicleControl(brake=1.0), {"inference": False})
        plan = self._route.get("waypoint_plan_gps") or self._route.get("global_plan_gps")
        if plan is None:
            self._planner = None
        else:
            self._planner = RoutePlanner(
                7.5,
                25.0,
                latitude_reference=float(self._route.get("latitude_reference", 0.0)),
                longitude_reference=float(self._route.get("longitude_reference", 0.0)),
            )
            self._planner.set_route(plan, gps=True)

    def _position(self, gps: Any) -> np.ndarray:
        values = np.asarray(gps, dtype=np.float64).reshape(-1)
        if len(values) < 3:
            raise ValueError("DriveMoE GPS must contain latitude, longitude, altitude")
        if bool(self._route.get("gps_is_local", False)):
            return values[:3]
        latitude_reference = float(self._route.get("latitude_reference", 0.0))
        longitude_reference = float(self._route.get("longitude_reference", 0.0))
        projector = RoutePlanner(
            7.5,
            25.0,
            latitude_reference=latitude_reference,
            longitude_reference=longitude_reference,
        )
        xy = projector.gps_to_location(values[:2])
        return np.asarray([xy[0], xy[1], values[2]], dtype=np.float64)

    def _tick(self, frame: SimulationFrame) -> dict[str, Any]:
        gps = np.asarray(_value(frame.sensors, "GPS"), dtype=np.float64)
        position = self._position(gps)
        if frame.route_target is not None:
            command_world = np.asarray(frame.route_target, dtype=np.float64)[:2]
        elif self._planner is not None:
            command_world, _command = self._planner.step(position[:2])
        else:
            raise ValueError("DriveMoE frame requires route_target or a GPS route plan")
        imu = np.asarray(_value(frame.sensors, "IMU"), dtype=np.float64).reshape(-1)
        if len(imu) < 7:
            raise ValueError("DriveMoE IMU must contain acceleration, gyro, and compass")
        compass = float(imu[-1])
        if math.isnan(compass):
            compass = 0.0
        speed_value = _value(frame.sensors, "SPEED")
        speed = (
            float(speed_value["speed"])
            if isinstance(speed_value, Mapping)
            else float(speed_value)
        )
        return {
            "frame": int(frame.frame),
            "images": {
                name: _camera_rgb(_value(frame.sensors, name), self.jpeg_quality)
                for name in CAMERA_IDS
            },
            "position": position,
            "speed": speed,
            "heading": compass - np.pi / 2.0,
            "acceleration": imu[:3].astype(np.float32),
            "angular_velocity": imu[3:6].astype(np.float32),
            "command_world": command_world,
        }

    def _canonical_batch(self, current: dict[str, Any]) -> dict[str, Any]:
        values = tuple(self.history)
        selected = values[1::2]
        if len(selected) != 5:
            raise RuntimeError(f"DriveMoE expected five history states, got {len(selected)}")
        ego_position = current["position"]
        ego_heading = float(current["heading"])
        rotation = np.asarray(
            [
                [np.cos(ego_heading), np.sin(ego_heading)],
                [-np.sin(ego_heading), np.cos(ego_heading)],
            ],
            dtype=np.float64,
        )
        route = np.stack(
            [rotation.dot(value["command_world"] - ego_position[:2]) for value in selected]
        ).astype(np.float32)
        images: dict[str, Any] = {
            "CAM_FRONT": [
                [values[-3]["images"]["CAM_FRONT"], current["images"]["CAM_FRONT"]]
            ]
        }
        for name in CAMERA_IDS[1:]:
            images[name] = [current["images"][name]]
        route_id = str(self._route.get("route_id", "route"))
        return {
            "meta": {"sample_id": [f"{route_id}:{current['frame']}"]},
            "sensors": {"images": images},
            "ego": {
                "status": {
                    "speed": np.asarray([value["speed"] for value in selected], dtype=np.float32),
                    "acceleration": np.stack(
                        [value["acceleration"] for value in selected]
                    ).astype(np.float32),
                    "angular_velocity": np.stack(
                        [value["angular_velocity"] for value in selected]
                    ).astype(np.float32),
                    "heading": np.asarray(
                        [value["heading"] - ego_heading for value in selected],
                        dtype=np.float32,
                    ),
                }
            },
            "navigation": {"route": route, "target_point": route[-1]},
            "features": {},
            "targets": {},
        }

    def step(self, frame: SimulationFrame) -> PolicyStep:
        self._step += 1
        current = self._tick(frame)
        self.history.append(current)
        if self._step < self.queue_length:
            self._last_step = PolicyStep(
                VehicleControl(brake=1.0),
                {"frame": int(frame.frame), "inference": False, "warmup": True},
            )
            return self._last_step
        if (self._step - self.queue_length) % self.inference_stride:
            return self._last_step
        canonical_batch = self._canonical_batch(current)
        native_batch = self.processor.prepare(canonical_batch, training=False)
        if self.device is not None:
            native_batch = move_to_device(native_batch, self.device)
        prediction = self.model.infer_closed_loop(native_batch)
        planning = prediction.get("planning") if isinstance(prediction, Mapping) else None
        if not isinstance(planning, Mapping) or "trajectory" not in planning:
            raise TypeError("DriveMoE closed-loop prediction requires planning.trajectory")
        trajectory = np.asarray(planning["trajectory"], dtype=np.float64)
        result = self.controller.control(trajectory, speed=current["speed"])
        control = result.control.clamped()
        speed_threshold = 4.5 if abs(control.steer) > 0.15 else 7.0
        maximum_throttle = 0.05 if current["speed"] > speed_threshold else 0.75
        throttle = min(control.throttle, maximum_throttle)
        if control.brake > 0.5:
            throttle = 0.0
        control = VehicleControl(
            throttle=throttle,
            steer=control.steer,
            brake=control.brake,
        )
        self._last_step = PolicyStep(
            control,
            {
                **result.telemetry,
                "frame": int(frame.frame),
                "inference": True,
                "agent": "drivemoe",
            },
        )
        return self._last_step

    def close(self) -> None:
        self.history.clear()
        self._planner = None


__all__ = ["CAMERA_IDS", "DriveMoEClosedLoopPolicy"]
