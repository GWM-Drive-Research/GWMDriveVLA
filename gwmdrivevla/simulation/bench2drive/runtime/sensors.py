"""CARLA sensor memory conversion and same-frame collection."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np


def decode_image(raw_data: bytes | bytearray | memoryview, *, width: int, height: int):
    values = np.frombuffer(raw_data, dtype=np.uint8)
    expected = int(width) * int(height) * 4
    if values.size != expected:
        raise ValueError(f"image buffer has {values.size} bytes, expected {expected}")
    return values.copy().reshape((int(height), int(width), 4))


def decode_lidar(raw_data: bytes | bytearray | memoryview):
    values = np.frombuffer(raw_data, dtype=np.float32)
    if values.size % 4:
        raise ValueError("lidar buffer length must contain complete XYZI points")
    return values.copy().reshape((-1, 4))


class SensorFrameBuffer:
    """Collect tagged sensor values and return complete same-frame snapshots."""

    def __init__(self, sensor_ids: Iterable[str]) -> None:
        values = tuple(str(value) for value in sensor_ids)
        if len(set(values)) != len(values):
            raise ValueError("duplicate sensor id")
        self.sensor_ids = values
        self._frames: dict[int, dict[str, Any]] = {}

    def update(self, sensor_id: str, frame: int, value: Any) -> None:
        if sensor_id not in self.sensor_ids:
            raise KeyError(f"unknown sensor {sensor_id!r}")
        self._frames.setdefault(int(frame), {})[sensor_id] = value

    def pop(self, frame: int) -> dict[str, tuple[int, Any]]:
        frame = int(frame)
        values = self._frames.get(frame, {})
        missing = [sensor_id for sensor_id in self.sensor_ids if sensor_id not in values]
        if missing:
            raise KeyError(f"frame {frame} is missing sensors: {missing}")
        self._frames.pop(frame, None)
        for stale in [value for value in self._frames if value < frame]:
            self._frames.pop(stale, None)
        return {sensor_id: (frame, values[sensor_id]) for sensor_id in self.sensor_ids}


__all__ = ["SensorFrameBuffer", "decode_image", "decode_lidar"]
