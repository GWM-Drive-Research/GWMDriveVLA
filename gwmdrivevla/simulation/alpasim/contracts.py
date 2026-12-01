"""Pure online policy contracts shared across independent model environments."""
from __future__ import annotations
from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Protocol
import numpy as np


def numeric(value, shape=None, dtype=np.float64):
    a = np.array(value, dtype=dtype, copy=True)
    if not np.isfinite(a).all() or (shape is not None and a.shape != shape):
        raise ValueError("invalid numeric shape or nonfinite data")
    a.setflags(write=False)
    return a


def _times(value, *, upper=None, strict=True):
    raw = np.asarray(value)
    if raw.ndim != 1 or not np.isfinite(raw).all() or np.any(raw != np.floor(raw)):
        raise ValueError("timestamps must be integer microseconds")
    a = numeric(raw, dtype=np.int64)
    if np.any(np.diff(a) <= 0) if strict else np.any(np.diff(a) < 0):
        raise ValueError("timestamps must be strictly increasing")
    if upper is not None and np.any(a > upper):
        raise ValueError("future observation")
    return a


@dataclass(frozen=True)
class CameraCalibration:
    camera_id: str
    lens_model: str
    intrinsics: np.ndarray
    lens_parameters: dict[str, np.ndarray]
    camera_to_rig: np.ndarray
    image_size: tuple[int, int]

    def __post_init__(self):
        object.__setattr__(self, "intrinsics", numeric(self.intrinsics, (3, 3)))
        object.__setattr__(self, "camera_to_rig", numeric(self.camera_to_rig, (4, 4)))
        object.__setattr__(self, "lens_parameters", MappingProxyType({k: numeric(v) for k, v in self.lens_parameters.items()}))
        if len(self.image_size) != 2 or min(self.image_size) <= 0:
            raise ValueError("invalid camera resolution")


@dataclass(frozen=True)
class CameraFrame:
    camera_id: str
    timestamp_us: int
    encoded_bytes: bytes
    encoding: str = "jpeg"

    def __post_init__(self):
        if not self.camera_id or not isinstance(self.encoded_bytes, bytes) or not self.encoded_bytes:
            raise ValueError("invalid camera frame")
        if type(self.timestamp_us) is not int or self.timestamp_us < 0:
            raise ValueError("invalid frame timestamp")


@dataclass(frozen=True)
class ObservationRequirements:
    camera_order: tuple[str, ...]
    camera_history_offsets_us: dict[str, tuple[int, ...]]
    ego_history_offsets_us: tuple[int, ...]
    sync_tolerance_us: int
    future_times_s: tuple[float, ...]
    stateful: bool

    def __post_init__(self):
        if len(set(self.camera_order)) != len(self.camera_order) or self.sync_tolerance_us != 1000:
            raise ValueError("invalid observation requirements")
        if set(self.camera_history_offsets_us) != set(self.camera_order):
            raise ValueError("camera history mapping differs")
        for offsets in (*self.camera_history_offsets_us.values(), self.ego_history_offsets_us):
            if any(type(t) is not int or t > 0 for t in offsets) or any(b <= a for a, b in zip(offsets, offsets[1:])):
                raise ValueError("invalid past offsets")
        times = numeric(self.future_times_s)
        if not len(times) or times[0] <= 0 or np.any(np.diff(times) <= 0):
            raise ValueError("invalid prediction times")
        object.__setattr__(self, "camera_history_offsets_us", MappingProxyType(dict(self.camera_history_offsets_us)))


@dataclass(frozen=True)
class OnlineObservation:
    session_id: str
    time_now_us: int
    time_query_us: int
    anchor_to_local: np.ndarray
    cameras: dict[str, tuple[CameraFrame, ...]]
    calibration: dict[str, CameraCalibration]
    ego_times_us: np.ndarray
    ego_poses_to_local: np.ndarray
    dynamics: dict[str, np.ndarray]
    route_times_us: np.ndarray
    route_xy_local: np.ndarray
    route_xyz_local: np.ndarray | None = None

    def __post_init__(self):
        if not self.session_id or type(self.time_now_us) is not int or type(self.time_query_us) is not int or self.time_now_us < 0 or self.time_query_us < self.time_now_us:
            raise ValueError("invalid observation identity/time")
        object.__setattr__(self, "anchor_to_local", numeric(self.anchor_to_local, (4, 4)))
        ego_times = _times(self.ego_times_us, upper=self.time_now_us)
        object.__setattr__(self, "ego_times_us", ego_times)
        object.__setattr__(self, "ego_poses_to_local", numeric(self.ego_poses_to_local, (len(ego_times), 4, 4)))
        route_times = _times(self.route_times_us, upper=self.time_now_us, strict=False)
        object.__setattr__(self, "route_times_us", route_times)
        object.__setattr__(self, "route_xy_local", numeric(self.route_xy_local, (len(route_times), 2)))
        if self.route_xyz_local is not None:
            xyz = numeric(self.route_xyz_local, (len(route_times), 3))
            if not np.array_equal(xyz[:, :2], self.route_xy_local):
                raise ValueError("route XY and XYZ differ")
            object.__setattr__(self, "route_xyz_local", xyz)
        values = {}
        for key, value in self.dynamics.items():
            a = numeric(value)
            if not a.ndim or a.shape[0] != len(ego_times):
                raise ValueError("dynamics timestamp shape differs")
            values[key] = a
        object.__setattr__(self, "dynamics", MappingProxyType(values))
        cameras = {k: tuple(v) for k, v in self.cameras.items()}
        for name, frames in cameras.items():
            if name not in self.calibration or any(f.camera_id != name or f.timestamp_us > self.time_now_us for f in frames):
                raise ValueError("future or uncalibrated camera")
        object.__setattr__(self, "cameras", MappingProxyType(cameras))
        object.__setattr__(self, "calibration", MappingProxyType(dict(self.calibration)))


@dataclass(frozen=True)
class OnlinePlan:
    positions_xy: np.ndarray
    sample_times_s: np.ndarray
    relative_yaw: np.ndarray | None
    checkpoint_manifest_sha: str

    def __post_init__(self):
        positions = numeric(self.positions_xy)
        times = numeric(self.sample_times_s)
        if positions.ndim != 2 or positions.shape[1] != 2 or len(positions) < 2 or times.shape != (len(positions),):
            raise ValueError("invalid plan shape")
        if times[0] <= 0 or np.any(np.diff(times) <= 0):
            raise ValueError("nonincreasing plan time")
        if not re.fullmatch("[0-9a-f]{64}", self.checkpoint_manifest_sha):
            raise ValueError("invalid checkpoint manifest SHA")
        object.__setattr__(self, "positions_xy", positions)
        object.__setattr__(self, "sample_times_s", times)
        if self.relative_yaw is not None:
            object.__setattr__(self, "relative_yaw", numeric(self.relative_yaw, (len(positions),)))


class OnlinePolicy(Protocol):
    def requirements(self) -> ObservationRequirements: ...
    def reset(self, session_id: str) -> None: ...
    def predict(self, observation: OnlineObservation) -> OnlinePlan: ...
    def checkpoint_manifest(self) -> dict: ...
    def close(self) -> None: ...
