"""Shared implementation helpers for navsim readers."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from pathlib import Path
import numpy as np
from ...utils.geometry import quaternion_intrinsic_yaw, wrap_angle
from ...errors import DatasetConfigError, MissingDataError, MissingDependencyError
from ...io import discover_record_files, load_object, load_records
from ...tasks.utils import array, first
from ..splits import load_tokens, unique_tokens

NAVSIM_CAMERA_ORDER = (
    "cam_f0", "cam_l0", "cam_l1", "cam_l2",
    "cam_r0", "cam_r1", "cam_r2", "cam_b0",
)

def _get(value, name, default=None):
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)

def _json_images(raw, sensor_root):
    aliases = {
        "cam_f0": ("front_camera_paths", "front_camera", "cam_f0"),
        "cam_l0": ("front_left_camera_paths", "cam_l0"),
        "cam_l1": ("left_camera_paths", "cam_l1"),
        "cam_l2": ("back_left_camera_paths", "cam_l2"),
        "cam_r0": ("front_right_camera_paths", "cam_r0"),
        "cam_r1": ("right_camera_paths", "cam_r1"),
        "cam_r2": ("back_right_camera_paths", "cam_r2"),
        "cam_b0": ("back_camera_paths", "cam_b0"),
    }
    images = {}
    for name, keys in aliases.items():
        values = first(raw, *keys)
        if values is None:
            continue
        if not isinstance(values, (list, tuple)):
            values = [values]
        paths = []
        for value in values:
            path = Path(str(value))
            if sensor_root is not None and not path.is_absolute():
                path = sensor_root / path
            paths.append(path.as_posix())
        images[name] = paths
    return images

def _trajectory_from_scene_frames(frames, history_frames, future_frames):
    if len(frames) < history_frames + future_frames:
        raise ValueError(
            f"NAVSIM scene has {len(frames)} frames, expected at least {history_frames + future_frames}"
        )
    current = frames[history_frames - 1]
    origin = array(current["ego2global_translation"], np.float64)
    origin_yaw = quaternion_intrinsic_yaw(current["ego2global_rotation"])
    cosine, sine = np.cos(origin_yaw), np.sin(origin_yaw)
    trajectory = []
    for frame in frames[history_frames : history_frames + future_frames]:
        translation = array(frame["ego2global_translation"], np.float64)
        delta_x, delta_y = translation[0] - origin[0], translation[1] - origin[1]
        local_x = cosine * delta_x + sine * delta_y
        local_y = -sine * delta_x + cosine * delta_y
        yaw = wrap_angle(quaternion_intrinsic_yaw(frame["ego2global_rotation"]) - origin_yaw)
        trajectory.append([local_x, local_y, yaw])
    return np.asarray(trajectory, dtype=np.float32)
