"""Shared implementation helpers for bench2drive readers."""

from __future__ import annotations

import gzip
import json
from collections.abc import Mapping
from pathlib import Path
import numpy as np
from ...errors import DatasetConfigError, DatasetFormatError, MissingDataError, MissingDependencyError
from ...io import discover_record_files, load_object, load_records
from ...tasks.utils import array, first
from ..splits import resolve_routes

B2D_CAMERA_ORDER = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)

B2D_CAMERA_FOLDERS = {
    "CAM_FRONT": "rgb_front",
    "CAM_FRONT_LEFT": "rgb_front_left",
    "CAM_FRONT_RIGHT": "rgb_front_right",
    "CAM_BACK": "rgb_back",
    "CAM_BACK_LEFT": "rgb_back_left",
    "CAM_BACK_RIGHT": "rgb_back_right",
}

B2D_CLASSES = (
    "car", "van", "truck", "bicycle", "traffic_sign", "traffic_cone",
    "traffic_light", "pedestrian", "others",
)

def _frame_index(path):
    try:
        return int(path.name.split(".", 1)[0])
    except ValueError as exc:
        raise DatasetFormatError(f"Bench2Drive frame file must start with an integer: {path}") from exc

def _decode_scalar(value):
    if hasattr(value, "numpy"):
        value = value.numpy()
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)[-1] if value.size else ""
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode("utf-8")
    return str(value)

def _decode_paths(value):
    if hasattr(value, "numpy"):
        value = value.numpy()
    values = np.asarray(value, dtype=object).reshape(-1).tolist() if isinstance(value, np.ndarray) else value
    if not isinstance(values, (list, tuple)):
        values = [values]
    result = []
    for item in values:
        if isinstance(item, (bytes, np.bytes_)):
            item = item.decode("utf-8")
        result.append(Path(str(item)).as_posix())
    return result[0] if len(result) == 1 else result

def _last(value, default=0.0):
    if value is None:
        return default
    data = np.asarray(value).reshape(-1)
    return data[-1] if len(data) else default

def _status_vector(status):
    acceleration = np.asarray(status.get("acceleration", []), dtype=np.float32)
    angular = np.asarray(status.get("angular_velocity", []), dtype=np.float32)
    if acceleration.ndim > 1:
        acceleration = acceleration[-1]
    if angular.ndim > 1:
        angular = angular[-1]
    result = np.zeros(6, dtype=np.float32)
    result[0] = float(_last(status.get("speed"), 0.0))
    result[1:3] = np.pad(acceleration.reshape(-1)[:2], (0, max(0, 2 - acceleration.size)))[:2]
    result[3:5] = np.pad(angular.reshape(-1)[:2], (0, max(0, 2 - angular.size)))[:2]
    result[5] = float(_last(first(status, "steer", "heading"), 0.0))
    return result

def _unidrive_ego_state(raw):
    result = np.zeros(6, dtype=np.float32)
    velocity = array(raw.get("ego_vel", [0, 0]), np.float32).reshape(-1)
    acceleration = array(raw.get("ego_accel", [0, 0]), np.float32).reshape(-1)
    rotation = array(raw.get("ego_rotation_rate", [0, 0]), np.float32).reshape(-1)
    result[0] = velocity[0] if len(velocity) else 0
    result[1:3] = np.pad(acceleration[:2], (0, max(0, 2 - len(acceleration[:2]))))[:2]
    result[3:5] = np.pad(rotation[:2], (0, max(0, 2 - len(rotation[:2]))))[:2]
    result[5] = float(raw.get("steer", 0))
    mask = np.ones(6, dtype=np.bool_)
    if result[0] > 20:
        mask[0] = False
    if np.linalg.norm(result[1:3]) > 20 / 0.1:
        mask[1:3] = False
    return result, mask

def _command_one_hot(command):
    if command < 0:
        command = 4
    result = np.zeros(6, dtype=np.float32)
    if 1 <= command <= 6:
        result[command - 1] = 1
    return result

def _target_point(raw, key):
    if raw.get(key) is None or raw.get("ego_translation") is None:
        return None
    point = array(raw[key], np.float32)[:2] - array(raw["ego_translation"], np.float32)[:2]
    theta = -(float(raw.get("ego_yaw", np.pi / 2)) - np.pi / 2)
    rotation = np.asarray([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
    return rotation @ point

def _box_mask(raw):
    boxes = array(raw.get("gt_boxes", []), np.float32)
    values = first(raw, "num_points", "num_lidar_pts")
    return np.ones(len(boxes), dtype=np.bool_) if values is None else array(values).reshape(-1) != 0

def _unidrive_detection(raw, mask, config):
    boxes = array(raw.get("gt_boxes", []), np.float32)
    if boxes.size == 0:
        boxes = boxes.reshape(0, 9)
    names = array(raw.get("gt_names", [])).reshape(-1)
    if len(mask) == len(boxes):
        boxes, names = boxes[mask].copy(), names[mask]
    if bool(config.get("REMAP_BOX", True)) and len(boxes) and boxes.shape[1] >= 7:
        boxes[:, [3, 4]] = boxes[:, [4, 3]]
        boxes[:, 6] = -(boxes[:, 6] + np.pi / 2)
    classes = tuple(config.get("DET_CLASSES", B2D_CLASSES))
    labels = np.asarray([classes.index(str(name)) if str(name) in classes else -1 for name in names], dtype=np.int64)
    return {"boxes": boxes, "names": [str(name) for name in names], "labels": labels, "valid_mask": labels >= 0}

def _flatten_map(value):
    if isinstance(value, Mapping):
        vectors, labels = [], []
        for label, polylines in value.items():
            for polyline in polylines:
                vectors.append(array(polyline, np.float32))
                labels.append(int(label))
        return {"vectors": vectors, "labels": np.asarray(labels, dtype=np.int64)}
    return {"vectors": list(value), "labels": np.zeros(len(value), dtype=np.int64)}

def _transform_and_clip(points, transform, point_cloud_range):
    points = array(points, np.float64)
    if not len(points):
        return []
    homogeneous = np.concatenate([points[:, :3], np.ones((len(points), 1))], axis=-1)
    local = (transform @ homogeneous.T).T
    mask = (
        (local[:, 0] > point_cloud_range[0]) & (local[:, 0] < point_cloud_range[3]) &
        (local[:, 1] > point_cloud_range[1]) & (local[:, 1] < point_cloud_range[4])
    )
    changes = np.diff(mask.astype(np.int8))
    starts = list(np.flatnonzero(changes == 1) + 1)
    ends = list(np.flatnonzero(changes == -1) + 1)
    if mask[0]:
        starts.insert(0, 0)
    if mask[-1]:
        ends.append(len(mask))
    return [local[start:end, :2].astype(np.float32) for start, end in zip(starts, ends) if end - start > 1]

def _load_laz_points(path):
    if not path or not Path(path).is_file():
        raise MissingDataError(f"Bench2Drive depth requires an existing LAZ file: {path}")
    try:
        import laspy
    except ImportError as exc:
        raise MissingDependencyError("Reading Bench2Drive LAZ points for depth requires laspy") from exc
    cloud = laspy.read(path)
    return np.stack([cloud.x, cloud.y, cloud.z], axis=-1).astype(np.float32)
