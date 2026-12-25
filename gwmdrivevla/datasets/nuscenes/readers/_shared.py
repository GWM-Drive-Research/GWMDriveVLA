# Modified for GWMDriveVLA: package integration and release scope.
"""Shared implementation helpers for nuscenes readers."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any
import numpy as np
from ...utils.geometry import invert_transform, pose_matrix, quaternion_yaw, transform_points, wrap_angle
from ...errors import DatasetConfigError, DatasetFormatError, MissingDataError, SplitError
from ...io import discover_record_files, load_object, load_records
from ...tasks.utils import array, first
from ..splits import resolve_scene_names

NUSCENES_CAMERA_ORDER = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
)

NUSCENES_DETECTION_CLASSES = (
    "car", "truck", "construction_vehicle", "bus", "trailer", "barrier",
    "motorcycle", "bicycle", "pedestrian", "traffic_cone",
)

_MOTION_CLASS_MAPPING = {
    "car": "car",
    "truck": "car",
    "construction_vehicle": "car",
    "bus": "car",
    "trailer": "car",
    "motorcycle": "car",
    "bicycle": "car",
    "pedestrian": "pedestrian",
}
_MOTION_CLASS_RANGES = {"car": 50.0, "pedestrian": 40.0}

def _index_by_token(records):
    return {str(record["token"]): record for record in records}

def _record_id(record):
    for key in ("token", "sample_token", "sample_idx", "sample_id", "id"):
        if record.get(key) is not None:
            return record[key]
    raise DatasetFormatError(f"nuScenes record has no sample identifier; keys={sorted(record)}")


def _resolve_info_data_path(root, value):
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    root = Path(root)
    is_raw_root = any(
        (root / version).is_dir()
        for version in ("v1.0-trainval", "v1.0-mini", "v1.0-test")
    )
    if is_raw_root:
        parts = path.parts
        for anchor in ("samples", "sweeps", "maps"):
            if anchor in parts:
                return root / Path(*parts[parts.index(anchor) :])
    return root / path

def _load_context_by_id(path):
    payload = load_object(path)
    if isinstance(payload, Mapping) and "infos" not in payload and "records" not in payload:
        records = {
            str(key): dict(value)
            for key, value in payload.items()
            if isinstance(value, Mapping)
        }
        if records:
            return records
    records = load_records(path)
    return {str(_record_id(record)): record for record in records}

def _ego_pose_from_info(raw):
    translation = first(raw, "ego2global_translation", "ego_translation")
    rotation = first(raw, "ego2global_rotation", "ego_rotation")
    if translation is None or rotation is None:
        return None
    return pose_matrix(translation, rotation)

def _detection_mask(raw):
    if raw.get("valid_flag") is not None:
        return array(raw["valid_flag"], np.bool_).reshape(-1)
    if raw.get("num_lidar_pts") is not None:
        return array(raw["num_lidar_pts"]).reshape(-1) > 0
    return np.ones(len(first(raw, "gt_boxes", "gt_bboxes_3d", default=[])), dtype=np.bool_)

def _info_detection(raw, mask):
    boxes = array(first(raw, "gt_boxes", "gt_bboxes_3d", default=[]), np.float32)
    if boxes.size == 0:
        boxes = boxes.reshape(0, 7)
    boxes = boxes[mask] if len(mask) == len(boxes) else boxes
    velocity = first(raw, "gt_velocity")
    if velocity is not None and boxes.ndim == 2 and boxes.shape[1] == 7:
        velocities = array(velocity, np.float32)
        velocities = velocities[mask] if len(mask) == len(velocities) else velocities
        boxes = np.concatenate([boxes, np.nan_to_num(velocities[:, :2])], axis=-1)
    names = array(first(raw, "gt_names", default=[]))[mask].tolist() if len(mask) else []
    labels_value = first(raw, "gt_labels_3d", "gt_labels")
    labels = array(labels_value, np.int64)[mask] if labels_value is not None and len(mask) else np.asarray([_class_index(str(name)) for name in names], dtype=np.int64)
    return {"boxes": boxes, "labels": labels, "names": [str(name) for name in names], "attributes": first(raw, "gt_attr_labels"), "valid_mask": labels >= 0}


def _info_motion_evaluation(raw, mask, *, interval_seconds=0.5):
    """Build the official motion-evaluation view from released info fields.

    The upstream converter stores per-agent future offsets in the current
    LiDAR frame. Its evaluator keeps those trajectories in that frame while
    matching objects by global centers. Reconstructing the same
    mixed-coordinate view here keeps training targets unchanged and removes
    the need for a second framework-specific ground-truth cache.
    """

    detection = _info_detection(raw, mask)
    boxes = array(detection["boxes"], np.float64)
    names = [str(value) for value in detection["names"]]
    future = array(
        first(raw, "gt_agent_fut_trajs", "agent_future", default=[]),
        np.float64,
    )
    future_mask = array(
        first(raw, "gt_agent_fut_masks", default=np.ones(future.shape[:-1])),
        np.bool_,
    )
    if future.ndim == 2 and future_mask.ndim == 2 and future.shape[1] == future_mask.shape[1] * 2:
        future = future.reshape(future.shape[0], future_mask.shape[1], 2)
    if mask is not None and len(mask) == len(future):
        future, future_mask = future[mask], future_mask[mask]
    if future.size == 0 and future.ndim == 1:
        future = future.reshape(0, 0, 2)
        future_mask = future_mask.reshape(0, 0)
    if future.ndim != 3 or future.shape[-1] != 2:
        raise DatasetFormatError(
            f"nuScenes motion trajectories require shape [N, T, 2], got {future.shape}"
        )
    if future_mask.shape != future.shape[:2]:
        raise DatasetFormatError(
            "nuScenes motion trajectory masks must match the first two trajectory dimensions"
        )
    if not (len(boxes) == len(names) == len(future)):
        raise DatasetFormatError(
            "nuScenes motion boxes, names, and trajectories have different lengths"
        )

    lidar_to_ego = pose_matrix(
        first(raw, "lidar2ego_translation", default=[0.0, 0.0, 0.0]),
        first(raw, "lidar2ego_rotation", default=[1.0, 0.0, 0.0, 0.0]),
    )
    ego_to_global = pose_matrix(
        first(raw, "ego2global_translation", default=[0.0, 0.0, 0.0]),
        first(raw, "ego2global_rotation", default=[1.0, 0.0, 0.0, 0.0]),
    )
    lidar_to_global = ego_to_global @ lidar_to_ego
    ego_centers = transform_points(boxes[:, :3], lidar_to_ego)
    global_centers = transform_points(boxes[:, :3], lidar_to_global)

    selected_centers = []
    selected_labels = []
    selected_trajectories = []
    for box, ego_center, center, name, offsets, valid in zip(
        boxes, ego_centers, global_centers, names, future, future_mask, strict=True
    ):
        label = _MOTION_CLASS_MAPPING.get(name)
        if (
            label is None
            or np.linalg.norm(ego_center[:2]) > _MOTION_CLASS_RANGES[label]
        ):
            continue
        local_trajectory = box[:2] + np.cumsum(offsets, axis=0)
        selected_centers.append(center)
        selected_labels.append(label)
        selected_trajectories.append(local_trajectory[valid])
    return {
        "translations": np.asarray(selected_centers, dtype=np.float64).reshape(-1, 3),
        "labels": selected_labels,
        "trajectories": selected_trajectories,
        "interval_seconds": float(interval_seconds),
        "representation": "absolute",
        "coordinate_system": "nuscenes_motion_official",
        "translation_coordinate_system": "global_nuscenes",
        "trajectory_coordinate_system": "nuscenes_lidar",
    }

def _info_planning(raw, config):
    key = next((name for name in ("gt_ego_fut_trajs", "sdc_planning", "planning_target", "trajectory") if raw.get(name) is not None), None)
    if key is None:
        return None
    trajectory = array(raw[key], np.float32)
    if trajectory.ndim == 3 and trajectory.shape[0] == 1:
        trajectory = trajectory[0]
    source = None
    if key == "gt_ego_fut_trajs":
        source_mask = array(
            first(
                raw,
                "gt_ego_fut_masks",
                default=np.ones(len(trajectory), dtype=np.float32),
            ),
            np.float32,
        )
        if (
            source_mask.ndim == 2
            and source_mask.shape[0] == 1
            and source_mask.shape[1] == len(trajectory)
        ):
            source_mask = source_mask[0]
        source = {
            "format": "nuscenes_info.gt_ego_fut_trajs",
            "trajectory": trajectory.copy(),
            "mask": source_mask.copy(),
            "representation": "offset",
            "coordinate_system": "x_right_y_forward",
            "interval_seconds": float(config.get("INTERVAL_SECONDS", 0.5)),
        }
    representation = str(config.get("INFO_TRAJECTORY_REPRESENTATION", "offset" if key == "gt_ego_fut_trajs" else "absolute")).lower()
    if representation in {"offset", "delta", "deltas"}:
        trajectory = np.cumsum(trajectory, axis=-2)
    elif representation != "absolute":
        raise DatasetConfigError(f"Unsupported nuScenes trajectory representation: {representation}")
    coordinates = str(config.get("INFO_TRAJECTORY_COORDINATE_SYSTEM", "x_right_y_forward" if key == "gt_ego_fut_trajs" else "x_forward_y_left")).lower()
    if coordinates in {"x_right_y_forward", "nuscenes_lidar"}:
        converted = trajectory.copy()
        converted[..., 0] = trajectory[..., 1]
        converted[..., 1] = -trajectory[..., 0]
        trajectory = converted
    elif coordinates not in {"x_forward_y_left", "x_forward_y_left_z_up"}:
        raise DatasetConfigError(f"Unsupported nuScenes trajectory coordinates: {coordinates}")
    mask = array(
        first(raw, "gt_ego_fut_masks", "sdc_planning_mask", default=np.ones(len(trajectory))),
        np.bool_,
    )
    if mask.ndim == 2 and mask.shape[0] == 1 and mask.shape[1] == len(trajectory):
        mask = mask[0]
    result = {
        "trajectory": trajectory.astype(np.float32, copy=False),
        "mask": mask,
        "command": first(raw, "gt_ego_fut_cmd", "command", "ego_command"),
        "history": None if first(raw, "gt_ego_his_trajs", "ego_history") is None else array(first(raw, "gt_ego_his_trajs", "ego_history"), np.float32),
        "interval_seconds": float(config.get("INTERVAL_SECONDS", 0.5)),
        "coordinate_system": "x_forward_y_left_z_up",
        "representation": "absolute",
        "preference_trajectories": first(raw, "preference_trajectories", "preferences"),
        "preference_scores": first(raw, "preference_scores", "scores"),
        "anchors": first(raw, "anchors", default={}),
    }
    if source is not None:
        result["source"] = source
    return result

def _configured_image_size(value, camera_name):
    if isinstance(value, Mapping):
        value = value.get(camera_name, value.get("default", value.get("DEFAULT")))
    if value is None or len(value) != 2:
        raise DatasetConfigError(
            f"IMAGE_SIZE for camera {camera_name} must contain [height, width]"
        )
    return tuple(int(item) for item in value)

def _load_lidar_points(lidar, config):
    path = lidar.get("path") if isinstance(lidar, Mapping) else lidar
    if path is None:
        raise MissingDataError("Depth target requires a LiDAR point file")
    source = Path(str(path))
    if not source.is_file():
        raise MissingDataError(f"LiDAR point file does not exist: {source}")
    point_dim = int(config.get("LIDAR_POINT_DIM", 5))
    values = np.fromfile(source, dtype=np.float32)
    if point_dim < 3 or values.size % point_dim:
        raise DatasetFormatError(
            f"LiDAR file {source} has {values.size} float32 values, incompatible with point dim {point_dim}"
        )
    return values.reshape(-1, point_dim)[:, :3]

def _flatten_map(value):
    if isinstance(value, Mapping):
        vectors, labels = [], []
        for fallback_label, (label, polylines) in enumerate(value.items()):
            if isinstance(polylines, Mapping):
                continue
            try:
                label_index = int(label)
            except (TypeError, ValueError):
                label_index = fallback_label
            for polyline in polylines:
                vectors.append(array(polyline, np.float32))
                labels.append(label_index)
        return {"vectors": vectors, "labels": np.asarray(labels, dtype=np.int64)}
    return {"vectors": value, "labels": np.zeros(len(value), dtype=np.int64)}


def _autovla_images(raw, sensor_root):
    aliases = (
        ("CAM_FRONT", ("front_camera_paths", "front_camera")),
        ("CAM_FRONT_LEFT", ("front_left_camera_paths", "left_camera_paths", "front_left_camera", "left_camera")),
        ("CAM_FRONT_RIGHT", ("front_right_camera_paths", "right_camera_paths", "front_right_camera", "right_camera")),
        ("CAM_BACK", ("back_camera_paths", "back_camera")),
        ("CAM_BACK_LEFT", ("back_left_camera_paths", "back_left_camera")),
        ("CAM_BACK_RIGHT", ("back_right_camera_paths", "back_right_camera")),
    )
    images = {}
    for camera, keys in aliases:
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
        images[camera] = paths
    return images


def _class_index(name):
    normalized = name.split(".")[-1]
    if normalized == "human":
        normalized = "pedestrian"
    try:
        return NUSCENES_DETECTION_CLASSES.index(normalized)
    except ValueError:
        return -1
