# Modified for GWMDriveVLA: package integration and release scope.
"""nuscenes raw reader implementation."""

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

from ._shared import (
    NUSCENES_CAMERA_ORDER,
    NUSCENES_DETECTION_CLASSES,
    _index_by_token,
    _record_id,
    _load_context_by_id,
    _ego_pose_from_info,
    _detection_mask,
    _info_detection,
    _info_planning,
    _configured_image_size,
    _load_lidar_points,
    _flatten_map,
    _class_index,
)

class NuScenesRawReader:
    source_type = "raw"

    def __init__(self, config):
        self.config = config
        self.root = Path(str(config.get("ROOT", ""))).expanduser()
        self.version = str(config.get("VERSION", "v1.0-trainval"))
        self.split = str(config.get("SPLIT", "train"))
        self.table_root = self.root / self.version
        if not self.table_root.is_dir():
            raise MissingDataError(f"nuScenes table directory does not exist: {self.table_root}")
        scene_names = resolve_scene_names(self.root, self.version, self.split, config)
        self.scenes = self._table("scene")
        selected = {
            str(scene["token"])
            for scene in self.scenes
            if str(scene.get("name")) in scene_names or str(scene.get("token")) in scene_names
        }
        if not selected:
            raise SplitError(f"nuScenes split {self.split!r} selected no scenes")
        all_samples = self._table("sample")
        self.samples = sorted(
            [row for row in all_samples if str(row.get("scene_token")) in selected],
            key=lambda row: (int(row.get("timestamp", 0)), str(row["token"])),
        )
        self.sample_ids = tuple(str(row["token"]) for row in self.samples)
        self.sample_by_token = _index_by_token(all_samples)
        self.scene_by_token = _index_by_token(self.scenes)
        self.max_future_steps = int(config.get("MAX_FUTURE_STEPS", 12))
        self._sensor_ready = False
        self._annotation_ready = False

    def _table(self, name):
        path = self.table_root / f"{name}.json"
        if not path.is_file():
            raise MissingDataError(f"Required raw nuScenes table does not exist: {path}")
        payload = load_object(path)
        if not isinstance(payload, list) or not all(isinstance(row, Mapping) for row in payload):
            raise DatasetFormatError(f"nuScenes table {path} must contain a list of mappings")
        return [dict(row) for row in payload]

    def _ensure_sensors(self):
        if self._sensor_ready:
            return
        self.sensor_by_token = _index_by_token(self._table("sensor"))
        self.calibrated_by_token = _index_by_token(self._table("calibrated_sensor"))
        self.ego_pose_by_token = _index_by_token(self._table("ego_pose"))
        grouped = defaultdict(list)
        for row in self._table("sample_data"):
            if bool(row.get("is_key_frame", True)):
                grouped[str(row["sample_token"])].append(row)
        self.sample_data_by_sample = dict(grouped)
        self._sensor_ready = True

    def _ensure_annotations(self):
        if self._annotation_ready:
            return
        self.category_by_token = _index_by_token(self._table("category"))
        self.instance_by_token = _index_by_token(self._table("instance"))
        self.instance_index = {
            token: index for index, token in enumerate(sorted(self.instance_by_token))
        }
        grouped = defaultdict(list)
        for row in self._table("sample_annotation"):
            grouped[str(row["sample_token"])].append(row)
        self.annotations_by_sample = dict(grouped)
        self._annotation_ready = True

    def __len__(self):
        return len(self.samples)

    def get(self, index, required_fields):
        required = set(required_fields)
        sample = self.samples[index]
        token = str(sample["token"])
        result = {
            "sample_id": token,
            "scene_id": str(sample["scene_token"]),
            "timestamp": int(sample.get("timestamp", 0)),
            "source": self.source_type,
            "coordinate_system": "x_forward_y_left_z_up",
        }
        sensor_fields = {
            "images", "lidar", "calibration", "projection", "image_size",
            "ego_pose", "planning_annotation", "detection_annotation", "tracking_annotation",
            "depth_annotation",
        }
        rows = []
        reference = None
        current_pose = None
        current_ego_to_global = None
        if required & sensor_fields:
            self._ensure_sensors()
            rows = self._sensor_rows(token)
            if not rows:
                raise DatasetFormatError(f"nuScenes sample {token} has no keyframe sensor rows")
            reference = next((row for row in rows if row["sensor"].get("channel") == "LIDAR_TOP"), rows[0])
            current_pose = reference["ego_pose"]
            current_ego_to_global = pose_matrix(current_pose["translation"], current_pose["rotation"])
        requested_sensor_fields = required & {"images", "lidar", "calibration", "projection", "image_size"}
        depth_requested = "depth_annotation" in required
        sensor_values = {}
        if requested_sensor_fields or depth_requested:
            internal_fields = set(requested_sensor_fields)
            if depth_requested:
                internal_fields.update({"lidar", "projection", "image_size"})
            sensor_values = self._sensor_fields(rows, internal_fields)
            for name in requested_sensor_fields:
                result[name] = sensor_values.get(name)
            if "images" in requested_sensor_fields:
                result["camera_names"] = sensor_values.get("camera_names", [])
        if depth_requested:
            lidar_points = _load_lidar_points(sensor_values.get("lidar"), self.config)
            lidar_row = next(
                (row for row in rows if row["sensor"].get("channel") == "LIDAR_TOP"),
                None,
            )
            if lidar_row is None:
                raise MissingDataError(f"nuScenes sample {token} has no LIDAR_TOP data for depth")
            lidar_to_ego = pose_matrix(
                lidar_row["calibrated_sensor"]["translation"],
                lidar_row["calibrated_sensor"]["rotation"],
            )
            result["depth_annotation"] = {
                "lidar_points": transform_points(lidar_points, lidar_to_ego),
                "projection": sensor_values.get("projection", {}),
                "image_size": sensor_values.get("image_size", {}),
            }
        if "ego_pose" in required:
            result["ego_pose"] = current_ego_to_global.astype(np.float32)
        if "planning_annotation" in required:
            result["planning_annotation"] = self._planning(sample, reference, current_ego_to_global)
        if required & {"detection_annotation", "tracking_annotation"}:
            self._ensure_annotations()
            detection, tracking = self._annotations(sample, current_ego_to_global, current_pose)
            if "detection_annotation" in required:
                result["detection_annotation"] = detection
            if "tracking_annotation" in required:
                result["tracking_annotation"] = tracking
        return result

    def _sensor_rows(self, sample_token):
        rows = []
        for data in self.sample_data_by_sample.get(sample_token, []):
            calibrated = self.calibrated_by_token[str(data["calibrated_sensor_token"])]
            sensor = self.sensor_by_token[str(calibrated["sensor_token"])]
            ego_pose = self.ego_pose_by_token[str(data["ego_pose_token"])]
            rows.append({"sample_data": data, "calibrated_sensor": calibrated, "sensor": sensor, "ego_pose": ego_pose})
        return rows

    def _sensor_fields(self, rows, required):
        sensor_config = self.config.get("SENSORS", {})
        configured = sensor_config.get("CAMERAS", "all") if isinstance(sensor_config, Mapping) else "all"
        if isinstance(configured, str) and configured.lower() == "all":
            camera_names = [name for name in NUSCENES_CAMERA_ORDER if any(row["sensor"].get("channel") == name for row in rows)]
        else:
            camera_names = [str(name) for name in configured]
        images, projection, calibration, image_size = {}, {}, {}, {}
        lidar_path = None
        for row in rows:
            data, calibrated, sensor = row["sample_data"], row["calibrated_sensor"], row["sensor"]
            channel = str(sensor.get("channel"))
            path = (self.root / str(data["filename"])).as_posix()
            if sensor.get("modality") == "lidar" and channel == "LIDAR_TOP":
                lidar_path = path
            if sensor.get("modality") != "camera" or channel not in camera_names:
                continue
            sensor_to_ego = pose_matrix(calibrated["translation"], calibrated["rotation"])
            intrinsic = np.asarray(calibrated["camera_intrinsic"], dtype=np.float64)
            viewpad = np.eye(4, dtype=np.float64)
            viewpad[:3, :3] = intrinsic
            images[channel] = path
            projection[channel] = (viewpad @ invert_transform(sensor_to_ego)).astype(np.float32)
            calibration[channel] = {
                "sensor_to_ego": sensor_to_ego.astype(np.float32),
                "ego_to_global": pose_matrix(row["ego_pose"]["translation"], row["ego_pose"]["rotation"]).astype(np.float32),
                "intrinsic": intrinsic.astype(np.float32),
                "projection_frame": "ego",
            }
            if data.get("height") and data.get("width"):
                image_size[channel] = (int(data["height"]), int(data["width"]))
            elif self.config.get("IMAGE_SIZE") is not None:
                image_size[channel] = _configured_image_size(self.config["IMAGE_SIZE"], channel)
        values = {"camera_names": [name for name in camera_names if name in images]}
        if "images" in required:
            values["images"] = images
        if "lidar" in required:
            values["lidar"] = None if lidar_path is None else {"path": lidar_path, "frame": "lidar"}
        if "projection" in required:
            values["projection"] = projection
        if "calibration" in required:
            values["calibration"] = calibration
        if "image_size" in required:
            values["image_size"] = image_size
        return values

    def _planning(self, sample, reference, current_ego_to_global):
        current_sensor_to_global = current_ego_to_global @ pose_matrix(
            reference["calibrated_sensor"]["translation"], reference["calibrated_sensor"]["rotation"]
        )
        global_to_current_sensor = invert_transform(current_sensor_to_global)
        trajectory = []
        next_token = str(sample.get("next") or "")
        while next_token and len(trajectory) < self.max_future_steps:
            future_sample = self.sample_by_token[next_token]
            if str(future_sample["scene_token"]) != str(sample["scene_token"]):
                break
            future_rows = self._sensor_rows(next_token)
            future_reference = next((row for row in future_rows if row["sensor"].get("channel") == "LIDAR_TOP"), future_rows[0])
            pose = future_reference["ego_pose"]
            calibrated = future_reference["calibrated_sensor"]
            future_sensor_to_global = pose_matrix(pose["translation"], pose["rotation"]) @ pose_matrix(calibrated["translation"], calibrated["rotation"])
            relative = global_to_current_sensor @ future_sensor_to_global
            sensor_x, sensor_y = float(relative[0, 3]), float(relative[1, 3])
            yaw = wrap_angle(float(np.arctan2(relative[1, 0], relative[0, 0])))
            trajectory.append([sensor_y, -sensor_x, yaw])
            next_token = str(future_sample.get("next") or "")
        return {
            "trajectory": np.asarray(trajectory, dtype=np.float32).reshape(-1, 3),
            "mask": np.ones(len(trajectory), dtype=np.bool_),
            "interval_seconds": 0.5,
            "coordinate_system": "x_forward_y_left_z_up",
            "representation": "absolute",
        }

    def _annotations(self, sample, current_ego_to_global, current_pose):
        boxes, names, ids = [], [], []
        for annotation in self.annotations_by_sample.get(str(sample["token"]), []):
            instance_token = str(annotation["instance_token"])
            instance = self.instance_by_token[instance_token]
            category = self.category_by_token[str(instance["category_token"])]
            center = transform_points(np.asarray([annotation["translation"]], dtype=np.float32), invert_transform(current_ego_to_global))[0]
            yaw = wrap_angle(quaternion_yaw(annotation["rotation"]) - quaternion_yaw(current_pose["rotation"]))
            boxes.append([center[0], center[1], center[2], *annotation["size"], yaw, 0.0, 0.0])
            names.append(str(category["name"]))
            ids.append(self.instance_index[instance_token])
        labels = np.asarray([_class_index(name) for name in names], dtype=np.int64)
        detection = {
            "boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 9),
            "labels": labels,
            "names": names,
            "valid_mask": labels >= 0,
        }
        tracking = {
            "instance_ids": np.asarray(ids, dtype=np.int64),
            "scene_boundary": not bool(sample.get("prev")),
        }
        return detection, tracking
