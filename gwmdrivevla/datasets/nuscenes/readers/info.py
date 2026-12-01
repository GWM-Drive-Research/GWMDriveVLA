# Modified for GWMDriveVLA: package integration and release scope.
"""nuscenes info reader implementation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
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
    _resolve_info_data_path,
    _load_context_by_id,
    _ego_pose_from_info,
    _detection_mask,
    _info_detection,
    _info_motion_evaluation,
    _info_planning,
    _configured_image_size,
    _load_lidar_points,
    _flatten_map,
    _class_index,
)

class NuScenesInfoReader:
    def __init__(self, source_type, config):
        self.source_type = source_type
        self.config = config
        self.root = Path(str(config.get("ROOT", ""))).expanduser()
        ann_file = config.get("ANN_FILE") or config.get("PATH")
        if not ann_file:
            raise DatasetConfigError(f"nuScenes {source_type} Reader requires ANN_FILE")
        records, self.metadata = load_records(str(ann_file), return_metadata=True)
        self.records = sorted(records, key=lambda row: (int(row.get("timestamp", 0)), str(_record_id(row))))
        self.sample_ids = tuple(str(_record_id(row)) for row in self.records)
        self.scene_ids = tuple(
            str(first(row, "scene_token", "scene_name", default=""))
            for row in self.records
        )
        self.context_path = config.get("CONTEXT_CACHE")
        self.context_fields = None
        if "CONTEXT_FIELDS" in config:
            context_fields = config["CONTEXT_FIELDS"]
            if (
                not isinstance(context_fields, Sequence)
                or isinstance(context_fields, (str, bytes))
                or any(
                    not isinstance(name, str) or not name.strip()
                    for name in context_fields
                )
            ):
                raise DatasetConfigError(
                    "nuScenes SOURCE.CONTEXT_FIELDS must be a sequence of "
                    "non-empty field-name strings"
                )
            self.context_fields = tuple(context_fields)
        self._context_by_id = None
        self.feature_root = Path(str(config["FEATURE_ROOT"])).expanduser() if config.get("FEATURE_ROOT") else None
        self.feature_template = str(config.get("FEATURE_TEMPLATE", "{sample_id}.pth"))
        self.feature_required = bool(config.get("FEATURE_REQUIRED", False))

    def __len__(self):
        return len(self.records)

    @property
    def sequence_ids(self):
        # Official UniDrive nuScenes boundaries are sweep resets, not a
        # grouping by scene token (which older info files may not contain).
        ids = []
        sequence = 0
        for index, row in enumerate(self.records):
            if "sweeps" not in row:
                raise DatasetConfigError("nuScenes temporal sampling requires sweeps metadata")
            if index and len(row["sweeps"]) == 0:
                sequence += 1
            ids.append(sequence)
        return tuple(ids)

    def get(self, index, required_fields):
        required = set(required_fields)
        primary = self.records[index]
        sample_id = str(_record_id(primary))
        raw = self._merge_context(primary, sample_id, required)
        result = {
            "sample_id": sample_id,
            "scene_id": first(raw, "scene_token", "scene_name"),
            "timestamp": int(first(raw, "timestamp", default=0)),
            "prev_token": str(first(raw, "prev", "prev_idx", default="") or ""),
            "next_token": str(first(raw, "next", "next_idx", default="") or ""),
            "source": self.source_type,
            "coordinate_system": "x_forward_y_left_z_up",
        }
        requested_sensor_fields = required & {"images", "lidar", "projection", "calibration", "image_size"}
        precomputed_depth = first(raw, "gt_depth", "depth", "depth_maps")
        depth_requested = "depth_annotation" in required
        sensor_values = {}
        if requested_sensor_fields or (depth_requested and precomputed_depth is None):
            internal_fields = set(requested_sensor_fields)
            if depth_requested and precomputed_depth is None:
                internal_fields.update({"lidar", "projection", "image_size"})
            sensor_values = self._sensor_fields(raw, internal_fields)
            for name in requested_sensor_fields:
                result[name] = sensor_values.get(name)
            if "images" in requested_sensor_fields:
                result["camera_names"] = sensor_values.get("camera_names", [])
        if "ego_status" in required:
            value = first(raw, "ego_status", "gt_ego_lcf_feat")
            result["ego_status"] = None if value is None else array(value, np.float32)
        if "ego_pose" in required:
            result["ego_pose"] = _ego_pose_from_info(raw)
        if "ego_history" in required:
            value = first(raw, "gt_ego_his_trajs", "ego_history")
            result["ego_history"] = None if value is None else array(value, np.float32)
        if "navigation_command" in required:
            result["navigation_command"] = first(raw, "gt_ego_fut_cmd", "command", "ego_command")
        if "ego_state_annotation" in required:
            state = first(raw, "ego_state", "ego_status", "gt_ego_lcf_feat")
            if state is not None:
                result["ego_state_annotation"] = {
                    "state": state,
                    "mask": first(raw, "ego_state_mask", "ego_status_mask", "gt_ego_lcf_feat_mask"),
                }
        if depth_requested:
            if precomputed_depth is not None:
                result["depth_annotation"] = {
                    "depth": precomputed_depth,
                    "valid_mask": first(raw, "gt_depth_mask", "depth_mask", "depth_valid_mask"),
                }
            else:
                result["depth_annotation"] = {
                    "lidar_points": _load_lidar_points(sensor_values.get("lidar"), self.config),
                    "projection": sensor_values.get("projection", {}),
                    "image_size": sensor_values.get("image_size", {}),
                }
        mask = None
        if required & {"detection_annotation", "tracking_annotation", "motion_annotation"}:
            mask = _detection_mask(raw)
        if "detection_annotation" in required:
            result["detection_annotation"] = _info_detection(raw, mask)
        if "tracking_annotation" in required:
            ids = first(raw, "instance_inds", "gt_ids")
            if ids is not None:
                ids = array(ids, np.int64)
                ids = ids[mask] if len(mask) == len(ids) else ids
            else:
                ids = np.asarray([], dtype=np.int64)
            result["tracking_annotation"] = {"instance_ids": ids, "scene_boundary": bool(first(raw, "prev_idx", default="") == "")}
        if "planning_annotation" in required:
            result["planning_annotation"] = _info_planning(raw, self.config)
        if "motion_annotation" in required:
            future = array(first(raw, "gt_agent_fut_trajs", "agent_future", default=[]), np.float32)
            future_mask = array(first(raw, "gt_agent_fut_masks", default=np.ones(future.shape[:-1])), np.bool_)
            if future.ndim == 2 and future_mask.ndim == 2 and future.shape[1] == future_mask.shape[1] * 2:
                future = future.reshape(future.shape[0], future_mask.shape[1], 2)
            if mask is not None and len(mask) == len(future):
                future, future_mask = future[mask], future_mask[mask]
            result["motion_annotation"] = {
                "future": future,
                "future_mask": future_mask,
                "evaluation": _info_motion_evaluation(
                    raw,
                    mask,
                    interval_seconds=float(self.config.get("INTERVAL_SECONDS", 0.5)),
                ),
            }
        if "map_annotation" in required:
            result["map_annotation"] = _flatten_map(first(raw, "map_annos", "map_geoms", "map_infos", default=[]))
            result["map_annotation"]["coordinate_system"] = "ego_x_forward_y_left"
        if "occupancy_annotation" in required:
            result["occupancy_annotation"] = {
                "occupancy": first(raw, "gt_occ_dense", "gt_segmentation", "occupancy"),
                "instance": first(raw, "gt_instance"),
                "flow": first(raw, "gt_flow"),
                "backward_flow": first(raw, "gt_backward_flow"),
                "valid_mask": first(raw, "gt_occ_img_is_valid", "occ_valid_mask"),
            }
        if "language_annotation" in required:
            value = first(raw, "language", "conversation", "conversations")
            if value is not None:
                result["language_annotation"] = value if isinstance(value, Mapping) else {"conversation": value}
            elif any(raw.get(name) is not None for name in ("instruction", "question", "cot_output", "answer", "fut_ego_action")):
                result["language_annotation"] = {
                    "instruction": first(raw, "instruction", "prompt"),
                    "question": first(raw, "question"),
                    "reasoning": first(raw, "cot_output", "cot", "reasoning"),
                    "answer": first(raw, "answer", "response"),
                    "future_action": first(raw, "fut_ego_action", "future_action"),
                }
        if "uniad_feature" in required:
            result["uniad_feature"] = self._feature(sample_id)
        return result

    def _merge_context(self, primary, sample_id, required):
        """Merge OpenDriveVLA's optional token-keyed prompt cache only when needed."""

        context_fields = {
            "ego_status",
            "ego_history",
            "navigation_command",
            "planning_annotation",
            "language_annotation",
        }
        if not self.context_path or not required.intersection(context_fields):
            return primary
        if self._context_by_id is None:
            self._context_by_id = _load_context_by_id(self.context_path)
        context = self._context_by_id.get(sample_id)
        if context is None:
            return primary
        merged = dict(primary)
        if self.context_fields is None:
            merged.update(context)
        else:
            for name in self.context_fields:
                if name in context:
                    merged[name] = context[name]
        return merged

    def _sensor_fields(self, raw, required):
        result = {}
        lidar_path = first(raw, "lidar_path", "pts_filename")
        if lidar_path is not None and not Path(str(lidar_path)).is_absolute():
            lidar_path = _resolve_info_data_path(self.root, lidar_path).as_posix()
        images, projections, calibrations, image_sizes = {}, {}, {}, {}
        cams = raw.get("cams", {})
        if isinstance(cams, Mapping) and cams:
            for name, camera in cams.items():
                path = first(camera, "data_path", "img_path", "filename")
                if path is not None and not Path(str(path)).is_absolute():
                    path = _resolve_info_data_path(self.root, path).as_posix()
                images[str(name)] = path
                rotation = np.asarray(first(camera, "sensor2lidar_rotation", default=np.eye(3)), dtype=np.float64)
                translation = np.asarray(first(camera, "sensor2lidar_translation", default=np.zeros(3)), dtype=np.float64)
                inverse_rotation = np.linalg.inv(rotation)
                inverse_translation = translation @ inverse_rotation.T
                lidar_to_camera = np.eye(4, dtype=np.float64)
                lidar_to_camera[:3, :3] = inverse_rotation.T
                lidar_to_camera[3, :3] = -inverse_translation
                intrinsic = np.asarray(first(camera, "cam_intrinsic", "camera_intrinsic", default=np.eye(3)), dtype=np.float64)
                viewpad = np.eye(4, dtype=np.float64)
                viewpad[:3, :3] = intrinsic
                projections[str(name)] = viewpad @ lidar_to_camera.T
                calibrations[str(name)] = {
                    "lidar_to_camera": lidar_to_camera.T,
                    "intrinsic": intrinsic,
                    "projection_frame": "lidar",
                }
                size = first(camera, "image_size", "img_size")
                if size is not None:
                    image_sizes[str(name)] = tuple(int(value) for value in size)
                elif self.config.get("IMAGE_SIZE") is not None:
                    image_sizes[str(name)] = _configured_image_size(self.config["IMAGE_SIZE"], str(name))
        elif raw.get("img_filename") is not None:
            paths = list(raw["img_filename"])
            names = list(raw.get("camera_names", [str(value) for value in range(len(paths))]))
            images = {str(name): path for name, path in zip(names, paths, strict=False)}
            projections = {
                str(name): value
                for name, value in zip(names, raw.get("lidar2img", []), strict=False)
            }
        if "images" in required:
            result.update(images=images, camera_names=list(images))
        if "lidar" in required:
            lidar_to_ego = None
            if raw.get("lidar2ego_translation") is not None and raw.get("lidar2ego_rotation") is not None:
                lidar_to_ego = pose_matrix(
                    raw["lidar2ego_translation"], raw["lidar2ego_rotation"]
                )
            result["lidar"] = {
                "path": None if lidar_path is None else str(lidar_path),
                "frame": "lidar",
                "lidar_to_ego": lidar_to_ego,
            }
        if "projection" in required:
            result["projection"] = projections
        if "calibration" in required:
            result["calibration"] = calibrations
        if "image_size" in required:
            result["image_size"] = image_sizes
        return result

    def _feature(self, sample_id):
        if self.feature_root is None:
            return None
        path = self.feature_root / self.feature_template.format(sample_id=sample_id, token=sample_id)
        if path.is_file():
            return load_object(path)
        if self.feature_required:
            raise MissingDataError(f"Required UniAD feature file does not exist: {path}")
        return None
