"""bench2drive unidrivevla reader implementation."""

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

from ._shared import (
    B2D_CAMERA_ORDER,
    B2D_CAMERA_FOLDERS,
    B2D_CLASSES,
    _frame_index,
    _decode_scalar,
    _decode_paths,
    _last,
    _status_vector,
    _unidrive_ego_state,
    _command_one_hot,
    _target_point,
    _box_mask,
    _unidrive_detection,
    _flatten_map,
    _transform_and_clip,
    _load_laz_points,
)

class UniDriveInfoReader:
    source_type = "unidrive_info"

    def __init__(self, config):
        self.config = config
        self.root = Path(str(config.get("ROOT", ""))).expanduser()
        path = config.get("ANN_FILE") or config.get("PATH")
        if not path:
            raise DatasetConfigError("UniDriveVLA Bench2Drive Reader requires ANN_FILE")
        self.records = load_records(path)
        self.sample_ids = tuple(
            f"{record.get('folder', 'route')}:{int(record.get('frame_idx', index)):05d}"
            for index, record in enumerate(self.records)
        )
        self.scene_ids = tuple(str(record.get("folder", "route")) for record in self.records)
        self.future_frames = int(config.get("FUTURE_FRAMES", 6))
        self.sample_rate = int(config.get("SAMPLE_RATE", 1))
        self.map_path = config.get("MAP_FILE")
        self._map_infos = None

    def __len__(self):
        return len(self.records)

    @property
    def sequence_ids(self):
        if any("folder" not in record for record in self.records):
            raise DatasetConfigError("Bench2Drive temporal sampling requires folder metadata")
        return self.scene_ids

    def get(self, index, required_fields):
        required = set(required_fields)
        raw = self.records[index]
        folder, frame = str(raw.get("folder", "route")), int(raw.get("frame_idx", index))
        result = {
            "sample_id": self.sample_ids[index],
            "scene_id": folder,
            "scenario_id": Path(folder).name.split("_")[0],
            "timestamp": frame / 10.0,
            "source": self.source_type,
            "coordinate_system": "x_forward_y_left_z_up",
        }
        sensor_requested = required & {"images", "lidar", "projection", "calibration", "image_size", "depth_annotation"}
        sensor_fields = self._sensor_fields(raw, required) if sensor_requested else {}
        result.update(sensor_fields)
        state, state_mask = _unidrive_ego_state(raw)
        if "ego_status" in required:
            result["ego_status"] = state
        if "ego_pose" in required:
            lidar = raw.get("sensors", {}).get("LIDAR_TOP", {})
            world_to_lidar = array(lidar.get("world2lidar", np.eye(4)), np.float64)
            lidar_to_ego = array(lidar.get("lidar2ego", np.eye(4)), np.float64)
            result["ego_pose"] = (
                np.linalg.inv(world_to_lidar) @ np.linalg.inv(lidar_to_ego)
            ).astype(np.float32)
        if "ego_state_annotation" in required:
            result["ego_state_annotation"] = {"state": state, "mask": state_mask}
        command = _command_one_hot(int(raw.get("command_near", 4)))
        if "navigation_command" in required:
            result["navigation_command"] = command
        if "target_point" in required:
            result["target_point"] = _target_point(raw, "command_far_xy")
        if "navigation_route" in required:
            result["navigation_route"] = {
                "far": _target_point(raw, "command_far_xy"),
                "near": _target_point(raw, "command_near_xy"),
            }
        mask = _box_mask(raw)
        if "detection_annotation" in required:
            result["detection_annotation"] = _unidrive_detection(raw, mask, self.config)
        if "tracking_annotation" in required:
            ids = array(raw.get("gt_ids", []), np.int64).reshape(-1)
            if len(ids) == len(mask):
                ids = ids[mask]
            result["tracking_annotation"] = {"instance_ids": ids, "scene_boundary": frame == 0}
        if "planning_annotation" in required:
            result["planning_annotation"] = self._planning(index, raw, command)
        if "motion_annotation" in required:
            future = raw.get("gt_agent_fut_trajs")
            future_mask = raw.get("gt_agent_fut_masks")
            if future is None:
                future, future_mask = self._agent_future(index, raw)
            future = array(future, np.float32)
            future_mask = array(future_mask, np.bool_)
            if len(future) == len(mask):
                future, future_mask = future[mask], future_mask[mask]
            result["motion_annotation"] = {"future": future, "future_mask": future_mask}
        if "map_annotation" in required:
            value = first(raw, "map_annos", "map_infos")
            result["map_annotation"] = _flatten_map(value) if value is not None else self._map_annotation(raw)
        if "depth_annotation" in required:
            value = first(raw, "gt_depth", "depth")
            if value is not None:
                result["depth_annotation"] = {"depth": value}
            else:
                points = _load_laz_points(sensor_fields.get("lidar", {}).get("path"))
                result["depth_annotation"] = {
                    "lidar_points": points,
                    "projection": sensor_fields.get("projection", {}),
                    "image_size": sensor_fields.get("image_size", {}),
                }
        return result

    def _sensor_fields(self, raw, required):
        sensors = raw.get("sensors", {})
        lidar = sensors.get("LIDAR_TOP", {}) if isinstance(sensors, Mapping) else {}
        lidar_to_ego = array(lidar.get("lidar2ego", np.eye(4)), np.float64)
        images, projection, calibration, image_size = {}, {}, {}, {}
        configured_size = self.config.get("IMAGE_SIZE", (544, 960))
        for name in B2D_CAMERA_ORDER:
            camera = sensors.get(name) if isinstance(sensors, Mapping) else None
            if not isinstance(camera, Mapping):
                continue
            path = Path(str(camera.get("data_path", "")))
            if not path.is_absolute():
                path = self.root / path
            images[name] = path.as_posix()
            camera_to_ego = array(camera.get("cam2ego", np.eye(4)), np.float64)
            intrinsic = array(camera.get("intrinsic", np.eye(3)), np.float64)
            intrinsic_pad = np.eye(4, dtype=np.float64)
            intrinsic_pad[: intrinsic.shape[0], : intrinsic.shape[1]] = intrinsic
            ego_to_camera = np.linalg.inv(camera_to_ego)
            projection[name] = (intrinsic_pad @ ego_to_camera @ lidar_to_ego).astype(np.float32)
            calibration[name] = {
                "cam_to_ego": camera_to_ego.astype(np.float32),
                "intrinsic": intrinsic.astype(np.float32),
                "lidar_to_camera": (ego_to_camera @ lidar_to_ego).astype(np.float32),
                "projection_frame": "lidar",
            }
            size = camera.get("image_size", camera.get("size", configured_size))
            image_size[name] = tuple(int(value) for value in size)
        lidar_path = self.root / str(raw.get("folder", "")) / "lidar" / f"{int(raw.get('frame_idx', 0)):05d}.laz"
        values = {"camera_names": [name for name in B2D_CAMERA_ORDER if name in images]}
        if "images" in required:
            values["images"] = images
        if "lidar" in required or "depth_annotation" in required:
            values["lidar"] = {
                "path": lidar_path.as_posix(),
                "frame": "lidar",
                "lidar_to_ego": lidar_to_ego.astype(np.float32),
            }
        if "projection" in required or "depth_annotation" in required:
            values["projection"] = projection
        if "calibration" in required:
            values["calibration"] = calibration
        if "image_size" in required or "depth_annotation" in required:
            values["image_size"] = image_size
        return values

    def _planning(self, index, raw, command):
        explicit = first(raw, "gt_ego_fut_trajs", "planning_target")
        if explicit is not None:
            trajectory = array(explicit, np.float32)
            mask = first(raw, "gt_ego_fut_masks", default=np.ones(len(trajectory)))
        else:
            trajectory, mask = self._ego_future(index, self.sample_rate, self.future_frames)
        anchors = {}
        for value in self.config.get("PLAN_ANCHORS", []):
            kind = str(value[0]).lower()
            name = str(value[1]).lower()
            if kind != "temp":
                continue
            frequency = float(name.removesuffix("hz"))
            stride = max(int(round(10.0 / frequency)), 1)
            anchor_trajectory, anchor_mask = self._ego_future(index, stride, self.future_frames)
            anchors[f"temp_{name}"] = {
                "trajectory": anchor_trajectory,
                "mask": anchor_mask,
                "representation": "offset",
            }
        return {
            "trajectory": trajectory,
            "mask": mask,
            "command": command,
            "interval_seconds": float(self.config.get("INTERVAL_SECONDS", 0.5)),
            "representation": "offset",
            "anchors": anchors,
        }

    def _ego_future(self, index, stride, steps):
        raw = self.records[index]
        current = array(raw["sensors"]["LIDAR_TOP"]["world2lidar"], np.float64)
        positions, valid = [np.zeros(2, dtype=np.float32)], [True]
        for step in range(1, steps + 1):
            future_index = index + step * stride
            if future_index >= len(self.records) or self.records[future_index].get("folder") != raw.get("folder"):
                positions.append(positions[-1].copy())
                valid.append(False)
                continue
            adjacent = array(self.records[future_index]["sensors"]["LIDAR_TOP"]["world2lidar"], np.float64)
            positions.append((current @ np.linalg.inv(adjacent))[:2, 3].astype(np.float32))
            valid.append(True)
        positions = np.asarray(positions)
        offsets = positions[1:] - positions[:-1]
        offsets[~np.asarray(valid[1:], dtype=np.bool_)] = 0
        return offsets, np.asarray(valid[1:], dtype=np.bool_)

    def _agent_future(self, index, raw):
        current_ids = array(raw.get("gt_ids", []), np.int64).reshape(-1)
        current_boxes = array(raw.get("gt_boxes", []), np.float32)
        result = np.zeros((len(current_ids), self.future_frames, 2), dtype=np.float32)
        masks = np.zeros((len(current_ids), self.future_frames), dtype=np.bool_)
        world_to_lidar = array(raw["sensors"]["LIDAR_TOP"]["world2lidar"], np.float64)
        previous = current_boxes[:, :2].copy() if len(current_boxes) else np.empty((0, 2), dtype=np.float32)
        for step in range(1, self.future_frames + 1):
            future_index = index + step * self.sample_rate
            if future_index >= len(self.records):
                break
            future = self.records[future_index]
            if future.get("folder") != raw.get("folder"):
                break
            ids = array(future.get("gt_ids", []), np.int64).reshape(-1)
            transforms = future.get("npc2world")
            boxes = array(future.get("gt_boxes", []), np.float32)
            for agent_index, agent_id in enumerate(current_ids):
                matches = np.flatnonzero(ids == agent_id)
                if not len(matches):
                    continue
                match = int(matches[0])
                if transforms is not None:
                    position = (world_to_lidar @ array(transforms[match], np.float64))[:2, 3]
                else:
                    position = boxes[match, :2]
                result[agent_index, step - 1] = position - previous[agent_index]
                previous[agent_index] = position
                masks[agent_index, step - 1] = True
        return result, masks

    def _map_annotation(self, raw):
        if not self.map_path:
            raise MissingDataError("UniDriveVLA Bench2Drive map task requires SOURCE.MAP_FILE or map_annos")
        if self._map_infos is None:
            self._map_infos = load_object(self.map_path)
        town = raw.get("town_name")
        if town not in self._map_infos:
            raise MissingDataError(f"Bench2Drive map sidecar has no town {town!r}")
        map_info = self._map_infos[town]
        classes = tuple(self.config.get("MAP_CLASSES", ("Broken", "Solid", "SolidSolid", "Center")))
        point_cloud_range = array(
            self.config.get("POINT_CLOUD_RANGE", [-15.0, -30.0, -2.0, 15.0, 30.0, 2.0]), np.float32
        )
        world_to_lidar = array(raw["sensors"]["LIDAR_TOP"]["world2lidar"], np.float64)
        ego_xy = np.linalg.inv(world_to_lidar)[:2, 3]
        vectors, labels = [], []
        lane_types = map_info.get("lane_types", [])
        lane_points = map_info.get("lane_points", [])
        sampled = map_info.get("lane_sample_points", lane_points)
        for lane_type, points, sample_points in zip(lane_types, lane_points, sampled, strict=False):
            if lane_type not in classes:
                continue
            if len(sample_points) and np.min(np.linalg.norm(array(sample_points)[:, :2] - ego_xy, axis=-1)) >= 50:
                continue
            for segment in _transform_and_clip(points, world_to_lidar, point_cloud_range):
                vectors.append(segment)
                labels.append(classes.index(lane_type))
        trigger_points = map_info.get("trigger_volumes_points", [])
        trigger_types = map_info.get("trigger_volumes_types", [])
        for trigger_type, points in zip(trigger_types, trigger_points, strict=False):
            if trigger_type not in classes:
                continue
            segments = _transform_and_clip(points, world_to_lidar, point_cloud_range)
            for segment in segments:
                vectors.append(np.concatenate([segment, segment[:1]], axis=0))
                labels.append(classes.index(trigger_type))
        return {"vectors": vectors, "labels": np.asarray(labels, dtype=np.int64)}
