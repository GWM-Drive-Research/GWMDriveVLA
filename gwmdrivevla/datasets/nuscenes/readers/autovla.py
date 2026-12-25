"""nuscenes autovla reader implementation."""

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
    _autovla_images,
    _class_index,
)

class AutoVLAJsonReader:
    source_type = "autovla_json"

    def __init__(self, config):
        self.config = config
        path = config.get("PATH") or config.get("ANN_FILE")
        if not path:
            raise DatasetConfigError("nuScenes autovla_json Reader requires PATH")
        source = Path(str(path)).expanduser()
        files = discover_record_files(source, (".json", ".jsonl"))
        if source.is_dir():
            files = [file for file in files if not file.name.startswith("_")]
        if not files:
            raise MissingDataError(f"No AutoVLA JSON records found under: {path}")
        ordered_ids, records_by_id = [], {}
        for file in files:
            for record in load_records(file):
                record = dict(record)
                sample_id = str(_record_id(record))
                if sample_id not in records_by_id:
                    ordered_ids.append(sample_id)
                records_by_id[sample_id] = record
        self.records = [records_by_id[sample_id] for sample_id in ordered_ids]
        self.sample_ids = tuple(ordered_ids)
        sensor_root = config.get("SENSOR_ROOT") or config.get("ROOT")
        self.sensor_root = (
            Path(str(sensor_root)).expanduser().resolve() if sensor_root else None
        )

    def __len__(self):
        return len(self.records)

    def get(self, index, required_fields):
        required = set(required_fields)
        raw = self.records[index]
        result = {
            "sample_id": str(_record_id(raw)),
            "scene_id": first(raw, "scene_token", "scene_id"),
            "timestamp": first(raw, "timestamp"),
            "source": self.source_type,
            "coordinate_system": "x_forward_y_left_z_up",
        }
        if "images" in required:
            images = _autovla_images(raw, self.sensor_root)
            result.update(images=images, camera_names=list(images))
        history = first(raw, "history_trajectory", "his_trajectory")
        if "ego_history" in required:
            result["ego_history"] = None if history is None else array(history, np.float32)
        if "ego_status" in required:
            status = first(raw, "ego_status", "state")
            if status is None and (raw.get("velocity") is not None or raw.get("acceleration") is not None):
                status = {
                    "velocity": first(raw, "velocity"),
                    "acceleration": first(raw, "acceleration"),
                }
            result["ego_status"] = status
        command = first(raw, "instruction", "driving_command", "command")
        if "navigation_command" in required:
            result["navigation_command"] = command
        if "planning_annotation" in required:
            trajectory = first(raw, "gt_trajectory", "trajectory", "future_trajectory")
            if trajectory is not None:
                result["planning_annotation"] = {
                    "trajectory": array(trajectory, np.float32),
                    "mask": first(raw, "gt_trajectory_mask", "trajectory_mask", "future_mask"),
                    "history": None if history is None else array(history, np.float32),
                    "command": command,
                    "interval_seconds": float(self.config.get("INTERVAL_SECONDS", 0.5)),
                    "coordinate_system": "x_forward_y_left_z_up",
                    "representation": "absolute",
                    "preference_trajectories": first(raw, "preference_trajectories", "preferences"),
                    "preference_scores": first(raw, "preference_scores", "scores"),
                    "anchors": first(raw, "anchors", default={}),
                }
        if "language_annotation" in required:
            cot = first(raw, "cot_output", "cot", "reasoning")
            answer = first(raw, "answer", "response")
            conversation = first(raw, "conversation", "conversations", "messages")
            if cot is not None or answer is not None or conversation is not None or command is not None:
                result["language_annotation"] = {
                    "instruction": command,
                    "reasoning": cot,
                    "answer": answer,
                    "conversation": conversation,
                    "future_action": first(raw, "fut_ego_action", "future_action"),
                    "sample_type": first(raw, "sample_type", "data_type"),
                }
        return result
