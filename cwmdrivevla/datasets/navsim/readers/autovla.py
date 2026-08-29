"""navsim autovla reader implementation."""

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

from ._shared import (
    NAVSIM_CAMERA_ORDER,
    _get,
    _json_images,
    _trajectory_from_scene_frames,
)

class NAVSIMAutoVLAJsonReader:
    source_type = "autovla_json"

    def __init__(self, config):
        self.config = config
        paths = config.get("PATHS")
        if paths is None:
            paths = [config.get("PATH") or config.get("ANN_FILE")]
        if not paths or any(path is None for path in paths):
            raise DatasetConfigError("NAVSIM AutoVLA JSON Reader requires PATH, ANN_FILE, or PATHS")
        ordered_ids, records_by_id = [], {}
        for value in paths:
            source = Path(str(value)).expanduser()
            files = (
                [file for file in discover_record_files(source, (".json",)) if not file.name.startswith("_")]
                if source.is_dir() else [source]
            )
            if not files:
                raise MissingDataError(f"No NAVSIM AutoVLA sample JSON files found under: {source}")
            for file in files:
                for record in load_records(file):
                    token = first(record, "token", "sample_token", "id")
                    if token is None:
                        raise DatasetConfigError(f"NAVSIM AutoVLA record from {file} has no token/id")
                    token = str(token)
                    if token not in records_by_id:
                        ordered_ids.append(token)
                    records_by_id[token] = dict(record)
        self.sample_ids = tuple(ordered_ids)
        self.records_by_id = records_by_id
        self.sensor_root = Path(str(config["SENSOR_ROOT"])).expanduser() if config.get("SENSOR_ROOT") else None

    def __len__(self):
        return len(self.sample_ids)

    def get(self, index, required_fields):
        required = set(required_fields)
        raw = self.records_by_id[self.sample_ids[index]]
        token = self.sample_ids[index]
        result = {
            "sample_id": token,
            "source": self.source_type,
            "coordinate_system": "x_forward_y_left_heading_ccw",
        }
        if "images" in required:
            images = _json_images(raw, self.sensor_root)
            dataset_name = str(raw.get("dataset_name", "")).lower()
            left_camera = "cam_l1" if dataset_name == "nuplan" else "cam_l0"
            right_camera = "cam_r1" if dataset_name == "nuplan" else "cam_r0"
            if left_camera in images:
                images["front_left_camera"] = images[left_camera]
            if right_camera in images:
                images["front_right_camera"] = images[right_camera]
            result.update(images=images, camera_names=[name for name in NAVSIM_CAMERA_ORDER if name in images])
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
                    "mask": first(raw, "trajectory_mask", "gt_trajectory_mask", "future_mask"),
                    "history": None if history is None else array(history, np.float32),
                    "command": command,
                    "interval_seconds": float(self.config.get("INTERVAL_SECONDS", 0.5)),
                    "coordinate_system": "x_forward_y_left_heading_ccw",
                    "representation": "absolute",
                    "preference_trajectories": first(raw, "preference_trajectories", "preferences"),
                    "preference_scores": first(raw, "preference_scores", "scores"),
                    "anchors": first(raw, "anchors", default={}),
                }
        if "language_annotation" in required:
            cot = first(raw, "cot_output", "cot", "reasoning")
            conversation = first(raw, "conversation", "conversations", "messages")
            if cot is not None or command is not None or conversation is not None:
                result["language_annotation"] = {
                    "instruction": command,
                    "reasoning": cot,
                    "answer": first(raw, "answer", "response"),
                    "conversation": conversation,
                    "future_action": first(raw, "fut_ego_action", "future_action"),
                    "sample_type": first(raw, "sample_type", "data_type"),
                }
        return result
