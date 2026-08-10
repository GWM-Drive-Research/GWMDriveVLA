"""bench2drive drivemoe reader implementation."""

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

class DriveMoEWindowReader:
    source_type = "drivemoe_window"

    def __init__(self, config):
        path = config.get("PATH") or config.get("DATA_PATH")
        if not path:
            raise DatasetConfigError("DriveMoE window Reader requires PATH")
        self.config = config
        self.files = discover_record_files(path, (".pkl", ".pickle"))
        self.sample_ids = tuple(path.stem for path in self.files)
        priorities = {str(key).upper(): float(value) for key, value in config.get("SCENE_PRIORITY", {}).items()}
        self.sample_weights = tuple(
            priorities.get(path.stem.split("_")[0].upper(), 1.0) for path in self.files
        )

    def __len__(self):
        return len(self.files)

    def get(self, index, required_fields):
        required = set(required_fields)
        raw = load_object(self.files[index])
        if not isinstance(raw, Mapping):
            raise DatasetFormatError(f"DriveMoE pickle must contain a mapping: {self.files[index]}")
        scenario = _decode_scalar(raw.get("his_scenario_label", self.sample_ids[index].split("_")[0]))
        camera = _decode_scalar(raw.get("his_camera_id", "NULL"))
        result = {
            "sample_id": self.sample_ids[index],
            "scene_id": first(raw, "route", "folder"),
            "scenario_id": scenario,
            "source": self.source_type,
            "coordinate_system": "x_forward_y_left_z_up",
        }
        aliases = {
            "CAM_FRONT": "his_image_front",
            "CAM_FRONT_LEFT": "his_image_front_left",
            "CAM_FRONT_RIGHT": "his_image_front_right",
            "CAM_BACK": "his_image_back",
            "CAM_BACK_LEFT": "his_image_back_left",
            "CAM_BACK_RIGHT": "his_image_back_right",
        }
        if "images" in required:
            images = {name: _decode_paths(raw[key]) for name, key in aliases.items() if key in raw}
            result.update(images=images, camera_names=[name for name in B2D_CAMERA_ORDER if name in images], camera_id=camera)
        status = {
            "speed": raw.get("his_speed"),
            "acceleration": raw.get("his_acceleration"),
            "angular_velocity": raw.get("his_angular_velocity"),
            "heading": raw.get("his_theta"),
        }
        if "ego_status" in required:
            result["ego_status"] = status
        if "target_point" in required:
            result["target_point"] = np.asarray(
                [_last(raw.get("x_command_far"), 0.0), _last(raw.get("y_command_far"), 0.0)],
                dtype=np.float32,
            )
        if "navigation_route" in required:
            x = np.asarray(raw.get("x_command_far", []), dtype=np.float32).reshape(-1)
            y = np.asarray(raw.get("y_command_far", []), dtype=np.float32).reshape(-1)
            result["navigation_route"] = np.stack([x, y], axis=-1) if len(x) == len(y) and len(x) else None
        if "planning_annotation" in required:
            x = np.asarray(raw.get("fur_x", []), dtype=np.float32)
            y = np.asarray(raw.get("fur_y", []), dtype=np.float32)
            if x.ndim > 1 and x.shape[0] == 1:
                x = x[0]
            if y.ndim > 1 and y.shape[0] == 1:
                y = y[0]
            result["planning_annotation"] = {
                "trajectory": np.stack([x.reshape(-1), y.reshape(-1)], axis=-1),
                "interval_seconds": float(self.config.get("INTERVAL_SECONDS", 0.1)),
                "representation": "absolute",
            }
        if "ego_state_annotation" in required:
            state = _status_vector(status)
            result["ego_state_annotation"] = {"state": state, "mask": np.isfinite(state)}
        if "camera_routing_annotation" in required:
            result["camera_routing_annotation"] = {"name": camera}
        if "scenario_routing_annotation" in required:
            result["scenario_routing_annotation"] = {"name": scenario}
        return result
