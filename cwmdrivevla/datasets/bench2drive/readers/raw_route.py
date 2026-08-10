"""bench2drive raw_route reader implementation."""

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

class Bench2DriveRawRouteReader:
    source_type = "raw_route"

    def __init__(self, config):
        self.config = config
        self.root = Path(str(config.get("ROOT", ""))).expanduser()
        if not self.root.is_dir():
            raise MissingDataError(f"Bench2Drive root does not exist: {self.root}")
        self.future_frames = int(config.get("FUTURE_FRAMES", 8))
        self.sample_rate = int(config.get("SAMPLE_RATE", 1))
        self.entries = []
        self.route_entries = {}
        self.route_positions = {}
        for route in resolve_routes(self.root, config):
            annotation_dir = self.root / route / "anno"
            if not annotation_dir.is_dir():
                raise MissingDataError(f"Bench2Drive route annotation directory does not exist: {annotation_dir}")
            route_entries = []
            for path in annotation_dir.iterdir():
                if path.is_file() and (path.name.endswith(".json.gz") or path.suffix.lower() == ".json"):
                    route_entries.append((route, _frame_index(path), path))
            route_entries.sort(key=lambda value: value[1])
            self.route_entries[route] = route_entries
            for position, entry in enumerate(route_entries):
                self.route_positions[(route, entry[1])] = position
                self.entries.append(entry)
        self.sample_ids = tuple(f"{route}:{frame:05d}" for route, frame, _ in self.entries)

    def __len__(self):
        return len(self.entries)

    def get(self, index, required_fields):
        required = set(required_fields)
        route, frame, path = self.entries[index]
        raw = self._read(path)
        result = {
            "sample_id": f"{route}:{frame:05d}",
            "scene_id": route,
            "scenario_id": Path(route).name.split("_")[0],
            "timestamp": first(raw, "timestamp", default=frame / 10.0),
            "source": self.source_type,
            "coordinate_system": "x_forward_y_left_z_up",
        }
        if "images" in required:
            images = {
                name: (self.root / route / "camera" / folder / f"{frame:05d}.jpg").as_posix()
                for name, folder in B2D_CAMERA_FOLDERS.items()
            }
            result.update(images=images, camera_names=list(B2D_CAMERA_ORDER))
        status = {
            "speed": first(raw, "speed", "ego_speed"),
            "acceleration": first(raw, "acceleration", "ego_accel"),
            "angular_velocity": first(raw, "angular_velocity", "ego_rotation_rate"),
            "steer": raw.get("steer"),
        }
        if "ego_status" in required:
            result["ego_status"] = status
        command = first(raw, "command_near", "command")
        if "navigation_command" in required:
            result["navigation_command"] = command
        if "target_point" in required:
            if raw.get("x_command_far") is not None and raw.get("y_command_far") is not None:
                result["target_point"] = np.asarray([raw["x_command_far"], -raw["y_command_far"]], dtype=np.float32)
            else:
                result["target_point"] = None
        if "navigation_route" in required:
            result["navigation_route"] = raw.get("roadblock_ids")
        if "planning_annotation" in required:
            trajectory = first(raw, "future_trajectory", "gt_ego_fut_trajs", "trajectory")
            mask = first(raw, "future_mask", "gt_ego_fut_masks")
            if trajectory is None:
                trajectory, mask = self._derive_future(route, frame, raw)
            result["planning_annotation"] = {
                "trajectory": array(trajectory, np.float32),
                "mask": mask,
                "command": command,
                "interval_seconds": float(self.config.get("INTERVAL_SECONDS", 0.1 * self.sample_rate)),
                "representation": "absolute",
            }
        if "ego_state_annotation" in required:
            state = _status_vector(status)
            result["ego_state_annotation"] = {"state": state, "mask": np.isfinite(state)}
        return result

    def _derive_future(self, route, frame, raw):
        position = self.route_positions[(route, frame)]
        entries = self.route_entries[route]
        ego_x, ego_y = float(raw["x"]), float(raw["y"])
        theta = float(raw.get("theta", np.pi / 2))
        ego_theta = 0.0 if np.isnan(theta) else theta - np.pi / 2
        rotation = np.asarray(
            [[np.cos(ego_theta), np.sin(ego_theta)], [-np.sin(ego_theta), np.cos(ego_theta)]],
            dtype=np.float64,
        )
        trajectory, mask = [], []
        last = np.zeros(2, dtype=np.float64)
        for step in range(1, self.future_frames + 1):
            future_position = position + step * self.sample_rate
            if future_position >= len(entries):
                trajectory.append(last.copy())
                mask.append(False)
                continue
            future = self._read(entries[future_position][2])
            point = np.asarray([float(future["x"]) - ego_x, float(future["y"]) - ego_y])
            last = rotation @ point
            trajectory.append(last.copy())
            mask.append(True)
        return np.asarray(trajectory, dtype=np.float32), np.asarray(mask, dtype=np.bool_)

    @staticmethod
    def _read(path):
        if path.name.endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8-sig") as stream:
                value = json.load(stream)
        else:
            value = load_object(path)
        if not isinstance(value, Mapping):
            raise DatasetFormatError(f"Bench2Drive annotation must be a mapping: {path}")
        return dict(value)
