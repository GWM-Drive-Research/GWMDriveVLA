"""Read official Qwen-Drive benchmark JSONL without exposing future inputs."""

import json
from pathlib import Path

import numpy as np

from ...errors import DatasetConfigError


class NAVSIMQwenDriveJsonReader:
    source_type = "qwen_drive_json"

    def __init__(self, config):
        self.config = config
        paths = config.get("PATHS") or [config.get("PATH")]
        if not paths or any(path is None for path in paths):
            raise DatasetConfigError("QwenDrive JSON reader requires PATH or PATHS")
        self.records = []
        for path in paths:
            with Path(path).expanduser().open(encoding="utf-8") as stream:
                self.records.extend(json.loads(line) for line in stream if line.strip())
        self.sample_ids = tuple(str(r["meta_info"]["token"]) for r in self.records)
        if len(set(self.sample_ids)) != len(self.sample_ids):
            raise DatasetConfigError("QwenDrive scene file contains duplicate tokens")
        self.scene_ids = tuple(
            str(r["meta_info"].get("scene_token", "")) for r in self.records
        )
        self.root = Path(config.get("SENSOR_ROOT", ".")).expanduser()

    def __len__(self):
        return len(self.records)

    def get(self, index, required_fields):
        raw = self.records[index]
        trajectory = raw["trajectory"]
        content = raw["messages"][0]["content"]
        images = [item for item in content if "image" in item]
        if len(images) != 12:
            raise ValueError(
                "QwenDrive scene requires three cameras with four timestamps each"
            )
        ego = trajectory["ego_status"]

        def hist(key):
            values = trajectory.get(key + "_1p5s_10hz")
            if values is None or len(values) == 0:
                values = trajectory[key + "_10hz"]
            return np.asarray(values, dtype=np.float32)

        result = {
            "sample_id": self.sample_ids[index],
            "scene_id": self.scene_ids[index],
            "source": self.source_type,
            "coordinate_system": "x_forward_y_left_heading_ccw",
        }
        if "images" in required_fields:
            result["images"] = {
                camera: [
                    str(self.root / item["image"]) for item in images[c * 4 : c * 4 + 4]
                ]
                for c, camera in enumerate(("cam_f0", "cam_l0", "cam_r0"))
            }
            result["camera_names"] = ["cam_f0", "cam_l0", "cam_r0"]
        if "ego_history" in required_fields:
            result["ego_history"] = hist("hist_traj")
        if "ego_status" in required_fields:
            result["ego_status"] = {
                "velocity": np.asarray(ego["ego_velocity"], dtype=np.float32),
                "acceleration": np.asarray(ego["ego_acceleration"], dtype=np.float32),
            }
        if "navigation_command" in required_fields:
            result["navigation_command"] = np.asarray(
                ego["driving_command"], dtype=np.float32
            )
        if "navsim_feature" in required_fields:
            result["navsim_feature"] = {
                "qwen_drive": {
                    "history_velocity": hist("hist_vel"),
                    "history_acceleration": hist("hist_acc"),
                    "nav_command": trajectory["nav_command"],
                    "instruction_text": [
                        item["text"] for item in content if "text" in item
                    ][-1],
                    "frame_sizes": np.asarray(
                        [
                            [
                                [
                                    (item.get("resized_width") or 0),
                                    (item.get("resized_height") or 0),
                                ]
                                for item in images[c * 4 : c * 4 + 4]
                            ]
                            for c in range(3)
                        ]
                    ),
                }
            }
        if "planning_annotation" in required_fields:
            future = np.asarray(trajectory["future_traj_10hz"], dtype=np.float32)
            valid = trajectory.get("future_valid_mask_10hz", [True] * len(future))
            result["planning_annotation"] = {
                "trajectory": future[4:40:5],
                "mask": np.asarray(valid)[4:40:5],
                "interval_seconds": 0.5,
                "coordinate_system": "x_forward_y_left_heading_ccw",
                "representation": "absolute",
            }
        return result
