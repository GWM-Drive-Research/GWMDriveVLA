"""navsim scene reader implementation."""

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

class NAVSIMSceneReader:
    source_type = "scene_log"

    def __init__(self, config):
        self.config = config
        self.history_frames = int(config.get("HISTORY_FRAMES", 4))
        self.future_frames = int(config.get("FUTURE_FRAMES", 10))
        self.loader = config.get("LOADER") or self._create_loader(config)
        tokens = getattr(self.loader, "tokens", None)
        if callable(tokens):
            tokens = tokens()
        if tokens is None:
            tokens = [self.loader[index] for index in range(len(self.loader))]
        requested = config.get("TOKENS")
        if requested is None and config.get("TOKEN_FILE"):
            requested = load_tokens(config["TOKEN_FILE"])
        requested_set = None if requested is None else {str(value) for value in requested}
        self.sample_ids = unique_tokens(
            value for value in tokens if requested_set is None or str(value) in requested_set
        )

    @staticmethod
    def _create_loader(config):
        try:
            from navsim.common.dataloader import SceneLoader
            from navsim.common.dataclasses import SceneFilter, SensorConfig
        except ImportError as exc:
            raise MissingDependencyError(
                "NAVSIM is required for SOURCE.TYPE=scene_log; use an existing NAVSIM environment or exported JSON/cache"
            ) from exc
        filter_value = config.get("SCENE_FILTER")
        if filter_value is None:
            filter_value = SceneFilter(
                num_history_frames=int(config.get("HISTORY_FRAMES", 4)),
                num_future_frames=int(config.get("FUTURE_FRAMES", 10)),
                frame_interval=(
                    1
                    if config.get("FRAME_INTERVAL") is None
                    else int(config["FRAME_INTERVAL"])
                ),
                has_route=bool(config.get("HAS_ROUTE", True)),
                max_scenes=config.get("MAX_SCENES"),
                log_names=config.get("LOG_NAMES"),
                tokens=config.get("TOKENS"),
            )
        sensor_value = config.get("SENSOR_CONFIG")
        if sensor_value is None:
            sensor_value = SensorConfig.build_all_sensors(config.get("LOAD_SENSORS", True))
        available = inspect.signature(SceneLoader).parameters
        data_path = Path(str(config.get("LOG_PATH", config.get("DATA_PATH", "")))).expanduser()
        sensor_path = Path(str(config.get("SENSOR_ROOT", config.get("SENSOR_BLOBS_PATH", "")))).expanduser()
        candidates = {
            "data_path": data_path,
            "log_path": data_path,
            "sensor_blobs_path": sensor_path,
            "sensor_path": sensor_path,
            "original_sensor_path": Path(str(config.get("ORIGINAL_SENSOR_PATH", sensor_path))).expanduser(),
            "synthetic_sensor_path": None if not config.get("SYNTHETIC_SENSOR_PATH") else Path(str(config["SYNTHETIC_SENSOR_PATH"])).expanduser(),
            "synthetic_scenes_path": None if not config.get("SYNTHETIC_SCENES_PATH") else Path(str(config["SYNTHETIC_SCENES_PATH"])).expanduser(),
            "scene_filter": filter_value,
            "sensor_config": sensor_value,
        }
        kwargs = {name: value for name, value in candidates.items() if name in available}
        try:
            return SceneLoader(**kwargs)
        except (TypeError, FileNotFoundError) as exc:
            raise DatasetConfigError(f"Could not construct NAVSIM SceneLoader: {exc}") from exc

    def __len__(self):
        return len(self.sample_ids)

    def get(self, index, required_fields):
        required = set(required_fields)
        token = self.sample_ids[index]
        result = {
            "sample_id": token,
            "source": self.source_type,
            "coordinate_system": "x_forward_y_left_heading_ccw",
        }
        input_fields = {
            "images", "calibration", "ego_status", "ego_pose", "ego_history", "navigation_command"
        }
        frame_mapping = getattr(self.loader, "scene_frames_dicts", None)
        frames = frame_mapping.get(token) if isinstance(frame_mapping, Mapping) else None
        if required & input_fields:
            agent_input = self.loader.get_agent_input_from_token(token)
            result.update(self._agent_fields(agent_input, required, frames))
        if "planning_annotation" in required:
            command = result.get("navigation_command")
            if frames is not None:
                trajectory = _trajectory_from_scene_frames(frames, self.history_frames, self.future_frames)
                result["planning_annotation"] = {
                    "trajectory": trajectory,
                    "interval_seconds": float(self.config.get("INTERVAL_SECONDS", 0.5)),
                    "command": command,
                    "representation": "absolute",
                    "coordinate_system": "x_forward_y_left_heading_ccw",
                }
            else:
                scene = self.loader.get_scene_from_token(token)
                getter = getattr(scene, "get_future_trajectory", None)
                if not callable(getter):
                    raise MissingDataError(f"NAVSIM scene {token} has no future trajectory")
                trajectory = getter()
                sampling = _get(trajectory, "trajectory_sampling")
                result["planning_annotation"] = {
                    "trajectory": array(_get(trajectory, "poses"), np.float32),
                    "interval_seconds": float(_get(sampling, "interval_length", self.config.get("INTERVAL_SECONDS", 0.5))),
                    "command": command,
                    "coordinate_system": "x_forward_y_left_heading_ccw",
                    "representation": "absolute",
                }
        return result

    def _agent_fields(self, agent_input, required, frames=None):
        result = {}
        statuses = list(_get(agent_input, "ego_statuses", []) or [])
        cameras = list(_get(agent_input, "cameras", []) or [])[:self.history_frames]
        history_frames = list(frames[:self.history_frames]) if frames is not None else []
        sensor_root = getattr(self.loader, "_sensor_blobs_path", None)
        if sensor_root is None:
            sensor_root = getattr(self.loader, "sensor_blobs_path", None)
        if sensor_root is None:
            sensor_root = self.config.get("SENSOR_ROOT", self.config.get("SENSOR_BLOBS_PATH"))
        # Official Camera objects hold arrays, not their source paths. Recover
        # paths from the matching historical log frames so portable indexes do
        # not serialize pixels. Never substitute original images for synthetic
        # loader output, or guess frame alignment for a custom loader.
        use_log_paths = (
            sensor_root is not None
            and len(history_frames) == len(cameras)
            and not self.config.get("SYNTHETIC_SENSOR_PATH")
            and not self.config.get("SYNTHETIC_SCENES_PATH")
            and not getattr(self.loader, "_synthetic_sensor_path", None)
            and not getattr(self.loader, "synthetic_sensor_path", None)
        )
        if "images" in required or "calibration" in required:
            images, calibration = {}, {}
            for camera_name in NAVSIM_CAMERA_ORDER:
                paths, latest = [], None
                for frame_index, snapshot in enumerate(cameras):
                    camera = _get(snapshot, camera_name)
                    if camera is None:
                        continue
                    path = _get(camera, "camera_path")
                    if path is not None:
                        paths.append(Path(str(path)).as_posix())
                    else:
                        image = _get(camera, "image")
                        if isinstance(image, (str, Path)):
                            paths.append(Path(image).as_posix())
                        elif isinstance(image, np.ndarray) and image.ndim == 3:
                            source = None
                            if use_log_paths:
                                raw_camera = _get(_get(history_frames[frame_index], "cams", {}), camera_name.upper(), {})
                                source = _get(raw_camera, "data_path")
                            paths.append(
                                (Path(sensor_root) / source).as_posix()
                                if source else image
                            )
                    latest = {
                        "sensor_to_lidar_rotation": _get(camera, "sensor2lidar_rotation"),
                        "sensor_to_lidar_translation": _get(camera, "sensor2lidar_translation"),
                        "intrinsic": _get(camera, "intrinsics"),
                    }
                if paths:
                    images[camera_name] = paths
                    calibration[camera_name] = latest
            if "images" in required:
                result.update(images=images, camera_names=[name for name in NAVSIM_CAMERA_ORDER if name in images])
            if "calibration" in required:
                result["calibration"] = calibration
        if statuses:
            latest = statuses[-1]
            if "ego_status" in required:
                result["ego_status"] = {
                    "velocity": array(_get(latest, "ego_velocity", []), np.float32),
                    "acceleration": array(_get(latest, "ego_acceleration", []), np.float32),
                }
            if "ego_pose" in required:
                result["ego_pose"] = _get(latest, "ego_pose")
            if "ego_history" in required:
                poses = [_get(status, "ego_pose") for status in statuses]
                result["ego_history"] = None if any(value is None for value in poses) else array(poses, np.float32)
            if "navigation_command" in required:
                result["navigation_command"] = _get(latest, "driving_command")
        return result
