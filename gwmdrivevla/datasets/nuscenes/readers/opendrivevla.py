"""Exact OpenDriveVLA temporal/context reader."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import numpy as np
from ...errors import DatasetConfigError, DatasetFormatError, MissingDataError
from ...tasks.utils import array, first
from .info import NuScenesInfoReader
from ._shared import _detection_mask, _load_context_by_id

class OpenDriveVLAReader(NuScenesInfoReader):
    """Read official OpenDriveVLA inputs online or from optional feature caches."""

    source_type = "opendrivevla"
    _CONTEXT_FIELDS = frozenset(
        {"ego_status", "ego_history", "navigation_command", "planning_annotation"}
    )

    def __init__(self, config):
        super().__init__(self.source_type, config)
        self.feature_mode = str(config.get("FEATURE_MODE", "online")).lower()
        if self.feature_mode not in {"online", "cache"}:
            raise DatasetConfigError(
                "OpenDriveVLA SOURCE.FEATURE_MODE must be 'online' or 'cache', "
                f"got {self.feature_mode!r}"
            )
        if self.feature_mode == "online" and self.feature_required:
            raise DatasetConfigError(
                "OpenDriveVLA SOURCE.FEATURE_REQUIRED is only valid when "
                "FEATURE_MODE is 'cache'"
            )
        self._online_source_instance = None

    def get(self, index, required_fields):
        required = set(required_fields)
        temporal_required = required - self._CONTEXT_FIELDS - {"tracking_annotation"}
        primary = self.records[index]
        if "detection_annotation" in required:
            self._validate_detection_lengths(primary)
        result = super().get(index, temporal_required)
        sample_id = self.sample_ids[index]

        if "tracking_annotation" in required:
            result["tracking_annotation"] = self._tracking(primary)

        context_required = required & self._CONTEXT_FIELDS
        if context_required:
            context = self._context(sample_id)
            self._add_context_fields(result, context, context_required)
        return result

    def _feature(self, sample_id):
        if self.feature_mode == "cache":
            return super()._feature(sample_id)
        if self._online_source_instance is None:
            self._online_source_instance = self._build_online_source()
        value = self._online_source_instance.get(sample_id)
        if not isinstance(value, Mapping):
            raise DatasetFormatError(
                "OpenDriveVLA online UniAD source must return a native mapping, "
                f"got {type(value).__name__} for {sample_id!r}"
            )
        return value

    def _build_online_source(self):
        from .opendrivevla_online import OpenDriveVLANuScenesOnlineSource

        return OpenDriveVLANuScenesOnlineSource(self.config)

    def _sensor_fields(self, raw, required):
        normalized = dict(raw)
        for key in ("lidar_path", "pts_filename"):
            if normalized.get(key) is not None:
                normalized[key] = self._resolve_sensor_path(normalized[key])
        cams = normalized.get("cams")
        if isinstance(cams, Mapping):
            normalized_cams = {}
            for name, camera in cams.items():
                camera = dict(camera)
                for key in ("data_path", "img_path", "filename"):
                    if camera.get(key) is not None:
                        camera[key] = self._resolve_sensor_path(camera[key])
                normalized_cams[name] = camera
            normalized["cams"] = normalized_cams
        if normalized.get("img_filename") is not None:
            normalized["img_filename"] = [
                self._resolve_sensor_path(path) for path in normalized["img_filename"]
            ]
        return super()._sensor_fields(normalized, required)

    def _resolve_sensor_path(self, value):
        if value is None:
            return None
        path = Path(str(value)).expanduser()
        if path.is_absolute():
            if path.exists():
                return path.as_posix()
            parts = list(path.parts)
            lower = [part.lower() for part in parts]
            for index in range(len(parts) - 2, -1, -1):
                if (
                    lower[index : index + 2] == ["data", "nuscenes"]
                    and index + 2 < len(parts)
                    and lower[index + 2] in {"samples", "sweeps", "maps"}
                ):
                    return self.root.joinpath(*parts[index + 2 :]).as_posix()
            for index in range(len(parts) - 1, -1, -1):
                if (
                    lower[index] == "nuscenes"
                    and index + 1 < len(parts)
                    and lower[index + 1] in {"samples", "sweeps", "maps"}
                ):
                    return self.root.joinpath(*parts[index + 1 :]).as_posix()
            return path.as_posix()
        parts = list(path.parts)
        lower = [part.lower() for part in parts]
        if self.root.name.lower() == "nuscenes":
            if len(lower) >= 2 and lower[:2] == ["data", "nuscenes"]:
                parts = parts[2:]
            elif lower and lower[0] == "nuscenes":
                parts = parts[1:]
        return self.root.joinpath(*parts).as_posix()

    @staticmethod
    def _validate_detection_lengths(raw):
        mask = _detection_mask(raw)
        values = {
            "gt_boxes": first(raw, "gt_boxes", "gt_bboxes_3d"),
            "gt_names": first(raw, "gt_names"),
            "gt_labels_3d": first(raw, "gt_labels_3d", "gt_labels"),
            "gt_velocity": first(raw, "gt_velocity"),
            "gt_attr_labels": first(raw, "gt_attr_labels"),
        }
        for name, value in values.items():
            if value is not None and len(value) != len(mask):
                raise DatasetFormatError(
                    f"OpenDriveVLA {name} length {len(value)} does not match "
                    f"validity mask length {len(mask)}"
                )

    def _context(self, sample_id):
        if not self.context_path:
            raise MissingDataError(
                "OpenDriveVLA context fields require SOURCE.CONTEXT_CACHE"
            )
        if self._context_by_id is None:
            self._context_by_id = _load_context_by_id(self.context_path)
        context = self._context_by_id.get(sample_id)
        if context is None:
            raise MissingDataError(
                f"OpenDriveVLA CONTEXT_CACHE has no entry for sample token {sample_id!r}"
            )
        return context

    def _add_context_fields(self, result, context, required):
        if "ego_status" in required:
            value = first(context, "gt_ego_lcf_feat", "ego_status")
            result["ego_status"] = None if value is None else array(value, np.float32)
        if "ego_history" in required:
            value = first(context, "gt_ego_his_trajs", "ego_history")
            result["ego_history"] = None if value is None else array(value, np.float32)
        if "navigation_command" in required:
            result["navigation_command"] = first(
                context, "gt_ego_fut_cmd", "command", "ego_command"
            )
        if "planning_annotation" in required:
            result["planning_annotation"] = self._planning(context)

    def _planning(self, context):
        value = first(context, "gt_ego_fut_trajs")
        if value is None:
            raise DatasetFormatError(
                "OpenDriveVLA context entry is missing gt_ego_fut_trajs"
            )
        trajectory = array(value, np.float32)
        if trajectory.ndim == 3 and trajectory.shape[0] == 1:
            trajectory = trajectory[0]
        if trajectory.ndim != 2 or trajectory.shape[0] < 7 or trajectory.shape[1] < 2:
            raise DatasetFormatError(
                "OpenDriveVLA gt_ego_fut_trajs must have shape (>=7, >=2), "
                f"got {trajectory.shape}"
            )
        mask_value = first(context, "gt_ego_fut_masks")
        if mask_value is None:
            mask = np.ones(6, dtype=np.bool_)
        else:
            mask = array(mask_value, np.bool_)
            if mask.ndim == 2 and mask.shape[0] == 1:
                mask = mask[0]
            if mask.ndim not in {1, 2} or len(mask) < 6:
                raise DatasetFormatError(
                    "OpenDriveVLA gt_ego_fut_masks must cover six future steps, "
                    f"got shape {mask.shape}"
                )
            # Released context caches omit time zero from masks, but include
            # it in positions. Also accept existing time-zero-inclusive masks.
            if len(mask) >= 7:
                mask = mask[1:7]
        return {
            "trajectory": trajectory[1:7, :2].astype(np.float32, copy=False),
            "mask": mask,
            "command": first(context, "gt_ego_fut_cmd", "command", "ego_command"),
            "history": None
            if first(context, "gt_ego_his_trajs", "ego_history") is None
            else array(first(context, "gt_ego_his_trajs", "ego_history"), np.float32),
            "interval_seconds": 0.5,
            "coordinate_system": "x_right_y_forward",
            "representation": "absolute",
        }

    @staticmethod
    def _tracking(raw):
        mask = _detection_mask(raw)
        ids_value = first(raw, "gt_inds")
        if ids_value is None:
            raise DatasetFormatError(
                "OpenDriveVLA tracking requires gt_inds in the temporal info record"
            )
        ids = array(ids_value, np.int64).reshape(-1)
        if len(ids) != len(mask):
            raise DatasetFormatError(
                "OpenDriveVLA gt_inds and detection validity mask must have the "
                f"same length, got {len(ids)} and {len(mask)}"
            )
        ids = ids[mask]
        return {
            "instance_ids": ids,
            "scene_boundary": bool(first(raw, "prev_idx", "prev", default="") == ""),
        }
