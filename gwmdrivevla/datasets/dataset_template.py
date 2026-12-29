# Modified for GWMDriveVLA: package integration and release scope.
"""Small common Dataset orchestration for field-aware Readers and Tasks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from .config import normalized_config
from .errors import DatasetConfigError, DatasetFormatError
from .tasks import build_targets, required_fields_for, resolve_tasks

try:
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:
    class _TorchDataset:  # type: ignore[no-redef]
        pass


_INPUT_ALIASES = {
    "physicalai": {"physicalai_native"},
    "camera": {"images"},
    "cameras": {"images"},
    "images": {"images"},
    "lidar": {"lidar"},
    "lidar_points": {"lidar_points"},
    "calibration": {"calibration", "projection", "image_size"},
    "ego": {"ego_status", "ego_pose", "ego_history"},
    "ego_status": {"ego_status"},
    "ego_pose": {"ego_pose"},
    "ego_history": {"ego_history"},
    "navigation": {"navigation_command", "navigation_route", "target_point"},
    "navigation_command": {"navigation_command"},
    "uniad_feature": {"uniad_feature"},
    "navsim_feature": {"navsim_feature"},
}


def input_required_fields(config: Mapping[str, Any]) -> frozenset[str]:
    configured = config.get("INPUTS")
    if configured is None:
        return _legacy_input_fields(config)
    if isinstance(configured, Mapping):
        names = [name for name, enabled in configured.items() if enabled is not False]
    elif isinstance(configured, (list, tuple)):
        names = configured
    else:
        raise DatasetConfigError("INPUTS must be a list or mapping")
    fields: set[str] = set()
    for value in names:
        name = str(value).lower()
        aliases = _INPUT_ALIASES.get(name)
        if aliases is None:
            raise DatasetConfigError(
                f"Unknown Dataset input {value!r}; available inputs: {sorted(_INPUT_ALIASES)}"
            )
        fields.update(aliases)
    return frozenset(fields)


def _legacy_input_fields(config: Mapping[str, Any]) -> frozenset[str]:
    source = config.get("SOURCE", {})
    if isinstance(source, str):
        source = {"TYPE": source}
    source_type = str(source.get("TYPE", "")).lower() if isinstance(source, Mapping) else ""
    fields: set[str] = set()
    sensors = config.get("SENSORS", {})
    if isinstance(sensors, Mapping):
        if sensors.get("CAMERAS") is not None:
            fields.update({"images", "calibration", "projection", "image_size"})
        if sensors.get("LIDAR"):
            fields.add("lidar")
    if source_type in {"autovla_json", "scene_log", "feature_cache"}:
        fields.update({"images", "ego_status", "ego_history", "navigation_command"})
    if source_type in {
        "uniad_info",
        "unidrive_info",
        "opendrivevla",
        "official_info",
        "info",
    }:
        fields.update(
            {
                "images",
                "lidar",
                "calibration",
                "projection",
                "image_size",
                "ego_status",
                "ego_pose",
                "ego_history",
                "navigation_command",
            }
        )
    if isinstance(source, Mapping) and source.get("FEATURE_ROOT"):
        fields.add("uniad_feature")
    if source_type == "feature_cache":
        fields.add("navsim_feature")
    return frozenset(fields)


class DatasetTemplate(_TorchDataset, ABC):
    """Coordinate config, one Reader, selected Tasks, and the public sample."""

    dataset_name: str

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        self.config = normalized_config(config)
        self.split = str(self.config.get("SPLIT", "train"))
        task_config = self.config.get("TASKS", self.config.get("TARGETS", {}))
        self.tasks = resolve_tasks(task_config)
        self.required_fields = frozenset(
            set(input_required_fields(self.config)) | set(required_fields_for(self.tasks))
        )
        self.reader = self.build_reader(self.config)

    @abstractmethod
    def build_reader(self, config):
        raise NotImplementedError

    @property
    def sample_ids(self) -> tuple[str, ...]:
        return tuple(str(value) for value in self.reader.sample_ids)

    @property
    def scene_ids(self) -> tuple[str, ...]:
        return tuple(str(value) for value in self.reader.scene_ids)

    @property
    def sequence_ids(self):
        """Reader-defined temporal boundaries, available without loading samples."""
        return self.reader.sequence_ids

    def __len__(self) -> int:
        return len(self.reader)

    def __getitem__(self, index: int) -> dict[str, Any]:
        fields = self.reader.get(index, self.required_fields)
        sample = self.build_sample(fields)
        sample["targets"] = build_targets(fields, self.tasks)
        validate_sample(sample)
        return sample

    def build_sample(self, fields: Mapping[str, Any]) -> dict[str, Any]:
        sample_id = fields.get("sample_id")
        if sample_id is None:
            raise DatasetFormatError("Reader result is missing required field 'sample_id'")
        sample = new_sample(
            self.dataset_name,
            self.split,
            str(sample_id),
            str(fields.get("source", self.reader.source_type)),
        )
        sample["meta"].update(
            scene_id=fields.get("scene_id"),
            timestamp=fields.get("timestamp"),
            prev_token=str(fields.get("prev_token") or ""),
            next_token=str(fields.get("next_token") or ""),
            scenario_id=fields.get("scenario_id"),
            coordinate_system=fields.get("coordinate_system"),
        )
        sample["sensors"].update(
            images=fields.get("images"),
            camera_names=fields.get("camera_names"),
            camera_id=fields.get("camera_id"),
            lidar=fields.get("lidar"),
            projection=fields.get("projection"),
            calibration=fields.get("calibration"),
            image_size=fields.get("image_size"),
        )
        sample["ego"].update(
            status=fields.get("ego_status"),
            pose=fields.get("ego_pose"),
            history=fields.get("ego_history"),
        )
        sample["navigation"].update(
            command=fields.get("navigation_command"),
            route=fields.get("navigation_route"),
            target_point=fields.get("target_point"),
        )
        sample["features"].update(
            uniad=fields.get("uniad_feature"),
            navsim=fields.get("navsim_feature"),
        )
        return sample


def new_sample(dataset: str, split: str, sample_id: str, source: str) -> dict[str, Any]:
    return {
        "meta": {
            "dataset": str(dataset),
            "split": str(split),
            "scene_id": None,
            "sample_id": str(sample_id),
            "timestamp": None,
            "prev_token": "",
            "next_token": "",
            "source": str(source),
            "scenario_id": None,
            "coordinate_system": None,
        },
        "sensors": {
            "images": None,
            "camera_names": None,
            "camera_id": None,
            "lidar": None,
            "projection": None,
            "calibration": None,
            "image_size": None,
        },
        "ego": {"status": None, "pose": None, "history": None},
        "navigation": {"command": None, "route": None, "target_point": None},
        "features": {"uniad": None, "navsim": None},
        "targets": {},
    }


def validate_sample(sample: dict[str, Any]) -> None:
    sections = {"meta", "sensors", "ego", "navigation", "features", "targets"}
    if not isinstance(sample, dict):
        raise DatasetFormatError(f"Dataset sample must be a dict, got {type(sample).__name__}")
    if set(sample) != sections:
        unexpected = sorted(set(sample) - sections)
        missing = sorted(sections - set(sample))
        raise DatasetFormatError(
            f"Invalid Dataset sample sections; unexpected={unexpected}, missing={missing}"
        )
    for section in sections:
        if not isinstance(sample[section], dict):
            raise DatasetFormatError(f"Dataset sample section {section!r} must be a dict")
    for field in ("dataset", "split", "sample_id", "source"):
        if not sample["meta"].get(field):
            raise DatasetFormatError(f"Dataset sample meta.{field} is required")
