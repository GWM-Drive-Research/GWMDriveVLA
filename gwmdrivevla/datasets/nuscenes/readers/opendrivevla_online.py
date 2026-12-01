# Modified for GWMDriveVLA: package integration and release scope.
"""Official online UniAD input construction for OpenDriveVLA nuScenes runs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from ...errors import (
    DatasetConfigError,
    DatasetFormatError,
    MissingDataError,
    MissingDependencyError,
)


_REQUIRED_NATIVE_KEYS = frozenset(
    {
        "img",
        "img_metas",
        "l2g_r_mat",
        "l2g_t",
        "timestamp",
        "gt_lane_labels",
        "gt_lane_masks",
        "sdc_planning",
        "sdc_planning_mask",
        "command",
    }
)
_ONLINE_RECIPES = {
    "uniad_stage1_track_map": (
        "projects/configs/stage1_track_map/base_track_map.py"
    )
}


def resolve_online_recipe(config: Mapping[str, Any]) -> Path:
    """Resolve the immutable official UniAD source graph by stable name."""

    if "ONLINE_CONFIG_FILE" in config:
        raise DatasetConfigError(
            "OpenDriveVLA SOURCE.ONLINE_CONFIG_FILE is no longer supported; "
            "select SOURCE.RECIPE instead"
        )
    name = str(config.get("RECIPE", "")).lower()
    relative = _ONLINE_RECIPES.get(name)
    if relative is None:
        raise DatasetConfigError(
            f"Unknown OpenDriveVLA SOURCE.RECIPE {name!r}; "
            f"choose one of {sorted(_ONLINE_RECIPES)}"
        )
    path = (
        Path(__file__).resolve().parents[3]
        / "models"
        / "opendrivevla"
        / relative
    )
    if not path.is_file():
        raise MissingDataError(
            f"OpenDriveVLA bundled source recipe does not exist: {path}"
        )
    return path


class OpenDriveVLANuScenesOnlineSource:
    """Build the official model-ready UniAD mapping for one nuScenes token."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        dataset: Any | None = None,
        to_tensor: Callable[[Any], Any] | None = None,
        collate_native: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        self.config = dict(config)
        if dataset is None or to_tensor is None or collate_native is None:
            dataset, to_tensor, collate_native = _build_official_runtime(self.config)
        self.dataset = dataset
        self.to_tensor = to_tensor
        self.collate_native = collate_native
        self.index_by_sample_id = self._index_samples()

    def _index_samples(self) -> dict[str, int]:
        values = getattr(self.dataset, "data_infos", None)
        if not isinstance(values, (list, tuple)):
            raise DatasetFormatError(
                "OpenDriveVLA online dataset must expose ordered data_infos"
            )
        result: dict[str, int] = {}
        for index, info in enumerate(values):
            if not isinstance(info, Mapping) or info.get("token") is None:
                raise DatasetFormatError(
                    f"OpenDriveVLA online data_infos[{index}] has no token"
                )
            token = str(info["token"])
            if token in result:
                raise DatasetFormatError(
                    f"OpenDriveVLA online data_infos contains duplicate token {token!r}"
                )
            result[token] = index
        return result

    def get(self, sample_id: str) -> Mapping[str, Any]:
        token = str(sample_id)
        index = self.index_by_sample_id.get(token)
        if index is None:
            raise MissingDataError(
                f"OpenDriveVLA online dataset has no sample token {token!r}"
            )
        input_dict = self.dataset.get_data_info(index)
        if not isinstance(input_dict, Mapping):
            raise DatasetFormatError(
                f"OpenDriveVLA official get_data_info returned no mapping for {token!r}"
            )
        self.dataset.pre_pipeline(input_dict)
        example = self.dataset.pipeline(input_dict)
        if not isinstance(example, Mapping):
            raise DatasetFormatError(
                f"OpenDriveVLA official test pipeline returned no mapping for {token!r}"
            )

        native: dict[str, Any] = {}
        for key, value in example.items():
            if "l2g" not in key:
                native[key] = value
                continue
            if not isinstance(value, (list, tuple)) or not value:
                raise DatasetFormatError(
                    f"OpenDriveVLA official field {key!r} must contain one test augmentation"
                )
            selected = value[0]
            if isinstance(selected, np.float32):
                selected = float(selected)
            native[key] = self.to_tensor(selected)

        _remove_box_type_metadata(native, token)
        native = dict(self.collate_native(native))
        missing = sorted(_REQUIRED_NATIVE_KEYS - set(native))
        if missing:
            raise DatasetFormatError(
                f"OpenDriveVLA online UniAD input for {token!r} misses {missing}"
            )
        return native


def _remove_box_type_metadata(native: Mapping[str, Any], token: str) -> None:
    values = native.get("img_metas")
    if not isinstance(values, (list, tuple)) or not values:
        raise DatasetFormatError(
            f"OpenDriveVLA online img_metas is malformed for {token!r}"
        )
    container = values[0]
    metadata = getattr(container, "_data", None)
    if not isinstance(metadata, Mapping):
        raise DatasetFormatError(
            f"OpenDriveVLA online img_metas has no DataContainer mapping for {token!r}"
        )
    metadata.pop("box_type_3d", None)


def _build_official_runtime(config: Mapping[str, Any]):
    try:
        runtime = import_module("gwmdrivevla.models.opendrivevla.official_runtime")
        runtime.activate_official_packages()

        from mmcv.parallel import DataContainer, collate
        from mmdet.datasets.pipelines import to_tensor
        from mmengine import Config

        import_module("projects.mmdet3d_plugin.datasets.pipelines")
        dataset_module = import_module(
            "projects.mmdet3d_plugin.datasets.nuscenes_e2e_dataset"
        )
    except (ImportError, ModuleNotFoundError, RuntimeError) as exc:
        raise MissingDependencyError(
            "OpenDriveVLA online nuScenes mode requires the bundled MMDetection3D "
            "stack and the OpenDriveVLA environment"
        ) from exc

    config_path = resolve_online_recipe(config)

    root_value = config.get("ROOT")
    annotation_value = config.get("ANN_FILE") or config.get("PATH")
    if not root_value or not annotation_value:
        raise DatasetConfigError(
            "OpenDriveVLA online mode requires ROOT and SOURCE.ANN_FILE"
        )
    root = Path(str(root_value)).expanduser()
    annotation = Path(str(annotation_value)).expanduser()
    if not root.is_dir():
        raise MissingDataError(f"OpenDriveVLA nuScenes root does not exist: {root}")
    if not annotation.is_file():
        raise MissingDataError(
            f"OpenDriveVLA temporal annotation does not exist: {annotation}"
        )

    official = Config.fromfile(str(config_path))
    dataset_config = dict(official.data.test)
    dataset_config.pop("type", None)
    dataset_config["data_root"] = root.as_posix()
    dataset_config["ann_file"] = annotation.as_posix()
    dataset_config["file_client_args"] = {"backend": "disk"}
    pipeline = [dict(step) for step in dataset_config["pipeline"]]
    if pipeline:
        pipeline[0]["img_root"] = root.as_posix()
        pipeline[0]["file_client_args"] = {"backend": "disk"}
    dataset_config["pipeline"] = pipeline

    dataset = dataset_module.NuScenesE2EDataset(**dataset_config)
    _normalize_sensor_paths(dataset, root)

    def collate_native(value: Mapping[str, Any]) -> Mapping[str, Any]:
        result = _remove_data_containers(collate([dict(value)]), DataContainer)
        # Match DataCollatorForLLaVANuScenesDataset._test_call exactly.
        result["img_metas"] = result["img_metas"][0]
        result["img"] = result["img"][0]
        return result

    return dataset, to_tensor, collate_native


def _remove_data_containers(value: Any, data_container_type: type) -> Any:
    if isinstance(value, data_container_type):
        return _remove_data_containers(value.data, data_container_type)
    if isinstance(value, Mapping):
        return {
            key: _remove_data_containers(item, data_container_type)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_remove_data_containers(item, data_container_type) for item in value]
    if isinstance(value, tuple):
        return tuple(
            _remove_data_containers(item, data_container_type) for item in value
        )
    return value


def _normalize_sensor_paths(dataset: Any, root: Path) -> None:
    for info in getattr(dataset, "data_infos", ()):
        if not isinstance(info, dict):
            continue
        for key in ("lidar_path", "pts_filename"):
            if info.get(key) is not None:
                info[key] = _resolve_sensor_path(root, info[key])
        cameras = info.get("cams")
        if isinstance(cameras, Mapping):
            for camera in cameras.values():
                if not isinstance(camera, dict):
                    continue
                for key in ("data_path", "img_path", "filename"):
                    if camera.get(key) is not None:
                        camera[key] = _resolve_sensor_path(root, camera[key])


def _resolve_sensor_path(root: Path, value: Any) -> str:
    path = Path(str(value)).expanduser()
    if path.is_absolute() and path.exists():
        return path.as_posix()
    parts = list(path.parts)
    lower = [part.lower() for part in parts]
    for index in range(len(parts) - 2, -1, -1):
        if (
            lower[index : index + 2] == ["data", "nuscenes"]
            and index + 2 < len(parts)
        ):
            return root.joinpath(*parts[index + 2 :]).as_posix()
    for index in range(len(parts) - 1, -1, -1):
        if lower[index] == "nuscenes" and index + 1 < len(parts):
            return root.joinpath(*parts[index + 1 :]).as_posix()
    if lower and lower[0] in {"samples", "sweeps", "maps"}:
        return root.joinpath(*parts).as_posix()
    return path.as_posix() if path.is_absolute() else root.joinpath(path).as_posix()


__all__ = ["OpenDriveVLANuScenesOnlineSource", "resolve_online_recipe"]
