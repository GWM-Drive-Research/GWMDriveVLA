# Modified for GWMDriveVLA: package namespace and integration names.
"""Compile one public experiment into the preserved AutoVLA native mapping."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from gwmdrivevla.utils.config import ModelConfigError, normalized_config


_REMOVED_FIELDS = ("OFFICIAL_CONFIG_FILE", "OFFICIAL_CONFIG", "WORKING_DIRECTORY")
_MODEL_PATH_FIELDS = (
    "PRETRAINED_MODEL_PATH",
    "SFT_MODEL_PATH",
    "CODEBOOK_CACHE_PATH",
)


def _lower(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key).lower(): _lower(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_lower(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_lower(item) for item in value)
    return deepcopy(value)


def _asset_path(value: Any, asset_root: Path) -> str:
    path = Path(str(value)).expanduser()
    return str(path.resolve() if path.is_absolute() else (asset_root / path).resolve())


def _copy_if_present(
    target: dict[str, Any],
    source: Mapping[str, Any],
    source_name: str,
    target_name: str,
) -> None:
    if source_name in source:
        target[target_name] = deepcopy(source[source_name])


def compile_autovla_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return the lowercase mapping consumed by native AutoVLA classes.

    Model-specific values remain explicit under ``MODEL.CONFIG``. Common
    experiment sections are projected into the legacy mapping only because the
    preserved upstream Lightning modules still read those names.
    """

    value = normalized_config(config)
    model = value.get("MODEL")
    if not isinstance(model, Mapping):
        raise ModelConfigError("AutoVLA requires MODEL configuration")
    removed = [name for name in _REMOVED_FIELDS if name in model]
    if removed:
        raise ModelConfigError(
            "AutoVLA no longer accepts "
            + ", ".join(f"MODEL.{name}" for name in removed)
            + "; put effective values under MODEL.CONFIG"
        )
    asset_root_value = model.get("ASSET_ROOT")
    if not asset_root_value:
        raise ModelConfigError("AutoVLA requires MODEL.ASSET_ROOT")
    asset_root = Path(str(asset_root_value)).expanduser().resolve()
    if not asset_root.is_dir():
        raise ModelConfigError(f"AutoVLA asset root does not exist: {asset_root}")
    public = model.get("CONFIG")
    if not isinstance(public, Mapping):
        raise ModelConfigError("AutoVLA requires a mapping under MODEL.CONFIG")
    compiled = _lower(public)
    native_model = compiled.get("model")
    inference = compiled.get("inference")
    if not isinstance(native_model, dict):
        raise ModelConfigError("AutoVLA MODEL.CONFIG.MODEL must be a mapping")
    if not isinstance(inference, dict):
        raise ModelConfigError("AutoVLA MODEL.CONFIG.INFERENCE must be a mapping")
    for public_name in _MODEL_PATH_FIELDS:
        native_name = public_name.lower()
        path_value = native_model.get(native_name)
        if path_value:
            native_model[native_name] = _asset_path(path_value, asset_root)

    training = compiled.setdefault("training", {})
    if not isinstance(training, dict):
        raise ModelConfigError("AutoVLA MODEL.CONFIG.TRAINING must be a mapping")
    loader = value.get("DATALOADER", {})
    optimization = value.get("OPTIMIZATION", {})
    trainer = value.get("TRAINER", {})
    for section, name in (
        (loader, "DATALOADER"),
        (optimization, "OPTIMIZATION"),
        (trainer, "TRAINER"),
    ):
        if not isinstance(section, Mapping):
            raise ModelConfigError(f"AutoVLA {name} must be a mapping")
    _copy_if_present(training, loader, "BATCH_SIZE", "batch_size")
    _copy_if_present(training, loader, "NUM_WORKERS", "num_workers")
    _copy_if_present(training, optimization, "LR", "learning_rate")
    _copy_if_present(training, optimization, "WEIGHT_DECAY", "weight_decay")
    _copy_if_present(training, trainer, "EPOCHS", "epochs")
    _copy_if_present(
        training,
        trainer,
        "GRADIENT_ACCUMULATION_STEPS",
        "accumulate_grad_batches",
    )

    data = value.get("DATA", {})
    if data:
        if not isinstance(data, Mapping):
            raise ModelConfigError("AutoVLA DATA must be a mapping")
        source = data.get("SOURCE", {})
        assets = data.get("ASSETS", {})
        if not isinstance(source, Mapping) or not isinstance(assets, Mapping):
            raise ModelConfigError("AutoVLA DATA.SOURCE and DATA.ASSETS must be mappings")
        native_data = compiled.setdefault("data", {})
        if not isinstance(native_data, dict):
            raise ModelConfigError("AutoVLA MODEL.CONFIG.DATA must be a mapping")
        native_train = native_data.setdefault("train", {})
        native_val = native_data.setdefault("val", {})
        if not isinstance(native_train, dict) or not isinstance(native_val, dict):
            raise ModelConfigError("AutoVLA native train/val data entries must be mappings")
        _copy_if_present(native_train, source, "PATH", "json_dataset_path")
        _copy_if_present(native_train, source, "SENSOR_ROOT", "sensor_data_path")
        _copy_if_present(
            native_train, assets, "TRAIN_METRIC_CACHE", "metric_cache_path"
        )
        _copy_if_present(native_val, assets, "VAL_METRIC_CACHE", "metric_cache_path")
        if not native_train:
            native_data.pop("train")
        if not native_val:
            native_data.pop("val")
        if not native_data:
            compiled.pop("data")

    return compiled


__all__ = ["compile_autovla_config"]
