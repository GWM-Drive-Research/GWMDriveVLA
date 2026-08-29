"""Lazy model discovery with legacy-first trainer compatibility."""

from __future__ import annotations

from typing import Any

from cwmdrivevla.utils.config import (
    ModelConfigError,
    canonical_model_name,
    require_model_name,
)

from .discovery import (
    ModelComponents,
    _load_symbol,
    available_models,
    register_model,
    resolve_model_components,
)


LEGACY_TRAINER_SPECS = {
    "autovla": "cwmdrivevla.models.autovla.trainer:AutoVLATrainer",
    "drivemoe": "cwmdrivevla.models.drivemoe.trainer:DriveMoETrainer",
    "opendrivevla": "cwmdrivevla.models.opendrivevla.trainer:OpenDriveVLATrainer",
    "unidrivevla": "cwmdrivevla.models.unidrivevla.trainer:UniDriveVLATrainer",
}
TRAINER_SPECS = LEGACY_TRAINER_SPECS


def trainer_class(name: Any):
    canonical = canonical_model_name(name)
    spec = LEGACY_TRAINER_SPECS.get(canonical)
    if spec is not None:
        return _load_symbol(spec)
    return resolve_model_components(canonical).trainer_class


def build_trainer(config: Any, **kwargs: Any):
    name = require_model_name(config)
    spec = LEGACY_TRAINER_SPECS.get(name)
    if spec is not None:
        return _load_symbol(spec)(config, **kwargs)

    components = resolve_model_components(name)
    return components.trainer_class(
        config,
        model_class=components.model_class,
        processor_class=components.processor_class,
        **kwargs,
    )


__all__ = [
    "LEGACY_TRAINER_SPECS",
    "ModelComponents",
    "ModelConfigError",
    "TRAINER_SPECS",
    "_load_symbol",
    "available_models",
    "build_trainer",
    "register_model",
    "resolve_model_components",
    "trainer_class",
]
