"""Lazy model discovery and legacy trainer compatibility."""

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
    if spec is None:
        raise ModelConfigError(
            f"Unknown legacy model {name!r}; available models: {list(available_models())}"
        )
    return _load_symbol(spec)


def build_trainer(config: Any, **kwargs: Any):
    return trainer_class(require_model_name(config))(config, **kwargs)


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
