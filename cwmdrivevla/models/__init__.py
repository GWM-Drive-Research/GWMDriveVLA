"""Lazy registry for the four model-specific trainers."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from cwmdrivevla.utils.config import (
    ModelConfigError,
    canonical_model_name,
    require_model_name,
)


TRAINER_SPECS = {
    "autovla": "cwmdrivevla.models.autovla.trainer:AutoVLATrainer",
    "drivemoe": "cwmdrivevla.models.drivemoe.trainer:DriveMoETrainer",
    "opendrivevla": "cwmdrivevla.models.opendrivevla.trainer:OpenDriveVLATrainer",
    "unidrivevla": "cwmdrivevla.models.unidrivevla.trainer:UniDriveVLATrainer",
}


def available_models() -> tuple[str, ...]:
    return tuple(TRAINER_SPECS)


def _load_symbol(spec: str):
    module_name, separator, symbol_name = spec.partition(":")
    if not separator:
        raise RuntimeError(f"Invalid registry import string: {spec!r}")
    return getattr(import_module(module_name), symbol_name)


def trainer_class(name: Any):
    canonical = canonical_model_name(name)
    spec = TRAINER_SPECS.get(canonical)
    if spec is None:
        raise ModelConfigError(
            f"Unknown model {name!r}; available models: {list(available_models())}"
        )
    return _load_symbol(spec)


def build_trainer(config: Any, **kwargs: Any):
    return trainer_class(require_model_name(config))(config, **kwargs)


__all__ = [
    "ModelConfigError",
    "TRAINER_SPECS",
    "available_models",
    "build_trainer",
    "trainer_class",
]
