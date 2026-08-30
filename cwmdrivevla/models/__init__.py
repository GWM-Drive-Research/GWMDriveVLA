"""Lazy convention-based model discovery."""

from __future__ import annotations

from typing import Any

from cwmdrivevla.utils.config import (
    ModelConfigError,
    require_model_name,
)

from .discovery import (
    ModelComponents,
    _load_symbol,
    available_models,
    register_model,
    resolve_model_components,
)

def trainer_class(name: Any):
    return resolve_model_components(name).trainer_class


def build_trainer(config: Any, **kwargs: Any):
    name = require_model_name(config)
    components = resolve_model_components(name)
    return components.trainer_class(
        config,
        model_class=components.model_class,
        processor_class=components.processor_class,
        **kwargs,
    )


__all__ = [
    "ModelComponents",
    "ModelConfigError",
    "_load_symbol",
    "available_models",
    "build_trainer",
    "register_model",
    "resolve_model_components",
    "trainer_class",
]
