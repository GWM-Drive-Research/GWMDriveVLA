"""Convention-based, lazy discovery for model integration entries."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from typing import Any

from cwmdrivevla.engine import BaseProcessor, Trainer
from cwmdrivevla.utils.config import ModelConfigError, canonical_model_name

from .base import BaseModel


CONVENTION_PACKAGE = "cwmdrivevla.models"
REGISTERED_MODEL_SPECS: dict[str, tuple[str, str | None, str | None]] = {}


@dataclass(frozen=True)
class ModelComponents:
    """Resolved classes needed to construct a model integration."""

    model_class: type[BaseModel]
    processor_class: type[BaseProcessor]
    trainer_class: type[Trainer]


def _load_symbol(spec: str) -> Any:
    """Load an object from a ``package.module:Symbol`` import specification."""

    module_name, separator, symbol_name = spec.partition(":")
    if not separator or not module_name or not symbol_name or ":" in symbol_name:
        raise ModelConfigError(f"Invalid registry import string: {spec!r}")
    return getattr(import_module(module_name), symbol_name)


def register_model(
    name: Any,
    *,
    model: str,
    processor: str | None = None,
    trainer: str | None = None,
) -> None:
    """Register an external model through lazy string import specifications."""

    canonical = canonical_model_name(name)
    if canonical in REGISTERED_MODEL_SPECS:
        raise ModelConfigError(f"Model {canonical!r} is already registered")
    for label, spec in (("model", model), ("processor", processor), ("trainer", trainer)):
        if spec is not None and not isinstance(spec, str):
            raise ModelConfigError(f"Registered {label} spec must be a string")
    if not isinstance(model, str):
        raise ModelConfigError("Registered model spec must be a string")
    REGISTERED_MODEL_SPECS[canonical] = (model, processor, trainer)


def _load_optional_symbol(
    module_name: str,
    symbol_name: str,
    default: type[Any],
) -> type[Any]:
    """Load an optional module only when its source file exists."""

    if find_spec(module_name) is None:
        return default
    try:
        return getattr(import_module(module_name), symbol_name)
    except Exception as exc:
        raise ModelConfigError(
            f"Cannot import optional {module_name!r} for model discovery"
        ) from exc


def _validate_components(
    name: str,
    model_class: Any,
    processor_class: Any,
    trainer_class: Any,
) -> ModelComponents:
    if not isinstance(model_class, type) or not issubclass(model_class, BaseModel):
        raise ModelConfigError(
            f"Model {name!r} must export a BaseModel subclass named Model"
        )
    if not isinstance(processor_class, type) or not issubclass(processor_class, BaseProcessor):
        raise ModelConfigError(
            f"Model {name!r} processor must be a BaseProcessor subclass"
        )
    if not isinstance(trainer_class, type) or not issubclass(trainer_class, Trainer):
        raise ModelConfigError(f"Model {name!r} trainer must be a Trainer subclass")
    return ModelComponents(model_class, processor_class, trainer_class)


def _resolve_registered_components(name: str) -> ModelComponents:
    model_spec, processor_spec, trainer_spec = REGISTERED_MODEL_SPECS[name]
    try:
        model_class = _load_symbol(model_spec)
        processor_class = _load_symbol(processor_spec) if processor_spec else BaseProcessor
        trainer_class = _load_symbol(trainer_spec) if trainer_spec else Trainer
    except Exception as exc:
        raise ModelConfigError(f"Cannot resolve registered model {name!r}") from exc
    return _validate_components(name, model_class, processor_class, trainer_class)


def _resolve_convention_components(name: str) -> ModelComponents:
    package = f"{CONVENTION_PACKAGE}.{name}"
    entry_module = f"{package}.{name}"
    try:
        model_class = _load_symbol(f"{entry_module}:Model")
    except Exception as exc:
        raise ModelConfigError(
            f"Cannot resolve model {name!r}; expected {entry_module}.Model"
        ) from exc
    processor_class = _load_optional_symbol(f"{package}.processor", "Processor", BaseProcessor)
    trainer_class = _load_optional_symbol(f"{package}.trainer", "Trainer", Trainer)
    return _validate_components(name, model_class, processor_class, trainer_class)


def resolve_model_components(name: Any) -> ModelComponents:
    """Resolve one model without importing any unrelated model stack."""

    canonical = canonical_model_name(name)
    if canonical in REGISTERED_MODEL_SPECS:
        return _resolve_registered_components(canonical)
    return _resolve_convention_components(canonical)


def available_models() -> tuple[str, ...]:
    """Return registered models and discoverable convention package names."""

    try:
        package = import_module(CONVENTION_PACKAGE)
        package_paths = getattr(package, "__path__", ())
    except Exception:
        package_paths = ()
    discovered = {
        child.name
        for path in package_paths
        for child in __import__("pkgutil").iter_modules([path])
        if child.ispkg and canonical_model_name(child.name) == child.name
    }
    return tuple(sorted(discovered | set(REGISTERED_MODEL_SPECS)))


__all__ = [
    "ModelComponents",
    "REGISTERED_MODEL_SPECS",
    "_load_symbol",
    "available_models",
    "register_model",
    "resolve_model_components",
]
