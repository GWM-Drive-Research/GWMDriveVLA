# Modified for GWMDriveVLA: package namespace and integration names.
"""Lazy convention-based model discovery."""

from __future__ import annotations

from typing import Any

from gwmdrivevla.utils.config import (
    ModelConfigError,
    model_config,
    normalized_config,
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


def build_model(
    config: Any,
    *,
    device: Any = None,
    distributed: Any = None,
):
    """Build one integrated model without constructing a Trainer lifecycle."""

    import torch

    from gwmdrivevla.engine.distributed import DistributedContext

    normalized = normalized_config(config)
    requested_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if distributed is not None:
        distributed_device = torch.device(distributed.device)
        if device is not None and requested_device != distributed_device:
            raise ValueError(
                f"explicit device {requested_device} conflicts with distributed "
                f"device {distributed_device}"
            )
        runtime = distributed
        requested_device = distributed_device
    else:
        runtime = DistributedContext(False, 0, 1, 0, requested_device, None)

    components = resolve_model_components(require_model_name(normalized))
    factory = getattr(components.model_class, "from_config", None)
    if not callable(factory):
        raise TypeError(f"{components.model_class.__name__}.from_config must be callable")
    model = factory(normalized, device=requested_device, distributed=runtime)
    if not isinstance(model, torch.nn.Module):
        raise TypeError(
            f"{components.model_class.__name__}.from_config must return torch.nn.Module, "
            f"got {type(model).__name__}"
        )
    trainer_config = normalized.get("TRAINER", {})
    if not isinstance(trainer_config, dict):
        raise TypeError("TRAINER configuration must be a mapping")
    if bool(trainer_config.get("MOVE_MODEL_TO_DEVICE", True)):
        model.to(requested_device)
    return model


def build_processor(config: Any, *, model: Any):
    """Build the processor paired with an already constructed integrated model."""

    from gwmdrivevla.engine.processor import BaseProcessor

    normalized = normalized_config(config)
    components = resolve_model_components(require_model_name(normalized))
    processor_class = components.processor_class
    if not isinstance(processor_class, type) or not issubclass(
        processor_class, BaseProcessor
    ):
        raise TypeError("processor_class must be a BaseProcessor subclass")
    factory = getattr(processor_class, "from_model", None)
    base_factory = getattr(BaseProcessor, "from_model")
    factory_function = getattr(factory, "__func__", factory)
    base_function = getattr(base_factory, "__func__", base_factory)
    if callable(factory) and factory_function is not base_function:
        processor = factory(normalized, model)
    else:
        processor = processor_class(model_config(normalized))
    if not isinstance(processor, BaseProcessor):
        raise TypeError(
            f"{processor_class.__name__} factory must return BaseProcessor, "
            f"got {type(processor).__name__}"
        )
    return processor


__all__ = [
    "ModelComponents",
    "ModelConfigError",
    "_load_symbol",
    "available_models",
    "build_model",
    "build_processor",
    "build_trainer",
    "register_model",
    "resolve_model_components",
    "trainer_class",
]
