# Modified for GWMDriveVLA: package namespace and integration names.
"""Strict normalization of the preserved native AutoVLA optimizer recipe."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from gwmdrivevla.engine.trainer import BaseTrainer


def _optimizer_values(value: Any) -> tuple[torch.optim.Optimizer, ...]:
    if isinstance(value, torch.optim.Optimizer):
        values = (value,)
    elif isinstance(value, (list, tuple)):
        values = tuple(value)
    else:
        raise TypeError(
            "AutoVLA configure_optimizers must return an optimizer or ordered optimizer list"
        )
    if not values or not all(isinstance(item, torch.optim.Optimizer) for item in values):
        raise TypeError("AutoVLA returned an invalid or empty optimizer list")
    return values


def _scheduler_values(
    value: Any,
    optimizers: tuple[torch.optim.Optimizer, ...],
) -> tuple[Any, ...]:
    if value is None:
        return ()
    items = tuple(value) if isinstance(value, (list, tuple)) else (value,)
    schedulers = []
    for item in items:
        if isinstance(item, Mapping):
            interval = str(item.get("interval", "step")).lower()
            if interval != "step":
                raise ValueError("AutoVLA only supports step-interval schedulers")
            try:
                frequency = int(item.get("frequency", 1))
            except (TypeError, ValueError) as exc:
                raise ValueError("AutoVLA scheduler frequency must be 1") from exc
            if frequency != 1:
                raise ValueError("AutoVLA scheduler frequency must be 1")
            if item.get("monitor") is not None or bool(
                item.get("reduce_on_plateau", False)
            ):
                raise ValueError(
                    "AutoVLA metric-dependent plateau schedulers are unsupported"
                )
            scheduler = item.get("scheduler")
        else:
            scheduler = item
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            raise ValueError(
                "AutoVLA metric-dependent plateau schedulers are unsupported"
            )
        if scheduler is None or not callable(getattr(scheduler, "step", None)):
            raise TypeError("AutoVLA returned an invalid scheduler")
        schedulers.append(scheduler)
    if len(schedulers) != len(optimizers):
        raise ValueError(
            "AutoVLA scheduler count must match the ordered optimizer count"
        )
    for index, (scheduler, optimizer) in enumerate(
        zip(schedulers, optimizers, strict=True)
    ):
        if getattr(scheduler, "optimizer", None) is not optimizer:
            raise ValueError(
                f"AutoVLA scheduler {index} does not reference its matching optimizer"
            )
    return tuple(schedulers)


def _normalize_native_recipe(
    configured: Any,
) -> tuple[tuple[torch.optim.Optimizer, ...], tuple[Any, ...]]:
    scheduler_config = None
    if isinstance(configured, Mapping):
        optimizers = _optimizer_values(configured.get("optimizer"))
        scheduler_config = configured.get("lr_scheduler")
    elif (
        isinstance(configured, tuple)
        and len(configured) == 2
        and isinstance(configured[0], (list, tuple))
    ):
        optimizers = _optimizer_values(configured[0])
        scheduler_config = configured[1]
    else:
        optimizers = _optimizer_values(configured)
    schedulers = _scheduler_values(scheduler_config, optimizers)
    return optimizers, schedulers


class AutoVLATrainer(BaseTrainer):
    """Retain only native optimizer and scheduler policy."""

    def build_optimizer(self):
        native = getattr(self.model, "native_module", None)
        configure = getattr(native, "configure_optimizers", None)
        if not callable(configure):
            raise RuntimeError(
                "AutoVLA training requires the native configure_optimizers recipe"
            )
        if getattr(self, "_autovla_recipe_consumed", False):
            raise RuntimeError("AutoVLA native configure_optimizers was already called")
        self._autovla_recipe_consumed = True
        optimizers, schedulers = _normalize_native_recipe(configure())
        self._autovla_schedulers = schedulers
        return optimizers

    def build_scheduler(self):
        return getattr(self, "_autovla_schedulers", ())


Trainer = AutoVLATrainer


__all__ = ["AutoVLATrainer", "Trainer"]
