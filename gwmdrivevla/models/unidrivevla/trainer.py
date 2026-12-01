# Modified for GWMDriveVLA: package namespace and integration names.
"""UniDriveVLA optimizer and scheduler policy for the common lifecycle."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math
import random
from typing import Any

import numpy as np
import torch

from gwmdrivevla.engine import BaseTrainer
from gwmdrivevla.utils.config import ModelConfigError

from .training_policy import IterationEMA


def _value(mapping: Any, name: str, default: Any = None) -> Any:
    if mapping is None:
        return default
    if isinstance(mapping, Mapping):
        return mapping.get(name, default)
    getter = getattr(mapping, "get", None)
    if callable(getter):
        return getter(name, default)
    return getattr(mapping, name, default)


def _official_config(trainer: BaseTrainer) -> Any:
    official = getattr(trainer.model, "official_config", None)
    if official is None:
        raise ModelConfigError("UniDriveVLA requires its official MMCV config")
    return official


def _mmcv_lr_multiplier(
    iteration: int,
    *,
    maximum: int,
    warmup_iters: int,
    warmup_ratio: float,
    minimum_ratio: float,
) -> float:
    progress = float(iteration) / maximum
    regular = minimum_ratio + (1.0 - minimum_ratio) * (
        1.0 + math.cos(math.pi * progress)
    ) / 2.0
    if iteration < warmup_iters:
        warmup = warmup_ratio + (1.0 - warmup_ratio) * iteration / warmup_iters
        return regular * warmup
    return regular


class _IterationLambdaLR(torch.optim.lr_scheduler.LambdaLR):
    """A runner-iteration clock, independent of optimizer accumulation.

    LambdaLR state remains compatible; unlike an optimizer-update scheduler,
    advancing before the first optimizer update is intentional here.
    """

    def step(self, epoch=None):
        self.last_epoch = self.last_epoch + 1 if epoch is None else int(epoch)
        self._step_count = getattr(self, "_step_count", 0) + 1
        rates = [base * function(self.last_epoch) for base, function in zip(self.base_lrs, self.lr_lambdas)]
        for group, rate in zip(self.optimizer.param_groups, rates):
            group["lr"] = rate
        self._last_lr = rates


def build_mmcv_iter_scheduler(
    optimizer: torch.optim.Optimizer,
    lr_config: Any,
    runner_config: Any,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Adapt pinned MMCV's iterative cosine/linear-warmup policy."""

    runner_type = str(_value(runner_config, "type", "IterBasedRunner"))
    if runner_type != "IterBasedRunner":
        raise ModelConfigError("UniDriveVLA requires an IterBasedRunner")
    if bool(_value(lr_config, "by_epoch", False)):
        raise ModelConfigError("UniDriveVLA LR policy requires by_epoch=False")
    if bool(_value(lr_config, "warmup_by_epoch", False)):
        raise ModelConfigError(
            "UniDriveVLA LR policy does not support warmup_by_epoch=True"
        )
    if str(_value(lr_config, "policy", "")).lower() != "cosineannealing":
        raise ModelConfigError("UniDriveVLA requires the CosineAnnealing LR policy")
    if str(_value(lr_config, "warmup", "")).lower() != "linear":
        raise ModelConfigError("UniDriveVLA requires linear warmup")

    maximum = int(_value(runner_config, "max_iters", 0))
    warmup_iters = int(_value(lr_config, "warmup_iters", 0))
    warmup_ratio = float(_value(lr_config, "warmup_ratio", 0.1))
    if maximum <= 0:
        raise ModelConfigError("UniDriveVLA runner max_iters must be positive")
    if warmup_iters <= 0:
        raise ModelConfigError("UniDriveVLA warmup_iters must be positive")
    if not 0.0 < warmup_ratio <= 1.0:
        raise ModelConfigError("UniDriveVLA warmup_ratio must be in (0, 1]")

    minimum = _value(lr_config, "min_lr")
    minimum_ratio = _value(lr_config, "min_lr_ratio")
    if (minimum is None) == (minimum_ratio is None):
        raise ModelConfigError(
            "UniDriveVLA requires exactly one of min_lr or min_lr_ratio"
        )

    if minimum_ratio is not None:
        ratios = [float(minimum_ratio)] * len(optimizer.param_groups)
    else:
        absolute = float(minimum)
        ratios = []
        for group in optimizer.param_groups:
            base_lr = float(group["lr"])
            if base_lr == 0.0 and absolute != 0.0:
                raise ModelConfigError(
                    "UniDriveVLA nonzero min_lr cannot be adapted for a "
                    "zero-LR group"
                )
            ratios.append(0.0 if base_lr == 0.0 else absolute / base_lr)

    functions = [
        (
            lambda iteration, ratio=ratio: _mmcv_lr_multiplier(
                iteration,
                maximum=maximum,
                warmup_iters=warmup_iters,
                warmup_ratio=warmup_ratio,
                minimum_ratio=ratio,
            )
        )
        for ratio in ratios
    ]
    return _IterationLambdaLR(optimizer, functions)


class UniDriveVLATrainer(BaseTrainer):
    """Use the common lifecycle with the official UniDriveVLA policy hooks."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._ema = None
        if self.eval_only:
            return
        hooks = _value(_official_config(self), "custom_hooks", ()) or ()
        for hook in hooks:
            if _value(hook, "type") == "EMAHook":
                if self._ema is not None:
                    raise ModelConfigError("UniDriveVLA permits only one EMAHook")
                self._ema = IterationEMA(self.model.native_model, hook)

    def before_backward(self, result, micro_step):
        if self._ema is not None:
            self._ema.update(micro_step - 1)

    def _prediction_pass(self, *, collect_ground_truth: bool):
        seed = self.model_config.get("INFERENCE_SEED")
        if seed is not None:
            # The released nuScenes flow head uses the global RNG. Match v1:
            # seed once after model construction, before iterating the loader.
            random.seed(int(seed))
            np.random.seed(int(seed))
            torch.manual_seed(int(seed))
            torch.cuda.manual_seed_all(int(seed))
        return super()._prediction_pass(collect_ground_truth=collect_ground_truth)

    def build_optimizer(self) -> torch.optim.Optimizer:
        official = _official_config(self)
        optimizer_config = _value(official, "optimizer")
        if optimizer_config is None:
            raise ModelConfigError("UniDriveVLA official config has no optimizer")
        native_model = getattr(self.model, "native_model", None)
        if not isinstance(native_model, torch.nn.Module):
            raise ModelConfigError("UniDriveVLA model has no native nn.Module")
        try:
            from mmcv.runner import build_optimizer
        except (ImportError, AttributeError) as exc:
            raise ModelConfigError(
                "UniDriveVLA requires MMCV runner build_optimizer"
            ) from exc
        return build_optimizer(native_model, deepcopy(optimizer_config))

    def build_scheduler(self) -> torch.optim.lr_scheduler.LambdaLR:
        official = _official_config(self)
        lr_config = _value(official, "lr_config")
        runner_config = _value(official, "runner")
        if lr_config is None or runner_config is None:
            raise ModelConfigError(
                "UniDriveVLA official config requires lr_config and runner"
            )
        return build_mmcv_iter_scheduler(
            self.optimizer,
            lr_config,
            runner_config,
        )


Trainer = UniDriveVLATrainer


__all__ = ["Trainer", "UniDriveVLATrainer", "build_mmcv_iter_scheduler"]
