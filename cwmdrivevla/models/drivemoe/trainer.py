"""DriveMoE's official conditional optimizer and scheduler policy."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from cwmdrivevla.engine import Trainer as BaseTrainer
from cwmdrivevla.engine.optim import CosineAnnealingWarmupRestarts
from cwmdrivevla.utils.config import ModelConfigError, normalized_config


def _value(mapping: Any, name: str, default: Any = None) -> Any:
    if mapping is None:
        return default
    if isinstance(mapping, Mapping):
        return mapping.get(name, default)
    getter = getattr(mapping, "get", None)
    if callable(getter):
        return getter(name, default)
    return getattr(mapping, name, default)


def _setting(trainer: BaseTrainer, framework_name: str, default: Any) -> Any:
    model_config = getattr(trainer, "model_config", {})
    if framework_name in model_config:
        return model_config[framework_name]
    official = getattr(
        getattr(trainer, "model", None),
        "official_config",
        getattr(trainer, "official_config", None),
    )
    return _value(official, framework_name.lower(), default)


def _identities(parameters: Any) -> tuple[int, ...]:
    return tuple(id(parameter) for parameter in parameters)


class DriveMoETrainer(BaseTrainer):
    """Retain DriveMoE's optimizer policy and optional reproducible inference."""

    def __init__(self, config, *, train_loader=None, **kwargs):
        self._drivemoe_train_loader = train_loader
        super().__init__(config, train_loader=train_loader, **kwargs)

    def _trainer_defaults(self, model: torch.nn.Module) -> dict[str, Any]:
        getter = getattr(model, "get_trainer_defaults", None)
        if not callable(getter):
            return {}
        loader = self._drivemoe_train_loader
        per_device_batch_size = getattr(loader, "batch_size", None)
        if per_device_batch_size is None and loader is not None:
            per_device_batch_size = getattr(
                getattr(loader, "batch_sampler", None), "batch_size", None
            )
        target = _value(getattr(model, "official_config", None), "global_batch_size")
        if target is not None and per_device_batch_size is None:
            raise ModelConfigError(
                "DriveMoE target global batch derivation requires the training "
                "loader to expose its actual per-device batch size"
            )
        if target is None:
            defaults = getter()
        else:
            defaults = getter(
                world_size=self.distributed.world_size,
                per_device_batch_size=per_device_batch_size,
            )
        if not isinstance(defaults, Mapping):
            raise TypeError(
                f"{type(model).__name__} trainer defaults must be a mapping, "
                f"got {type(defaults).__name__}"
            )
        values = normalized_config(defaults)
        derived = values.get("GRADIENT_ACCUMULATION_STEPS")
        explicit = self._explicit_trainer_config.get(
            "GRADIENT_ACCUMULATION_STEPS"
        )
        if derived is not None and explicit is not None:
            if (
                not isinstance(explicit, int)
                or isinstance(explicit, bool)
                or explicit <= 0
            ):
                raise ModelConfigError(
                    "TRAINER.GRADIENT_ACCUMULATION_STEPS must be a positive integer"
                )
        if derived is not None and explicit is not None and explicit != derived:
            raise ModelConfigError(
                "TRAINER.GRADIENT_ACCUMULATION_STEPS="
                f"{explicit} does not match official DriveMoE value {derived} "
                f"for target global batch {target}, world size "
                f"{self.distributed.world_size}, and per-device batch "
                f"{per_device_batch_size}"
            )
        return values

    def _prediction_pass(self, *, collect_ground_truth: bool):
        seed = self.model_config.get("INFERENCE_SEED")
        if seed is not None:
            from .processor import _tensorflow_for_preprocessing

            tf = _tensorflow_for_preprocessing()
            # Match the v1 parity runs: seed after model construction and once
            # per dataset pass, not per batch or with a rank-dependent offset.
            torch.manual_seed(int(seed))
            torch.cuda.manual_seed_all(int(seed))
            tf.random.set_seed(int(seed))
        return super()._prediction_pass(collect_ground_truth=collect_ground_truth)

    def build_optimizer(self):
        action_parameters = tuple(self.model.action_expert_parameters)
        if not action_parameters:
            raise ModelConfigError("DriveMoE action optimizer requires parameters")
        if len(_identities(action_parameters)) != len(set(_identities(action_parameters))):
            raise ModelConfigError("DriveMoE action parameter identity is duplicated")
        groups = [
            (
                action_parameters,
                float(_setting(self, "ACTION_LR", 5e-5)),
                float(_setting(self, "ACTION_WEIGHT_DECAY", 0.0)),
            )
        ]
        if bool(_setting(self, "TRAIN_VLM", True)):
            vlm_parameters = tuple(self.model.trainable_vlm_parameters)
            if not vlm_parameters:
                raise ModelConfigError("DriveMoE VLM optimizer requires parameters")
            if len(_identities(vlm_parameters)) != len(set(_identities(vlm_parameters))):
                raise ModelConfigError("DriveMoE VLM parameter identity is duplicated")
            if set(_identities(action_parameters)) & set(_identities(vlm_parameters)):
                raise ModelConfigError("DriveMoE action/VLM parameter identity overlap")
            groups.append(
                (
                    vlm_parameters,
                    float(_setting(self, "VLM_LR", 5e-5)),
                    float(_setting(self, "VLM_WEIGHT_DECAY", 0.0)),
                )
            )
        if bool(_setting(self, "USE_8BIT_OPTIMIZER", True)):
            try:
                import bitsandbytes as bnb
            except ImportError as exc:
                raise RuntimeError(
                    "DriveMoE official optimizer requires bitsandbytes; "
                    "set USE_8BIT_OPTIMIZER=false for torch AdamW"
                ) from exc
            optimizer_class = bnb.optim.AdamW8bit
        else:
            optimizer_class = torch.optim.AdamW
        return [
            optimizer_class(parameters, lr=lr, weight_decay=weight_decay)
            for parameters, lr, weight_decay in groups
        ]

    def build_scheduler(self):
        train_vlm = bool(_setting(self, "TRAIN_VLM", True))
        expected_parameters = [tuple(self.model.action_expert_parameters)]
        names = ["action_lr_scheduler"]
        if train_vlm:
            expected_parameters.append(tuple(self.model.trainable_vlm_parameters))
            names.append("vlm_lr_scheduler")
        if len(self.optimizers) != len(expected_parameters):
            raise ModelConfigError("DriveMoE optimizer/scheduler cardinality mismatch")
        official = getattr(
            self.model,
            "official_config",
            getattr(self, "official_config", None),
        )
        schedulers = []
        for optimizer, parameters, name in zip(
            self.optimizers, expected_parameters, names, strict=True
        ):
            live_parameters = tuple(
                parameter
                for group in optimizer.param_groups
                for parameter in group["params"]
            )
            if _identities(live_parameters) != _identities(parameters):
                raise ModelConfigError(
                    f"DriveMoE {name} optimizer parameter identity mismatch"
                )
            value = _value(official, name)
            if value is None:
                raise ModelConfigError(
                    f"DriveMoE requires official {name} configuration"
                )
            schedulers.append(
                CosineAnnealingWarmupRestarts(
                    optimizer,
                    first_cycle_steps=int(_value(value, "first_cycle_steps")),
                    cycle_mult=1.0,
                    max_lr=optimizer.defaults["lr"],
                    min_lr=float(_value(value, "min_lr")),
                    warmup_steps=int(_value(value, "warmup_steps")),
                    gamma=1.0,
                )
            )
        return schedulers


Trainer = DriveMoETrainer


__all__ = ["DriveMoETrainer", "Trainer"]
