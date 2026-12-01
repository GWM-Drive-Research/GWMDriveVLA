# Modified for GWMDriveVLA: package integration and release scope.
"""Common training, prediction, checkpoint, and export lifecycle."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from gwmdrivevla.evaluation.records import build_prediction_records
from gwmdrivevla.utils.config import deep_merge, model_config, normalized_config

from .batch import detach_to_cpu, move_to_device, unbatch_canonical
from .contracts import LossResult, NativeBatch, TaskPrediction
from .distributed import (
    DistributedContext,
    broadcast_error,
    broadcast_buffers,
    broadcast_module,
    gather_records,
    reduce_sum_count,
    sync_gradients,
)
from .processor import BaseProcessor


_FLOAT_DTYPES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}

@dataclass(frozen=True)
class TrainSummary:
    steps: int
    mean_loss: float


@dataclass(frozen=True)
class EvaluationSummary:
    sample_count: int
    predictions_path: Path
    metrics: Mapping[str, Any] | None = None
    ground_truth_samples: tuple[Mapping[str, Any], ...] | None = None


class BaseTrainer:
    """Own the canonical lifecycle around an unmodified native model."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        model: torch.nn.Module | None = None,
        processor: BaseProcessor | None = None,
        model_class: type[torch.nn.Module] | None = None,
        processor_class: type[BaseProcessor] | None = None,
        train_loader: Iterable[Mapping[str, Any]] | None = None,
        eval_loader: Iterable[Mapping[str, Any]] | None = None,
        optimizer: torch.optim.Optimizer | Iterable[torch.optim.Optimizer] | None = None,
        device: str | torch.device | None = None,
        distributed: DistributedContext | None = None,
    ) -> None:
        self.config = normalized_config(config)
        self.model_config = model_config(self.config)
        explicit_trainer_cfg = self.config.get("TRAINER", {})
        if not isinstance(explicit_trainer_cfg, Mapping):
            raise TypeError("TRAINER configuration must be a mapping")
        self._explicit_trainer_config = dict(explicit_trainer_cfg)
        self.model_class = model_class
        self.processor_class = processor_class
        requested_device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if distributed is not None:
            if device is not None and requested_device != distributed.device:
                raise ValueError(
                    f"explicit device {requested_device} conflicts with distributed "
                    f"device {distributed.device}"
                )
            self.distributed = distributed
            self.device = distributed.device
        else:
            self.device = requested_device
            self.distributed = DistributedContext(
                False, 0, 1, 0, self.device, None
            )
        native_model = model if model is not None else self.build_model()
        if not isinstance(native_model, torch.nn.Module):
            raise TypeError(
                f"{type(self).__name__}.build_model must return torch.nn.Module, "
                f"got {type(native_model).__name__}"
            )
        self.model = native_model
        model_defaults = self._trainer_defaults(native_model)
        trainer_cfg = deep_merge(model_defaults, self._explicit_trainer_config)
        if trainer_cfg or "TRAINER" in self.config:
            self.config["TRAINER"] = trainer_cfg
        self._model_trainer_defaults = model_defaults
        if processor is not None:
            self.processor = processor
        else:
            self.processor = self.build_processor()
            if not isinstance(self.processor, BaseProcessor):
                raise TypeError(
                    f"{type(self).__name__}.build_processor must return BaseProcessor, "
                    f"got {type(self.processor).__name__}"
                )
        model_dtype_name = trainer_cfg.get("MODEL_DTYPE")
        self.model_dtype = None
        if model_dtype_name is not None:
            self.model_dtype = _FLOAT_DTYPES.get(str(model_dtype_name).lower())
            if self.model_dtype is None:
                raise ValueError(
                    "TRAINER.MODEL_DTYPE must be float32/fp32, float16/fp16, or bfloat16/bf16"
                )
        self.model = (
            self.model.to(self.device)
            if bool(trainer_cfg.get("MOVE_MODEL_TO_DEVICE", True))
            else self.model
        )
        if self.model_dtype is not None:
            self.model.to(dtype=self.model_dtype)
        if self.distributed.enabled:
            module_devices = {
                value.device
                for value in (*self.model.parameters(), *self.model.buffers())
            }
            unexpected_devices = module_devices - {self.device}
            if unexpected_devices:
                values = ", ".join(sorted(str(value) for value in unexpected_devices))
                raise ValueError(
                    "distributed models must be placed entirely on the local "
                    f"rank device {self.device}; found {values}"
                )
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.eval_only = train_loader is None and eval_loader is not None and optimizer is None
        self.gradient_accumulation_steps = int(
            trainer_cfg.get("GRADIENT_ACCUMULATION_STEPS", 1)
        )
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("TRAINER.GRADIENT_ACCUMULATION_STEPS must be positive")
        self.global_step = 0
        self.micro_step = 0
        self._pending_micro_steps = 0
        self.scheduler_interval = str(trainer_cfg.get("SCHEDULER_INTERVAL", "optimizer_step"))
        if self.scheduler_interval not in {"optimizer_step", "micro_step"}:
            raise ValueError("TRAINER.SCHEDULER_INTERVAL must be optimizer_step or micro_step")
        broadcast_on_init = bool(trainer_cfg.get("BROADCAST_MODEL_ON_INIT", True))
        if not broadcast_on_init and not self.eval_only:
            raise ValueError(
                "TRAINER.BROADCAST_MODEL_ON_INIT=false is only supported for eval-only runs"
            )
        if broadcast_on_init:
            broadcast_module(self.model, self.distributed)
        if self.eval_only:
            self.optimizers: tuple[torch.optim.Optimizer, ...] = ()
            self.optimizer: torch.optim.Optimizer | None = None
            self.schedulers: tuple[Any, ...] = ()
        else:
            configured = optimizer if optimizer is not None else self.build_optimizer()
            self.optimizers = self._normalize_optimizers(configured)
            self.optimizer = self.optimizers[0]
            self.schedulers = self._normalize_schedulers(self.build_scheduler())
        self.max_grad_norm = trainer_cfg.get("MAX_GRAD_NORM")
        self.grad_norm_type = float(trainer_cfg.get("GRAD_NORM_TYPE", 2.0))
        self.gradient_clip_algorithm = str(
            trainer_cfg.get("GRADIENT_CLIP_ALGORITHM", "norm")
        ).lower()
        if self.gradient_clip_algorithm not in {"norm", "value"}:
            raise ValueError("TRAINER.GRADIENT_CLIP_ALGORITHM must be 'norm' or 'value'")
        amp_dtype_name = str(trainer_cfg.get("AMP_DTYPE", "float16")).lower()
        amp_dtypes = {
            name: value for name, value in _FLOAT_DTYPES.items() if value != torch.float32
        }
        if amp_dtype_name not in amp_dtypes:
            raise ValueError("TRAINER.AMP_DTYPE must be float16/fp16 or bfloat16/bf16")
        self.amp_dtype = amp_dtypes[amp_dtype_name]
        self._amp_enabled = bool(trainer_cfg.get("AMP", False) and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler(
            self.device.type,
            enabled=self._amp_enabled and self.amp_dtype == torch.float16,
        )
        self._replay = None
        if trainer_cfg.get("EXACT_REPLAY", False) and not self.eval_only:
            from .replay import ReplayState
            self._replay = ReplayState(self)

    @staticmethod
    def _trainer_defaults(model: torch.nn.Module) -> dict[str, Any]:
        getter = getattr(model, "get_trainer_defaults", None)
        if not callable(getter):
            return {}
        defaults = getter()
        if not isinstance(defaults, Mapping):
            raise TypeError(
                f"{type(model).__name__} trainer defaults must be a mapping, "
                f"got {type(defaults).__name__}"
            )
        return normalized_config(defaults)

    @staticmethod
    def _checkpoint_metadata(model: torch.nn.Module) -> dict[str, Any]:
        getter = getattr(model, "get_checkpoint_metadata", None)
        if getter is None:
            return {}
        if not callable(getter):
            raise TypeError(
                f"{type(model).__name__} checkpoint metadata getter must be callable"
            )
        metadata = getter()
        if not isinstance(metadata, Mapping):
            raise TypeError(
                f"{type(model).__name__} checkpoint metadata must be a mapping, "
                f"got {type(metadata).__name__}"
            )
        return dict(metadata)

    def _validate_framework_checkpoint(self, checkpoint: Any) -> None:
        if not isinstance(checkpoint, Mapping):
            raise TypeError(
                "Framework checkpoint must be a mapping, "
                f"got {type(checkpoint).__name__}"
            )

        required = ("model", "optimizers", "schedulers", "scaler", "global_step")
        missing = [name for name in required if name not in checkpoint]
        if missing:
            raise ValueError(
                "Framework checkpoint is missing required fields: "
                + ", ".join(missing)
            )
        if not isinstance(checkpoint["model"], Mapping):
            raise TypeError("Framework checkpoint model state must be a mapping")

        optimizer_states = checkpoint["optimizers"]
        if not isinstance(optimizer_states, (list, tuple)):
            raise TypeError(
                "Framework checkpoint optimizers must be a list or tuple"
            )

        scheduler_states = checkpoint["schedulers"]
        if not isinstance(scheduler_states, (list, tuple)):
            raise TypeError(
                "Framework checkpoint schedulers must be a list or tuple"
            )

        if not isinstance(checkpoint["scaler"], Mapping):
            raise TypeError("Framework checkpoint scaler state must be a mapping")
        global_step = checkpoint["global_step"]
        if isinstance(global_step, bool) or not isinstance(global_step, int):
            raise TypeError("Framework checkpoint global_step must be an integer")
        for counter in ("micro_step", "pending_micro_steps", "gradient_accumulation_steps"):
            if counter in checkpoint:
                count = checkpoint[counter]
                if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                    raise ValueError(f"Framework checkpoint {counter} must be a nonnegative integer")
        saved_accumulation = checkpoint.get("gradient_accumulation_steps", self.gradient_accumulation_steps)
        pending = checkpoint.get("pending_micro_steps", 0)
        if saved_accumulation < 1 or pending >= saved_accumulation:
            raise ValueError("Framework checkpoint pending accumulation count is invalid")
        gradients = checkpoint.get("gradients", {})
        if not isinstance(gradients, Mapping):
            raise TypeError("Framework checkpoint gradients must be a mapping")
        if not self.eval_only:
            if pending and saved_accumulation != self.gradient_accumulation_steps:
                raise ValueError("Cannot change checkpoint gradient accumulation with pending gradients")
            parameters = dict(self.model.named_parameters())
            for name, gradient in gradients.items():
                if name not in parameters or not isinstance(gradient, torch.Tensor):
                    raise ValueError(f"Framework checkpoint has invalid gradient {name!r}")
                if gradient.shape != parameters[name].shape:
                    raise ValueError(f"Framework checkpoint gradient shape differs for {name!r}")

        if not self.eval_only:
            if len(optimizer_states) != len(self.optimizers):
                raise ValueError("Checkpoint optimizer count does not match Trainer")
            if len(scheduler_states) != len(self.schedulers):
                raise ValueError("Checkpoint scheduler count does not match Trainer")

        metadata = None
        if "model_metadata" in checkpoint:
            metadata = checkpoint["model_metadata"]
            if not isinstance(metadata, Mapping):
                raise TypeError(
                    "Framework checkpoint model_metadata must be a mapping"
                )
        validator = getattr(self.model, "validate_checkpoint_metadata", None)
        if validator is None:
            return
        if not callable(validator):
            raise TypeError(
                f"{type(self.model).__name__} checkpoint metadata validator "
                "must be callable"
            )
        validator(metadata, context="framework")

    def build_model(self) -> torch.nn.Module:
        if self.model_class is None:
            raise NotImplementedError(
                f"{type(self).__name__} requires model, model_class, or a build_model override"
            )
        factory = getattr(self.model_class, "from_config", None)
        if not callable(factory):
            raise TypeError(
                f"{self.model_class.__name__}.from_config must be callable"
            )
        return factory(
            self.config,
            device=self.device,
            distributed=self.distributed,
        )

    def build_processor(self) -> BaseProcessor:
        processor_class = self.processor_class or BaseProcessor
        if not isinstance(processor_class, type) or not issubclass(
            processor_class, BaseProcessor
        ):
            raise TypeError("processor_class must be a BaseProcessor subclass")
        factory = getattr(processor_class, "from_model", None)
        base_factory = getattr(BaseProcessor, "from_model")
        factory_function = getattr(factory, "__func__", factory)
        base_function = getattr(base_factory, "__func__", base_factory)
        if callable(factory) and factory_function is not base_function:
            return factory(self.config, self.model)
        return processor_class(self.model_config)

    def prepare_batch(
        self, canonical_batch: Mapping[str, Any], *, training: bool
    ) -> NativeBatch:
        return self.processor.prepare(canonical_batch, training=training)

    @property
    def native_device(self) -> torch.device:
        return next(self.model.parameters(), torch.empty(0, device=self.device)).device

    def train_step(self, canonical_batch: Mapping[str, Any]) -> LossResult:
        broadcast_buffers(self.model, self.distributed)
        native_batch = self.prepare_batch(canonical_batch, training=True)
        native_batch = move_to_device(native_batch, self.native_device)
        native_output = self.model(native_batch)
        result = self.model.get_loss(native_output, native_batch)
        if not isinstance(result, LossResult):
            raise TypeError(
                f"{type(self.model).__name__}.get_loss must return LossResult, "
                f"got {type(result).__name__}"
            )
        return result

    @torch.no_grad()
    def prediction_step(
        self, canonical_batch: Mapping[str, Any]
    ) -> list[TaskPrediction]:
        native_batch = self.prepare_batch(canonical_batch, training=False)
        native_batch = move_to_device(native_batch, self.native_device)
        native_output = self.model(native_batch)
        predictions = self.model.get_predictions(
            native_output, native_batch, canonical_batch
        )
        if not isinstance(predictions, list):
            raise TypeError(
                f"{type(self.model).__name__}.get_predictions must return a list, "
                f"got {type(predictions).__name__}"
            )
        return predictions

    def build_optimizer(
        self,
    ) -> torch.optim.Optimizer | Iterable[torch.optim.Optimizer]:
        cfg = self.config.get("OPTIMIZATION", {})
        name = str(cfg.get("NAME", "AdamW"))
        optimizer_cls = getattr(torch.optim, name, None)
        if optimizer_cls is None:
            raise ValueError(f"Unknown torch optimizer: {name}")
        parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        if not parameters:
            raise ValueError(f"{type(self.model).__name__} has no trainable parameters")
        kwargs: dict[str, Any] = {
            "lr": float(cfg.get("LR", 1e-4)),
            "weight_decay": float(cfg.get("WEIGHT_DECAY", 0.0)),
        }
        if name == "SGD" and "MOMENTUM" in cfg:
            kwargs["momentum"] = float(cfg["MOMENTUM"])
        return optimizer_cls(parameters, **kwargs)

    def build_scheduler(self) -> Any:
        return None

    @staticmethod
    def _normalize_optimizers(
        configured: torch.optim.Optimizer | Iterable[torch.optim.Optimizer],
    ) -> tuple[torch.optim.Optimizer, ...]:
        if isinstance(configured, torch.optim.Optimizer):
            values = (configured,)
        elif isinstance(configured, (Mapping, set, frozenset, str, bytes)):
            raise TypeError("optimizer hook must return an optimizer or ordered iterable")
        else:
            try:
                values = tuple(configured)
            except TypeError as exc:
                raise TypeError(
                    "optimizer hook must return an optimizer or ordered iterable"
                ) from exc
        if not values or not all(
            isinstance(value, torch.optim.Optimizer) for value in values
        ):
            raise TypeError("optimizer hook must return one or more torch optimizers")
        return values

    @staticmethod
    def _normalize_schedulers(configured: Any) -> tuple[Any, ...]:
        if configured is None:
            return ()
        if isinstance(configured, (Mapping, set, frozenset, str, bytes)):
            raise TypeError("scheduler hook must return schedulers, an iterable, or None")
        if callable(getattr(configured, "step", None)) and not isinstance(
            configured, torch.optim.Optimizer
        ):
            values = (configured,)
        else:
            try:
                values = tuple(configured)
            except TypeError as exc:
                raise TypeError(
                    "scheduler hook must return schedulers, an iterable, or None"
                ) from exc
        if not all(
            callable(getattr(value, "step", None))
            and not isinstance(value, torch.optim.Optimizer)
            for value in values
        ):
            raise TypeError("scheduler hook returned a non-scheduler value")
        return values

    def backward_and_step(self, loss: torch.Tensor, micro_step: int) -> bool:
        self.scaler.scale(loss / self.gradient_accumulation_steps).backward()
        self._pending_micro_steps += 1
        if self._pending_micro_steps < self.gradient_accumulation_steps:
            return False
        return self._step_optimizers()

    def before_backward(self, result: LossResult, micro_step: int) -> None:
        """Optional iteration policy, after forward and before parameter update."""

    def _step_optimizers(self) -> bool:
        for optimizer in self.optimizers:
            self.scaler.unscale_(optimizer)
        sync_gradients(self.model.parameters(), self.distributed)
        if self.config.get("TRAINER", {}).get("CHECK_FINITE_GRADIENTS", False):
            norms = [
                torch.linalg.vector_norm(p.grad.detach().float())
                for p in self._optimizer_parameters() if p.grad is not None
            ]
            norm = torch.linalg.vector_norm(torch.stack(norms)) if norms else torch.tensor(0.)
            if not bool(torch.isfinite(norm).item()):
                raise FloatingPointError(f"Non-finite training gradient at step {self.global_step}")
            self.last_gradient_norm = float(norm.item())
        if self.max_grad_norm is not None:
            parameters = self._optimizer_parameters()
            if self.gradient_clip_algorithm == "value":
                torch.nn.utils.clip_grad_value_(parameters, float(self.max_grad_norm))
            else:
                torch.nn.utils.clip_grad_norm_(
                    parameters,
                    float(self.max_grad_norm),
                    norm_type=self.grad_norm_type,
                )
        for optimizer in self.optimizers:
            self.scaler.step(optimizer)
        self.scaler.update()
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)
        if self.scheduler_interval == "optimizer_step":
            for scheduler in self.schedulers:
                scheduler.step()
        self.global_step += 1
        self._pending_micro_steps = 0
        return True

    def _optimizer_parameters(self) -> tuple[torch.Tensor, ...]:
        parameters: list[torch.Tensor] = []
        seen: set[int] = set()
        for optimizer in self.optimizers:
            for group in optimizer.param_groups:
                for parameter in group["params"]:
                    identity = id(parameter)
                    if identity in seen:
                        continue
                    seen.add(identity)
                    parameters.append(parameter)
        return tuple(parameters)

    def train(self, *, max_steps: int | None = None, epochs: int | None = None) -> TrainSummary:
        if self.train_loader is None:
            raise ValueError("Trainer.train requires a train_loader")
        if not self.optimizers:
            raise ValueError("Trainer.train requires initialized optimizers")
        explicit_limit = max_steps is not None or epochs is not None
        max_steps, epochs = self._resolve_training_limits(max_steps, epochs)
        max_micro_steps = None if explicit_limit or max_steps is not None else self.config.get("TRAINER", {}).get("MAX_MICRO_STEPS")
        if max_micro_steps is not None:
            max_micro_steps = int(max_micro_steps)
            if max_micro_steps <= self.micro_step:
                raise ValueError("MAX_MICRO_STEPS must exceed completed micro-iterations")
        if max_steps is not None and max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if max_steps is not None and max_steps <= self.global_step:
            raise ValueError("max_steps must be greater than the current global_step")
        if epochs is not None and epochs <= 0:
            raise ValueError("epochs must be positive")
        infinite_loader = any(
            getattr(getattr(self.train_loader, name, None), "is_infinite", False)
            for name in ("sampler", "batch_sampler")
        )
        if infinite_loader and max_steps is None and max_micro_steps is None:
            raise ValueError(
                "An infinite temporal loader requires MAX_MICRO_STEPS or max_steps, not an epoch-only limit"
            )
        self.model.train()
        if not self._pending_micro_steps:
            for optimizer in self.optimizers:
                optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        micro_step = self.micro_step
        stop = False
        epoch = self._replay.epoch if self._replay is not None else 0
        while epochs is None or epoch < epochs:
            saw_batch = False
            for sampler_name in ("sampler", "batch_sampler"):
                sampler = getattr(self.train_loader, sampler_name, None)
                if hasattr(sampler, "set_epoch"):
                    sampler.set_epoch(epoch)
            iterator = self._replay.iterator() if self._replay is not None else iter(self.train_loader)
            for canonical_batch in iterator:
                saw_batch = True
                micro_step += 1
                with torch.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self._amp_enabled,
                ):
                    result = self.train_step(canonical_batch)
                loss = result.loss
                if not bool(torch.isfinite(loss).item()):
                    raise FloatingPointError(f"Non-finite training loss at micro-step {micro_step}")
                losses.append(float(loss.detach().cpu().item()))
                self.before_backward(result, micro_step)
                stepped = self.backward_and_step(loss, micro_step)
                self.micro_step = micro_step
                if self._replay is not None:
                    self._replay.advance()
                if self.scheduler_interval == "micro_step":
                    for scheduler in self.schedulers:
                        scheduler.step()
                self._record_train_progress(micro_step, losses[-1], stepped)
                if stepped:
                    self._save_periodic_checkpoint()
                    if max_steps is not None and self.global_step >= max_steps:
                        stop = True
                        break
                if max_micro_steps is not None and micro_step >= max_micro_steps:
                    stop = True
                    break
            if stop:
                break
            if self._replay is not None and self._replay.batch == len(self.train_loader):
                self._replay.next_epoch()
            elif not saw_batch:
                break
            epoch += 1
        if not losses:
            raise ValueError("Training loader produced no batches")
        if self._pending_micro_steps and self.config.get("TRAINER", {}).get("FLUSH_PARTIAL_ACCUMULATION", True):
            self._step_optimizers()
        elif self._pending_micro_steps:
            # A rank-zero checkpoint must not preserve only rank-zero's tail.
            # Averaging now is algebraically equivalent to averaging the whole
            # accumulation window when it is eventually completed.
            sync_gradients(self.model.parameters(), self.distributed)
        total_loss, loss_count = reduce_sum_count(
            sum(losses), len(losses), self.distributed
        )
        return TrainSummary(self.global_step, total_loss / loss_count)

    def _save_periodic_checkpoint(self) -> None:
        cfg = self.config.get("TRAINER", {})
        interval = int(cfg.get("CHECKPOINT_EVERY_STEPS", 0))
        if interval <= 0 or self.global_step % interval:
            return
        error = None
        if self.distributed.is_main or self._replay is not None:
            try:
                directory = cfg.get("CHECKPOINT_DIR")
                if not directory:
                    raise ValueError("Periodic checkpoint requires TRAINER.CHECKPOINT_DIR")
                self.save_checkpoint(Path(directory) / "checkpoint_latest.pt")
                if self.distributed.is_main:
                    print(f"[train] checkpoint saved at step={self.global_step}", flush=True)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        error = broadcast_error(error, self.distributed)
        if error is not None:
            raise RuntimeError(f"Periodic checkpoint failed: {error}")

    def _record_train_progress(self, micro_step: int, loss: float, stepped: bool) -> None:
        value = self.config.get("TRAINER", {}).get("PROGRESS_PATH")
        if not value:
            return
        path = Path(str(value))
        if self.distributed.enabled:
            path = path.with_name(f"{path.stem}.rank{self.distributed.rank}{path.suffix}")
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "timestamp": time.time(), "rank": self.distributed.rank,
            "micro_step": micro_step, "global_step": self.global_step,
            "optimizer_step": stepped, "loss": loss,
            "gradient_l2": getattr(self, "last_gradient_norm", None) if stepped else None,
            "learning_rates": [group["lr"] for opt in self.optimizers for group in opt.param_groups],
        }
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        if self.distributed.is_main:
            print(f"[train] batch={micro_step} step={self.global_step} loss={loss:.7g}", flush=True)

    def _resolve_training_limits(
        self,
        call_max_steps: int | None,
        call_epochs: int | None,
    ) -> tuple[int | None, int | None]:
        if call_max_steps is not None:
            return int(call_max_steps), None
        if call_epochs is not None:
            return None, int(call_epochs)

        explicit_max = self._explicit_trainer_config.get("MAX_STEPS")
        model_max = self._model_trainer_defaults.get("MAX_STEPS")
        configured_max = explicit_max if explicit_max is not None else model_max
        if configured_max is not None:
            return int(configured_max), None

        explicit_epochs = self._explicit_trainer_config.get("EPOCHS")
        model_epochs = self._model_trainer_defaults.get("EPOCHS")
        configured_epochs = (
            explicit_epochs if explicit_epochs is not None else model_epochs
        )
        if configured_epochs is None and self.config.get("TRAINER", {}).get("MAX_MICRO_STEPS") is not None:
            return None, None
        return None, int(configured_epochs) if configured_epochs is not None else 1

    @torch.no_grad()
    def _prediction_pass(
        self, *, collect_ground_truth: bool
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if self.eval_loader is None:
            raise ValueError("Prediction requires an eval_loader")
        self.model.eval()
        records: list[dict[str, Any]] = []
        ground_truth_samples: list[dict[str, Any]] = []
        for canonical_batch in self.eval_loader:
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self._amp_enabled,
            ):
                predictions = self.prediction_step(canonical_batch)
            samples = unbatch_canonical(canonical_batch)
            cpu_samples = detach_to_cpu(samples)
            records.extend(
                build_prediction_records(cpu_samples, detach_to_cpu(predictions))
            )
            if collect_ground_truth:
                ground_truth_samples.extend(
                    {
                        "meta": {"sample_id": sample["meta"]["sample_id"]},
                        "targets": sample["targets"],
                    }
                    for sample in cpu_samples
                )
        records = gather_records(records, self.distributed)
        if collect_ground_truth:
            ground_truth_samples = gather_records(
                ground_truth_samples, self.distributed
            )
        error = None
        if self.distributed.is_main:
            try:
                if not records:
                    raise ValueError("Evaluation loader produced no batches")
                self._validate_dataset_pass(records)
                records = self._order_dataset_records(records)
                if collect_ground_truth:
                    ground_truth_samples = self._order_sample_records(
                        ground_truth_samples
                    )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        error = broadcast_error(error, self.distributed)
        if error is not None:
            raise ValueError(f"prediction validation failed: {error}")
        return records, ground_truth_samples

    def _prediction_records(self) -> list[dict[str, Any]]:
        records, _ground_truth_samples = self._prediction_pass(
            collect_ground_truth=False
        )
        return records

    def _validate_dataset_pass(self, records: Sequence[Mapping[str, Any]]) -> None:
        predicted_values = [str(record["sample_id"]) for record in records]
        predicted = set(predicted_values)
        if len(predicted) != len(predicted_values):
            duplicates = sorted(
                sample_id
                for sample_id in predicted
                if predicted_values.count(sample_id) > 1
            )
            raise ValueError(
                f"prediction dataset pass has duplicate sample IDs: {duplicates[:5]}"
            )
        dataset = getattr(self.eval_loader, "dataset", None)
        if dataset is None:
            return
        expected_values = getattr(dataset, "sample_ids", None)
        if callable(expected_values):
            expected_values = expected_values()
        if expected_values is not None:
            expected_list = [str(value) for value in expected_values]
            expected = set(expected_list)
            if len(expected) != len(expected_list):
                raise ValueError("evaluation dataset exposes duplicate sample_ids")
            missing = expected - predicted
            extra = predicted - expected
            if missing or extra:
                raise ValueError(
                    "prediction dataset pass coverage mismatch: "
                    f"missing={len(missing)}, extra={len(extra)}, "
                    f"missing_examples={sorted(missing)[:5]}, "
                    f"extra_examples={sorted(extra)[:5]}"
                )
            return
        expected_count = len(dataset)
        if len(records) != expected_count:
            raise ValueError(
                "prediction dataset pass count mismatch: "
                f"expected={expected_count}, actual={len(records)}"
            )

    def _order_dataset_records(
        self, records: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        dataset = getattr(self.eval_loader, "dataset", None)
        if dataset is None:
            return records
        expected_values = getattr(dataset, "sample_ids", None)
        if callable(expected_values):
            expected_values = expected_values()
        if expected_values is None:
            return records
        lookup = {str(record["sample_id"]): record for record in records}
        return [lookup[str(sample_id)] for sample_id in expected_values]

    def _order_sample_records(
        self, samples: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        lookup = {
            str(sample["meta"]["sample_id"]): sample
            for sample in samples
        }
        if len(lookup) != len(samples):
            raise ValueError("ground-truth collection has duplicate sample IDs")
        dataset = getattr(self.eval_loader, "dataset", None)
        expected_values = getattr(dataset, "sample_ids", None)
        if callable(expected_values):
            expected_values = expected_values()
        if expected_values is None:
            return samples
        missing = [
            str(sample_id)
            for sample_id in expected_values
            if str(sample_id) not in lookup
        ]
        if missing:
            raise ValueError(
                "ground-truth collection is missing dataset samples: "
                f"{missing[:5]}"
            )
        return [lookup[str(sample_id)] for sample_id in expected_values]

    @staticmethod
    def _write_predictions(records: list[dict[str, Any]], output_dir: str | Path) -> Path:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        predictions_path = destination / "predictions.jsonl"
        predictions_path.write_text(
            "".join(
                json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
                for record in records
            ),
            encoding="utf-8",
        )
        return predictions_path

    def predict(
        self,
        *,
        output_dir: str | Path,
        collect_ground_truth: bool = False,
    ) -> EvaluationSummary:
        records, ground_truth_samples = self._prediction_pass(
            collect_ground_truth=collect_ground_truth
        )
        if not self.distributed.is_main:
            return EvaluationSummary(
                0, Path(output_dir) / "predictions.jsonl", None
            )
        return EvaluationSummary(
            len(records),
            self._write_predictions(records, output_dir),
            None,
            tuple(ground_truth_samples) if collect_ground_truth else None,
        )

    def replay_metadata(self) -> dict[str, Any]:
        """Validated opt-in replay declaration; legacy/eval-only shape is unchanged."""
        return self._replay.metadata() if self._replay is not None else {}

    def save_checkpoint(self, path: str | Path) -> Path:
        destination = Path(path)
        replay_states = None
        if self._replay is not None:
            replay_states = [self._replay.state_dict()]
            if self.distributed.enabled:
                replay_states = [None] * self.distributed.world_size
                torch.distributed.all_gather_object(replay_states, self._replay.state_dict())
        if not self.distributed.is_main:
            return destination
        metadata = self._checkpoint_metadata(self.model)
        destination.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model": self.model.state_dict(),
            "optimizers": [optimizer.state_dict() for optimizer in self.optimizers],
            "schedulers": [scheduler.state_dict() for scheduler in self.schedulers],
            "scaler": self.scaler.state_dict(),
            "global_step": self.global_step,
            "micro_step": self.micro_step,
            "pending_micro_steps": self._pending_micro_steps,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "gradients": {
                name: parameter.grad.detach().cpu()
                for name, parameter in self.model.named_parameters()
                if parameter.grad is not None
            },
        }
        if self.optimizer is not None:
            checkpoint["optimizer"] = self.optimizer.state_dict()
        if metadata:
            checkpoint["model_metadata"] = metadata
        if replay_states is not None:
            checkpoint["replay_states"] = replay_states
            checkpoint["replay_metadata"] = self.replay_metadata()
        handle, temporary = tempfile.mkstemp(
            prefix=destination.name + ".", suffix=".tmp", dir=destination.parent
        )
        os.close(handle)
        try:
            torch.save(checkpoint, temporary)
            os.replace(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return destination

    def load_checkpoint(self, path: str | Path, *, strict: bool = True) -> Any:
        checkpoint = torch.load(Path(path), map_location=self.device)
        self._validate_framework_checkpoint(checkpoint)
        replay_state = None
        if not self.eval_only:
            states = checkpoint.get("replay_states")
            if self._replay is not None:
                if not isinstance(states, list) or len(states) != self.distributed.world_size:
                    raise ValueError("exact replay checkpoint mode or world size mismatch")
                replay_state = states[self.distributed.rank]
                self._replay.validate(replay_state)
            elif states is not None:
                raise ValueError("exact replay checkpoint requires EXACT_REPLAY mode")
        result = self.model.load_state_dict(checkpoint["model"], strict=strict)
        if not self.eval_only:
            for optimizer, state in zip(
                self.optimizers, checkpoint["optimizers"], strict=True
            ):
                optimizer.load_state_dict(state)
            for scheduler, state in zip(
                self.schedulers, checkpoint["schedulers"], strict=True
            ):
                scheduler.load_state_dict(state)
        if checkpoint.get("scaler"):
            self.scaler.load_state_dict(checkpoint["scaler"])
        self.global_step = checkpoint["global_step"]
        self.micro_step = int(checkpoint.get("micro_step", self.global_step * self.gradient_accumulation_steps))
        self._pending_micro_steps = int(checkpoint.get("pending_micro_steps", 0))
        if not self.eval_only:
            gradients = checkpoint.get("gradients", {})
            for name, parameter in self.model.named_parameters():
                parameter.grad = gradients[name].to(parameter) if name in gradients else None
        if replay_state is not None:
            self._replay.load_state_dict(replay_state)
        return result


Trainer = BaseTrainer


__all__ = ["BaseTrainer", "EvaluationSummary", "TrainSummary", "Trainer"]
