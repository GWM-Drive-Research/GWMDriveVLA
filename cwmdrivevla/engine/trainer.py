"""Common training, prediction, checkpoint, and export lifecycle."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

import torch

from cwmdrivevla.evaluation.records import build_prediction_records
from cwmdrivevla.evaluation.runner import evaluate_records
from cwmdrivevla.utils.config import deep_merge, model_config, normalized_config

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
            configured = optimizer if optimizer is not None else self._build_optimizers()
            self.optimizers = self._normalize_optimizers(configured)
            self.optimizer = self.optimizers[0]
            self.schedulers = self._normalize_schedulers(self._build_schedulers())
        self.gradient_accumulation_steps = int(
            trainer_cfg.get("GRADIENT_ACCUMULATION_STEPS", 1)
        )
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("TRAINER.GRADIENT_ACCUMULATION_STEPS must be positive")
        self.max_grad_norm = trainer_cfg.get("MAX_GRAD_NORM")
        self.grad_norm_type = float(trainer_cfg.get("GRAD_NORM_TYPE", 2.0))
        self.gradient_clip_algorithm = str(
            trainer_cfg.get("GRADIENT_CLIP_ALGORITHM", "norm")
        ).lower()
        if self.gradient_clip_algorithm not in {"norm", "value"}:
            raise ValueError("TRAINER.GRADIENT_CLIP_ALGORITHM must be 'norm' or 'value'")
        self.global_step = 0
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
        if not all(isinstance(state, Mapping) for state in optimizer_states):
            raise TypeError(
                "Framework checkpoint optimizer states must all be mappings"
            )

        scheduler_states = checkpoint["schedulers"]
        if not isinstance(scheduler_states, (list, tuple)):
            raise TypeError(
                "Framework checkpoint schedulers must be a list or tuple"
            )
        if not all(isinstance(state, Mapping) for state in scheduler_states):
            raise TypeError(
                "Framework checkpoint scheduler states must all be mappings"
            )

        if not isinstance(checkpoint["scaler"], Mapping):
            raise TypeError("Framework checkpoint scaler state must be a mapping")
        global_step = checkpoint["global_step"]
        if isinstance(global_step, bool) or not isinstance(global_step, int):
            raise TypeError("Framework checkpoint global_step must be an integer")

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

    def forward_native(self, native_batch: NativeBatch, *, training: bool) -> Any:
        del training
        return self.model(native_batch)

    def compute_loss(
        self,
        native_output: Any,
        native_batch: NativeBatch,
        canonical_batch: Mapping[str, Any],
    ) -> LossResult:
        del canonical_batch
        return self.model.get_loss(native_output, native_batch)

    def decode_predictions(
        self,
        native_output: Any,
        native_batch: NativeBatch,
        canonical_batch: Mapping[str, Any],
    ) -> list[TaskPrediction]:
        return self.model.get_predictions(
            native_output,
            native_batch,
            canonical_batch,
        )

    @property
    def native_device(self) -> torch.device:
        return next(self.model.parameters(), torch.empty(0, device=self.device)).device

    def train_step(self, canonical_batch: Mapping[str, Any]) -> LossResult:
        broadcast_buffers(self.model, self.distributed)
        native_batch = self.prepare_batch(canonical_batch, training=True)
        native_batch = move_to_device(native_batch, self.native_device)
        native_output = self._forward_native(native_batch, training=True)
        result = self._compute_loss(native_output, native_batch, canonical_batch)
        if not isinstance(result, LossResult):
            raise TypeError(
                f"{type(self).__name__}.compute_loss must return LossResult, "
                f"got {type(result).__name__}"
            )
        return result

    @torch.no_grad()
    def prediction_step(
        self, canonical_batch: Mapping[str, Any]
    ) -> list[TaskPrediction]:
        native_batch = self.prepare_batch(canonical_batch, training=False)
        native_batch = move_to_device(native_batch, self.native_device)
        native_output = self._forward_native(native_batch, training=False)
        predictions = self._decode_predictions(
            native_output, native_batch, canonical_batch
        )
        if not isinstance(predictions, list):
            raise TypeError(
                f"{type(self).__name__}.decode_predictions must return a list, "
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
    def _method_is_overridden(instance: "BaseTrainer", name: str) -> bool:
        return getattr(type(instance), name) is not getattr(BaseTrainer, name)

    @staticmethod
    def _live_legacy_trainer_types() -> frozenset[tuple[str, str]]:
        models_package = sys.modules.get("cwmdrivevla.models")
        specs = getattr(models_package, "LEGACY_TRAINER_SPECS", None)
        if not isinstance(specs, Mapping):
            return frozenset()
        identities = set()
        for spec in specs.values():
            if not isinstance(spec, str):
                continue
            module_name, separator, class_name = spec.partition(":")
            if separator and module_name and class_name and ":" not in class_name:
                identities.add((module_name, class_name))
        return frozenset(identities)

    def _is_legacy_trainer(self) -> bool:
        eligible = self._live_legacy_trainer_types()
        return any(
            (value.__module__, value.__name__) in eligible
            for value in type(self).__mro__
        )

    def _forward_native(self, native_batch: NativeBatch, *, training: bool) -> Any:
        if self._is_legacy_trainer() and self._method_is_overridden(
            self, "forward_native"
        ):
            return self.forward_native(native_batch, training=training)
        return BaseTrainer.forward_native(self, native_batch, training=training)

    def _compute_loss(
        self,
        native_output: Any,
        native_batch: NativeBatch,
        canonical_batch: Mapping[str, Any],
    ) -> LossResult:
        if self._is_legacy_trainer() and self._method_is_overridden(
            self, "compute_loss"
        ):
            return self.compute_loss(native_output, native_batch, canonical_batch)
        return BaseTrainer.compute_loss(
            self, native_output, native_batch, canonical_batch
        )

    def _decode_predictions(
        self,
        native_output: Any,
        native_batch: NativeBatch,
        canonical_batch: Mapping[str, Any],
    ) -> list[TaskPrediction]:
        if self._is_legacy_trainer() and self._method_is_overridden(
            self, "decode_predictions"
        ):
            return self.decode_predictions(
                native_output, native_batch, canonical_batch
            )
        return BaseTrainer.decode_predictions(
            self, native_output, native_batch, canonical_batch
        )

    def _build_optimizers(
        self,
    ) -> torch.optim.Optimizer | Iterable[torch.optim.Optimizer]:
        if self._method_is_overridden(self, "build_optimizer"):
            return self.build_optimizer()
        if self._is_legacy_trainer():
            if self._method_is_overridden(self, "configure_optimizers"):
                return self.configure_optimizers()
            if self._method_is_overridden(self, "configure_optimizer"):
                return self.configure_optimizer()
        return self.build_optimizer()

    def _build_schedulers(self) -> Any:
        if self._method_is_overridden(self, "build_scheduler"):
            return self.build_scheduler()
        if self._is_legacy_trainer() and self._method_is_overridden(
            self, "configure_schedulers"
        ):
            return self.configure_schedulers()
        return self.build_scheduler()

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

    def configure_optimizer(self) -> torch.optim.Optimizer:
        return BaseTrainer.build_optimizer(self)

    def configure_optimizers(self) -> torch.optim.Optimizer | Iterable[torch.optim.Optimizer]:
        return self.configure_optimizer()

    def configure_schedulers(self) -> Any:
        return None

    def backward_and_step(self, loss: torch.Tensor, micro_step: int) -> bool:
        self.scaler.scale(loss / self.gradient_accumulation_steps).backward()
        if micro_step % self.gradient_accumulation_steps != 0:
            return False
        return self._step_optimizers()

    def _step_optimizers(self) -> bool:
        for optimizer in self.optimizers:
            self.scaler.unscale_(optimizer)
        sync_gradients(self.model.parameters(), self.distributed)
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
        for scheduler in self.schedulers:
            scheduler.step()
        self.global_step += 1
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
        max_steps, epochs = self._resolve_training_limits(max_steps, epochs)
        if max_steps is not None and max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if max_steps is not None and max_steps <= self.global_step:
            raise ValueError("max_steps must be greater than the current global_step")
        if epochs is not None and epochs <= 0:
            raise ValueError("epochs must be positive")
        self.model.train()
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)
        losses: list[float] = []
        micro_step = 0
        stop = False
        epoch = 0
        while epochs is None or epoch < epochs:
            saw_batch = False
            sampler = getattr(self.train_loader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            for canonical_batch in self.train_loader:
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
                if self.backward_and_step(loss, micro_step):
                    if max_steps is not None and self.global_step >= max_steps:
                        stop = True
                        break
            if stop or not saw_batch:
                break
            epoch += 1
        if not losses:
            raise ValueError("Training loader produced no batches")
        if micro_step % self.gradient_accumulation_steps:
            self._step_optimizers()
        total_loss, loss_count = reduce_sum_count(
            sum(losses), len(losses), self.distributed
        )
        return TrainSummary(self.global_step, total_loss / loss_count)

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
        return None, int(configured_epochs) if configured_epochs is not None else 1

    @torch.no_grad()
    def _prediction_records(self) -> list[dict[str, Any]]:
        if self.eval_loader is None:
            raise ValueError("Prediction requires an eval_loader")
        self.model.eval()
        records: list[dict[str, Any]] = []
        for canonical_batch in self.eval_loader:
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self._amp_enabled,
            ):
                predictions = self.prediction_step(canonical_batch)
            samples = unbatch_canonical(canonical_batch)
            records.extend(
                build_prediction_records(detach_to_cpu(samples), detach_to_cpu(predictions))
            )
        records = gather_records(records, self.distributed)
        error = None
        if self.distributed.is_main:
            try:
                if not records:
                    raise ValueError("Evaluation loader produced no batches")
                self._validate_dataset_pass(records)
                records = self._order_dataset_records(records)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        error = broadcast_error(error, self.distributed)
        if error is not None:
            raise ValueError(f"prediction validation failed: {error}")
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

    def predict(self, *, output_dir: str | Path) -> EvaluationSummary:
        records = self._prediction_records()
        if not self.distributed.is_main:
            return EvaluationSummary(
                0, Path(output_dir) / "predictions.jsonl", None
            )
        return EvaluationSummary(
            len(records), self._write_predictions(records, output_dir), None
        )

    def evaluate(self, *, output_dir: str | Path) -> EvaluationSummary:
        records = self._prediction_records()
        if not self.distributed.is_main:
            return EvaluationSummary(
                0, Path(output_dir) / "predictions.jsonl", None
            )
        predictions_path = self._write_predictions(records, output_dir)
        destination = Path(output_dir)
        metrics = None
        if "EVALUATION" in self.config and "DATA" in self.config:
            metrics = evaluate_records(self.config, records)
            (destination / "metrics.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return EvaluationSummary(len(records), predictions_path, metrics)

    def save_checkpoint(self, path: str | Path) -> Path:
        destination = Path(path)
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
        }
        if self.optimizer is not None:
            checkpoint["optimizer"] = self.optimizer.state_dict()
        if metadata:
            checkpoint["model_metadata"] = metadata
        torch.save(checkpoint, destination)
        return destination

    def load_checkpoint(self, path: str | Path, *, strict: bool = True) -> Any:
        checkpoint = torch.load(Path(path), map_location=self.device)
        self._validate_framework_checkpoint(checkpoint)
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
        return result


Trainer = BaseTrainer


__all__ = ["BaseTrainer", "EvaluationSummary", "TrainSummary", "Trainer"]
