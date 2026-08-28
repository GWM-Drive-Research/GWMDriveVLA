"""Common training, prediction, checkpoint, and export lifecycle."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import torch

from cwmdrivevla.evaluation.records import build_prediction_records
from cwmdrivevla.evaluation.runner import evaluate_records
from cwmdrivevla.utils.config import model_config, normalized_config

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


class Trainer:
    """Own the canonical lifecycle around an unmodified native model."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        model: torch.nn.Module | None = None,
        processor: BaseProcessor | None = None,
        train_loader: Iterable[Mapping[str, Any]] | None = None,
        eval_loader: Iterable[Mapping[str, Any]] | None = None,
        optimizer: torch.optim.Optimizer | Iterable[torch.optim.Optimizer] | None = None,
        device: str | torch.device | None = None,
        distributed: DistributedContext | None = None,
    ) -> None:
        self.config = normalized_config(config)
        self.model_config = model_config(self.config)
        trainer_cfg = self.config.get("TRAINER", {})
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
        self.processor = processor if processor is not None else self.build_processor()
        native_model = model if model is not None else self.build_model()
        if not isinstance(native_model, torch.nn.Module):
            raise TypeError(
                f"{type(self).__name__}.build_model must return torch.nn.Module, "
                f"got {type(native_model).__name__}"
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
            native_model.to(self.device)
            if bool(trainer_cfg.get("MOVE_MODEL_TO_DEVICE", True))
            else native_model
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
            configured = optimizer if optimizer is not None else self.configure_optimizers()
            if isinstance(configured, torch.optim.Optimizer):
                self.optimizers = (configured,)
            else:
                self.optimizers = tuple(configured)
            if not self.optimizers or not all(
                isinstance(value, torch.optim.Optimizer) for value in self.optimizers
            ):
                raise TypeError("Trainer requires one or more torch optimizers")
            self.optimizer = self.optimizers[0]
            configured_schedulers = self.configure_schedulers()
            if configured_schedulers is None:
                self.schedulers = ()
            elif hasattr(configured_schedulers, "step"):
                self.schedulers = (configured_schedulers,)
            else:
                self.schedulers = tuple(configured_schedulers)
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

    def build_model(self) -> torch.nn.Module:
        raise NotImplementedError(f"{type(self).__name__} must implement build_model")

    def build_processor(self) -> BaseProcessor:
        return BaseProcessor(self.model_config)

    def prepare_batch(
        self, canonical_batch: Mapping[str, Any], *, training: bool
    ) -> NativeBatch:
        return self.processor.prepare(canonical_batch, training=training)

    def forward_native(self, native_batch: NativeBatch, *, training: bool) -> Any:
        del training
        if isinstance(native_batch, Mapping):
            return self.model(**native_batch)
        return self.model(native_batch)

    def compute_loss(
        self,
        native_output: Any,
        native_batch: NativeBatch,
        canonical_batch: Mapping[str, Any],
    ) -> LossResult:
        del native_output, native_batch, canonical_batch
        raise NotImplementedError(f"{type(self).__name__} must implement compute_loss")

    def decode_predictions(
        self,
        native_output: Any,
        native_batch: NativeBatch,
        canonical_batch: Mapping[str, Any],
    ) -> list[TaskPrediction]:
        del native_output, native_batch, canonical_batch
        raise NotImplementedError(f"{type(self).__name__} must implement decode_predictions")

    @property
    def native_device(self) -> torch.device:
        return next(self.model.parameters(), torch.empty(0, device=self.device)).device

    def train_step(self, canonical_batch: Mapping[str, Any]) -> LossResult:
        broadcast_buffers(self.model, self.distributed)
        native_batch = self.prepare_batch(canonical_batch, training=True)
        native_batch = move_to_device(native_batch, self.native_device)
        native_output = self.forward_native(native_batch, training=True)
        result = self.compute_loss(native_output, native_batch, canonical_batch)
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
        native_output = self.forward_native(native_batch, training=False)
        predictions = self.decode_predictions(native_output, native_batch, canonical_batch)
        if not isinstance(predictions, list):
            raise TypeError(
                f"{type(self).__name__}.decode_predictions must return a list, "
                f"got {type(predictions).__name__}"
            )
        return predictions

    def configure_optimizer(self) -> torch.optim.Optimizer:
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
            if self.gradient_clip_algorithm == "value":
                torch.nn.utils.clip_grad_value_(self.model.parameters(), float(self.max_grad_norm))
            else:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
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

    def train(self, *, max_steps: int | None = None, epochs: int | None = None) -> TrainSummary:
        if self.train_loader is None:
            raise ValueError("Trainer.train requires a train_loader")
        if not self.optimizers:
            raise ValueError("Trainer.train requires initialized optimizers")
        trainer_cfg = self.config.get("TRAINER", {})
        if max_steps is None:
            value = trainer_cfg.get("MAX_STEPS")
            max_steps = int(value) if value is not None else None
        if epochs is None:
            value = trainer_cfg.get("EPOCHS")
            epochs = int(value) if value is not None else None
        if max_steps is None and epochs is None:
            epochs = 1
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
        torch.save(checkpoint, destination)
        return destination

    def load_checkpoint(self, path: str | Path, *, strict: bool = True) -> Any:
        checkpoint = torch.load(Path(path), map_location=self.device)
        result = self.model.load_state_dict(checkpoint["model"], strict=strict)
        if self.optimizers and "optimizers" in checkpoint:
            if len(checkpoint["optimizers"]) != len(self.optimizers):
                raise ValueError("Checkpoint optimizer count does not match Trainer")
            for optimizer, state in zip(
                self.optimizers, checkpoint["optimizers"], strict=True
            ):
                optimizer.load_state_dict(state)
        elif self.optimizer is not None and "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        if self.schedulers and "schedulers" in checkpoint:
            if len(checkpoint["schedulers"]) != len(self.schedulers):
                raise ValueError("Checkpoint scheduler count does not match Trainer")
            for scheduler, state in zip(
                self.schedulers, checkpoint["schedulers"], strict=True
            ):
                scheduler.load_state_dict(state)
        if checkpoint.get("scaler"):
            self.scaler.load_state_dict(checkpoint["scaler"])
        self.global_step = int(checkpoint.get("global_step", 0))
        return result


__all__ = ["EvaluationSummary", "TrainSummary", "Trainer"]
