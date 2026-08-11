"""CWMDriveVLA lifecycle for the copied official AutoVLA model."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cwmdrivevla.engine import LossResult, Trainer
from cwmdrivevla.utils.config import ModelConfigError, model_config, normalized_config

from .processor import AutoVLAActionEncoder, AutoVLAProcessor, AutoVLASFTBatchBuilder


def _resolve_official_config_path(value: str | Path) -> Path:
    """Resolve bundled configs first, then preserve working-directory overrides."""

    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    bundled = Path(__file__).resolve().parent / path
    return bundled if bundled.is_file() else path.resolve()


@contextmanager
def _official_environment(runtime_root: Path, config: Mapping[str, Any]):
    """Run official relative paths from an explicit, reversible directory."""

    working_directory = Path(config.get("WORKING_DIRECTORY") or runtime_root)
    if not working_directory.is_absolute():
        working_directory = runtime_root / working_directory
    working_directory = working_directory.resolve()
    if not working_directory.is_dir():
        raise ModelConfigError(
            f"AutoVLA working directory does not exist: {working_directory}"
        )
    previous = Path.cwd()
    try:
        os.chdir(working_directory)
        yield working_directory
    finally:
        os.chdir(previous)


def _official_config(config: Mapping[str, Any]) -> dict[str, Any]:
    value = config.get("OFFICIAL_CONFIG")
    if isinstance(value, Mapping):
        return _lower_mapping_keys(value)
    path_value = config.get("OFFICIAL_CONFIG_FILE")
    if not path_value:
        raise ModelConfigError(
            "AutoVLA requires MODEL.OFFICIAL_CONFIG or MODEL.OFFICIAL_CONFIG_FILE"
        )
    path = _resolve_official_config_path(str(path_value))
    if not path.is_file():
        raise ModelConfigError(f"AutoVLA official config does not exist: {path}")
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        import yaml
    except ImportError as exc:
        raise ModelConfigError("PyYAML is required to read AutoVLA YAML config") from exc
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ModelConfigError(f"AutoVLA official config must be a mapping: {path}")
    return value


def _lower_mapping_keys(value: Mapping[str, Any]) -> dict[str, Any]:
    def convert(item: Any) -> Any:
        if isinstance(item, Mapping):
            return {str(key).lower(): convert(child) for key, child in item.items()}
        if isinstance(item, list):
            return [convert(child) for child in item]
        if isinstance(item, tuple):
            return tuple(convert(child) for child in item)
        return item

    return convert(value)


def _strip_checkpoint_prefixes(
    state_dict: Mapping[str, Any], prefixes: tuple[str, ...]
) -> dict[str, Any]:
    stripped: dict[str, Any] = {}
    for raw_name, value in state_dict.items():
        name = str(raw_name)
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if name.startswith(prefix):
                    name = name[len(prefix) :]
                    changed = True
                    break
        stripped[name] = value
    return stripped


def _matching_state_keys(module: torch.nn.Module, state_dict: Mapping[str, Any]) -> int:
    expected = module.state_dict()
    return sum(
        1
        for name, value in state_dict.items()
        if (target := expected.get(str(name))) is not None
        and (not hasattr(value, "shape") or tuple(value.shape) == tuple(target.shape))
    )


class AutoVLATrainer(Trainer):
    """Adapt canonical batches around the native AutoVLA Lightning module."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        model: torch.nn.Module | None = None,
        processor: AutoVLAProcessor | None = None,
        official_config: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        config = normalized_config(config)
        native_config = model_config(config)
        self.stage = str(native_config.get("STAGE", "sft")).lower()
        if self.stage not in {"sft", "rft", "grpo"}:
            raise ModelConfigError("AutoVLA MODEL.STAGE must be sft or rft/grpo")
        self.official_config = (
            dict(official_config) if official_config is not None else None
        )
        working_root = Path.cwd()
        if model is None:
            from .autovla import GRPOAutoVLA, SFTAutoVLA

            with _official_environment(working_root, native_config):
                self.official_config = _official_config(native_config)
                constructor = SFTAutoVLA if self.stage == "sft" else GRPOAutoVLA
                model = constructor(self.official_config)
        if processor is None:
            action_encoder = None
            builder = None
            if self.official_config is not None:
                with _official_environment(working_root, native_config):
                    codebook = self.official_config.get("model", {}).get(
                        "codebook_cache_path"
                    )
                    if codebook:
                        action_encoder = AutoVLAActionEncoder(codebook)
                    if self.stage == "sft":
                        builder = AutoVLASFTBatchBuilder(
                            getattr(model, "autovla", model), self.official_config
                        )
            processor = AutoVLAProcessor(
                native_config,
                training_batch_builder=builder,
                action_encoder=action_encoder,
            )
        trainer_config = dict(config.get("TRAINER", {}))
        training = (self.official_config or {}).get("training", {})
        trainer_config.setdefault(
            "GRADIENT_ACCUMULATION_STEPS",
            int(training.get("accumulate_grad_batches", 1)),
        )
        trainer_config.setdefault("AMP", True)
        trainer_config.setdefault("AMP_DTYPE", "bfloat16")
        trainer_config.setdefault("MODEL_DTYPE", "bfloat16")
        trainer_config.setdefault("MAX_GRAD_NORM", 1.0)
        trainer_config.setdefault("GRADIENT_CLIP_ALGORITHM", "value")
        config["TRAINER"] = trainer_config
        self.interval_seconds = float(native_config.get("INTERVAL_SECONDS", 0.5))
        self.coordinate_system = str(
            native_config.get("COORDINATE_SYSTEM", "x_forward_y_left_z_up")
        )
        self.checkpoint_report: dict[str, Any] | None = None
        super().__init__(config, model=model, processor=processor, **kwargs)
        core = self.prediction_model
        if hasattr(core, "device"):
            core.device = self.native_device
        checkpoint = native_config.get("CHECKPOINT")
        if checkpoint:
            self.checkpoint_report = self._load_official_checkpoint(
                checkpoint,
                strict=bool(native_config.get("CHECKPOINT_STRICT", False)),
            )

    @property
    def prediction_model(self) -> Any:
        return getattr(self.model, "autovla", self.model)

    def _load_official_checkpoint(
        self, value: str | Path, *, strict: bool
    ) -> dict[str, Any]:
        path = Path(value).expanduser()
        if not path.is_file():
            raise ModelConfigError(f"AutoVLA checkpoint does not exist: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state_dict = (
            checkpoint.get("state_dict", checkpoint)
            if isinstance(checkpoint, Mapping)
            else checkpoint
        )
        if not isinstance(state_dict, Mapping):
            raise ModelConfigError(
                f"AutoVLA checkpoint must contain a state_dict mapping: {path}"
            )
        core = self.prediction_model
        candidates = [
            ("native_model", self.model, dict(state_dict)),
            (
                "native_model",
                self.model,
                _strip_checkpoint_prefixes(state_dict, ("module.", "model.")),
            ),
            ("prediction_model", core, dict(state_dict)),
            (
                "prediction_model",
                core,
                _strip_checkpoint_prefixes(
                    state_dict, ("module.", "model.", "autovla.", "drivevla.")
                ),
            ),
        ]
        target_name, target, selected = max(
            candidates,
            key=lambda candidate: _matching_state_keys(candidate[1], candidate[2]),
        )
        matched = _matching_state_keys(target, selected)
        if matched == 0:
            raise ModelConfigError(
                f"AutoVLA checkpoint {path} has no parameters matching the official model"
            )
        result = target.load_state_dict(selected, strict=strict)
        return {
            "path": str(path),
            "target": target_name,
            "matched": matched,
            "missing": len(result.missing_keys),
            "unexpected": len(result.unexpected_keys),
        }

    def prepare_batch(self, canonical_batch, *, training: bool):
        native = self.processor.prepare(canonical_batch, training=training)
        if training and self.stage in {"rft", "grpo"}:
            if len(native["input_features"]) != 1:
                raise ValueError("Official AutoVLA RFT supports batch size 1")
            return {
                "input_features": native["input_features"][0],
                "token": native["sample_id"][0],
            }
        return native

    def forward_native(self, native_batch, *, training: bool):
        if training:
            return self.model.training_step(native_batch)
        return [
            self.prediction_model.predict(feature)
            for feature in native_batch["input_features"]
        ]

    def compute_loss(self, native_output, native_batch, canonical_batch):
        del native_batch, canonical_batch
        if isinstance(native_output, Mapping):
            loss = native_output.get("loss")
            if loss is None:
                raise TypeError("AutoVLA native training output has no loss")
            metrics = {
                str(key): value.detach() if hasattr(value, "detach") else value
                for key, value in native_output.items()
                if key != "loss" and getattr(value, "ndim", 0) == 0
            }
        else:
            loss, metrics = native_output, {}
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
            raise TypeError("AutoVLA native training_step must return a scalar tensor loss")
        return LossResult(loss, metrics)

    def decode_predictions(self, native_output, native_batch, canonical_batch):
        del native_batch, canonical_batch
        predictions = []
        for value in native_output:
            if not isinstance(value, (tuple, list)) or len(value) != 2:
                raise TypeError("AutoVLA predict must return (trajectory, generated_text)")
            trajectory, text = value
            if hasattr(trajectory, "detach"):
                trajectory = trajectory.detach().cpu().numpy()
            trajectory = np.asarray(trajectory, dtype=np.float32)
            if trajectory.ndim != 2 or trajectory.shape[1] < 2:
                raise ValueError(
                    f"AutoVLA trajectory must have shape (T, >=2), got {trajectory.shape}"
                )
            predictions.append(
                {
                    "planning": {
                        "trajectory": trajectory,
                        "representation": "absolute",
                        "coordinate_system": self.coordinate_system,
                        "interval_seconds": self.interval_seconds,
                    },
                    "language": {"answer": str(text)},
                }
            )
        return predictions

    def configure_optimizers(self):
        configure = getattr(self.model, "configure_optimizers", None)
        if not callable(configure):
            self._official_schedulers = ()
            return super().configure_optimizers()
        configured: Any = configure()
        if isinstance(configured, torch.optim.Optimizer):
            self._official_schedulers = ()
            return configured
        if isinstance(configured, dict):
            optimizer = configured.get("optimizer")
            scheduler = configured.get("lr_scheduler")
            if not isinstance(optimizer, torch.optim.Optimizer):
                raise TypeError("AutoVLA optimizer dictionary has no optimizer")
            self._official_schedulers = self._schedulers(scheduler)
            return optimizer
        if isinstance(configured, tuple) and configured and isinstance(configured[0], list):
            optimizers = configured[0]
            if not optimizers or not all(
                isinstance(value, torch.optim.Optimizer) for value in optimizers
            ):
                raise TypeError("AutoVLA returned invalid optimizers")
            self._official_schedulers = self._schedulers(
                configured[1] if len(configured) > 1 else None
            )
            return optimizers
        if isinstance(configured, list) and configured and all(
            isinstance(value, torch.optim.Optimizer) for value in configured
        ):
            self._official_schedulers = ()
            return configured
        raise TypeError("Unsupported AutoVLA configure_optimizers result")

    @staticmethod
    def _schedulers(value: Any) -> tuple[Any, ...]:
        if value is None:
            return ()
        values = value if isinstance(value, (list, tuple)) else [value]
        schedulers = []
        for item in values:
            if isinstance(item, dict):
                if str(item.get("interval", "step")) != "step":
                    raise ValueError("AutoVLA only supports step-interval schedulers")
                item = item.get("scheduler")
            if item is None or not callable(getattr(item, "step", None)):
                raise TypeError("AutoVLA returned an invalid scheduler")
            schedulers.append(item)
        return tuple(schedulers)

    def configure_schedulers(self):
        return getattr(self, "_official_schedulers", ())


__all__ = ["AutoVLATrainer"]
