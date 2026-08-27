"""CWMDriveVLA lifecycle for the copied official DriveMoE model."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from contextlib import contextmanager
import os
from pathlib import Path
from typing import Any

import torch

from cwmdrivevla.engine import LossResult, Trainer
from cwmdrivevla.engine.optim import CosineAnnealingWarmupRestarts
from cwmdrivevla.utils.config import ModelConfigError, model_config, normalized_config

from .processor import DriveMoEProcessor


_TARGET_PREFIX = "src.model."
_BUNDLED_TARGET_PREFIX = "cwmdrivevla.models.drivemoe.model."


def _rewrite_official_targets(value: Any, omega_conf: Any) -> Any:
    """Point official Hydra model targets at the copied model package."""

    def rewrite(item: Any) -> Any:
        if isinstance(item, Mapping):
            return {key: rewrite(child) for key, child in item.items()}
        if isinstance(item, list):
            return [rewrite(child) for child in item]
        if isinstance(item, str) and item.startswith(_TARGET_PREFIX):
            return _BUNDLED_TARGET_PREFIX + item[len(_TARGET_PREFIX) :]
        return item

    return omega_conf.create(rewrite(omega_conf.to_container(value, resolve=False)))


def _safe_arithmetic(expression: str) -> int | float:
    operators = {
        ast.Add: lambda left, right: left + right,
        ast.Sub: lambda left, right: left - right,
        ast.Mult: lambda left, right: left * right,
        ast.Div: lambda left, right: left / right,
        ast.FloorDiv: lambda left, right: left // right,
        ast.Mod: lambda left, right: left % right,
    }
    unary_operators = {ast.UAdd: lambda value: value, ast.USub: lambda value: -value}

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return operators[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in unary_operators:
            return unary_operators[type(node.op)](evaluate(node.operand))
        raise ValueError("DriveMoE eval resolver only permits numeric arithmetic")

    try:
        return evaluate(ast.parse(str(expression), mode="eval"))
    except (SyntaxError, TypeError) as exc:
        raise ValueError("Invalid DriveMoE arithmetic expression") from exc


@contextmanager
def _working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _resolve_official_config_path(value: str | Path) -> Path:
    """Resolve bundled configs/assets first, then the active working directory."""

    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    bundled = Path(__file__).resolve().parent / path
    return bundled if bundled.is_file() else path.resolve()


def _load_official_checkpoint(model: torch.nn.Module, value: str | Path):
    path = Path(value).expanduser()
    if not path.is_file():
        raise ModelConfigError(f"DriveMoE checkpoint does not exist: {path}")
    data = torch.load(path, weights_only=True, map_location="cpu")
    state_dict = data.get("model", data) if isinstance(data, Mapping) else data
    if not isinstance(state_dict, Mapping):
        raise ModelConfigError(
            f"DriveMoE checkpoint must contain a model state mapping: {path}"
        )
    state_dict = {
        str(name).replace("_orig_mod.", ""): parameter
        for name, parameter in state_dict.items()
    }
    return model.load_state_dict(state_dict, strict=True)


class DriveMoETrainer(Trainer):
    """Preserve DriveMoE native inputs, losses, optimizer groups, and schedules."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        model: torch.nn.Module | None = None,
        processor: DriveMoEProcessor | None = None,
        official_config: Any = None,
        **kwargs: Any,
    ) -> None:
        config = normalized_config(config)
        native_config = model_config(config)
        self.official_config = official_config
        if model is None:
            config_path = native_config.get("OFFICIAL_CONFIG_FILE")
            if not config_path:
                raise ModelConfigError("DriveMoE requires MODEL.OFFICIAL_CONFIG_FILE")
            try:
                from omegaconf import OmegaConf
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise ModelConfigError("DriveMoE requires omegaconf and transformers") from exc
            from .model.DriveMoE.drivemoe import DriveMoE as OfficialDriveMoE
            from .model.DrivePi0.processing import VLAProcessor
            from .processor import _official_image_loader

            working_directory = Path(
                native_config.get("WORKING_DIRECTORY") or Path.cwd()
            ).expanduser()
            with _working_directory(working_directory):
                config_path = _resolve_official_config_path(config_path)
                if not config_path.is_file():
                    raise ModelConfigError(
                        f"DriveMoE official config does not exist: {config_path}"
                    )
                if not OmegaConf.has_resolver("eval"):
                    OmegaConf.register_new_resolver("eval", _safe_arithmetic)
                self.official_config = _rewrite_official_targets(
                    OmegaConf.load(str(config_path)), OmegaConf
                )
                official = self.official_config
                model = OfficialDriveMoE(official, use_ddp=False)
                checkpoint = native_config.get("CHECKPOINT")
                if checkpoint:
                    _load_official_checkpoint(model, checkpoint)
                elif int(official.stage) == 2 and official.get("ckpt_path"):
                    _load_official_checkpoint(model, official.ckpt_path)
                elif bool(official.get("load_pretrained_weights", False)):
                    model.load_pretrained_weights()
                model.tie_action_proprio_weights()
                model.freeze_unused_weights()
                if bool(official.get("lora", False)):
                    model.freeze_non_lora_weights_in_vlm()
                tokenizer = AutoTokenizer.from_pretrained(
                    official.pretrained_model_path, padding_side="right"
                )
                model_processor = VLAProcessor(
                    tokenizer,
                    num_image_tokens=official.vision.config.num_image_tokens,
                    max_seq_len=official.max_seq_len,
                    tokenizer_padding=official.tokenizer_padding,
                )
            processor_config = dict(native_config)
            statistics = processor_config.get("STATISTICS_PATH")
            if statistics:
                processor_config["STATISTICS_PATH"] = str(
                    _resolve_official_config_path(statistics)
                )
            processor_config.setdefault(
                "FLOW_SAMPLING", official.get("flow_sampling", "beta")
            )
            processor_config.setdefault("FLOW_ALPHA", official.get("flow_alpha", 1.5))
            processor_config.setdefault("FLOW_BETA", official.get("flow_beta", 1.0))
            processor_config.setdefault("FLOW_SIG_MIN", official.get("flow_sig_min", 0.001))
            processor = DriveMoEProcessor(
                processor_config,
                native_model=model,
                model_processor=model_processor,
                image_loader=_official_image_loader,
            )
        if processor is None:
            raise ModelConfigError("Injected DriveMoE model also requires processor")
        self.interval_seconds = float(native_config.get("INTERVAL_SECONDS", 0.1))
        trainer_config = dict(config.get("TRAINER", {}))
        max_grad_norm = _value(self.official_config, "max_grad_norm")
        if max_grad_norm is not None:
            trainer_config.setdefault("MAX_GRAD_NORM", float(max_grad_norm))
        updates = _value(self.official_config, "n_updates")
        if updates is not None:
            trainer_config.setdefault("MAX_STEPS", int(updates))
        config["TRAINER"] = trainer_config
        super().__init__(config, model=model, processor=processor, **kwargs)

    def prepare_batch(self, canonical_batch, *, training: bool):
        return self.processor.prepare(canonical_batch, training=training)

    def forward_native(self, native_batch, *, training: bool):
        if training:
            return self.model(**native_batch)
        return self.model.infer_action(**native_batch)

    def compute_loss(self, native_output, native_batch, canonical_batch):
        del native_batch, canonical_batch
        if not isinstance(native_output, (tuple, list)) or len(native_output) != 4:
            raise TypeError("DriveMoE forward must return total/action/camera/scenario losses")
        total, action, camera, scenario = native_output
        if not isinstance(total, torch.Tensor) or total.ndim != 0:
            raise TypeError("DriveMoE total loss must be a scalar tensor")
        metrics = {"action_loss": action.detach()}
        if camera is not None:
            metrics["camera_router_loss"] = camera.detach()
        if scenario is not None:
            metrics["scenario_router_loss"] = scenario.detach()
        return LossResult(total, metrics)

    def decode_predictions(self, native_output, native_batch, canonical_batch):
        del native_batch, canonical_batch
        if not isinstance(native_output, (tuple, list)) or len(native_output) != 3:
            raise TypeError("DriveMoE infer_action must return actions and router logits")
        actions, camera_logits, scenario_logits = native_output
        normalized_actions = torch.as_tensor(actions).detach().float().cpu().numpy()
        trajectories = self.processor.recover_actions(actions).detach().cpu().numpy()
        camera_ids = camera_logits.argmax(dim=-1).detach().cpu().tolist()
        final_scenario = (
            scenario_logits[-1]
            if isinstance(scenario_logits, (list, tuple))
            else scenario_logits
        )
        scenario_ids = final_scenario.argmax(dim=-1).detach().cpu().tolist()
        return [
            {
                "planning": {
                    "trajectory": trajectory,
                    "representation": "absolute",
                    "coordinate_system": "x_forward_y_left_z_up",
                    "interval_seconds": self.interval_seconds,
                },
                "camera_routing": {"class_id": int(camera_id)},
                "scenario_routing": {"class_id": int(scenario_id)},
                "action_prediction": {
                    "action": action,
                    "trajectory": trajectory,
                    "camera_route": int(camera_id),
                    "scenario_route": int(scenario_id),
                },
            }
            for action, trajectory, camera_id, scenario_id in zip(
                normalized_actions, trajectories, camera_ids, scenario_ids, strict=True
            )
        ]

    def _setting(self, name: str, default: Any) -> Any:
        if name in self.model_config:
            return self.model_config[name]
        return _value(self.official_config, name.lower(), default)

    def configure_optimizers(self):
        action_parameters = list(self.model.action_expert_parameters)
        train_vlm = bool(self._setting("TRAIN_VLM", True))
        groups = [
            (
                action_parameters,
                float(self._setting("ACTION_LR", 5e-5)),
                float(self._setting("ACTION_WEIGHT_DECAY", 0.0)),
            )
        ]
        if train_vlm:
            name = (
                "lora_trainable_vlm_parameters"
                if bool(self._setting("LORA", False))
                else "trainable_vlm_parameters"
            )
            groups.append(
                (
                    list(getattr(self.model, name)),
                    float(self._setting("VLM_LR", 5e-5)),
                    float(self._setting("VLM_WEIGHT_DECAY", 0.0)),
                )
            )
        if bool(self.model_config.get("USE_8BIT_OPTIMIZER", True)):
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

    def configure_schedulers(self):
        if self.official_config is None:
            return ()
        names = ["action_lr_scheduler"]
        if len(self.optimizers) == 2:
            names.append("vlm_lr_scheduler")
        schedulers = []
        for optimizer, name in zip(self.optimizers, names, strict=True):
            value = _value(self.official_config, name)
            if value is None:
                continue
            schedulers.append(
                CosineAnnealingWarmupRestarts(
                    optimizer,
                    first_cycle_steps=int(_value(value, "first_cycle_steps")),
                    cycle_mult=1.0,
                    max_lr=optimizer.param_groups[0]["lr"],
                    min_lr=float(_value(value, "min_lr")),
                    warmup_steps=int(_value(value, "warmup_steps")),
                    gamma=1.0,
                )
            )
        return schedulers


def _value(mapping: Any, name: str, default: Any = None) -> Any:
    if mapping is None:
        return default
    if isinstance(mapping, Mapping):
        return mapping.get(name, default)
    getter = getattr(mapping, "get", None)
    if callable(getter):
        return getter(name, default)
    return getattr(mapping, name, default)


__all__ = ["DriveMoETrainer"]
