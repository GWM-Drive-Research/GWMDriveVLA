"""Thin framework model entry for the preserved official DriveMoE package."""

from __future__ import annotations

import ast
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
import inspect
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cwmdrivevla.engine.contracts import LossResult
from cwmdrivevla.models.base import BaseModel
from cwmdrivevla.utils.config import ModelConfigError, model_config, normalized_config

from .normalization import load_statistics, recover_actions


_TARGET_PREFIX = "src.model."
_BUNDLED_TARGET_PREFIX = "cwmdrivevla.models.drivemoe.model."
_OWN_EVAL_RESOLVERS: dict[Any, Any] = {}
_MISSING = object()
_FRAMEWORK_METADATA_KEYS = frozenset(
    {"schema_version", "model", "stage", "horizon_steps", "cond_steps"}
)
_OFFICIAL_METADATA_KEYS = ("stage", "horizon_steps", "cond_steps")


def _value(mapping: Any, name: str, default: Any = None) -> Any:
    if mapping is None:
        return default
    if isinstance(mapping, Mapping):
        return mapping.get(name, default)
    getter = getattr(mapping, "get", None)
    if callable(getter):
        return getter(name, default)
    return getattr(mapping, name, default)


def _set_value(mapping: Any, name: str, value: Any) -> None:
    try:
        mapping[name] = value
    except (TypeError, KeyError):
        setattr(mapping, name, value)


def _rewrite_official_targets(value: Any, omega_conf: Any) -> Any:
    """Rewrite only official model targets, retaining unresolved interpolation."""

    def rewrite(item: Any) -> Any:
        if isinstance(item, Mapping):
            return {key: rewrite(child) for key, child in item.items()}
        if isinstance(item, list):
            return [rewrite(child) for child in item]
        if isinstance(item, str) and item.startswith(_TARGET_PREFIX):
            return _BUNDLED_TARGET_PREFIX + item[len(_TARGET_PREFIX) :]
        return item

    plain = omega_conf.to_container(value, resolve=False)
    return omega_conf.create(rewrite(plain))


def _safe_arithmetic(expression: str) -> int | float:
    operators = {
        ast.Add: lambda left, right: left + right,
        ast.Sub: lambda left, right: left - right,
        ast.Mult: lambda left, right: left * right,
        ast.Div: lambda left, right: left / right,
        ast.FloorDiv: lambda left, right: left // right,
        ast.Mod: lambda left, right: left % right,
    }
    unary = {ast.UAdd: lambda value: value, ast.USub: lambda value: -value}

    def evaluate(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return operators[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in unary:
            return unary[type(node.op)](evaluate(node.operand))
        raise ValueError("DriveMoE eval resolver only permits numeric arithmetic")

    try:
        return evaluate(ast.parse(str(expression), mode="eval"))
    except (SyntaxError, TypeError) as exc:
        raise ValueError("DriveMoE eval resolver only permits numeric arithmetic") from exc


@contextmanager
def _working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _package_or_working_path(value: str | Path, working: Path) -> Path:
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path.resolve()
    bundled = Path(__file__).resolve().parent / path
    if bundled.exists():
        return bundled.resolve()
    return (working / path).resolve()


def _load_official_configuration(
    native_config: Mapping[str, Any],
) -> tuple[dict[str, Any], Any]:
    """Load and path-normalize one official config in a restored cwd scope."""

    native = dict(native_config)
    value = native.get("OFFICIAL_CONFIG_FILE")
    if not value:
        raise ModelConfigError("DriveMoE requires MODEL.OFFICIAL_CONFIG_FILE")
    working = Path(native.get("WORKING_DIRECTORY") or Path.cwd()).expanduser().resolve()
    if not working.is_dir():
        raise ModelConfigError(f"DriveMoE working directory does not exist: {working}")
    try:
        from omegaconf import OmegaConf
    except ImportError as exc:
        raise ModelConfigError("DriveMoE construction requires omegaconf") from exc

    if OmegaConf.has_resolver("eval"):
        current_resolver = OmegaConf._get_resolver("eval")
        owned_resolver = _OWN_EVAL_RESOLVERS.get(OmegaConf, _MISSING)
        if owned_resolver is _MISSING or current_resolver is not owned_resolver:
            raise ModelConfigError(
                "DriveMoE found a foreign global OmegaConf eval resolver; refusing to trust it"
            )
    else:
        OmegaConf.register_new_resolver("eval", _safe_arithmetic)
        current_resolver = OmegaConf._get_resolver("eval")
        if current_resolver is None:
            raise ModelConfigError("DriveMoE could not register its OmegaConf eval resolver")
        _OWN_EVAL_RESOLVERS[OmegaConf] = current_resolver

    with _working_directory(working):
        config_path = _package_or_working_path(value, working)
        if not config_path.is_file():
            raise ModelConfigError(
                f"DriveMoE official config does not exist: {config_path}"
            )
        official = _rewrite_official_targets(OmegaConf.load(str(config_path)), OmegaConf)

        native["WORKING_DIRECTORY"] = str(working)
        native["OFFICIAL_CONFIG_FILE"] = str(config_path)
        for name in ("CHECKPOINT", "STATISTICS_PATH"):
            path_value = native.get(name)
            if path_value:
                native[name] = str(_package_or_working_path(path_value, working))
        for name in (
            "pretrained_model_path",
            "tokenizer_path",
            "checkpoint_path",
            "ckpt_path",
            "resume_checkpoint_path",
        ):
            path_value = _value(official, name)
            if path_value:
                _set_value(
                    official,
                    name,
                    str(_package_or_working_path(path_value, working)),
                )

    overrides = {
        "TRAIN_VLM": "train_vlm",
        "LORA": "lora",
        "QUANTIZE": "quantize",
        "ACTION_LR": "action_lr",
        "ACTION_WEIGHT_DECAY": "action_weight_decay",
        "VLM_LR": "vlm_lr",
        "VLM_WEIGHT_DECAY": "vlm_weight_decay",
    }
    for framework_name, official_name in overrides.items():
        if framework_name in native:
            _set_value(official, official_name, native[framework_name])
    return native, official


def _build_native_model(official_config: Any) -> torch.nn.Module:
    from .model.DriveMoE.drivemoe import DriveMoE as OfficialDriveMoE

    return OfficialDriveMoE(official_config, use_ddp=False)


def _build_model_processor(official_config: Any) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ModelConfigError("DriveMoE construction requires transformers") from exc
    from .model.DrivePi0.processing import VLAProcessor

    pretrained = _value(official_config, "tokenizer_path") or _value(
        official_config, "pretrained_model_path"
    )
    tokenizer = AutoTokenizer.from_pretrained(pretrained, padding_side="right")
    vision = _value(official_config, "vision")
    vision_config = _value(vision, "config")
    return VLAProcessor(
        tokenizer,
        num_image_tokens=_value(vision_config, "num_image_tokens"),
        max_seq_len=_value(official_config, "max_seq_len"),
        tokenizer_padding=_value(official_config, "tokenizer_padding"),
    )


def _read_safetensors_directory(path: str | Path) -> dict[str, torch.Tensor]:
    source = Path(path).expanduser()
    if not source.is_dir():
        raise ModelConfigError(f"DriveMoE PaliGemma directory does not exist: {source}")
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ModelConfigError("DriveMoE PaliGemma loading requires safetensors") from exc
    values: dict[str, torch.Tensor] = {}
    for file_path in sorted(source.glob("*.safetensors")):
        with safe_open(file_path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in values:
                    raise ModelConfigError(f"Duplicate PaliGemma tensor key: {key}")
                values[key] = handle.get_tensor(key)
    return values


def _integer_field(metadata: Mapping[str, Any], name: str) -> int:
    value = metadata.get(name)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ModelConfigError(f"DriveMoE checkpoint {name} must be an integer")
    return value


def _framework_metadata(metadata: Mapping[str, Any]) -> tuple[int, int, int]:
    if set(metadata) != _FRAMEWORK_METADATA_KEYS:
        raise ModelConfigError(
            "DriveMoE framework metadata must contain exactly schema_version, model, "
            "stage, horizon_steps, and cond_steps"
        )
    if _integer_field(metadata, "schema_version") != 1:
        raise ModelConfigError("Unsupported DriveMoE checkpoint schema_version")
    if metadata.get("model") != "drivemoe":
        raise ModelConfigError("DriveMoE checkpoint model must be 'drivemoe'")
    return tuple(_integer_field(metadata, name) for name in _OFFICIAL_METADATA_KEYS)


def _official_metadata(metadata: Mapping[str, Any]) -> tuple[int, int, int]:
    missing = [name for name in _OFFICIAL_METADATA_KEYS if name not in metadata]
    if missing:
        raise ModelConfigError(
            "DriveMoE official checkpoint metadata is missing " + ", ".join(missing)
        )
    return tuple(_integer_field(metadata, name) for name in _OFFICIAL_METADATA_KEYS)


class DriveMoEModel(BaseModel):
    """Own DriveMoE construction and computation while retaining native identity."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        native_model: torch.nn.Module,
        model_processor: Any,
        official_config: Any,
        statistics: Mapping[str, Any] | str | Path,
    ) -> None:
        super().__init__(config)
        self.native_model = native_model
        self.model_processor = model_processor
        self.official_config = official_config
        self.statistics = load_statistics(statistics)
        self.allow_legacy_metadata_free_framework_checkpoint = bool(
            self.model_config.get(
                "ALLOW_LEGACY_METADATA_FREE_FRAMEWORK_CHECKPOINT", False
            )
        )
        self.stage = self._required_current_integer("stage")
        self.horizon_steps = self._required_current_integer("horizon_steps")
        self.cond_steps = self._required_current_integer("cond_steps")
        self.interval_seconds = float(self.model_config.get("INTERVAL_SECONDS", 0.1))
        self._apply_effective_overrides()

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        device: torch.device,
        distributed: Any,
    ) -> "DriveMoEModel":
        del device, distributed
        normalized = normalized_config(config)
        native_config, official = _load_official_configuration(model_config(normalized))
        for framework_name, official_name in {
            "TRAIN_VLM": "train_vlm",
            "LORA": "lora",
            "QUANTIZE": "quantize",
            "ACTION_LR": "action_lr",
            "ACTION_WEIGHT_DECAY": "action_weight_decay",
            "VLM_LR": "vlm_lr",
            "VLM_WEIGHT_DECAY": "vlm_weight_decay",
        }.items():
            if framework_name in native_config:
                _set_value(official, official_name, native_config[framework_name])
        for setting in ("lora", "quantize"):
            if bool(_value(official, setting, False)):
                raise ModelConfigError(
                    f"DriveMoE model {setting} is unsupported by the pinned official source"
                )
        mode = str(normalized.get("RUN", {}).get("MODE", "train")).lower()
        training = mode == "train"
        stage_value = _value(official, "stage")
        if not isinstance(stage_value, int) or isinstance(stage_value, bool):
            raise ModelConfigError("DriveMoE official stage must be an integer")
        explicit = native_config.get("CHECKPOINT")
        selected_kind: str
        selected_path: Any
        selected_context: str | None
        if training and explicit:
            selected_kind, selected_path, selected_context = (
                "checkpoint",
                explicit,
                "initializer",
            )
        elif training and stage_value == 1 and bool(
            _value(official, "load_pretrained_weights", False)
        ):
            selected_kind, selected_path, selected_context = (
                "paligemma",
                _value(official, "pretrained_model_path"),
                None,
            )
        elif training and stage_value == 2 and _value(official, "ckpt_path"):
            selected_kind, selected_path, selected_context = (
                "checkpoint",
                _value(official, "ckpt_path"),
                "initializer",
            )
        elif not training and stage_value == 2 and (
            explicit or _value(official, "checkpoint_path")
        ):
            selected_kind, selected_path, selected_context = (
                "checkpoint",
                explicit or _value(official, "checkpoint_path"),
                "evaluation",
            )
        elif training:
            raise ModelConfigError(
                f"DriveMoE Stage {stage_value} training requires exactly one valid initializer"
            )
        else:
            raise ModelConfigError("DriveMoE evaluation requires a Stage 2 checkpoint")
        selected_source = Path(str(selected_path)).expanduser()
        if selected_kind == "checkpoint" and not selected_source.is_file():
            raise ModelConfigError(f"DriveMoE checkpoint does not exist: {selected_source}")
        if selected_kind == "paligemma" and not selected_source.is_dir():
            raise ModelConfigError(
                f"DriveMoE PaliGemma directory does not exist: {selected_source}"
            )
        native = _build_native_model(official)
        statistics_value = native_config.get("STATISTICS") or native_config.get(
            "STATISTICS_PATH"
        )
        if statistics_value is None:
            raise ModelConfigError(
                "DriveMoE requires MODEL.STATISTICS or MODEL.STATISTICS_PATH"
            )
        model = cls(
            normalized,
            native_model=native,
            model_processor=None,
            official_config=official,
            statistics=load_statistics(statistics_value),
        )
        if training:
            if selected_kind == "paligemma":
                model.load_paligemma_initializer(selected_source)
            else:
                model.load_official_checkpoint(
                    selected_source, context=str(selected_context)
                )
            native.tie_action_proprio_weights()
            native.freeze_unused_weights()
        else:
            model.load_official_checkpoint(selected_source, context="evaluation")
            native.freeze_all_weights()
        model.model_processor = _build_model_processor(official)
        return model

    def _apply_effective_overrides(self) -> None:
        overrides = {
            "TRAIN_VLM": "train_vlm",
            "LORA": "lora",
            "QUANTIZE": "quantize",
            "ACTION_LR": "action_lr",
            "ACTION_WEIGHT_DECAY": "action_weight_decay",
            "VLM_LR": "vlm_lr",
            "VLM_WEIGHT_DECAY": "vlm_weight_decay",
        }
        for framework_name, official_name in overrides.items():
            if framework_name in self.model_config:
                _set_value(
                    self.official_config,
                    official_name,
                    self.model_config[framework_name],
                )

    def _required_current_integer(self, name: str) -> int:
        value = _value(self.official_config, name)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ModelConfigError(f"DriveMoE official {name} must be an integer")
        return value

    def _official_value(self, name: str, default: Any = None) -> Any:
        return _value(self.official_config, name, default)

    @staticmethod
    def _ordered_unique(parameters: Any) -> tuple[torch.nn.Parameter, ...]:
        output: list[torch.nn.Parameter] = []
        seen: set[int] = set()
        for parameter in parameters:
            if not isinstance(parameter, torch.nn.Parameter):
                raise ModelConfigError("DriveMoE parameter policy returned a non-Parameter")
            identity = id(parameter)
            if identity not in seen:
                seen.add(identity)
                output.append(parameter)
        return tuple(output)

    @property
    def action_expert_parameters(self) -> tuple[torch.nn.Parameter, ...]:
        native = self.native_model
        official = getattr(type(native), "action_expert_parameters", None)
        if isinstance(official, property):
            return self._ordered_unique(official.__get__(native, type(native)))
        joint = native.joint_model
        mixtures = joint.mixtures
        action_router = getattr(native, "action_router", None) or getattr(
            joint, "action_router"
        )
        parameters = (
            *native.action_encoder.parameters(),
            *native.action_decoder.parameters(),
            *native.proprio_encoder.parameters(),
            *mixtures["action"].parameters(),
            *action_router.parameters(),
            *mixtures["proprio"].parameters(),
        )
        return self._ordered_unique(parameters)

    @property
    def trainable_vlm_parameters(self) -> tuple[torch.nn.Parameter, ...]:
        injected = getattr(self, "_trainable_vlm_parameters", None)
        if injected is not None:
            return self._ordered_unique(injected)
        native = self.native_model
        official = getattr(type(native), "trainable_vlm_parameters", None)
        if isinstance(official, property):
            return self._ordered_unique(official.__get__(native, type(native)))
        parameters = (
            *native.vision_tower.parameters(),
            *native.multi_modal_projector.parameters(),
            *native.camera_router.parameters(),
            *native.view_embeddings.parameters(),
            *native.trainable_gemma_parameters,
        )
        return self._ordered_unique(parameters)

    def get_checkpoint_metadata(self) -> Mapping[str, Any]:
        return {
            "schema_version": 1,
            "model": "drivemoe",
            "stage": self.stage,
            "horizon_steps": self.horizon_steps,
            "cond_steps": self.cond_steps,
        }

    def validate_checkpoint_metadata(
        self, metadata: Mapping[str, Any] | None, *, context: str
    ) -> None:
        if context == "framework":
            if metadata is None:
                if self.allow_legacy_metadata_free_framework_checkpoint:
                    return
                raise ModelConfigError(
                    "DriveMoE metadata-free framework checkpoints require the explicit "
                    "legacy compatibility gate"
                )
            if not isinstance(metadata, Mapping):
                raise ModelConfigError("DriveMoE checkpoint metadata must be a mapping")
            values = _framework_metadata(metadata)
        else:
            if not isinstance(metadata, Mapping):
                raise ModelConfigError("DriveMoE checkpoint metadata must be a mapping")
            values = (
                _framework_metadata(metadata)
                if "schema_version" in metadata or "model" in metadata
                else _official_metadata(metadata)
            )
        stage, horizon, conditioning = values
        if context == "initializer":
            if stage != 1:
                raise ModelConfigError("DriveMoE initializer must be Stage 1")
            return
        if context in {"framework", "evaluation"}:
            if context == "evaluation" and stage != 2:
                raise ModelConfigError("DriveMoE evaluation checkpoint must be Stage 2")
            if (stage, horizon, conditioning) != (
                self.stage,
                self.horizon_steps,
                self.cond_steps,
            ):
                raise ModelConfigError(
                    "DriveMoE checkpoint metadata does not match current stage/horizon/conditioning"
                )
            return
        raise ModelConfigError(f"Unknown DriveMoE checkpoint context: {context}")

    def load_official_checkpoint(self, path: str | Path, *, context: str) -> Any:
        source = Path(path).expanduser()
        if not source.is_file():
            raise ModelConfigError(f"DriveMoE checkpoint does not exist: {source}")
        checkpoint = torch.load(source, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, Mapping):
            raise ModelConfigError("DriveMoE checkpoint must be a mapping")
        official_present = any(name in checkpoint for name in _OFFICIAL_METADATA_KEYS)
        framework_present = "model_metadata" in checkpoint
        official_values = _official_metadata(checkpoint) if official_present else None
        framework_value = checkpoint.get("model_metadata")
        if framework_present and not isinstance(framework_value, Mapping):
            raise ModelConfigError("DriveMoE model_metadata must be a mapping")
        framework_values = (
            _framework_metadata(framework_value) if framework_present else None
        )
        if (
            official_values is not None
            and framework_values is not None
            and official_values != framework_values
        ):
            raise ModelConfigError("DriveMoE official/framework metadata conflict")
        metadata = framework_value if framework_present else (
            {name: checkpoint[name] for name in _OFFICIAL_METADATA_KEYS}
            if official_present
            else None
        )
        if metadata is None:
            raise ModelConfigError("DriveMoE official checkpoint requires metadata")
        self.validate_checkpoint_metadata(metadata, context=context)
        state = checkpoint.get("model")
        if not isinstance(state, Mapping):
            raise ModelConfigError("DriveMoE checkpoint model must be a mapping")
        stripped: OrderedDict[str, Any] = OrderedDict()
        for name, value in state.items():
            normalized_name = str(name).removeprefix("_orig_mod.")
            if normalized_name in stripped:
                raise ModelConfigError(
                    "DriveMoE checkpoint key normalization produced a duplicate "
                    f"collision for {normalized_name}"
                )
            stripped[normalized_name] = value
        expected = self.native_model.state_dict()
        if set(stripped) != set(expected):
            missing = sorted(set(expected) - set(stripped))
            extra = sorted(set(stripped) - set(expected))
            raise ModelConfigError(
                f"DriveMoE checkpoint key mismatch: missing={missing[:5]}, extra={extra[:5]}"
            )
        for name, value in stripped.items():
            if not isinstance(value, torch.Tensor):
                raise ModelConfigError(f"DriveMoE checkpoint tensor {name} is not a Tensor")
            if value.shape != expected[name].shape:
                raise ModelConfigError(
                    f"DriveMoE checkpoint shape mismatch for {name}: "
                    f"expected {tuple(expected[name].shape)}, got {tuple(value.shape)}"
                )
        return self.load_state_dict(stripped, strict=True)

    def load_paligemma_initializer(self, path: str | Path) -> None:
        tensors = _read_safetensors_directory(path)
        components: list[tuple[str, torch.nn.Module, str, str]] = [
            (
                "embedding",
                self.native_model.embed_tokens,
                "language_model.model.embed_tokens.",
                "",
            ),
            ("vision", self.native_model.vision_tower, "vision_tower.", ""),
            (
                "projector",
                self.native_model.multi_modal_projector,
                "multi_modal_projector.",
                "",
            ),
            (
                "language mixture",
                self.native_model.joint_model.mixtures["vlm"],
                "language_model.model.",
                "",
            ),
        ]
        prepared: list[tuple[torch.nn.Module, OrderedDict[str, torch.Tensor], bool]] = []
        for label, component, source_prefix, _ in components:
            target = component.state_dict()
            selected: OrderedDict[str, torch.Tensor] = OrderedDict()
            for local_name, current in target.items():
                if label == "language mixture" and "lora_" in local_name:
                    continue
                source_name = source_prefix + local_name
                value = tensors.get(source_name)
                if not isinstance(value, torch.Tensor):
                    raise ModelConfigError(
                        f"DriveMoE PaliGemma requires complete {label} coverage; "
                        f"missing {source_name}"
                    )
                if value.shape != current.shape:
                    raise ModelConfigError(
                        f"DriveMoE PaliGemma shape mismatch for {source_name}: "
                        f"expected {tuple(current.shape)}, got {tuple(value.shape)}"
                    )
                selected[local_name] = value
            prepared.append((component, selected, label != "language mixture"))
        for component, state, strict in prepared:
            component.load_state_dict(state, strict=strict)

    def forward(self, native_batch: Mapping[str, Any]) -> Any:
        if self.training:
            return self.native_model(**native_batch)
        return self.native_model.infer_action(**native_batch)

    def infer_action(self, **native_batch: Any) -> Any:
        return self.native_model.infer_action(**native_batch)

    def get_loss(self, output: Any, batch: Any) -> LossResult:
        del batch
        if not isinstance(output, (tuple, list)) or len(output) != 4:
            raise TypeError("DriveMoE forward must return four losses")
        total, action, camera, scenario = output
        if not isinstance(total, torch.Tensor) or total.ndim != 0:
            raise TypeError("DriveMoE total loss must be a scalar tensor")
        metrics = {"action_loss": action.detach()}
        if camera is not None:
            metrics["camera_router_loss"] = camera.detach()
        if scenario is not None:
            metrics["scenario_router_loss"] = scenario.detach()
        return LossResult(total, metrics)

    def get_predictions(
        self, output: Any, batch: Any, canonical_batch: Any = None
    ) -> list[dict[str, Any]]:
        del batch, canonical_batch
        if not isinstance(output, (tuple, list)) or len(output) != 3:
            raise TypeError("DriveMoE infer_action must return actions and router logits")
        actions, camera_logits, scenario_logits = output
        normalized = torch.as_tensor(actions).detach().float().cpu().numpy()
        trajectories = (
            recover_actions(actions, self.statistics).detach().float().cpu().numpy()
        )
        camera_ids = camera_logits.argmax(dim=-1).detach().cpu().tolist()
        final_scenario = (
            scenario_logits[-1]
            if isinstance(scenario_logits, (tuple, list))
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
                normalized, trajectories, camera_ids, scenario_ids, strict=True
            )
        ]

    def get_trainer_defaults(self) -> Mapping[str, Any]:
        defaults: dict[str, Any] = {}
        updates = self._official_value("n_updates")
        max_grad_norm = self._official_value("max_grad_norm")
        if updates is not None:
            defaults["MAX_STEPS"] = int(updates)
        if max_grad_norm is not None:
            defaults["MAX_GRAD_NORM"] = float(max_grad_norm)
        return defaults

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        return self.native_model.state_dict(
            destination=destination, prefix=prefix, keep_vars=keep_vars
        )

    def load_state_dict(self, state_dict, strict=True, assign=False):
        loader = self.native_model.load_state_dict
        if "assign" in inspect.signature(loader).parameters:
            return loader(state_dict, strict=strict, assign=assign)
        return loader(state_dict, strict=strict)


Model = DriveMoEModel


__all__ = ["DriveMoEModel", "Model"]
