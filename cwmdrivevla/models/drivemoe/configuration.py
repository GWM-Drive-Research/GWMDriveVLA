"""Compile public DriveMoE experiment configuration into OmegaConf."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from cwmdrivevla.utils.config import ModelConfigError, normalized_config


_TARGET_PREFIX = "src.model."
_BUNDLED_TARGET_PREFIX = "cwmdrivevla.models.drivemoe.model."
_OWN_EVAL_RESOLVERS: dict[Any, Any] = {}
_MISSING = object()
_REMOVED_FIELDS = ("OFFICIAL_CONFIG_FILE", "WORKING_DIRECTORY")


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


def _lower(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key).lower(): _lower(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_lower(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_lower(item) for item in value)
    return deepcopy(value)


def _rewrite_official_targets(value: Any, omega_conf: Any) -> Any:
    """Rewrite only pinned upstream model targets, retaining interpolation."""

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


def _register_safe_eval_resolver(omega_conf: Any) -> None:
    if omega_conf.has_resolver("eval"):
        current = omega_conf._get_resolver("eval")
        owned = _OWN_EVAL_RESOLVERS.get(omega_conf, _MISSING)
        if owned is _MISSING or current is not owned:
            raise ModelConfigError(
                "DriveMoE found a foreign global OmegaConf eval resolver; refusing to trust it"
            )
        return
    omega_conf.register_new_resolver("eval", _safe_arithmetic)
    current = omega_conf._get_resolver("eval")
    if current is None:
        raise ModelConfigError("DriveMoE could not register its OmegaConf eval resolver")
    _OWN_EVAL_RESOLVERS[omega_conf] = current


def _asset_path(value: Any, asset_root: Path) -> str:
    path = Path(str(value)).expanduser()
    return str(path.resolve() if path.is_absolute() else (asset_root / path).resolve())


def compile_drivemoe_config(config: Mapping[str, Any]) -> tuple[dict[str, Any], Any]:
    """Compile inline ``MODEL.CONFIG`` and resolve all external asset paths."""

    value = normalized_config(config)
    model = value.get("MODEL")
    if not isinstance(model, Mapping):
        raise ModelConfigError("DriveMoE requires MODEL configuration")
    removed = [name for name in _REMOVED_FIELDS if name in model]
    if removed:
        raise ModelConfigError(
            "DriveMoE no longer accepts "
            + ", ".join(f"MODEL.{name}" for name in removed)
            + "; put the effective graph under MODEL.CONFIG"
        )
    asset_root_value = model.get("ASSET_ROOT")
    if not asset_root_value:
        raise ModelConfigError("DriveMoE requires MODEL.ASSET_ROOT")
    asset_root = Path(str(asset_root_value)).expanduser().resolve()
    if not asset_root.is_dir():
        raise ModelConfigError(f"DriveMoE asset root does not exist: {asset_root}")
    public = model.get("CONFIG")
    if not isinstance(public, Mapping):
        raise ModelConfigError("DriveMoE requires a mapping under MODEL.CONFIG")
    try:
        from omegaconf import OmegaConf
    except ImportError as exc:
        raise ModelConfigError("DriveMoE construction requires omegaconf") from exc
    _register_safe_eval_resolver(OmegaConf)
    official = _rewrite_official_targets(OmegaConf.create(_lower(public)), OmegaConf)

    native = deepcopy(dict(model))
    native["ASSET_ROOT"] = str(asset_root)
    for name in ("CHECKPOINT", "STATISTICS_PATH"):
        path_value = native.get(name)
        if path_value:
            native[name] = _asset_path(path_value, asset_root)
    for name in (
        "pretrained_model_path",
        "tokenizer_path",
        "checkpoint_path",
        "ckpt_path",
        "resume_checkpoint_path",
    ):
        path_value = _value(official, name)
        if path_value:
            _set_value(official, name, _asset_path(path_value, asset_root))
    for framework_name, official_name in {
        "TRAIN_VLM": "train_vlm",
        "LORA": "lora",
        "QUANTIZE": "quantize",
        "ACTION_LR": "action_lr",
        "ACTION_WEIGHT_DECAY": "action_weight_decay",
        "VLM_LR": "vlm_lr",
        "VLM_WEIGHT_DECAY": "vlm_weight_decay",
    }.items():
        if framework_name in native:
            _set_value(official, official_name, native[framework_name])
    return native, official


__all__ = ["compile_drivemoe_config"]

