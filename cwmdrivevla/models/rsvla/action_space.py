"""Strict boundary around RSVLA's native Alpamayo action-space numerics."""

from __future__ import annotations

import math
import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .native.action_space import ActionSpace, UnicycleAccelCurvatureActionSpace


_TARGETS = frozenset(
    {
        "alpamayo_r1.action_space.UnicycleAccelCurvatureActionSpace",
        (
            "alpamayo_r1.action_space.unicycle_accel_curvature."
            "UnicycleAccelCurvatureActionSpace"
        ),
        "alpamayo_utils.alpamayo_r1.action_space.UnicycleAccelCurvatureActionSpace",
        (
            "alpamayo_utils.alpamayo_r1.action_space.unicycle_accel_curvature."
            "UnicycleAccelCurvatureActionSpace"
        ),
    }
)
_REQUIRED_KEYS = {
    "_target_",
    "dt",
    "n_waypoints",
    "accel_mean",
    "accel_std",
    "curvature_mean",
    "curvature_std",
    "accel_bounds",
    "curvature_bounds",
    "theta_lambda",
    "theta_ridge",
    "v_lambda",
    "v_ridge",
    "a_lambda",
    "a_ridge",
    "kappa_lambda",
    "kappa_ridge",
}
_MEANS = ("accel_mean", "curvature_mean")
_POSITIVE = (
    "accel_std",
    "curvature_std",
    "dt",
    "theta_ridge",
    "v_ridge",
    "a_ridge",
    "kappa_ridge",
)
_NONNEGATIVE = (
    "theta_lambda",
    "v_lambda",
    "a_lambda",
    "kappa_lambda",
)


def _finite_number(config: Mapping[str, Any], key: str) -> float:
    value = config[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"action_space_cfg {key!r} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"action_space_cfg {key!r} must be finite")
    return result


def _bounds(config: Mapping[str, Any], key: str) -> tuple[float, float]:
    value = config[key]
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
        raise TypeError(f"action_space_cfg {key!r} must contain exactly two numbers")
    low, high = value
    parsed = {
        f"{key}[0]": low,
        f"{key}[1]": high,
    }
    low_f = _finite_number(parsed, f"{key}[0]")
    high_f = _finite_number(parsed, f"{key}[1]")
    if low_f >= high_f:
        raise ValueError(f"action_space_cfg {key!r} lower bound must be less than upper bound")
    return low_f, high_f


def validate_action_space_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Build the native unicycle space from a complete released config.

    No constructor default is used for release statistics or integration
    constants: callers must supply the complete original ``action_space_cfg``.
    """
    if not isinstance(config, Mapping):
        raise TypeError("action_space_cfg must be a mapping")
    missing = sorted(_REQUIRED_KEYS.difference(config))
    if missing:
        raise ValueError(f"action_space_cfg is missing required keys: {missing}")
    unknown = sorted(set(config).difference(_REQUIRED_KEYS))
    if unknown:
        raise ValueError(f"action_space_cfg has unsupported keys: {unknown}")
    if config["_target_"] not in _TARGETS:
        raise ValueError(
            "action_space_cfg '_target_' must identify the native "
            f"UnicycleAccelCurvatureActionSpace; got {config['_target_']!r}"
        )

    kwargs: dict[str, Any] = {}
    for key in _MEANS:
        kwargs[key] = _finite_number(config, key)
    for key in _POSITIVE:
        value = _finite_number(config, key)
        if value <= 0:
            raise ValueError(f"action_space_cfg {key!r} must be positive")
        kwargs[key] = value
    for key in _NONNEGATIVE:
        value = _finite_number(config, key)
        if value < 0:
            raise ValueError(f"action_space_cfg {key!r} must be non-negative")
        kwargs[key] = value

    n_waypoints = config["n_waypoints"]
    if isinstance(n_waypoints, bool) or not isinstance(n_waypoints, int):
        raise TypeError("action_space_cfg 'n_waypoints' must be a positive integer")
    if n_waypoints <= 0:
        raise ValueError("action_space_cfg 'n_waypoints' must be positive")
    kwargs["n_waypoints"] = n_waypoints
    kwargs["accel_bounds"] = _bounds(config, "accel_bounds")
    kwargs["curvature_bounds"] = _bounds(config, "curvature_bounds")
    return kwargs


def build_action_space(config: Mapping[str, Any]) -> UnicycleAccelCurvatureActionSpace:
    kwargs = validate_action_space_config(config)
    from .native.action_space import UnicycleAccelCurvatureActionSpace
    return UnicycleAccelCurvatureActionSpace(**kwargs)


def action_space_fingerprint(config: Mapping[str, Any]) -> str:
    """Canonical identity of all normalization AND integration constants.

    Accepts the inner ``action_space_cfg`` mapping without loading Qwen or
    native neural modules. Verified source target aliases share one identity;
    numeric spellings and dictionary order do not change it. Scorers must use
    this function rather than hashing the JSON file or model settings.
    """
    constants = validate_action_space_config(config)
    payload = {"schema": "rsvla-unicycle-accel-curvature-v1", "constants": constants}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def actions_to_trajectory(
    actions: torch.Tensor,
    history_xyz: torch.Tensor,
    history_rot: torch.Tensor,
    action_space: ActionSpace,
    *,
    speed_mps: torch.Tensor | None = None,
) -> torch.Tensor:
    """Decode normalized actions with native integration and return future XY."""
    from .native.action_space import UnicycleAccelCurvatureActionSpace
    if not isinstance(action_space, UnicycleAccelCurvatureActionSpace):
        raise TypeError("action_space must be a native UnicycleAccelCurvatureActionSpace")
    if actions.ndim != 3 or actions.shape[-1] != 2:
        raise ValueError(f"actions must have shape (B, T, 2), got {tuple(actions.shape)}")
    if actions.shape[1] != action_space.n_waypoints:
        raise ValueError(
            f"actions must contain {action_space.n_waypoints} waypoints, got {actions.shape[1]}"
        )
    if not actions.is_floating_point():
        raise TypeError("actions must be floating point")
    batch = actions.shape[0]
    if history_xyz.ndim != 3 or history_xyz.shape[0] != batch or history_xyz.shape[-1] != 3:
        raise ValueError("history_xyz must have shape (B, H, 3) matching actions")
    if history_xyz.shape[1] < 1:
        raise ValueError("history_xyz must contain at least one pose")
    if history_rot.shape != (*history_xyz.shape[:2], 3, 3):
        raise ValueError("history_rot must have shape (B, H, 3, 3) matching history_xyz")

    t0_states = None
    if speed_mps is not None:
        if not isinstance(speed_mps, torch.Tensor):
            raise TypeError("speed_mps must be a tensor when provided")
        if speed_mps.numel() != batch:
            raise ValueError("speed_mps must contain one value per batch element")
        t0_states = {
            "v": speed_mps.reshape(batch).to(
                device=history_xyz.device, dtype=history_xyz.dtype
            )
        }
    elif history_xyz.shape[1] < 2:
        raise ValueError("at least two history poses are required when speed_mps is omitted")

    xyz, _ = action_space.action_to_traj(
        actions.to(history_xyz.dtype),
        history_xyz,
        history_rot,
        t0_states=t0_states,
    )
    return xyz[..., :2]
