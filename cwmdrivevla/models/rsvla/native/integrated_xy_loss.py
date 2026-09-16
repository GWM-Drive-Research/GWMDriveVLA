"""Differentiable unicycle-action integration used by the query-head loss."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class UnicycleToXYIntegrator(nn.Module):
    """Integrate normalized ``(acceleration, curvature)`` actions into XY."""

    def __init__(
        self,
        *,
        accel_mean: float,
        accel_std: float,
        curvature_mean: float,
        curvature_std: float,
        dt: float,
        n_waypoints: int,
    ) -> None:
        super().__init__()
        if dt <= 0:
            raise ValueError(f"dt must be positive, got {dt}")
        if n_waypoints <= 0:
            raise ValueError(f"n_waypoints must be positive, got {n_waypoints}")

        # These constants come from the Alpamayo action-space config. Keeping
        # them non-persistent preserves compatibility with existing checkpoints.
        self.register_buffer(
            "accel_mean", torch.tensor(float(accel_mean)), persistent=False
        )
        self.register_buffer(
            "accel_std", torch.tensor(float(accel_std)), persistent=False
        )
        self.register_buffer(
            "curvature_mean", torch.tensor(float(curvature_mean)), persistent=False
        )
        self.register_buffer(
            "curvature_std", torch.tensor(float(curvature_std)), persistent=False
        )
        self.dt = float(dt)
        self.n_waypoints = int(n_waypoints)

    @classmethod
    def from_alpamayo_config_json(
        cls, config_json: str | Path
    ) -> "UnicycleToXYIntegrator":
        path = Path(config_json)
        if not path.is_file():
            raise FileNotFoundError(
                f"Alpamayo config for integrated XY loss does not exist: {path}"
            )
        with path.open("r", encoding="utf-8") as f:
            config = json.load(f)
        action_cfg = config.get("action_space_cfg")
        if not isinstance(action_cfg, dict):
            raise ValueError(f"{path} does not contain an action_space_cfg mapping")

        required = (
            "accel_mean",
            "accel_std",
            "curvature_mean",
            "curvature_std",
            "dt",
            "n_waypoints",
        )
        missing = [key for key in required if key not in action_cfg]
        if missing:
            raise ValueError(
                f"{path} action_space_cfg is missing required keys: {missing}"
            )
        return cls(**{key: action_cfg[key] for key in required})

    def forward(
        self, actions: torch.Tensor, speed_mps: torch.Tensor
    ) -> torch.Tensor:
        """Return future XY in metres, matching ``action_to_traj`` integration."""
        if actions.ndim != 3 or actions.shape[-1] != 2:
            raise ValueError(
                "Integrated XY loss expects actions with shape (B, T, 2), "
                f"got {tuple(actions.shape)}"
            )
        if actions.shape[1] != self.n_waypoints:
            raise ValueError(
                f"Expected {self.n_waypoints} action waypoints, "
                f"got {actions.shape[1]}"
            )

        speed_mps = speed_mps.reshape(-1)
        if speed_mps.shape[0] != actions.shape[0]:
            raise ValueError(
                "speed_mps batch size must match actions: "
                f"{speed_mps.shape[0]} != {actions.shape[0]}"
            )

        # FP32 avoids long-horizon cumulative error under bf16/fp16 training.
        actions_f32 = actions.float()
        speed_f32 = speed_mps.to(device=actions.device, dtype=torch.float32)
        accel = (
            actions_f32[..., 0] * self.accel_std.float()
            + self.accel_mean.float()
        )
        curvature = (
            actions_f32[..., 1] * self.curvature_std.float()
            + self.curvature_mean.float()
        )

        dt = self.dt
        velocity = torch.cat(
            [
                speed_f32.unsqueeze(-1),
                speed_f32.unsqueeze(-1) + torch.cumsum(accel * dt, dim=-1),
            ],
            dim=-1,
        )
        initial_yaw = torch.zeros_like(speed_f32).unsqueeze(-1)
        theta = torch.cat(
            [
                initial_yaw,
                initial_yaw
                + torch.cumsum(curvature * velocity[..., :-1] * dt, dim=-1)
                + torch.cumsum(curvature * accel * (0.5 * dt**2), dim=-1),
            ],
            dim=-1,
        )

        half_dt = 0.5 * dt
        x = torch.cumsum(
            velocity[..., :-1] * torch.cos(theta[..., :-1]) * half_dt,
            dim=-1,
        ) + torch.cumsum(
            velocity[..., 1:] * torch.cos(theta[..., 1:]) * half_dt,
            dim=-1,
        )
        y = torch.cumsum(
            velocity[..., :-1] * torch.sin(theta[..., :-1]) * half_dt,
            dim=-1,
        ) + torch.cumsum(
            velocity[..., 1:] * torch.sin(theta[..., 1:]) * half_dt,
            dim=-1,
        )
        return torch.stack((x, y), dim=-1)


def compute_integrated_xy_loss(
    integrator: UnicycleToXYIntegrator,
    pred_actions: torch.Tensor,
    target_actions: torch.Tensor,
    speed_mps: torch.Tensor,
    *,
    loss_type: str,
    smooth_l1_beta: float,
    temporal_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Integrate predicted/GT actions and compute a scalar XY trajectory loss."""
    pred_xy = integrator(pred_actions, speed_mps)
    with torch.no_grad():
        target_xy = integrator(target_actions, speed_mps)

    if loss_type == "smooth_l1":
        per_elem = F.smooth_l1_loss(
            pred_xy,
            target_xy,
            reduction="none",
            beta=float(smooth_l1_beta),
        )
    else:
        per_elem = (pred_xy - target_xy).pow(2)

    if temporal_weights is not None:
        if temporal_weights.ndim != 1 or temporal_weights.shape[0] != per_elem.shape[1]:
            raise ValueError(
                "temporal_weights must have shape (T,), got "
                f"{tuple(temporal_weights.shape)} for T={per_elem.shape[1]}"
            )
        weights = temporal_weights.to(
            device=per_elem.device, dtype=per_elem.dtype
        )
        per_elem = per_elem * weights[None, :, None]
    return per_elem.mean()
