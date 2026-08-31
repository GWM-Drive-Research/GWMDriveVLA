"""Planning trajectory transforms and coordinate conversion."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import numpy as np


class RandomTrajectoryJitter:
    """Add Gaussian xy noise to valid planning points without changing metadata."""

    def __init__(
        self,
        std: float = 0.0,
        *,
        probability: float = 1.0,
        seed: int | None = None,
    ) -> None:
        self.std = float(std)
        self.probability = float(probability)
        if self.std < 0.0:
            raise ValueError("RandomTrajectoryJitter std must be non-negative")
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("RandomTrajectoryJitter probability must be in [0, 1]")
        self._random = np.random.default_rng(seed)

    def __call__(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        result = deepcopy(dict(sample))
        if self._random.random() >= self.probability or self.std == 0.0:
            return result
        targets = result.get("targets")
        planning = targets.get("planning") if isinstance(targets, Mapping) else None
        if not isinstance(planning, Mapping) or planning.get("trajectory") is None:
            raise ValueError(
                "RandomTrajectoryJitter requires canonical targets.planning.trajectory"
            )
        if not isinstance(planning, dict):
            planning = dict(planning)
            targets["planning"] = planning
        planning.pop("source", None)
        trajectory = planning["trajectory"]
        try:
            import torch
        except ImportError:
            torch = None
        if torch is not None and torch.is_tensor(trajectory):
            planning["trajectory"] = self._torch(
                trajectory, planning.get("mask"), torch
            )
        else:
            planning["trajectory"] = self._numpy(trajectory, planning.get("mask"))
        return result

    def _numpy(self, value: Any, mask: Any) -> np.ndarray:
        trajectory = np.asarray(value)
        if trajectory.ndim < 2 or trajectory.shape[-1] < 2:
            raise ValueError(
                f"Planning trajectory must have shape (..., T, >=2), got {trajectory.shape}"
            )
        output = trajectory.copy()
        noise = self._random.normal(0.0, self.std, size=output[..., :2].shape)
        valid = _valid_mask(mask, output.shape[:-1])
        output[..., :2] = output[..., :2] + noise * valid[..., None]
        return output.astype(trajectory.dtype, copy=False)

    def _torch(self, value: Any, mask: Any, torch: Any) -> Any:
        if value.ndim < 2 or value.shape[-1] < 2:
            raise ValueError(
                f"Planning trajectory must have shape (..., T, >=2), got {tuple(value.shape)}"
            )
        output = value.clone()
        noise = self._random.normal(0.0, self.std, size=tuple(output[..., :2].shape))
        noise = torch.as_tensor(noise, dtype=output.dtype, device=output.device)
        valid = torch.as_tensor(
            _valid_mask(mask, tuple(output.shape[:-1])),
            dtype=output.dtype,
            device=output.device,
        )
        output[..., :2] = output[..., :2] + noise * valid.unsqueeze(-1)
        return output


def _valid_mask(value: Any, shape: tuple[int, ...]) -> np.ndarray:
    if value is None:
        return np.ones(shape, dtype=bool)
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    mask = np.asarray(value, dtype=bool)
    try:
        return np.broadcast_to(mask, shape)
    except ValueError as exc:
        raise ValueError(
            f"Planning mask shape {mask.shape} cannot broadcast to trajectory shape {shape}"
        ) from exc


_ABSOLUTE = {"absolute", "positions", "position"}
_OFFSET = {"offset", "offsets", "delta", "deltas"}


def convert_trajectory_xy(
    value: Any,
    *,
    source_coordinate_system: Any = "x_forward_y_left_z_up",
    source_representation: Any = "absolute",
    target_coordinate_system: str = "x_forward_y_left_z_up",
    target_representation: str = "absolute",
) -> Any:
    """Convert xy trajectories without leaking dataset conventions into models."""

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("convert_trajectory_xy requires PyTorch") from exc
    trajectory = torch.as_tensor(value)
    if trajectory.ndim < 2 or trajectory.shape[-1] < 2:
        raise ValueError(
            f"Planning trajectory must have shape (..., T, >=2), got {tuple(trajectory.shape)}"
        )
    source_representation = str(source_representation or "absolute").lower()
    source_coordinate_system = str(
        source_coordinate_system or "x_forward_y_left_z_up"
    ).lower()
    target_representation = str(target_representation or "absolute").lower()
    target_coordinate_system = str(
        target_coordinate_system or "x_forward_y_left_z_up"
    ).lower()
    if (
        source_representation == target_representation
        and source_coordinate_system == target_coordinate_system
    ):
        return trajectory[..., :2].clone()
    trajectory = trajectory.to(dtype=torch.float32)
    xy = trajectory[..., :2].clone()
    if source_representation in _OFFSET:
        xy = torch.cumsum(xy, dim=-2)
    elif source_representation not in _ABSOLUTE:
        raise ValueError(f"Unsupported planning representation: {source_representation!r}")

    canonical = _to_forward_left(xy, source_coordinate_system)
    target = _from_forward_left(canonical, target_coordinate_system)
    if target_representation in _ABSOLUTE:
        return target
    if target_representation in _OFFSET:
        origin = torch.zeros_like(target[..., :1, :])
        return torch.diff(torch.cat([origin, target], dim=-2), dim=-2)
    raise ValueError(f"Unsupported planning representation: {target_representation!r}")


def _to_forward_left(value: Any, coordinate_system: Any) -> Any:
    import torch

    name = str(coordinate_system or "x_forward_y_left_z_up").lower()
    if name.startswith("x_forward_y_left"):
        return value
    if name == "x_right_y_forward":
        return torch.stack([value[..., 1], -value[..., 0]], dim=-1)
    raise ValueError(f"Unsupported planning coordinate system: {name!r}")


def _from_forward_left(value: Any, coordinate_system: Any) -> Any:
    import torch

    name = str(coordinate_system or "x_forward_y_left_z_up").lower()
    if name.startswith("x_forward_y_left"):
        return value
    if name == "x_right_y_forward":
        return torch.stack([-value[..., 1], value[..., 0]], dim=-1)
    raise ValueError(f"Unsupported planning coordinate system: {name!r}")


__all__ = ["RandomTrajectoryJitter", "convert_trajectory_xy"]
