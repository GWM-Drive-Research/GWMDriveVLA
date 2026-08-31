"""Lightweight shared action/statistics normalization for DriveMoE."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

import torch


_STATISTIC_NAMES = (
    "speed",
    "acceleration",
    "angular_velocity",
    "theta",
    "fur_x",
    "fur_y",
    "command_far_x",
    "command_far_y",
)


def load_statistics(
    value: Mapping[str, Any] | str | Path,
) -> dict[str, tuple[float, float]]:
    if isinstance(value, Mapping):
        data = value
    else:
        path = Path(value).expanduser()
        if not path.is_file():
            raise ValueError(f"DriveMoE statistics file does not exist: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
    data = {str(key).lower(): bounds for key, bounds in data.items()}
    output: dict[str, tuple[float, float]] = {}
    for key in _STATISTIC_NAMES:
        bounds = data.get(key)
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(f"DriveMoE statistics requires two bounds for {key}")
        lower, upper = float(bounds[0]), float(bounds[1])
        if upper == lower:
            raise ValueError(f"DriveMoE statistics bounds for {key} are equal")
        output[key] = (lower, upper)
    return output


def standardize(value: Any, bounds: tuple[float, float]) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32)
    lower, upper = bounds
    return 2 * (tensor - lower) / (upper - lower) - 1


def _floating_tensor(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value if value.is_floating_point() else value.to(dtype=torch.float32)
    return torch.as_tensor(value, dtype=torch.float32)


def recover(value: Any, bounds: tuple[float, float]) -> torch.Tensor:
    tensor = _floating_tensor(value)
    lower, upper = bounds
    return (tensor + 1) * (upper - lower) / 2 + lower


def recover_actions(
    value: Any, statistics: Mapping[str, tuple[float, float]]
) -> torch.Tensor:
    tensor = _floating_tensor(value)
    return torch.stack(
        [
            recover(tensor[..., 0], statistics["fur_x"]),
            recover(tensor[..., 1], statistics["fur_y"]),
        ],
        dim=-1,
    )


__all__ = ["load_statistics", "recover", "recover_actions", "standardize"]
