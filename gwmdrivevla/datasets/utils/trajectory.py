"""Trajectory normalization and sampling."""

from __future__ import annotations

from typing import Any

import numpy as np

from .geometry import wrap_angle


def resample_trajectory(
    trajectory: Any,
    *,
    source_interval: float,
    target_interval: float,
    target_steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly resample trajectory coordinates and safely interpolate yaw."""

    values = np.asarray(trajectory, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] < 2:
        raise ValueError(f"Trajectory must have shape (T, >=2), got {values.shape}")
    if source_interval <= 0 or target_interval <= 0 or target_steps <= 0:
        raise ValueError("Trajectory intervals and target_steps must be positive")
    source_times = np.arange(len(values), dtype=np.float64) * float(source_interval)
    target_times = np.arange(target_steps, dtype=np.float64) * float(target_interval)
    valid = target_times <= source_times[-1] + 1e-8
    output = np.empty((target_steps, values.shape[1]), dtype=np.float32)
    clipped_times = np.minimum(target_times, source_times[-1])
    for dimension in range(values.shape[1]):
        source_values = values[:, dimension].astype(np.float64)
        if dimension == 2:
            source_values = np.unwrap(source_values)
        output[:, dimension] = np.interp(clipped_times, source_times, source_values).astype(np.float32)
    if values.shape[1] >= 3:
        output[:, 2] = wrap_angle(output[:, 2]).astype(np.float32)
    return output, valid.astype(np.bool_)


def trajectory_mask(trajectory: Any, mask: Any | None = None) -> np.ndarray:
    values = np.asarray(trajectory)
    if values.ndim != 2:
        raise ValueError(f"Trajectory must be two-dimensional, got {values.shape}")
    if mask is None:
        return np.isfinite(values[:, :2]).all(axis=1)
    result = np.asarray(mask, dtype=np.bool_)
    if result.ndim > 1:
        result = result.reshape(result.shape[0], -1).all(axis=1)
    if len(result) != len(values):
        raise ValueError("Trajectory mask length does not match trajectory")
    return result


def kinematics_from_positions(positions: Any, interval_seconds: float) -> dict[str, np.ndarray]:
    values = np.asarray(positions, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 2 or interval_seconds <= 0:
        raise ValueError("Positions must be (T, >=2) and interval_seconds positive")
    velocity = np.zeros_like(values[:, :2])
    acceleration = np.zeros_like(values[:, :2])
    if len(values) > 1:
        velocity[1:] = np.diff(values[:, :2], axis=0) / interval_seconds
        velocity[0] = velocity[1]
    if len(values) > 2:
        acceleration[1:] = np.diff(velocity, axis=0) / interval_seconds
        acceleration[0] = acceleration[1]
    return {"velocity": velocity, "acceleration": acceleration}
