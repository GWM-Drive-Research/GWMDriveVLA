"""Geometry-preserving image transforms for canonical samples."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import random
from typing import Any

import numpy as np

from .camera import camera_images


class RandomImageBrightness:
    """Add one sampled brightness delta to every decoded image in a sample."""

    def __init__(
        self,
        max_delta: float = 0.0,
        *,
        probability: float = 1.0,
        seed: int | None = None,
    ) -> None:
        self.max_delta = float(max_delta)
        self.probability = float(probability)
        if self.max_delta < 0.0:
            raise ValueError("RandomImageBrightness max_delta must be non-negative")
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("RandomImageBrightness probability must be in [0, 1]")
        self._random = random.Random(seed)

    def __call__(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        result = deepcopy(dict(sample))
        if self._random.random() >= self.probability or self.max_delta == 0.0:
            return result
        delta = self._random.uniform(-self.max_delta, self.max_delta)
        images = camera_images(result)
        for name, value in images.items():
            images[name] = _map_frames(value, lambda image: _adjust(image, delta))
        return result


def _map_frames(value: Any, function):
    if isinstance(value, list):
        return [_map_frames(item, function) for item in value]
    if isinstance(value, tuple):
        return tuple(_map_frames(item, function) for item in value)
    return function(value)


def _adjust(value: Any, delta: float) -> Any:
    if isinstance(value, np.ndarray):
        return _adjust_numpy(value, delta)
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and torch.is_tensor(value):
        return _adjust_torch(value, delta, torch)
    try:
        from PIL import Image
    except ImportError:
        Image = None
    if Image is not None and isinstance(value, Image.Image):
        array = np.asarray(value)
        adjusted = _adjust_numpy(array, delta)
        return Image.fromarray(adjusted, mode=value.mode)
    raise TypeError(
        "RandomImageBrightness requires decoded PIL, NumPy, or torch images; "
        f"got {type(value).__name__}"
    )


def _adjust_numpy(value: np.ndarray, delta: float) -> np.ndarray:
    if value.dtype.kind in "ui":
        limits = np.iinfo(value.dtype)
        scale = float(limits.max)
        return np.clip(value.astype(np.float64) + delta * scale, limits.min, limits.max).astype(
            value.dtype
        )
    if value.dtype.kind != "f":
        raise TypeError(f"Unsupported NumPy image dtype: {value.dtype}")
    scale = 1.0 if value.size == 0 or float(np.nanmax(value)) <= 1.0 else 255.0
    adjusted = value + delta * scale
    if value.size == 0 or float(np.nanmin(value)) >= 0.0:
        adjusted = np.clip(adjusted, 0.0, scale)
    return adjusted.astype(value.dtype, copy=False)


def _adjust_torch(value: Any, delta: float, torch: Any) -> Any:
    if value.dtype.is_floating_point:
        scale = 1.0 if value.numel() == 0 or float(value.detach().max()) <= 1.0 else 255.0
        adjusted = value + delta * scale
        if value.numel() == 0 or float(value.detach().min()) >= 0.0:
            adjusted = adjusted.clamp(0.0, scale)
        return adjusted.to(dtype=value.dtype)
    limits = torch.iinfo(value.dtype)
    return (value.to(torch.float64) + delta * float(limits.max)).clamp(
        limits.min, limits.max
    ).to(dtype=value.dtype)


__all__ = ["RandomImageBrightness"]
