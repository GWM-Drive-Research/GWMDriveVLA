"""Temporal transforms for synchronized multi-camera samples."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
import random
from typing import Any

from .camera import camera_images


class RandomTemporalDropout:
    """Use one time mask for all cameras and preserve the latest frame."""

    def __init__(self, probability: float = 0.0, *, seed: int | None = None) -> None:
        self.probability = float(probability)
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("RandomTemporalDropout probability must be in [0, 1]")
        self._random = random.Random(seed)

    def __call__(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        result = deepcopy(dict(sample))
        images = camera_images(result)
        sequences: dict[str, Sequence[Any]] = {}
        frame_count: int | None = None
        for name, value in images.items():
            if not isinstance(value, (list, tuple)) or not value:
                raise ValueError(
                    f"RandomTemporalDropout requires a non-empty frame sequence for {name}"
                )
            if frame_count is None:
                frame_count = len(value)
            elif len(value) != frame_count:
                raise ValueError("RandomTemporalDropout requires equal camera sequence lengths")
            sequences[name] = value
        assert frame_count is not None
        dropped = [
            self._random.random() < self.probability
            for _ in range(max(frame_count - 1, 0))
        ] + [False]
        for name, value in sequences.items():
            latest = value[-1]
            converted = [
                latest if drop else frame
                for frame, drop in zip(value, dropped, strict=True)
            ]
            images[name] = tuple(converted) if isinstance(value, tuple) else converted
        return result


__all__ = ["RandomTemporalDropout"]
