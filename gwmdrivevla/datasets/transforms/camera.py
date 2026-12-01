"""Camera-level transforms for canonical samples."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import random
from typing import Any


def camera_images(sample: dict[str, Any]) -> dict[str, Any]:
    sensors = sample.get("sensors")
    if not isinstance(sensors, Mapping):
        raise ValueError("Transform requires canonical mapping sensors")
    images = sensors.get("images")
    if not isinstance(images, Mapping) or not images:
        raise ValueError("Transform requires non-empty canonical mapping sensors.images")
    if not isinstance(sensors, dict):
        sensors = dict(sensors)
        sample["sensors"] = sensors
    if not isinstance(images, dict):
        images = dict(images)
        sensors["images"] = images
    return images


class RandomCameraDropout:
    """Replace camera values while guaranteeing at least one camera remains available."""

    def __init__(
        self,
        probability: float = 0.0,
        *,
        replacement: Any = None,
        seed: int | None = None,
    ) -> None:
        self.probability = float(probability)
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("RandomCameraDropout probability must be in [0, 1]")
        self.replacement = replacement
        self._random = random.Random(seed)

    def __call__(self, sample: Mapping[str, Any]) -> dict[str, Any]:
        result = deepcopy(dict(sample))
        images = camera_images(result)
        names = list(images)
        dropped = [name for name in names if self._random.random() < self.probability]
        if len(dropped) == len(names):
            dropped.remove(self._random.choice(names))
        for name in dropped:
            images[name] = deepcopy(self.replacement)
        return result


__all__ = ["RandomCameraDropout", "camera_images"]
