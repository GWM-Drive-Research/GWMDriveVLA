# Modified for GWMDriveVLA: package namespace and integration names.
"""Convert canonical NAVSIM samples to WAM-Flow's native input contract."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from gwmdrivevla.engine import BaseProcessor, unbatch_canonical


def _required(sample: Mapping[str, Any], path: str) -> Any:
    value: Any = sample
    for name in path.split("."):
        if not isinstance(value, Mapping) or value.get(name) is None:
            raise ValueError(f"WAM-Flow requires canonical field {path!r}")
        value = value[name]
    return value


def _vector(value: Any, name: str, *, minimum: int = 1) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 1 or array.size < minimum or not np.isfinite(array).all():
        raise ValueError(
            f"WAM-Flow {name} must be a finite 1-D vector with at least {minimum} values"
        )
    return array.copy()


def _front_image_path(sample: Mapping[str, Any]) -> str:
    images = _required(sample, "sensors.images")
    if not isinstance(images, Mapping) or images.get("cam_f0") is None:
        raise ValueError("WAM-Flow requires sensors.images.cam_f0")
    value = images["cam_f0"]
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("WAM-Flow sensors.images.cam_f0 cannot be empty")
        value = value[-1]
    if not isinstance(value, (str, Path)):
        raise ValueError(
            "WAM-Flow currently requires cam_f0 to be an image path; "
            "decode arrays in a model-specific processor if needed"
        )
    path = str(value)
    if not path:
        raise ValueError("WAM-Flow sensors.images.cam_f0 path cannot be empty")
    return path


def native_sample(sample: Mapping[str, Any]) -> dict[str, Any]:
    """Build the dependency-free record consumed by the official runtime."""

    return {
        "sample_id": str(_required(sample, "meta.sample_id")),
        "image_path": _front_image_path(sample),
        "navigation_command": _vector(
            _required(sample, "navigation.command"), "navigation.command", minimum=3
        ),
        "ego_velocity": _vector(
            _required(sample, "ego.status.velocity"), "ego.status.velocity", minimum=2
        ),
        "ego_acceleration": _vector(
            _required(sample, "ego.status.acceleration"), "ego.status.acceleration", minimum=2
        ),
    }


class WAMFlowProcessor(BaseProcessor):
    """Keep WAM-Flow's single-camera input conversion out of shared datasets."""

    def prepare(self, canonical_batch: Mapping[str, Any], *, training: bool) -> dict[str, Any]:
        if training:
            raise NotImplementedError(
                "WAM-Flow integration is inference-only; use the upstream SFT entrypoint "
                "for native training"
            )
        return {"samples": [native_sample(sample) for sample in unbatch_canonical(canonical_batch)]}


Processor = WAMFlowProcessor

__all__ = ["Processor", "WAMFlowProcessor", "native_sample"]
