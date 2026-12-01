"""Small contracts shared by model-specific trainers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class LossResult:
    """One differentiable scalar loss plus detached scalar diagnostics."""

    loss: Any
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ndim = getattr(self.loss, "ndim", None)
        if ndim is not None and int(ndim) != 0:
            raise ValueError(f"LossResult.loss must be scalar, got ndim={ndim}")
        for name, value in self.metrics.items():
            metric_ndim = getattr(value, "ndim", None)
            if metric_ndim is not None and int(metric_ndim) != 0:
                raise ValueError(
                    f"LossResult metric {name!r} must be scalar, got ndim={metric_ndim}"
                )


TaskPrediction = dict[str, dict[str, Any]]
NativeBatch = Any


__all__ = ["LossResult", "NativeBatch", "TaskPrediction"]
