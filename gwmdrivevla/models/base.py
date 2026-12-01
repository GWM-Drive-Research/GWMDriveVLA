# Modified for GWMDriveVLA: package namespace and integration names.
"""Minimal model contract for framework-managed training and prediction."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch

from gwmdrivevla.utils.config import model_config, normalized_config

if TYPE_CHECKING:
    from gwmdrivevla.engine.contracts import LossResult, TaskPrediction


class BaseModel(torch.nn.Module):
    """Base class for conventional GWMDriveVLA model entries."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = normalized_config(config)
        self.model_config = model_config(self.config)

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        device: torch.device,
        distributed: Any,
    ) -> "BaseModel":
        """Construct a model from the full experiment configuration."""

        return cls(config)

    def get_loss(self, output: Any, batch: Any) -> "LossResult":
        """Return a training loss, or explain that this model is inference-only."""

        raise NotImplementedError(
            f"{type(self).__name__} is inference-only; override get_loss() for training"
        )

    def get_predictions(
        self,
        output: Any,
        batch: Any,
        canonical_batch: Any = None,
    ) -> list["TaskPrediction"]:
        """Return canonical prediction payloads from conventional forward outputs."""

        if isinstance(output, list):
            return output
        if isinstance(output, Mapping) and isinstance(output.get("predictions"), list):
            return output["predictions"]
        raise TypeError(
            "get_predictions() expects a list of task predictions or a mapping with "
            "a list under 'predictions'"
        )

    def get_trainer_defaults(self) -> Mapping[str, Any]:
        """Return optional model-provided trainer defaults."""

        return {}

    def get_checkpoint_metadata(self) -> Mapping[str, Any]:
        """Return optional metadata for framework-managed checkpoints."""

        return {}

    def validate_checkpoint_metadata(
        self,
        metadata: Mapping[str, Any] | None,
        *,
        context: str,
    ) -> None:
        """Validate model-specific checkpoint metadata before state is loaded."""

        del metadata, context


__all__ = ["BaseModel"]
