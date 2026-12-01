# Modified for GWMDriveVLA: package integration and release scope.
"""Minimal boundary for model-native input conversion."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from gwmdrivevla.utils.config import model_config


class BaseProcessor:
    """Convert canonical batches without owning dataset augmentation."""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.config = dict(config or {})

    @classmethod
    def from_model(
        cls,
        config: Mapping[str, Any],
        model: Any,
    ) -> "BaseProcessor":
        """Construct from a model when a specialized processor overrides this hook."""

        del model
        return cls(model_config(config))

    def prepare(
        self, canonical_batch: Mapping[str, Any], *, training: bool
    ) -> dict[str, Any]:
        del training
        return dict(canonical_batch)


__all__ = ["BaseProcessor"]
