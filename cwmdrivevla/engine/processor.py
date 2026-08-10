"""Minimal boundary for model-native input conversion."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class BaseProcessor:
    """Convert canonical batches without owning dataset augmentation."""

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.config = dict(config or {})

    def prepare(
        self, canonical_batch: Mapping[str, Any], *, training: bool
    ) -> dict[str, Any]:
        del training
        return dict(canonical_batch)


__all__ = ["BaseProcessor"]
