"""Dataset wrapper for pre-collation canonical sample transforms."""

from __future__ import annotations

from typing import Any


class TransformedDataset:
    """Apply one callable to canonical samples while preserving Dataset metadata."""

    def __init__(self, dataset: Any, transform: Any) -> None:
        if not callable(transform):
            raise TypeError("transform must be callable")
        self.dataset = dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        return self.transform(self.dataset[index])

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self.dataset, name)


__all__ = ["TransformedDataset"]
