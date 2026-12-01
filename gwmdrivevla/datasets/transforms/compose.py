"""Composition primitives for canonical sample and batch transforms."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


class Identity:
    def __call__(self, value: Any) -> Any:
        return value


class Compose:
    def __init__(self, transforms: Iterable[Any] = ()) -> None:
        self.transforms = tuple(transforms)
        for transform in self.transforms:
            if not callable(transform):
                raise TypeError(f"Transform must be callable, got {type(transform).__name__}")

    def __call__(self, value: Any) -> Any:
        for transform in self.transforms:
            value = transform(value)
        return value

    def __bool__(self) -> bool:
        return bool(self.transforms)


__all__ = ["Compose", "Identity"]
