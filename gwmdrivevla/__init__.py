# Modified for GWMDriveVLA: package integration and release scope.
"""Clean GWMDriveVLA package with dependency-light public imports."""

from __future__ import annotations


def __getattr__(name: str):
    if name in {"build_dataset", "build_dataloader"}:
        from . import datasets

        return getattr(datasets, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["build_dataset", "build_dataloader"]
