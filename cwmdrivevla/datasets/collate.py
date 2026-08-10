"""Canonical collation that preserves ragged driving annotations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def canonical_collate(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate canonical Samples without model-specific containers."""

    if not samples:
        raise ValueError("canonical_collate requires at least one sample")
    return _collate_values(samples)


def _collate_values(values: list[Any]) -> Any:
    if all(isinstance(value, Mapping) for value in values):
        keys: list[str] = []
        seen: set[str] = set()
        for value in values:
            for key in value:
                if key not in seen:
                    seen.add(key)
                    keys.append(key)
        return {
            key: _collate_values([value.get(key) for value in values])
            for key in keys
        }
    if any(value is None for value in values):
        if all(value is None for value in values):
            return None
        return list(values)
    if _all_numpy(values):
        try:
            import numpy as np

            if len({value.shape for value in values}) == 1:
                return np.stack(values, axis=0)
        except (ImportError, ValueError):
            pass
        return list(values)
    if _all_torch(values):
        try:
            import torch

            if len({tuple(value.shape) for value in values}) == 1:
                return torch.stack(values, dim=0)
        except (ImportError, RuntimeError):
            pass
        return list(values)
    if all(isinstance(value, (bool, int, float)) for value in values):
        try:
            import numpy as np

            return np.asarray(values)
        except ImportError:
            return list(values)
    return list(values)


def _all_numpy(values: list[Any]) -> bool:
    try:
        import numpy as np
    except ImportError:
        return False
    return all(isinstance(value, np.ndarray) for value in values)


def _all_torch(values: list[Any]) -> bool:
    try:
        import torch
    except ImportError:
        return False
    return all(torch.is_tensor(value) for value in values)
