"""Small helpers shared by semantic task builders."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..errors import MissingDataError


def require_field(fields: Mapping[str, Any], name: str) -> Any:
    value = fields.get(name)
    if value is None:
        task_name = name.removesuffix("_annotation")
        raise MissingDataError(f"Requested {task_name} target requires Reader field {name!r}")
    return value


def first(mapping: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def array(value: Any, dtype: Any | None = None) -> np.ndarray:
    if hasattr(value, "detach") and callable(value.detach):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "numpy") and callable(value.numpy):
        try:
            value = value.numpy()
        except Exception:
            pass
    return np.asarray(value, dtype=dtype)
