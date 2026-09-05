"""Small tensor-boundary helpers shared by the integrated UniDriveVLA runtime."""

from __future__ import annotations

from typing import Any

import torch


def align_floating_input(value: torch.Tensor, module: Any) -> torch.Tensor:
    """Cast a floating input to the compute dtype of ``module``.

    UniDriveVLA keeps geometric anchors in FP32 while its learned decoder runs
    in BF16.  Arithmetic between the two can promote a query back to FP32, so
    every learned-module boundary must restore the module's parameter dtype.
    Integer and boolean tensors are semantic inputs and are left untouched.
    """

    if not torch.is_tensor(value) or not value.is_floating_point():
        return value
    parameter = next(module.parameters(), None)
    if parameter is None or not parameter.is_floating_point():
        return value
    if value.dtype == parameter.dtype:
        return value
    return value.to(dtype=parameter.dtype)


__all__ = ["align_floating_input"]
