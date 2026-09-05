from __future__ import annotations

import torch

from cwmdrivevla.models.unidrivevla.tensor_utils import align_floating_input


def test_align_floating_input_uses_module_compute_dtype() -> None:
    layer = torch.nn.Linear(4, 2).to(dtype=torch.bfloat16)
    value = torch.ones(3, 4, dtype=torch.float32)

    aligned = align_floating_input(value, layer)

    assert aligned.dtype is torch.bfloat16
    assert aligned.device == value.device
    assert layer(aligned).dtype is torch.bfloat16


def test_align_floating_input_preserves_non_floating_tensors() -> None:
    layer = torch.nn.Linear(4, 2).to(dtype=torch.bfloat16)
    value = torch.ones(3, 4, dtype=torch.int64)

    assert align_floating_input(value, layer) is value
