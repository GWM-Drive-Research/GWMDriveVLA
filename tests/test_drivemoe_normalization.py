from __future__ import annotations

import torch

from cwmdrivevla.models.drivemoe.normalization import recover_actions


def test_recover_actions_preserves_official_bfloat16_arithmetic() -> None:
    """Catch an FP32 cast that changes the released BF16 post-processing path."""

    actions = torch.tensor([[[0.1, -0.3]]], dtype=torch.bfloat16)
    statistics = {
        "fur_x": (0.0, 3.0),
        "fur_y": (-2.0, 1.0),
    }

    recovered = recover_actions(actions, statistics)

    expected = torch.tensor([[[1.65625, -0.953125]]], dtype=torch.bfloat16)
    assert recovered.dtype is torch.bfloat16
    assert torch.equal(recovered, expected)

