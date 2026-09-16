import copy
from types import SimpleNamespace

import pytest
import torch

from scripts.validation.recogdrive_il_smoke import (
    gradient_summary,
    planner_parameter_report,
    state_digest,
    validate_recipe,
)


def test_digest_is_device_neutral_but_sensitive_to_tensor_and_state_details():
    tensor = torch.tensor([1, 2], dtype=torch.float32)
    expected = state_digest({"tensor": tensor, "step": 2})
    assert expected == state_digest({"step": 2, "tensor": tensor.clone()})
    for changed in (
        {"tensor": tensor.double(), "step": 2},
        {"tensor": tensor.reshape(1, 2), "step": 2},
        {"tensor": tensor + 1, "step": 2},
        {"tensor": tensor, "step": 3},
        {"tensor": tensor},
    ):
        assert expected != state_digest(changed)
    assert state_digest(torch.tensor(1, dtype=torch.bfloat16))
    with pytest.raises(TypeError):
        state_digest(object())


def test_gradient_check_rejects_missing_zero_and_nonfinite_gradients():
    parameter = torch.nn.Parameter(torch.ones(2))
    with pytest.raises(ValueError, match="nonzero"):
        gradient_summary([parameter])
    parameter.grad = torch.zeros(2)
    with pytest.raises(ValueError, match="nonzero"):
        gradient_summary([parameter])
    parameter.grad = torch.tensor([0.1, float("nan")])
    with pytest.raises(FloatingPointError):
        gradient_summary([parameter])
    parameter.grad = torch.tensor([0.1, -0.2])
    result = gradient_summary([parameter])
    assert result["nonzero_tensors"] == 1
    assert result["max_abs"] == pytest.approx(0.2)


def test_parameter_check_only_allows_the_verified_frozen_ddim_constant():
    class Eta(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.eta_logit = torch.nn.Parameter(torch.tensor([float("inf")]), requires_grad=False)

        def forward(self, inputs):
            return torch.tanh(self.eta_logit).expand(len(inputs), 1)

    planner = torch.nn.Module()
    planner.config = SimpleNamespace(sampling_method="ddim")
    planner.eta = Eta()
    planner.weight = torch.nn.Parameter(torch.ones(2))
    result = planner_parameter_report(planner)
    assert result["allowed_frozen_constants"][0]["effective_eta"] == 1.0
    planner.eta.eta_logit.requires_grad_(True)
    with pytest.raises(FloatingPointError, match="eta.eta_logit"):
        planner_parameter_report(planner)
    planner.eta.eta_logit.requires_grad_(False)
    with torch.no_grad():
        planner.eta.eta_logit.fill_(float("-inf"))
    with pytest.raises(FloatingPointError):
        planner_parameter_report(planner)
    with torch.no_grad():
        planner.eta.eta_logit.fill_(float("inf"))
        planner.weight.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="weight"):
        planner_parameter_report(planner)


def test_recipe_requires_official_training_selection_and_bounded_loader():
    official = {
        "tokens": ["a", "b"],
        "log_names": ["log"],
        "num_history_frames": 4,
        "num_future_frames": 10,
        "frame_interval": 1,
        "has_route": True,
    }
    config = {
        "RUN": {"SEED": 0},
        "MODEL": {"NAME": "ReCogDrive", "CONFIG": {}},
        "DATA": {
            "SPLIT": "train",
            "SOURCE": {
                "TOKENS": ["a", "b"],
                "LOG_NAMES": ["log"],
                "HISTORY_FRAMES": 4,
                "FUTURE_FRAMES": 10,
                "FRAME_INTERVAL": 1,
                "HAS_ROUTE": True,
            },
        },
        "DATALOADER": {"BATCH_SIZE": 1, "NUM_WORKERS": 0, "SHUFFLE": False},
        "TRAINER": {"AMP": False, "GRADIENT_ACCUMULATION_STEPS": 1},
    }
    validate_recipe(config, official)
    for section, key, value in (
        ("DATA", "SPLIT", "navtest"),
        ("DATALOADER", "SHUFFLE", True),
        ("DATALOADER", "BATCH_SIZE", 8),
        ("MODEL", "CHECKPOINT", "pretrained.ckpt"),
    ):
        changed = copy.deepcopy(config)
        changed[section][key] = value
        with pytest.raises(ValueError):
            validate_recipe(changed, official)
    changed = copy.deepcopy(config)
    changed["DATA"]["SOURCE"]["TOKENS"] = ["missing"]
    with pytest.raises(ValueError, match="official navtrain"):
        validate_recipe(changed, official)
