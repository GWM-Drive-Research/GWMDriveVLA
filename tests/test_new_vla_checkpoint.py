from pathlib import Path

import pytest
import torch
import yaml

from cwmdrivevla.models._tensor_checkpoint import load_tensor_checkpoint
from cwmdrivevla.utils.config import ModelConfigError


@pytest.mark.parametrize(
    "path",
    [
        "cfgs/recogdrive/navsim_inference.yaml",
        "cfgs/recogdrive/navsim_cached_inference.yaml",
        "cfgs/recogdrive/navsim_il_train.yaml",
        "cfgs/minddrive/bench2drive_inference.yaml",
    ],
)
def test_experiment_templates_follow_public_schema_and_validate(path):
    from cwmdrivevla.models import resolve_model_components
    from cwmdrivevla.models.recogdrive.recogdrive import validate_config as recogdrive_config
    from cwmdrivevla.models.minddrive.official_runtime import validate_config as minddrive_config

    config = yaml.safe_load((Path(__file__).resolve().parents[1] / path).read_text())
    assert config["DATA"]["NAME"] in {"navsim", "bench2drive"}
    assert isinstance(config["DATA"]["SOURCE"], dict)
    name = config["MODEL"]["NAME"]
    assert resolve_model_components(name).model_class is not None
    (recogdrive_config if name == "ReCogDrive" else minddrive_config)(config)
    assert "MODEL_DTYPE" not in config["TRAINER"]


def test_prefixes_and_explicit_rl_critic_exclusion(tmp_path):
    native = torch.nn.Linear(2, 1)
    state = {
        "module.agent.action_head." + key: value.clone()
        for key, value in native.state_dict().items()
    }
    state["module.agent.action_head.old_policy.weight"] = torch.zeros(1, 2)
    path = tmp_path / "official.ckpt"
    torch.save({"state_dict": state}, path)
    report = load_tensor_checkpoint(
        native,
        path,
        prefixes=("module.", "agent.", "action_head."),
        ignore_prefixes=("old_policy.",),
    )
    assert report["matched_keys"] == 2


@pytest.mark.parametrize("error", ["missing", "unexpected", "shape", "collision", "envelope"])
def test_bad_checkpoint_does_not_partially_mutate_model(tmp_path, error):
    native = torch.nn.Linear(2, 1)
    original = {key: value.clone() for key, value in native.state_dict().items()}
    state = {key: torch.zeros_like(value) for key, value in original.items()}
    if error == "missing":
        state.pop("bias")
    if error == "unexpected":
        state["unexpected"] = torch.zeros(1)
    if error == "shape":
        state["weight"] = torch.zeros(2, 2)
    if error == "collision":
        state["module.weight"] = state["weight"]
    payload = {"state_dict": state}
    if error == "envelope":
        payload = {"model": state, "optimizers": [], "global_step": 0}
    path = tmp_path / "wrong.pt"
    torch.save(payload, path)
    with pytest.raises(ModelConfigError):
        load_tensor_checkpoint(native, path, prefixes=("module.",))
    for key, value in native.state_dict().items():
        assert torch.equal(value, original[key])
