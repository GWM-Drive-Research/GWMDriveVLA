"""Stage-1 train-to-test regression, without loading multi-GB backbones."""

import pytest
import torch

from cwmdrivevla.utils.config import ModelConfigError
from tests.test_drivemoe_model_entry import (
    _RecordingNative, _config, _entry, _injected_model, _official, _single_context,
)


@pytest.mark.parametrize("stage", [1, 2])
def test_eval_constructs_and_loads_matching_framework_stage(monkeypatch, tmp_path, stage):
    entry = _entry()
    native = _RecordingNative()
    target = {name: torch.full_like(value, 12.0) for name, value in native.state_dict().items()}
    checkpoint = tmp_path / "trained.pt"
    torch.save({"model": target, "model_metadata": {
        "schema_version": 1, "model": "drivemoe", "stage": stage,
        "horizon_steps": 2, "cond_steps": 5,
    }}, checkpoint)
    config = _config("eval", CHECKPOINT=str(checkpoint))
    official = _official(stage, load_pretrained_weights=True)
    # Only substitute the multi-GB construction and tokenizer; real checkpoint
    # selection, metadata checks and tensor loading must execute.
    monkeypatch.setattr(entry, "compile_drivemoe_config", lambda value: (value["MODEL"], official))
    monkeypatch.setattr(entry, "_build_native_model", lambda value: native)
    monkeypatch.setattr(entry, "_build_model_processor", lambda value: object())
    model = entry.DriveMoEModel.from_config(
        config, device=torch.device("cpu"), distributed=_single_context(),
    )
    assert model.stage == stage
    assert native.events == ["freeze_all"]
    for value in model.state_dict().values():
        assert torch.all(value == 12.0)


@pytest.mark.parametrize("stage", [1, 2])
def test_eval_accepts_same_stage_metadata(stage):
    _injected_model(stage=stage).validate_checkpoint_metadata(
        {"stage": stage, "horizon_steps": 2, "cond_steps": 5}, context="evaluation",
    )


@pytest.mark.parametrize("stage,other", [(1, 2), (2, 1)])
@pytest.mark.parametrize("field", ["stage", "horizon_steps", "cond_steps"])
def test_eval_rejects_mismatched_stage_horizon_or_conditioning_atomically(tmp_path, stage, other, field):
    model = _injected_model(stage=stage)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    metadata = {"stage": stage, "horizon_steps": 2, "cond_steps": 5}
    metadata[field] = other if field == "stage" else 99
    checkpoint = tmp_path / "mismatch.pt"
    torch.save({"model": {name: torch.zeros_like(value) for name, value in before.items()}, **metadata}, checkpoint)
    with pytest.raises(ModelConfigError):
        model.load_official_checkpoint(checkpoint, context="evaluation")
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name])


@pytest.mark.parametrize("stage", [0, 3])
def test_eval_rejects_unsupported_stage_metadata(stage):
    with pytest.raises(ModelConfigError):
        _injected_model(stage=stage).validate_checkpoint_metadata(
            {"stage": stage, "horizon_steps": 2, "cond_steps": 5}, context="evaluation",
        )


def test_stage1_eval_does_not_fall_back_to_paligemma_initializer(monkeypatch, tmp_path):
    entry = _entry()
    official = _official(1, load_pretrained_weights=True, pretrained_model_path=str(tmp_path))
    monkeypatch.setattr(entry, "compile_drivemoe_config", lambda value: (value["MODEL"], official))
    def unexpected_build(value):
        raise AssertionError("Evaluation constructed an untrained backbone without a checkpoint")
    monkeypatch.setattr(entry, "_build_native_model", unexpected_build)
    with pytest.raises(ModelConfigError, match="checkpoint"):
        entry.DriveMoEModel.from_config(
            _config("eval", CHECKPOINT=""), device=torch.device("cpu"), distributed=_single_context(),
        )
