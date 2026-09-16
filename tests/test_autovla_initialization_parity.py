from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cwmdrivevla.engine.distributed import DistributedContext


def _entry():
    return importlib.import_module("cwmdrivevla.models.autovla.autovla")


def _single_context() -> DistributedContext:
    return DistributedContext(False, 0, 1, 0, torch.device("cpu"), None)


class _TinyVLM(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(value))


class _TinyCore(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.vlm = _TinyVLM(value)


class _TinyGRPO(torch.nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.autovla = _TinyCore(1.0)
        self.reference_model = _TinyCore(2.0)
        checkpoint = torch.load(
            config["model"]["sft_model_path"],
            map_location="cpu",
            weights_only=False,
        )["state_dict"]
        reference_state = {
            name.removeprefix("autovla.").removeprefix("drivevla."): value
            for name, value in checkpoint.items()
        }
        self.reference_model.load_state_dict(reference_state, strict=False)
        self.reference_model.eval()


class _TinyPeftVLM(torch.nn.Module):
    def __init__(self, base_model: torch.nn.Module) -> None:
        super().__init__()
        self.base_model = base_model
        self.base_model.requires_grad_(False)
        self.lora_adapter = torch.nn.Parameter(torch.tensor(0.0))


def _config(asset_root, *, checkpoint: str = "", lora: bool = False):
    return {
        "MODEL": {
            "NAME": "AutoVLA",
            "STAGE": "grpo",
            "ASSET_ROOT": str(asset_root),
            "CHECKPOINT": checkpoint,
            "CHECKPOINT_STRICT": False,
            "CONFIG": {
                "MODEL": {
                    "SFT_MODEL_PATH": "sft.ckpt",
                    "LORA": {
                        "USE": lora,
                        "TASK_TYPE": "CAUSAL_LM",
                        "TARGET_MODULES": ["q_proj", "v_proj"],
                        "R": 4,
                        "ALPHA": 8,
                        "DROPOUT": 0.05,
                        "BIAS": "none",
                    },
                },
                "INFERENCE": {},
            },
        }
    }


def _write_policy_checkpoint(path, value: float) -> None:
    torch.save({"state_dict": {"autovla.vlm.weight": torch.tensor(value)}}, path)


def test_grpo_from_config_initializes_policy_from_sft_and_keeps_reference_frozen_eval(
    tmp_path, monkeypatch
):
    entry = _entry()
    _write_policy_checkpoint(tmp_path / "sft.ckpt", 7.0)
    monkeypatch.setattr(entry, "GRPOAutoVLA", _TinyGRPO)

    model = entry.AutoVLAModel.from_config(
        _config(tmp_path),
        device=torch.device("cpu"),
        distributed=_single_context(),
    )

    assert model.native_module.autovla.vlm.weight.detach() == 7.0
    assert model.native_module.reference_model.vlm.weight.detach() == 7.0
    assert not model.native_module.reference_model.training
    assert not any(
        parameter.requires_grad
        for parameter in model.native_module.reference_model.parameters()
    )

    model.train()

    assert model.native_module.autovla.training
    assert not model.native_module.reference_model.training


def test_grpo_from_config_applies_lora_after_loading_sft_policy(tmp_path, monkeypatch):
    entry = _entry()
    _write_policy_checkpoint(tmp_path / "sft.ckpt", 7.0)
    monkeypatch.setattr(entry, "GRPOAutoVLA", _TinyGRPO)
    observed: dict[str, Any] = {}

    class FakeLoraConfig:
        def __init__(self, **values):
            observed["config"] = values

    def fake_get_peft_model(base_model, _config):
        observed["policy_before_lora"] = float(base_model.weight.detach())
        return _TinyPeftVLM(base_model)

    monkeypatch.setitem(
        sys.modules,
        "peft",
        SimpleNamespace(
            LoraConfig=FakeLoraConfig,
            TaskType=SimpleNamespace(CAUSAL_LM="causal"),
            get_peft_model=fake_get_peft_model,
        ),
    )

    model = entry.AutoVLAModel.from_config(
        _config(tmp_path, lora=True),
        device=torch.device("cpu"),
        distributed=_single_context(),
    )

    assert observed == {
        "policy_before_lora": 7.0,
        "config": {
            "task_type": "causal",
            "target_modules": ["q_proj", "v_proj"],
            "r": 4,
            "lora_alpha": 8,
            "lora_dropout": 0.05,
            "bias": "none",
        },
    }
    policy = model.native_module.autovla.vlm
    assert isinstance(policy, _TinyPeftVLM)
    assert [name for name, value in policy.named_parameters() if value.requires_grad] == [
        "lora_adapter"
    ]
    assert not isinstance(model.native_module.reference_model.vlm, _TinyPeftVLM)

    resume_state = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    resume_state["autovla.vlm.lora_adapter"] = torch.tensor(3.0)
    result = model.load_state_dict(resume_state, strict=True)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert policy.lora_adapter.detach() == 3.0


def test_explicit_policy_initializer_overrides_sft_before_fresh_lora(tmp_path, monkeypatch):
    entry = _entry()
    _write_policy_checkpoint(tmp_path / "sft.ckpt", 7.0)
    _write_policy_checkpoint(tmp_path / "policy.ckpt", 9.0)
    monkeypatch.setattr(entry, "GRPOAutoVLA", _TinyGRPO)
    observed = []

    class FakeLoraConfig:
        def __init__(self, **_values):
            pass

    def fake_get_peft_model(base_model, _config):
        observed.append(float(base_model.weight.detach()))
        return _TinyPeftVLM(base_model)

    monkeypatch.setitem(
        sys.modules,
        "peft",
        SimpleNamespace(
            LoraConfig=FakeLoraConfig,
            TaskType=SimpleNamespace(CAUSAL_LM="causal"),
            get_peft_model=fake_get_peft_model,
        ),
    )

    model = entry.AutoVLAModel.from_config(
        _config(tmp_path, checkpoint="policy.ckpt", lora=True),
        device=torch.device("cpu"),
        distributed=_single_context(),
    )

    assert observed == [9.0]
    assert model.native_module.reference_model.vlm.weight.detach() == 7.0
    assert model.checkpoint_report == {
        "path": str(tmp_path / "policy.ckpt"),
        "target": "native_model",
        "matched": 1,
        "missing": 1,
        "unexpected": 0,
    }


def test_grpo_lora_requires_peft(tmp_path, monkeypatch):
    entry = _entry()
    _write_policy_checkpoint(tmp_path / "sft.ckpt", 7.0)
    monkeypatch.setattr(entry, "GRPOAutoVLA", _TinyGRPO)
    monkeypatch.setitem(sys.modules, "peft", None)

    with pytest.raises(RuntimeError, match="requires peft"):
        entry.AutoVLAModel.from_config(
            _config(tmp_path, lora=True),
            device=torch.device("cpu"),
            distributed=_single_context(),
        )
