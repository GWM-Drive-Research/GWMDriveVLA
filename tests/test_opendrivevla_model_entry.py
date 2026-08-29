from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from cwmdrivevla.engine import BaseProcessor, BaseTrainer


FIXTURE = (
    Path(__file__).parent
    / "fixtures"
    / "checkpoints"
    / "opendrivevla_legacy.pt"
)
FIXTURE_HASH = FIXTURE.with_suffix(".sha256")


class _LegacyOracleNative(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.projection.weight.fill_(2.5)
        self.register_buffer("running_scale", torch.tensor(4.5))

    def forward(self, **inputs):
        return {"loss": self.projection(inputs["value"]).mean()}


class _StatefulScaler:
    def __init__(self, state: dict[str, Any] | None = None) -> None:
        self.state = dict(state or {})

    def state_dict(self):
        return dict(self.state)

    def load_state_dict(self, state):
        self.state = dict(state)


def _entry():
    return importlib.import_module("cwmdrivevla.models.opendrivevla.opendrivevla")


def _config(mode: str = "inference", **model_values: Any) -> dict[str, Any]:
    return {
        "RUN": {"MODE": mode},
        "MODEL": {
            "NAME": "OpenDriveVLA",
            "FUTURE_STEPS": 2,
            "INTERVAL_SECONDS": 0.25,
            "MAX_NEW_TOKENS": 17,
            "AUTOCAST_DTYPE": "bfloat16",
            **model_values,
        },
        "TRAINER": {
            "AMP": True,
            "AMP_DTYPE": "bfloat16",
            "MODEL_DTYPE": "bfloat16",
        },
        "OPTIMIZATION": {"NAME": "AdamW", "LR": 0.1, "WEIGHT_DECAY": 0.0},
    }


class _RecordingTokenizer:
    def __init__(self, decoded: str = "[(1.00,2.00),(3.00,4.00)]") -> None:
        self.decoded = decoded
        self.decode_calls: list[tuple[torch.Tensor, bool]] = []

    def batch_decode(self, values, *, skip_special_tokens: bool):
        self.decode_calls.append((values, skip_special_tokens))
        return [self.decoded]


class _RecordingNative(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))
        self.register_buffer("native_buffer", torch.tensor(3.0))
        self.forward_calls: list[dict[str, Any]] = []
        self.generate_calls: list[tuple[torch.Tensor, dict[str, Any]]] = []

    def forward(self, **inputs):
        self.forward_calls.append(inputs)
        return SimpleNamespace(loss=self.weight * inputs["signal"].mean())

    def generate(self, input_ids, **inputs):
        self.generate_calls.append((input_ids, inputs))
        return torch.tensor([[101, 102]], device=input_ids.device)


def _injected_model(*, mode: str = "inference", native=None, tokenizer=None):
    entry = _entry()
    return entry.OpenDriveVLAModel(
        _config(mode),
        native_model=native or _RecordingNative(),
        tokenizer=tokenizer or _RecordingTokenizer(),
        train_formatter=lambda conversations, selected: {
            "input_ids": torch.tensor([[1]], dtype=torch.long),
            "labels": torch.tensor([[1]], dtype=torch.long),
        },
        eval_formatter=lambda question, selected: torch.tensor(
            [1], dtype=torch.long
        ),
    )


def test_legacy_checkpoint_oracle_hash_and_distinguishable_state_are_fixed():
    digest = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()
    assert digest == FIXTURE_HASH.read_text(encoding="utf-8").split()[0]
    checkpoint = torch.load(FIXTURE, map_location="cpu", weights_only=False)
    assert set(checkpoint) == {
        "model",
        "optimizer",
        "optimizers",
        "schedulers",
        "scaler",
        "global_step",
    }
    assert set(checkpoint["model"]) == {"projection.weight", "running_scale"}
    assert float(checkpoint["model"]["projection.weight"]) == pytest.approx(
        2.351741075515747
    )
    assert float(checkpoint["model"]["running_scale"]) == 4.5
    assert checkpoint["global_step"] == 11
    assert checkpoint["scaler"] == {"scale": 4096.0, "growth_tracker": 9}
    assert len(checkpoint["optimizers"]) == 1
    assert len(checkpoint["schedulers"]) == 1
    state = checkpoint["optimizers"][0]["state"][0]
    assert float(state["exp_avg"]) == pytest.approx(0.0725)
    assert checkpoint["schedulers"][0]["last_epoch"] == 2


def test_injected_training_delegates_exact_native_kwargs_and_scalar_loss():
    native = _RecordingNative()
    model = _injected_model(mode="train", native=native)
    model.train()
    batch = {
        "sample_id": "sample-a",
        "question": "ignored metadata",
        "input_ids": torch.tensor([[4, 5]], dtype=torch.long),
        "labels": torch.tensor([[6, 7]], dtype=torch.long),
        "signal": torch.tensor([3.0]),
        "uniad_data": {"img": torch.tensor([8.0])},
    }

    output = model(batch)
    result = model.get_loss(output, batch)

    assert len(native.forward_calls) == 1
    assert set(native.forward_calls[0]) == {
        "input_ids",
        "labels",
        "signal",
        "uniad_data",
    }
    assert native.forward_calls[0]["input_ids"].device == native.weight.device
    assert result.loss == 6.0
    assert result.metrics == {"lm_loss": torch.tensor(6.0)}


def test_injected_forward_enters_model_local_native_autocast(monkeypatch):
    native = _RecordingNative()
    model = _injected_model(mode="train", native=native)
    model.train()
    events: list[tuple[str, str, torch.dtype] | tuple[str]] = []

    @contextmanager
    def recording_autocast(*, device_type, dtype):
        events.append(("enter", device_type, dtype))
        yield
        events.append(("exit",))

    monkeypatch.setattr(torch, "autocast", recording_autocast)
    monkeypatch.setattr(
        model,
        "_native_parameter_device",
        lambda: torch.device("cuda", 3),
    )

    class _DeviceNeutralIds:
        def to(self, device):
            assert device == torch.device("cuda", 3)
            return self

    model({"input_ids": _DeviceNeutralIds(), "signal": torch.tensor([2.0])})

    assert events == [
        ("enter", "cuda", torch.bfloat16),
        ("exit",),
    ]


def test_injected_eval_generation_and_canonical_prediction_are_exact():
    native = _RecordingNative()
    tokenizer = _RecordingTokenizer()
    model = _injected_model(native=native, tokenizer=tokenizer)
    model.eval()
    batch = {
        "sample_id": "sample-a",
        "question": "ignored metadata",
        "input_ids": torch.tensor([[4, 5]], dtype=torch.long),
        "uniad_data": {"img": torch.tensor([8.0])},
    }

    output = model(batch)
    predictions = model.get_predictions(output, batch)

    assert len(native.generate_calls) == 1
    input_ids, kwargs = native.generate_calls[0]
    assert input_ids.device == native.weight.device
    assert kwargs == {
        "uniad_data": {"img": torch.tensor([8.0])},
        "do_sample": False,
        "temperature": 0,
        "max_new_tokens": 17,
        "num_beams": 1,
    }
    assert tokenizer.decode_calls == [(output.generated_ids, True)]
    assert output.texts == ["[(1.00,2.00),(3.00,4.00)]"]
    np.testing.assert_array_equal(
        predictions[0]["planning"]["trajectory"],
        np.asarray([[2.0, -1.0], [4.0, -3.0]], dtype=np.float32),
    )
    assert {
        key: value
        for key, value in predictions[0]["planning"].items()
        if key != "trajectory"
    } == {
        "representation": "absolute",
        "coordinate_system": "x_forward_y_left_z_up",
        "interval_seconds": 0.25,
    }
    assert predictions[0]["language"] == {
        "answer": "[(1.00,2.00),(3.00,4.00)]"
    }


def test_injected_wrapper_preserves_native_state_domain_and_load_signatures():
    native = _RecordingNative()
    model = _injected_model(native=native)

    state = model.state_dict()
    assert set(state) == {"weight", "native_buffer"}
    assert not any(name.startswith("native_model.") for name in state)
    destination: OrderedDict[str, torch.Tensor] = OrderedDict()
    returned = model.state_dict(
        destination=destination,
        prefix="official.",
        keep_vars=True,
    )
    assert returned is destination
    assert set(destination) == {"official.weight", "official.native_buffer"}
    assert destination["official.weight"].requires_grad

    exact = {name: value.detach().clone() for name, value in state.items()}
    exact["weight"] = torch.tensor(9.0)
    result = model.load_state_dict(exact, strict=True, assign=False)
    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert native.weight.detach() == 9.0

    partial = {"weight": torch.tensor(7.0), "unexpected": torch.tensor(1.0)}
    result = model.load_state_dict(partial, strict=False, assign=False)
    assert result.missing_keys == ["native_buffer"]
    assert result.unexpected_keys == ["unexpected"]


def test_framework_resume_restores_legacy_native_optimizer_scheduler_and_step():
    native = _LegacyOracleNative()
    model = _injected_model(mode="train", native=native)
    resume_config = _config("train")
    resume_config["TRAINER"]["MODEL_DTYPE"] = "float32"
    trainer = BaseTrainer(
        resume_config,
        model=model,
        processor=BaseProcessor({}),
        train_loader=[],
        device="cpu",
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        trainer.optimizer, step_size=1, gamma=0.5
    )
    trainer.schedulers = (scheduler,)
    trainer.scaler = _StatefulScaler()

    result = trainer.load_checkpoint(FIXTURE, strict=True)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert trainer.global_step == 11
    assert trainer.scaler.state == {"scale": 4096.0, "growth_tracker": 9}
    assert trainer.schedulers[0].last_epoch == 2
    assert float(native.projection.weight.detach()) == pytest.approx(
        2.351741075515747
    )
    assert float(native.running_scale) == 4.5
    optimizer_state = trainer.optimizer.state[native.projection.weight]
    assert float(optimizer_state["exp_avg"]) == pytest.approx(0.0725)
