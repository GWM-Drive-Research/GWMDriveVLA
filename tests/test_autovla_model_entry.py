from __future__ import annotations

from collections import OrderedDict
import hashlib
import importlib
import json
from pathlib import Path
import pickle
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import torch

from cwmdrivevla.datasets import canonical_collate
from cwmdrivevla.engine.distributed import DistributedContext
import cwmdrivevla.models as models_package
from cwmdrivevla.models.autovla.processor import (
    AutoVLAActionEncoder,
    AutoVLAProcessor,
    AutoVLASFTBatchBuilder,
)
from cwmdrivevla.models.autovla.trainer import AutoVLATrainer
from cwmdrivevla.utils.config import ModelConfigError


FIXTURE = Path(__file__).parent / "fixtures" / "checkpoints" / "autovla_legacy.pt"
FIXTURE_HASH = FIXTURE.with_suffix(".sha256")


def _entry():
    return importlib.import_module("cwmdrivevla.models.autovla.autovla")


def _single_context() -> DistributedContext:
    return DistributedContext(False, 0, 1, 0, torch.device("cpu"), None)


def _config(stage: str = "grpo", **model_values: Any) -> dict[str, Any]:
    return {
        "MODEL": {
            "NAME": "AutoVLA",
            "STAGE": stage,
            "INTERVAL_SECONDS": 0.5,
            "COORDINATE_SYSTEM": "x_forward_y_left_z_up",
            **model_values,
        },
        "TRAINER": {
            "AMP": False,
            "AMP_DTYPE": "float16",
            "MODEL_DTYPE": "float32",
        },
    }


def _official_config() -> dict[str, Any]:
    return {
        "model": {
            "tokens": {"assistant_id": [4, 5]},
            "train_vision_backbone": True,
            "train_lm_backbone": True,
        },
        "training": {
            "learning_rate": 0.01,
            "weight_decay": 0.0,
            "accumulate_grad_batches": 3,
            "lr_warmup_step": 2,
            "lr_step_frequency": 3,
            "lr_step_gamma": 0.5,
        },
    }


class _Leaf(torch.nn.Module):
    def __init__(self, value: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(value, dtype=torch.float32))


class _VLM(torch.nn.Module):
    def __init__(self, visual: float, language: float) -> None:
        super().__init__()
        self.visual = _Leaf(visual)
        self.model = _Leaf(language)


class _InferenceCore(torch.nn.Module):
    def __init__(self, visual: float = 1.0, language: float = 2.0) -> None:
        super().__init__()
        self.vlm = _VLM(visual, language)
        self.register_buffer("core_buffer", torch.tensor(3.0))
        self.device = torch.device("cuda", 7)
        self.predict_calls: list[Any] = []
        self.processor = object()
        self.action_tokenizer = lambda values: "".join(
            f"<action_{int(value)}>" for value in values
        )
        self.video_conf: dict[str, Any] = {}

    def predict(self, input_features: dict[str, Any]):
        self.predict_calls.append(input_features)
        return np.asarray(input_features["trajectory"], dtype=np.float32), input_features["text"]


class _NativeRecipe(torch.nn.Module):
    """Small GRPO-shaped native module with official key and optimizer domains."""

    def __init__(self) -> None:
        super().__init__()
        self.autovla = _InferenceCore(1.0, 2.0)
        self.reference_model = _InferenceCore(11.0, 12.0)
        self.register_buffer("training_reward_buffer", torch.tensor([0.25, 0.75]))
        self.register_buffer("sliding_idx", torch.tensor([1], dtype=torch.long))
        self.register_buffer("window_count", torch.tensor([2], dtype=torch.long))
        self.configure_calls = 0
        self.training_calls: list[Any] = []

    def training_step(self, batch):
        self.training_calls.append(batch)
        return self.autovla.vlm.visual.weight + self.autovla.vlm.model.weight

    def configure_optimizers(self):
        self.configure_calls += 1
        optimizer = torch.optim.AdamW(
            [self.autovla.vlm.visual.weight, self.autovla.vlm.model.weight],
            lr=0.1,
            weight_decay=0.0,
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda step: 1.0 / (step + 1)
        )
        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]


class _StatefulScaler:
    def __init__(self, state: dict[str, Any] | None = None) -> None:
        self.state = dict(state or {})

    def state_dict(self):
        return dict(self.state)

    def load_state_dict(self, state):
        self.state = dict(state)


EXPECTED_NATIVE_KEYS = {
    "autovla.core_buffer",
    "autovla.vlm.visual.weight",
    "autovla.vlm.model.weight",
    "reference_model.core_buffer",
    "reference_model.vlm.visual.weight",
    "reference_model.vlm.model.weight",
    "training_reward_buffer",
    "sliding_idx",
    "window_count",
}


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
    assert set(checkpoint["model"]) == EXPECTED_NATIVE_KEYS
    assert checkpoint["global_step"] == 7
    assert checkpoint["scaler"] == {"scale": 2048.0, "growth_tracker": 5}
    states = checkpoint["optimizers"][0]["state"]
    assert [float(states[index]["exp_avg"]) for index in (0, 1)] == pytest.approx(
        [0.0725, 0.2175]
    )


def test_entry_is_dependency_light_and_resolves_convention_components():
    code = """
import json, sys
from cwmdrivevla.models import resolve_model_components
components = resolve_model_components('AutoVLA')
print(json.dumps({
    'model': components.model_class.__name__,
    'processor': components.processor_class.__name__,
    'trainer': components.trainer_class.__name__,
    'heavy': sorted(name for name in ('pytorch_lightning', 'transformers', 'qwen_vl_utils') if name in sys.modules),
}))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "model": "AutoVLAModel",
        "processor": "AutoVLAProcessor",
        "trainer": "AutoVLATrainer",
        "heavy": [],
    }


def test_convention_resolution_does_not_attempt_discoverable_broken_lightning():
    code = r"""
import importlib.abc
import importlib.util
import json
import sys

attempted = []

class BrokenLightningLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        attempted.append(module.__name__)
        raise ImportError("simulated installed-Lightning dependency failure")

class BrokenLightningFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "pytorch_lightning":
            return importlib.util.spec_from_loader(fullname, BrokenLightningLoader())
        return None

sys.meta_path.insert(0, BrokenLightningFinder())

from cwmdrivevla.models import resolve_model_components

components = resolve_model_components("AutoVLA")
heavy_names = (
    "cwmdrivevla.models.autovla.lightning_modules",
    "pytorch_lightning",
    "transformers",
    "qwen_vl_utils",
)
print(json.dumps({
    "attempted": attempted,
    "model": components.model_class.__name__,
    "processor": components.processor_class.__name__,
    "trainer": components.trainer_class.__name__,
    "heavy": sorted(name for name in heavy_names if name in sys.modules),
}))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "attempted": [],
        "model": "AutoVLAModel",
        "processor": "AutoVLAProcessor",
        "trainer": "AutoVLATrainer",
        "heavy": [],
    }


def test_from_config_normalizes_official_config_and_restores_cwd(tmp_path, monkeypatch):
    entry = _entry()
    working = tmp_path / "official"
    working.mkdir()
    previous = Path.cwd()
    calls = []

    def build_native(config):
        calls.append((config, Path.cwd()))
        return _NativeRecipe()

    monkeypatch.setattr(entry, "SFTAutoVLA", build_native)
    model = entry.AutoVLAModel.from_config(
        _config(
            "sft",
            WORKING_DIRECTORY=str(working),
            OFFICIAL_CONFIG={
                "MODEL": {"TOKENS": {"ASSISTANT_ID": [7, 8]}},
                "TRAINING": {"ACCUMULATE_GRAD_BATCHES": 4},
            },
        ),
        device=torch.device("cpu"),
        distributed=_single_context(),
    )

    assert Path.cwd() == previous
    assert calls == [(model.official_config, working.resolve())]
    assert model.official_config == {
        "model": {"tokens": {"assistant_id": [7, 8]}},
        "training": {"accumulate_grad_batches": 4},
    }

    def explode(_config):
        assert Path.cwd() == working.resolve()
        raise RuntimeError("construction failed")

    monkeypatch.setattr(entry, "SFTAutoVLA", explode)
    with pytest.raises(RuntimeError, match="construction failed"):
        entry.AutoVLAModel.from_config(
            _config(
                "sft",
                WORKING_DIRECTORY=str(working),
                OFFICIAL_CONFIG={"MODEL": {}},
            ),
            device=torch.device("cpu"),
            distributed=_single_context(),
        )
    assert Path.cwd() == previous


def test_checkpoint_prefix_selection_diagnostics_and_zero_match(tmp_path):
    entry = _entry()
    native = _NativeRecipe()
    model = entry.AutoVLAModel(
        _config(),
        native_module=native,
        inference_core=native.autovla,
        official_config=_official_config(),
        distributed=_single_context(),
    )
    checkpoint_path = tmp_path / "official.ckpt"
    torch.save(
        {
            "state_dict": {
                "drivevla.vlm.visual.weight": torch.tensor(9.0),
                "drivevla.core_buffer": torch.tensor(13.0),
                "orphan": torch.tensor(17.0),
            }
        },
        checkpoint_path,
    )

    report = model.load_official_checkpoint(checkpoint_path, strict=False)

    assert report == {
        "path": str(checkpoint_path),
        "target": "prediction_model",
        "matched": 2,
        "missing": 1,
        "unexpected": 1,
    }
    assert native.autovla.vlm.visual.weight.detach() == 9.0
    assert native.autovla.core_buffer == 13.0
    assert entry._matching_state_keys(
        native.autovla, {"vlm.visual.weight": torch.zeros(2)}
    ) == 0

    no_match = tmp_path / "no-match.ckpt"
    torch.save({"state_dict": {"unknown": torch.tensor(1.0)}}, no_match)
    with pytest.raises(ModelConfigError, match="no parameters matching"):
        model.load_official_checkpoint(no_match, strict=False)


def test_wrapper_preserves_native_state_signatures_keys_and_strict_load():
    entry = _entry()
    native = _NativeRecipe()
    model = entry.AutoVLAModel(
        _config(),
        native_module=native,
        inference_core=native.autovla,
        official_config=_official_config(),
        distributed=_single_context(),
    )

    state = model.state_dict()
    assert set(state) == EXPECTED_NATIVE_KEYS
    assert not any(name.startswith(("native_module.", "_native_module.")) for name in state)
    destination: OrderedDict[str, torch.Tensor] = OrderedDict()
    returned = model.state_dict(destination=destination, prefix="official.", keep_vars=True)
    assert returned is destination
    assert set(destination) == {f"official.{name}" for name in EXPECTED_NATIVE_KEYS}
    assert destination["official.autovla.vlm.visual.weight"].requires_grad

    exact = {name: value.detach().clone() for name, value in state.items()}
    exact["autovla.vlm.visual.weight"] = torch.tensor(21.0)
    result = model.load_state_dict(exact, strict=True, assign=False)
    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert native.autovla.vlm.visual.weight.detach() == 21.0

    partial = dict(exact)
    partial.pop("window_count")
    partial["unexpected_buffer"] = torch.tensor(0.0)
    result = model.load_state_dict(partial, strict=False, assign=False)
    assert result.missing_keys == ["window_count"]
    assert result.unexpected_keys == ["unexpected_buffer"]


def test_framework_checkpoint_resumes_native_optimizer_scheduler_scaler_and_step():
    entry = _entry()
    native = _NativeRecipe()
    model = entry.AutoVLAModel(
        _config(),
        native_module=native,
        inference_core=native.autovla,
        official_config=_official_config(),
        distributed=_single_context(),
    )
    trainer = AutoVLATrainer(
        _config(),
        model=model,
        processor=AutoVLAProcessor({}),
        train_loader=[],
        device="cpu",
    )
    trainer.scaler = _StatefulScaler()

    result = trainer.load_checkpoint(FIXTURE, strict=True)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert trainer.global_step == 7
    assert trainer.scaler.state == {"scale": 2048.0, "growth_tracker": 5}
    assert trainer.schedulers[0].last_epoch == 2
    names = {id(value): name for name, value in native.named_parameters()}
    moments = {
        names[id(parameter)]: float(state["exp_avg"])
        for parameter, state in trainer.optimizers[0].state.items()
    }
    assert moments == pytest.approx(
        {
            "autovla.vlm.visual.weight": 0.0725,
            "autovla.vlm.model.weight": 0.2175,
        }
    )


def test_inference_delegates_and_returns_canonical_payloads_and_tracks_device():
    entry = _entry()
    native = _NativeRecipe()
    model = entry.AutoVLAModel(
        _config("sft"),
        native_module=native,
        inference_core=native.autovla,
        official_config=_official_config(),
        distributed=_single_context(),
    )
    native.autovla.device = torch.device("cuda", 7)
    model.to("cpu")
    assert native.autovla.device == torch.device("cpu")
    model.eval()
    batch = {
        "input_features": [
            {"trajectory": [[1.0, 2.0], [3.0, 4.0]], "text": "first"},
            {"trajectory": [[5.0, 6.0]], "text": "second"},
        ]
    }

    output = model(batch)
    predictions = model.get_predictions(output, batch)

    assert native.autovla.predict_calls == batch["input_features"]
    assert [value["language"] for value in predictions] == [
        {"answer": "first"},
        {"answer": "second"},
    ]
    np.testing.assert_array_equal(
        predictions[0]["planning"]["trajectory"],
        np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
    )
    assert {
        key: value
        for key, value in predictions[0]["planning"].items()
        if key != "trajectory"
    } == {
        "representation": "absolute",
        "coordinate_system": "x_forward_y_left_z_up",
        "interval_seconds": 0.5,
    }


def _canonical_sample(sample_id: str) -> dict[str, Any]:
    images = {
        name: [f"{sample_id}-{name}-{index}.jpg" for index in range(4)]
        for name in ("front_camera", "front_left_camera", "front_right_camera")
    }
    return {
        "meta": {"sample_id": sample_id, "dataset": "navsim"},
        "sensors": {"images": images},
        "ego": {"status": {"velocity": [3.0, 4.0], "acceleration": [0.0, 1.0]}},
        "navigation": {"command": "keep forward"},
        "features": {},
        "targets": {
            "planning": {
                "trajectory": [[float(index), 0.0] for index in range(10)],
                "action_tokens": list(range(10)),
                "coordinate_system": "x_forward_y_left_z_up",
                "representation": "absolute",
            }
        },
    }


def test_grpo_processor_uses_single_sample_payload_and_rejects_larger_batches():
    entry = _entry()
    native = _NativeRecipe()
    model = entry.AutoVLAModel(
        _config(),
        native_module=native,
        inference_core=native.autovla,
        official_config=_official_config(),
        distributed=_single_context(),
    )
    processor = AutoVLAProcessor.from_model(_config(), model)

    value = processor.prepare(canonical_collate([_canonical_sample("token-a")]), training=True)

    assert value["token"] == "token-a"
    assert value["input_features"]["driving_command"] == "keep forward"
    assert "sample_id" not in value
    with pytest.raises(ValueError, match="batch size 1"):
        processor.prepare(
            canonical_collate([_canonical_sample("token-a"), _canonical_sample("token-b")]),
            training=True,
        )


def test_processor_from_model_builds_scoped_objects_without_leaking_them(tmp_path):
    entry = _entry()
    working = tmp_path / "official"
    working.mkdir()
    codebook = np.zeros((2, 1, 4, 2), dtype=np.float32)
    with (working / "codebook.pkl").open("wb") as stream:
        pickle.dump({"token_all": {"veh": codebook}}, stream)
    official = _official_config()
    official["model"]["codebook_cache_path"] = "codebook.pkl"
    native = _NativeRecipe()
    model = entry.AutoVLAModel(
        _config("sft", WORKING_DIRECTORY=str(working)),
        native_module=native,
        inference_core=native.autovla,
        official_config=official,
        distributed=_single_context(),
    )
    previous = Path.cwd()

    processor = AutoVLAProcessor.from_model(model.config, model)

    assert Path.cwd() == previous
    assert isinstance(processor.action_encoder, AutoVLAActionEncoder)
    assert isinstance(processor.training_batch_builder, AutoVLASFTBatchBuilder)
    assert not hasattr(model, "action_encoder")
    assert not hasattr(model, "training_batch_builder")


def test_public_build_uses_convention_and_removes_only_autovla_legacy_entry():
    entry = _entry()
    components = models_package.resolve_model_components("AutoVLA")
    assert "autovla" not in models_package.LEGACY_TRAINER_SPECS
    assert "autovla" not in models_package.TRAINER_SPECS
    assert models_package.LEGACY_TRAINER_SPECS == {
        "drivemoe": "cwmdrivevla.models.drivemoe.trainer:DriveMoETrainer",
        "opendrivevla": "cwmdrivevla.models.opendrivevla.trainer:OpenDriveVLATrainer",
        "unidrivevla": "cwmdrivevla.models.unidrivevla.trainer:UniDriveVLATrainer",
    }
    assert components.model_class is entry.AutoVLAModel
    assert components.processor_class is AutoVLAProcessor
    assert components.trainer_class is AutoVLATrainer
    assert models_package.trainer_class("AutoVLA") is AutoVLATrainer

    native = _NativeRecipe()
    model = entry.AutoVLAModel(
        _config(),
        native_module=native,
        inference_core=native.autovla,
        official_config=_official_config(),
        distributed=_single_context(),
    )
    trainer = models_package.build_trainer(
        _config(),
        model=model,
        processor=AutoVLAProcessor({}),
        train_loader=[],
        device="cpu",
    )
    assert isinstance(trainer, AutoVLATrainer)
    assert trainer.model is model
    assert native.configure_calls == 1
    methods = {
        name
        for name, value in AutoVLATrainer.__dict__.items()
        if callable(value) and not name.startswith("__")
    }
    assert methods == {"build_optimizer", "build_scheduler"}
