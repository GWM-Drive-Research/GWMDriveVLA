from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy

import pytest
import torch

import cwmdrivevla.models as models_package
from cwmdrivevla.engine.contracts import LossResult
from cwmdrivevla.engine.processor import BaseProcessor
from cwmdrivevla.engine.trainer import BaseTrainer
from cwmdrivevla.models.base import BaseModel


def _canonical_batch(*sample_ids: str) -> dict[str, object]:
    return {
        "meta": {"sample_id": list(sample_ids)},
        "sensors": {},
        "ego": {},
        "navigation": {},
        "features": {"values": torch.arange(len(sample_ids), dtype=torch.float32)},
        "targets": {},
    }


def _planning_prediction(value: float) -> dict[str, dict[str, object]]:
    return {
        "planning": {
            "trajectory": [[value, value + 1.0]],
            "interval_seconds": 0.5,
            "coordinate_system": "x_forward_y_left_z_up",
            "representation": "absolute",
        }
    }


class _RecordingModel(BaseModel):
    events: list[tuple[object, ...]] = []

    def __init__(self, config: Mapping[str, object]) -> None:
        super().__init__(config)
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    @classmethod
    def from_config(cls, config, *, device, distributed):
        cls.events.append(("model.from_config", config, device, distributed))
        return cls(config)

    def forward(self, batch):
        self.events.append(("model.forward", batch))
        return self.weight * batch["values"].sum()

    def get_loss(self, output, batch):
        self.events.append(("model.get_loss", output, batch))
        return LossResult(output)

    def get_predictions(self, output, batch, canonical_batch=None):
        self.events.append(
            ("model.get_predictions", output, batch, canonical_batch)
        )
        return [_planning_prediction(float(value)) for value in batch["values"]]


class _RecordingProcessor(BaseProcessor):
    @classmethod
    def from_model(cls, config, model):
        _RecordingModel.events.append(("processor.from_model", config, model))
        return cls(config)

    def prepare(self, canonical_batch, *, training):
        _RecordingModel.events.append(("processor.prepare", canonical_batch, training))
        return {"values": canonical_batch["features"]["values"]}


def test_base_trainer_builds_model_before_processor_and_uses_shared_calls():
    _RecordingModel.events = []
    config = {
        "MODEL": {"NAME": "Recording"},
        "TRAINER": {"AMP_DTYPE": "float16"},
    }
    batch = _canonical_batch("sample-a", "sample-b")

    trainer = BaseTrainer(
        config,
        model_class=_RecordingModel,
        processor_class=_RecordingProcessor,
        train_loader=[batch],
        eval_loader=[batch],
        device="cpu",
    )
    trainer.train_step(batch)
    predictions = trainer.prediction_step(batch)

    names = [event[0] for event in _RecordingModel.events]
    assert names == [
        "model.from_config",
        "processor.from_model",
        "processor.prepare",
        "model.forward",
        "model.get_loss",
        "processor.prepare",
        "model.forward",
        "model.get_predictions",
    ]
    assert _RecordingModel.events[0][1] == config
    assert _RecordingModel.events[0][2] == torch.device("cpu")
    assert _RecordingModel.events[1][1] == config
    assert _RecordingModel.events[1][2] is trainer.model
    assert _RecordingModel.events[2][2] is True
    assert _RecordingModel.events[5][2] is False
    assert len(predictions) == 2


class _IdentityModel(BaseModel):
    def forward(self, batch):
        self.last_batch = batch
        values = batch["features"]["values"]
        return [_planning_prediction(float(value)) for value in values]


def test_absent_processor_class_uses_identity_conversion():
    batch = _canonical_batch("sample-a", "sample-b")
    trainer = BaseTrainer(
        {"MODEL": {"NAME": "Identity"}},
        model_class=_IdentityModel,
        eval_loader=[batch],
        device="cpu",
    )

    predictions = trainer.prediction_step(batch)

    assert isinstance(trainer.processor, BaseProcessor)
    assert trainer.model.last_batch == batch
    assert len(predictions) == 2


class _PlainProcessor(BaseProcessor):
    pass


def test_processor_without_from_model_override_receives_only_model_config():
    trainer = BaseTrainer(
        {"MODEL": {"NAME": "Identity", "TOKEN": "value"}, "TRAINER": {"AMP": False}},
        model_class=_IdentityModel,
        processor_class=_PlainProcessor,
        eval_loader=[],
        device="cpu",
    )

    assert trainer.processor.config == {"NAME": "Identity", "TOKEN": "value"}


class _ExplodingModel(_IdentityModel):
    @classmethod
    def from_config(cls, config, *, device, distributed):
        raise AssertionError("injected model must win")


class _ExplodingProcessor(BaseProcessor):
    @classmethod
    def from_model(cls, config, model):
        raise AssertionError("injected processor must win")


def test_injected_model_and_processor_take_precedence_over_classes():
    model = _IdentityModel({"MODEL": {"NAME": "Identity"}})
    processor = BaseProcessor({})

    trainer = BaseTrainer(
        {"MODEL": {"NAME": "Identity"}},
        model=model,
        processor=processor,
        model_class=_ExplodingModel,
        processor_class=_ExplodingProcessor,
        eval_loader=[],
        device="cpu",
    )

    assert trainer.model is model
    assert trainer.processor is processor


class _DefaultsModel(_IdentityModel):
    def get_trainer_defaults(self):
        return {
            "max_steps": 7,
            "nested": {"default_only": 1, "winner": "model"},
        }


def test_model_trainer_defaults_are_normalized_deep_merged_and_do_not_mutate_input():
    config = {
        "MODEL": {"NAME": "Defaults"},
        "TRAINER": {"nested": {"winner": "explicit", "explicit_only": 2}},
    }
    original = deepcopy(config)

    trainer = BaseTrainer(
        config,
        model_class=_DefaultsModel,
        eval_loader=[],
        device="cpu",
    )

    assert config == original
    assert trainer.config["TRAINER"] == {
        "MAX_STEPS": 7,
        "NESTED": {
            "DEFAULT_ONLY": 1,
            "WINNER": "explicit",
            "EXPLICIT_ONLY": 2,
        },
    }


class _InvalidDefaultsModel(_IdentityModel):
    def get_trainer_defaults(self):
        return ["not", "a", "mapping"]


def test_model_trainer_defaults_must_be_a_mapping():
    with pytest.raises(TypeError, match="trainer defaults.*mapping"):
        BaseTrainer(
            {"MODEL": {"NAME": "InvalidDefaults"}},
            model_class=_InvalidDefaultsModel,
            eval_loader=[],
            device="cpu",
        )


def test_raw_injected_module_contributes_empty_trainer_defaults():
    trainer = BaseTrainer(
        {"MODEL": {"NAME": "Raw"}},
        model=torch.nn.Linear(2, 2),
        eval_loader=[],
        device="cpu",
    )

    assert trainer.config.get("TRAINER", {}) == {}


class _OrderedDataset:
    sample_ids = ("sample-b", "sample-a")

    def __len__(self):
        return len(self.sample_ids)


class _SingleBatchLoader:
    dataset = _OrderedDataset()

    def __iter__(self):
        yield _canonical_batch("sample-a", "sample-b")


def test_base_trainer_pairs_canonical_ids_and_orders_prediction_records():
    trainer = BaseTrainer(
        {"MODEL": {"NAME": "Identity"}},
        model_class=_IdentityModel,
        eval_loader=_SingleBatchLoader(),
        device="cpu",
    )

    records = trainer._prediction_records()

    assert [record["sample_id"] for record in records] == ["sample-b", "sample-a"]
    assert [record["predictions"] for record in records] == [
        _planning_prediction(1.0),
        _planning_prediction(0.0),
    ]


class _CompatibilityModel(BaseModel):
    events: list[str] = []

    def __init__(self, config):
        super().__init__(config)
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, batch):
        self.events.append("shared.forward")
        return self.weight * batch["features"]["values"].sum()

    def get_loss(self, output, batch):
        del batch
        self.events.append("shared.get_loss")
        return LossResult(output)

    def get_predictions(self, output, batch, canonical_batch=None):
        del output, canonical_batch
        self.events.append("shared.get_predictions")
        return [_planning_prediction(float(value)) for value in batch["features"]["values"]]


def _legacy_computation_trainer_class():
    def forward_native(self, native_batch, *, training):
        del training
        _CompatibilityModel.events.append("legacy.forward_native")
        return self.model.weight * native_batch["features"]["values"].sum()

    def compute_loss(self, output, native_batch, canonical_batch):
        del native_batch, canonical_batch
        _CompatibilityModel.events.append("legacy.compute_loss")
        return LossResult(output)

    def decode_predictions(self, output, native_batch, canonical_batch):
        del output, canonical_batch
        _CompatibilityModel.events.append("legacy.decode_predictions")
        return [
            _planning_prediction(float(value))
            for value in native_batch["features"]["values"]
        ]

    return type(
        "SyntheticLegacyTrainer",
        (BaseTrainer,),
        {
            "__module__": "tests.synthetic_legacy",
            "forward_native": forward_native,
            "compute_loss": compute_loss,
            "decode_predictions": decode_predictions,
        },
    )


def test_live_legacy_spec_controls_computation_compatibility(monkeypatch):
    legacy_name = "synthetic_legacy"
    monkeypatch.setitem(
        models_package.LEGACY_TRAINER_SPECS,
        legacy_name,
        "tests.synthetic_legacy:SyntheticLegacyTrainer",
    )
    trainer_class = _legacy_computation_trainer_class()
    batch = _canonical_batch("sample-a")
    active = trainer_class(
        {"MODEL": {"NAME": "Compatibility"}},
        model_class=_CompatibilityModel,
        train_loader=[batch],
        eval_loader=[batch],
        device="cpu",
    )
    _CompatibilityModel.events = []

    active.train_step(batch)
    active.prediction_step(batch)

    assert _CompatibilityModel.events == [
        "legacy.forward_native",
        "legacy.compute_loss",
        "legacy.forward_native",
        "legacy.decode_predictions",
    ]

    monkeypatch.delitem(models_package.LEGACY_TRAINER_SPECS, legacy_name)
    inactive = trainer_class(
        {"MODEL": {"NAME": "Compatibility"}},
        model_class=_CompatibilityModel,
        train_loader=[batch],
        eval_loader=[batch],
        device="cpu",
    )
    _CompatibilityModel.events = []

    inactive.train_step(batch)
    inactive.prediction_step(batch)

    assert _CompatibilityModel.events == [
        "shared.forward",
        "shared.get_loss",
        "shared.forward",
        "shared.get_predictions",
    ]
