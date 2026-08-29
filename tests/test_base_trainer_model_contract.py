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


class _CheckpointMetadataModel(BaseModel):
    def __init__(
        self,
        config,
        *,
        metadata=None,
        reject_metadata: bool = False,
    ):
        super().__init__(config)
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.metadata = {} if metadata is None else metadata
        self.reject_metadata = reject_metadata
        self.validation_calls = []
        self.load_calls = 0

    def forward(self, batch):
        return self.weight * batch["features"]["values"].sum()

    def get_checkpoint_metadata(self):
        return self.metadata

    def validate_checkpoint_metadata(self, metadata, *, context):
        self.validation_calls.append((metadata, context))
        if self.reject_metadata:
            raise ValueError("checkpoint metadata rejected")

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self.load_calls += 1
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


class _CheckpointTrainer(BaseTrainer):
    def build_scheduler(self):
        return torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=1,
            gamma=0.5,
        )


class _ListStateScheduler:
    def __init__(self):
        self.state = ["initial", 0]

    def state_dict(self):
        return list(self.state)

    def load_state_dict(self, state):
        self.state = list(state)

    def step(self):
        self.state[1] += 1


class _ListStateSchedulerTrainer(BaseTrainer):
    def build_scheduler(self):
        return _ListStateScheduler()


class _RecordingScaler:
    def __init__(self, state=None):
        self.state = dict(state or {})
        self.load_calls = 0

    def state_dict(self):
        return dict(self.state)

    def load_state_dict(self, state):
        self.load_calls += 1
        self.state = dict(state)


def _checkpoint_trainer(model, *, eval_only=False):
    kwargs = {"eval_loader": []} if eval_only else {"train_loader": []}
    trainer = _CheckpointTrainer(
        {"MODEL": {"NAME": "CheckpointMetadata"}},
        model=model,
        device="cpu",
        **kwargs,
    )
    trainer.scaler = _RecordingScaler({"scale": 2.0})
    trainer.global_step = 3
    return trainer


_METADATA_ABSENT = object()


def _framework_checkpoint(trainer, *, metadata=_METADATA_ABSENT):
    model_state = {
        name: value.detach().clone() for name, value in trainer.model.state_dict().items()
    }
    model_state["weight"] = torch.tensor(9.0)
    optimizer_state = deepcopy(trainer.optimizer.state_dict())
    optimizer_state["param_groups"][0]["lr"] = 0.75
    scheduler_state = deepcopy(trainer.schedulers[0].state_dict())
    scheduler_state["last_epoch"] = 7
    checkpoint = {
        "model": model_state,
        "optimizer": deepcopy(optimizer_state),
        "optimizers": [optimizer_state],
        "schedulers": [scheduler_state],
        "scaler": {"scale": 16.0},
        "global_step": 11,
    }
    if metadata is not _METADATA_ABSENT:
        checkpoint["model_metadata"] = metadata
    return checkpoint


def test_base_model_checkpoint_metadata_defaults_are_noop():
    model = _RecordingModel({"MODEL": {"NAME": "Recording"}})

    assert model.get_checkpoint_metadata() == {}
    assert model.validate_checkpoint_metadata(None, context="framework") is None


def test_checkpoint_save_omits_empty_metadata_for_base_and_raw_modules(tmp_path):
    models = (
        _RecordingModel({"MODEL": {"NAME": "Recording"}}),
        _CheckpointMetadataModel(
            {"MODEL": {"NAME": "CheckpointMetadata"}}, metadata={}
        ),
        torch.nn.Linear(1, 1),
    )

    for index, model in enumerate(models):
        trainer = BaseTrainer(
            {"MODEL": {"NAME": "Checkpoint"}},
            model=model,
            train_loader=[],
            device="cpu",
        )
        path = trainer.save_checkpoint(tmp_path / f"empty-{index}.pt")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

        assert set(checkpoint) == {
            "model",
            "optimizer",
            "optimizers",
            "schedulers",
            "scaler",
            "global_step",
        }


def test_checkpoint_save_preserves_nonempty_metadata_without_normalization(tmp_path):
    metadata = {
        "schema_version": 1,
        "model": "drivemoe",
        "stage": 2,
        "horizon_steps": 16,
        "cond_steps": 4,
    }
    model = _CheckpointMetadataModel(
        {"MODEL": {"NAME": "CheckpointMetadata"}}, metadata=metadata
    )
    trainer = _checkpoint_trainer(model)

    path = trainer.save_checkpoint(tmp_path / "metadata.pt")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    assert checkpoint["model_metadata"] == metadata
    assert set(checkpoint["model_metadata"]) == {
        "schema_version",
        "model",
        "stage",
        "horizon_steps",
        "cond_steps",
    }


def test_checkpoint_save_rejects_nonmapping_metadata_before_writing(tmp_path):
    model = _CheckpointMetadataModel(
        {"MODEL": {"NAME": "CheckpointMetadata"}}, metadata=["invalid"]
    )
    trainer = _checkpoint_trainer(model)
    path = tmp_path / "invalid-metadata.pt"

    with pytest.raises(TypeError, match="checkpoint metadata.*mapping"):
        trainer.save_checkpoint(path)

    assert not path.exists()


def test_custom_scheduler_sequence_state_round_trips_through_checkpoint(tmp_path):
    source = _ListStateSchedulerTrainer(
        {"MODEL": {"NAME": "ListStateScheduler"}},
        model=_RecordingModel({"MODEL": {"NAME": "Recording"}}),
        train_loader=[],
        device="cpu",
    )
    source.schedulers[0].state = ["warmup", 7]
    path = source.save_checkpoint(tmp_path / "list-scheduler-state.pt")
    target = _ListStateSchedulerTrainer(
        {"MODEL": {"NAME": "ListStateScheduler"}},
        model=_RecordingModel({"MODEL": {"NAME": "Recording"}}),
        train_loader=[],
        device="cpu",
    )

    target.load_checkpoint(path)

    assert target.schedulers[0].state == ["warmup", 7]


@pytest.mark.parametrize(
    "case",
    [
        "missing_model",
        "missing_optimizers",
        "missing_schedulers",
        "missing_scaler",
        "missing_global_step",
        "model_type",
        "optimizers_type",
        "schedulers_type",
        "scaler_type",
        "global_bool",
        "optimizer_count",
        "scheduler_count",
    ],
)
def test_framework_checkpoint_preflight_rejects_before_any_state_mutation(
    tmp_path, case
):
    model = _CheckpointMetadataModel(
        {"MODEL": {"NAME": "CheckpointMetadata"}}
    )
    trainer = _checkpoint_trainer(model)
    checkpoint = _framework_checkpoint(trainer)
    if case.startswith("missing_"):
        checkpoint.pop(case.removeprefix("missing_"))
    elif case == "model_type":
        checkpoint["model"] = []
    elif case == "optimizers_type":
        checkpoint["optimizers"] = {"bad": "state"}
    elif case == "schedulers_type":
        checkpoint["schedulers"] = {"bad": "state"}
    elif case == "scaler_type":
        checkpoint["scaler"] = []
    elif case == "global_bool":
        checkpoint["global_step"] = True
    elif case == "optimizer_count":
        checkpoint["optimizers"] = []
    elif case == "scheduler_count":
        checkpoint["schedulers"] = []
    path = tmp_path / f"invalid-{case}.pt"
    torch.save(checkpoint, path)
    weight_before = model.weight.detach().clone()
    learning_rate_before = trainer.optimizer.param_groups[0]["lr"]
    scheduler_epoch_before = trainer.schedulers[0].last_epoch
    scaler_before = dict(trainer.scaler.state)
    step_before = trainer.global_step

    with pytest.raises((TypeError, ValueError), match="checkpoint|optimizer|scheduler"):
        trainer.load_checkpoint(path)

    assert model.load_calls == 0
    assert model.validation_calls == []
    assert torch.equal(model.weight.detach(), weight_before)
    assert trainer.optimizer.param_groups[0]["lr"] == learning_rate_before
    assert trainer.schedulers[0].last_epoch == scheduler_epoch_before
    assert trainer.scaler.state == scaler_before
    assert trainer.scaler.load_calls == 0
    assert trainer.global_step == step_before


def test_framework_checkpoint_metadata_validation_precedes_every_state_load(tmp_path):
    metadata = {"schema_version": 99, "model": "wrong"}
    model = _CheckpointMetadataModel(
        {"MODEL": {"NAME": "CheckpointMetadata"}},
        reject_metadata=True,
    )
    trainer = _checkpoint_trainer(model)
    checkpoint = _framework_checkpoint(trainer, metadata=metadata)
    path = tmp_path / "rejected-metadata.pt"
    torch.save(checkpoint, path)
    weight_before = model.weight.detach().clone()
    learning_rate_before = trainer.optimizer.param_groups[0]["lr"]
    scheduler_epoch_before = trainer.schedulers[0].last_epoch
    scaler_before = dict(trainer.scaler.state)
    step_before = trainer.global_step

    with pytest.raises(ValueError, match="metadata rejected"):
        trainer.load_checkpoint(path)

    assert model.validation_calls == [(metadata, "framework")]
    assert model.load_calls == 0
    assert torch.equal(model.weight.detach(), weight_before)
    assert trainer.optimizer.param_groups[0]["lr"] == learning_rate_before
    assert trainer.schedulers[0].last_epoch == scheduler_epoch_before
    assert trainer.scaler.state == scaler_before
    assert trainer.scaler.load_calls == 0
    assert trainer.global_step == step_before


@pytest.mark.parametrize("metadata", [["invalid"], None])
def test_framework_checkpoint_rejects_malformed_metadata_before_validator(
    tmp_path, metadata
):
    model = _CheckpointMetadataModel(
        {"MODEL": {"NAME": "CheckpointMetadata"}}
    )
    trainer = _checkpoint_trainer(model)
    checkpoint = _framework_checkpoint(trainer, metadata=metadata)
    path = tmp_path / "malformed-metadata.pt"
    torch.save(checkpoint, path)

    with pytest.raises(TypeError, match="model_metadata.*mapping"):
        trainer.load_checkpoint(path)

    assert model.validation_calls == []
    assert model.load_calls == 0


def test_valid_framework_metadata_is_checked_and_all_training_state_is_restored(
    tmp_path,
):
    metadata = {"schema_version": 1, "model": "drivemoe"}
    model = _CheckpointMetadataModel(
        {"MODEL": {"NAME": "CheckpointMetadata"}}
    )
    trainer = _checkpoint_trainer(model)
    checkpoint = _framework_checkpoint(trainer, metadata=metadata)
    path = tmp_path / "valid-metadata.pt"
    torch.save(checkpoint, path)

    result = trainer.load_checkpoint(path)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert model.validation_calls == [(metadata, "framework")]
    assert model.weight.detach() == 9.0
    assert trainer.optimizer.param_groups[0]["lr"] == 0.75
    assert trainer.schedulers[0].last_epoch == 7
    assert trainer.scaler.state == {"scale": 16.0}
    assert trainer.global_step == 11


def test_eval_only_load_validates_envelope_but_skips_stored_training_state(tmp_path):
    source_model = _CheckpointMetadataModel(
        {"MODEL": {"NAME": "CheckpointMetadata"}}
    )
    source = _checkpoint_trainer(source_model)
    checkpoint = _framework_checkpoint(source)
    path = tmp_path / "training-checkpoint.pt"
    torch.save(checkpoint, path)
    target_model = _CheckpointMetadataModel(
        {"MODEL": {"NAME": "CheckpointMetadata"}}
    )
    target = _checkpoint_trainer(target_model, eval_only=True)

    target.load_checkpoint(path)

    assert target.optimizers == ()
    assert target.schedulers == ()
    assert target_model.validation_calls == [(None, "framework")]
    assert target_model.weight.detach() == 9.0
    assert target.scaler.state == {"scale": 16.0}
    assert target.global_step == 11


def test_raw_module_without_metadata_hooks_loads_framework_metadata_as_noop(tmp_path):
    source_model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        source_model.weight.fill_(7.0)
    source = BaseTrainer(
        {"MODEL": {"NAME": "Raw"}},
        model=source_model,
        train_loader=[],
        device="cpu",
    )
    path = source.save_checkpoint(tmp_path / "raw.pt")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint["model_metadata"] = {"external": "ignored-by-raw-module"}
    torch.save(checkpoint, path)
    target_model = torch.nn.Linear(1, 1, bias=False)
    target = BaseTrainer(
        {"MODEL": {"NAME": "Raw"}},
        model=target_model,
        eval_loader=[],
        device="cpu",
    )

    target.load_checkpoint(path)

    assert target_model.weight.detach() == pytest.approx(torch.tensor([[7.0]]))
