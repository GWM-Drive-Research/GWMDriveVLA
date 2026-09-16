from __future__ import annotations

import builtins
import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from cwmdrivevla.engine import BaseProcessor
from cwmdrivevla.engine.distributed import DistributedContext
from cwmdrivevla.utils.config import ModelConfigError


FIXTURES = Path(__file__).parent / "fixtures" / "checkpoints"


def _entry():
    return importlib.import_module("cwmdrivevla.models.drivemoe.drivemoe")


def _trainer_class():
    return importlib.import_module(
        "cwmdrivevla.models.drivemoe.trainer"
    ).DriveMoETrainer


class _Weight(torch.nn.Module):
    def __init__(self, value: float, *, requires_grad: bool = True) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.tensor([value, -value], dtype=torch.float32),
            requires_grad=requires_grad,
        )


class _ActionMixture(torch.nn.Module):
    def __init__(self, shared: torch.nn.Parameter) -> None:
        super().__init__()
        self.register_parameter("shared_weight", shared)
        self.own_weight = torch.nn.Parameter(torch.tensor([5.0, -5.0]))


class _ProprioMixture(torch.nn.Module):
    def __init__(self, shared: torch.nn.Parameter) -> None:
        super().__init__()
        self.register_parameter("shared_weight", shared)
        self.remaining_weight = torch.nn.Parameter(
            torch.tensor([7.0, -7.0]), requires_grad=False
        )


class _Mixtures(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        shared = torch.nn.Parameter(torch.tensor([4.0, -4.0]))
        self.action = _ActionMixture(shared)
        self.proprio = _ProprioMixture(shared)
        self.vlm = _Weight(8.0)

    def __getitem__(self, name: str):
        return getattr(self, name)


class _Joint(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mixtures = _Mixtures()


class _OracleNative(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.router_temperature = torch.nn.Parameter(torch.tensor([0.75]))
        self.action_encoder = _Weight(1.0)
        self.action_decoder = _Weight(2.0)
        self.proprio_encoder = _Weight(3.0)
        self.joint_model = _Joint()
        self.action_router = _Weight(6.0)
        self.vision_tower = _Weight(9.0)
        self.multi_modal_projector = _Weight(10.0)
        self.camera_router = _Weight(11.0)
        self.view_embeddings = _Weight(12.0)

    @property
    def trainable_gemma_parameters(self):
        return list(self.joint_model.mixtures.vlm.parameters())

    def forward(self, **batch):
        del batch
        return self.action_encoder.weight.sum()


def _statistics() -> dict[str, tuple[float, float]]:
    return {
        "speed": (0.0, 10.0),
        "acceleration": (-10.0, 10.0),
        "angular_velocity": (-1.0, 1.0),
        "theta": (-3.2, 3.2),
        "fur_x": (-10.0, 10.0),
        "fur_y": (-10.0, 10.0),
        "command_far_x": (0.0, 100.0),
        "command_far_y": (-10.0, 10.0),
    }


def _official(*, train_vlm: bool = True) -> dict[str, Any]:
    return {
        "stage": 2,
        "horizon_steps": 10,
        "cond_steps": 5,
        "train_vlm": train_vlm,
        "lora": False,
        "quantize": False,
        "action_lr": 0.01,
        "action_weight_decay": 0.0,
        "vlm_lr": 0.02,
        "vlm_weight_decay": 0.0,
        "action_lr_scheduler": {
            "first_cycle_steps": 8,
            "min_lr": 0.0001,
            "warmup_steps": 2,
        },
        "vlm_lr_scheduler": {
            "first_cycle_steps": 10,
            "min_lr": 0.0002,
            "warmup_steps": 1,
        },
    }


def _config(*, train_vlm: bool = True, **model_values: Any) -> dict[str, Any]:
    return {
        "RUN": {"MODE": "train"},
        "MODEL": {
            "NAME": "DriveMoE",
            "STATISTICS": _statistics(),
            "TRAIN_VLM": train_vlm,
            "USE_8BIT_OPTIMIZER": False,
            **model_values,
        },
        "TRAINER": {"AMP": False, "MODEL_DTYPE": "float32"},
    }


def _model(*, train_vlm: bool = True, native: _OracleNative | None = None, **values):
    return _entry().DriveMoEModel(
        _config(train_vlm=train_vlm, **values),
        native_model=native or _OracleNative(),
        model_processor=object(),
        official_config=_official(train_vlm=train_vlm),
        statistics=_statistics(),
    )


def _bare_policy(model, *, official=None):
    trainer = object.__new__(_trainer_class())
    trainer.model = model
    trainer.model_config = dict(model.model_config)
    trainer.official_config = official or model.official_config
    trainer.config = dict(model.config)
    return trainer


def _names(native: torch.nn.Module, parameters) -> list[str]:
    lookup: dict[int, str] = {}
    for name, parameter in native.named_parameters(remove_duplicate=False):
        lookup.setdefault(id(parameter), name)
    return [lookup[id(parameter)] for parameter in parameters]


ACTION_NAMES = [
    "action_encoder.weight",
    "action_decoder.weight",
    "proprio_encoder.weight",
    "joint_model.mixtures.action.shared_weight",
    "joint_model.mixtures.action.own_weight",
    "action_router.weight",
    "joint_model.mixtures.proprio.remaining_weight",
]

VLM_NAMES = [
    "vision_tower.weight",
    "multi_modal_projector.weight",
    "camera_router.weight",
    "view_embeddings.weight",
    "joint_model.mixtures.vlm.weight",
]


def test_native_action_and_vlm_domains_preserve_complete_identity_order():
    native = _OracleNative()
    model = _model(native=native)

    action = list(model.action_expert_parameters)
    vlm = list(model.trainable_vlm_parameters)

    assert _names(native, action) == ACTION_NAMES
    assert _names(native, vlm) == VLM_NAMES
    assert len(action) == len({id(parameter) for parameter in action})
    assert len(vlm) == len({id(parameter) for parameter in vlm})
    assert not ({id(parameter) for parameter in action} & {id(parameter) for parameter in vlm})
    assert any(
        parameter is native.joint_model.mixtures.proprio.remaining_weight
        for parameter in action
    )
    assert not native.joint_model.mixtures.proprio.remaining_weight.requires_grad


@pytest.mark.parametrize("train_vlm", [False, True])
def test_policy_returns_ordered_one_or_two_torch_optimizers_and_schedulers(train_vlm):
    model = _model(train_vlm=train_vlm)
    policy = _bare_policy(model)

    optimizers = tuple(policy.build_optimizer())
    policy.optimizers = optimizers
    schedulers = tuple(policy.build_scheduler())

    assert len(optimizers) == (2 if train_vlm else 1)
    assert len(schedulers) == len(optimizers)
    assert all(isinstance(value, torch.optim.AdamW) for value in optimizers)
    assert _names(model.native_model, optimizers[0].param_groups[0]["params"]) == ACTION_NAMES
    if train_vlm:
        assert _names(model.native_model, optimizers[1].param_groups[0]["params"]) == VLM_NAMES


def test_effective_model_overrides_drive_native_and_optimizer_settings():
    model = _entry().DriveMoEModel(
        _config(
            train_vlm=False,
            ACTION_LR=0.123,
            ACTION_WEIGHT_DECAY=0.456,
        ),
        native_model=_OracleNative(),
        model_processor=object(),
        official_config=_official(train_vlm=True),
        statistics=_statistics(),
    )
    policy = _bare_policy(model)
    optimizers = tuple(policy.build_optimizer())

    assert model.official_config["train_vlm"] is False
    assert model.official_config["action_lr"] == pytest.approx(0.123)
    assert model.official_config["action_weight_decay"] == pytest.approx(0.456)
    assert len(optimizers) == 1
    assert optimizers[0].defaults["lr"] == pytest.approx(0.123)
    assert optimizers[0].defaults["weight_decay"] == pytest.approx(0.456)


def test_policy_rejects_action_vlm_overlap_before_optimizer_construction():
    model = _model()
    shared = model.action_expert_parameters[0]
    model._trainable_vlm_parameters = (shared,)
    with pytest.raises(ModelConfigError, match="overlap"):
        _bare_policy(model).build_optimizer()


@pytest.mark.parametrize("bad", [[], [torch.nn.Parameter(torch.ones(1))]])
def test_scheduler_rejects_cardinality_or_parameter_identity_mismatch(bad):
    model = _model(train_vlm=True)
    policy = _bare_policy(model)
    policy.optimizers = tuple(policy.build_optimizer())
    if not bad:
        policy.optimizers = policy.optimizers[:1]
        match = "cardinality"
    else:
        policy.optimizers[0].param_groups[0]["params"] = bad
        match = "identity"
    with pytest.raises(ModelConfigError, match=match):
        policy.build_scheduler()


def test_scheduler_requires_each_official_configuration():
    model = _model(train_vlm=True)
    official = dict(model.official_config)
    official.pop("vlm_lr_scheduler")
    model.official_config = official
    policy = _bare_policy(model, official=official)
    policy.optimizers = tuple(policy.build_optimizer())
    with pytest.raises(ModelConfigError, match="vlm_lr_scheduler"):
        policy.build_scheduler()


def test_bitsandbytes_is_lazy_and_missing_dependency_never_falls_back(monkeypatch):
    real_import = builtins.__import__
    attempts: list[str] = []

    def guarded_import(name, *args, **kwargs):
        if name == "bitsandbytes":
            attempts.append(name)
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    torch_model = _model(USE_8BIT_OPTIMIZER=False)
    assert all(
        isinstance(value, torch.optim.AdamW)
        for value in _bare_policy(torch_model).build_optimizer()
    )
    assert attempts == []

    bnb_model = _model(USE_8BIT_OPTIMIZER=True)
    with pytest.raises(RuntimeError, match="bitsandbytes"):
        _bare_policy(bnb_model).build_optimizer()
    assert attempts == ["bitsandbytes"]


class _StatefulScaler:
    def __init__(self) -> None:
        self.state: dict[str, Any] = {}

    def state_dict(self):
        return dict(self.state)

    def load_state_dict(self, state):
        self.state = dict(state)


@pytest.mark.parametrize(
    ("fixture_name", "train_vlm", "expected_step", "expected_scaler"),
    [
        (
            "drivemoe_action_legacy.pt",
            False,
            17,
            {"scale": 1024.0, "growth_tracker": 3},
        ),
        (
            "drivemoe_action_vlm_legacy.pt",
            True,
            29,
            {"scale": 4096.0, "growth_tracker": 11},
        ),
    ],
)
def test_legacy_oracles_restore_name_mapped_optimizer_scheduler_and_model_state(
    fixture_name, train_vlm, expected_step, expected_scaler
):
    config = _config(
        train_vlm=train_vlm,
        ALLOW_LEGACY_METADATA_FREE_FRAMEWORK_CHECKPOINT=True,
    )
    model = _model(
        train_vlm=train_vlm,
        ALLOW_LEGACY_METADATA_FREE_FRAMEWORK_CHECKPOINT=True,
    )
    trainer = _trainer_class()(
        config,
        model=model,
        processor=BaseProcessor({}),
        train_loader=[],
        device="cpu",
    )
    trainer.scaler = _StatefulScaler()

    result = trainer.load_checkpoint(FIXTURES / fixture_name, strict=True)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert trainer.global_step == expected_step
    assert trainer.scaler.state == expected_scaler
    assert len(trainer.optimizers) == (2 if train_vlm else 1)
    assert len(trainer.schedulers) == len(trainer.optimizers)
    checkpoint = torch.load(
        FIXTURES / fixture_name, map_location="cpu", weights_only=False
    )
    for index, scheduler in enumerate(trainer.schedulers):
        assert scheduler.optimizer is trainer.optimizers[index]
        assert scheduler.state_dict() == checkpoint["schedulers"][index]
    expected_names = [ACTION_NAMES] + ([VLM_NAMES] if train_vlm else [])
    expected_moments = [
        [0.11, 0.22, 0.33, 0.44, 0.55, 0.66, 0.77],
        [1.1, 1.2, 1.3, 1.4, 1.5],
    ]
    for index, optimizer in enumerate(trainer.optimizers):
        parameters = optimizer.param_groups[0]["params"]
        assert _names(model.native_model, parameters) == expected_names[index]
        assert [
            float(optimizer.state[parameter]["exp_avg"][0])
            for parameter in parameters
        ] == pytest.approx(expected_moments[index])

    expected_model = checkpoint["model"]
    assert list(model.state_dict()) == list(expected_model)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, expected_model[name])


def test_drivemoe_policy_and_prediction_hooks_keep_common_training():
    from cwmdrivevla.engine import BaseTrainer

    trainer = _trainer_class()
    assert issubclass(trainer, BaseTrainer)
    assert trainer.train is BaseTrainer.train
    assert trainer.save_checkpoint is BaseTrainer.save_checkpoint
    assert trainer.load_checkpoint is BaseTrainer.load_checkpoint


def _batching_trainer(*, world_size: int, batch_size: int = 8, accumulation=None):
    model = _model()
    model.official_config.update(
        global_batch_size=128,
        per_device_batch_size=4,
    )
    config = _config()
    if accumulation is not None:
        config["TRAINER"]["GRADIENT_ACCUMULATION_STEPS"] = accumulation
    loader = DataLoader(
        TensorDataset(torch.arange(batch_size * 2)),
        batch_size=batch_size,
    )
    context = DistributedContext(
        False,
        0,
        world_size,
        0,
        torch.device("cpu"),
        None,
    )
    return _trainer_class()(
        config,
        model=model,
        processor=BaseProcessor({}),
        train_loader=loader,
        distributed=context,
    )


@pytest.mark.parametrize(
    ("world_size", "expected_accumulation"),
    [(1, 16), (8, 2), (16, 1)],
)
def test_real_trainer_derives_official_accumulation_from_runtime_world_and_loader_batch(
    world_size,
    expected_accumulation,
):
    trainer = _batching_trainer(world_size=world_size)

    assert trainer.gradient_accumulation_steps == expected_accumulation
    assert trainer.config["TRAINER"]["GRADIENT_ACCUMULATION_STEPS"] == (
        expected_accumulation
    )


def test_explicit_accumulation_must_match_runtime_official_derivation():
    with pytest.raises(
        ModelConfigError,
        match=(
            r"GRADIENT_ACCUMULATION_STEPS=1.*official DriveMoE value 2"
            r".*target global batch 128.*world size 8.*per-device batch 8"
        ),
    ):
        _batching_trainer(world_size=8, accumulation=1)

    trainer = _batching_trainer(world_size=8, accumulation=2)
    assert trainer.gradient_accumulation_steps == 2


def test_explicit_accumulation_must_be_a_positive_integer_even_when_equal():
    with pytest.raises(ModelConfigError, match="positive integer"):
        _batching_trainer(world_size=16, accumulation=True)


def test_target_batch_requires_loader_to_expose_actual_microbatch():
    model = _model()
    model.official_config.update(
        global_batch_size=128,
        per_device_batch_size=8,
    )

    with pytest.raises(ModelConfigError, match="actual per-device batch size"):
        _trainer_class()(
            _config(),
            model=model,
            processor=BaseProcessor({}),
            train_loader=[],
            device="cpu",
        )


def test_world_capacity_beyond_target_preserves_official_minimum_one_step():
    trainer = _batching_trainer(world_size=32)

    assert trainer.gradient_accumulation_steps == 1
    assert (
        8 * trainer.distributed.world_size * trainer.gradient_accumulation_steps
        == 256
    )
