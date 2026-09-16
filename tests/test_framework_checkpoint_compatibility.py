from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import torch

from cwmdrivevla.engine import BaseProcessor, BaseTrainer
from cwmdrivevla.models.base import BaseModel
from cwmdrivevla.models.drivemoe.trainer import DriveMoETrainer
from tests.scheduler_assertions import assert_scheduler_state_equal


FIXTURES = Path(__file__).parent / "fixtures" / "checkpoints"
FRAMEWORK_KEYS = [
    "model",
    "optimizers",
    "schedulers",
    "scaler",
    "global_step",
    "optimizer",
]
ACTION_MOMENTS = [
    ("action_encoder.weight", 0.11),
    ("action_decoder.weight", 0.22),
    ("proprio_encoder.weight", 0.33),
    ("joint_model.mixtures.action.shared_weight", 0.44),
    ("joint_model.mixtures.action.own_weight", 0.55),
    ("action_router.weight", 0.66),
    ("joint_model.mixtures.proprio.remaining_weight", 0.77),
]
VLM_MOMENTS = [
    ("vision_tower.weight", 1.1),
    ("multi_modal_projector.weight", 1.2),
    ("camera_router.weight", 1.3),
    ("view_embeddings.weight", 1.4),
    ("joint_model.mixtures.vlm.weight", 1.5),
]
UNI_MOMENTS = [
    ("backbone.weight", 0.11),
    ("planning_head.weight", 0.33),
    ("planning_head.bias", 0.44),
    ("vlm_adapter.weight", 0.22),
]
ACTION_GROUP = (
    tuple(name for name, _ in ACTION_MOMENTS),
    0.005050000000000001,
    0.0,
    None,
)
VLM_GROUP = (
    tuple(name for name, _ in VLM_MOMENTS),
    0.019402956945780495,
    0.0,
    None,
)
UNI_GROUPS = [[
    (
        ("backbone.weight", "planning_head.weight", "planning_head.bias"),
        0.014444150891285808,
        0.004,
        0.02,
    ),
    (("vlm_adapter.weight",), 0.007222075445642904, 0.001, 0.01),
]]


class _StatefulScaler:
    def __init__(self, state: Mapping[str, Any] | None = None) -> None:
        self.state = dict(state or {})

    def state_dict(self) -> dict[str, Any]:
        return dict(self.state)

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.state = dict(state)


def _weight(size: int = 2) -> torch.nn.Module:
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(torch.zeros(size))
    return module


class _DriveOracleModel(BaseModel):
    def __init__(self, *, train_vlm: bool) -> None:
        config = {
            "MODEL": {
                "NAME": "DriveMoE",
                "TRAIN_VLM": train_vlm,
                "USE_8BIT_OPTIMIZER": False,
                "ACTION_LR": 0.01,
                "ACTION_WEIGHT_DECAY": 0.0,
                "VLM_LR": 0.02,
                "VLM_WEIGHT_DECAY": 0.0,
            },
            "TRAINER": {"AMP": False},
        }
        super().__init__(config)
        self.router_temperature = torch.nn.Parameter(torch.zeros(1))
        self.action_encoder = _weight()
        self.action_decoder = _weight()
        self.proprio_encoder = _weight()
        self.joint_model = torch.nn.Module()
        self.joint_model.mixtures = torch.nn.Module()
        shared = torch.nn.Parameter(torch.zeros(2))
        action = torch.nn.Module()
        action.register_parameter("shared_weight", shared)
        action.own_weight = torch.nn.Parameter(torch.zeros(2))
        proprio = torch.nn.Module()
        proprio.register_parameter("shared_weight", shared)
        proprio.remaining_weight = torch.nn.Parameter(
            torch.zeros(2), requires_grad=False
        )
        self.joint_model.mixtures.action = action
        self.joint_model.mixtures.proprio = proprio
        self.joint_model.mixtures.vlm = _weight()
        self.action_router = _weight()
        self.vision_tower = _weight()
        self.multi_modal_projector = _weight()
        self.camera_router = _weight()
        self.view_embeddings = _weight()
        self.official_config = {
            "train_vlm": train_vlm,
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

    @property
    def action_expert_parameters(self) -> tuple[torch.nn.Parameter, ...]:
        mixtures = self.joint_model.mixtures
        return (
            self.action_encoder.weight,
            self.action_decoder.weight,
            self.proprio_encoder.weight,
            mixtures.action.shared_weight,
            mixtures.action.own_weight,
            self.action_router.weight,
            mixtures.proprio.remaining_weight,
        )

    @property
    def trainable_vlm_parameters(self) -> tuple[torch.nn.Parameter, ...]:
        return (
            self.vision_tower.weight,
            self.multi_modal_projector.weight,
            self.camera_router.weight,
            self.view_embeddings.weight,
            self.joint_model.mixtures.vlm.weight,
        )

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        del batch
        return self.action_encoder.weight.sum()


class _UniOracleModel(BaseModel):
    def __init__(self) -> None:
        super().__init__({"MODEL": {"NAME": "UniDriveVLA"}})
        self.frozen_anchor = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
        self.register_buffer("running_context", torch.zeros(3))
        self.backbone = torch.nn.Linear(2, 2, bias=False)
        self.vlm_adapter = torch.nn.Linear(2, 1, bias=False)
        self.planning_head = torch.nn.Linear(2, 2)
        for parameter in self.parameters():
            parameter.data.zero_()

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        del batch
        return self.planning_head.weight.sum()


class _UniOracleTrainer(BaseTrainer):
    def build_optimizer(self) -> torch.optim.Optimizer:
        model = self.model
        return torch.optim.AdamW(
            [
                {
                    "params": [
                        model.backbone.weight,
                        model.planning_head.weight,
                        model.planning_head.bias,
                    ],
                    "lr": 0.02,
                    "weight_decay": 0.004,
                },
                {
                    "params": [model.vlm_adapter.weight],
                    "lr": 0.01,
                    "weight_decay": 0.001,
                },
            ],
            lr=0.02,
        )

    def build_scheduler(self) -> Any:
        return torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=(lambda _: 1.0, lambda _: 1.0),
        )


def _trusted_fixture(name: str) -> tuple[Path, Mapping[str, Any]]:
    path = FIXTURES / name
    recorded_hash, recorded_name = path.with_suffix(".sha256").read_text(
        encoding="utf-8"
    ).split()
    assert recorded_name == name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == recorded_hash
    return path, torch.load(path, map_location="cpu", weights_only=False)


def _parameter_names(
    model: torch.nn.Module, parameters: list[torch.nn.Parameter]
) -> list[str]:
    lookup: dict[int, str] = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        lookup.setdefault(id(parameter), name)
    return [lookup[id(parameter)] for parameter in parameters]


def _optimizer_moments(trainer: BaseTrainer) -> list[list[tuple[str, float]]]:
    output: list[list[tuple[str, float]]] = []
    for optimizer in trainer.optimizers:
        parameters = [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]
        names = _parameter_names(trainer.model, parameters)
        output.append(
            [
                (name, float(optimizer.state[parameter]["exp_avg"].flatten()[0]))
                for name, parameter in zip(names, parameters, strict=True)
            ]
        )
    return output


def _assert_optimizer_moments(
    actual: list[list[tuple[str, float]]],
    expected: list[list[tuple[str, float]]],
) -> None:
    assert len(actual) == len(expected)
    for actual_group, expected_group in zip(actual, expected, strict=True):
        assert [name for name, _ in actual_group] == [
            name for name, _ in expected_group
        ]
        assert [value for _, value in actual_group] == pytest.approx(
            [value for _, value in expected_group]
        )


def _assert_optimizer_groups(
    trainer: BaseTrainer,
    expected: list[list[tuple[tuple[str, ...], float, float, float | None]]],
) -> None:
    assert len(trainer.optimizers) == len(expected)
    for optimizer, expected_groups in zip(trainer.optimizers, expected, strict=True):
        assert len(optimizer.param_groups) == len(expected_groups)
        for group, (names, learning_rate, weight_decay, initial_lr) in zip(
            optimizer.param_groups, expected_groups, strict=True
        ):
            assert _parameter_names(trainer.model, group["params"]) == list(names)
            assert float(group["lr"]) == pytest.approx(learning_rate)
            assert float(group["weight_decay"]) == pytest.approx(weight_decay)
            if initial_lr is None:
                assert "initial_lr" not in group
            else:
                assert float(group["initial_lr"]) == pytest.approx(initial_lr)


def _assert_scheduler_state(actual, expected):
    actual = dict(actual)
    # Torch 2.4 retains this logging default when loading a newer LambdaLR fixture.
    if "verbose" not in expected and "verbose" in actual:
        assert actual.pop("verbose") is False
    assert actual == expected


def test_scheduler_state_allows_only_the_absent_default_logging_field():
    expected = {"last_epoch": 3, "_last_lr": [0.02]}
    _assert_scheduler_state(expected, expected)
    _assert_scheduler_state({**expected, "verbose": False}, expected)
    for changed in (
        {**expected, "verbose": True},
        {**expected, "unexpected": False},
        {**expected, "last_epoch": 4},
        {**expected, "_last_lr": [0.01]},
        {"last_epoch": 3},
    ):
        with pytest.raises(AssertionError):
            _assert_scheduler_state(changed, expected)
    with pytest.raises(AssertionError):
        _assert_scheduler_state(expected, {**expected, "verbose": False})


def _assert_legacy_load(
    trainer: BaseTrainer,
    fixture_name: str,
    *,
    expected_moments: list[list[tuple[str, float]]],
    expected_groups: list[
        list[tuple[tuple[str, ...], float, float, float | None]]
    ],
) -> Mapping[str, Any]:
    path, checkpoint = _trusted_fixture(fixture_name)
    trainer.scaler = _StatefulScaler()
    result = trainer.load_checkpoint(path, strict=True)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert list(checkpoint) == FRAMEWORK_KEYS
    assert list(trainer.model.state_dict()) == list(checkpoint["model"])
    assert all(not name.startswith("native_model.") for name in checkpoint["model"])
    for name, value in trainer.model.state_dict().items():
        torch.testing.assert_close(value, checkpoint["model"][name])
    assert len(trainer.optimizers) == len(checkpoint["optimizers"])
    assert len(trainer.schedulers) == len(checkpoint["schedulers"])
    _assert_optimizer_groups(trainer, expected_groups)
    _assert_optimizer_moments(_optimizer_moments(trainer), expected_moments)
    for index, scheduler in enumerate(trainer.schedulers):
        assert scheduler.optimizer is trainer.optimizers[index]
        assert_scheduler_state_equal(scheduler.state_dict(), checkpoint["schedulers"][index])
    assert trainer.scaler.state == checkpoint["scaler"]
    assert trainer.global_step == checkpoint["global_step"]
    return checkpoint


@pytest.mark.parametrize(
    ("fixture_name", "train_vlm", "expected_moments"),
    [
        ("drivemoe_action_legacy.pt", False, [ACTION_MOMENTS]),
        ("drivemoe_action_vlm_legacy.pt", True, [ACTION_MOMENTS, VLM_MOMENTS]),
    ],
)
def test_committed_drivemoe_legacy_framework_checkpoints_load_exactly(
    fixture_name: str,
    train_vlm: bool,
    expected_moments: list[list[tuple[str, float]]],
) -> None:
    model = _DriveOracleModel(train_vlm=train_vlm)
    trainer = DriveMoETrainer(
        model.config,
        model=model,
        processor=BaseProcessor({}),
        train_loader=[],
        device="cpu",
    )

    _assert_legacy_load(
        trainer,
        fixture_name,
        expected_moments=expected_moments,
        expected_groups=[[ACTION_GROUP]] + ([[VLM_GROUP]] if train_vlm else []),
    )
    assert (
        model.joint_model.mixtures.action.shared_weight
        is model.joint_model.mixtures.proprio.shared_weight
    )


def test_committed_unidrivevla_legacy_framework_checkpoint_loads_exactly() -> None:
    model = _UniOracleModel()
    trainer = _UniOracleTrainer(
        model.config,
        model=model,
        processor=BaseProcessor({}),
        train_loader=[],
        device="cpu",
    )

    _assert_legacy_load(
        trainer,
        "unidrivevla_legacy.pt",
        expected_moments=[UNI_MOMENTS],
        expected_groups=UNI_GROUPS,
    )


class _FrameworkModel(BaseModel):
    def __init__(self, *, optimizer_count: int, value: float) -> None:
        super().__init__({"MODEL": {"NAME": "CheckpointOracle"}})
        self.optimizer_count = optimizer_count
        self.first = torch.nn.Parameter(torch.full((2,), value))
        self.second = torch.nn.Parameter(torch.full((2,), -value))
        self.register_buffer("running", torch.tensor([value]))
        self.validation_calls: list[tuple[Mapping[str, Any] | None, str]] = []

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "model": "checkpoint_oracle",
            "optimizer_count": self.optimizer_count,
        }

    def get_checkpoint_metadata(self) -> Mapping[str, Any]:
        return self.metadata

    def validate_checkpoint_metadata(
        self, metadata: Mapping[str, Any] | None, *, context: str
    ) -> None:
        self.validation_calls.append((metadata, context))
        if context != "framework" or metadata != self.metadata:
            raise ValueError("synthetic framework metadata mismatch")

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        del batch
        return self.first.sum() + self.second.sum()


class _FrameworkTrainer(BaseTrainer):
    def build_optimizer(self) -> Any:
        if self.model.optimizer_count == 1:
            return torch.optim.AdamW(
                [self.model.first, self.model.second], lr=0.01
            )
        return [
            torch.optim.AdamW([self.model.first], lr=0.01),
            torch.optim.AdamW([self.model.second], lr=0.02),
        ]

    def build_scheduler(self) -> Any:
        return [
            torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=index + 1, gamma=0.5 / (index + 1)
            )
            for index, optimizer in enumerate(self.optimizers)
        ]


def _framework_trainer(*, optimizer_count: int, value: float) -> _FrameworkTrainer:
    model = _FrameworkModel(optimizer_count=optimizer_count, value=value)
    return _FrameworkTrainer(
        model.config,
        model=model,
        processor=BaseProcessor({}),
        train_loader=[],
        device="cpu",
    )


def _seed_framework_state(trainer: _FrameworkTrainer) -> None:
    for optimizer_index, optimizer in enumerate(trainer.optimizers):
        parameters = [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]
        for parameter_index, parameter in enumerate(parameters):
            marker = float(10 * (optimizer_index + 1) + parameter_index + 1)
            optimizer.state[parameter] = {
                "step": torch.tensor(marker),
                "exp_avg": torch.full_like(parameter, marker / 100),
                "exp_avg_sq": torch.full_like(parameter, marker / 1000),
            }
    for index, scheduler in enumerate(trainer.schedulers):
        state = scheduler.state_dict()
        state["last_epoch"] = 3 + index
        state["_step_count"] = 4 + index
        state["_last_lr"] = [0.003 * (index + 1)]
        scheduler.load_state_dict(state)
    trainer.scaler = _StatefulScaler(
        {"scale": 512.0, "growth_tracker": 7 + len(trainer.optimizers)}
    )
    trainer.global_step = 40 + len(trainer.optimizers)


@pytest.mark.parametrize("optimizer_count", [1, 2])
def test_new_framework_checkpoint_round_trips_metadata_and_ordered_state(
    tmp_path: Path, optimizer_count: int
) -> None:
    source = _framework_trainer(optimizer_count=optimizer_count, value=3.0)
    _seed_framework_state(source)
    expected_moments = _optimizer_moments(source)
    expected_groups = (
        [[(("first", "second"), 0.01, 0.01, 0.01)]]
        if optimizer_count == 1
        else [
            [(("first",), 0.01, 0.01, 0.01)],
            [(("second",), 0.02, 0.01, 0.02)],
        ]
    )
    _assert_optimizer_groups(source, expected_groups)
    path = source.save_checkpoint(tmp_path / f"framework-{optimizer_count}.pt")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    assert list(checkpoint) == FRAMEWORK_KEYS[:-1] + [
        "micro_step", "pending_micro_steps", "gradient_accumulation_steps",
        "gradients", FRAMEWORK_KEYS[-1], "model_metadata",
    ]
    assert checkpoint["micro_step"] == source.micro_step
    assert checkpoint["pending_micro_steps"] == 0
    assert checkpoint["gradients"] == {}
    assert checkpoint["model_metadata"] == source.model.metadata
    assert len(checkpoint["optimizers"]) == optimizer_count
    assert len(checkpoint["schedulers"]) == optimizer_count

    target = _framework_trainer(optimizer_count=optimizer_count, value=0.0)
    target.scaler = _StatefulScaler()
    result = target.load_checkpoint(path, strict=True)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert target.model.validation_calls == [
        (checkpoint["model_metadata"], "framework")
    ]
    assert list(target.model.state_dict()) == list(checkpoint["model"])
    for name, value in target.model.state_dict().items():
        torch.testing.assert_close(value, checkpoint["model"][name])
    _assert_optimizer_groups(target, expected_groups)
    _assert_optimizer_moments(_optimizer_moments(target), expected_moments)
    for index, scheduler in enumerate(target.schedulers):
        assert scheduler.optimizer is target.optimizers[index]
        assert scheduler.state_dict() == checkpoint["schedulers"][index]
    assert target.scaler.state == checkpoint["scaler"]
    assert target.global_step == checkpoint["global_step"]
