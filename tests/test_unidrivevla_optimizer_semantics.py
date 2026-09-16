from __future__ import annotations

import ast
from copy import deepcopy
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from cwmdrivevla.engine import BaseProcessor
from cwmdrivevla.engine.contracts import LossResult
from cwmdrivevla.models.base import BaseModel
from cwmdrivevla.utils.config import ModelConfigError
from tests.scheduler_assertions import assert_scheduler_state_equal


def _trainer_module():
    return importlib.import_module("cwmdrivevla.models.unidrivevla.trainer")


def _config_assignment(path: Path, name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    expressions = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == name for target in node.targets)
    ]
    assert expressions, f"{path} has no {name} assignment"
    return eval(
        compile(ast.Expression(expressions[-1]), str(path), "eval"),
        {"__builtins__": {}, "dict": dict},
        {"vlm_lr_mult": 0.5},
    )


class _Native(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = torch.nn.Parameter(torch.tensor(1.0))
        self.frozen = torch.nn.Parameter(torch.tensor(2.0), requires_grad=False)


def _install_mmcv_builder(monkeypatch, builder) -> None:
    mmcv = ModuleType("mmcv")
    runner = ModuleType("mmcv.runner")
    runner.build_optimizer = builder
    mmcv.runner = runner
    monkeypatch.setitem(sys.modules, "mmcv", mmcv)
    monkeypatch.setitem(sys.modules, "mmcv.runner", runner)


def test_optimizer_delegates_native_model_and_deepcopied_official_config(monkeypatch):
    module = _trainer_module()
    native = _Native()
    official_optimizer = {
        "type": "AdamW",
        "lr": 2e-4,
        "weight_decay": 1e-7,
        "betas": (0.9, 0.999),
        "paramwise_cfg": {
            "bypass_duplicate": True,
            "custom_keys": {
                "planning_head": {"lr_mult": 0.75, "decay_mult": 1.0},
                "planning_head.qwen": {"lr_mult": 0.5, "decay_mult": 0.0},
            },
        },
    }
    expected = deepcopy(official_optimizer)
    observed = {}

    def build_optimizer(model, config):
        observed.update(model=model, config=config)
        config["paramwise_cfg"]["custom_keys"].clear()
        return torch.optim.AdamW(model.parameters(), lr=expected["lr"])

    _install_mmcv_builder(monkeypatch, build_optimizer)
    trainer = object.__new__(module.UniDriveVLATrainer)
    trainer.model = SimpleNamespace(
        native_model=native,
        official_config=SimpleNamespace(
            optimizer=official_optimizer,
            deepspeed=True,
        ),
    )

    optimizer = trainer.build_optimizer()

    assert observed["model"] is native
    assert observed["config"] is not official_optimizer
    assert official_optimizer == expected
    assert isinstance(optimizer, torch.optim.Optimizer)


def test_optimizer_requires_lazy_mmcv_builder_without_fallback(monkeypatch):
    module = _trainer_module()
    trainer = object.__new__(module.UniDriveVLATrainer)
    trainer.model = SimpleNamespace(
        native_model=_Native(),
        official_config=SimpleNamespace(optimizer={"type": "AdamW", "lr": 1e-4}),
    )
    monkeypatch.setitem(sys.modules, "mmcv", None)
    monkeypatch.setitem(sys.modules, "mmcv.runner", None)

    with pytest.raises(ModelConfigError, match="MMCV.*build_optimizer"):
        trainer.build_optimizer()


@pytest.mark.parametrize(
    ("relative", "lr", "weight_decay", "warmup_iters", "warmup_ratio", "min_ratio", "clip"),
    [
        (
            "nuscenes/projects/configs/UniDriveVLA/unidrivevla_stage1_2b_no_cotraining.py",
            2e-4,
            1e-7,
            500,
            1 / 3,
            1e-3,
            None,
        ),
        (
            "nuscenes/projects/configs/UniDriveVLA/unidrivevla_stage2_2b.py",
            1e-4,
            1e-7,
            500,
            1 / 3,
            1e-3,
            None,
        ),
        (
            "bench2drive/projects/configs/unidrivevla_b2d_stage1_unified_2b.py",
            2e-4,
            0.01,
            1000,
            0.01,
            0.05,
            {"max_norm": 5.0, "norm_type": 2},
        ),
        (
            "bench2drive/projects/configs/unidrivevla_b2d_stage2_unified_2b.py",
            1e-4,
            0.01,
            1000,
            0.01,
            0.05,
            {"max_norm": 5.0, "norm_type": 2},
        ),
    ],
)
def test_maintained_native_recipes_lock_optimizer_and_scheduler_values(
    relative, lr, weight_decay, warmup_iters, warmup_ratio, min_ratio, clip
):
    root = Path(__file__).parents[1] / "cwmdrivevla" / "models" / "unidrivevla"
    path = root / relative
    optimizer = _config_assignment(path, "optimizer")
    lr_config = _config_assignment(path, "lr_config")
    optimizer_config = _config_assignment(path, "optimizer_config")
    deepspeed = _config_assignment(path, "deepspeed")

    assert deepspeed is True
    assert optimizer["type"] == "AdamW"
    assert optimizer["lr"] == pytest.approx(lr)
    assert optimizer["weight_decay"] == pytest.approx(weight_decay)
    assert optimizer["betas"] == (0.9, 0.999)
    assert optimizer["paramwise_cfg"] == {
        "bypass_duplicate": True,
        "custom_keys": {
            "planning_head.qwen3_vl_with_expert.qwen3_vl": {
                "lr_mult": 0.5,
                "decay_mult": 1.0,
            }
        },
    }
    assert optimizer_config["grad_clip"] == clip
    assert lr_config["policy"] == "CosineAnnealing"
    assert lr_config["warmup"] == "linear"
    assert lr_config["warmup_iters"] == warmup_iters
    assert lr_config["warmup_ratio"] == pytest.approx(warmup_ratio)
    assert lr_config["min_lr_ratio"] == pytest.approx(min_ratio)


def test_scheduler_matches_mmcv_pre_iteration_warmup_boundary_and_final_trace():
    module = _trainer_module()
    left = torch.nn.Parameter(torch.tensor(1.0))
    right = torch.nn.Parameter(torch.tensor(2.0))
    optimizer = torch.optim.SGD(
        [{"params": [left], "lr": 1.0}, {"params": [right], "lr": 0.5}]
    )

    scheduler = module.build_mmcv_iter_scheduler(
        optimizer,
        {
            "policy": "CosineAnnealing",
            "warmup": "linear",
            "warmup_iters": 2,
            "warmup_ratio": 0.5,
            "min_lr_ratio": 0.1,
        },
        {"type": "IterBasedRunner", "max_iters": 4},
    )

    assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(
        [0.5, 0.25]
    )
    expected = [
        0.6511485387,
        0.55,
        0.2318019485,
        0.1,
        0.2318019485,
    ]
    for ratio in expected:
        optimizer.step()
        scheduler.step()
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(
            [ratio, ratio * 0.5]
        )


def test_scheduler_absolute_min_uses_mmcv_default_warmup_for_each_group():
    module = _trainer_module()
    left = torch.nn.Parameter(torch.tensor(1.0))
    right = torch.nn.Parameter(torch.tensor(2.0))
    optimizer = torch.optim.SGD(
        [{"params": [left], "lr": 1.0}, {"params": [right], "lr": 0.5}]
    )

    scheduler = module.build_mmcv_iter_scheduler(
        optimizer,
        {
            "policy": "CosineAnnealing",
            "warmup": "linear",
            "warmup_iters": 1,
            "min_lr": 0.25,
        },
        {"type": "IterBasedRunner", "max_iters": 4},
    )

    assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(
        [0.1, 0.05]
    )
    for _ in range(4):
        optimizer.step()
        scheduler.step()
    assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(
        [0.25, 0.25]
    )


def test_scheduler_absolute_zero_min_supports_a_zero_lr_group():
    module = _trainer_module()
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([{"params": [parameter], "lr": 0.0}], lr=0.0)

    scheduler = module.build_mmcv_iter_scheduler(
        optimizer,
        {
            "policy": "CosineAnnealing",
            "warmup": "linear",
            "warmup_iters": 1,
            "warmup_ratio": 0.5,
            "min_lr": 0.0,
        },
        {"type": "IterBasedRunner", "max_iters": 2},
    )

    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0)
    for _ in range(3):
        optimizer.step()
        scheduler.step()
        assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "minimum",
    [
        {"min_lr": 1.5},
        {"min_lr_ratio": 1.5},
    ],
)
def test_scheduler_preserves_mmcv_upward_cosine_targets(minimum):
    module = _trainer_module()
    left = torch.nn.Parameter(torch.tensor(1.0))
    right = torch.nn.Parameter(torch.tensor(2.0))
    optimizer = torch.optim.SGD(
        [{"params": [left], "lr": 1.0}, {"params": [right], "lr": 0.5}]
    )
    lr_config = {
        "policy": "CosineAnnealing",
        "warmup": "linear",
        "warmup_iters": 1,
        "warmup_ratio": 0.5,
        **minimum,
    }

    scheduler = module.build_mmcv_iter_scheduler(
        optimizer,
        lr_config,
        {"type": "IterBasedRunner", "max_iters": 2},
    )
    for _ in range(2):
        optimizer.step()
        scheduler.step()

    expected = [1.5, 1.5] if "min_lr" in minimum else [1.5, 0.75]
    assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(
        expected
    )


@pytest.mark.parametrize(
    ("lr_override", "runner_override", "message"),
    [
        ({"policy": "Step"}, {}, "CosineAnnealing"),
        ({"warmup": "constant"}, {}, "linear warmup"),
        ({"by_epoch": True}, {}, "by_epoch"),
        ({"warmup_by_epoch": True}, {}, "warmup_by_epoch"),
        ({}, {"type": "EpochBasedRunner"}, "IterBasedRunner"),
    ],
)
def test_scheduler_rejects_unsupported_mmcv_modes(
    lr_override, runner_override, message
):
    module = _trainer_module()
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=1.0)
    lr_config = {
        "policy": "CosineAnnealing",
        "warmup": "linear",
        "warmup_iters": 2,
        "warmup_ratio": 0.5,
        "min_lr_ratio": 0.1,
        **lr_override,
    }
    runner = {"type": "IterBasedRunner", "max_iters": 4, **runner_override}

    with pytest.raises((ModelConfigError, ValueError), match=message):
        module.build_mmcv_iter_scheduler(optimizer, lr_config, runner)


@pytest.mark.parametrize("saved_verbose", [None, False, True])
def test_scheduler_state_resumes_at_the_next_pre_iteration_value(saved_verbose):
    module = _trainer_module()
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    source_optimizer = torch.optim.SGD([parameter], lr=1.0)
    config = {
        "policy": "CosineAnnealing",
        "warmup": "linear",
        "warmup_iters": 2,
        "warmup_ratio": 0.5,
        "min_lr_ratio": 0.1,
    }
    runner = {"type": "IterBasedRunner", "max_iters": 4}
    source_scheduler = module.build_mmcv_iter_scheduler(
        source_optimizer, config, runner
    )
    for _ in range(2):
        source_optimizer.step()
        source_scheduler.step()

    target_parameter = torch.nn.Parameter(torch.tensor(1.0))
    target_optimizer = torch.optim.SGD([target_parameter], lr=1.0)
    target_scheduler = module.build_mmcv_iter_scheduler(
        target_optimizer, config, runner
    )
    target_optimizer.load_state_dict(source_optimizer.state_dict())
    saved_state = source_scheduler.state_dict()
    saved_state.pop("verbose", None)
    if saved_verbose is not None:
        saved_state["verbose"] = saved_verbose
    target_scheduler.load_state_dict(saved_state)
    assert_scheduler_state_equal(target_scheduler.state_dict(), saved_state)

    assert target_scheduler.last_epoch == 2
    assert target_optimizer.param_groups[0]["lr"] == pytest.approx(0.55)
    target_optimizer.step()
    target_scheduler.step()
    assert target_optimizer.param_groups[0]["lr"] == pytest.approx(0.2318019485)
    target_optimizer.step()
    target_scheduler.step()
    assert target_optimizer.param_groups[0]["lr"] == pytest.approx(0.1)


class _PolicyModel(BaseModel):
    def __init__(self) -> None:
        config = {"MODEL": {"NAME": "UniDriveVLA", "FLAVOR": "nuscenes"}}
        super().__init__(config)
        self.native_model = _Native()
        self.official_config = SimpleNamespace(
            deepspeed=True,
            optimizer={"type": "SGD", "lr": 1.0, "weight_decay": 0.0},
            lr_config={
                "policy": "CosineAnnealing",
                "warmup": "linear",
                "warmup_iters": 2,
                "warmup_ratio": 0.5,
                "min_lr_ratio": 0.1,
            },
            runner={"type": "IterBasedRunner", "max_iters": 4},
        )

    def forward(self, batch):
        return self.native_model.backbone * batch["value"]

    def get_loss(self, output, batch):
        del batch
        return LossResult(output)


def test_accumulation_steps_scheduler_only_after_each_real_update(monkeypatch):
    module = _trainer_module()
    model = _PolicyModel()

    def build_optimizer(native, config):
        assert native is model.native_model
        return torch.optim.SGD(native.parameters(), lr=float(config["lr"]))

    _install_mmcv_builder(monkeypatch, build_optimizer)
    trainer = module.UniDriveVLATrainer(
        {
            "MODEL": {"NAME": "UniDriveVLA", "FLAVOR": "nuscenes"},
            "TRAINER": {"GRADIENT_ACCUMULATION_STEPS": 2, "AMP": False},
        },
        model=model,
        processor=BaseProcessor({}),
        train_loader=[],
        device="cpu",
    )

    assert trainer.optimizers[0].param_groups[0]["lr"] == pytest.approx(0.5)
    first = trainer.model.native_model.backbone.square()
    assert trainer.backward_and_step(first, 1) is False
    assert trainer.schedulers[0].last_epoch == 0
    assert trainer.global_step == 0
    second = trainer.model.native_model.backbone.square()
    assert trainer.backward_and_step(second, 2) is True
    assert trainer.schedulers[0].last_epoch == 1
    assert trainer.optimizers[0].param_groups[0]["lr"] == pytest.approx(
        0.6511485387
    )
    assert trainer.global_step == 1


class _FixtureNative(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.frozen_anchor = torch.nn.Parameter(
            torch.zeros(2), requires_grad=False
        )
        self.register_buffer("running_context", torch.zeros(3))
        self.backbone = torch.nn.Linear(2, 2, bias=False)
        self.vlm_adapter = torch.nn.Linear(2, 1, bias=False)
        self.planning_head = torch.nn.Linear(2, 2)


class _FixtureModel(BaseModel):
    def __init__(self) -> None:
        config = {
            "MODEL": {"NAME": "UniDriveVLA", "FLAVOR": "nuscenes"},
            "TRAINER": {"AMP": False},
        }
        super().__init__(config)
        self.native_model = _FixtureNative()
        self.official_config = SimpleNamespace(
            deepspeed=True,
            optimizer={
                "type": "AdamW",
                "lr": 0.02,
                "weight_decay": 0.004,
                "betas": (0.8, 0.9),
                "eps": 1e-6,
                "paramwise_cfg": {
                    "bypass_duplicate": True,
                    "custom_keys": {
                        "vlm_adapter": {
                            "lr_mult": 0.5,
                            "decay_mult": 0.25,
                        }
                    },
                },
            },
            lr_config={
                "policy": "CosineAnnealing",
                "warmup": "linear",
                "warmup_iters": 2,
                "warmup_ratio": 0.5,
                "min_lr_ratio": 0.1,
            },
            runner={"type": "IterBasedRunner", "max_iters": 8},
        )

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        return self.native_model.state_dict(
            destination=destination, prefix=prefix, keep_vars=keep_vars
        )

    def load_state_dict(self, state_dict, strict=True, assign=False):
        return self.native_model.load_state_dict(
            state_dict, strict=strict, assign=assign
        )

    def forward(self, batch):
        del batch
        return self.native_model.planning_head.weight.sum()


class _StatefulScaler:
    def __init__(self) -> None:
        self.state = {}

    def state_dict(self):
        return dict(self.state)

    def load_state_dict(self, state):
        self.state = dict(state)


def test_thin_trainer_loads_committed_legacy_optimizer_scheduler_state(monkeypatch):
    module = _trainer_module()
    model = _FixtureModel()

    def build_optimizer(native, config):
        assert native is model.native_model
        assert config == model.official_config.optimizer
        return torch.optim.AdamW(
            [
                {
                    "params": [
                        native.backbone.weight,
                        native.planning_head.weight,
                        native.planning_head.bias,
                    ],
                    "lr": 0.02,
                    "weight_decay": 0.004,
                },
                {
                    "params": [native.vlm_adapter.weight],
                    "lr": 0.01,
                    "weight_decay": 0.001,
                },
            ],
            lr=0.02,
            betas=(0.8, 0.9),
            eps=1e-6,
        )

    _install_mmcv_builder(monkeypatch, build_optimizer)
    trainer = module.UniDriveVLATrainer(
        model.config,
        model=model,
        processor=BaseProcessor({}),
        train_loader=[],
        device="cpu",
    )
    trainer.scaler = _StatefulScaler()
    fixture = (
        Path(__file__).parent
        / "fixtures"
        / "checkpoints"
        / "unidrivevla_legacy.pt"
    )
    checkpoint = torch.load(fixture, map_location="cpu", weights_only=False)

    result = trainer.load_checkpoint(fixture, strict=True)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert trainer.global_step == 37
    assert trainer.scaler.state == checkpoint["scaler"]
    assert trainer.schedulers[0].optimizer is trainer.optimizers[0]
    assert_scheduler_state_equal(trainer.schedulers[0].state_dict(), checkpoint["schedulers"][0])
    expected = {
        "backbone.weight": 0.11,
        "planning_head.weight": 0.33,
        "planning_head.bias": 0.44,
        "vlm_adapter.weight": 0.22,
    }
    for name, parameter in model.native_model.named_parameters():
        if name == "frozen_anchor":
            assert parameter not in trainer.optimizers[0].state
            continue
        moment = trainer.optimizers[0].state[parameter]["exp_avg"]
        assert float(moment.flatten()[0]) == pytest.approx(expected[name])

    # Check behavior after loading the real committed fixture, not just the
    # presence of state keys. The official 8-iteration cosine recipe resumes
    # from iteration 3 with base LRs 0.02 and 0.01.
    assert trainer.schedulers[0].last_epoch == 3
    for expected_lrs in (
        (0.011, 0.0055),
        (0.007555849108714192, 0.003777924554357096),
        (0.004636038969321073, 0.0023180194846605365),
    ):
        trainer.optimizers[0].step()
        trainer.schedulers[0].step()
        assert [g["lr"] for g in trainer.optimizers[0].param_groups] == pytest.approx(expected_lrs)


def test_unidrive_policy_and_prediction_hooks_keep_common_training():
    from cwmdrivevla.engine import BaseTrainer

    trainer = _trainer_module().UniDriveVLATrainer
    assert issubclass(trainer, BaseTrainer)
    assert trainer.train is BaseTrainer.train
    assert trainer.save_checkpoint is BaseTrainer.save_checkpoint
    assert trainer.load_checkpoint is BaseTrainer.load_checkpoint
