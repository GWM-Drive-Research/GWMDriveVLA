from __future__ import annotations

import importlib
from typing import Any

import pytest
import torch

from cwmdrivevla.engine.distributed import DistributedContext
from cwmdrivevla.engine.processor import BaseProcessor
from cwmdrivevla.models.autovla.trainer import AutoVLATrainer


def _entry():
    return importlib.import_module("cwmdrivevla.models.autovla.autovla")


def _context() -> DistributedContext:
    return DistributedContext(False, 0, 1, 0, torch.device("cpu"), None)


def _config(stage: str = "sft", trainer: dict[str, Any] | None = None):
    return {
        "MODEL": {"NAME": "AutoVLA", "STAGE": stage},
        "TRAINER": {
            "AMP": False,
            "AMP_DTYPE": "float16",
            "MODEL_DTYPE": "float32",
            **(trainer or {}),
        },
    }


def _official(accumulation: int = 3):
    return {
        "model": {
            "train_vision_backbone": False,
            "train_lm_backbone": True,
        },
        "training": {
            "learning_rate": 0.01,
            "weight_decay": 0.0,
            "accumulate_grad_batches": accumulation,
            "lr_warmup_step": 2,
            "lr_step_frequency": 3,
            "lr_step_gamma": 0.5,
        },
    }


class _TwoParameterNative(torch.nn.Module):
    def __init__(self, kind: str) -> None:
        super().__init__()
        self.left = torch.nn.Parameter(torch.tensor(1.0))
        self.right = torch.nn.Parameter(torch.tensor(2.0))
        self.kind = kind
        self.configure_calls = 0
        self.after_backward_calls = 0

    def training_step(self, batch):
        return (self.left + self.right) * batch["value"]

    def on_after_backward(self):
        self.after_backward_calls += 1

    def configure_optimizers(self):
        self.configure_calls += 1
        left = torch.optim.SGD([self.left], lr=0.1)
        right = torch.optim.Adam([self.right], lr=0.01)
        if self.kind == "bare":
            return left
        if self.kind == "list":
            return [left, right]
        left_scheduler = torch.optim.lr_scheduler.StepLR(left, 1, gamma=0.5)
        right_scheduler = torch.optim.lr_scheduler.StepLR(right, 1, gamma=0.25)
        if self.kind == "mapping":
            return {
                "optimizer": left,
                "lr_scheduler": {
                    "scheduler": left_scheduler,
                    "interval": "step",
                    "frequency": 1,
                },
            }
        if self.kind == "tuple":
            return (
                [left, right],
                [
                    {"scheduler": left_scheduler, "interval": "step"},
                    {
                        "scheduler": right_scheduler,
                        "interval": "step",
                        "frequency": 1,
                    },
                ],
            )
        raise AssertionError(self.kind)


def _wrapper(native: torch.nn.Module, *, stage: str = "sft", official=None):
    entry = _entry()
    return entry.AutoVLAModel(
        _config(stage),
        native_module=native,
        inference_core=native,
        official_config=official or _official(),
        distributed=_context(),
    )


def _trainer(native: torch.nn.Module, *, stage: str = "sft", trainer_cfg=None, loader=None):
    return AutoVLATrainer(
        _config(stage, trainer_cfg),
        model=_wrapper(native, stage=stage),
        processor=BaseProcessor({}),
        train_loader=[] if loader is None else loader,
        device="cpu",
    )


@pytest.mark.parametrize(
    ("kind", "optimizer_types", "scheduler_count"),
    [
        ("bare", [torch.optim.SGD], 0),
        ("list", [torch.optim.SGD, torch.optim.Adam], 0),
        ("mapping", [torch.optim.SGD], 1),
        ("tuple", [torch.optim.SGD, torch.optim.Adam], 2),
    ],
)
def test_native_lightning_optimizer_forms_preserve_order_and_call_once(
    kind, optimizer_types, scheduler_count
):
    native = _TwoParameterNative(kind)

    trainer = _trainer(native)

    assert native.configure_calls == 1
    assert [type(value) for value in trainer.optimizers] == optimizer_types
    assert len(trainer.schedulers) == scheduler_count
    assert [scheduler.optimizer for scheduler in trainer.schedulers] == list(
        trainer.optimizers[:scheduler_count]
    )
    optimized = {
        id(parameter)
        for optimizer in trainer.optimizers
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    assert optimized <= {id(native.left), id(native.right)}


class _MissingRecipe(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))


def test_missing_native_optimizer_recipe_has_no_generic_fallback():
    native = _MissingRecipe()
    with pytest.raises(RuntimeError, match="configure_optimizers"):
        _trainer(native)


class _InvalidRecipe(_TwoParameterNative):
    def __init__(self, invalid: str) -> None:
        super().__init__("bare")
        self.invalid = invalid

    def configure_optimizers(self):
        self.configure_calls += 1
        optimizer = torch.optim.SGD([self.left], lr=0.1)
        foreign = torch.optim.SGD([self.right], lr=0.2)
        scheduler: Any = torch.optim.lr_scheduler.StepLR(optimizer, 1)
        values: dict[str, Any] = {"scheduler": scheduler, "interval": "step"}
        if self.invalid == "empty_optimizers":
            return [], []
        if self.invalid == "epoch_interval":
            values["interval"] = "epoch"
        elif self.invalid == "frequency":
            values["frequency"] = 2
        elif self.invalid == "plateau":
            values["scheduler"] = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
            values["monitor"] = "loss"
        elif self.invalid == "invalid_scheduler":
            values["scheduler"] = object()
        elif self.invalid == "mismatched_optimizer":
            values["scheduler"] = torch.optim.lr_scheduler.StepLR(foreign, 1)
        return [optimizer], [values]


@pytest.mark.parametrize(
    "invalid",
    [
        "empty_optimizers",
        "epoch_interval",
        "frequency",
        "plateau",
        "invalid_scheduler",
        "mismatched_optimizer",
    ],
)
def test_unsupported_native_scheduler_cases_fail_explicitly(invalid):
    native = _InvalidRecipe(invalid)
    with pytest.raises((TypeError, ValueError), match="AutoVLA|optimizer|scheduler"):
        _trainer(native)
    assert native.configure_calls == 1


def test_scheduler_steps_once_per_real_accumulated_step_and_parameters_update():
    native = _TwoParameterNative("mapping")
    loader = [
        {"value": torch.tensor(1.0)},
        {"value": torch.tensor(1.0)},
        {"value": torch.tensor(1.0)},
    ]
    trainer = _trainer(
        native,
        trainer_cfg={"GRADIENT_ACCUMULATION_STEPS": 2},
        loader=loader,
    )
    initial = native.left.detach().clone()

    summary = trainer.train(epochs=1)

    assert summary.steps == 2
    assert trainer.optimizers[0].param_groups[0]["lr"] == pytest.approx(0.025)
    assert native.left.detach() < initial
    assert native.after_backward_calls == 0  # Lightning grad-norm callback is not adapted.


class _OfficialCore(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vlm = torch.nn.Module()
        self.vlm.visual = torch.nn.Linear(1, 1, bias=False)
        self.vlm.model = torch.nn.Linear(1, 1, bias=False)


def _official_native(stage: str):
    entry = _entry()
    cls = entry.SFTAutoVLA if stage == "sft" else entry.GRPOAutoVLA
    native = cls.__new__(cls)
    torch.nn.Module.__init__(native)
    native.autovla = _OfficialCore()
    native._train_vision_backbone = stage == "grpo"
    native._train_llm_backbone = stage == "sft"
    native.cfg = _official()
    native.configure_call_count = 0
    original = native.configure_optimizers

    def counted():
        native.configure_call_count += 1
        return original()

    native.configure_optimizers = counted
    return native


def test_real_native_sft_freeze_set_lambda_lr_and_parameter_identity():
    native = _official_native("sft")
    model = _wrapper(native, stage="sft", official=native.cfg)
    trainer = AutoVLATrainer(
        _config("sft"),
        model=model,
        processor=BaseProcessor({}),
        train_loader=[],
        device="cpu",
    )

    assert native.configure_call_count == 1
    assert not next(native.autovla.vlm.visual.parameters()).requires_grad
    language = next(native.autovla.vlm.model.parameters())
    assert language.requires_grad
    assert trainer.optimizers[0].param_groups[0]["params"] == [language]
    assert trainer.optimizers[0].param_groups[0]["lr"] == pytest.approx(0.0005)
    assert trainer.schedulers[0].optimizer is trainer.optimizers[0]

    before = language.detach().clone()
    language.grad = torch.ones_like(language)
    trainer.optimizers[0].step()
    assert not torch.equal(language.detach(), before)


def test_real_native_grpo_freeze_set_and_parameter_identity_update():
    native = _official_native("grpo")
    model = _wrapper(native, stage="grpo", official=native.cfg)
    trainer = AutoVLATrainer(
        _config("grpo"),
        model=model,
        processor=BaseProcessor({}),
        train_loader=[],
        device="cpu",
    )

    assert native.configure_call_count == 1
    visual = next(native.autovla.vlm.visual.parameters())
    assert visual.requires_grad
    assert not next(native.autovla.vlm.model.parameters()).requires_grad
    assert trainer.optimizers[0].param_groups[0]["params"] == [visual]
    assert trainer.schedulers == ()

    before = visual.detach().clone()
    visual.grad = torch.ones_like(visual)
    trainer.optimizers[0].step()
    assert not torch.equal(visual.detach(), before)


def test_official_trainer_defaults_stay_below_explicit_trainer_values():
    native = _TwoParameterNative("bare")
    official = _official(accumulation=7)
    model = _wrapper(native, official=official)
    assert model.get_trainer_defaults() == {
        "AMP": True,
        "AMP_DTYPE": "bfloat16",
        "MODEL_DTYPE": "bfloat16",
        "GRADIENT_ACCUMULATION_STEPS": 7,
        "MAX_GRAD_NORM": 1.0,
        "GRADIENT_CLIP_ALGORITHM": "value",
    }

    trainer = AutoVLATrainer(
        _config(
            "sft",
            {
                "AMP": False,
                "MODEL_DTYPE": "float32",
                "GRADIENT_ACCUMULATION_STEPS": 2,
                "MAX_GRAD_NORM": 4.0,
            },
        ),
        model=model,
        processor=BaseProcessor({}),
        train_loader=[],
        device="cpu",
    )
    assert trainer.gradient_accumulation_steps == 2
    assert trainer.max_grad_norm == 4.0
    assert trainer.config["TRAINER"]["AMP"] is False
    assert trainer.config["TRAINER"]["AMP_DTYPE"] == "float16"
