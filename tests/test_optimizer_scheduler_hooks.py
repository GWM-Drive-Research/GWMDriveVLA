from __future__ import annotations

from collections.abc import Mapping

import pytest
import torch

import cwmdrivevla.models as models_package
from cwmdrivevla.engine.contracts import LossResult
from cwmdrivevla.engine.trainer import BaseTrainer
from cwmdrivevla.models.base import BaseModel


def _batch(value: float = 1.0) -> dict[str, object]:
    return {
        "meta": {"sample_id": [f"sample-{value}"]},
        "sensors": {},
        "ego": {},
        "navigation": {},
        "features": {"value": torch.tensor(value)},
        "targets": {},
    }


class _TrainModel(BaseModel):
    def __init__(self, config: Mapping[str, object]) -> None:
        super().__init__(config)
        self.left = torch.nn.Parameter(torch.tensor(1.0))
        self.right = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, batch):
        return (self.left + self.right) * batch["features"]["value"]

    def get_loss(self, output, batch):
        del batch
        return LossResult(output)


class _SingleOptimizerTrainer(BaseTrainer):
    def build_optimizer(self):
        self.hook_events = ["optimizer"]
        return torch.optim.SGD(self.model.parameters(), lr=0.1)

    def build_scheduler(self):
        self.hook_events.append("scheduler")
        return None


class _InitializationOrderTrainer(BaseTrainer):
    def build_optimizer(self):
        self.initialization_events = [
            ("optimizer", self.gradient_accumulation_steps, self.global_step)
        ]
        return torch.optim.SGD(self.model.parameters(), lr=0.1)

    def build_scheduler(self):
        self.initialization_events.append(
            ("scheduler", self.gradient_accumulation_steps, self.global_step)
        )
        return None


def test_accumulation_and_global_step_exist_before_optimizer_policy_hooks():
    trainer = _InitializationOrderTrainer(
        {
            "MODEL": {"NAME": "Train"},
            "TRAINER": {"GRADIENT_ACCUMULATION_STEPS": 2},
        },
        model_class=_TrainModel,
        train_loader=[_batch()],
        device="cpu",
    )

    assert trainer.initialization_events == [
        ("optimizer", 2, 0),
        ("scheduler", 2, 0),
    ]


def test_invalid_accumulation_fails_before_optimizer_construction():
    calls = []

    class MustNotBuildTrainer(BaseTrainer):
        def build_optimizer(self):
            calls.append("optimizer")
            return torch.optim.SGD(self.model.parameters(), lr=0.1)

    with pytest.raises(ValueError, match="GRADIENT_ACCUMULATION_STEPS.*positive"):
        MustNotBuildTrainer(
            {
                "MODEL": {"NAME": "Train"},
                "TRAINER": {"GRADIENT_ACCUMULATION_STEPS": 0},
            },
            model_class=_TrainModel,
            train_loader=[_batch()],
            device="cpu",
        )
    assert calls == []


def test_build_hooks_create_one_optimizer_before_no_scheduler():
    trainer = _SingleOptimizerTrainer(
        {"MODEL": {"NAME": "Train"}},
        model_class=_TrainModel,
        train_loader=[_batch()],
        device="cpu",
    )

    assert trainer.hook_events == ["optimizer", "scheduler"]
    assert len(trainer.optimizers) == 1
    assert trainer.optimizer is trainer.optimizers[0]
    assert trainer.schedulers == ()


class _TwoOptimizerTrainer(BaseTrainer):
    def build_optimizer(self):
        return (
            torch.optim.SGD([self.model.left], lr=0.1),
            torch.optim.Adam([self.model.right], lr=0.01),
        )

    def build_scheduler(self):
        assert len(self.optimizers) == 2
        return (
            torch.optim.lr_scheduler.StepLR(self.optimizers[0], 1, gamma=0.5),
            torch.optim.lr_scheduler.StepLR(self.optimizers[1], 1, gamma=0.25),
        )


def test_ordered_optimizer_and_scheduler_pairs_are_preserved():
    trainer = _TwoOptimizerTrainer(
        {"MODEL": {"NAME": "Train"}},
        model_class=_TrainModel,
        train_loader=[_batch()],
        device="cpu",
    )

    assert [type(value) for value in trainer.optimizers] == [
        torch.optim.SGD,
        torch.optim.Adam,
    ]
    assert [scheduler.optimizer for scheduler in trainer.schedulers] == list(
        trainer.optimizers
    )
    initial_left = trainer.model.left.detach().clone()
    initial_right = trainer.model.right.detach().clone()

    trainer.train(epochs=1)

    assert trainer.model.left.detach() < initial_left
    assert trainer.model.right.detach() < initial_right
    assert trainer.optimizers[0].param_groups[0]["lr"] == pytest.approx(0.05)
    assert trainer.optimizers[1].param_groups[0]["lr"] == pytest.approx(0.0025)


class _AccumulationTrainer(_SingleOptimizerTrainer):
    def build_scheduler(self):
        self.hook_events = getattr(self, "hook_events", []) + ["scheduler"]
        return torch.optim.lr_scheduler.StepLR(
            self.optimizers[0], step_size=1, gamma=0.5
        )


def test_scheduler_steps_only_after_real_steps_including_final_partial_accumulation():
    trainer = _AccumulationTrainer(
        {
            "MODEL": {"NAME": "Train"},
            "TRAINER": {"GRADIENT_ACCUMULATION_STEPS": 2},
        },
        model_class=_TrainModel,
        train_loader=[_batch(), _batch(), _batch()],
        device="cpu",
    )
    initial_left = trainer.model.left.detach().clone()

    summary = trainer.train(epochs=1)

    assert summary.steps == 2
    assert trainer.optimizers[0].param_groups[0]["lr"] == pytest.approx(0.025)
    assert trainer.model.left.detach() < initial_left


def test_injected_optimizer_still_allows_scheduler_hook_construction():
    model = _TrainModel({"MODEL": {"NAME": "Train"}})
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    trainer = _AccumulationTrainer(
        {"MODEL": {"NAME": "Train"}},
        model=model,
        optimizer=optimizer,
        train_loader=[_batch()],
        device="cpu",
    )

    assert trainer.optimizers == (optimizer,)
    assert trainer.schedulers[0].optimizer is optimizer


def _invalid_optimizer_trainer(value_name: str):
    class InvalidOptimizerTrainer(BaseTrainer):
        def build_optimizer(self):
            optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
            return {
                "empty": [],
                "mapping": {"optimizer": optimizer},
                "string": "optimizer",
                "unordered": {optimizer},
                "wrong_item": [object()],
            }[value_name]

    return InvalidOptimizerTrainer


@pytest.mark.parametrize(
    "value_name", ["empty", "mapping", "string", "unordered", "wrong_item"]
)
def test_invalid_optimizer_hook_returns_are_rejected(value_name):
    trainer_class = _invalid_optimizer_trainer(value_name)
    with pytest.raises(TypeError, match="optimizer"):
        trainer_class(
            {"MODEL": {"NAME": "Train"}},
            model_class=_TrainModel,
            train_loader=[_batch()],
            device="cpu",
        )


def _invalid_scheduler_trainer(value_name: str):
    class InvalidSchedulerTrainer(_SingleOptimizerTrainer):
        def build_scheduler(self):
            scheduler = torch.optim.lr_scheduler.StepLR(self.optimizers[0], 1)
            return {
                "mapping": {"scheduler": object()},
                "string": "scheduler",
                "unordered": {scheduler},
                "wrong_item": [object()],
            }[value_name]

    return InvalidSchedulerTrainer


@pytest.mark.parametrize("value_name", ["mapping", "string", "unordered", "wrong_item"])
def test_invalid_scheduler_hook_returns_are_rejected(value_name):
    trainer_class = _invalid_scheduler_trainer(value_name)
    with pytest.raises(TypeError, match="scheduler"):
        trainer_class(
            {"MODEL": {"NAME": "Train"}},
            model_class=_TrainModel,
            train_loader=[_batch()],
            device="cpu",
        )


class _DefaultLimitModel(_TrainModel):
    default_trainer_values: Mapping[str, object] = {}

    def get_trainer_defaults(self):
        return self.default_trainer_values


def _steps_for_limits(
    *,
    defaults=None,
    explicit=None,
    call_max_steps=None,
    call_epochs=None,
):
    class LimitModel(_DefaultLimitModel):
        default_trainer_values = defaults or {}

    trainer = _SingleOptimizerTrainer(
        {
            "MODEL": {"NAME": "Limit"},
            **({"TRAINER": explicit} if explicit is not None else {}),
        },
        model_class=LimitModel,
        train_loader=[_batch(), _batch(), _batch()],
        device="cpu",
    )
    return trainer.train(max_steps=call_max_steps, epochs=call_epochs).steps


def test_call_max_steps_fully_wins_over_call_epochs():
    assert _steps_for_limits(call_max_steps=4, call_epochs=1) == 4


def test_call_epochs_disables_inherited_model_max_steps():
    assert _steps_for_limits(defaults={"MAX_STEPS": 5}, call_epochs=2) == 6


def test_explicit_max_steps_wins_over_model_default():
    assert _steps_for_limits(
        defaults={"MAX_STEPS": 5}, explicit={"MAX_STEPS": 4}
    ) == 4


def test_model_default_max_steps_is_used_without_higher_precedence_limit():
    assert _steps_for_limits(defaults={"MAX_STEPS": 5}) == 5


def test_explicit_epochs_is_used_only_when_no_max_step_limit_exists():
    assert _steps_for_limits(explicit={"EPOCHS": 2}) == 6
    assert _steps_for_limits(
        defaults={"MAX_STEPS": 5}, explicit={"EPOCHS": 2}
    ) == 5


def test_live_legacy_spec_controls_configure_hook_compatibility(monkeypatch):
    legacy_name = "synthetic_legacy"
    monkeypatch.setitem(
        models_package.LEGACY_TRAINER_SPECS,
        legacy_name,
        "tests.synthetic_legacy:SyntheticLegacyTrainer",
    )

    def configure_optimizers(self):
        self.legacy_events = ["optimizer"]
        return torch.optim.SGD(self.model.parameters(), lr=0.1)

    def configure_schedulers(self):
        self.legacy_events.append("scheduler")
        return torch.optim.lr_scheduler.StepLR(self.optimizers[0], 1)

    legacy_class = type(
        "SyntheticLegacyTrainer",
        (BaseTrainer,),
        {
            "__module__": "tests.synthetic_legacy",
            "configure_optimizers": configure_optimizers,
            "configure_schedulers": configure_schedulers,
        },
    )
    trainer = legacy_class(
        {"MODEL": {"NAME": "Train"}},
        model_class=_TrainModel,
        train_loader=[_batch()],
        device="cpu",
    )

    assert trainer.legacy_events == ["optimizer", "scheduler"]
    assert len(trainer.schedulers) == 1

    monkeypatch.delitem(models_package.LEGACY_TRAINER_SPECS, legacy_name)
    inactive = legacy_class(
        {
            "MODEL": {"NAME": "Train"},
            "OPTIMIZATION": {"NAME": "SGD", "LR": 0.3},
        },
        model_class=_TrainModel,
        train_loader=[_batch()],
        device="cpu",
    )

    assert not hasattr(inactive, "legacy_events")
    assert inactive.optimizers[0].param_groups[0]["lr"] == pytest.approx(0.3)
    assert inactive.schedulers == ()


def test_nonlegacy_configure_override_does_not_replace_stable_build_hook():
    class NonLegacyTrainer(BaseTrainer):
        def configure_optimizers(self):
            raise AssertionError("non-legacy configure hook must not run")

    trainer = NonLegacyTrainer(
        {"MODEL": {"NAME": "Train"}},
        model_class=_TrainModel,
        train_loader=[_batch()],
        device="cpu",
    )

    assert len(trainer.optimizers) == 1


class _ClipUnionModel(BaseModel):
    def __init__(self, config):
        super().__init__(config)
        self.action = torch.nn.Parameter(torch.tensor(1.0))
        self.shared = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)
        self.vlm = torch.nn.Parameter(torch.tensor(1.0))
        self.excluded = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, batch):
        return (self.action + self.vlm) * batch["features"]["value"]

    def get_loss(self, output, batch):
        del batch
        return LossResult(output)


def _clip_trainer(*, include_vlm: bool, algorithm: str = "norm"):
    class ClipTrainer(BaseTrainer):
        def build_optimizer(self):
            action = torch.optim.SGD(
                [self.model.action, self.model.shared], lr=0.0
            )
            if not include_vlm:
                return action
            return (
                action,
                torch.optim.SGD([self.model.vlm, self.model.shared], lr=0.0),
            )

    return ClipTrainer(
        {
            "MODEL": {"NAME": "ClipUnion"},
            "TRAINER": {
                "MAX_GRAD_NORM": 1.0,
                "GRADIENT_CLIP_ALGORITHM": algorithm,
            },
        },
        model_class=_ClipUnionModel,
        train_loader=[],
        device="cpu",
    )


@pytest.mark.parametrize("include_vlm", [False, True])
def test_clipping_receives_optimizer_parameter_union_in_first_identity_order(
    monkeypatch, include_vlm
):
    trainer = _clip_trainer(include_vlm=include_vlm)
    captured = []

    def record(parameters, max_norm, norm_type):
        captured.extend(parameters)
        assert max_norm == 1.0
        assert norm_type == 2.0
        return torch.tensor(0.0)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", record)
    trainer.model.action.grad = torch.tensor(1.0)
    trainer.model.vlm.grad = torch.tensor(1.0)
    trainer.model.excluded.grad = torch.tensor(1000.0)

    trainer._step_optimizers()

    expected = [trainer.model.action, trainer.model.shared]
    if include_vlm:
        expected.append(trainer.model.vlm)
    assert [id(value) for value in captured] == [id(value) for value in expected]
    assert id(trainer.model.excluded) not in {id(value) for value in captured}


def test_norm_clipping_ignores_unoptimized_gradients():
    trainer = _clip_trainer(include_vlm=True)
    for optimizer in trainer.optimizers:
        optimizer.zero_grad = lambda *args, **kwargs: None
    trainer.model.action.grad = torch.tensor(3.0)
    trainer.model.vlm.grad = torch.tensor(4.0)
    trainer.model.excluded.grad = torch.tensor(1000.0)

    trainer._step_optimizers()

    assert trainer.model.action.grad == pytest.approx(torch.tensor(0.6), abs=1e-5)
    assert trainer.model.vlm.grad == pytest.approx(torch.tensor(0.8), abs=1e-5)
    assert trainer.model.excluded.grad == torch.tensor(1000.0)


def test_value_clipping_ignores_unoptimized_gradients():
    trainer = _clip_trainer(include_vlm=True, algorithm="value")
    trainer.max_grad_norm = 0.5
    for optimizer in trainer.optimizers:
        optimizer.zero_grad = lambda *args, **kwargs: None
    trainer.model.action.grad = torch.tensor(3.0)
    trainer.model.vlm.grad = torch.tensor(-4.0)
    trainer.model.excluded.grad = torch.tensor(1000.0)

    trainer._step_optimizers()

    assert trainer.model.action.grad == torch.tensor(0.5)
    assert trainer.model.vlm.grad == torch.tensor(-0.5)
    assert trainer.model.excluded.grad == torch.tensor(1000.0)
