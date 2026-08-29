from __future__ import annotations

import torch
from unittest.mock import patch

from cwmdrivevla.engine.distributed import DistributedContext
from cwmdrivevla.engine.processor import BaseProcessor
from cwmdrivevla.engine.trainer import BaseTrainer, Trainer


def test_trainer_remains_a_base_trainer_alias():
    assert Trainer is BaseTrainer


def _distributed_cpu_context() -> DistributedContext:
    return DistributedContext(
        enabled=True,
        rank=0,
        world_size=2,
        local_rank=0,
        device=torch.device("cpu"),
        backend="gloo",
    )


def _build_eval_trainer(*, broadcast_on_init: bool) -> Trainer:
    return Trainer(
        {
            "MODEL": {"NAME": "Dummy"},
            "TRAINER": {
                "AMP_DTYPE": "float16",
                "BROADCAST_MODEL_ON_INIT": broadcast_on_init,
            },
        },
        model=torch.nn.Linear(2, 2),
        processor=BaseProcessor({}),
        eval_loader=[],
        distributed=_distributed_cpu_context(),
    )


def test_eval_trainer_can_skip_redundant_initial_model_broadcast():
    calls = []
    with patch(
        "cwmdrivevla.engine.trainer.broadcast_module",
        side_effect=lambda model, context: calls.append((model, context)),
    ):
        _build_eval_trainer(broadcast_on_init=False)

    assert calls == []


def test_initial_model_broadcast_remains_enabled_by_default():
    calls = []
    with patch(
        "cwmdrivevla.engine.trainer.broadcast_module",
        side_effect=lambda model, context: calls.append((model, context)),
    ):
        trainer = Trainer(
            {"MODEL": {"NAME": "Dummy"}, "TRAINER": {"AMP_DTYPE": "float16"}},
            model=torch.nn.Linear(2, 2),
            processor=BaseProcessor({}),
            eval_loader=[],
            distributed=_distributed_cpu_context(),
        )

    assert calls == [(trainer.model, trainer.distributed)]
