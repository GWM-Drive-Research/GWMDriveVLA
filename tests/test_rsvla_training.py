"""RSVLA optimizer policy and schedule use real parameter updates."""
import importlib

import pytest
import torch

from cwmdrivevla.models.base import BaseModel


class Parameters(BaseModel):
    def __init__(self):
        super().__init__({})
        self.linear = torch.nn.Linear(2,2)
        self.norm = torch.nn.LayerNorm(2)


def test_optimizer_decay_groups_and_cosine_trace():
    cls = importlib.import_module("cwmdrivevla.models.rsvla.trainer").RSVLATrainer
    model = Parameters()
    trainer = cls({"OPTIMIZATION":{"LR":.01,"WEIGHT_DECAY":.2,"WARMUP_STEPS":2},
        "TRAINER":{"MAX_STEPS":6,"EXACT_REPLAY":False}},model=model,device="cpu")
    groups = trainer.optimizer.param_groups
    decay = {id(p) for g in groups if g["weight_decay"] == .2 for p in g["params"]}
    assert decay == {id(model.linear.weight)}
    assert groups[0]["betas"] == (.9,.999)
    assert groups[0]["eps"] == 1e-8
    values = [groups[0]["lr"]]
    for i in range(6):
        trainer.optimizer.zero_grad()
        model.linear.weight.sum().backward()
        trainer.optimizer.step()
        trainer.schedulers[0].step()
        values.append(groups[0]["lr"])
    assert values == pytest.approx([0.,.005,.01,.0085355339,.005,.0014644661,0.])


def test_unsupported_training_mechanism_is_not_silently_ignored():
    cls = importlib.import_module("cwmdrivevla.models.rsvla.trainer").RSVLATrainer
    with pytest.raises(ValueError,match="FSDP|unsupported"):
        cls({"TRAINER":{"FSDP":True}},model=Parameters(),device="cpu")
