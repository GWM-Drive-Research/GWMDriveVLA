"""RSVLA optimizer policy and schedule use real parameter updates."""
import importlib
from types import SimpleNamespace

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


def test_ordinary_adamw_preserves_automatic_kernel_selection():
    """Explicit fused=False disables CUDA foreach, unlike HF ordinary AdamW."""
    cls = importlib.import_module("cwmdrivevla.models.rsvla.trainer").RSVLATrainer
    trainer = cls({"TRAINER": {"MAX_STEPS": 6, "EXACT_REPLAY": False}},
                  model=Parameters(), device="cpu")
    assert trainer.optimizer.defaults["fused"] is None
    assert trainer.optimizer.defaults["foreach"] is None


def test_explicit_fused_adamw_rejects_cpu():
    cls = importlib.import_module("cwmdrivevla.models.rsvla.trainer").RSVLATrainer
    with pytest.raises(ValueError, match="requires a compatible CUDA"):
        cls({"OPTIMIZATION": {"NAME": "adamw_torch_fused"},
             "TRAINER": {"MAX_STEPS": 6, "EXACT_REPLAY": False}},
            model=Parameters(), device="cpu")


@pytest.mark.parametrize("device_options", [
    {"device": "cuda"},
    {"distributed": SimpleNamespace(device=torch.device("cuda"))},
])
def test_cuda_ld_exact_replay_rejects_before_native_allocation(device_options):
    cls = importlib.import_module("cwmdrivevla.models.rsvla.trainer").RSVLATrainer
    class ForbiddenAllocation:
        @classmethod
        def from_config(cls, *args, **kwargs):
            raise AssertionError("Native allocation preceded known nondeterministic-policy rejection")
    config = {"MODEL": {"CONFIG": {"LD_HEAD": {"use_ld_head": True}}},
              "TRAINER": {"MAX_STEPS": 6, "REPLAY_DATA_ID": "fixed-generated-data"}}
    with pytest.raises(ValueError, match="LD.*CUDA.*EXACT_REPLAY.*false"):
        cls(config, model_class=ForbiddenAllocation, **device_options)


@pytest.mark.parametrize("device,exact,eval_only", [
    ("cpu", True, False), ("cuda", False, False), ("cuda", True, True),
])
def test_ld_policy_preserves_cpu_nonreplay_and_eval(device, exact, eval_only):
    cls = importlib.import_module("cwmdrivevla.models.rsvla.trainer").RSVLATrainer
    config = {"MODEL": {"CONFIG": {"LD_HEAD": {"use_ld_head": True}}},
              "TRAINER": {"MAX_STEPS": 6, "REPLAY_DATA_ID": "fixed-generated-data",
                          "EXACT_REPLAY": exact, "MOVE_MODEL_TO_DEVICE": False}}
    # Real CPU parameters deliberately stay on CPU; this test exercises policy
    # selection before CUDA execution, not native neural numerical acceptance.
    loader = {"eval_loader": []} if eval_only else {"train_loader": [{}]}
    trainer = cls(config, model=Parameters(), device=device, **loader)
    assert trainer.eval_only == eval_only
    assert (trainer._replay is not None) == (exact and not eval_only)


@pytest.mark.parametrize("section,option,value",[("OPTIMIZATION","LR",float("nan")),
    ("OPTIMIZATION","WARMUP_RATIO",1.5),("OPTIMIZATION","BETAS",[.9,1.]),
    ("OPTIMIZATION","LR_SCHEDULER_TYPE","linear"),("TRAINER","EPOCHS",1.5),
    ("TRAINER","PACKING",True),("TRAINER","MAX_MICRO_STEPS",10),
    ("TRAINER","GRADIENT_ACCUMULATION_STEPS",2)])
def test_invalid_training_policy_fails_before_model_allocation(section,option,value):
    cls = importlib.import_module("cwmdrivevla.models.rsvla.trainer").RSVLATrainer
    class ForbiddenAllocation:
        @classmethod
        def from_config(cls,*args,**kwargs):
            raise AssertionError("Model allocated before training policy validation")
    with pytest.raises(ValueError,match=option):
        cls({section:{option:value}},model_class=ForbiddenAllocation,device="cpu")
