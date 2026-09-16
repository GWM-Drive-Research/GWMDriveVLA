"""Exact replay must continue distinct stochastic inputs, not restart an epoch."""

import random

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from cwmdrivevla.engine.contracts import LossResult
from cwmdrivevla.engine.trainer import BaseTrainer
from cwmdrivevla.models.base import BaseModel


class StochasticDataset(Dataset):
    sample_ids = ("a", "b", "c")

    def __len__(self):
        return 3

    def __getitem__(self, index):
        return {"x": torch.tensor(float(index + 1) + random.random() + np.random.rand())}


class StochasticModel(BaseModel):
    def __init__(self):
        super().__init__({})
        self.weight = torch.nn.Parameter(torch.tensor(0.25))

    def forward(self, batch):
        return (self.weight * batch["x"] + torch.rand(()) - 1).square().mean()

    def get_loss(self, output, batch):
        return LossResult(output)


def seed():
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)


def trainer(*, accumulation=1, shuffle=False, workers=0, replay=True):
    return BaseTrainer(
        {"TRAINER": {"EXACT_REPLAY": replay, "REPLAY_DATA_ID": "generated-v1",
                     "GRADIENT_ACCUMULATION_STEPS": accumulation,
                     "FLUSH_PARTIAL_ACCUMULATION": False},
         "OPTIMIZATION": {"NAME": "SGD", "LR": 0.01}},
        model=StochasticModel(), device="cpu",
        train_loader=DataLoader(StochasticDataset(), batch_size=1, shuffle=shuffle,
                                num_workers=workers, generator=torch.Generator().manual_seed(42)),
    )


@pytest.mark.parametrize("split,total,shuffle", [(1,3,False),(3,5,False),(2,5,True)])
def test_resume_replays_cursor_and_all_rng(tmp_path, split, total, shuffle):
    seed()
    continuous = trainer(shuffle=shuffle)
    continuous.train(max_steps=total)
    expected = continuous.model.weight.detach().clone()
    expected_rng = (random.random(), np.random.rand(), torch.rand(()))
    seed()
    interrupted = trainer(shuffle=shuffle)
    interrupted.train(max_steps=split)
    path = interrupted.save_checkpoint(tmp_path / "checkpoint.pt")
    resumed = trainer(shuffle=shuffle)
    resumed.load_checkpoint(path)
    resumed.train(max_steps=total)
    assert torch.equal(resumed.model.weight, expected)
    assert random.random() == expected_rng[0]
    assert np.random.rand() == expected_rng[1]
    assert torch.equal(torch.rand(()), expected_rng[2])


def test_replay_rejects_worker_rng_without_state_protocol():
    with pytest.raises(ValueError, match="num_workers"):
        trainer(workers=1)


def test_replay_rejects_data_identity_mismatch(tmp_path):
    source = trainer()
    source.train(max_steps=1)
    path = source.save_checkpoint(tmp_path / "checkpoint.pt")
    resumed = trainer()
    resumed.config["TRAINER"]["REPLAY_DATA_ID"] = "different-data"
    with pytest.raises(ValueError, match="replay.*settings|replay.*identity"):
        resumed.load_checkpoint(path)
