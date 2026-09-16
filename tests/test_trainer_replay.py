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
    random.random()
    np.random.rand(13)
    torch.rand(23)  # Construction/restart may consume unrelated RNG.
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


@pytest.mark.parametrize("change", ["source", "horizon", "sampler_seed", "loader", "dataset"])
def test_unchanged_user_identity_cannot_hide_changed_runtime(tmp_path, change):
    source = trainer(shuffle=True)
    source.config["DATA"] = {"SOURCE":{"PATH":"generated-a", "HORIZON_N_FUTURE":64}}
    path = source.save_checkpoint(tmp_path/"checkpoint.pt")
    resumed = trainer(shuffle=True)
    resumed.config["DATA"] = {"SOURCE":{"PATH":"generated-a", "HORIZON_N_FUTURE":64}}
    if change == "source":
        resumed.config["DATA"]["SOURCE"]["PATH"] = "generated-b"
    elif change == "horizon":
        resumed.config["DATA"]["SOURCE"]["HORIZON_N_FUTURE"] = 32
    elif change == "sampler_seed":
        resumed.train_loader.sampler.generator.manual_seed(43)
    elif change == "loader":
        resumed.config["DATALOADER"] = {"DROP_LAST":True}
    else:
        resumed.train_loader.dataset.config = {"SOURCE":{"MIX_STRATEGY":"interleave_over"}}
    with pytest.raises(ValueError,match="replay.*settings|replay.*identity"):
        resumed.load_checkpoint(path)


class BucketDataset(StochasticDataset):
    sample_ids = tuple(str(i) for i in range(7))
    bucket_ids = ("a","a","b","b","b","b","b")
    source_shard_ids = ("a0","a1","b0","b0","b1","b1","b1")
    def __len__(self):
        return len(self.sample_ids)


def mixed_trainer():
    from cwmdrivevla.datasets.pd.sampling import NativeSourceSampler
    dataset = BucketDataset()
    sampler = NativeSourceSampler(dataset,strategy="interleave_over",bucket_order=["a","b"],
        probabilities=[.4,.6],seed=19,shuffle_buffer_size=3,training=True)
    return BaseTrainer({"TRAINER":{"EXACT_REPLAY":True,"REPLAY_DATA_ID":"buckets-v1"},
        "OPTIMIZATION":{"NAME":"AdamW","LR":.01}},model=StochasticModel(),device="cpu",
        train_loader=DataLoader(dataset,batch_size=1,sampler=sampler))


def test_native_mixing_replays_across_variable_length_epochs(tmp_path):
    seed()
    continuous = mixed_trainer()
    continuous.train(max_steps=25)
    expected = continuous.model.weight.detach().clone()
    seed()
    interrupted = mixed_trainer()
    interrupted.train(max_steps=17)
    path = interrupted.save_checkpoint(tmp_path/"checkpoint.pt")
    resumed = mixed_trainer()
    resumed.load_checkpoint(path)
    resumed.train(max_steps=25)
    assert torch.equal(resumed.model.weight,expected)
    changed = mixed_trainer()
    changed.train_loader.sampler.probabilities = np.array([.5,.5])
    with pytest.raises(ValueError,match="replay.*settings|replay.*identity"):
        changed.load_checkpoint(path)
