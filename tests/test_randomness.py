import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import cwmdrivevla.datasets as datasets
from cwmdrivevla.engine.manifest import build_run_manifest
from cwmdrivevla.utils.config import ConfigError
from cwmdrivevla.utils.randomness import experiment_seed, rank_seed, seed_runtime, seed_worker


@pytest.fixture(autouse=True)
def restore_rng_state():
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    yield
    random.setstate(states[0])
    np.random.set_state(states[1])
    torch.set_rng_state(states[2])


def draws():
    return random.random(), float(np.random.random()), float(torch.rand(()))


@pytest.mark.parametrize("value", [-1, 2**32, True, "42", 1.5, [], {}])
def test_seed_rejects_invalid_values(value):
    with pytest.raises(ConfigError, match="RUN.SEED"):
        experiment_seed({"RUN": {"SEED": value}})


def test_seed_zero_lowercase_and_null():
    assert experiment_seed({"run": {"seed": 0}}) == 0
    assert experiment_seed({"RUN": {"SEED": None}}) is None
    with pytest.raises(ConfigError, match="RUN must"):
        experiment_seed({"RUN": []})


def test_unconfigured_seed_does_not_change_rng_state():
    seed_runtime({"RUN": {"SEED": 19}})
    expected = draws()
    seed_runtime({"RUN": {"SEED": 19}})
    assert seed_runtime({})["applied"] is False
    assert draws() == expected


def test_process_seeds_are_repeatable_and_rank_specific():
    config = {"RUN": {"SEED": 7}}
    policy = seed_runtime(config, rank=0, world_size=2)
    first = draws()
    assert seed_runtime(config, rank=0, world_size=2) == policy
    assert draws() == first
    other = seed_runtime(config, rank=1, world_size=2)
    assert other["effective_seed"] == 8
    assert other["distributed_sampler_seed"] == 7
    assert draws() != first
    assert policy["sample_id_invariant"] is False
    assert policy["exact_resume_supported"] is False
    json.dumps(policy)


@pytest.mark.parametrize("rank,world_size", [(-1, 2), (True, 2), (2, 2), (0, 0), (0, True)])
def test_invalid_distributed_seed_context(rank, world_size):
    with pytest.raises(ConfigError):
        seed_runtime({"RUN": {"SEED": 1}}, rank=rank, world_size=world_size)


def test_rank_seed_wraps_at_numpy_limit():
    assert rank_seed(2**32 - 1, 1) == 0


def test_worker_uses_pytorch_worker_seed(monkeypatch):
    monkeypatch.setattr(torch, "initial_seed", lambda: 2**32 + 11)
    seed_worker(0)
    observed = random.random(), float(np.random.random())
    random.seed(11)
    np.random.seed(11)
    assert observed == (random.random(), float(np.random.random()))


class RandomDataset:
    def __len__(self):
        return 12

    def __getitem__(self, index):
        return {"index": index, "draws": np.array(draws())}


def loader_config(seed=42, workers=0):
    return {
        "RUN": {"SEED": seed},
        "DATA": {"NAME": "unused"},
        "DATALOADER": {"SHUFFLE": True, "BATCH_SIZE": 3, "NUM_WORKERS": workers},
    }


@pytest.fixture
def fake_dataset(monkeypatch):
    monkeypatch.setattr(datasets, "build_dataset", lambda _config: RandomDataset())


def test_unconfigured_loader_retains_legacy_randomness(fake_dataset):
    loader = datasets.build_dataloader(loader_config(None))
    assert loader.generator is None
    assert loader.worker_init_fn is None


def test_shuffle_generator_is_independent_of_model_rng_draws(fake_dataset):
    first = datasets.build_dataloader(loader_config(31))
    torch.rand(1000)
    second = datasets.build_dataloader(loader_config(31))
    order = list(first.sampler)
    assert order == list(second.sampler)
    third = datasets.build_dataloader(loader_config(32))
    assert order != list(third.sampler)


def test_distributed_sampler_shares_base_seed_and_disjoint_shards(fake_dataset):
    loaders = [
        datasets.build_dataloader(
            loader_config(13),
            training=True,
            distributed=SimpleNamespace(enabled=True, rank=rank, world_size=2),
        )
        for rank in range(2)
    ]
    for rank, loader in enumerate(loaders):
        assert loader.sampler.seed == 13
        assert loader.generator.initial_seed() == 13 + rank
        loader.sampler.set_epoch(3)
    parts = [list(loader.sampler) for loader in loaders]
    assert not set(parts[0]) & set(parts[1])
    assert sorted(parts[0] + parts[1]) == list(range(12))
    for loader in loaders:
        loader.sampler.set_epoch(4)
    assert [list(loader.sampler) for loader in loaders] != parts


def test_seed_does_not_change_eval_partition(fake_dataset):
    loader = datasets.build_dataloader(
        loader_config(99),
        training=False,
        distributed=SimpleNamespace(enabled=True, rank=1, world_size=2),
    )
    assert list(loader.sampler) == [1, 3, 5, 7, 9, 11]


def test_single_process_training_honors_sampler_override_without_changing_workers(fake_dataset):
    orders = []
    for seed in (0, 9):
        config = loader_config(17)
        config["DATALOADER"]["SAMPLER_SEED"] = seed
        loader = datasets.build_dataloader(config, training=True)
        order = list(loader.sampler)
        expected = torch.randperm(12, generator=torch.Generator().manual_seed(seed)).tolist()
        assert order == expected
        assert loader.generator.initial_seed() == 17
        assert seed_runtime(config)["distributed_sampler_seed"] == seed
        orders.append(order)
    assert orders[0] != orders[1]


def test_worker_outputs_repeat_across_fresh_loaders(fake_dataset):
    first = list(datasets.build_dataloader(loader_config(41, workers=2)))
    draws()
    second = list(datasets.build_dataloader(loader_config(41, workers=2)))
    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left["index"], right["index"])
        np.testing.assert_array_equal(left["draws"], right["draws"])
    assert len(np.unique(np.concatenate([batch["draws"] for batch in first]), axis=0)) == 12


def test_manifest_does_not_infer_seed_application_from_config(monkeypatch):
    import cwmdrivevla.engine.manifest as manifests

    monkeypatch.setattr(manifests, "_environment", lambda: {})
    monkeypatch.setattr(manifests, "_git_source", lambda: {})
    config = {"RUN": {"SEED": 42}}
    assert build_run_manifest(config)["reproducibility"]["applied"] is False
    policy = seed_runtime(config)
    assert build_run_manifest(config, reproducibility=policy)["reproducibility"] == policy
