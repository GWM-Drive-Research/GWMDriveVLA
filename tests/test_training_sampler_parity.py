"""Real loader regression tests for official prompt/temporal sampling contracts."""
import itertools
import json
from types import SimpleNamespace

import numpy as np
import pytest

from cwmdrivevla.datasets import build_dataloader
from cwmdrivevla.datasets.errors import DatasetConfigError
from cwmdrivevla.engine import unbatch_canonical
from cwmdrivevla.datasets.transforms.unidrivevla import OfficialUniDriveImageTransform

AUG = dict(H=900, W=1600, FINAL_DIM=[544, 960], RESIZE_LIM=[0.6, 0.6],
           BOT_PCT_LIM=[0, 0], ROT_LIM=[-5.4, 5.4], RAND_FLIP=True, ROT3D_RANGE=[0, 0])


def config(tmp_path, policy, *, groups=4, frames=6, batch_size=1, workers=0):
    path = tmp_path / "infos.json"
    path.write_text(json.dumps([
        dict(token=str(i), scene_token=f"s{i // frames}", timestamp=i,
             sweeps=[] if i % frames == 0 else [dict(token=str(i - 1))])
        for i in range(groups * frames)
    ]))
    return dict(DATA=dict(NAME="nuscenes", SOURCE=dict(TYPE="unidrive_info", ANN_FILE=str(path)),
                          INPUTS=[], TASKS={}),
                DATALOADER=dict(TRAIN_SAMPLER=policy, SHUFFLE=True, BATCH_SIZE=batch_size,
                                NUM_WORKERS=workers, SAMPLER_SEED=0, SEQUENCES_SPLIT_NUM=2,
                                DATA_AUG_CONF=AUG))


def loader(cfg, rank=0, world_size=2, training=True):
    return build_dataloader(cfg, distributed=SimpleNamespace(enabled=True, rank=rank, world_size=world_size),
                            training=training)


def ids(batch):
    return [int(v) for v in batch["meta"]["sample_id"]]


def test_grpo_ranks_receive_full_identical_prompt_order_and_epoch_shuffle(tmp_path):
    cfg = config(tmp_path, "same_prompt", groups=2)
    loaders = [loader(cfg, rank) for rank in range(2)]
    orders = [[i for batch in value for i in ids(batch)] for value in loaders]
    assert orders == [[8, 0, 5, 9, 7, 4, 2, 10, 3, 1, 11, 6]] * 2
    for value in loaders:
        value.sampler.set_epoch(1)
    changed = [[i for batch in value for i in ids(batch)] for value in loaders]
    assert changed[0] == changed[1] and changed[0] != orders[0]


def test_temporal_slots_follow_whole_split_groups_across_ranks(tmp_path):
    cfg = config(tmp_path, "group_in_batch", batch_size=2)
    ranks = [list(itertools.islice(loader(cfg, rank), 3)) for rank in range(2)]
    # torch seed=0 permutation of 8 groups is [4,0,7,3,2,5,1,6].
    assert [ids(batch) for batch in ranks[0]] == [[12, 0], [13, 1], [14, 2]]
    assert [ids(batch) for batch in ranks[1]] == [[21, 9], [22, 10], [23, 11]]
    for batches in ranks:
        samples = [unbatch_canonical(batch) for batch in batches]
        for slot in range(2):
            assert samples[0][slot]["meta"]["aug_config"] == samples[1][slot]["meta"]["aug_config"]
            assert samples[0][slot]["meta"]["aug_config"] == samples[2][slot]["meta"]["aug_config"]
    assert len(list(itertools.islice(loader(cfg), 30))) == 30


def test_temporal_augmentation_survives_workers_and_is_consumed_by_transform(tmp_path):
    cfg = config(tmp_path, "group_in_batch", workers=2)
    batches = list(itertools.islice(loader(cfg, world_size=1), 3))
    samples = [unbatch_canonical(batch)[0] for batch in batches]
    seen = []
    def resize(raw):
        seen.append(raw["aug_config"])
        return raw
    transform = OfficialUniDriveImageTransform(loader=lambda x: x, resize=resize,
        photometric=None, data_aug_conf={k if k in {"H", "W"} else k.lower(): v for k, v in AUG.items()})
    for sample in samples:
        sample["sensors"].update(images={"cam": np.zeros((2, 3, 3))}, projection={"cam": np.eye(4)})
        transform(sample, training=True)
    assert seen[0] == seen[1] == seen[2]
    assert seen[0] == samples[0]["meta"]["aug_config"]


def test_temporal_groups_honor_subset_without_materializing_samples(tmp_path, monkeypatch):
    from cwmdrivevla.datasets.nuscenes.readers.info import NuScenesInfoReader
    cfg = config(tmp_path, "group_in_batch")
    cfg["DATALOADER"]["MAX_SAMPLES"] = 6
    monkeypatch.setattr(NuScenesInfoReader, "get", lambda *args: pytest.fail("metadata discovery decoded samples"))
    value = loader(cfg)
    first = next(iter(value.batch_sampler))
    assert all(0 <= item["idx"] < 6 for item in first)


def test_temporal_fails_for_insufficient_groups(tmp_path):
    cfg = config(tmp_path, "group_in_batch", groups=1, batch_size=2)
    with pytest.raises(DatasetConfigError, match="groups"):
        loader(cfg)


def test_eval_ignores_training_sampler_and_does_not_repeat_prompts(tmp_path):
    cfg = config(tmp_path, "same_prompt", groups=2)
    orders = [[i for batch in loader(cfg, rank, training=False) for i in ids(batch)] for rank in range(2)]
    assert set(orders[0]).isdisjoint(orders[1])
    assert sorted(orders[0] + orders[1]) == list(range(12))


@pytest.mark.parametrize("workers", [0, 2])
def test_subset_with_transform_preserves_original_split_boundaries(tmp_path, workers):
    cfg = config(tmp_path, "group_in_batch", groups=1, workers=workers)
    cfg["DATA"]["TRANSFORMS"] = {"TRAIN": ["identity"]}
    cfg["DATALOADER"]["MAX_SAMPLES"] = 4
    value = loader(cfg, world_size=1)
    assert [ids(batch) for batch in itertools.islice(value, 4)] == [[0], [1], [2], [3]]


def test_stream_continues_across_iterators_and_set_epoch(tmp_path):
    cfg = config(tmp_path, "group_in_batch")
    value = loader(cfg, world_size=1)
    assert ids(next(iter(value))) == [12]
    value.batch_sampler.set_epoch(3)
    assert ids(next(iter(value))) == [13]
    assert ids(next(iter(value))) == [14]


def test_geometric_rng_uses_official_common_seed_not_rank_offset(tmp_path):
    cfg = config(tmp_path, "group_in_batch", batch_size=2)
    first = [unbatch_canonical(next(iter(loader(cfg, rank)))) for rank in (0, 1)]
    # Official tools/train.py set_random_seed(seed) is not rank-offset. With
    # equally long sequences, each rank's same-position slot draws the same aug.
    for slot in (0, 1):
        assert first[0][slot]["meta"]["aug_config"] == first[1][slot]["meta"]["aug_config"]


def test_bench2drive_uses_folder_boundaries_without_loading_sensors(tmp_path):
    cfg = config(tmp_path, "group_in_batch", groups=1)
    cfg["DATA"]["NAME"] = "bench2drive"
    path = tmp_path / "b2d.json"
    path.write_text(json.dumps([dict(folder=f"route{i // 6}", frame_idx=i % 6) for i in range(12)]))
    cfg["DATA"]["SOURCE"]["ANN_FILE"] = str(path)
    value = loader(cfg, world_size=1)
    batches = list(itertools.islice(value, 3))
    assert [b["meta"]["sample_id"] for b in batches] == [["route0:00000"], ["route0:00001"], ["route0:00002"]]


def test_ordinary_bench2drive_reader_retains_default_folder_support(tmp_path):
    cfg = config(tmp_path, "distributed", groups=1)
    cfg["DATA"]["NAME"] = "bench2drive"
    path = tmp_path / "b2d.json"
    path.write_text(json.dumps([dict(frame_idx=0)]))
    cfg["DATA"]["SOURCE"]["ANN_FILE"] = str(path)
    assert next(iter(loader(cfg, world_size=1)))["meta"]["sample_id"] == ["route:00000"]


@pytest.mark.parametrize("policy", ["same_prompt", "group_in_batch", "distributed"])
@pytest.mark.parametrize("explicit", [None, 0])
def test_integrated_run_seed_preserves_explicit_sampler_seed(tmp_path, policy, explicit):
    from cwmdrivevla.utils.randomness import seed_runtime

    cfg = config(tmp_path, policy)
    cfg["RUN"] = {"SEED": 17}
    if explicit is None:
        cfg["DATALOADER"].pop("SAMPLER_SEED")
    else:
        cfg["DATALOADER"]["SAMPLER_SEED"] = explicit
    expected = 17 if explicit is None else explicit
    for rank in (0, 1):
        value = loader(cfg, rank)
        sampler = value.batch_sampler if policy == "group_in_batch" else value.sampler
        assert sampler.seed == expected
        assert value.generator.initial_seed() == 17 + rank
        report = seed_runtime(cfg, rank=rank, world_size=2)
        assert report["distributed_sampler_seed"] == expected
