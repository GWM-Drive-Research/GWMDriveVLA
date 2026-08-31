import unittest
from types import SimpleNamespace
from unittest.mock import patch

from cwmdrivevla.datasets import DATASETS, build_dataloader


class _Dataset:
    sample_ids = ("a", "b", "c")

    def __init__(self, config):
        self.config = config

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, index):
        return self.sample_ids[index]


class _TemporalDataset(_Dataset):
    sample_ids = ("a0", "a1", "b0", "b1", "c0")
    scene_ids = ("scene-a", "scene-a", "scene-b", "scene-b", "scene-c")


class _MeasuredTemporalDataset(_Dataset):
    sample_ids = tuple(f"sample-{index:03d}" for index in range(100))
    scene_ids = (
        ("scene-39",) * 39
        + ("scene-40",) * 40
        + ("scene-21",) * 21
    )


class DataloaderMaxSamplesTest(unittest.TestCase):
    def test_limits_dataset_and_preserves_expected_sample_ids(self):
        with patch.dict(DATASETS, {"limited": _Dataset}):
            loader = build_dataloader(
                {
                    "DATA": {"NAME": "LimitedDataset"},
                    "DATALOADER": {"MAX_SAMPLES": 2, "NUM_WORKERS": 0},
                }
            )

        self.assertEqual(len(loader.dataset), 2)
        self.assertEqual(loader.dataset.sample_ids, ("a", "b"))

    def test_rejects_non_positive_limit(self):
        with patch.dict(DATASETS, {"limited": _Dataset}):
            with self.assertRaisesRegex(ValueError, "MAX_SAMPLES"):
                build_dataloader(
                    {
                        "DATASET": "LimitedDataset",
                        "DATALOADER": {"MAX_SAMPLES": 0},
                    }
                )

    def test_scene_contiguous_eval_sampler_keeps_each_scene_on_one_rank(self):
        config = {
            "DATASET": "TemporalDataset",
            "DATALOADER": {
                "EVAL_SAMPLER": "scene_contiguous",
                "MAX_SAMPLES": 4,
                "NUM_WORKERS": 0,
            },
        }
        with patch.dict(DATASETS, {"temporal": _TemporalDataset}):
            rank_zero = build_dataloader(
                config,
                distributed=SimpleNamespace(enabled=True, rank=0, world_size=2),
            )
            rank_one = build_dataloader(
                config,
                distributed=SimpleNamespace(enabled=True, rank=1, world_size=2),
            )

        self.assertEqual(list(rank_zero.sampler), [0, 1])
        self.assertEqual(list(rank_one.sampler), [2, 3])

    def test_measured_three_scene_oracle_has_exact_39_61_two_rank_partition(self):
        config = {
            "DATASET": "MeasuredTemporalDataset",
            "DATALOADER": {
                "EVAL_SAMPLER": "scene_contiguous",
                "MAX_SAMPLES": 100,
                "NUM_WORKERS": 0,
            },
        }
        with patch.dict(DATASETS, {"measuredtemporal": _MeasuredTemporalDataset}):
            rank_zero = build_dataloader(
                config,
                distributed=SimpleNamespace(enabled=True, rank=0, world_size=2),
            )
            rank_one = build_dataloader(
                config,
                distributed=SimpleNamespace(enabled=True, rank=1, world_size=2),
            )

        zero = list(rank_zero.sampler)
        one = list(rank_one.sampler)
        self.assertEqual((len(zero), len(one)), (39, 61))
        self.assertEqual(zero, list(range(39)))
        self.assertEqual(one, list(range(39, 100)))
        self.assertFalse(set(zero) & set(one))
        self.assertEqual(zero + one, list(range(100)))
        self.assertEqual(
            [rank_zero.dataset.sample_ids[index] for index in zero]
            + [rank_one.dataset.sample_ids[index] for index in one],
            list(_MeasuredTemporalDataset.sample_ids),
        )


if __name__ == "__main__":
    unittest.main()
