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


class DataloaderMaxSamplesTest(unittest.TestCase):
    def test_limits_dataset_and_preserves_expected_sample_ids(self):
        with patch.dict(DATASETS, {"limited": _Dataset}):
            loader = build_dataloader(
                {
                    "DATASET": "LimitedDataset",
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


if __name__ == "__main__":
    unittest.main()
