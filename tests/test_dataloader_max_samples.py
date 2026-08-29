import unittest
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


if __name__ == "__main__":
    unittest.main()
