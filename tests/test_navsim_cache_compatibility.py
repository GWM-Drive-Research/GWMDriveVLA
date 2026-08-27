from dataclasses import dataclass
from types import SimpleNamespace
import unittest

import numpy as np

from cwmdrivevla.evaluation.navsim.planning import OfficialNAVSIMScorer


class _Loader:
    def __init__(self, metric_cache):
        self.metric_cache = metric_cache

    def get_from_token(self, sample_id):
        return self.metric_cache


class _Trajectory:
    def __init__(self, poses):
        self.poses = poses


@dataclass
class _Score:
    score: float = 1.0


class NAVSIMCacheCompatibilityTest(unittest.TestCase):
    def test_short_observation_cache_is_rejected_before_ttc_scoring(self):
        metric_cache = SimpleNamespace(
            observation=SimpleNamespace(_global_to_local_idcs=list(range(41)))
        )
        scorer = OfficialNAVSIMScorer("unused")
        scorer._runtime = (
            np,
            _Trajectory,
            _Loader(metric_cache),
            lambda **kwargs: _Score(),
            object(),
            object(),
            SimpleNamespace(num_poses=40, interval_length=0.1),
        )

        with self.assertRaisesRegex(
            ValueError,
            r"contains 41 time indices; official TTC scoring requires at least 50",
        ):
            scorer.score("sample", [[0.0, 0.0, 0.0]] * 8)


if __name__ == "__main__":
    unittest.main()
