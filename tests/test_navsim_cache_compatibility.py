from dataclasses import dataclass
from types import SimpleNamespace
import unittest

import numpy as np

from cwmdrivevla.evaluation.navsim.planning import OfficialNAVSIMScorer, _trajectory


class _Loader:
    def __init__(self, metric_cache):
        self.metric_cache = metric_cache

    def get_from_token(self, sample_id):
        return self.metric_cache


class _Trajectory:
    def __init__(self, poses):
        self.poses = poses


class _TrajectoryWithSampling:
    def __init__(self, poses, trajectory_sampling):
        self.poses = poses
        self.trajectory_sampling = trajectory_sampling


@dataclass
class _Score:
    score: float = 1.0


class NAVSIMCacheCompatibilityTest(unittest.TestCase):
    def test_autovla_official_ten_pose_trajectory_is_accepted(self):
        payload = {
            "trajectory": [[0.0, 0.0, 0.0]] * 10,
            "interval_seconds": 0.5,
            "coordinate_system": "x_forward_y_left_z_up",
            "representation": "absolute",
        }

        trajectory = _trajectory(payload, "sample")

        self.assertEqual(len(trajectory), 10)

    def test_scorer_preserves_autovla_five_second_sampling(self):
        metric_cache = SimpleNamespace(
            observation=SimpleNamespace(_global_to_local_idcs=list(range(50)))
        )
        captured = {}

        def score_fn(**kwargs):
            captured["trajectory"] = kwargs["model_trajectory"]
            return _Score()

        scorer = OfficialNAVSIMScorer("unused")
        scorer._runtime = (
            np,
            _TrajectoryWithSampling,
            _Loader(metric_cache),
            score_fn,
            object(),
            object(),
            SimpleNamespace(num_poses=40, interval_length=0.1),
        )

        scorer.score("sample", [[0.0, 0.0, 0.0]] * 10)

        sampling = captured["trajectory"].trajectory_sampling
        self.assertEqual(sampling.num_poses, 10)
        self.assertEqual(sampling.interval_length, 0.5)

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
