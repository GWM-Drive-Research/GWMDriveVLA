"""Catch losing the configured seed at the prediction-loop boundary."""
import unittest
from unittest.mock import patch
import torch
import pytest

from cwmdrivevla.engine import Trainer
from cwmdrivevla.models.drivemoe.trainer import DriveMoETrainer


def test_configured_seed_repeats_torch_and_tensorflow_draws():
    tf = pytest.importorskip("tensorflow", reason="DriveMoE real-RNG integration requires TensorFlow")

    def draws(self, *, collect_ground_truth):
        return torch.rand(5), tf.random.uniform([5]).numpy()

    # Replace only the heavy model/data loop; use real Torch/TF RNGs and the
    # actual DriveMoE loop boundary, which is the reproducibility contract.
    trainer = DriveMoETrainer.__new__(DriveMoETrainer)
    trainer.model_config = {'INFERENCE_SEED': 42}
    with patch.object(Trainer, '_prediction_pass', draws):
        a, b = trainer._prediction_pass(collect_ground_truth=False)
        torch.rand(123)
        tf.random.uniform([123])
        c, d = trainer._prediction_pass(collect_ground_truth=False)
    torch.testing.assert_close(a, c, atol=0, rtol=0)
    assert (b == d).all()


def test_unconfigured_seed_does_not_restart_random_stream():
    trainer = DriveMoETrainer.__new__(DriveMoETrainer)
    trainer.model_config = {}
    with patch.object(Trainer, '_prediction_pass', lambda self, **kwargs: torch.rand(5)):
        a = trainer._prediction_pass(collect_ground_truth=False)
        b = trainer._prediction_pass(collect_ground_truth=False)
    assert not torch.equal(a, b)


if __name__ == '__main__':
    suite = unittest.TestSuite(unittest.FunctionTestCase(f) for f in [
        test_configured_seed_repeats_torch_and_tensorflow_draws,
        test_unconfigured_seed_does_not_restart_random_stream])
    raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
