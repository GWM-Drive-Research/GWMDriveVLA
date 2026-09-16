"""Real model-boundary, random-stream, and released empty-frame regressions."""
import random
import unittest
from unittest.mock import patch
import numpy as np
import torch

from cwmdrivevla.engine import BaseTrainer
from cwmdrivevla.models.unidrivevla.trainer import UniDriveVLATrainer
from cwmdrivevla.models.unidrivevla.unidrivevla import UniDriveVLAModel
from cwmdrivevla.datasets.nuscenes.readers._shared import _info_motion_evaluation
from cwmdrivevla.datasets.errors import DatasetFormatError


class EvaluationRegressions(unittest.TestCase):
    def model(self, flavor='nuscenes'):
        return UniDriveVLAModel(
            {'MODEL': {'NAME': 'UniDriveVLA'}, 'RUN': {'MODE': 'eval'},
             'DATA': {'TASKS': {'PLANNING': {}}}},
            native_model=torch.nn.Linear(1, 1), official_config={},
            native_transform=None, configured_num_gpus=None,
            runtime_num_gpus=1, flavor=flavor)

    def test_nuscenes_native_right_forward_is_actually_converted(self):
        result = {}
        self.model().output_adapter._planning({'final_planning': [[2., 10.]]}, result)
        np.testing.assert_array_equal(result['planning']['trajectory'], [[10., -2.]])
        self.assertEqual(result['planning']['coordinate_system'], 'x_forward_y_left_z_up')

    def test_bench2drive_existing_canonical_contract_is_unchanged(self):
        result = {}
        self.model('bench2drive').output_adapter._planning({'final_planning': [[10., -2.]]}, result)
        np.testing.assert_array_equal(result['planning']['trajectory'], [[10., -2.]])

    def test_configured_seed_repeats_all_native_nuscenes_random_streams(self):
        def draws(self, **kwargs): return random.random(), np.random.rand(3), torch.rand(3)
        trainer = UniDriveVLATrainer.__new__(UniDriveVLATrainer)
        trainer.model_config = {'INFERENCE_SEED': 42}
        with patch.object(BaseTrainer, '_prediction_pass', draws):
            a = trainer._prediction_pass(collect_ground_truth=False)
            b = trainer._prediction_pass(collect_ground_truth=False)
        self.assertEqual(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        torch.testing.assert_close(a[2], b[2], atol=0, rtol=0)

    def test_unconfigured_seed_is_not_reset(self):
        trainer = UniDriveVLATrainer.__new__(UniDriveVLATrainer)
        trainer.model_config = {}
        with patch.object(BaseTrainer, '_prediction_pass', lambda self, **kw: torch.rand(3)):
            a = trainer._prediction_pass(collect_ground_truth=False)
            b = trainer._prediction_pass(collect_ground_truth=False)
        self.assertFalse(torch.equal(a, b))

    def raw(self, count):
        return {'gt_boxes': np.zeros((count, 7)), 'gt_names': np.array(['car'] * count),
                'gt_velocity': np.zeros((count, 2)),
                'gt_agent_fut_trajs': np.zeros((count, 12)),
                'gt_agent_fut_masks': np.ones((count, 6))}

    def test_zero_objects_preserves_released_six_step_shape(self):
        result = _info_motion_evaluation(self.raw(0), np.ones(0, dtype=bool))
        self.assertEqual(result['labels'], [])

    def test_all_objects_filtered_preserves_six_step_shape(self):
        result = _info_motion_evaluation(self.raw(1), np.zeros(1, dtype=bool))
        self.assertEqual(result['labels'], [])

    def test_malformed_nonempty_masks_are_still_rejected(self):
        raw = self.raw(1)
        raw['gt_agent_fut_trajs'] = np.zeros((1, 6, 2))
        raw['gt_agent_fut_masks'] = np.ones((1, 5))
        with self.assertRaises(DatasetFormatError):
            _info_motion_evaluation(raw, np.ones(1, dtype=bool))


if __name__ == '__main__': unittest.main()
