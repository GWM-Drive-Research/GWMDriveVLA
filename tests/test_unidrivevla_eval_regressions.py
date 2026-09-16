"""Real model-boundary, random-stream, and released empty-frame regressions."""
import random
import unittest
from unittest.mock import patch
import numpy as np
import torch
import pytest

from cwmdrivevla.engine import BaseTrainer
from cwmdrivevla.models.unidrivevla.trainer import UniDriveVLATrainer
from cwmdrivevla.models.unidrivevla.unidrivevla import UniDriveVLAModel
from cwmdrivevla.datasets.nuscenes.readers._shared import _info_motion_evaluation
from cwmdrivevla.datasets.errors import DatasetFormatError
from cwmdrivevla.evaluation.contracts import EvaluationKey
from cwmdrivevla.evaluation.ground_truth import DatasetGroundTruthProvider
from cwmdrivevla.evaluation.nuscenes.planning import NuScenesPlanningEvaluator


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


@pytest.mark.parametrize('protocol, obstacle_row', [('uniad', 119), ('stp3', 80)])
@pytest.mark.parametrize('gt_frame, gt_point', [
    ('x_right_y_forward', [-1., 6.]),
    ('x_forward_y_left_z_up', [6., 1.]),
])
def test_native_planning_to_metrics_converts_once(protocol, obstacle_row, gt_frame, gt_point):
    # Official nuScenes converter/head: +x right, +y forward, absolute points.
    # Right=2, forward=10 must become forward=10, left=-2. The independent
    # GT is left=1, forward=6: the displacement is (4, -3), so L2 must be 5.
    model = EvaluationRegressions().model('nuscenes')
    native = np.repeat([[2., 10.]], 6, axis=0).astype(np.float32)
    prediction = {}
    model.output_adapter._planning({'final_planning': native}, prediction)
    np.testing.assert_array_equal(prediction['planning']['trajectory'], [[10., -2.]] * 6)
    np.testing.assert_array_equal(native, [[2., 10.]] * 6)

    # Raw asset pixels: after each protocol's occupancy flip the obstacle is
    # at [119, 95], i.e. forward=10, left=-2 on the 0.5m/200px grid. It is
    # away from the GT footprint. A mirrored/sign-swapped trajectory misses it.
    occupancy = np.zeros((6, 200, 200), dtype=bool)
    occupancy[:, obstacle_row, 104] = True
    truth = DatasetGroundTruthProvider([{
        'meta': {'sample_id': 'asymmetric'},
        'targets': {'planning': {
            'trajectory': np.repeat([gt_point], 6, axis=0),
            'coordinate_system': gt_frame,
            'representation': 'absolute', 'interval_seconds': 0.5,
            'mask': np.ones((6, 2)), 'occupancy': {protocol: occupancy},
        }},
    }])
    evaluator = NuScenesPlanningEvaluator(
        EvaluationKey('nuscenes', 'planning', protocol, 'v1'), ground_truth=truth)
    metrics = evaluator.evaluate([{'sample_id': 'asymmetric', 'predictions': prediction}])
    for horizon in ('1s', '2s', '3s', 'avg'):
        assert metrics[f'l2_{horizon}'] == pytest.approx(5.)
        assert metrics[f'point_collision_{horizon}_pct'] == pytest.approx(100.)
        assert metrics[f'box_collision_{horizon}_pct'] == pytest.approx(100.)


if __name__ == '__main__': unittest.main()
