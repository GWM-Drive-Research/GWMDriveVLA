"""Synthetic CPU fixtures only: protect causal inputs and the declared MTGS transfer."""
import dataclasses
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from gwmdrivevla.simulation.alpasim.contracts import CameraCalibration, CameraFrame
from gwmdrivevla.simulation.alpasim.policies.alpamayo2edge import (
    Alpamayo2EdgePolicy, build_edge_sample, observation_requirements, telephoto_crop,
)
from gwmdrivevla.simulation.alpasim.profiles import sampling_overrides


def fixture():
    now = 3_000_000
    requirements = observation_requirements()
    k = np.array([[90., 0., 50.], [0., 90., 30.], [0., 0., 1.]])
    rgb = np.indices((60, 100)).sum(axis=0).astype(np.uint8)
    ok, encoded = cv2.imencode('.jpg', np.repeat(rgb[:, :, None], 3, axis=2))
    assert ok
    calibration = {name: CameraCalibration(name, 'pinhole', k,
        {'radial': np.zeros(5), 'tangential': np.zeros(2), 'thin_prism': np.zeros(4)},
        np.eye(4), (60, 100)) for name in requirements['camera_order']}
    cameras = {name: tuple(CameraFrame(name, now+offset, encoded.tobytes())
        for offset in requirements['camera_history_offsets_us'][name]) for name in calibration}
    poses = np.repeat(np.eye(4)[None], 20, axis=0)
    poses[:, 0, 3] = 10 + np.arange(-19, 1) / 10
    return SimpleNamespace(time_now_us=now,
        ego_times_us=np.asarray(requirements['ego_history_offsets_us'])+now,
        ego_poses_to_local=poses, anchor_to_local=poses[-1], cameras=cameras,
        calibration=calibration, route_xyz_local=np.array([[11., 0., 0.], [40., 0., 0.]]))


class EdgeMTGSTest(unittest.TestCase):
    def test_real_history_transforms_to_current_rig(self):
        sample, audit = build_edge_sample(fixture())
        np.testing.assert_allclose(sample['ego_history_xyz'][0, :, 0].numpy(), np.arange(-19, 1)/10, atol=1e-6)
        np.testing.assert_allclose(sample['ego_history_rot'][0, -1].numpy(), np.eye(3))
        self.assertFalse(audit['ground_truth_trajectory_used'])

    def test_native_input_contract_and_telephoto_provenance(self):
        from alpamayo2_edge.sample import validate_sample
        sample, audit = build_edge_sample(fixture())
        validate_sample(sample)
        self.assertEqual(tuple(sample['image_frames'].shape), (22, 1, 3, 60, 100))
        tele = [row for row in audit['frames'] if row['edge_camera_id'] == 6]
        self.assertEqual(len(tele), 5)
        self.assertTrue(all(row['source_camera']=='CAM_FRONT' and row['operation']=='principal_point_crop_then_resize' for row in tele))
        self.assertFalse(audit['official_NuRec_reproduction'])

    def test_rejects_future_camera_even_inside_sync_tolerance(self):
        observation = fixture()
        frames = list(observation.cameras['CAM_FRONT'])
        frames[-1] = dataclasses.replace(frames[-1], timestamp_us=observation.time_now_us+1)
        observation.cameras['CAM_FRONT'] = tuple(frames)
        with self.assertRaisesRegex(ValueError, 'Future camera'):
            build_edge_sample(observation)

    def test_rejects_missing_history_instead_of_repeating_frames(self):
        observation = fixture()
        observation.cameras['CAM_FRONT_LEFT'] = observation.cameras['CAM_FRONT_LEFT'][1:]
        with self.assertRaisesRegex(ValueError, 'Missing real camera history'):
            build_edge_sample(observation)

    def test_rejects_wrong_ego_cadence(self):
        observation = fixture()
        observation.ego_times_us[0] -= 2000
        with self.assertRaisesRegex(ValueError, 'cadence'):
            build_edge_sample(observation)

    def test_telephoto_does_not_pad_an_unavailable_view(self):
        rgb = np.zeros((60, 100, 3), np.uint8)
        with self.assertRaisesRegex(ValueError, 'does not cover'):
            telephoto_crop(rgb, np.array([[1000.,0.,50.],[0.,1000.,30.],[0.,0.,1.]]))

    def test_telephoto_changes_view_with_documented_fov(self):
        image = np.repeat(np.arange(100, dtype=np.uint8)[None,:,None], 60, axis=0)
        image = np.repeat(image, 3, axis=2)
        out, audit = telephoto_crop(image, np.array([[90.,0.,50.],[0.,90.,30.],[0.,0.,1.]]))
        self.assertEqual(out.shape, image.shape)
        self.assertGreater(int(out[30,0,0]), int(image[30,0,0]))
        self.assertAlmostEqual(audit['actual_horizontal_fov_degrees'], 30, delta=.5)

    def test_native_forecast_is_not_padded_or_resampled(self):
        class Model:
            def __call__(self, batch):
                return [{'planning': {'coordinate_system':'x_forward_y_left_z_up',
                    'representation':'absolute','trajectory':np.zeros((64,3)).tolist(),'interval_seconds':.1}}]
        plan = Alpamayo2EdgePolicy(Model(), None, {}, 'a'*64).predict(fixture())
        self.assertEqual(plan.positions_xy.shape, (64,2))
        np.testing.assert_allclose(plan.sample_times_s, np.arange(1,65)/10)

    def test_existing_baseline_profiles_stay_unchanged(self):
        self.assertEqual(sampling_overrides('official-compatible'), [])
        self.assertEqual(sampling_overrides('unidrivevla-history-warmup-v1'),
            ['++runtime.simulation_config.force_gt_duration_us=2000000',
             '++runtime.simulation_config.skip_driver_during_force_gt=true'])

    def test_transfer_profile_records_real_ten_hz_inputs(self):
        overrides = sampling_overrides('alpamayo2edge-mtgs-transfer-v1')
        self.assertIn('++runtime.simulation_config.force_gt_duration_us=2000000', overrides)
        self.assertIn('++runtime.simulation_config.pose_reporting_interval_us=100000', overrides)
        camera_override = next(v for v in overrides if v.startswith('++runtime.simulation_config.cameras='))
        self.assertEqual(camera_override.count('frame_interval_us:100000'), 8)
        self.assertNotIn('frame_interval_us:500000', camera_override)


if __name__ == '__main__':
    unittest.main()
