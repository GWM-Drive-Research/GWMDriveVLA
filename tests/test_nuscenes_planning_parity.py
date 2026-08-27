import unittest
from unittest.mock import patch

import numpy as np

from cwmdrivevla.evaluation.nuscenes import planning


class NuScenesPlanningParityTest(unittest.TestCase):
    def test_collision_uses_forward_row_and_left_column_after_asset_flip(self):
        prediction = np.repeat([[10.0, 2.0]], 6, axis=0)
        target = np.zeros((6, 2), dtype=np.float64)
        occupancy = np.zeros((6, 200, 200), dtype=bool)
        occupancy[:, 119, 103] = True

        with patch.object(
            planning,
            "_vehicle_footprint_offsets",
            return_value=np.array([[99.5, 99.5]], dtype=np.float64),
        ):
            point, box = planning.collision_steps(prediction, target, occupancy)

        np.testing.assert_array_equal(point, np.ones(6))
        np.testing.assert_array_equal(box, np.ones(6))


if __name__ == "__main__":
    unittest.main()
