"""Released masks describe six futures, even when positions include time zero."""
import unittest
import numpy as np
from cwmdrivevla.datasets.nuscenes.readers.opendrivevla import OpenDriveVLAReader
from cwmdrivevla.datasets.errors import DatasetFormatError


class ReleasedMaskTests(unittest.TestCase):
    def parse(self, mask):
        reader = OpenDriveVLAReader.__new__(OpenDriveVLAReader)
        return reader._planning({'gt_ego_fut_trajs': np.arange(14).reshape(7, 2),
                                 'gt_ego_fut_masks': mask})

    def test_official_six_future_masks_do_not_drop_first_step(self):
        mask = [1, 0, 1, 1, 0, 0]
        result = self.parse(mask)
        np.testing.assert_array_equal(result['mask'], mask)
        np.testing.assert_array_equal(result['trajectory'], np.arange(14).reshape(7, 2)[1:7])

    def test_existing_time_zero_inclusive_format_still_slices_one_to_seven(self):
        mask = [0, 1, 0, 1, 0, 1, 1]
        np.testing.assert_array_equal(self.parse(mask)['mask'], mask[1:7])

    def test_singleton_batch_of_six_future_masks(self):
        np.testing.assert_array_equal(self.parse([[1, 1, 1, 0, 0, 0]])['mask'], [1, 1, 1, 0, 0, 0])

    def test_missing_mask_defaults_to_all_future_steps(self):
        np.testing.assert_array_equal(self.parse(None)['mask'], np.ones(6, dtype=bool))

    def test_short_mask_remains_an_error(self):
        with self.assertRaises(DatasetFormatError): self.parse([1] * 5)


if __name__ == '__main__': unittest.main()
