import unittest

from cwmdrivevla.models.opendrivevla.trainer import _vision_tower_test_mode


class OpenDriveVLATrainerModeTest(unittest.TestCase):
    def test_inference_uses_official_vision_test_path(self):
        self.assertTrue(_vision_tower_test_mode({"RUN": {"MODE": "inference"}}))
        self.assertTrue(_vision_tower_test_mode({"RUN": {"MODE": "evaluation"}}))

    def test_training_keeps_official_vision_train_path(self):
        self.assertFalse(_vision_tower_test_mode({"RUN": {"MODE": "train"}}))
        self.assertFalse(_vision_tower_test_mode({}))


if __name__ == "__main__":
    unittest.main()
