import unittest

import torch

from cwmdrivevla.models.opendrivevla.trainer import (
    OpenDriveVLATrainer,
    _vision_tower_test_mode,
)


class OpenDriveVLATrainerModeTest(unittest.TestCase):
    def test_inference_uses_official_vision_test_path(self):
        self.assertTrue(_vision_tower_test_mode({"RUN": {"MODE": "inference"}}))
        self.assertTrue(_vision_tower_test_mode({"RUN": {"MODE": "evaluation"}}))

    def test_training_keeps_official_vision_train_path(self):
        self.assertFalse(_vision_tower_test_mode({"RUN": {"MODE": "train"}}))
        self.assertFalse(_vision_tower_test_mode({}))

    def test_inference_enables_the_official_cuda_backend_settings(self):
        original = (
            torch.backends.cudnn.benchmark,
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        )
        try:
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            OpenDriveVLATrainer(
                {
                    "RUN": {"MODE": "inference"},
                    "MODEL": {"NAME": "OpenDriveVLA"},
                    "TRAINER": {"AMP": False},
                },
                model=torch.nn.Linear(1, 1),
                tokenizer=object(),
                processor=object(),
                device="cpu",
            )
            self.assertTrue(torch.backends.cudnn.benchmark)
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
            self.assertTrue(torch.backends.cudnn.allow_tf32)
        finally:
            torch.backends.cudnn.benchmark = original[0]
            torch.backends.cuda.matmul.allow_tf32 = original[1]
            torch.backends.cudnn.allow_tf32 = original[2]


if __name__ == "__main__":
    unittest.main()
