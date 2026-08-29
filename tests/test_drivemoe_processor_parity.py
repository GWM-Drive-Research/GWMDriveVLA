from __future__ import annotations

import numpy as np
from pathlib import Path
import torch
import unittest

from cwmdrivevla.models.drivemoe.processor import DriveMoEProcessor
from cwmdrivevla.utils.config import load_config


def _statistics() -> dict[str, tuple[float, float]]:
    return {
        "speed": (0.0, 10.0),
        "acceleration": (-10.0, 10.0),
        "angular_velocity": (-1.0, 1.0),
        "theta": (-3.2, 3.2),
        "fur_x": (-10.0, 10.0),
        "fur_y": (-10.0, 10.0),
        "command_far_x": (0.0, 100.0),
        "command_far_y": (-10.0, 10.0),
    }


class DriveMoEProcessorParityTest(unittest.TestCase):
    def test_public_open_loop_config_uses_official_float32_precision(self) -> None:
        config_path = (
            Path(__file__).resolve().parents[1]
            / "cfgs"
            / "drivemoe"
            / "bench2drive_open_loop_eval.yaml"
        )
        trainer = load_config(config_path)["TRAINER"]

        self.assertFalse(trainer["AMP"])
        self.assertEqual(trainer["MODEL_DTYPE"], "float32")

    def test_images_use_official_augmentation_order_then_model_order(self) -> None:
        calls: list[str] = []

        def loader(path: str, size: tuple[int, int]) -> torch.Tensor:
            del size
            calls.append(path)
            return torch.full((2, 2, 3), len(calls), dtype=torch.uint8)

        processor = DriveMoEProcessor(
            {"STATISTICS": _statistics()},
            native_model=object(),
            model_processor=object(),
            image_loader=loader,
        )
        sample = {
            "sensors": {
                "images": {
                    "CAM_FRONT": ["00000.jpg", "00001.jpg"],
                    "CAM_FRONT_LEFT": "front_left.jpg",
                    "CAM_FRONT_RIGHT": "front_right.jpg",
                    "CAM_BACK": "back.jpg",
                    "CAM_BACK_LEFT": "back_left.jpg",
                    "CAM_BACK_RIGHT": "back_right.jpg",
                }
            }
        }

        images = processor._images(sample)

        self.assertEqual(
            calls,
            [
                "00001.jpg",
                "00000.jpg",
                "back.jpg",
                "front_left.jpg",
                "front_right.jpg",
                "back_left.jpg",
                "back_right.jpg",
            ],
        )
        self.assertEqual(images[:, 0, 0, 0].tolist(), [1, 2, 4, 5, 3, 6, 7])

    def test_state_preserves_official_per_timestep_navigation_history(self) -> None:
        processor = DriveMoEProcessor(
            {"STATISTICS": _statistics()},
            native_model=object(),
            model_processor=object(),
        )
        route = np.asarray(
            [[4.0, 0.1], [4.0, 0.1], [4.0, 0.1], [56.0, 0.4], [56.0, 0.4]],
            dtype=np.float32,
        )
        sample = {
            "ego": {
                "status": {
                    "speed": np.ones(5, dtype=np.float32),
                    "acceleration": np.zeros((5, 3), dtype=np.float32),
                    "angular_velocity": np.zeros((5, 3), dtype=np.float32),
                    "heading": np.zeros(5, dtype=np.float32),
                }
            },
            "navigation": {"route": route, "target_point": route[-1]},
        }

        state = processor._state(sample)
        expected_x = 2 * torch.as_tensor(route[:, 0]) / 100.0 - 1
        expected_y = torch.as_tensor(route[:, 1]) / 10.0

        torch.testing.assert_close(state[:, -2], expected_x)
        torch.testing.assert_close(state[:, -1], expected_y)

    def test_bfloat16_predictions_export_as_float32(self) -> None:
        from cwmdrivevla.models.drivemoe.drivemoe import DriveMoEModel

        model = DriveMoEModel(
            {
                "RUN": {"MODE": "inference"},
                "MODEL": {"NAME": "DriveMoE", "INTERVAL_SECONDS": 0.1},
            },
            native_model=torch.nn.Linear(1, 1),
            model_processor=object(),
            official_config={"stage": 2, "horizon_steps": 10, "cond_steps": 5},
            statistics=_statistics(),
        )
        actions = torch.zeros((1, 10, 2), dtype=torch.bfloat16)
        camera_logits = torch.tensor([[0.0, 1.0, 0.0]])
        scenario_logits = [torch.tensor([[0.0, 0.0, 1.0]])]

        records = model.get_predictions(
            (actions, camera_logits, scenario_logits), {}, {}
        )

        self.assertEqual(records[0]["action_prediction"]["action"].dtype, np.float32)
        self.assertEqual(records[0]["planning"]["trajectory"].dtype, np.float32)

    def test_from_model_reuses_wrapper_owned_native_processor_and_statistics(self) -> None:
        from cwmdrivevla.models.drivemoe.drivemoe import DriveMoEModel

        native = torch.nn.Linear(1, 1)
        model_processor = object()
        model = DriveMoEModel(
            {"MODEL": {"NAME": "DriveMoE"}},
            native_model=native,
            model_processor=model_processor,
            official_config={"stage": 1, "horizon_steps": 10, "cond_steps": 5},
            statistics=_statistics(),
        )

        processor = DriveMoEProcessor.from_model(model.config, model)

        self.assertIs(processor.native_model, native)
        self.assertIs(processor.model_processor, model_processor)
        self.assertEqual(processor.statistics, _statistics())


if __name__ == "__main__":
    unittest.main()
