from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cwmdrivevla.datasets import canonical_collate
from cwmdrivevla.datasets.navsim import NAVSIMDataset
from cwmdrivevla.models.autovla.processor import AutoVLAProcessor


def _record(dataset_name: str) -> dict[str, object]:
    return {
        "token": f"{dataset_name}-sample",
        "dataset_name": dataset_name,
        "front_camera_paths": [f"front-{index}.jpg" for index in range(4)],
        "front_left_camera_paths": [
            f"front-left-{index}.jpg" for index in range(4)
        ],
        "left_camera_paths": [f"side-left-{index}.jpg" for index in range(4)],
        "front_right_camera_paths": [
            f"front-right-{index}.jpg" for index in range(4)
        ],
        "right_camera_paths": [f"side-right-{index}.jpg" for index in range(4)],
        "velocity": [3.0, 4.0],
        "acceleration": [0.0, 1.0],
        "instruction": "keep forward",
    }


def _model_features(record: dict[str, object]) -> dict[str, object]:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "sample.json"
        path.write_text(json.dumps(record), encoding="utf-8")
        dataset = NAVSIMDataset(
            {
                "SPLIT": "navtest",
                "SOURCE": {"TYPE": "autovla_json", "PATH": str(path)},
                "INPUTS": ["images", "ego_status", "navigation_command"],
            }
        )
        batch = canonical_collate([dataset[0]])
        native = AutoVLAProcessor({}).prepare(batch, training=False)
        return native["input_features"][0]


class AutoVLANAVSIMCameraParityTest(unittest.TestCase):
    def test_nuplan_json_uses_official_side_cameras_for_autovla(self) -> None:
        features = _model_features(_record("nuplan"))

        self.assertEqual(
            features["images"]["front_left_camera"],
            [f"side-left-{index}.jpg" for index in range(4)],
        )
        self.assertEqual(
            features["images"]["front_right_camera"],
            [f"side-right-{index}.jpg" for index in range(4)],
        )

    def test_non_nuplan_json_preserves_front_diagonal_cameras(self) -> None:
        features = _model_features(_record("nuscenes"))

        self.assertEqual(
            features["images"]["front_left_camera"],
            [f"front-left-{index}.jpg" for index in range(4)],
        )
        self.assertEqual(
            features["images"]["front_right_camera"],
            [f"front-right-{index}.jpg" for index in range(4)],
        )


if __name__ == "__main__":
    unittest.main()
