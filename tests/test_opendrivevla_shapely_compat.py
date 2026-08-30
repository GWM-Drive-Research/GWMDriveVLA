from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

try:
    from shapely.geometry import LineString, MultiLineString
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(
        "OpenDriveVLA Shapely compatibility requires the optional map stack"
    ) from exc


ROOT = Path(__file__).resolve().parents[1]
OPENDRIVE_DATASETS = (
    ROOT
    / "cwmdrivevla"
    / "models"
    / "opendrivevla"
    / "projects"
    / "mmdet3d_plugin"
    / "datasets"
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OpenDriveVLAShapelyCompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            cls.rasterize = _load_module(
                "opendrivevla_rasterize_test",
                OPENDRIVE_DATASETS / "data_utils" / "rasterize.py",
            )
            with patch("matplotlib.pyplot.style.use"):
                cls.map_api = _load_module(
                    "opendrivevla_map_api_test",
                    OPENDRIVE_DATASETS / "eval_utils" / "map_api.py",
                )
        except ModuleNotFoundError as exc:
            raise unittest.SkipTest(
                "OpenDriveVLA Shapely compatibility requires the optional map stack"
            ) from exc

    def test_eval_map_mask_accepts_shapely_2_multilinestring(self) -> None:
        geometry = MultiLineString(
            [[(1.0, 1.0), (8.0, 1.0)], [(1.0, 8.0), (8.0, 8.0)]]
        )
        mask = np.zeros((10, 10), dtype=np.uint8)

        result = self.map_api.NuScenesMapExplorer.mask_for_lines(geometry, mask)

        self.assertGreater(int(result.sum()), 0)

    def test_vector_map_rasterizer_accepts_multiline_intersection(self) -> None:
        crossing_line = LineString(
            [(-2.0, -0.5), (2.0, -0.5), (2.0, 0.5), (-2.0, 0.5)]
        )

        mask, next_index = self.rasterize.line_geom_to_mask(
            [crossing_line],
            [],
            (0.0, 0.0, 2.0, 2.0),
            (20, 20),
            2,
            1,
        )

        self.assertGreater(int(mask.sum()), 0)
        self.assertEqual(next_index, 3)


if __name__ == "__main__":
    unittest.main()
