import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


def _load_processor_class():
    """Load the real processor module without importing optional model stacks."""

    root = Path(
        os.environ.get("CWMD_TEST_SOURCE_ROOT", Path(__file__).resolve().parents[1])
    )
    models_path = root / "cwmdrivevla" / "models"
    package_path = models_path / "opendrivevla"

    models_package = types.ModuleType("cwmdrivevla.models")
    models_package.__path__ = [str(models_path)]
    opendrive_package = types.ModuleType("cwmdrivevla.models.opendrivevla")
    opendrive_package.__path__ = [str(package_path)]

    torch = types.ModuleType("torch")
    torch.Tensor = object

    engine = types.ModuleType("cwmdrivevla.engine")

    class BaseProcessor:
        pass

    engine.BaseProcessor = BaseProcessor
    engine.unbatch_canonical = lambda batch: batch

    module_name = "cwmdrivevla.models.opendrivevla.processor"
    replacements = {
        "cwmdrivevla.models": models_package,
        "cwmdrivevla.models.opendrivevla": opendrive_package,
        "cwmdrivevla.engine": engine,
        "torch": torch,
    }
    with patch.dict(sys.modules, replacements):
        spec = importlib.util.spec_from_file_location(
            module_name,
            package_path / "processor.py",
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("Unable to load OpenDriveVLA processor module")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module.OpenDriveVLAProcessor


OpenDriveVLAProcessor = _load_processor_class()


class OpenDriveVLAPromptParityTest(unittest.TestCase):
    def test_question_uses_difference_between_recent_displacements(self):
        sample = {
            "meta": {"sample_id": "sample", "dataset": "nuscenes"},
            "ego": {
                "history": [
                    [0.0, 0.0],
                    [1.0, 0.0],
                    [3.0, 1.0],
                    [6.0, 3.0],
                ],
                "status": [0.0] * 9,
            },
            "navigation": {"command": [0.0, 0.0, 1.0]},
        }

        question = OpenDriveVLAProcessor._question(sample)

        self.assertIn("Acceleration (ax,ay): (1.00,1.00)", question)
        self.assertNotIn("Acceleration (ax,ay): (3.00,2.00)", question)


if __name__ == "__main__":
    unittest.main()
