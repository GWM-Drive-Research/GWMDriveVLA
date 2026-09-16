"""Public discovery must expose the migrated models without eager native imports."""

import subprocess
import sys
from pathlib import Path

import pytest

from cwmdrivevla.models import available_models


@pytest.mark.parametrize("name", ["recogdrive", "minddrive"])
def test_migrated_model_is_available_to_public_factory(name):
    assert name in available_models()
    program = (
        "import sys\n"
        "from cwmdrivevla.models.discovery import resolve_model_components\n"
        "from cwmdrivevla.models.base import BaseModel\n"
        "from cwmdrivevla.engine import BaseProcessor, Trainer\n"
        f"components = resolve_model_components({name!r})\n"
        "assert issubclass(components.model_class, BaseModel)\n"
        "assert issubclass(components.processor_class, BaseProcessor)\n"
        "assert issubclass(components.trainer_class, Trainer)\n"
        "assert not any(key == 'mmcv' or key.startswith('mmcv.') for key in sys.modules)\n"
        "assert not any('.native.' in key for key in sys.modules if key.startswith('cwmdrivevla.models.'))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", program],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
