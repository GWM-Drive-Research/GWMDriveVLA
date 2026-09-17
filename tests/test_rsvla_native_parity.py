"""The acceptance checker must detect actual output/state corruption."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch


def tool():
    path = Path(__file__).resolve().parents[1] / "scripts/validation/rsvla_native_parity.py"
    assert path.is_file(), "Formal acceptance tool is missing"
    spec = importlib.util.spec_from_file_location("rsvla_native_parity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("field", ["prediction", "state"])
def test_checker_rejects_intentionally_perturbed_values(field):
    checker = tool().ParityReport()
    expected = {field: torch.tensor([1.0, 2.0])}
    actual = {field: torch.tensor([1.0, 2.125])}
    with pytest.raises(AssertionError, match=field):
        checker.compare(field, actual, expected)
    assert checker.results[field]["max_abs"] == 0.125
    assert checker.results[field]["passed"] is False


def test_checker_records_nested_dtype_shape_and_exact_error():
    checker = tool().ParityReport()
    checker.compare("gradients", {"weight": torch.ones(2), "bias": None},
                    {"weight": torch.ones(2), "bias": None})
    result = checker.results["gradients"]
    assert result["passed"] is True
    assert result["max_abs"] == 0.0
    assert result["tensors"] == 1
    assert result["dtypes"] == ["torch.float32"]


@pytest.mark.parametrize("actual,expected", [
    ({"bias": None}, {"bias": torch.zeros(1)}),
    (torch.ones(2), torch.ones(3)),
    (torch.ones(2), torch.ones(2, dtype=torch.float64)),
    (torch.tensor([float("nan")]), torch.tensor([float("nan")])),
    ({"weight": torch.ones(1)}, {}),
])
def test_checker_refuses_structural_dtype_none_and_nonfinite_mismatch(actual, expected):
    checker = tool().ParityReport()
    with pytest.raises(AssertionError):
        checker.compare("state", actual, expected)


def test_requested_real_asset_mode_never_falls_back_to_random(tmp_path):
    with pytest.raises(ValueError, match="real.*unavailable|unavailable.*real"):
        tool().main(["--real-assets", "--reference-root", str(tmp_path),
                     "--output-dir", str(tmp_path / "out"), "--device", "cpu"])
    assert not (tmp_path / "out").exists()
