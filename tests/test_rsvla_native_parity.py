"""The acceptance checker must detect actual output/state corruption."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch


def tool(name="rsvla_native_parity"):
    path = Path(__file__).resolve().parents[1] / f"scripts/validation/{name}.py"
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


@pytest.mark.parametrize("dataset", ["pd", "thoru"])
def test_cli_fixtures_are_distinct_full_horizon_and_public_readable(tmp_path, dataset):
    from cwmdrivevla.datasets import build_dataset
    module = tool("rsvla_cli_acceptance")
    config = module.prepare_case(tmp_path, dataset, tmp_path / "backbone", tmp_path / "actions.json")
    data = build_dataset(config)
    assert len(data) == 3
    samples = [data[index] for index in range(3)]
    assert len({sample["meta"]["sample_id"] for sample in samples}) == 3
    assert len({str(sample["targets"]["planning"]["source"]["waypoints_unicycle"]) for sample in samples}) == 3
    for sample in samples:
        assert len(sample["meta"]["native_input"]["image_paths"]) == 21
        assert len(sample["targets"]["planning"]["source"]["waypoints_unicycle"]) == 64
        assert sample["targets"]["planning"]["trajectory"][0, 0] == 99.0
    assert config["TRAINER"]["MAX_STEPS"] == 7
    assert config["MODEL"]["CONFIG"]["SCENE"]["mv_flex_dropout"] > 0


def test_scheduler_comparison_uses_runtime_state_not_callable_implementation():
    from functools import partial
    module = tool()
    def schedule(step, horizon=6):
        return 1.0 - step / horizon
    left = torch.optim.lr_scheduler.LambdaLR(torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=.01),
                                            lambda step: schedule(step))
    right = torch.optim.lr_scheduler.LambdaLR(torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=.01),
                                             partial(schedule, horizon=6))
    module.ParityReport().compare("scheduler", module.scheduler_runtime_state(left),
                                  module.scheduler_runtime_state(right))
    right._last_lr = [.125]
    with pytest.raises(AssertionError, match="_last_lr"):
        module.ParityReport().compare("scheduler", module.scheduler_runtime_state(left),
                                      module.scheduler_runtime_state(right))


def test_cli_duplicate_check_accepts_the_real_provider_rejection(tmp_path):
    import sys
    module = tool("rsvla_cli_acceptance")
    module.prepare_case(tmp_path, "pd", tmp_path / "backbone", tmp_path / "action.json")
    predictions = tmp_path / "duplicate-predictions.jsonl"
    module.jsonl(predictions, [{"sample_id": "pd-generated-0"}] * 2)
    root = Path(__file__).resolve().parents[1]
    module.execute([sys.executable, str(root / "tools/eval.py"), "--config", str(tmp_path / "eval.yaml"),
                    "--eval-config", str(tmp_path / "protocol.yaml"), "--predictions", str(predictions),
                    "--output-dir", str(tmp_path / "invalid")], tmp_path / "duplicate.log", [],
                   expected_error=("duplicate sample_id", "duplicate ground-truth sample_id"))


@pytest.mark.parametrize("optimization", ["flag", "environment"])
@pytest.mark.parametrize("target", ["native_entrypoint", "cli_entrypoint", "comparator", "execute"])
def test_optimized_python_refuses_acceptance_before_work(tmp_path, optimization, target):
    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment.pop("PYTHONOPTIMIZE", None)
    command = [sys.executable]
    if optimization == "flag":
        command.append("-O")
    else:
        environment["PYTHONOPTIMIZE"] = "1"
    log_path = tmp_path / "unexpected-command.log"
    if target.endswith("entrypoint"):
        script = "rsvla_native_parity" if target == "native_entrypoint" else "rsvla_cli_acceptance"
        command += [str(root / f"scripts/validation/{script}.py"), "--help"]
    elif target == "comparator":
        command += ["-c", "from scripts.validation.rsvla_native_parity import ParityReport; "
                    "report = ParityReport(); report.compare('corruption', [1.0, 2.125], [1.0, 2.0]); "
                    "print(report.results)"]
    else:
        command += ["-c", "import sys; from pathlib import Path; "
                    "from scripts.validation.rsvla_cli_acceptance import execute; "
                    f"execute([sys.executable, '-c', 'pass'], Path({str(log_path)!r}), [], "
                    "expected_error='duplicate sample_id')"]
    result = subprocess.run(command, cwd=root, env=environment, capture_output=True, text=True)
    assert result.returncode != 0, result.stdout
    assert "requires Python assertions" in result.stderr
    assert "PYTHONOPTIMIZE" in result.stderr
    assert not log_path.exists()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("script", ["rsvla_native_parity", "rsvla_cli_acceptance"])
def test_normal_python_acceptance_entrypoint_help_remains_available(script):
    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment.pop("PYTHONOPTIMIZE", None)
    result = subprocess.run([sys.executable, str(root / f"scripts/validation/{script}.py"), "--help"],
                            cwd=root, env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--output-dir" in result.stdout


@pytest.mark.parametrize("code,expected_error,message", [
    ("pass", "duplicate sample_id", "unexpectedly accepted"),
    ("raise SystemExit('unrelated')", "duplicate sample_id", "Wrong rejection"),
    ("raise SystemExit('failed')", None, "Public command failed"),
])
def test_normal_cli_execute_preserves_strict_exit_and_error_checks(tmp_path, code, expected_error, message):
    with pytest.raises(AssertionError, match=message):
        tool("rsvla_cli_acceptance").execute([sys.executable, "-c", code],
                                              tmp_path / "command.log", [], expected_error=expected_error)
