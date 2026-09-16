from __future__ import annotations

from pathlib import Path

import pytest

import cwmdrivevla.evaluation.cli as evaluation_cli
import cwmdrivevla.simulation as simulation
from tools import eval as eval_tool


def _simulation_config(path: Path) -> Path:
    path.write_text(
        """\
MODEL:
  NAME: drivemoe
RUN:
  MODE: eval
EVALUATION:
  RUNTIME: simulation
  SIMULATOR: bench2drive
""",
        encoding="utf-8",
    )
    return path


def test_simulation_config_dispatches_before_torch_distributed_init(
    tmp_path, monkeypatch
):
    calls = []

    def fake_run(config, **kwargs):
        calls.append((config, kwargs))
        return 0

    monkeypatch.setattr(simulation, "run_simulation", fake_run)
    monkeypatch.setattr(
        evaluation_cli,
        "initialize_distributed",
        lambda: (_ for _ in ()).throw(AssertionError("must not initialize torchrun")),
    )
    config = _simulation_config(tmp_path / "closed_loop.yaml")
    output = tmp_path / "output"

    assert eval_tool.main(
        ["--config", str(config), "--output-dir", str(output), "--dry-run"]
    ) == 0

    assert len(calls) == 1
    dispatched_config, kwargs = calls[0]
    assert dispatched_config["EVALUATION"]["SIMULATOR"] == "bench2drive"
    assert kwargs["output_dir"] == output
    assert kwargs["dry_run"] is True


def test_non_simulation_config_still_requires_scoring_or_predict_only(
    tmp_path, capsys
):
    path = tmp_path / "offline.yaml"
    path.write_text("MODEL:\n  NAME: drivemoe\n", encoding="utf-8")

    try:
        eval_tool.main(["--config", str(path)])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("non-simulation evaluation must require an eval protocol")

    assert "--eval-config or --predict-only" in capsys.readouterr().err


def test_process_seed_is_not_silently_claimed_for_carla_workers(tmp_path, monkeypatch):
    config = _simulation_config(tmp_path / "closed_loop.yaml")
    seed = tmp_path / "seed.yaml"
    seed.write_text("RUN:\n  SEED: 7\n")
    monkeypatch.setattr(
        simulation,
        "run_simulation",
        lambda *_args, **_kwargs: pytest.fail("unsupported seed must fail before launch"),
    )
    with pytest.raises(ValueError, match="RUN.SEED.*simulation"):
        eval_tool.main(["--config", str(config), "--config", str(seed), "--dry-run"])
