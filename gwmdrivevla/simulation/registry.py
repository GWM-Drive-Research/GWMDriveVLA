# Modified for GWMDriveVLA: package integration and release scope.
"""Lazy simulation runtime discovery."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from importlib import import_module
from pathlib import Path
from typing import Any

from gwmdrivevla.utils.config import normalized_config


_SIMULATORS = {
    "bench2drive": "gwmdrivevla.simulation.bench2drive.runner:run",
    "alpasim": "gwmdrivevla.simulation.alpasim.runner:run",
}


def _evaluation(config: Mapping[str, Any]) -> Mapping[str, Any]:
    value = normalized_config(config).get("EVALUATION", {})
    return value if isinstance(value, Mapping) else {}


def is_simulation_config(config: Mapping[str, Any]) -> bool:
    """Return whether evaluation is driven by a simulator instead of a Dataset."""

    return str(_evaluation(config).get("RUNTIME", "")).lower() == "simulation"


def _load_runner(spec: str):
    module_name, separator, symbol_name = spec.partition(":")
    if not separator:
        raise ValueError(f"invalid simulation runtime specification: {spec!r}")
    runner = getattr(import_module(module_name), symbol_name)
    if not callable(runner):
        raise TypeError(f"simulation runtime {spec!r} is not callable")
    return runner


def run_simulation(
    config: Mapping[str, Any],
    *,
    config_paths: Sequence[Path],
    evaluation_paths: Sequence[Path],
    output_dir: Path,
    checkpoint: Path | None,
    argv: Sequence[str],
    dry_run: bool,
) -> int:
    """Dispatch a simulator-backed evaluation through its framework runtime."""

    evaluation = _evaluation(config)
    name = str(evaluation.get("SIMULATOR", "")).lower()
    if not name:
        raise ValueError("simulation evaluation requires EVALUATION.SIMULATOR")
    spec = _SIMULATORS.get(name)
    if spec is None:
        supported = ", ".join(sorted(_SIMULATORS))
        raise ValueError(f"unsupported simulation runtime {name!r}; expected {supported}")
    return int(
        _load_runner(spec)(
            config,
            config_paths=tuple(config_paths),
            evaluation_paths=tuple(evaluation_paths),
            output_dir=output_dir,
            checkpoint=checkpoint,
            argv=tuple(argv),
            dry_run=dry_run,
        )
    )


__all__ = ["is_simulation_config", "run_simulation"]
