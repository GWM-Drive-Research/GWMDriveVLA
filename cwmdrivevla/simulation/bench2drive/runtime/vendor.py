"""Load the bundled Bench2Drive protocol runtime under its legacy package names."""

from __future__ import annotations

from importlib import util
import os
from pathlib import Path
import sys


def bundled_runtime_root() -> Path:
    return Path(__file__).resolve().parent / "_vendor"


def _load_package(name: str, package_root: Path) -> None:
    existing = sys.modules.get(name)
    if existing is not None:
        source = Path(str(getattr(existing, "__file__", ""))).resolve()
        if package_root.resolve() not in source.parents:
            raise RuntimeError(
                f"{name} was already imported from outside the framework: {source}"
            )
        return
    specification = util.spec_from_file_location(
        name,
        package_root / "__init__.py",
        submodule_search_locations=[str(package_root)],
    )
    if specification is None or specification.loader is None:
        raise RuntimeError(f"cannot load bundled package {name} from {package_root}")
    module = util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)


def activate_bundled_runtime() -> Path:
    """Expose bundled sources without adding an external checkout to ``sys.path``."""

    root = bundled_runtime_root()
    leaderboard = root / "leaderboard" / "leaderboard"
    scenario_runner = root / "scenario_runner" / "srunner"
    for path, label in ((leaderboard, "leaderboard"), (scenario_runner, "srunner")):
        if not (path / "__init__.py").is_file():
            raise RuntimeError(f"bundled {label} package is incomplete: {path}")
    _load_package("srunner", scenario_runner)
    _load_package("leaderboard", leaderboard)
    os.environ["SCENARIO_RUNNER_ROOT"] = str(root / "scenario_runner")
    return root


__all__ = ["activate_bundled_runtime", "bundled_runtime_root"]
