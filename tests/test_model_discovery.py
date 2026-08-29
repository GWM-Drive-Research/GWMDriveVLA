from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from cwmdrivevla.engine import BaseProcessor, Trainer
from cwmdrivevla.models.discovery import (
    ModelComponents,
    register_model,
    resolve_model_components,
)
from cwmdrivevla.utils.config import ModelConfigError, canonical_model_name


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("AutoVLA", "autovla"),
        ("DriveMoE", "drivemoe"),
        ("OpenDriveVLA", "opendrivevla"),
        ("UniDriveVLA", "unidrivevla"),
        ("new_model", "new_model"),
    ],
)
def test_model_names_normalize_without_deleting_characters(raw, expected):
    assert canonical_model_name(raw) == expected


@pytest.mark.parametrize("raw", ["my-model", "my.model", "../model", "9model", ""])
def test_unsafe_model_names_are_rejected(raw):
    with pytest.raises(ModelConfigError):
        canonical_model_name(raw)


def _write_package_file(root: Path, relative_path: str, contents: str) -> None:
    destination = root.joinpath(*relative_path.split("/"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(contents, encoding="utf-8")


def _configure_convention_package(tmp_path, monkeypatch, *, name: str = "toy") -> str:
    package = "temporary_convention_models"
    for module_name in tuple(sys.modules):
        if module_name == package or module_name.startswith(f"{package}."):
            sys.modules.pop(module_name)
    _write_package_file(tmp_path, f"{package}/__init__.py", "")
    _write_package_file(tmp_path, f"{package}/{name}/__init__.py", "")
    _write_package_file(
        tmp_path,
        f"{package}/{name}/{name}.py",
        "from cwmdrivevla.models.base import BaseModel\n"
        "class Model(BaseModel):\n"
        "    def forward(self, batch):\n"
        "        return []\n",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    import cwmdrivevla.models.discovery as discovery

    monkeypatch.setattr(discovery, "CONVENTION_PACKAGE", package)
    return package


@pytest.mark.parametrize("target", ["cwmdrivevla.models", "cwmdrivevla.models.base"])
def test_model_imports_do_not_eagerly_import_engine(target):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import sys; import {target}; assert 'cwmdrivevla.engine' not in sys.modules",
        ],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_convention_discovery_is_lazy_and_uses_default_optional_classes(tmp_path, monkeypatch):
    package = _configure_convention_package(tmp_path, monkeypatch)
    entry_module = f"{package}.toy.toy"
    other_entry_module = f"{package}.other.other"
    _write_package_file(tmp_path, f"{package}/other/__init__.py", "")
    _write_package_file(
        tmp_path,
        f"{package}/other/other.py",
        "raise AssertionError('unselected model entry was imported')\n",
    )
    importlib.invalidate_caches()

    assert entry_module not in sys.modules
    assert other_entry_module not in sys.modules

    components = resolve_model_components("Toy")

    assert isinstance(components, ModelComponents)
    assert entry_module in sys.modules
    assert other_entry_module not in sys.modules
    assert components.processor_class is BaseProcessor
    assert components.trainer_class is Trainer


def test_available_models_skips_unsafe_convention_package_names(tmp_path, monkeypatch):
    package = _configure_convention_package(tmp_path, monkeypatch, name="good")
    _write_package_file(tmp_path, f"{package}/bad-name/__init__.py", "")
    importlib.invalidate_caches()

    from cwmdrivevla.models.discovery import available_models

    assert available_models() == ("good",)


def test_external_registration_rejects_an_existing_convention_package(tmp_path, monkeypatch):
    package = _configure_convention_package(tmp_path, monkeypatch)
    import cwmdrivevla.models.discovery as discovery

    monkeypatch.setattr(discovery, "REGISTERED_MODEL_SPECS", {})
    with pytest.raises(ModelConfigError, match="already exists"):
        register_model("toy", model=f"{package}:Model")


def test_existing_optional_module_import_failure_is_preserved_as_cause(tmp_path, monkeypatch):
    package = _configure_convention_package(tmp_path, monkeypatch)
    _write_package_file(
        tmp_path,
        f"{package}/toy/processor.py",
        "import unavailable_processor_dependency\n",
    )
    importlib.invalidate_caches()

    with pytest.raises(ModelConfigError) as error:
        resolve_model_components("toy")

    assert isinstance(error.value.__cause__, ModuleNotFoundError)
    assert error.value.__cause__.name == "unavailable_processor_dependency"


def test_external_registration_uses_import_strings_and_rejects_duplicates(tmp_path, monkeypatch):
    package = "temporary_external_model"
    _write_package_file(
        tmp_path,
        f"{package}/__init__.py",
        "from cwmdrivevla.models.base import BaseModel\n"
        "class Model(BaseModel):\n"
        "    def forward(self, batch):\n"
        "        return []\n",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    import cwmdrivevla.models.discovery as discovery

    monkeypatch.setattr(discovery, "REGISTERED_MODEL_SPECS", {})
    register_model("external_model", model=f"{package}:Model")

    components = resolve_model_components("external_model")

    assert components.model_class.__name__ == "Model"
    assert components.processor_class is BaseProcessor
    assert components.trainer_class is Trainer
    with pytest.raises(ModelConfigError, match="already registered"):
        register_model("External_Model", model=f"{package}:Model")
